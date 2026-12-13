"""The planning agents, connected with LangGraph.

    research <-> tools      The LLM decides which tool to call next.
        |
        v
      plan <-> check        The LLM drafts a plan. Code checks it and sends it back if needed.

Every loop has a limit, so a run always ends.
"""

import json
from collections.abc import Callable
from datetime import date
from decimal import Decimal
from enum import StrEnum
from typing import Any, Protocol, TypedDict

import httpx
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from wandergraph.live_data import DataUnavailableError, units_per_usd
from wandergraph.llm import LLMOutputError, StructuredLLM
from wandergraph.planning import (
    PlanDraft,
    TripPlan,
    check_plan,
    minimum_usd,
    rooms_needed,
)
from wandergraph.schemas import LLMUsage, TripRequest
from wandergraph.tools import Toolbox, describe_flight, describe_hotel
from wandergraph.travel_options import TravelProvider

MAX_RESEARCH_TURNS = 8
MAX_CALLS_PER_TURN = 8
MAX_PLAN_ATTEMPTS = 3

RESEARCH_PROMPT = """\
You research trips by calling tools. You do not write the plan.

Find everything needed for the trip below, then reply "done" without calling a tool:
1. Flights for every leg: origin to the first destination, between destinations, and back to the
   origin.
2. Hotels for every destination.
3. Typical weather for every destination.

Call several tools at once when you can. Tools need a city and its country code. If a destination
is a country, region or island, pick its best base city. If a tool returns an error, fix the
arguments and try again. If it still fails, move on.
"""

PLAN_PROMPT = """\
You write day-by-day trip plans from researched options.

- Choose flights and hotels only by the ids given. Use one flight per leg, in order, starting and
  ending at the origin.
- Hotel nights must add up to exactly the number of nights given.
- Write one entry per day, numbered from 1. Keep the first and last days light, for travel.
- Respect the dietary needs and interests, and suit the weather.
- Label each item as activity, meal or travel. Only activities have their own cost, so use 0 for
  meals and travel. Put each day's food in estimated_food_usd_per_person.
- Estimate realistic costs in US dollars per person. Tours, boat trips, museums, parks and
  shows usually charge. Use 0 only for things that are really free, like a beach or a street walk.
- Never write option ids such as F1 or H1 in the text.
- Stay within the budget for the whole group. Choose cheaper options if you need to.
- Do not state any total cost. It is calculated separately.
"""


class AgentLLM(StructuredLLM, Protocol):
    def chat(self, messages: list[dict], tools: list[dict]) -> tuple[dict, LLMUsage]: ...


class PlanStatus(StrEnum):
    PLANNED = "planned"
    OVER_BUDGET = "over_budget"
    FAILED = "failed"


class PlanResult(BaseModel):
    status: PlanStatus
    plan: TripPlan | None = None
    problems: list[str] = []
    notes: list[str] = []
    steps: list[str] = []
    usage: LLMUsage = Field(default_factory=LLMUsage)


class AgentState(TypedDict):
    messages: list[dict]
    research_turns: int
    plan_attempts: int
    draft: PlanDraft | None
    plan: TripPlan | None  # the cheapest valid plan so far
    problems: list[str]
    status: PlanStatus | None


def plan_trip(
    request: TripRequest,
    llm: AgentLLM,
    provider: TravelProvider,
    client: httpx.Client,
    today: date | None = None,
    on_step: Callable[[str], None] = lambda step: None,
) -> PlanResult:
    return _Run(request, llm, provider, client, today or date.today(), on_step).execute()


class _Run:
    """One planning run. It holds what the graph nodes share."""

    def __init__(
        self,
        request: TripRequest,
        llm: AgentLLM,
        provider: TravelProvider,
        client: httpx.Client,
        today: date,
        on_step: Callable[[str], None],
    ):
        self.request = request
        self.llm = llm
        self.client = client
        self.on_step = on_step
        self.toolbox = Toolbox(request, provider, client, today)
        self.steps: list[str] = []
        self.notes = [
            "Flight and hotel prices are sample data, not real offers.",
            "Food and activity costs are AI estimates.",
        ]
        self.usage = LLMUsage()
        self.budget = request.total_budget
        self.currency = "USD"
        self.rate = Decimal(1)  # units of the budget currency per US dollar

    def execute(self) -> PlanResult:
        self._load_exchange_rate()
        start: AgentState = {
            "messages": [
                {"role": "system", "content": RESEARCH_PROMPT},
                {"role": "user", "content": self.request.model_dump_json(exclude_none=True)},
            ],
            "research_turns": 0,
            "plan_attempts": 0,
            "draft": None,
            "plan": None,
            "problems": [],
            "status": None,
        }
        # The limits above end the run first. This one is only a safety net.
        end = self._graph().invoke(start, {"recursion_limit": 40})
        return PlanResult(
            status=end["status"],
            plan=end["plan"],
            problems=end["problems"],
            notes=self.notes,
            steps=self.steps,
            usage=self.usage,
        )

    def _graph(self) -> Any:
        graph = StateGraph(AgentState)
        graph.add_node("research", self._research)
        graph.add_node("tools", self._use_tools)
        graph.add_node("plan", self._plan)
        graph.add_node("check", self._check)
        graph.add_edge(START, "research")
        graph.add_conditional_edges(
            "research", self._after_research, ["tools", "research", "plan", END]
        )
        graph.add_conditional_edges("tools", self._after_tools, ["research", "plan", END])
        graph.add_conditional_edges("plan", _unless_finished("check"), ["check", END])
        graph.add_conditional_edges("check", _unless_finished("plan"), ["plan", END])
        return graph.compile()

    # Nodes

    def _research(self, state: AgentState) -> dict:
        turns = state["research_turns"] + 1
        try:
            reply, usage = self.llm.chat(state["messages"], self.toolbox.specs())
        except LLMOutputError as error:
            self.usage += error.usage
            return {"status": PlanStatus.FAILED, "problems": ["The research could not be done."]}
        self.usage += usage
        messages = [*state["messages"], reply]
        update = {"messages": messages, "research_turns": turns}
        if reply.get("tool_calls"):
            return update

        gaps = self.toolbox.missing()
        if not gaps:
            return update
        if turns >= MAX_RESEARCH_TURNS:
            return update | self._research_failed(gaps)
        self._step(f"Research is missing {', '.join(gaps)}, so the agent must continue")
        reminder = f"You are not done. Still missing: {'; '.join(gaps)}. Call the tools for these."
        messages.append({"role": "user", "content": reminder})
        return update

    def _use_tools(self, state: AgentState) -> dict:
        messages = list(state["messages"])
        for number, call in enumerate(messages[-1]["tool_calls"], start=1):
            name, arguments = call["function"]["name"], call["function"]["arguments"]
            if number > MAX_CALLS_PER_TURN:
                result = {"error": "Too many calls at once. Ask again in the next turn."}
            else:
                result = self.toolbox.run(name, arguments)
            error = f" -> {result['error']}" if "error" in result else ""
            self._step(f"{name} {arguments}{error}")
            messages.append(
                {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)}
            )
        update = {"messages": messages}
        if state["research_turns"] >= MAX_RESEARCH_TURNS and (gaps := self.toolbox.missing()):
            update |= self._research_failed(gaps)
        return update

    def _plan(self, state: AgentState) -> dict:
        attempt = state["plan_attempts"] + 1
        if attempt == 1 and (added := self.toolbox.add_missing_weather()):
            self._step(f"Added weather the agent skipped: {'; '.join(added)}")
        self._step(f"Writing the plan (attempt {attempt} of {MAX_PLAN_ATTEMPTS})")
        try:
            draft, usage = self.llm.complete(
                PlanDraft,
                PLAN_PROMPT,
                self._planning_brief(state),
                max_tokens=min(1500 + 250 * self.request.duration_days, 6000),
            )
        except LLMOutputError as error:
            self.usage += error.usage
            return self._finish(state["plan"], ["The plan could not be written."])
        self.usage += usage
        return {"draft": draft, "plan_attempts": attempt}

    def _check(self, state: AgentState) -> dict:
        plan, problems = check_plan(
            state["draft"], self.request, self.toolbox, self.currency, self.rate
        )
        best = state["plan"]
        if plan and self.budget and plan.costs.total > self.budget.amount:
            problems = [self._over_budget_message(plan)]
            if best is None or plan.costs.total < best.costs.total:
                best = plan

        if not problems:
            self._step("The plan passed every check")
            return {"plan": plan, "problems": [], "status": PlanStatus.PLANNED}

        self._step(f"Plan rejected: {' '.join(problems)}")
        out_of_attempts = state["plan_attempts"] >= MAX_PLAN_ATTEMPTS
        if out_of_attempts or (plan and self._budget_is_impossible()):
            return self._finish(best, problems)
        return {"plan": best, "problems": problems}

    # Routing

    def _after_research(self, state: AgentState) -> str:
        if state["status"]:
            return END
        last = state["messages"][-1]
        if last.get("tool_calls"):
            return "tools"
        return "research" if last["role"] == "user" else "plan"

    def _after_tools(self, state: AgentState) -> str:
        if state["status"]:
            return END
        return "plan" if state["research_turns"] >= MAX_RESEARCH_TURNS else "research"

    # Helpers

    def _finish(self, plan: TripPlan | None, problems: list[str]) -> dict:
        """End without a plan that fits. One that is only over budget is still worth showing."""
        if plan is None:
            return {"status": PlanStatus.FAILED, "problems": problems}
        problems = [self._over_budget_message(plan)]
        if self._budget_is_impossible():
            problems.append("Even the cheapest flights and hotel found cost more than the budget.")
        return {"status": PlanStatus.OVER_BUDGET, "plan": plan, "problems": problems}

    def _budget_is_impossible(self) -> bool:
        if not self.budget:
            return False
        return minimum_usd(self.request, self.toolbox) * self.rate > self.budget.amount

    def _planning_brief(self, state: AgentState) -> str:
        request = self.request
        brief = {
            "trip": request.model_dump(mode="json", exclude={"total_budget"}, exclude_none=True),
            "nights": request.duration_days - 1,
            "rooms": rooms_needed(request.travelers),
            "flights": [describe_flight(f) for f in self.toolbox.flights.values()],
            "hotels": [describe_hotel(h) for h in self.toolbox.hotels.values()],
            "weather": [w.model_dump() for w in self.toolbox.weather.values()],
        }
        if self._budget_is_impossible():
            # Asked for the impossible, the model refuses to answer instead of writing a plan.
            brief["budget"] = "Too low for this trip. Write the cheapest plan you can anyway."
        elif self.budget:
            brief["budget_usd_for_whole_group"] = round(float(self.budget.amount / self.rate), 2)
        if state["problems"]:
            brief["your_last_draft"] = state["draft"].model_dump(mode="json")
            brief["problems_to_fix"] = state["problems"]
        return json.dumps(brief, ensure_ascii=False)

    def _over_budget_message(self, plan: TripPlan) -> str:
        def usd(amount: Decimal) -> str:
            return f"{amount / self.rate:.0f} USD"

        costs = plan.costs
        return (
            f"Over budget by {usd(costs.total - self.budget.amount)} for the group "
            f"(flights {usd(costs.flights)}, hotels {usd(costs.hotels)}, food {usd(costs.food)}, "
            f"activities {usd(costs.activities)})."
        )

    def _load_exchange_rate(self) -> None:
        if not self.budget:
            return
        try:
            self.rate = units_per_usd(self.budget.currency, self.client)
            self.currency = self.budget.currency
        except DataUnavailableError:
            self.notes.append(
                f"The {self.budget.currency} exchange rate is unavailable, "
                "so the budget was not checked."
            )
            self.budget = None

    def _research_failed(self, gaps: list[str]) -> dict:
        self._step("Reached the research limit")
        return {"status": PlanStatus.FAILED, "problems": [f"Couldn't find {gap}." for gap in gaps]}

    def _step(self, text: str) -> None:
        self.steps.append(text)
        self.on_step(text)


def _unless_finished(next_node: str) -> Callable[[AgentState], str]:
    return lambda state: END if state["status"] else next_node
