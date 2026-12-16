"""The planning agents, connected with LangGraph.

    travel <-> tools        The travel agent finds flights, trains and buses for every leg.
        |
        +--> stay  (one per destination, at the same time)
        +--> stay           Each hotel agent finds hotels for the dates the travel allows,
        |                   then code looks up the weather there.
        v
     gather                 Code checks that every destination has a hotel.
        |
        v
      plan <-> check        The LLM drafts a plan. Code checks it and sends it back if needed.
        ^        |
        |        v
        +---- review        The graph pauses until a person approves, asks for changes or cancels.

Hotels can't be searched before the travel, as check-in is the day the travel there arrives.
Every loop has a limit, so a run always ends. No plan is approved without a person.
"""

import json
import threading
import time
from collections.abc import Callable, Sequence
from datetime import date, timedelta
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal, Protocol, TypedDict

import httpx
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from pydantic import BaseModel, Field

from wandergraph.choices import Choice, ChoiceGroup, find_choices, swap
from wandergraph.live_data import DataUnavailableError, units_per_usd
from wandergraph.llm import LLMOutputError, LLMUnavailableError, StructuredLLM
from wandergraph.planning import (
    PlanDraft,
    TripPlan,
    apply_prices,
    check_plan,
    medical_needs,
    minimum_usd,
    price_questions,
    rooms_needed,
)
from wandergraph.prices import PricedItem, PriceFinder
from wandergraph.review import (
    MAX_REVISIONS,
    Approval,
    Decision,
    DecisionError,
    check_decision,
    find_concerns,
)
from wandergraph.schemas import LLMUsage, TripRequest
from wandergraph.tools import Toolbox, describe_flight, describe_hotel
from wandergraph.tracing import Trace
from wandergraph.travel_options import TravelProvider

MAX_TRAVEL_TURNS = 8
MAX_STAY_TURNS = 4
MAX_CALLS_PER_TURN = 8
MAX_PLAN_ATTEMPTS = 3

TRAVEL_TOOLS = ("search_flights",)
STAY_TOOLS = ("search_hotels",)

TRAVEL_PROMPT = """\
You find the travel for a trip by calling tools. You do not book hotels or write the plan.

Search every leg: origin to the first destination, between destinations in order, and back to the
origin. The first leg leaves on start_date and the last one on end_date. Split the days between
destinations sensibly. When every leg is found, reply "done" without calling a tool.

Call several tools at once when you can. Tools need a city and its country code. If a destination
is a country, region or island, pick its best base city. If a tool returns an error, fix the
arguments and try again. If it still fails, move on.
"""

STAY_PROMPT = """\
You find hotels for one destination of a trip by calling tools. You do not write the plan.

The travel has already been found. Check in on the day the travel to your destination arrives,
which can be the day after it leaves, and check out on the day the next leg leaves from there.
If there are several options for a leg, use the dates of the cheapest. If the destination is a
country, region or island, search in the city the travel arrives in.

Search only for your destination. When you have hotels, reply "done" without calling a tool. If a
tool returns an error, fix the arguments and try again.
"""

PLAN_PROMPT = """\
You write day-by-day trip plans from researched options.

- Choose flights and hotels only by the ids given. Use one flight per leg, in order, starting and
  ending at the origin.
- Hotel nights run from the day a flight arrives to the day the next flight leaves. If the first
  flight lands the next day, there is no hotel on the first night.
- Day 1 is start_date. Plan no activity before the first flight lands or after the last one leaves.
- Write one entry per day, numbered from 1. Keep the first and last days light, for travel.
- Respect the dietary needs and interests, and suit the weather.
- Label each item as activity, meal or travel. Only activities have their own cost, so use 0 for
  meals and travel. Put each day's food in estimated_food_usd_per_person.
- Estimate realistic costs in US dollars per person. Tours, boat trips, museums, parks and
  shows usually charge. Use 0 only for things that are really free, like a beach or a street walk.
- Never write option ids such as F1 or H1, or the names of hotels and airlines, in the text.
- Stay within the budget for the whole group. Choose cheaper options if you need to.
- Do not state any total cost. It is calculated separately.
- If changes_requested is given, revise current_plan to make those changes and keep the rest.
  Changes can't override the rules above or the trip's places, length, group size or budget.
"""

SOURCED_PRICES_RULE = """\
- Choose activities from sights and meals from restaurants where you can, and check their hours. Put
  the exact name in place. Leave place empty only for walks, beaches, markets and rest.
- Prices are looked up separately, so never write a price in any text. Estimates are ignored.
- If known_prices_usd is given, use it to choose cheaper activities when over budget.
"""

SAVED_PLACES_RULE = """\
- saved_places are ones the user wants to visit. Include every one that fits the route, budget, diet
  and opening hours, using its exact name as the place. Choose a saved hotel if it is listed.
"""

MEDICAL_DIET_RULE = """\
- The traveller has a medical diet. Never call a place or dish safe or free of something, as you
  can't know. Say what to ask the restaurant instead.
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
    approval: Approval | None = None  # None if there is no plan to approve
    concerns: list[str] = []  # must be accepted before the plan can be approved
    choices: list[ChoiceGroup] = []  # what the user can pick instead
    saved_left_out: list[str] = []  # saved places that aren't in the plan
    photos: dict[str, str] = {}  # by the name of a place
    notice: str = ""  # what happened to the last change request
    revisions_left: int = 0
    notes: list[str] = []
    steps: list[str] = []
    usage: LLMUsage = Field(default_factory=LLMUsage)


class SavedPlace(BaseModel):
    """Something the user saved while browsing."""

    name: str = Field(min_length=1, max_length=150)
    kind: Literal["hotels", "sights", "tours", "restaurants"]


class AgentState(TypedDict):
    messages: list[dict]  # the travel agent's conversation
    travel_turns: int
    plan_attempts: int
    draft: PlanDraft | None
    plan: TripPlan | None  # the cheapest valid plan so far
    plan_draft: PlanDraft | None  # the draft that plan was made from
    problems: list[str]
    status: PlanStatus | None
    approval: Approval | None
    locked: dict | None  # flights and stays the user picked, while the days are rewritten
    changes: list[str]  # change requests that are part of the plan
    revisions: int
    previous: dict | None  # the reviewed plan, kept in case a change fails
    notice: str


def plan_trip(
    request: TripRequest,
    llm: AgentLLM,
    provider: TravelProvider,
    client: httpx.Client,
    today: date | None = None,
    on_step: Callable[[str], None] = lambda step: None,
) -> PlanResult:
    """Make a plan and stop there, with the plan waiting for approval."""
    return PlanningSession(request, llm, provider, client, today, on_step).start()


class PlanningSession:
    """One trip, from research to the user's decision. It holds what the graph nodes share."""

    def __init__(
        self,
        request: TripRequest,
        llm: AgentLLM,
        provider: TravelProvider,
        client: httpx.Client,
        today: date | None = None,
        on_step: Callable[[str], None] = lambda step: None,
        trace: Trace | None = None,
        saved: Sequence[SavedPlace] = (),
    ):
        self.trace = trace or Trace()
        self.saved = saved
        self.request = request
        self.llm = llm
        self.client = client
        self.on_step = on_step
        self.usage = LLMUsage()
        self._lock = threading.Lock()  # the hotel agents add usage and steps at the same time
        self.prices: dict[str, PricedItem] = {}  # every price looked up so far
        finder = None
        if provider.is_live:
            finder = PriceFinder(
                provider.search_web, llm, lambda code: units_per_usd(code, client), self._add_usage
            )
        self.toolbox = Toolbox(request, provider, client, today or date.today(), finder)
        self.steps: list[str] = []
        self.notes = [
            *provider.notes,
        ]
        if finder:
            self.notes.append(
                "Food is counted as 3 simple restaurant meals a day. Ticket, meal and fare prices "
                "come from the web pages listed. Places open 24 hours are counted as free. "
                "Entry can cost more for foreign visitors."
            )
        else:
            self.notes.append("Food and activity costs are AI estimates.")
        self.budget = request.total_budget
        self.currency = "USD"
        self.rate = Decimal(1)  # units of the budget currency per US dollar
        self._app = self._graph()
        # The recursion limit is only a safety net. The limits above end a run first.
        self._config = {"configurable": {"thread_id": "trip"}, "recursion_limit": 40}

    def start(self) -> PlanResult:
        self._load_exchange_rate()
        start: AgentState = {
            "messages": [
                {"role": "system", "content": TRAVEL_PROMPT},
                {"role": "user", "content": json.dumps(self._trip(), ensure_ascii=False)},
            ],
            "travel_turns": 0,
            "plan_attempts": 0,
            "draft": None,
            "plan": None,
            "plan_draft": None,
            "problems": [],
            "status": None,
            "approval": None,
            "locked": None,
            "changes": [],
            "revisions": 0,
            "previous": None,
            "notice": "",
        }
        result = self._result(self._app.invoke(start, self._config))
        self.trace.add("plan", status=result.status.value, problems=result.problems)
        return result

    def decide(self, decision: Decision) -> PlanResult:
        """Resume the paused graph with the user's decision."""
        state = self._app.get_state(self._config).values
        if state.get("approval") is not Approval.PENDING:
            raise DecisionError("There is no plan waiting for a decision.")
        options = self._choices(state)
        check_decision(decision, self._concerns(state), state["revisions"], options)
        self.trace.add("decision", action=decision.action)
        resume = Command(resume=decision.model_dump())
        return self._result(self._app.invoke(resume, self._config))

    def _result(self, state: dict) -> PlanResult:
        return PlanResult(
            status=state["status"],
            plan=state["plan"],
            problems=state["problems"],
            approval=state["approval"],
            concerns=self._concerns(state) if state["plan"] else [],
            choices=self._choices(state) if state["approval"] is Approval.PENDING else [],
            saved_left_out=self._saved_left_out(state["plan"]),
            photos=self.toolbox.photos(),
            notice=state["notice"],
            revisions_left=MAX_REVISIONS - state["revisions"],
            notes=self.notes,
            steps=self.steps,
            usage=self.usage,
        )

    def _saved_left_out(self, plan: TripPlan | None) -> list[str]:
        if plan is None:
            return []
        used = [item.place for day in plan.days for item in day.activities if item.place]
        text = [item.description for day in plan.days for item in day.activities]
        used = {name.casefold() for name in used + [stay.hotel.name for stay in plan.stays]}
        return [
            place.name
            for place in self.saved
            if place.name.casefold() not in used
            and not any(place.name.casefold() in line.casefold() for line in text)
        ]

    def _choices(self, state: dict) -> list[ChoiceGroup]:
        return find_choices(state["plan"], self.request, self.toolbox, self.rate, self.prices)

    def _concerns(self, state: dict) -> list[str]:
        plan = state["plan"]
        return find_concerns(
            plan,
            self.request,
            state["problems"],
            budget_checked=self.budget is not None,
            weather_known=all(stay.hotel.city.id in self.toolbox.weather for stay in plan.stays),
        )

    def _graph(self) -> Any:
        graph = StateGraph(AgentState)
        graph.add_node("travel", self._travel)
        graph.add_node("tools", self._use_tools)
        graph.add_node("stay", self._stay)
        graph.add_node("gather", self._gather)
        graph.add_node("plan", self._plan)
        graph.add_node("check", self._check)
        graph.add_node("ready", self._ready)
        graph.add_node("review", self._review)
        graph.add_edge(START, "travel")
        graph.add_conditional_edges(
            "travel", self._after_travel, ["tools", "travel", "stay", "gather", END]
        )
        graph.add_conditional_edges("tools", self._after_tools, ["travel", "stay", "gather", END])
        graph.add_edge("stay", "gather")
        graph.add_conditional_edges("gather", _unless_finished("plan"), ["plan", END])
        graph.add_conditional_edges("plan", _unless_finished("check"), ["check", "ready", END])
        graph.add_conditional_edges("check", _unless_finished("plan"), ["plan", "ready", END])
        graph.add_edge("ready", "review")
        graph.add_conditional_edges("review", _after_review, ["plan", "ready", END])
        # Pausing saves the state. Only these types may be loaded back from it.
        serializer = JsonPlusSerializer(
            allowed_msgpack_modules=[PlanDraft, TripPlan, PlanStatus, Approval]
        )
        return graph.compile(checkpointer=InMemorySaver(serde=serializer))

    # Nodes

    def _travel(self, state: AgentState) -> dict:
        """The travel agent: one turn of finding flights, trains and buses."""
        turns = state["travel_turns"] + 1
        if turns == 1:
            self._step("Travel agent: finding every leg of the trip")
        try:
            reply, usage = self.llm.chat(state["messages"], self.toolbox.specs(TRAVEL_TOOLS))
        except LLMOutputError as error:
            self._add_usage(error.usage)
            return {"status": PlanStatus.FAILED, "problems": ["The research could not be done."]}
        self._add_usage(usage)
        messages = [*state["messages"], reply]
        update = {"messages": messages, "travel_turns": turns}
        if reply.get("tool_calls"):
            return update

        gaps = self.toolbox.missing_travel()
        if not gaps:
            return update
        if turns >= MAX_TRAVEL_TURNS:
            return update | self._research_failed(gaps)
        self._step(f"Research is missing {', '.join(gaps)}, so the agent must continue")
        messages.append(_reminder(gaps))
        return update

    def _use_tools(self, state: AgentState) -> dict:
        messages = [*state["messages"], *self._run_calls(state["messages"][-1], TRAVEL_TOOLS)]
        update = {"messages": messages}
        if state["travel_turns"] >= MAX_TRAVEL_TURNS and (gaps := self.toolbox.missing_travel()):
            update |= self._research_failed(gaps)
        return update

    def _stay(self, task: dict) -> dict:
        """A hotel agent for one destination. Several run at once, each with its own messages.

        It writes nothing to the shared state: what it finds is kept in the toolbox.
        """
        destination = task["destination"]
        brief = {
            "destination": destination,
            "start_date": str(self.toolbox.start),
            "end_date": str(self.toolbox.end),
            "travelers": self.request.travelers,
            "travel_found": [describe_flight(f) for f in self.toolbox.flights.values()],
        }
        messages = [
            {"role": "system", "content": STAY_PROMPT},
            {"role": "user", "content": json.dumps(brief, ensure_ascii=False)},
        ]
        for _ in range(MAX_STAY_TURNS):
            try:
                reply, usage = self.llm.chat(messages, self.toolbox.specs(STAY_TOOLS))
            except LLMOutputError as error:
                self._add_usage(error.usage)
                break
            self._add_usage(usage)
            messages.append(reply)
            if reply.get("tool_calls"):
                messages += self._run_calls(reply, STAY_TOOLS)
            if not (gaps := self.toolbox.missing_hotels(destination)):
                break  # found, so there is no need to wait for the agent to say so
            if not reply.get("tool_calls"):
                messages.append(_reminder(gaps))

        if added := self.toolbox.add_missing_weather(destination):
            self._step(f"Checked the usual weather in {'; '.join(added)}")
        return {}

    def _gather(self, state: AgentState) -> dict:
        """Wait for every hotel agent, then check that nothing is missing."""
        if gaps := self.toolbox.missing_hotels():
            return self._research_failed(gaps)
        if added := self.toolbox.add_missing_weather():
            self._step(f"Added weather the agents skipped: {'; '.join(added)}")
        return {}

    def _run_calls(self, reply: dict, allowed: Sequence[str]) -> list[dict]:
        """Run an agent's tool calls, and return the results as messages for it."""
        results = []
        for number, call in enumerate(reply["tool_calls"], start=1):
            name, arguments = call["function"]["name"], call["function"]["arguments"]
            if number > MAX_CALLS_PER_TURN:
                result = {"error": "Too many calls at once. Ask again in the next turn."}
            else:
                started = time.perf_counter()
                result = self.toolbox.run(name, arguments, allowed)
                self.trace.add(
                    "tool",
                    name=name,
                    seconds=round(time.perf_counter() - started, 2),
                    error=result.get("error", ""),
                )
            error = f" -> {result['error']}" if "error" in result else ""
            self._step(f"{name} {arguments}{error}")
            results.append(
                {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)}
            )
        return results

    def _plan(self, state: AgentState) -> dict:
        attempt = state["plan_attempts"] + 1
        if attempt == 1 and self.toolbox.prices:
            self._step("Finding real sights and restaurants")
            self.toolbox.add_places()
        self._step(f"Writing the plan (attempt {attempt} of {MAX_PLAN_ATTEMPTS})")
        try:
            draft, usage = self.llm.complete(
                PlanDraft,
                self._plan_prompt(),
                self._planning_brief(state),
                max_tokens=min(1500 + 250 * self.request.duration_days, 6000),
            )
        except LLMOutputError as error:
            self._add_usage(error.usage)
            return self._finish(state, ["The plan could not be written."])
        except LLMUnavailableError as error:
            if not state["plan"] and not state["previous"]:
                raise
            return self._finish(state, [str(error)])  # don't lose a plan we already have
        self._add_usage(usage)
        return {"draft": draft, "plan_attempts": attempt}

    def _check(self, state: AgentState) -> dict:
        draft = state["draft"]
        if state["locked"]:  # the user picked these, so the LLM can't change them
            draft = PlanDraft.model_validate(draft.model_dump() | state["locked"])
        plan, problems = check_plan(draft, self.request, self.toolbox, self.currency, self.rate)
        if plan:
            draft, plan = self._with_right_dates(draft, plan)
            plan = self._price(plan)
            if state["locked"]:
                self._step("The new days fit your choice")
                self.trace.add("draft", problems=[])
                return {"plan": plan, "plan_draft": draft} | self._budget_status(plan)
        best, best_draft = state["plan"], state["plan_draft"]
        if plan and self.budget and plan.costs.total > self.budget.amount:
            problems = [self._over_budget_message(plan)]
            if best is None or plan.costs.total < best.costs.total:
                best, best_draft = plan, draft

        if not problems:
            self._step("The plan passed every check")
            self.trace.add("draft", problems=[])
            return {
                "plan": plan,
                "plan_draft": draft,
                "problems": [],
                "status": PlanStatus.PLANNED,
            }

        self._step(f"Plan rejected: {' '.join(problems)}")
        self.trace.add("draft", problems=problems)
        out_of_attempts = state["plan_attempts"] >= MAX_PLAN_ATTEMPTS
        update = {"plan": best, "plan_draft": best_draft, "problems": problems}
        if out_of_attempts or (plan and self._budget_is_impossible()):
            return update | self._finish({**state, **update}, problems)
        return update

    def _ready(self, state: AgentState) -> dict:
        """Put the plan forward for approval, and say what came of a change request."""
        update: dict = {"approval": Approval.PENDING}
        previous = state["previous"]
        if previous and not state["notice"]:
            if _same_plan(state["plan_draft"], previous["plan_draft"]):
                update["notice"] = "The plan came back unchanged, so that change wasn't possible."
                update["changes"] = state["changes"][:-1]
            else:
                before, after = previous["plan"].costs.total, state["plan"].costs.total
                update["notice"] = (
                    f"Revised. The total is still {after:,.2f} {self.currency}."
                    if before == after
                    else f"Revised. The total was {before:,.2f} and is now {after:,.2f} "
                    f"{self.currency}."
                )
        return update

    def _review(self, state: AgentState) -> dict:
        """Pause here. This node runs again from the top when the decision arrives."""
        decision = Decision(**interrupt("Waiting for the user's decision."))
        if decision.action == "approve":
            return {"approval": Approval.APPROVED}
        if decision.action == "cancel":
            return {"approval": Approval.CANCELLED}
        if decision.action == "pick":
            return self._pick(state, decision.choice)
        self._step(f"Changing the plan: {decision.feedback.strip()}")
        return self._reopened(state, decision.feedback.strip()) | {
            "revisions": state["revisions"] + 1
        }

    def _reopened(self, state: AgentState, change: str) -> dict:
        """Start a new version of the plan, keeping the current one in case it fails."""
        kept = ("plan", "plan_draft", "problems", "status")
        return {
            "previous": {key: state[key] for key in kept},
            "changes": [*state["changes"], change],
            "locked": None,
            "plan_attempts": 0,
            "plan": None,
            "plan_draft": None,
            "problems": [],
            "status": None,
            "approval": None,
            "notice": "",
        }

    def _pick(self, state: AgentState, key: str) -> dict:
        """Swap in the user's choice. The LLM is only needed if the days no longer fit."""
        group, choice = next(
            (group, choice)
            for group in self._choices(state)
            for choice in group.choices
            if choice.key == key
        )
        self._step(f"Switching to {choice.option.name}")
        try:
            draft = swap(state["plan_draft"], state["plan"], self.toolbox, group, choice)
        except DataUnavailableError as error:
            return {"notice": f"That choice didn't work, so nothing has changed. {error}"}

        update = self._reopened(state, self._pick_request(state, group, choice))
        plan, problems = check_plan(draft, self.request, self.toolbox, self.currency, self.rate)
        if group.kind == "place" and problems:
            return {
                "notice": f"That choice didn't work, so nothing has changed. {' '.join(problems)}"
            }
        if plan and not choice.rewrites_days:
            plan = self._price(plan)
            return update | {"plan": plan, "plan_draft": draft} | self._budget_status(plan)
        return update | {
            "revisions": state["revisions"] + 1,
            "locked": draft.model_dump(include={"flight_ids", "stays"}),
            "draft": draft,
            "problems": [*problems, self._new_times(draft)],
        }

    def _new_times(self, draft: PlanDraft) -> str:
        legs = [self.toolbox.flights[flight_id] for flight_id in draft.flight_ids]
        times = "; ".join(
            f"{leg.origin.name} {leg.departs:%d %b %H:%M} to "
            f"{leg.destination.name} {leg.arrives:%d %b %H:%M}"
            for leg in legs
        )
        return f"The travel times are now {times}. Move every arrival and departure to match."

    def _pick_request(self, state: AgentState, group: ChoiceGroup, choice: Choice) -> str:
        """Recorded like any other change, so that later changes keep the choice."""
        plan = state["plan"]
        if group.kind == "place":
            current = group.choices[0].option.name
            return f'{group.title}: use "{choice.option.name}" instead of "{current}".'
        if group.kind == "flight":
            old = plan.flights[group.slot].id
        else:
            old = plan.stays[group.slot].hotel.id
        return f"Use {choice.option.id} instead of {old}. Keep the days that still fit."

    # Routing

    def _after_travel(self, state: AgentState) -> str | list[Send]:
        if state["status"]:
            return END
        last = state["messages"][-1]
        if last.get("tool_calls"):
            return "tools"
        return "travel" if last["role"] == "user" else self._to_hotel_agents()

    def _after_tools(self, state: AgentState) -> str | list[Send]:
        if state["status"]:
            return END
        return self._to_hotel_agents() if state["travel_turns"] >= MAX_TRAVEL_TURNS else "travel"

    def _to_hotel_agents(self) -> str | list[Send]:
        """Start one hotel agent per destination, all at the same time."""
        destinations = [d for d in self.request.destinations if self.toolbox.missing_hotels(d)]
        if not destinations:
            return "gather"  # a day trip, which needs no hotel
        if len(destinations) == 1:
            self._step(f"Hotel agent: searching {destinations[0]}")
        else:
            self._step(f"Hotel agents: searching {_listed(destinations)} at the same time")
        return [Send("stay", {"destination": d}) for d in destinations]

    # Helpers

    def _finish(self, state: AgentState, problems: list[str]) -> dict:
        """End without a plan that fits. One that is only over budget is still worth showing."""
        plan, previous = state["plan"], state["previous"]
        if plan is None and previous:
            return previous | {
                "changes": state["changes"][:-1],
                "notice": f"That change didn't work, so this is the earlier plan. {problems[0]}",
            }
        if plan is None:
            return {"status": PlanStatus.FAILED, "problems": problems}
        problems = [self._over_budget_message(plan)]
        if self._budget_is_impossible():
            problems.append("Even the cheapest flights and hotel found cost more than the budget.")
        return {"status": PlanStatus.OVER_BUDGET, "plan": plan, "problems": problems}

    def _budget_status(self, plan: TripPlan) -> dict:
        """For a plan the user chose, going over budget is their decision, with a warning."""
        if self.budget and plan.costs.total > self.budget.amount:
            return {
                "status": PlanStatus.OVER_BUDGET,
                "problems": [self._over_budget_message(plan)],
            }
        return {"status": PlanStatus.PLANNED, "problems": []}

    def _budget_is_impossible(self) -> bool:
        if not self.budget:
            return False
        return minimum_usd(self.request, self.toolbox) * self.rate > self.budget.amount

    def _plan_prompt(self) -> str:
        prompt = PLAN_PROMPT
        if self.toolbox.prices:
            prompt += SOURCED_PRICES_RULE
        if self.saved:
            prompt += SAVED_PLACES_RULE
        if medical_needs(self.request):
            prompt += MEDICAL_DIET_RULE
        return prompt

    def _add_usage(self, usage: LLMUsage) -> None:
        with self._lock:
            self.usage += usage

    def _with_right_dates(self, draft: PlanDraft, plan: TripPlan) -> tuple[PlanDraft, TripPlan]:
        """Search again if a hotel was priced for other nights, as the LLM mixes these up."""
        stays = [stay.model_copy() for stay in draft.stays]
        for choice, stay in zip(stays, plan.stays, strict=True):
            hotel = stay.hotel
            if not hotel.is_live or (stay.check_in, stay.check_out) == (
                hotel.check_in,
                hotel.check_out,
            ):
                continue
            self._step(f"Pricing the hotel again for {stay.check_in} to {stay.check_out}")
            try:
                new = self.toolbox.hotel_on_other_dates(hotel, stay.check_in, stay.check_out)
            except DataUnavailableError:
                continue  # the user is told that the price is for other nights
            choice.hotel_id = new.id
        if stays == draft.stays:
            return draft, plan
        new_draft = draft.model_copy(update={"stays": stays})
        new_plan, _ = check_plan(new_draft, self.request, self.toolbox, self.currency, self.rate)
        return (new_draft, new_plan) if new_plan else (draft, plan)

    def _price(self, plan: TripPlan) -> TripPlan:
        """Use sourced prices when there is real data. Sample plans keep their estimates."""
        if not self.toolbox.prices:
            return plan
        questions = price_questions(plan, self.toolbox)
        new = [q.label for q in questions if q.label not in self.prices]
        if new:
            self._step(f"Looking up prices: {', '.join(new)}")
        self.prices |= self.toolbox.prices.find(questions)
        return apply_prices(plan, self.prices, self.toolbox, self.request.travelers, self.rate)

    def _trip(self) -> dict:
        trip = self.request.model_dump(mode="json", exclude={"travel_month"}, exclude_none=True)
        return trip | {"start_date": str(self.toolbox.start), "end_date": str(self.toolbox.end)}

    def _planning_brief(self, state: AgentState) -> str:
        request = self.request
        saved_names = {place.name for place in self.saved}
        brief = {
            "trip": {key: value for key, value in self._trip().items() if key != "total_budget"},
            "rooms": rooms_needed(request.travelers),
            "flights": [describe_flight(f) for f in self.toolbox.flights.values()],
            "hotels": [
                describe_hotel(hotel)
                for hotel in self.toolbox.hotels.values()
                if state["changes"] or not hotel.is_extra or hotel.name in saved_names
            ],
            "weather": [w.model_dump() for w in self.toolbox.weather.values()],
        }
        if self._budget_is_impossible():
            # Asked for the impossible, the model refuses to answer instead of writing a plan.
            brief["budget"] = "Too low for this trip. Write the cheapest plan you can anyway."
        elif self.budget:
            brief["budget_usd_for_whole_group"] = round(float(self.budget.amount / self.rate), 2)
        if self.toolbox.prices:
            brief |= self._places_brief()
        if self.saved:
            brief["saved_places"] = [place.model_dump() for place in self.saved]
        if state["changes"]:
            current = state["previous"]["plan_draft"].model_dump(mode="json")
            brief["current_plan"] = current | (state["locked"] or {})
            brief["changes_requested"] = state["changes"]
        if state["problems"]:
            brief["your_last_draft"] = state["draft"].model_dump(mode="json")
            brief["problems_to_fix"] = state["problems"]
        return json.dumps(brief, ensure_ascii=False)

    def _places_brief(self) -> dict:
        days = [self.toolbox.start + timedelta(days=n) for n in range(self.request.duration_days)]
        weekdays = {f"{day:%A}".lower() for day in days}
        sights = [
            {"name": place.name, "type": place.type, "rating": place.rating}
            | {"hours": {day: text for day, text in place.hours.items() if day in weekdays}}
            for places in self.toolbox.sights.values()
            for place in places
        ]
        restaurants = [
            {"name": place.name, "type": place.type, "rating": place.rating}
            for places in self.toolbox.restaurants.values()
            for place in places
        ]
        brief = {"sights": sights, "restaurants": restaurants}
        known = {label: float(item.best.usd) for label, item in self.prices.items() if item.best}
        return brief | ({"known_prices_usd": known} if known else {})

    def _over_budget_message(self, plan: TripPlan) -> str:
        def usd(amount: Decimal) -> str:
            return f"{amount / self.rate:.0f} USD"

        costs = plan.costs
        return (
            f"Over budget by {usd(costs.total - self.budget.amount)} for the group "
            f"(travel {usd(costs.flights)}, hotels {usd(costs.hotels)}, food {usd(costs.food)}, "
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
        missing = [f"Couldn't find {gap}." for gap in gaps]
        return {"status": PlanStatus.FAILED, "problems": [*self.toolbox.failures, *missing]}

    def _step(self, text: str) -> None:
        with self._lock:
            self.steps.append(text)
            self.on_step(text)


def _reminder(gaps: list[str]) -> dict:
    return {
        "role": "user",
        "content": f"You are not done. Still missing: {'; '.join(gaps)}. Call the tools for these.",
    }


def _listed(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _unless_finished(next_node: str) -> Callable[[AgentState], str]:
    def route(state: AgentState) -> str:
        if not state["status"]:
            return next_node
        return "ready" if state["plan"] else END

    return route


def _after_review(state: AgentState) -> str:
    if state["approval"] in (Approval.APPROVED, Approval.CANCELLED):
        return END
    return "ready" if state["status"] else "plan"


def _same_plan(one: PlanDraft, other: PlanDraft) -> bool:
    """True if nothing but the summary differs."""
    return one.model_dump(exclude={"summary"}) == other.model_dump(exclude={"summary"})
