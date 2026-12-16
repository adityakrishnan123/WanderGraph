"""Run the whole agent graph offline, with a scripted LLM and fake web services."""

import json
import threading
from datetime import date
from decimal import Decimal

import httpx
import pytest

from wandergraph import live_data
from wandergraph.agent import (
    MAX_PLAN_ATTEMPTS,
    MAX_STAY_TURNS,
    MAX_TRAVEL_TURNS,
    PlanStatus,
    plan_trip,
)
from wandergraph.cli import format_result
from wandergraph.llm import LLMOutputError
from wandergraph.planning import PlanDraft
from wandergraph.schemas import LLMUsage, TripRequest
from wandergraph.travel_options import SampleTravelProvider

TODAY = date(2026, 12, 13)

OUT = ("search_flights", "Mumbai IN Denpasar ID 2027-06-01")
BACK = ("search_flights", "Denpasar ID Mumbai IN 2027-06-03")
HOTELS = ("search_hotels", "Bali Denpasar ID 2027-06-01 2027-06-03")
WEATHER = ("get_weather", "Denpasar ID")
FIELDS = {
    "search_flights": [
        "from_city",
        "from_country_code",
        "to_city",
        "to_country_code",
        "travel_date",
    ],
    "search_hotels": ["destination", "city", "country_code", "check_in", "check_out"],
    "get_weather": ["city", "country_code"],
}


def request(**changes) -> TripRequest:
    values = {
        "origin": "Mumbai",
        "destinations": ["Bali"],
        "travel_month": "2027-06",
        "duration_days": 3,
        "travelers": 2,
        "total_budget": {"amount": 200_000, "currency": "INR"},
    }
    return TripRequest(**(values | changes))


def draft(**changes) -> PlanDraft:
    """A valid plan. F1 and F3 are the cheap flights, H1 is the cheap hotel."""
    values = {
        "summary": "Three days in Bali, flying with F1.",
        "flight_ids": ["F1", "F3"],
        "stays": [{"hotel_id": "H1", "nights": 2}],
        "days": [
            {
                "day": number,
                "city": "Denpasar",
                "activities": [
                    item("activity", "Temple visit", 10),
                    item("travel", "Flight home (F3)", 500),
                    item("meal", "Dinner", 40),
                ],
                "estimated_food_usd_per_person": 20,
            }
            for number in (1, 2, 3)
        ],
    }
    return PlanDraft(**(values | changes))


def item(kind, description, cost) -> dict:
    return {
        "time_of_day": "morning",
        "kind": kind,
        "place": "",
        "description": description,
        "estimated_usd_per_person": cost,
    }


class ScriptedLLM:
    """Replays research turns and drafts. The last of each repeats for as long as needed.

    Each turn's calls go to the agent offered that tool: the travel agent or a hotel agent. A
    turn left empty by this is skipped, unless it was empty to begin with, which means "done".
    Hotel agents for different destinations can be given their own turns with `stays`.
    """

    def __init__(self, turns, drafts=(), stays=None):
        self.scripts = {
            tool: _calls_to(tool, turns) for tool in ("search_flights", "search_hotels")
        }
        self.stays = {name: list(script) for name, script in (stays or {}).items()}
        self.drafts = list(drafts)
        self.chats = []  # every agent's, in order
        self.stay_chats = []
        self.tools_seen = []
        self.briefs = []
        self._lock = threading.Lock()

    def chat(self, messages, tools):
        (tool,) = [spec["function"]["name"] for spec in tools]
        with self._lock:
            self.chats.append(list(messages))  # the hotel agents add to theirs
            self.tools_seen.append(tools)
            script = self.scripts[tool]
            if tool == "search_hotels":
                self.stay_chats.append(list(messages))
                destination = json.loads(messages[1]["content"])["destination"]
                script = self.stays.get(destination, script)
            turn = script.pop(0) if len(script) > 1 else script[0]
        reply = {"role": "assistant", "content": "" if turn else "done"}
        if turn:
            reply["tool_calls"] = [tool_call(i, *call) for i, call in enumerate(turn)]
        return reply, LLMUsage(attempts=1)

    def complete(self, schema, system, user, max_tokens=0):
        self.briefs.append(json.loads(user))
        reply = self.drafts.pop(0) if len(self.drafts) > 1 else self.drafts[0]
        if isinstance(reply, Exception):
            raise reply
        return reply, LLMUsage(attempts=1)


def _calls_to(tool, turns) -> list[list]:
    script = []
    for turn in turns:
        calls = [call for call in turn if call[0] == tool]
        if calls or not turn:
            script.append(calls)
    return script or [[]]


def tool_call(number, name, values) -> dict:
    arguments = json.dumps(dict(zip(FIELDS[name], values.split(), strict=True)))
    return {
        "id": f"call_{number}",
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def web(request: httpx.Request) -> httpx.Response:
    if request.url.host == "open.er-api.com":
        return httpx.Response(200, json={"rates": {"INR": 90}})
    daily = {
        "temperature_2m_max": [30, 32],
        "temperature_2m_min": [24, None],
        "precipitation_sum": [0, 5],
    }
    return httpx.Response(200, json={"daily": daily})


def run(llm, trip=None, handler=web):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return plan_trip(trip or request(), llm, SampleTravelProvider(), client, TODAY)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(live_data.time, "sleep", lambda seconds: None)


RESEARCHED = [[OUT, BACK, HOTELS, WEATHER], []]


def test_plans_a_trip():
    llm = ScriptedLLM(RESEARCHED, [draft()])
    result = run(llm)

    assert result.status is PlanStatus.PLANNED
    assert result.usage.attempts == 4  # travel 2, hotels 1, plan 1
    assert llm.briefs[0]["weather"][0]["rainy_days"] == 1
    text = format_result(result)
    assert "DAY 3 (Thu 03 Jun): Denpasar" in text
    assert "sample data" in text


def test_costs_are_calculated_in_code_without_double_counting():
    costs = run(ScriptedLLM(RESEARCHED, [draft()])).plan.costs
    assert costs.currency == "INR"
    assert costs.food == Decimal(20 * 3 * 2 * 90)
    # The flight and dinner listed as day items don't count again as activities.
    assert costs.activities == Decimal(10 * 3 * 2 * 90)


def test_internal_ids_are_removed_from_the_text():
    plan = run(ScriptedLLM(RESEARCHED, [draft()])).plan
    assert plan.summary == "Three days in Bali, flying with Sample Saver (1 stop)."
    assert plan.days[0].activities[1].description == "Flight home"


def test_incomplete_research_is_sent_back():
    """The live agent once forgot the return flight from Bali."""
    llm = ScriptedLLM([[OUT, HOTELS], [], [BACK], []], [draft()])
    result = run(llm)
    assert result.status is PlanStatus.PLANNED
    assert "flights back to Mumbai" in llm.chats[2][-1]["content"]


def test_tool_errors_are_returned_to_the_agent():
    llm = ScriptedLLM(
        [[("search_hotels", "Bali Bali ID 2027-06-01 2027-06-03")], *RESEARCHED], [draft()]
    )
    assert run(llm).status is PlanStatus.PLANNED
    assert "use its main city" in llm.stay_chats[1][-1]["content"]


def test_travel_agent_stops_at_its_limit():
    llm = ScriptedLLM([[OUT]])
    result = run(llm)
    assert result.status is PlanStatus.FAILED
    assert len(llm.chats) == MAX_TRAVEL_TURNS
    assert "Couldn't find flights back to Mumbai on 2027-06-03." in result.problems
    assert "couldn't plan" in format_result(result)


def test_hotel_agent_stops_at_its_limit():
    llm = ScriptedLLM([[OUT, BACK], []], stays={"Bali": [[]]})
    result = run(llm)
    assert result.status is PlanStatus.FAILED
    assert len(llm.stay_chats) == MAX_STAY_TURNS
    assert "hotels for Bali" in llm.stay_chats[1][-1]["content"]
    assert "Couldn't find hotels for Bali." in result.problems


def test_hotels_are_searched_after_the_travel():
    llm = ScriptedLLM(RESEARCHED, [draft()])
    run(llm)
    travel = json.loads(llm.stay_chats[0][1]["content"])["travel_found"]
    assert {leg["id"] for leg in travel} == {"F1", "F2", "F3", "F4"}
    assert [spec["function"]["name"] for spec in llm.tools_seen[0]] == ["search_flights"]


class BarrierLLM(ScriptedLLM):
    """Hotel agents wait for each other, so this only finishes if they run at the same time."""

    def __init__(self, *args, agents, **kwargs):
        super().__init__(*args, **kwargs)
        self.barrier = threading.Barrier(agents, timeout=5)
        self.waited = set()

    def chat(self, messages, tools):
        if tools[0]["function"]["name"] == "search_hotels":
            destination = json.loads(messages[1]["content"])["destination"]
            if destination not in self.waited:
                self.waited.add(destination)
                self.barrier.wait()  # raises BrokenBarrierError if the agents run one by one
        return super().chat(messages, tools)


def test_hotel_agents_run_at_the_same_time():
    trip = request(destinations=["Bali", "Singapore"], duration_days=5)
    middle = ("search_flights", "Denpasar ID Singapore SG 2027-06-03")
    back = ("search_flights", "Singapore SG Mumbai IN 2027-06-05")
    stays = {
        "Bali": [[("search_hotels", "Bali Denpasar ID 2027-06-01 2027-06-03")], []],
        "Singapore": [[("search_hotels", "Singapore Singapore SG 2027-06-03 2027-06-05")], []],
    }
    llm = BarrierLLM([[OUT, middle, back], []], [draft()], stays=stays, agents=2)
    result = run(llm, trip)

    assert llm.waited == {"Bali", "Singapore"}
    hotels = llm.briefs[0]["hotels"]
    assert {hotel["destination"] for hotel in hotels} == {"Bali", "Singapore"}
    assert len({hotel["id"] for hotel in hotels}) == 6  # no id was given out twice
    assert {w["city"] for w in llm.briefs[0]["weather"]} == {"Denpasar, ID", "Singapore, SG"}
    assert "Hotel agents: searching Bali and Singapore at the same time" in result.steps


def test_invalid_plan_is_sent_back_with_the_reason():
    bad = draft(stays=[{"hotel_id": "H1", "nights": 5}])
    llm = ScriptedLLM(RESEARCHED, [bad, draft()])
    assert run(llm).status is PlanStatus.PLANNED
    assert llm.briefs[1]["problems_to_fix"] == [
        "After F1 you are in Denpasar, ID from 2027-06-01 to 2027-06-03, "
        "so hotels there need 2 nights."
    ]


def test_invalid_plans_are_never_returned():
    llm = ScriptedLLM(RESEARCHED, [draft(flight_ids=["F1"])])
    result = run(llm)
    assert result.status is PlanStatus.FAILED
    assert result.plan is None
    assert len(llm.briefs) == MAX_PLAN_ATTEMPTS


def test_over_budget_plan_is_revised():
    expensive = draft(stays=[{"hotel_id": "H3", "nights": 2}])
    trip = request(total_budget={"amount": 110_000, "currency": "INR"})
    llm = ScriptedLLM(RESEARCHED, [expensive, draft()])
    result = run(llm, trip)
    assert result.status is PlanStatus.PLANNED
    assert "Over budget" in llm.briefs[1]["problems_to_fix"][0]


def test_impossible_budget_is_explained_without_retrying():
    trip = request(total_budget={"amount": 9_000, "currency": "INR"})
    llm = ScriptedLLM(RESEARCHED, [draft()])
    result = run(llm, trip)
    assert result.status is PlanStatus.OVER_BUDGET
    assert len(llm.briefs) == 1
    assert "Even the cheapest" in result.problems[1]
    assert "OVER YOUR BUDGET" in format_result(result)


def test_over_budget_plan_is_kept_if_a_later_attempt_breaks():
    trip = request(total_budget={"amount": 88_000, "currency": "INR"})
    expensive = draft(stays=[{"hotel_id": "H3", "nights": 2}])
    llm = ScriptedLLM(RESEARCHED, [expensive, LLMOutputError("bad", LLMUsage(attempts=2))])
    result = run(llm, trip)
    assert result.status is PlanStatus.OVER_BUDGET
    assert result.plan is not None


def test_unavailable_services_do_not_stop_planning():
    result = run(ScriptedLLM(RESEARCHED, [draft()]), handler=lambda request: httpx.Response(503))
    assert result.status is PlanStatus.PLANNED
    assert result.plan.costs.currency == "USD"
    assert any("budget was not checked" in note for note in result.notes)


def test_day_trip_needs_no_hotel():
    trip = request(duration_days=1)
    back = ("search_flights", "Denpasar ID Mumbai IN 2027-06-01")
    llm = ScriptedLLM([[OUT, back], []], [draft(stays=[], days=draft().days[:1])])
    assert run(llm, trip).status is PlanStatus.PLANNED


def test_weather_is_looked_up_in_code():
    """The live agent skipped weather in 5 of 8 trips, so code looks it up instead."""
    llm = ScriptedLLM([[OUT, BACK, HOTELS], []], [draft()])
    result = run(llm)
    assert [weather["city"] for weather in llm.briefs[0]["weather"]] == ["Denpasar, ID"]
    assert "Checked the usual weather in Denpasar, ID" in result.steps
