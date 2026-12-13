"""The web page's server, with a scripted LLM and sample travel data."""

import time

import pytest
from fastapi.testclient import TestClient
from test_agent import ScriptedLLM, item, web

from wandergraph import explore, views
from wandergraph import web as server
from wandergraph.config import Settings
from wandergraph.llm import LLMUnavailableError
from wandergraph.planning import PlanDraft
from wandergraph.schemas import LLMUsage, TripDraft
from wandergraph.travel_options import SampleTravelProvider

MESSAGE = "3 days in Singapore from Chennai in March for 2 people, 2 lakh rupees"
CALLS = [
    [
        ("search_flights", "Chennai IN Singapore SG {year}-03-01"),
        ("search_flights", "Singapore SG Chennai IN {year}-03-03"),
        ("search_hotels", "Singapore Singapore SG {year}-03-01 {year}-03-03"),
        ("get_weather", "Singapore SG"),
    ],
    [],
]


def trip_draft(**changes) -> TripDraft:
    usual = {
        "is_trip_request": True,
        "origin": "Chennai",
        "destinations": ["Singapore"],
        "start_date": None,
        "end_date": None,
        "travel_month": 3,
        "travel_year": None,
        "duration_days": 3,
        "travelers": 2,
        "budget_text": "2 lakh rupees",
        "budget_scope": "total",
        "dietary_needs": [],
        "interests": [],
        "tampering_text": [],
    }
    return TripDraft(**usual | changes)


def plan_draft() -> PlanDraft:
    days = [
        {
            "day": number,
            "city": "Singapore",
            "activities": [item("activity", "Zoo", 20)],
            "estimated_food_usd_per_person": 20,
        }
        for number in (1, 2, 3)
    ]
    return PlanDraft(
        summary="Three days in Singapore.",
        flight_ids=["F1", "F3"],
        stays=[{"hotel_id": "H1", "nights": 2}],
        days=days,
    )


class FakeLLM(ScriptedLLM):
    def __init__(self, intakes, drafts):
        today = time.localtime()
        year = today.tm_year + (today.tm_mon > 3)
        calls = [[(name, args.format(year=year)) for name, args in turn] for turn in CALLS]
        super().__init__(calls, drafts)
        self.intakes = list(intakes)
        self.messages = []

    def complete(self, schema, system, user, max_tokens=0):
        if schema is not TripDraft:
            return super().complete(schema, system, user, max_tokens)
        self.messages.append(user)
        reply = self.intakes.pop(0) if len(self.intakes) > 1 else self.intakes[0]
        if isinstance(reply, Exception):
            raise reply
        return reply, LLMUsage(attempts=1)


@pytest.fixture
def start(monkeypatch, tmp_path):
    """Start the server and one trip. Returns the browser, the LLM and the trip's address."""

    def run(intakes=None, drafts=None, message=MESSAGE, saved=(), **settings):
        import httpx

        llm = FakeLLM(intakes or [trip_draft()], drafts or [plan_draft()])
        monkeypatch.setattr(server, "new_llm", lambda *args: llm)
        monkeypatch.setattr(server, "new_provider", lambda *args: SampleTravelProvider())
        monkeypatch.setattr(
            server, "new_client", lambda: httpx.Client(transport=httpx.MockTransport(web))
        )
        monkeypatch.setattr(server, "TRACE_FOLDER", tmp_path)
        options = Settings(_env_file=None, gemini_api_key="test-key", **settings)
        browser = TestClient(server.create_app(options))
        reply = browser.post("/api/trips", json={"message": message, "saved": list(saved)})
        assert reply.status_code == 201
        return browser, llm, f"/api/trips/{reply.json()['id']}"

    return run


def wait(browser, url) -> dict:
    for _ in range(500):
        view = browser.get(url).json()
        if view["stage"] != "working":
            return view
        time.sleep(0.01)
    raise AssertionError("The trip never stopped working.")


def test_from_request_to_approval(start):
    browser, _, url = start()
    view = wait(browser, url)
    assert view["stage"] == "plan", view
    plan = view["plan"]
    assert plan["title"] == "Chennai to Singapore"
    assert plan["total"] == pytest.approx(sum(plan["costs"].values()))
    assert (plan["currency"], plan["budget"]) == ("INR", 200000)
    assert len(plan["travel"]) == 2 and len(plan["days"]) == 3
    assert any("sample data" in note for note in plan["notes"])
    assert view["work"]["drafts"] == 1

    hotels = plan["stays"][0]["options"]
    other = next(option for option in hotels if not option["in_plan"])
    browser.post(f"{url}/decision", json={"action": "pick", "choice": other["key"]})
    after = wait(browser, url)["plan"]
    assert after["stays"][0]["name"] == other["name"]
    assert after["total"] - plan["total"] == pytest.approx(other["change"])

    browser.post(f"{url}/decision", json={"action": "approve", "accept_concerns": True})
    final = wait(browser, url)
    assert (final["stage"], final["plan"]["approval"]) == ("done", "approved")
    late = browser.post(f"{url}/decision", json={"action": "cancel"})
    assert late.status_code == 409


def test_saved_places_reach_the_planner_and_misses_are_shown(start):
    saved = [{"name": "Zoo", "kind": "sights"}, {"name": "Night Market", "kind": "restaurants"}]
    browser, llm, url = start(saved=saved)
    plan = wait(browser, url)["plan"]
    assert [place["name"] for place in llm.briefs[0]["saved_places"]] == ["Zoo", "Night Market"]
    assert plan["saved_left_out"] == ["Night Market"]
    too_many = {"message": MESSAGE, "saved": saved * 10}
    assert browser.post("/api/trips", json=too_many).status_code == 422


def test_missing_details_are_asked_for(start):
    browser, llm, url = start([trip_draft(origin=None), trip_draft()], message="Singapore in March")
    view = wait(browser, url)
    assert view["stage"] == "questions"
    asked = {question["field"] for question in view["questions"]}
    assert "origin" in asked
    browser.post(f"{url}/reply", json={"answers": {"origin": "Chennai", "made_up": "x"}})
    wait(browser, url)
    assert "origin: Chennai" in llm.messages[1]
    assert "made_up" not in llm.messages[1]


def test_assumptions_are_confirmed_and_can_be_corrected(start):
    browser, llm, url = start([trip_draft(travelers=None), trip_draft()])
    view = wait(browser, url)
    assert view["stage"] == "confirm"
    assert "1 traveller" in view["confirm"]["assumptions"][0]
    browser.post(f"{url}/reply", json={"correction": "we are 2 people"})
    assert wait(browser, url)["stage"] == "plan"
    assert "correction: we are 2 people" in llm.messages[1]


def test_real_data_needs_a_day(start):
    browser, _, url = start(serpapi_api_key="test-key")
    view = wait(browser, url)
    assert view["stage"] == "confirm" and view["confirm"]["needs_date"]
    refused = browser.post(f"{url}/reply", json={"start_date": "2020-01-01"}).json()
    assert refused["stage"] == "confirm"
    assert "from tomorrow on" in refused["error"]


def test_a_refused_decision_keeps_the_plan(start):
    browser, _, url = start()
    wait(browser, url)
    browser.post(f"{url}/decision", json={"action": "pick", "choice": "nonsense"})
    view = wait(browser, url)
    assert view["stage"] == "plan"
    assert "isn't one of the options" in view["error"]


@pytest.mark.parametrize(
    ("problem", "shown"),
    [
        (LLMUnavailableError("Gemini is busy."), "Gemini is busy."),
        (RuntimeError("secret internal detail"), "Something went wrong. Please start again."),
    ],
)
def test_problems_are_shown_without_internal_details(start, problem, shown):
    browser, _, url = start([problem])
    view = wait(browser, url)
    assert (view["stage"], view["error"]) == ("failed", shown)


def test_off_topic_requests_stop_early(start):
    browser, _, url = start([trip_draft(is_trip_request=False)])
    assert "only help with planning trips" in wait(browser, url)["error"]


def test_visitors_and_days_have_limits(start):
    browser, _, _ = start(max_trips_per_visitor_per_hour=2)
    assert browser.post("/api/trips", json={"message": MESSAGE}).status_code == 201
    refused = browser.post("/api/trips", json={"message": MESSAGE})
    assert refused.status_code == 429 and "in an hour" in refused.json()["detail"]

    browser, _, _ = start(max_trips_per_day=1)
    refused = browser.post("/api/trips", json={"message": MESSAGE})
    assert refused.status_code == 429 and "tomorrow" in refused.json()["detail"]


def test_bad_input_is_refused(start):
    browser, _, url = start()
    assert browser.post("/api/trips", json={"message": ""}).status_code == 422
    assert browser.post("/api/trips", json={"message": "x" * 5000}).status_code == 422
    assert browser.get("/api/trips/unknown").status_code == 404
    assert browser.post(f"{url}/decision", json={"action": "book"}).status_code == 422


def test_the_page_and_its_safety_headers(start):
    browser, _, _ = start()
    page = browser.get("/")
    assert page.status_code == 200 and "WanderGraph" in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert browser.get("/static/app.js").status_code == 200
    assert browser.get("/health").json() == {"ok": True}
    assert "innerHTML" not in browser.get("/static/app.js").text


def test_only_web_addresses_become_links():
    assert explore.web_link("https://example.com") == "https://example.com"
    assert explore.web_link("javascript:alert(1)") == ""


def test_steps_are_written_for_people():
    call = 'search_flights {"from_city": "Chennai", "to_city": "Goa", "travel_date": "2027-01-10"}'
    assert views.step_view(call) == "Searching travel from Chennai to Goa on 2027-01-10"
    assert views.step_view(f"{call} -> No flights.").endswith("It didn't work: No flights.")
    assert views.step_view("The plan passed every check") == "The plan passed every check"
