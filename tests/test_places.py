"""The user swaps restaurants and sights in the day plan."""

from datetime import date

import httpx
import pytest
import test_google_travel as google
from test_google_travel import PARK, WEB, ZOO, PricingLLM, SerpApi, visiting

from wandergraph import cli
from wandergraph.agent import PlanningSession, PlanStatus
from wandergraph.review import MAX_REVISIONS, Decision
from wandergraph.schemas import TripRequest
from wandergraph.travel_options import Place

MONDAY = date(2027, 1, 11)
DAYS = ["monday", "tuesday", "wednesday", "thursday"]


def place(title, hours, **more) -> dict:
    return {"title": title, "operating_hours": dict.fromkeys(DAYS, hours)} | more


MUSEUM = place("Art Museum", "10 AM\u20136 PM", website="https://zoo.example/")
NIGHT_SHOW = place("Night Show", "7\u201311 PM")
CLOSED = place("Shut Gallery", "Closed")
CAFE = place("Good Cafe", "11 AM\u201310 PM", rating=4.2)
BETTER = place("Better Cafe", "11 AM\u201310 PM", rating=4.8)


@pytest.mark.parametrize(
    ("hours", "expected"),
    [
        ("10 AM\u20135 PM", "morning afternoon"),
        ("6\u201310 PM", "evening"),
        ("11 AM\u20133 PM, 6\u201310 PM", "morning afternoon evening"),
        ("12\u20133:30 PM", "afternoon"),
        ("7 PM\u20132 AM", "evening"),
        ("11:30 AM\u201312 AM", "morning afternoon evening"),
        ("5\u20137 AM", ""),
        ("10 AM\u20135 PM (Holiday might affect these hours)", "morning afternoon"),
        ("Closed", ""),
        ("Open 24 hours", "morning afternoon evening"),
        ("", "morning afternoon evening"),  # unknown, so not ruled out
    ],
)
def test_opening_hours(hours, expected):
    somewhere = Place(name="X", hours={"monday": hours} if hours else {})
    parts = ("morning", "afternoon", "evening")
    assert " ".join(part for part in parts if somewhere.is_open(MONDAY, part)) == expected


class Service(SerpApi):
    """Finds different places for restaurants and for sights."""

    def __call__(self, request):
        params = request.url.params
        if params.get("engine") == "google_maps" and "restaurants" in params["q"]:
            self.searches.append(dict(params))
            return httpx.Response(200, json={"local_results": [CAFE, BETTER]})
        return super().__call__(request)


@pytest.fixture
def started(tmp_path, monkeypatch):
    monkeypatch.setattr("wandergraph.live_data.time.sleep", lambda seconds: None)
    service = Service(places=[ZOO, PARK, MUSEUM, NIGHT_SHOW, CLOSED], web=WEB)
    source = google.provider(service, tmp_path)
    trip = TripRequest(
        origin="Chennai",
        destinations=["Singapore"],
        travel_month="2027-01",
        start_date=google.START,
        duration_days=4,
        travelers=2,
    )
    first = visiting("Merlion Park")
    meal = (
        first.days[2]
        .activities[0]
        .model_copy(update={"kind": "meal", "place": "Good Cafe", "description": "Lunch."})
    )
    first.days[2].activities.append(meal)
    llm = PricingLLM(google.CALLS, [first])
    session = PlanningSession(trip, llm, source, source._client, google.TODAY)
    return session, session.start(), llm, service


def group(result, title):
    return next(g for g in result.choices if g.kind == "place" and title in g.title)


def names(result, title):
    return [choice.option.name for choice in group(result, title).choices]


def test_only_unused_places_open_at_that_time_are_offered(started):
    _, result, _, _ = started
    # Not the show, which is in the evening, or the gallery, which is closed.
    assert names(result, "Day 2 afternoon, activity") == [
        "Merlion Park",
        "Singapore Zoo",
        "Art Museum",
    ]
    assert names(result, "Day 3 afternoon, meal") == ["Good Cafe", "Better Cafe"]
    assert not any("Day 1" in g.title for g in result.choices)  # not there yet


def test_a_new_sight_gets_its_ticket_price(started):
    session, before, llm, service = started
    zoo = group(before, "Day 2").choices[1]
    assert zoo.cost_change is None  # not known until it is looked up
    web_searches = [s["q"] for s in service.searches if s["engine"] == "google"]
    after = session.decide(Decision(action="pick", choice=zoo.key))
    assert after.status is PlanStatus.PLANNED
    item = after.plan.days[1].activities[0]
    assert (item.place, item.description) == ("Singapore Zoo", "Visit Singapore Zoo.")
    assert after.plan.costs.activities - before.plan.costs.activities == 2 * 40
    assert after.plan.days[2:] == before.plan.days[2:]
    assert after.revisions_left == MAX_REVISIONS
    assert len(llm.briefs) == 1  # the plan was not rewritten
    new = [s["q"] for s in service.searches if s["engine"] == "google"][len(web_searches) :]
    assert new == ["Singapore Zoo Singapore ticket price adult"]
    # Going back costs nothing, and the change is now known.
    park = next(c for c in group(after, "Day 2").choices if c.option.name == "Merlion Park")
    assert park.cost_change == -80


def test_a_restaurant_swap_is_free(started):
    session, before, _, service = started
    searches = len(service.searches)
    better = group(before, "meal").choices[1]
    after = session.decide(Decision(action="pick", choice=better.key))
    assert after.plan.days[2].activities[1].description == "Eat at Better Cafe."
    assert after.plan.costs == before.plan.costs
    assert len(service.searches) == searches


def test_swapping_in_the_terminal(started, monkeypatch, capsys):
    _, result, _, _ = started
    assert "Type swap" in cli.format_result(result)
    meal = [g.title for g in result.choices if g.kind == "place"].index("Day 3 afternoon, meal")
    # Go back once, then choose the meal. A wrong number is asked for again.
    answers = iter(["swap", "", "swap", "99", str(meal + 1), "1"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    decision = cli._ask_decision(result)
    assert decision.choice == group(result, "meal").choices[1].key
    assert "Better Cafe, rated 4.8" in capsys.readouterr().out
