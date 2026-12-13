"""Real flights and hotels, with SerpApi's answers replayed offline."""

import json
from datetime import date
from decimal import Decimal

import httpx
import pytest
from pydantic import SecretStr
from test_agent import ScriptedLLM, item

from wandergraph import cli, live_data
from wandergraph.agent import PlanningSession, PlanStatus
from wandergraph.google_travel import MAX_SEARCHES_PER_TRIP, SerpApiProvider
from wandergraph.live_data import DataUnavailableError
from wandergraph.places import airports_near, find_city, is_in
from wandergraph.planning import PlanDraft
from wandergraph.schemas import TripRequest
from wandergraph.tools import Toolbox

TODAY = date(2026, 12, 13)
START, END = date(2027, 1, 10), date(2027, 1, 13)
CHENNAI, SINGAPORE = find_city("Chennai", "IN"), find_city("Singapore", "SG")


def flight(number, departs, arrives, price=322, start="MAA", end="SIN") -> dict:
    leg = {
        "departure_airport": {"id": start, "time": departs},
        "arrival_airport": {"id": end, "time": arrives},
        "airline": "Scoot",
        "flight_number": number,
    }
    return {"flights": [leg], "total_duration": 255, "price": price}


OVERNIGHT = flight("TR 779", "2027-01-10 23:50", "2027-01-11 06:35")
BY_DAY = flight("IX 630", "2027-01-10 13:10", "2027-01-10 20:00", 486)
BACK = flight("TR 778", "2027-01-13 20:00", "2027-01-13 22:00", 300, "SIN", "MAA")


def hotel(name, price, rating=4.2, latitude=1.28, **changes) -> dict:
    return {
        "type": "hotel",
        "name": name,
        "gps_coordinates": {"latitude": latitude, "longitude": 103.84},
        "rate_per_night": {"extracted_lowest": price},
        "overall_rating": rating,
    } | changes


HOTELS = [hotel("Cheap", 60), hotel("Middle", 110), hotel("Grand", 250, 4.8)]


class SerpApi:
    """Answers like SerpApi and counts the searches."""

    def __init__(self, out=(OVERNIGHT, BY_DAY), back=(BACK,), hotels=HOTELS, reply=None):
        self.out, self.back, self.hotels, self.reply = out, back, hotels, reply
        self.searches = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host != "serpapi.com":
            return httpx.Response(503)
        params = dict(request.url.params)
        self.searches.append(params)
        if self.reply:
            return self.reply
        if params["engine"] == "google_hotels":
            return httpx.Response(200, json={"properties": self.hotels})
        found = self.out if params["departure_id"] == "MAA" else self.back
        return httpx.Response(200, json={"best_flights": list(found)})


def provider(service, tmp_path) -> SerpApiProvider:
    client = httpx.Client(transport=httpx.MockTransport(service))
    return SerpApiProvider(SecretStr("secret-key"), client, tmp_path)


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(live_data.time, "sleep", lambda seconds: None)


def test_group_price_is_split_per_person(tmp_path):
    """Google's price covers everyone. The same flight costs 161 for one person."""
    service = SerpApi()
    found = provider(service, tmp_path).flights(CHENNAI, SINGAPORE, START, 2)
    assert found[0].name == "Scoot TR 779"
    assert found[0].price_usd == Decimal("161.00")
    assert service.searches[0]["outbound_date"] == "2027-01-10"


def test_results_without_a_price_are_skipped(tmp_path):
    unpriced = {key: value for key, value in OVERNIGHT.items() if key != "price"}
    found = provider(SerpApi(out=(unpriced, BY_DAY)), tmp_path)
    assert [f.name for f in found.flights(CHENNAI, SINGAPORE, START, 1)] == ["Scoot IX 630"]


def test_hotels_are_filtered_and_spread_over_prices(tmp_path):
    hotels = [
        *HOTELS,
        hotel("Badly rated", 20, 2.9),
        hotel("In another Singapore", 30, latitude=40.0),
        hotel("Flat", 25, type="vacation rental"),
        hotel("No price", 0, rate_per_night={}),
    ]
    found = provider(SerpApi(hotels=hotels), tmp_path).hotels(SINGAPORE, START, END, 2)
    assert [(h.name, h.tier) for h in found] == [
        ("Cheap", "budget"),
        ("Middle", "mid-range"),
        ("Grand", "comfort"),
    ]


def test_results_are_kept_without_the_key(tmp_path):
    service = SerpApi()
    first = provider(service, tmp_path).flights(CHENNAI, SINGAPORE, START, 2)
    again = provider(service, tmp_path).flights(CHENNAI, SINGAPORE, START, 2)
    assert first == again
    assert len(service.searches) == 1
    assert all("secret-key" not in file.read_text("utf-8") for file in tmp_path.iterdir())


def test_searches_are_limited(tmp_path):
    service = SerpApi()
    source = provider(service, tmp_path)
    for day in range(1, MAX_SEARCHES_PER_TRIP + 1):
        source.flights(CHENNAI, SINGAPORE, date(2027, 1, day), 1)
    with pytest.raises(DataUnavailableError, match="used all"):
        source.flights(CHENNAI, SINGAPORE, date(2027, 2, 1), 1)
    assert len(service.searches) == MAX_SEARCHES_PER_TRIP


def test_failures_do_not_reveal_the_key(tmp_path):
    source = provider(SerpApi(reply=httpx.Response(401)), tmp_path)
    with pytest.raises(DataUnavailableError) as caught:
        source.flights(CHENNAI, SINGAPORE, START, 1)
    assert "secret-key" not in str(caught.value)


def test_short_trips_go_by_road_without_a_search(tmp_path):
    service = SerpApi()
    mumbai, pune = find_city("Mumbai", "IN"), find_city("Pune", "IN")
    (ride,) = provider(service, tmp_path).flights(mumbai, pune, START, 1)
    assert ride.mode == "road" and not ride.is_live
    assert service.searches == []


def test_airports():
    assert airports_near(find_city("London", "GB"))[0] == "LHR"
    assert "GOI" in airports_near(find_city("Goa", "IN"))
    assert airports_near(SINGAPORE) == ["SIN", "XSP"]  # not Johor Bahru, across the border


# Whole trips

CALLS = [
    [
        ("search_flights", "Chennai IN Singapore SG 2027-01-10"),
        ("search_flights", "Singapore SG Chennai IN 2027-01-13"),
        ("search_hotels", "Singapore Singapore SG 2027-01-11 2027-01-13"),
    ],
    [],
]


def draft(nights=2, first_activity_day=2, part="afternoon") -> PlanDraft:
    """Fly overnight with F1, the cheapest, so the hotel starts on 11 January."""
    days = []
    for number in (1, 2, 3, 4):
        activity = item("activity", "Zoo", 30) | {"time_of_day": part}
        rest = item("travel", "On the way", 0)
        days.append(
            {
                "day": number,
                "city": "Singapore",
                "activities": [activity if first_activity_day <= number < 4 else rest],
                "estimated_food_usd_per_person": 20,
            }
        )
    return PlanDraft(
        summary="Four days in Singapore.",
        flight_ids=["F1", "F3"],
        stays=[{"hotel_id": "H1", "nights": nights}],
        days=days,
    )


def plan(tmp_path, *drafts, service=None):
    trip = TripRequest(
        origin="Chennai",
        destinations=["Singapore"],
        travel_month="2027-01",
        start_date=START,
        duration_days=4,
        travelers=2,
    )
    source = provider(service or SerpApi(), tmp_path)
    llm = ScriptedLLM(CALLS, drafts)
    return PlanningSession(trip, llm, source, source._client, TODAY).start(), llm


def test_an_overnight_flight_needs_one_hotel_night_less(tmp_path):
    result, llm = plan(tmp_path, draft(nights=3), draft(nights=2))
    assert "need 2 nights" in llm.briefs[1]["problems_to_fix"][0]
    assert result.status is PlanStatus.PLANNED
    (stay,) = result.plan.stays
    assert (stay.check_in, stay.check_out) == (date(2027, 1, 11), END)
    assert result.plan.costs.hotels == 2 * 60

    text = cli.format_result(result)
    assert "MAA 10 Jan 23:50 to SIN 11 Jan 06:35" in text
    assert "real results from Google" in text
    assert "sample" not in text.casefold()


@pytest.mark.parametrize(("day", "part"), [(1, "afternoon"), (2, "morning")])
def test_no_activity_before_landing(tmp_path, day, part):
    """F1 lands at 06:35 on day 2. A morning activity is still fine then."""
    _, llm = plan(tmp_path, draft(first_activity_day=day, part=part), draft())
    assert len(llm.briefs) == (2 if day == 1 else 1)
    if day == 1:
        assert "lands at 2027-01-11 06:35" in llm.briefs[1]["problems_to_fix"][0]


def test_a_price_for_other_nights_is_a_concern(tmp_path, monkeypatch):
    other_nights = ("search_hotels", "Singapore Singapore SG 2027-01-10 2027-01-13")
    monkeypatch.setattr(f"{__name__}.CALLS", [[*CALLS[0][:2], other_nights], []])
    result, _ = plan(tmp_path, draft())
    assert any("but you stay from 2027-01-11" in concern for concern in result.concerns)


def test_a_failed_search_never_turns_into_sample_data(tmp_path):
    result, _ = plan(tmp_path, draft(), service=SerpApi(reply=httpx.Response(401)))
    assert result.status is PlanStatus.FAILED
    assert result.plan is None
    assert "search failed" in result.problems[0]


def test_an_overnight_flight_home_is_a_concern(tmp_path):
    late = flight("TR 1", "2027-01-13 22:00", "2027-01-14 01:00", 300, "SIN", "MAA")
    result, _ = plan(tmp_path, draft(), service=SerpApi(back=(late,)))
    assert any("the day after the trip ends" in concern for concern in result.concerns)


def test_a_dorm_bed_price_is_a_concern(tmp_path):
    result, _ = plan(tmp_path, draft(), service=SerpApi(hotels=[hotel("Hostel", 3)]))
    assert any("shared dorm" in concern for concern in result.concerns)


def test_the_destination_cannot_be_swapped(tmp_path):
    """The live agent once planned five days in Chandigarh for someone who asked for Manali."""
    trip = month_only().model_copy(update={"destinations": ["Manali"]})
    service = SerpApi()
    source = provider(service, tmp_path)
    box = Toolbox(trip, source, source._client, TODAY)
    args = {"destination": "Manali", "city": "Chandigarh", "country_code": "IN"}
    dates = {"check_in": "2027-01-01", "check_out": "2027-01-04"}
    assert "Search in Manali itself" in box.run("search_hotels", json.dumps(args | dates))["error"]
    assert service.searches == []


@pytest.mark.parametrize(
    ("city", "code", "destination", "expected"),
    [
        ("Hanoi", "VN", "Vietnam", True),
        ("New Delhi", "IN", "Delhi", True),
        ("Chandigarh", "IN", "Manali", False),
        ("Denpasar", "ID", "Bali", None),
    ],
)
def test_whether_a_city_is_in_the_destination(city, code, destination, expected):
    assert is_in(find_city(city, code), destination) is expected


# Asking for the date


def month_only() -> TripRequest:
    return TripRequest(
        origin="Chennai",
        destinations=["Singapore"],
        travel_month="2027-01",
        duration_days=4,
        travelers=2,
    )


def test_the_exact_day_is_asked_for(monkeypatch):
    answers = iter(["31st", "40", "2026-12-01", "2028-01-01", "10"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    assert cli._with_exact_date(month_only(), TODAY).start_date == START


def test_a_date_in_the_request_is_not_asked_for_again():
    trip = month_only().model_copy(update={"start_date": START})
    assert cli._with_exact_date(trip, TODAY) == trip
