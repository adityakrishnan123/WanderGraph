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
from wandergraph.prices import PriceReadings
from wandergraph.schemas import LLMUsage, TripRequest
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

    def __init__(
        self,
        out=(OVERNIGHT, BY_DAY),
        back=(BACK,),
        hotels=HOTELS,
        reply=None,
        directions=(),
        places=(),
        web=(),
    ):
        self.out, self.back, self.hotels, self.reply = out, back, hotels, reply
        self.others = {
            "google_maps_directions": {"directions": list(directions)},
            "google_maps": {"local_results": list(places)},
            "google": {"organic_results": list(web)},
        }
        self.searches = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.host == "open.er-api.com":
            return httpx.Response(200, json={"rates": {"INR": 100, "SGD": 1.25}})
        if request.url.host != "serpapi.com":
            return httpx.Response(503)
        params = dict(request.url.params)
        self.searches.append(params)
        if self.reply:
            return self.reply
        if params["engine"] == "google_hotels":
            return httpx.Response(200, json={"properties": self.hotels})
        if params["engine"] in self.others:
            return httpx.Response(200, json=self.others[params["engine"]])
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


MUMBAI, PUNE = find_city("Mumbai", "IN"), find_city("Pune", "IN")


def ride(title, operator, stop, at, minutes) -> dict:
    return {
        "travel_mode": "Transit",
        "title": title,
        "duration": minutes * 60,
        "start_stop": {"name": stop, "time": at},
        "service_run_by": {"name": operator, "link": f"https://{operator.lower()}.example/"},
    }


def journey(starts, minutes, *rides) -> dict:
    walk = {"travel_mode": "Walking", "title": "Walk", "duration": 300}
    return {"start_time": starts, "duration": minutes * 60, "trips": [walk, *rides]}


METRO = ride("Line 1", "Metro", "Andheri", "8:05 AM", 20)
TRAIN = ride("11301 Udyan Express", "Railways", "Dadar", "8:40\u202fAM", 180)
BUS = ride("Mumbai - Pune", "Zingbus", "Sion", "11:30 PM", 240)


def test_trains_and_buses_with_times(tmp_path):
    service = SerpApi(
        directions=[
            journey("8:00\u202fAM", 230, METRO, TRAIN),
            journey("8:10 AM", 200, TRAIN),  # the same train, reached faster
            journey("11:00 PM", 300, BUS),
            journey("5:00 AM", 200, TRAIN),  # already left, so it would be the next day
            {"duration": 60, "trips": [TRAIN]},  # no start time
        ]
    )
    train, bus = provider(service, tmp_path).flights(MUMBAI, PUNE, START, 1)
    assert train.name == "Railways, 11301 Udyan Express, from Dadar at 8:40 AM"
    assert (train.mode, train.operator, train.stops) == ("transit", "Railways", 0)
    assert train.is_live and not train.price_known
    assert (bus.departs.isoformat(), bus.arrives.isoformat()) == (
        "2027-01-10T23:00:00",
        "2027-01-11T04:00:00",
    )
    assert [search["engine"] for search in service.searches] == ["google_maps_directions"]


def test_no_timetable_means_no_price(tmp_path):
    (road,) = provider(SerpApi(), tmp_path).flights(MUMBAI, PUNE, START, 1)
    assert road.mode == "road" and not road.is_live
    assert not road.price_known and road.price_usd == 0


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


# Plans with sourced prices

OPEN_DAILY = dict.fromkeys(["monday", "tuesday", "wednesday", "thursday"], "8 AM-6 PM")
ZOO = {"title": "Singapore Zoo", "website": "https://zoo.example/", "operating_hours": OPEN_DAILY}
PARK = {"title": "Merlion Park", "operating_hours": dict.fromkeys(OPEN_DAILY, "Open 24 hours")}
WEB = [
    {"title": "Zoo tickets", "link": "https://zoo.example/t", "snippet": "Adult S$50"},
    {"title": "Meals in Singapore", "link": "https://meals.example/", "snippet": "S$10 a meal"},
]


class PricingLLM(ScriptedLLM):
    """Reads one price per item from the same two web results."""

    def complete(self, schema, system, user, max_tokens=0):
        if schema is not PriceReadings:
            return super().complete(schema, system, user, max_tokens)
        prices = []
        for line in user.splitlines():
            if line.startswith("ITEM"):
                number = int(line.split()[1].rstrip(":"))
                found = (2, 10, "S$10 a meal") if "meal" in line else (1, 50, "Adult S$50")
                values = dict(zip(("result", "amount", "quote"), found, strict=True))
                prices.append({"item": number, "currency": "SGD"} | values)
        return PriceReadings(prices=prices), LLMUsage(attempts=1)


def priced_plan(tmp_path, monkeypatch, *drafts, **service):
    monkeypatch.setattr(f"{__name__}.ScriptedLLM", PricingLLM)
    return plan(tmp_path, *drafts, service=SerpApi(places=[ZOO, PARK], **service))


def visiting(*places, text="See animals") -> PlanDraft:
    trip = draft().model_dump()
    for day, place in zip(trip["days"][1:], places, strict=False):
        day["activities"][0] |= {"kind": "activity", "place": place, "description": text}
    return PlanDraft.model_validate(trip)


def test_totals_use_sourced_prices_and_not_the_estimates(tmp_path, monkeypatch):
    result, _ = priced_plan(
        tmp_path, monkeypatch, visiting("Singapore Zoo", "Merlion Park"), web=WEB
    )
    assert result.status is PlanStatus.PLANNED
    # In USD for two people: a ticket is 40 and a meal is 8. The park never closes, so it's free.
    assert result.plan.costs.activities == 2 * 40
    assert result.plan.costs.food == 2 * 4 * 3 * 8
    assert result.plan.unpriced == []
    text = cli.format_result(result)
    assert "See animals (Singapore Zoo)" in text
    assert "50.0 SGD (official, used in the total): https://zoo.example/t" in text
    assert "10.0 SGD (unofficial, used in the total): https://meals.example/" in text
    assert "AI estimates" not in text


def test_a_missing_price_is_a_concern_and_is_not_guessed(tmp_path, monkeypatch):
    result, _ = priced_plan(tmp_path, monkeypatch, visiting("Singapore Zoo"))
    assert result.plan.costs.activities == result.plan.costs.food == 0
    concern = next(c for c in result.concerns if c.startswith("No price was found"))
    assert "Singapore Zoo" in concern and "meal" in concern


def test_closed_places_and_unsourced_prices_are_sent_back(tmp_path, monkeypatch):
    closed = ZOO | {"operating_hours": OPEN_DAILY | {"monday": "Closed"}}
    monkeypatch.setattr(f"{__name__}.ZOO", closed)
    bad = visiting("Singapore Zoo", text="Tickets cost S$20")
    _, llm = priced_plan(tmp_path, monkeypatch, bad, visiting("Merlion Park"), web=WEB)
    problems = " ".join(llm.briefs[1]["problems_to_fix"])
    assert "Singapore Zoo is not open on day 2 afternoon" in problems
    assert "every other price" in problems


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


@pytest.mark.parametrize("second_search_works", [True, False])
def test_a_price_for_other_nights_is_searched_again(tmp_path, monkeypatch, second_search_works):
    other_nights = ("search_hotels", "Singapore Singapore SG 2027-01-10 2027-01-13")
    monkeypatch.setattr(f"{__name__}.CALLS", [[*CALLS[0][:2], other_nights], []])

    class Service(SerpApi):
        def __call__(self, request):
            if request.url.params.get("check_in_date") == "2027-01-11" and not second_search_works:
                return httpx.Response(401)
            return super().__call__(request)

    result, _ = plan(tmp_path, draft(), service=Service())
    warned = any("but you stay from 2027-01-11" in concern for concern in result.concerns)
    assert warned is not second_search_works
    hotel = result.plan.stays[0].hotel
    assert hotel.name == "Cheap"
    assert hotel.check_in == (date(2027, 1, 11) if second_search_works else START)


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
