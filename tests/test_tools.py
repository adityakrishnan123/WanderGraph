import json
from datetime import date

import httpx
import pytest

from wandergraph import live_data
from wandergraph.live_data import DataUnavailableError, typical_weather, units_per_usd
from wandergraph.places import find_city
from wandergraph.planning import Activity, DayPlan, _day_problems
from wandergraph.schemas import TripRequest
from wandergraph.tools import Toolbox, matches_origin
from wandergraph.travel_options import SampleTravelProvider

TODAY = date(2026, 12, 13)
TRIP = TripRequest(
    origin="Delhi",
    destinations=["Goa"],
    travel_month="2027-03",
    duration_days=2,
    travelers=1,
)


@pytest.fixture
def toolbox() -> Toolbox:
    return Toolbox(TRIP, SampleTravelProvider(), httpx.Client(), TODAY)


def test_goa_is_in_india_not_italy():
    goa = find_city("Goa", "IN")
    assert (round(goa.latitude), round(goa.longitude)) == (15, 74)


@pytest.mark.parametrize(
    ("name", "code", "expected"),
    [
        ("Bangalore", "IN", "Bengaluru"),
        ("bombay", "in", "Mumbai"),
        ("NYC", "US", "New York City"),
        ("Malé", "MV", "Male"),
    ],
)
def test_other_names_for_cities(name, code, expected):
    assert find_city(name, code).name == expected


def test_unknown_city():
    assert find_city("Xyzzy", "IN") is None


def test_origin_matching():
    assert matches_origin(find_city("New Delhi", "IN"), "Delhi")
    assert matches_origin(find_city("Kochi", "IN"), "Kerala")  # a region can't be checked
    assert not matches_origin(find_city("Denpasar", "ID"), "Mumbai")


@pytest.mark.parametrize(
    ("name", "arguments", "message"),
    [
        ("book_flight", "{}", "no tool called book_flight"),
        ("get_weather", "not json", "Invalid arguments"),
        ("get_weather", '{"city": "Goa"}', "country_code: Field required"),
        ("get_weather", '{"city": "Goa", "country_code": "India"}', "country_code"),
        (
            "search_hotels",
            '{"destination": "Paris", "city": "Paris", "country_code": "FR", '
            '"check_in": "2027-03-01", "check_out": "2027-03-02"}',
            "must be one of: Goa",
        ),
    ],
)
def test_bad_calls_return_errors(toolbox, name, arguments, message):
    assert message in toolbox.run(name, arguments)["error"]


def test_repeated_calls_do_not_add_options(toolbox):
    arguments = {"destination": "goa", "city": "Goa", "country_code": "IN"}
    dates = {"check_in": "2027-03-01", "check_out": "2027-03-02"}
    call = ("search_hotels", json.dumps(arguments | dates))
    assert toolbox.run(*call) == toolbox.run(*call)
    assert list(toolbox.hotels) == ["H1", "H2", "H3"]


def test_sample_prices_never_change():
    delhi, goa = find_city("Delhi", "IN"), find_city("Goa", "IN")
    first, second = (SampleTravelProvider().flights(delhi, goa, TODAY, 1) for _ in range(2))
    assert first == second


def test_everything_free_is_rejected():
    free = Activity(
        time_of_day="morning",
        kind="activity",
        place="",
        description="Boat",
        estimated_usd_per_person=0,
    )
    days = [
        DayPlan(day=n, city="Goa", activities=[free, free], estimated_food_usd_per_person=10)
        for n in (1, 2)
    ]
    assert "Every activity costs 0" in _day_problems(days, TRIP)[0]


class Service:
    """A web service that replays responses and counts requests."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.answer))

    def answer(self, request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(live_data.time, "sleep", lambda seconds: None)


def test_temporary_failures_are_retried():
    service = Service(
        httpx.Response(503),
        httpx.ConnectError("offline"),
        httpx.Response(200, json={"rates": {"INR": 92.5}}),
    )
    assert str(units_per_usd("INR", service.client())) == "92.5"


def test_permanent_failures_are_not_retried():
    service = Service(httpx.Response(400))
    with pytest.raises(DataUnavailableError):
        units_per_usd("INR", service.client())
    assert len(service.requests) == 1


def test_unknown_currency():
    service = Service(httpx.Response(200, json={"rates": {}}))
    with pytest.raises(DataUnavailableError):
        units_per_usd("XXX", service.client())


@pytest.mark.parametrize(("month", "year"), [(3, 2026), (11, 2025), (12, 2025)])
def test_weather_uses_the_latest_complete_month(month, year):
    daily = {key: [1.0] for key in ("temperature_2m_max", "temperature_2m_min")}
    service = Service(httpx.Response(200, json={"daily": daily | {"precipitation_sum": [0]}}))
    weather = typical_weather(find_city("Goa", "IN"), month, TODAY, service.client())
    assert weather.based_on == f"{year}-{month:02d}"
