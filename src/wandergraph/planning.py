"""Check a drafted itinerary and work out what it costs.

The LLM chooses options and writes the daily plan. Code decides whether the result is valid.
"""

import re
from decimal import ROUND_HALF_UP, Decimal
from itertools import pairwise
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from wandergraph.places import is_nearby
from wandergraph.schemas import TripRequest
from wandergraph.tools import Toolbox, matches_origin
from wandergraph.travel_options import FlightOption, HotelOption

MIN_ACTIVITIES_TO_PRICE = 4

# Getting these wrong can hurt someone, unlike an ordinary food preference.
_MEDICAL_DIET = re.compile(
    r"allerg|anaphyla|intoleran|c(o)?eliac|diabet|gluten|lactose|\b(nut|peanut|dairy)s?\b", re.I
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Activity(_Strict):
    time_of_day: Literal["morning", "afternoon", "evening"]
    kind: Literal["activity", "meal", "travel"]
    description: str
    estimated_usd_per_person: float


class DayPlan(_Strict):
    day: int
    city: str
    activities: list[Activity]
    estimated_food_usd_per_person: float


class StayChoice(_Strict):
    hotel_id: str
    nights: int


class PlanDraft(_Strict):
    """What the LLM proposes. It is untrusted until check_plan accepts it."""

    summary: str
    flight_ids: list[str] = Field(description="One flight per leg, in travel order.")
    stays: list[StayChoice] = Field(description="Hotels in the order they are visited.")
    days: list[DayPlan]


class Stay(BaseModel):
    hotel: HotelOption
    nights: int


class Costs(BaseModel):
    """Costs for the whole group, in one currency."""

    currency: str
    flights: Decimal
    hotels: Decimal
    food: Decimal
    activities: Decimal

    @property
    def total(self) -> Decimal:
        return self.flights + self.hotels + self.food + self.activities


class TripPlan(BaseModel):
    summary: str
    flights: list[FlightOption]
    stays: list[Stay]
    days: list[DayPlan]
    costs: Costs
    warnings: list[str] = []


def check_plan(
    draft: PlanDraft, request: TripRequest, toolbox: Toolbox, currency: str, rate: Decimal
) -> tuple[TripPlan | None, list[str]]:
    """Return the priced plan, or None with the problems the LLM has to fix."""
    problems = _unknown_ids(draft, toolbox)
    if problems:
        return None, problems

    flights = [toolbox.flights[flight_id] for flight_id in draft.flight_ids]
    stays = [Stay(hotel=toolbox.hotels[s.hotel_id], nights=s.nights) for s in draft.stays]
    problems = _route_problems(flights, request) + _stay_problems(stays, request)
    problems += _day_problems(draft.days, request) + _safety_problems(draft, request)
    if problems:
        return None, problems

    plan = TripPlan(
        summary=_without_ids(draft.summary, toolbox),
        flights=flights,
        stays=stays,
        days=[_tidy_day(day, toolbox) for day in draft.days],
        costs=_costs(flights, stays, draft.days, request.travelers, currency, rate),
        warnings=_warnings(flights, stays),
    )
    return plan, []


def medical_needs(request: TripRequest) -> list[str]:
    return [need for need in request.dietary_needs if _MEDICAL_DIET.search(need)]


def rooms_needed(travelers: int) -> int:
    return (travelers + 1) // 2


def minimum_usd(request: TripRequest, toolbox: Toolbox) -> Decimal:
    """The least the trip could cost: the cheapest flights out and back, and the cheapest hotel.

    Food, activities and flights between destinations come on top, so a smaller budget
    can't work.
    """
    out = min(flight.price_usd for flight in toolbox.flights_out())
    back = min(flight.price_usd for flight in toolbox.flights_back())
    night = min((hotel.price_usd for hotel in toolbox.hotels.values()), default=Decimal(0))
    nights = request.duration_days - 1
    return (out + back) * request.travelers + night * nights * rooms_needed(request.travelers)


def _tidy_day(day: DayPlan, toolbox: Toolbox) -> DayPlan:
    """Clean the text, and drop costs that are already counted as flights or food."""
    items = []
    for item in day.activities:
        changes = {"description": _without_ids(item.description, toolbox)}
        if item.kind != "activity":
            changes["estimated_usd_per_person"] = 0
        items.append(item.model_copy(update=changes))
    return day.model_copy(update={"activities": items})


def _without_ids(text: str, toolbox: Toolbox) -> str:
    """Internal ids mean nothing to the user: drop "(F1)" and spell out a bare "H1"."""
    options = toolbox.flights | toolbox.hotels

    def name(match: re.Match) -> str:
        option = options.get(match["id"])
        return option.name if option else match[0]

    text = re.sub(r"\s*\([FH]\d+\)", "", text)
    return re.sub(r"\b(?P<id>[FH]\d+)\b", name, text)


def _unknown_ids(draft: PlanDraft, toolbox: Toolbox) -> list[str]:
    unknown = [i for i in draft.flight_ids if i not in toolbox.flights]
    unknown += [stay.hotel_id for stay in draft.stays if stay.hotel_id not in toolbox.hotels]
    return [f"These ids don't exist: {', '.join(unknown)}."] if unknown else []


def _route_problems(flights: list[FlightOption], request: TripRequest) -> list[str]:
    if not flights:
        return ["No flights were chosen."]
    problems = []
    if not matches_origin(flights[0].origin, request.origin):
        problems.append(f"The first flight must leave from {request.origin}.")
    if not is_nearby(flights[-1].destination, flights[0].origin):
        problems.append(f"The last flight must return to {flights[0].origin.label}.")
    for before, after in pairwise(flights):
        if not is_nearby(before.destination, after.origin):
            problems.append(
                f"{before.id} arrives in {before.destination.label}, "
                f"but {after.id} leaves from {after.origin.label}."
            )
    return problems


def _stay_problems(stays: list[Stay], request: TripRequest) -> list[str]:
    nights = request.duration_days - 1
    problems = []
    if any(stay.nights < 1 for stay in stays):
        problems.append("Every stay needs at least 1 night.")
    if sum(stay.nights for stay in stays) != nights:
        problems.append(f"Hotel nights must add up to {nights}.")
    # With fewer nights than destinations, some of them can only be day visits.
    if nights >= len(request.destinations):
        covered = {stay.hotel.destination for stay in stays}
        missed = [d for d in request.destinations if d not in covered]
        if missed:
            problems.append(f"There is no stay for: {', '.join(missed)}.")
    return problems


def _day_problems(days: list[DayPlan], request: TripRequest) -> list[str]:
    problems = []
    if [day.day for day in days] != list(range(1, request.duration_days + 1)):
        problems.append(f"Days must be numbered 1 to {request.duration_days}, once each.")
    if any(not day.activities for day in days):
        problems.append("Every day needs at least one activity.")
    amounts = [day.estimated_food_usd_per_person for day in days]
    amounts += [a.estimated_usd_per_person for day in days for a in day.activities]
    if any(amount < 0 for amount in amounts):
        problems.append("Costs can't be negative.")
    # Left alone, the LLM calls everything free, which makes any budget look fine.
    activities = [a for day in days for a in day.activities if a.kind == "activity"]
    if len(activities) >= MIN_ACTIVITIES_TO_PRICE and not any(
        a.estimated_usd_per_person for a in activities
    ):
        problems.append(
            "Every activity costs 0. Estimate real prices for tours, boats, museums and tickets."
        )
    return problems


def _safety_problems(draft: PlanDraft, request: TripRequest) -> list[str]:
    """Nothing here checks ingredients, so the plan must not promise "peanut-free" food."""
    words = re.findall(r"[a-z]{3,}", " ".join(medical_needs(request)).casefold())
    if not words:
        return []
    text = " ".join([draft.summary, *(a.description for d in draft.days for a in d.activities)])
    claim = re.compile(rf"\b({'|'.join(words)}|allergen)s?[\W_]{{0,3}}(free|safe)\b", re.I)
    if not (found := claim.search(text)):
        return []
    return [f'Don\'t claim food is "{found[0]}", as that is unverified. Say to ask the restaurant.']


def _warnings(flights: list[FlightOption], stays: list[Stay]) -> list[str]:
    stops = [flight.destination for flight in flights[:-1]]
    return [
        f"Getting to {stay.hotel.city.label} from the nearest stop isn't included in the price."
        for stay in stays
        if not any(is_nearby(stay.hotel.city, stop) for stop in stops)
    ]


def _costs(
    flights: list[FlightOption],
    stays: list[Stay],
    days: list[DayPlan],
    travelers: int,
    currency: str,
    rate: Decimal,
) -> Costs:
    food = sum(Decimal(str(day.estimated_food_usd_per_person)) for day in days)
    # Flights, hotels and food are already counted, and LLMs tend to list them here again.
    activities = sum(
        Decimal(str(item.estimated_usd_per_person))
        for day in days
        for item in day.activities
        if item.kind == "activity"
    )
    rooms = sum(stay.hotel.price_usd * stay.nights for stay in stays)

    def convert(usd: Decimal | int) -> Decimal:
        return (usd * rate).quantize(Decimal("0.01"), ROUND_HALF_UP)

    return Costs(
        currency=currency,
        flights=convert(sum(flight.price_usd for flight in flights) * travelers),
        hotels=convert(rooms * rooms_needed(travelers)),
        food=convert(food * travelers),
        activities=convert(activities * travelers),
    )
