"""Check a drafted itinerary and work out what it costs.

The LLM chooses options and writes the daily plan. Code decides whether the result is valid.
"""

import re
from datetime import date, datetime, time, timedelta
from decimal import ROUND_HALF_UP, Decimal
from itertools import pairwise
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from wandergraph.places import distance_km, is_in, is_nearby
from wandergraph.schemas import TripRequest
from wandergraph.tools import Toolbox, matches_origin
from wandergraph.travel_options import FlightOption, HotelOption

MIN_ACTIVITIES_TO_PRICE = 4
DORM_BED_USD = 10
MIN_STOP = timedelta(hours=3)
AFTER_LANDING = timedelta(hours=2)  # to leave the airport and reach the city
BEFORE_TAKEOFF = timedelta(hours=3)
_TIMES_OF_DAY = {"morning": (8, 12), "afternoon": (12, 17), "evening": (17, 23)}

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
    check_in: date

    @property
    def check_out(self) -> date:
        return self.check_in + timedelta(days=self.nights)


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
    start_date: date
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
    route_problems = _route_problems(flights, request, toolbox)
    problems = route_problems + _day_problems(draft.days, request)
    problems += _safety_problems(draft, request)
    stays = []
    if not route_problems:  # dates only make sense on a sound route
        stays = _dated_stays(draft.stays, flights, toolbox)
        problems += _stay_problems(stays, flights, request)
        problems += _timing_problems(draft.days, flights, toolbox.start)
    if problems:
        return None, problems

    plan = TripPlan(
        summary=_without_ids(draft.summary, toolbox),
        start_date=toolbox.start,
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
    # An overnight flight can save a hotel night.
    latest = max(flight.arrives.date() for flight in toolbox.flights_out())
    nights = max((toolbox.end - latest).days, 0)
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


def _route_problems(
    flights: list[FlightOption], request: TripRequest, toolbox: Toolbox
) -> list[str]:
    if not flights:
        return ["No flights were chosen."]
    problems = []
    if not matches_origin(flights[0].origin, request.origin):
        problems.append(f"The first flight must leave from {request.origin}.")
    if not is_nearby(flights[-1].destination, flights[0].origin):
        problems.append(f"The last flight must return to {flights[0].origin.label}.")
    if flights[0].departs.date() != toolbox.start:
        problems.append(f"The first flight must leave on {toolbox.start}.")
    if flights[-1].departs.date() != toolbox.end:
        problems.append(f"The last flight must leave on {toolbox.end}.")
    for before, after in pairwise(flights):
        # Made-up and estimated options have no real timetable, so only their days count.
        if before.is_live and after.is_live:
            too_early = after.departs < before.arrives + MIN_STOP
        else:
            too_early = after.departs.date() < before.arrives.date()
        if too_early:
            problems.append(f"{after.id} leaves too soon after {before.id} arrives.")
        if not is_nearby(before.destination, after.origin):
            problems.append(
                f"{before.id} arrives in {before.destination.label}, "
                f"but {after.id} leaves from {after.origin.label}."
            )
    return problems


def _dated_stays(
    choices: list[StayChoice], flights: list[FlightOption], toolbox: Toolbox
) -> list[Stay]:
    """Give each stay its dates, starting from the day the first flight arrives."""
    overnight = {  # a night spent flying between two stays moves the next check-in
        flight.departs.date(): flight.arrives.date() for flight in flights[1:-1]
    }
    stays, day = [], flights[0].arrives.date()
    for choice in choices:
        stay = Stay(hotel=toolbox.hotels[choice.hotel_id], nights=choice.nights, check_in=day)
        stays.append(stay)
        day = overnight.get(stay.check_out, stay.check_out)
    return stays


def _stay_problems(
    stays: list[Stay], flights: list[FlightOption], request: TripRequest
) -> list[str]:
    # Between two flights, the traveller needs a bed from the arrival day to the departure day.
    stops = [(before, after.departs.date()) for before, after in pairwise(flights)]
    nights = sum((left - flight.arrives.date()).days for flight, left in stops)
    problems = []
    if any(stay.nights < 1 for stay in stays):
        problems.append("Every stay needs at least 1 night.")
    for flight, left in stops:
        arrived = flight.arrives.date()
        here = [stay for stay in stays if arrived <= stay.check_in < left]
        if sum(stay.nights for stay in here) != (left - arrived).days:
            problems.append(
                f"After {flight.id} you are in {flight.destination.label} from {arrived} to "
                f"{left}, so hotels there need {(left - arrived).days} nights."
            )
    if not problems and sum(stay.nights for stay in stays) != nights:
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


def _timing_problems(days: list[DayPlan], flights: list[FlightOption], start: date) -> list[str]:
    """Reject sightseeing before landing or after take-off."""
    first, last = flights[0], flights[-1]
    problems = []
    for day in days:
        today = start + timedelta(days=day.day - 1)
        for part in dict.fromkeys(a.time_of_day for a in day.activities if a.kind == "activity"):
            begins, ends = (datetime.combine(today, time(hour)) for hour in _TIMES_OF_DAY[part])
            reason = ""
            if first.is_live and ends <= first.arrives + AFTER_LANDING:
                reason = f"{first.id} lands at {first.arrives:%Y-%m-%d %H:%M}"
            elif last.is_live and begins >= last.departs - BEFORE_TAKEOFF:
                reason = f"{last.id} leaves at {last.departs:%Y-%m-%d %H:%M}"
            if reason:
                problems.append(f"Remove the activity on day {day.day} {part}, as {reason}.")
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
    warnings = list(dict.fromkeys(flight.note for flight in flights if flight.note))
    if any(option.is_live for option in (*flights, *(stay.hotel for stay in stays))):
        warnings += [
            f"Travel from {flight.origin.name} to {flight.destination.name} is only an estimate."
            for flight in flights
            if not flight.is_live
        ]
    warnings += [
        f"The price of {stay.hotel.name} is for {stay.hotel.check_in} to {stay.hotel.check_out}, "
        f"but you stay from {stay.check_in} to {stay.check_out}."
        for stay in stays
        if stay.hotel.is_live
        and (stay.check_in, stay.check_out) != (stay.hotel.check_in, stay.hotel.check_out)
    ]
    warnings += [
        f"You asked for {stay.hotel.destination} and the hotel is in {stay.hotel.city.name}. "
        "I can't confirm that they are in the same place, so check the map."
        for stay in stays
        if stay.hotel.is_live and is_in(stay.hotel.city, stay.hotel.destination) is None
    ]
    home = flights[-1]
    if home.is_live and home.arrives.date() > home.departs.date():
        warnings.append(
            f"You land in {home.destination.name} on {home.arrives:%d %b at %H:%M}, "
            "the day after the trip ends."
        )
    warnings += [
        f"{stay.hotel.name} costs only {stay.hotel.price_usd} USD a night, which may be for a bed "
        "in a shared dorm."
        for stay in stays
        if stay.hotel.is_live and stay.hotel.price_usd < DORM_BED_USD
    ]
    for stay in stays:
        city = stay.hotel.city
        if any(is_nearby(city, stop) for stop in stops):
            continue
        nearest = min(flights[:-1], key=lambda f: distance_km(f.destination, city), default=None)
        if nearest:
            warnings.append(
                f"{city.name} is {distance_km(nearest.destination, city):.0f} km in a straight "
                f"line from {nearest.destination.name}, "
                f"where you arrive at {nearest.arrives:%H:%M on %d %b}. "
                "Travel between them can take hours and isn't in the price."
            )
    return warnings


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
