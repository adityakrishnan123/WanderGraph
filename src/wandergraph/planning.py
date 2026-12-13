"""Check a drafted itinerary and work out what it costs.

The LLM chooses options and writes the daily plan. Code decides whether the result is valid.
"""

import re
from datetime import date, datetime, time, timedelta
from decimal import ROUND_HALF_UP, Decimal
from itertools import pairwise
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from wandergraph.places import City, distance_km, is_in, is_nearby
from wandergraph.prices import PricedItem, PriceQuestion
from wandergraph.schemas import TripRequest
from wandergraph.tools import Toolbox, matches_origin
from wandergraph.travel_options import PARTS_OF_DAY, FlightOption, HotelOption

MIN_ACTIVITIES_TO_PRICE = 4
MEALS_PER_DAY = 3
MAX_TICKET_LOOKUPS = 6  # each one uses a search
_PRICE_TEXT = re.compile(
    r"[₹$€£¥฿]\s?\d|\brs\.?\s?\d|\d\s?(usd|inr|sgd|eur|gbp|rupees?|dollars?|euros?|baht|yen)\b",
    re.I,
)
DORM_BED_USD = 10
# Airports take longer than stations.
_ANY_HOUR = timedelta(hours=1)
AFTER_ARRIVAL = {"flight": timedelta(hours=2), "transit": _ANY_HOUR, "road": _ANY_HOUR}
BEFORE_LEAVING = {"flight": timedelta(hours=3), "transit": _ANY_HOUR, "road": _ANY_HOUR}
MIN_STOP = BEFORE_LEAVING
_ARRIVING = re.compile(r"\barriv|\bcheck(ing)?[ -]?in|\bhotel\b|\bland(s|ing)?\b", re.I)

# Getting these wrong can hurt someone, unlike an ordinary food preference.
_MEDICAL_DIET = re.compile(
    r"allerg|anaphyla|intoleran|c(o)?eliac|diabet|gluten|lactose|\b(nut|peanut|dairy)s?\b", re.I
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Activity(_Strict):
    time_of_day: Literal["morning", "afternoon", "evening"]
    kind: Literal["activity", "meal", "travel"]
    place: str = Field(
        description="Exact name of the attraction, tour or restaurant. Empty if there is none."
    )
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
    prices: list[PricedItem] = []  # where ticket, meal and fare prices come from
    unpriced: list[str] = []  # not in the total, as no price was found


def check_plan(
    draft: PlanDraft, request: TripRequest, toolbox: Toolbox, currency: str, rate: Decimal
) -> tuple[TripPlan | None, list[str]]:
    """Return the priced plan, or None with the problems the LLM has to fix."""
    problems = _unknown_ids(draft, toolbox)
    if problems:
        return None, problems

    flights = [toolbox.flights[flight_id] for flight_id in draft.flight_ids]
    wrong_route = route_problems(flights, request, toolbox)
    live = toolbox.prices is not None
    problems = wrong_route + _day_problems(draft.days, request, live)
    if live:
        problems += _place_problems(draft, toolbox)
    problems += _safety_problems(draft, request)
    stays = []
    if not wrong_route:  # dates only make sense on a sound route
        stays = dated_stays(draft.stays, flights, toolbox)
        problems += stay_problems(stays, flights, request)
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


def price_questions(plan: TripPlan, toolbox: Toolbox) -> list[PriceQuestion]:
    """What to look up for this plan: a meal in each city, and a ticket for each attraction."""
    questions = {}
    for city in dict.fromkeys(city.name for city in _cities(plan)):
        label = _meal_label(city)
        query = f"average price of a meal at an inexpensive restaurant in {city}"
        questions[label] = PriceQuestion(label=label, query=query, city=city)
    tickets = {}
    for day in plan.days:
        for item in day.activities:
            if needs_ticket(item, toolbox):
                known = toolbox.place(item.place)
                city = day.city.split(",")[0]
                tickets[item.place] = PriceQuestion(
                    label=item.place,
                    query=f"{item.place} {city} ticket price adult",
                    city=city,
                    official_site=known.website if known else "",
                )
    return [*questions.values(), *list(tickets.values())[:MAX_TICKET_LOOKUPS]]


def apply_prices(
    plan: TripPlan,
    found: dict[str, PricedItem],
    toolbox: Toolbox,
    travelers: int,
    rate: Decimal,
) -> TripPlan:
    """Replace the LLM's estimates with sourced prices. What has no source isn't counted."""
    used: dict[str, PricedItem] = {}
    unpriced: dict[str, None] = {}

    def usd(label: str) -> Decimal:
        item = found.get(label)
        if item and item.best:
            used[label] = item
            return item.best.usd
        unpriced[label] = None
        return Decimal(0)

    for flight in plan.flights:
        if flight.fare and flight.fare.best:
            used[flight.fare.label] = flight.fare
        elif not flight.price_known:
            unpriced[f"travel from {flight.origin.name} to {flight.destination.name}"] = None

    food = activities = Decimal(0)
    for day in plan.days:
        food += usd(_meal_label(city_on(plan, day.day).name)) * MEALS_PER_DAY
        for item in day.activities:
            if needs_ticket(item, toolbox):
                activities += usd(item.place)
            elif item.kind == "activity" and not item.place and item.estimated_usd_per_person:
                unpriced[item.description] = None

    def convert(amount: Decimal) -> Decimal:
        return (amount * travelers * rate).quantize(Decimal("0.01"), ROUND_HALF_UP)

    costs = plan.costs.model_copy(update={"food": convert(food), "activities": convert(activities)})
    return plan.model_copy(
        update={"costs": costs, "prices": list(used.values()), "unpriced": list(unpriced)}
    )


def needs_ticket(item: Activity, toolbox: Toolbox) -> bool:
    if item.kind != "activity" or not item.place.strip():
        return False
    known = toolbox.place(item.place)
    return not (known and known.is_always_open)


def _meal_label(city: str) -> str:
    return f"Simple restaurant meal in {city}"


def _cities(plan: TripPlan) -> list[City]:
    return [stay.hotel.city for stay in plan.stays] or [plan.flights[0].destination]


def city_on(plan: TripPlan, day: int) -> City:
    """The city whose hotel is used that day, or the closest one in time."""
    today = plan.start_date + timedelta(days=day - 1)
    current = _cities(plan)[0]
    for stay in plan.stays:
        if stay.check_in <= today:
            current = stay.hotel.city
    return current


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


def route_problems(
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
            too_early = after.departs < before.arrives + MIN_STOP[after.mode]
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


def dated_stays(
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


def stay_problems(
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


def _place_problems(draft: PlanDraft, toolbox: Toolbox) -> list[str]:
    """Check opening hours, and that no price is stated without a source."""
    problems = []
    for day in draft.days:
        today = toolbox.start + timedelta(days=day.day - 1)
        for item in day.activities:
            known = toolbox.place(item.place) if item.place else None
            if known and not known.is_open(today, item.time_of_day):
                hours = known.hours[f"{today:%A}".lower()]
                problems.append(
                    f"{known.name} is not open on day {day.day} {item.time_of_day}. "
                    f"Its hours on {today:%A} are: {hours}."
                )
    text = " ".join([draft.summary, *(a.description for d in draft.days for a in d.activities)])
    if stated := _PRICE_TEXT.search(text):
        problems.append(f'Remove "{stated[0]}" and every other price from the text.')
    return problems


def _day_problems(days: list[DayPlan], request: TripRequest, live: bool = False) -> list[str]:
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
    if (
        not live
        and len(activities) >= MIN_ACTIVITIES_TO_PRICE
        and not any(a.estimated_usd_per_person for a in activities)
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
            begins, ends = (datetime.combine(today, time(hour)) for hour in PARTS_OF_DAY[part])
            reason = ""
            if first.is_live and ends <= first.arrives + AFTER_ARRIVAL[first.mode]:
                reason = f"{first.id} lands at {first.arrives:%Y-%m-%d %H:%M}"
            elif last.is_live and begins >= last.departs - BEFORE_LEAVING[last.mode]:
                reason = f"{last.id} leaves at {last.departs:%Y-%m-%d %H:%M}"
            if reason:
                problems.append(f"Remove the activity on day {day.day} {part}, as {reason}.")
        if first.is_live and first.departs.date() < today == first.arrives.date():
            for item in day.activities:
                ends = datetime.combine(today, time(PARTS_OF_DAY[item.time_of_day][1]))
                # "Arrive in the morning" is wrong if the flight lands in the afternoon.
                if ends <= first.arrives and (item.place or _ARRIVING.search(item.description)):
                    problems.append(
                        f'Day {day.day} {item.time_of_day}, "{item.description}" is too early, '
                        f"as {first.id} arrives at {first.arrives:%H:%M}."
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
    warnings = list(dict.fromkeys(flight.note for flight in flights if flight.note))
    if any(option.is_live for option in (*flights, *(stay.hotel for stay in stays))):
        warnings += [
            f"No timetable was found from {flight.origin.name} to {flight.destination.name}."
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
            f"You arrive in {home.destination.name} on {home.arrives:%d %b at %H:%M}, "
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
