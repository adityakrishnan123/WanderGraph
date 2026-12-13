"""Other flights and hotels the user can pick instead of the ones in the plan.

They come from searches already made. Code works out what each would do to the plan and its cost.
"""

from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from itertools import pairwise
from typing import Literal

from pydantic import BaseModel

from wandergraph.planning import (
    PlanDraft,
    StayChoice,
    TripPlan,
    dated_stays,
    rooms_needed,
    route_problems,
    stay_problems,
)
from wandergraph.schemas import TripRequest
from wandergraph.tools import Toolbox
from wandergraph.travel_options import FlightOption, HotelOption

MAX_HOTELS = 5
SMALL_SHIFT = timedelta(hours=1)


class Choice(BaseModel):
    key: str  # what a decision refers to
    option: FlightOption | HotelOption
    in_plan: bool = False
    cost_change: Decimal | None = None  # for the whole group. None if a price is unknown
    changes_nights: bool = False
    rewrites_days: bool = False  # the day plan no longer fits, so the LLM has to adapt it


class ChoiceGroup(BaseModel):
    """The options for one leg or one stay."""

    kind: Literal["flight", "hotel"]
    slot: int  # which leg or stay
    choices: list[Choice]


def find_choices(
    plan: TripPlan, request: TripRequest, toolbox: Toolbox, rate: Decimal
) -> list[ChoiceGroup]:
    groups = [
        ChoiceGroup(
            kind="flight",
            slot=slot,
            choices=_flight_choices(slot, plan, request, toolbox, rate),
        )
        for slot in range(len(plan.flights))
    ]
    groups += [
        ChoiceGroup(
            kind="hotel", slot=slot, choices=_hotel_choices(slot, plan, request, toolbox, rate)
        )
        for slot in range(len(plan.stays))
    ]
    return [group for group in groups if len(group.choices) > 1]


def swap(
    draft: PlanDraft,
    plan: TripPlan,
    toolbox: Toolbox,
    group: ChoiceGroup,
    choice: Choice,
) -> PlanDraft:
    """Put the choice in the draft. This may search for hotels, if the nights change."""
    option = choice.option
    if isinstance(option, HotelOption):
        stays = [stay.model_copy() for stay in draft.stays]
        stays[group.slot].hotel_id = option.id
        return _rename(draft, plan.stays[group.slot].hotel.name, option.name, stays=stays)

    flight_ids = list(draft.flight_ids)
    flight_ids[group.slot] = option.id
    flights = [toolbox.flights[flight_id] for flight_id in flight_ids]
    stays = _stays_for(flights, plan)
    for choice_, stay in zip(stays, dated_stays(stays, flights, toolbox), strict=True):
        if (stay.check_in, stay.check_out) != (stay.hotel.check_in, stay.hotel.check_out):
            hotel = toolbox.hotel_on_other_dates(stay.hotel, stay.check_in, stay.check_out)
            choice_.hotel_id = hotel.id
    old = plan.flights[group.slot].name
    return _rename(draft, old, option.name, flight_ids=flight_ids, stays=stays)


def _hotel_choices(
    slot: int, plan: TripPlan, request: TripRequest, toolbox: Toolbox, rate: Decimal
) -> list[Choice]:
    """The current hotel and the ones closest to it in price, for the same city and dates."""
    stay = plan.stays[slot]
    current = stay.hotel
    others = {
        hotel.name: hotel
        for hotel in toolbox.hotels.values()
        if hotel.city.id == current.city.id
        and hotel.destination == current.destination
        and (hotel.check_in, hotel.check_out) == (current.check_in, current.check_out)
        and hotel.name != current.name
    }
    similar = sorted(others.values(), key=lambda h: abs(h.price_usd - current.price_usd))
    nights = stay.nights * rooms_needed(request.travelers)
    return [
        Choice(
            key=f"hotel-{slot}-{hotel.id}",
            option=hotel,
            in_plan=hotel is current or hotel.id == current.id,
            cost_change=_money((hotel.price_usd - current.price_usd) * nights * rate),
        )
        for hotel in sorted([current, *similar[: MAX_HOTELS - 1]], key=lambda h: h.price_usd)
    ]


def _flight_choices(
    slot: int,
    plan: TripPlan,
    request: TripRequest,
    toolbox: Toolbox,
    rate: Decimal,
) -> list[Choice]:
    """Every option found for this leg that still makes a sound route."""
    current = plan.flights[slot]
    options = {(current.name, current.departs): current}
    for flight in toolbox.flights.values():
        same_leg = (
            flight.origin.id == current.origin.id
            and flight.destination.id == current.destination.id
            and flight.departs.date() == current.departs.date()
        )
        if same_leg:
            options.setdefault((flight.name, flight.departs), flight)

    choices = []
    for flight in sorted(options.values(), key=lambda f: (not f.price_known, f.price_usd)):
        flights = [*plan.flights[:slot], flight, *plan.flights[slot + 1 :]]
        stays = _stays_for(flights, plan)
        if stays is None or route_problems(flights, request, toolbox):
            continue
        dated = dated_stays(stays, flights, toolbox)
        if stay_problems(dated, flights, request):
            continue
        rooms = rooms_needed(request.travelers)
        hotels = sum(s.hotel.price_usd * s.nights for s in dated)
        hotels -= sum(s.hotel.price_usd * s.nights for s in plan.stays)
        usd = (flight.price_usd - current.price_usd) * request.travelers + hotels * rooms
        choices.append(
            Choice(
                key=f"flight-{slot}-{flight.id}",
                option=flight,
                in_plan=flight.id == current.id,
                cost_change=_money(usd * rate)
                if flight.price_known and current.price_known
                else None,
                changes_nights=[s.nights for s in stays] != [s.nights for s in plan.stays],
                rewrites_days=not _same_shape(flight, current),
            )
        )
    return choices


def _stays_for(flights: list[FlightOption], plan: TripPlan) -> list[StayChoice] | None:
    """Fit the stays to new flights, or None if it isn't clear how."""
    stays = []
    for old, new in zip(pairwise(plan.flights), pairwise(flights), strict=True):
        old_dates = (old[0].arrives.date(), old[1].departs.date())
        new_dates = (new[0].arrives.date(), new[1].departs.date())
        here = [stay for stay in plan.stays if old_dates[0] <= stay.check_in < old_dates[1]]
        nights = (new_dates[1] - new_dates[0]).days
        if old_dates == new_dates:
            stays += [StayChoice(hotel_id=stay.hotel.id, nights=stay.nights) for stay in here]
        elif len(here) == 1 and nights > 0:
            stays.append(StayChoice(hotel_id=here[0].hotel.id, nights=nights))
        elif nights != 0:
            return None
    return stays


def _same_shape(one: FlightOption, other: FlightOption) -> bool:
    """True if the day plan written for one also suits the other."""
    return one.mode == other.mode and all(
        a.date() == b.date() and (_part_of_day(a) == _part_of_day(b) or abs(a - b) <= SMALL_SHIFT)
        for a, b in ((one.departs, other.departs), (one.arrives, other.arrives))
    )


def _part_of_day(moment: datetime) -> int:
    return sum(moment.hour >= hour for hour in (5, 12, 17, 21))


def _rename(draft: PlanDraft, old: str, new: str, **changes: object) -> PlanDraft:
    """Apply the changes, and replace the old name where the text mentions it."""
    copy = draft.model_copy(update=changes, deep=True)
    copy.summary = copy.summary.replace(old, new)
    for day in copy.days:
        for item in day.activities:
            item.description = item.description.replace(old, new)
            item.place = item.place.replace(old, new)
    return copy


def _money(amount: Decimal) -> Decimal:
    return amount.quantize(Decimal("0.01"), ROUND_HALF_UP)
