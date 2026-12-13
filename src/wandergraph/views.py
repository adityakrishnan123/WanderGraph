"""What the web page shows of a plan. Wording and numbers are decided here, layout in the page."""

import json
import re
from datetime import timedelta
from decimal import Decimal

from wandergraph.agent import PlanResult
from wandergraph.choices import Choice, ChoiceGroup
from wandergraph.explore import photo_link, web_link
from wandergraph.prices import MAX_SOURCES_SHOWN, PricedItem
from wandergraph.schemas import TripRequest
from wandergraph.tracing import TraceSummary
from wandergraph.travel_options import FlightOption, HotelOption


def plan_view(result: PlanResult, rate: Decimal, request: TripRequest) -> dict:
    """The plan as plain data. "rate" is how much of the plan's currency one US dollar buys."""
    plan = result.plan
    groups = {(group.kind, group.slot): group for group in result.choices}
    slot = -1
    days = []
    for day in plan.days:
        items = []
        for item in day.activities:
            slot += 1
            items.append(
                {
                    "time": item.time_of_day,
                    "kind": item.kind,
                    "place": item.place,
                    "text": item.description,
                    "photo": photo_link(result.photos.get(item.place)),
                    "options": _options(groups.get(("place", slot)), rate),
                }
            )
        date = plan.start_date + timedelta(days=day.day - 1)
        days.append({"day": day.day, "date": str(date), "city": day.city, "items": items})

    budget = request.total_budget
    return {
        "status": result.status.value,
        "approval": result.approval.value if result.approval else None,
        "summary": plan.summary,
        "title": f"{request.origin} to {', '.join(request.destinations)}",
        "travelers": request.travelers,
        "dietary_needs": request.dietary_needs,
        "currency": plan.costs.currency,
        "costs": {
            "travel": float(plan.costs.flights),
            "hotels": float(plan.costs.hotels),
            "food": float(plan.costs.food),
            "activities": float(plan.costs.activities),
        },
        "total": float(plan.costs.total),
        "budget": float(budget.amount)
        if budget and budget.currency == plan.costs.currency
        else None,
        "travel": [
            _travel(flight, rate) | {"options": _options(groups.get(("flight", leg)), rate)}
            for leg, flight in enumerate(plan.flights)
        ],
        "stays": [
            {
                "name": stay.hotel.name,
                "photo": photo_link(stay.hotel.photo),
                "city": stay.hotel.city.name,
                "check_in": str(stay.check_in),
                "check_out": str(stay.check_out),
                "nights": stay.nights,
                "price": _night_price(stay.hotel, rate),
                "details": _hotel_details(stay.hotel),
                "link": web_link(stay.hotel.link),
                "options": _options(groups.get(("hotel", number)), rate),
            }
            for number, stay in enumerate(plan.stays)
        ],
        "days": days,
        "sources": [_sources(item) for item in plan.prices],
        "concerns": result.concerns,
        "notes": result.notes,
        "notice": result.notice,
        "saved_left_out": result.saved_left_out,
        "revisions_left": result.revisions_left,
    }


def trace_view(total: TraceSummary) -> dict:
    return total.model_dump() | {"usd": round(total.usd, 4)}


def step_view(step: str) -> str:
    """Turn a log line such as 'search_flights {...}' into a sentence."""
    match = re.match(r"(search_flights|search_hotels|get_weather) (\{.*?\})( -> (.*))?$", step)
    if not match:
        return step
    try:
        asked = json.loads(match[2])
        text = {
            "search_flights": "Searching travel from {from_city} to {to_city} on {travel_date}",
            "search_hotels": "Searching hotels in {city}, {check_in} to {check_out}",
            "get_weather": "Checking the usual weather in {city}",
        }[match[1]].format(**asked)
    except (ValueError, KeyError, TypeError):
        text = match[1].replace("_", " ").capitalize()
    return f"{text}. It didn't work: {match[4]}" if match[4] else text


def _travel(flight: FlightOption, rate: Decimal) -> dict:
    return {
        "mode": flight.mode,
        "name": flight.name,
        "from": flight.origin.name,
        "to": flight.destination.name,
        "from_code": flight.from_airport,
        "to_code": flight.to_airport,
        "departs": flight.departs.isoformat(),
        "arrives": flight.arrives.isoformat(),
        "exact_times": flight.is_live,  # sample options only have assumed times
        "hours": flight.hours,
        "stops": _stops(flight),
        "price": _ticket_price(flight, rate),
        "link": web_link(flight.link),
    }


def _options(group: ChoiceGroup | None, rate: Decimal) -> list[dict]:
    if not group:
        return []
    return [_option(choice, rate, group.title.endswith("meal")) for choice in group.choices]


def _option(choice: Choice, rate: Decimal, is_meal: bool) -> dict:
    option, notes = choice.option, []
    if isinstance(option, HotelOption):
        details, price = _hotel_details(option), _night_price(option, rate)
    elif isinstance(option, FlightOption):
        days = (option.arrives.date() - option.departs.date()).days
        later = f" (+{days} day)" if days else ""
        times = f"{option.departs:%H:%M} to {option.arrives:%H:%M}{later}"
        details = [times] if option.is_live else []
        details += [f"{option.hours} h", _stops(option)]
        price = _ticket_price(option, rate)
        if choice.changes_nights:
            notes.append("Changes your hotel nights")
        if choice.rewrites_days:
            notes.append("Uses 1 change, as your days have to be rewritten")
    else:
        details = [option.type] if option.type else []
        details += [f"Rated {option.rating}"] if option.rating else []
        price = None
        if not is_meal and option.is_always_open:
            details.append("Always open, counted as free")
        if not is_meal and choice.cost_change is None and not choice.in_plan:
            notes.append("The ticket price is looked up after you pick")
    return {
        "key": choice.key,
        "name": option.name,
        "photo": photo_link(getattr(option, "photo", "")),
        "in_plan": choice.in_plan,
        "details": details,
        "price": price,
        "change": float(choice.cost_change) if choice.cost_change is not None else None,
        "notes": notes,
    }


def _hotel_details(hotel: HotelOption) -> list[str]:
    details = []
    if hotel.rating:
        reviews = f" from {hotel.reviews:,} reviews" if hotel.reviews else ""
        details.append(f"Rated {hotel.rating} of 5{reviews}")
    if hotel.km_from_centre is not None:
        details.append(f"{hotel.km_from_centre} km from the centre")
    return details


def _night_price(hotel: HotelOption, rate: Decimal) -> dict:
    return {"amount": float(round(hotel.price_usd * rate, 2)), "per": "night"}


def _ticket_price(flight: FlightOption, rate: Decimal) -> dict | None:
    if not flight.price_known:
        return None
    return {"amount": float(round(flight.price_usd * rate, 2)), "per": "person"}


def _stops(flight: FlightOption) -> str:
    return {0: "Direct", 1: "1 stop"}.get(flight.stops, f"{flight.stops} stops")


def _sources(item: PricedItem) -> dict:
    return {
        "label": item.label,
        "sources": [
            {
                "amount": float(source.amount),
                "currency": source.currency,
                "quote": source.quote,
                "site": source.site,
                "link": web_link(source.link),
                "official": source.official,
                "used": source is item.best,
            }
            for source in item.sources[:MAX_SOURCES_SHOWN]
        ],
    }
