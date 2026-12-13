"""Plan a trip from a terminal: wandergraph "5 days in Tokyo from Delhi in March" """

import sys
from collections.abc import Iterable
from datetime import date, timedelta
from decimal import Decimal

from pydantic import ValidationError

from wandergraph.agent import AgentLLM, PlanningSession, PlanResult, PlanStatus
from wandergraph.choices import Choice, ChoiceGroup
from wandergraph.config import Settings, get_settings
from wandergraph.google_travel import SerpApiProvider, last_day_on_sale
from wandergraph.intake import MessageTooLongError, run_intake
from wandergraph.limits import UsageLimiter
from wandergraph.live_data import new_client
from wandergraph.llm import HostedLLM, LLMUnavailableError, LLMWithBackup
from wandergraph.planning import Activity
from wandergraph.prices import MAX_SOURCES_SHOWN, PricedItem
from wandergraph.review import Approval, Decision, DecisionError
from wandergraph.schemas import IntakeResult, IntakeStatus, TripRequest
from wandergraph.travel_options import FlightOption, HotelOption, SampleTravelProvider

MAX_ROUNDS = 3


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # Windows consoles may not default to UTF-8
    try:
        settings = get_settings()
    except ValidationError:
        print(
            "The settings are incomplete. Copy .env.example to .env and add the API key "
            "for your LLM_PROVIDER.",
            file=sys.stderr,
        )
        return 2

    try:
        message = " ".join(sys.argv[1:]) or input("Where to? ")
        limiter = UsageLimiter(settings.max_llm_calls_per_trip, settings.max_tokens_per_trip)
        llm: AgentLLM = HostedLLM(settings, limiter=limiter)
        if settings.backup:
            llm = LLMWithBackup(llm, HostedLLM(settings.backup, limiter=limiter), _say_switched)
        return _converse(message, llm, settings)
    except (LLMUnavailableError, MessageTooLongError) as error:
        print(error, file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        return 1


def _say_switched(why: str) -> None:
    print(f"  ... {why} Switching to the backup provider.", file=sys.stderr)


def _converse(message: str, llm: AgentLLM, settings: Settings) -> int:
    for round_number in range(1, MAX_ROUNDS + 1):
        result = run_intake(message, llm)
        for text in result.ignored_text:
            print(f"Ignored, as it looks like an instruction to the AI: {text}")

        if result.status is IntakeStatus.OUT_OF_SCOPE:
            print("I can only help with planning trips.")
            return 0
        if result.status is IntakeStatus.READY:
            correction = _confirm(result)
            if not correction:
                trip = result.request
                if settings.serpapi_api_key:
                    trip = _with_exact_date(trip)
                return _plan(trip, llm, settings) if trip else 1
            message += f"\ncorrection: {correction}"
            continue
        if round_number == MAX_ROUNDS or not sys.stdin.isatty():
            print("I still need a few details:")
            for line in _bullets(item.question for item in result.clarifications):
                print(line)
            return 0

        for item in result.clarifications:
            message += f"\n{item.field}: {input(item.question + ' ')}"

    print("I couldn't settle the details. Please start again with the full request.")
    return 1


def _confirm(result: IntakeResult) -> str:
    """Show what will be planned. Return a correction, or "" to go ahead.

    The user is only asked if something was assumed or left out of their message.
    """
    trip, budget = result.request, result.request.total_budget
    print(
        f"\n{trip.origin} to {', '.join(trip.destinations)}, {trip.start_date or trip.travel_month}"
    )
    print(f"{trip.duration_days} days, travellers: {trip.travelers}", end="")
    print(f", budget {budget.amount:,.0f} {budget.currency} in total" if budget else "")
    for line in _bullets([*trip.dietary_needs, *trip.interests, *result.assumptions]):
        print(line)

    if not (result.assumptions or result.ignored_text) or not sys.stdin.isatty():
        return ""
    return input("Press Enter if this is right, or type what to correct: ").strip()


def _with_exact_date(trip: TripRequest, today: date | None = None) -> TripRequest | None:
    """Real fares need an exact day, so ask for one if the user only gave a month."""
    today = today or date.today()
    start = trip.start_date
    while True:
        if start:
            end = start + timedelta(days=trip.duration_days - 1)
            if start <= today:
                print("Real flights can only be searched from tomorrow on.")
            elif end > last_day_on_sale(today):
                print(f"Flights are only on sale until about {last_day_on_sale(today)}.")
            else:
                month = start.strftime("%Y-%m")
                return trip.model_copy(update={"start_date": start, "travel_month": month})
        if not sys.stdin.isatty():
            print("Real flights need an exact departure date, such as 10 January 2027.")
            return None
        answer = input(f"Which day do you leave? (like {trip.travel_month}-10, or just 10): ")
        answer = answer.strip()
        if answer.isdecimal():
            answer = f"{trip.travel_month}-{int(answer):02d}"
        try:
            start = date.fromisoformat(answer)
        except ValueError:
            start = None
            print("That isn't a valid date.")


def _plan(request: TripRequest, llm: AgentLLM, settings: Settings) -> int:
    with new_client() as client:
        provider = SampleTravelProvider()
        if settings.serpapi_api_key:
            provider = SerpApiProvider(settings.serpapi_api_key, client)
        session = PlanningSession(
            request,
            llm,
            provider,
            client,
            on_step=lambda step: print(f"  ... {step}", file=sys.stderr),
        )
        result = session.start()
        print(format_result(result))
        if result.status is PlanStatus.FAILED:
            return 1
        if not sys.stdin.isatty():
            print("\nThis is a draft. Nobody has approved it.")
            return 0
        while result.approval is Approval.PENDING:
            try:
                new_result = session.decide(_ask_decision(result))
            except DecisionError as error:
                print(error)
                continue
            result = new_result
            if result.approval is Approval.PENDING:
                print(format_result(result))

    print(
        "\nPlan approved. Nothing has been booked."
        if result.approval is Approval.APPROVED
        else "\nPlan cancelled."
    )
    return 0


def _ask_decision(result: PlanResult) -> Decision:
    """Ask until the answer is clear. Nothing counts as approval except typing it."""
    places = [group for group in result.choices if group.kind == "place"]
    keys = [c.key for group in result.choices if group.kind != "place" for c in group.choices]
    while True:
        pick = f"pick 1-{len(keys)}, " if keys else ""
        pick += "swap, " if places else ""
        question = f"\napprove, {pick}change ({result.revisions_left} left) or cancel? "
        answer = input(question).strip()
        action, _, rest = answer.partition(" ")
        action = action.lower()
        if action == "change":
            return Decision(action="change", feedback=rest or input("What should change? "))
        if action == "pick" and rest.isdecimal() and 1 <= int(rest) <= len(keys):
            return Decision(action="pick", choice=keys[int(rest) - 1])
        if action == "swap" and not rest and places:
            if key := _ask_place(places, result.plan.costs.currency):
                return Decision(action="pick", choice=key)
            continue
        if action == "cancel" and not rest:
            return Decision(action="cancel")
        if action == "approve" and not rest:
            if not result.concerns:
                return Decision(action="approve")
            print("Please check these first:", *_bullets(result.concerns), sep="\n")
            if input("Type yes to approve anyway: ").strip().lower() == "yes":
                return Decision(action="approve", accept_concerns=True)
            continue
        picking = "pick and a number, " if keys else ""
        picking += "swap, " if places else ""
        print(f"Please type approve, cancel, {picking}or change followed by what to change.")


def _ask_place(groups: list[ChoiceGroup], currency: str) -> str | None:
    """Choose an item in the day plan, then what to put there. Returns None to go back."""
    print("\nWhat do you want to swap?")
    items = [f"{group.title}: {group.choices[0].option.name}" for group in groups]
    number = _ask_number(items)
    if number is None:
        return None
    others = groups[number].choices[1:]
    print(f"\nInstead of {groups[number].choices[0].option.name}:")
    is_meal = groups[number].title.endswith("meal")
    number = _ask_number([_describe_place(choice, is_meal, currency) for choice in others])
    return None if number is None else others[number].key


def _ask_number(lines: list[str]) -> int | None:
    for number, line in enumerate(lines, start=1):
        print(f"  {number:>2}. {line}")
    while answer := input(f"Number 1-{len(lines)}, or Enter to go back: ").strip():
        if answer.isdecimal() and 1 <= int(answer) <= len(lines):
            return int(answer) - 1
    return None


def _describe_place(choice: Choice, is_meal: bool, currency: str) -> str:
    place = choice.option
    details = [place.name]
    if place.type:
        details.append(place.type)
    if place.rating:
        details.append(f"rated {place.rating}")
    if not is_meal:
        if place.is_always_open:
            details.append("always open, counted as free")
        if choice.cost_change is None:
            details.append("new total shown after you pick")
        else:
            details.append(_describe_change(choice.cost_change, currency))
    return ", ".join(details)


def format_result(result: PlanResult) -> str:
    if result.plan is None:
        return "\n".join(["Sorry, I couldn't plan this trip:", *_bullets(result.problems)])

    plan, costs = result.plan, result.plan.costs
    lines = ["", plan.summary, "", "TRAVEL"]
    for flight in plan.flights:
        lines += _describe_flight(flight)
    if plan.stays:
        lines += ["", "HOTELS"]
        for stay in plan.stays:
            rating = f", rated {stay.hotel.rating} out of 5" if stay.hotel.rating else ""
            lines.append(f"- {stay.hotel.name}{rating}")
            lines.append(
                f"  {stay.check_in:%d %b} to {stay.check_out:%d %b}, nights: {stay.nights}"
            )
            lines.append(f"  {stay.hotel.price_usd} USD a night per room")
    for day in plan.days:
        today = plan.start_date + timedelta(days=day.day - 1)
        lines += ["", f"DAY {day.day} ({today:%a %d %b}): {day.city}"]
        lines += _bullets(_describe_activity(item) for item in day.activities)

    if plan.prices:
        lines += ["", "PRICE SOURCES (per person)"]
        for item in plan.prices:
            lines += _describe_sources(item)

    lines += ["", f"ESTIMATED COST ({costs.currency}, whole group)"]
    for name in ("flights", "hotels", "food", "activities", "total"):
        label = "travel" if name == "flights" else name
        lines.append(f"  {label:<12}{getattr(costs, name):>14,.2f}")

    if result.status is PlanStatus.OVER_BUDGET:
        lines += ["", "THIS PLAN IS OVER YOUR BUDGET"]
    if result.concerns:
        lines += ["", "PLEASE CHECK", *_bullets(result.concerns)]
    lines += ["", "NOTES", *_bullets(result.notes)]
    options = [*plan.flights, *(stay.hotel for stay in plan.stays)]
    if links := dict.fromkeys(option.link for option in options if option.link):
        lines += ["", "SEE THESE ON GOOGLE", *_bullets(links)]
    if result.choices:
        lines += _describe_choices(result)
    if result.notice:
        lines += ["", result.notice]
    return "\n".join(lines)


def _describe_choices(result: PlanResult) -> list[str]:
    plan, number = result.plan, 0
    lines = [
        "",
        "YOUR OPTIONS (* is in your plan, + and - show the change in travel and hotel cost)",
    ]
    for group in result.choices:
        if group.kind == "place":
            continue  # there are many, so they are shown by "swap"
        if group.kind == "flight":
            leg = plan.flights[group.slot]
            title = f"Travel, {leg.origin.name} to {leg.destination.name}, {leg.departs:%d %b}"
        else:
            stay = plan.stays[group.slot]
            title = f"Hotel in {stay.hotel.city.name}, {stay.check_in:%d %b} to "
            title += f"{stay.check_out:%d %b}"
        lines += ["", title]
        for choice in group.choices:
            number += 1
            lines.append(
                f"{'*' if choice.in_plan else ' '} {number:>2}. {_describe_option(choice)}"
            )
            lines.append(f"       {_describe_effect(choice, plan.costs.currency)}")
    if any(group.kind == "place" for group in result.choices):
        lines += ["", "Type swap to change a restaurant or sight."]
    return lines


def _describe_option(choice: Choice) -> str:
    option = choice.option
    if isinstance(option, HotelOption):
        details = [option.name]
        if option.rating:
            reviews = f" from {option.reviews:,} reviews" if option.reviews else ""
            details.append(f"rated {option.rating}{reviews}")
        if option.km_from_centre is not None:
            details.append(f"{option.km_from_centre} km from the centre")
        return ", ".join(details)
    days = (option.arrives.date() - option.departs.date()).days
    later = f" (+{days} day)" if days else ""
    stops = {0: "direct", 1: "1 stop"}.get(option.stops, f"{option.stops} stops")
    times = f"{option.departs:%H:%M} to {option.arrives:%H:%M}{later}, " if option.is_live else ""
    return f"{option.name}, {times}{stops}"


def _describe_change(amount: Decimal, currency: str) -> str:
    return f"{amount:+,.0f} {currency}" if round(amount) else "same cost"


def _describe_effect(choice: Choice, currency: str) -> str:
    option = choice.option
    if isinstance(option, HotelOption):
        price = f"{option.price_usd} USD a night"
    else:
        price = f"{option.price_usd} USD per person" if option.price_known else "no price found"
    if choice.in_plan:
        return price
    parts = [price]
    if choice.cost_change is not None:
        about = "about " if choice.changes_nights else ""
        parts.append(about + _describe_change(choice.cost_change, currency))
    if choice.changes_nights:
        parts.append("changes your hotel nights")
    if choice.rewrites_days:
        parts.append("uses 1 change to rewrite your days")
    return ", ".join(parts)


def _describe_flight(flight: FlightOption) -> list[str]:
    lines = [f"- {flight.origin.label} to {flight.destination.label}: {flight.name}"]
    if flight.is_live:
        lines.append(
            f"  {flight.from_airport} {flight.departs:%d %b %H:%M} to "
            f"{flight.to_airport} {flight.arrives:%d %b %H:%M}"
        )
    if flight.mode == "transit":
        lines[-1] = f"  {flight.departs:%d %b %H:%M} to {flight.arrives:%d %b %H:%M}"
    price = f"{flight.price_usd} USD per person" if flight.price_known else "no price found"
    stops = {0: "direct", 1: "1 stop"}.get(flight.stops, f"{flight.stops} stops")
    lines.append(f"  {flight.hours} h, {stops}, {price}")
    return lines


def _describe_activity(item: Activity) -> str:
    named = item.place.casefold() in item.description.casefold()
    return f"{item.time_of_day}: {item.description}" + ("" if named else f" ({item.place})")


def _describe_sources(item: PricedItem) -> list[str]:
    lines = [f"- {item.label}"]
    for source in item.sources[:MAX_SOURCES_SHOWN]:
        kind = "official" if source.official else "unofficial"
        used = ", used in the total" if source is item.best else ""
        price = f"{source.amount:,f} {source.currency}" if source.amount else "free"
        lines.append(f"  {price} ({kind}{used}): {source.link}")
        lines.append(f'    "{source.quote}"')
    return lines


def _bullets(items: Iterable[str]) -> list[str]:
    return [f"- {item}" for item in items]


if __name__ == "__main__":
    sys.exit(main())
