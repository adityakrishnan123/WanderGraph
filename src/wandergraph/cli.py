"""Plan a trip from a terminal: wandergraph "5 days in Tokyo from Delhi in March" """

import sys
from collections.abc import Iterable

from pydantic import ValidationError

from wandergraph.agent import AgentLLM, PlanningSession, PlanResult, PlanStatus
from wandergraph.config import get_settings
from wandergraph.intake import MessageTooLongError, run_intake
from wandergraph.limits import UsageLimiter
from wandergraph.live_data import new_client
from wandergraph.llm import HostedLLM, LLMUnavailableError, LLMWithBackup
from wandergraph.review import Approval, Decision, DecisionError
from wandergraph.schemas import IntakeResult, IntakeStatus, TripRequest
from wandergraph.travel_options import SampleTravelProvider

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
        return _converse(message, llm)
    except (LLMUnavailableError, MessageTooLongError) as error:
        print(error, file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        return 1


def _say_switched(why: str) -> None:
    print(f"  ... {why} Switching to the backup provider.", file=sys.stderr)


def _converse(message: str, llm: AgentLLM) -> int:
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
                return _plan(result.request, llm)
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


def _plan(request: TripRequest, llm: AgentLLM) -> int:
    with new_client() as client:
        session = PlanningSession(
            request,
            llm,
            SampleTravelProvider(),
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
    while True:
        answer = input(f"\napprove, change ({result.revisions_left} left) or cancel? ").strip()
        action, _, rest = answer.partition(" ")
        action = action.lower()
        if action == "change":
            return Decision(action="change", feedback=rest or input("What should change? "))
        if action == "cancel" and not rest:
            return Decision(action="cancel")
        if action == "approve" and not rest:
            if not result.concerns:
                return Decision(action="approve")
            print("Please check these first:", *_bullets(result.concerns), sep="\n")
            if input("Type yes to approve anyway: ").strip().lower() == "yes":
                return Decision(action="approve", accept_concerns=True)
            continue
        print("Please type approve, cancel, or change followed by what to change.")


def format_result(result: PlanResult) -> str:
    if result.plan is None:
        return "\n".join(["Sorry, I couldn't plan this trip:", *_bullets(result.problems)])

    plan, costs = result.plan, result.plan.costs
    lines = ["", plan.summary, "", "FLIGHTS"]
    lines += [
        f"- {flight.origin.label} to {flight.destination.label}: {flight.name}, {flight.hours} h"
        for flight in plan.flights
    ]
    if plan.stays:
        lines += ["", "HOTELS"]
        lines += _bullets(f"{stay.hotel.name}: {stay.nights} nights" for stay in plan.stays)
    for day in plan.days:
        lines += ["", f"DAY {day.day}: {day.city}"]
        lines += _bullets(f"{item.time_of_day}: {item.description}" for item in day.activities)

    lines += ["", f"ESTIMATED COST ({costs.currency}, whole group)"]
    for name in ("flights", "hotels", "food", "activities", "total"):
        lines.append(f"  {name:<12}{getattr(costs, name):>14,.2f}")

    if result.status is PlanStatus.OVER_BUDGET:
        lines += ["", "THIS PLAN IS OVER YOUR BUDGET"]
    if result.concerns:
        lines += ["", "PLEASE CHECK", *_bullets(result.concerns)]
    lines += ["", "NOTES", *_bullets(result.notes)]
    if result.notice:
        lines += ["", result.notice]
    return "\n".join(lines)


def _bullets(items: Iterable[str]) -> list[str]:
    return [f"- {item}" for item in items]


if __name__ == "__main__":
    sys.exit(main())
