"""Plan a trip from a terminal: wandergraph "5 days in Tokyo from Delhi in March" """

import sys
from collections.abc import Iterable

from pydantic import ValidationError

from wandergraph.agent import PlanResult, PlanStatus, plan_trip
from wandergraph.config import get_settings
from wandergraph.intake import MessageTooLongError, run_intake
from wandergraph.live_data import new_client
from wandergraph.llm import GroqLLM, LLMUnavailableError
from wandergraph.schemas import IntakeStatus, TripRequest
from wandergraph.travel_options import SampleTravelProvider

MAX_ROUNDS = 3


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # Windows consoles may not default to UTF-8
    try:
        settings = get_settings()
    except ValidationError:
        print("GROQ_API_KEY is missing. Copy .env.example to .env and add it.", file=sys.stderr)
        return 2

    try:
        message = " ".join(sys.argv[1:]) or input("Where to? ")
        planner = GroqLLM(settings, model=settings.groq_planner_model)
        return _converse(message, GroqLLM(settings), planner)
    except (LLMUnavailableError, MessageTooLongError) as error:
        print(error, file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        return 1


def _converse(message: str, llm: GroqLLM, planner: GroqLLM) -> int:
    for round_number in range(1, MAX_ROUNDS + 1):
        result = run_intake(message, llm)

        if result.status is IntakeStatus.OUT_OF_SCOPE:
            print("I can only help with planning trips.")
            return 0
        if result.status is IntakeStatus.READY:
            for assumption in result.assumptions:
                print(f"Note: {assumption}")
            return _plan(result.request, planner)
        if round_number == MAX_ROUNDS or not sys.stdin.isatty():
            break

        for item in result.clarifications:
            message += f"\n{item.field}: {input(item.question + ' ')}"

    print("I still need a few details:")
    for item in result.clarifications:
        print(f"- {item.question}")
    return 0


def _plan(request: TripRequest, llm: GroqLLM) -> int:
    with new_client() as client:
        result = plan_trip(
            request,
            llm,
            SampleTravelProvider(),
            client,
            on_step=lambda step: print(f"  ... {step}", file=sys.stderr),
        )
    print(format_result(result))
    return 1 if result.status is PlanStatus.FAILED else 0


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
        lines += ["", "THIS PLAN IS OVER YOUR BUDGET", *_bullets(result.problems)]
    lines += ["", "NOTES", *_bullets([*plan.warnings, *result.notes])]
    return "\n".join(lines)


def _bullets(items: Iterable[str]) -> list[str]:
    return [f"- {item}" for item in items]


if __name__ == "__main__":
    sys.exit(main())
