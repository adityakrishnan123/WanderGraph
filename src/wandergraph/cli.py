"""Try the intake stage from a terminal: wandergraph "5 days in Tokyo from Delhi in March" """

import sys

from pydantic import ValidationError

from wandergraph.config import get_settings
from wandergraph.intake import MessageTooLongError, run_intake
from wandergraph.llm import GroqLLM, LLMUnavailableError
from wandergraph.schemas import IntakeStatus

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
        return _converse(message, GroqLLM(settings))
    except (LLMUnavailableError, MessageTooLongError) as error:
        print(error, file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        return 1


def _converse(message: str, llm: GroqLLM) -> int:
    for round_number in range(1, MAX_ROUNDS + 1):
        result = run_intake(message, llm)

        if result.status is IntakeStatus.OUT_OF_SCOPE:
            print("I can only help with planning trips.")
            return 0
        if result.status is IntakeStatus.READY:
            print(result.model_dump_json(indent=2))
            return 0
        if round_number == MAX_ROUNDS or not sys.stdin.isatty():
            break

        for item in result.clarifications:
            message += f"\n{item.field}: {input(item.question + ' ')}"

    print("I still need a few details:")
    for item in result.clarifications:
        print(f"- {item.question}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
