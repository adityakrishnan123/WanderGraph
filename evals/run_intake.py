"""Score the intake stage against real model output: python evals/run_intake.py [case ids]"""

import json
import statistics
import sys
from datetime import UTC, date, datetime
from pathlib import Path

from wandergraph.config import get_settings
from wandergraph.intake import run_intake
from wandergraph.llm import GroqLLM, LLMUnavailableError
from wandergraph.schemas import IntakeResult

HERE = Path(__file__).parent


def _fold(value):
    """Ignore letter case: "goa" and "Goa" are the same answer."""
    return json.dumps(value, ensure_ascii=False).casefold()


def actual_values(result: IntakeResult) -> dict:
    values = {
        "status": result.status.value,
        "ask": sorted(item.field for item in result.clarifications),
        "ignored_text": bool(result.ignored_text),
    }
    if request := result.request:
        budget = request.total_budget
        values |= request.model_dump(
            include={"origin", "destinations", "travel_month", "duration_days", "travelers"}
        )
        values["start_date"] = str(request.start_date) if request.start_date else None
        values["budget"] = f"{budget.amount.normalize():f} {budget.currency}" if budget else None
    return values


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    settings = get_settings()
    llm = GroqLLM(settings)
    suite = json.loads((HERE / "intake_cases.json").read_text(encoding="utf-8"))
    today = date.fromisoformat(suite["today"])

    rows = []
    only = sys.argv[1:]
    for case in suite["cases"]:
        if only and case["id"] not in only:
            continue
        expected = case["expect"]
        if "ask" in expected:
            expected["ask"] = sorted(expected["ask"])
        try:
            result = run_intake(case["message"], llm, today)
        except LLMUnavailableError as error:
            # Infrastructure failures count as failures, not as skipped cases.
            rows.append({"id": case["id"], "passed": False, "error": str(error)})
            print(f"ERROR {case['id']}: {error}")
            continue

        actual = actual_values(result)
        wrong = {
            key: {"expected": value, "actual": actual.get(key)}
            for key, value in expected.items()
            if _fold(actual.get(key)) != _fold(value)
        }
        rows.append(
            {"id": case["id"], "passed": not wrong, "wrong": wrong, "actual": actual}
            | {"fields": len(expected), "usage": result.usage.model_dump()}
        )
        print(f"{'FAIL ' if wrong else 'ok   '} {case['id']} {wrong or ''}")

    scored = [row for row in rows if "usage" in row]
    summary = {"model": settings.groq_model, "cases": len(rows)}
    summary["passed"] = sum(row["passed"] for row in rows)
    if scored:
        fields = sum(row["fields"] for row in scored)
        summary |= {
            "field_accuracy": round(1 - sum(len(row["wrong"]) for row in scored) / fields, 3),
            "median_latency_s": round(
                statistics.median(row["usage"]["latency_seconds"] for row in scored), 2
            ),
            "needed_extra_calls": sum(row["usage"]["attempts"] > 1 for row in scored),
            "input_tokens": sum(row["usage"]["input_tokens"] for row in scored),
            "output_tokens": sum(row["usage"]["output_tokens"] for row in scored),
        }
    print(json.dumps(summary, indent=2))

    out = HERE / "results" / f"intake-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps({"summary": summary, "cases": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return 0 if summary["passed"] == summary["cases"] else 1


if __name__ == "__main__":
    sys.exit(main())
