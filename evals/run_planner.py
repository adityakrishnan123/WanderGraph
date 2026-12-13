"""Plan trips with the live model: python evals/run_planner.py [case ids] [--repeat 3]

Code has already validated any plan that is returned, so this measures how often the agents
get there, how many attempts it takes, and what it costs in time and tokens.
"""

import statistics
import sys
from datetime import date

from scoring import arguments, describe_rate, load, save, unstable

from wandergraph.agent import plan_trip
from wandergraph.config import get_settings
from wandergraph.live_data import new_client
from wandergraph.llm import HostedLLM, LLMUnavailableError
from wandergraph.schemas import TripRequest
from wandergraph.travel_options import SampleTravelProvider


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    settings = get_settings()
    llm = HostedLLM(settings)
    suite, cases = load(arguments("planner_cases.json"))
    today = date.fromisoformat(suite["today"])

    rows = []
    with new_client() as client:
        for case in cases:
            trip = TripRequest(**case["trip"])
            try:
                result = plan_trip(trip, llm, SampleTravelProvider(), client, today)
            except LLMUnavailableError as error:
                # Infrastructure failures count as failures, not as skipped cases.
                rows.append({"id": case["id"], "passed": False, "error": str(error)})
                print(f"ERROR {case['id']}: {error}")
                continue
            passed = result.status.value == case["expect"]
            attempts = sum(step.startswith("Writing the plan") for step in result.steps)
            rows.append(
                {"id": case["id"], "passed": passed, "plan_attempts": attempts}
                | {"result": result.model_dump(mode="json")}
            )
            detail = "" if passed else f" {result.status.value}: {' '.join(result.problems)}"
            print(f"{'ok   ' if passed else 'FAIL '} {case['id']} (drafts: {attempts}){detail}")

    finished = [row for row in rows if "result" in row]
    summary = {
        "model": settings.model,
        "passed": describe_rate(sum(row["passed"] for row in rows), len(rows)),
    }
    if finished:
        usages = [row["result"]["usage"] for row in finished]
        summary |= {
            "right_first_time": sum(r["passed"] and r["plan_attempts"] == 1 for r in finished),
            "median_seconds": round(statistics.median(u["latency_seconds"] for u in usages), 1),
            "median_tokens": statistics.median(
                u["input_tokens"] + u["output_tokens"] for u in usages
            ),
        }
    summary["changed_between_runs"] = unstable(rows)
    save("planner", summary, rows)
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
