"""Shared by the evaluation scripts."""

import argparse
import json
from datetime import UTC, datetime
from math import sqrt
from pathlib import Path

HERE = Path(__file__).parent


def arguments(default_cases: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("ids", nargs="*", help="only run these cases")
    parser.add_argument("--cases", default=default_cases, help="file name in evals/")
    parser.add_argument("--repeat", type=int, default=1, help="run every case this many times")
    return parser.parse_args()


def load(args: argparse.Namespace) -> tuple[dict, list[dict]]:
    """Return the whole suite and the chosen cases, repeated."""
    suite = json.loads((HERE / args.cases).read_text(encoding="utf-8"))
    chosen = [case for case in suite["cases"] if not args.ids or case["id"] in args.ids]
    return suite, chosen * args.repeat


def describe_rate(passed: int, total: int) -> str:
    """The pass rate with its 95% Wilson interval, as a few cases can't prove much."""
    if not total:
        return "nothing was scored"
    z, rate = 1.96, passed / total
    middle = (rate + z * z / (2 * total)) / (1 + z * z / total)
    margin = z * sqrt(rate * (1 - rate) / total + z * z / (4 * total**2)) / (1 + z * z / total)
    low, high = max(middle - margin, 0), min(middle + margin, 1)
    return f"{passed} of {total} ({rate:.0%}, likely between {low:.0%} and {high:.0%})"


def unstable(rows: list[dict]) -> list[str]:
    """Cases that passed in some runs and failed in others."""
    outcomes: dict[str, set[bool]] = {}
    for row in rows:
        outcomes.setdefault(row["id"], set()).add(row["passed"])
    return [case for case, seen in outcomes.items() if len(seen) > 1]


def save(name: str, summary: dict, rows: list[dict]) -> None:
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    out = HERE / "results" / f"{name}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(
        json.dumps({"summary": summary, "cases": rows}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
