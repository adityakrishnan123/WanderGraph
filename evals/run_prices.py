"""Score how prices are read from web pages: python evals/run_prices.py [case ids] [--repeat 3]

Uses the real PriceFinder with saved search results, so it needs the LLM but no web searches.
A wrong price is worse than a missing one, so the two are counted separately.
"""

import sys
from decimal import Decimal

from scoring import arguments, describe_rate, load, save, unstable

from wandergraph.config import get_settings
from wandergraph.llm import HostedLLM
from wandergraph.prices import PriceFinder, PriceQuestion, WebResult

ITEMS_PER_CALL = 4  # about as many as a real trip looks up at once


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    args = arguments("price_cases.json")
    settings = get_settings()
    llm = HostedLLM(settings)
    _, cases = load(args)

    rows = []
    for start in range(0, len(cases), ITEMS_PER_CALL):
        batch = cases[start : start + ITEMS_PER_CALL]
        pages = {
            case["item"]: [
                WebResult(title=title, link=link, snippet=snippet)
                for title, link, snippet in case["results"]
            ]
            for case in batch
        }
        # Only the amounts are scored, so every currency can have the same rate.
        finder = PriceFinder(pages.__getitem__, llm, lambda currency: Decimal(1))
        found = finder.find(
            [
                PriceQuestion(
                    label=case["item"],
                    query=case["item"],
                    city=case["city"],
                    official_site=case.get("official_site", ""),
                )
                for case in batch
            ]
        )
        for case in batch:
            best = found[case["item"]].best
            actual = [float(best.amount), best.currency] if best else None
            expected = case["expect"]
            if actual and expected and expected[0] == 0:
                passed = actual[0] == 0  # free is free in any currency
            else:
                passed = actual == expected
            outcome = "ok" if passed else "missing" if actual is None else "wrong"
            rows.append({"id": case["id"], "passed": passed, "outcome": outcome, "actual": actual})
            print(f"{outcome:<8}{case['id']} {'' if passed else f'{expected} -> {actual}'}")

    count = len(rows)
    summary = {
        "model": settings.model,
        "passed": describe_rate(sum(row["passed"] for row in rows), count),
        "wrong_prices": sum(row["outcome"] == "wrong" for row in rows),
        "missed_prices": sum(row["outcome"] == "missing" for row in rows),
        "changed_between_runs": unstable(rows),
    }
    save("prices", summary, rows)
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
