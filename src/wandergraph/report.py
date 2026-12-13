"""Show how past trips went: wandergraph-report [trip id]"""

import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from wandergraph.tracing import TRACE_FOLDER, summarise

# Why drafts get rejected, so that the same mistake is counted once whatever the city or date.
REASONS = (
    ("Over budget", r"^Over budget"),
    ("Activity while travelling", r"^Remove the activity|is too early"),
    ("Place closed at that time", r"is not open"),
    ("Wrong hotel nights", r"need \d+ nights|nights must add up|at least 1 night|no stay for"),
    ("Broken route", r"flight must|leaves too soon|arrives in .* but|No flights"),
    ("Unknown option id", r"^These ids"),
    ("Price without a source", r"every other price"),
    ("Unsafe diet claim", r"claim food"),
    ("Days or costs malformed", r"^Days must|^Every|^Costs"),
)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    trips = read_traces(TRACE_FOLDER)
    if not trips:
        print("No trips recorded yet.")
        return 0
    if len(sys.argv) > 1:
        found = [events for name, events in trips.items() if name.startswith(sys.argv[1])]
        if not found:
            print("There is no trip with that id.")
            return 1
        print(timeline(found[0]))
        return 0
    print(overview(trips))
    return 0


def read_traces(folder: Path) -> dict[str, list[dict]]:
    trips = {}
    for file in sorted(folder.glob("*.jsonl")):
        events = []
        for line in file.read_text(encoding="utf-8").splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                continue  # a line cut off when the program was stopped
        if events:
            trips[file.stem] = events
    return trips


def overview(trips: dict[str, list[dict]]) -> str:
    planned = {name: events for name, events in trips.items() if _first(events, "plan")}
    lines = [f"TRIPS: {len(trips)} recorded, {len(planned)} reached planning"]
    if planned:
        outcomes = Counter(_first(events, "plan")["status"] for events in planned.values())
        lines += _counts("First result", outcomes)
        ends = Counter(_decision(events) for events in planned.values())
        lines += _counts("Last decision", ends)
        totals = [summarise(_until_plan(events)) for events in planned.values()]
        drafted = [t for t in totals if t.drafts]
        if drafted:
            first = sum(t.rejected_drafts == 0 for t in drafted)
            lines.append(f"Accepted on the first draft: {first} of {len(drafted)}")
        lines += ["", "PER TRIP, up to the first plan (median)"]
        for label, values in (
            ("AI calls", [t.llm_calls for t in totals]),
            ("Tokens", [t.tokens for t in totals]),
            ("AI seconds", [t.llm_seconds for t in totals]),
            ("New searches", [t.searches for t in totals]),
        ):
            lines.append(f"  {label:<14}{statistics.median(values):>10,.0f}")
        cost = statistics.median(t.usd for t in totals)
        lines.append(f"  {'Paid price':<14}{cost:>10.4f} USD (the free plans cost nothing)")

    events = [event for trip in trips.values() for event in trip]
    reasons = Counter(
        reason_for(problem)
        for event in events
        if event["kind"] == "draft"
        for problem in event["problems"]
    )
    failures = Counter(
        f"{event['provider']}: {event['error']}"
        for event in events
        if event["kind"] in ("llm", "retry") and event["error"]
    )
    tools = Counter(
        f"{event['name']}: {event['error'][:80]}"
        for event in events
        if event["kind"] == "tool" and event["error"]
    )
    for title, found in (
        ("WHY DRAFTS WERE REJECTED", reasons),
        ("AI SERVICE PROBLEMS", failures),
        ("TOOL ERRORS", tools),
    ):
        if found:
            lines += ["", title, *(f"  {count:>4}  {what}" for what, count in found.most_common(8))]
    lines += ["", f"Latest trip: {list(trips)[-1]}. See it with: wandergraph-report <id>"]
    return "\n".join(lines)


def timeline(events: list[dict]) -> str:
    lines = []
    for event in events:
        details = {k: v for k, v in event.items() if k not in ("at", "kind") and v not in ("", [])}
        text = ", ".join(f"{key}: {value}" for key, value in details.items())
        lines.append(f"{event['at']:>8.2f}s  {event['kind']:<9}{text}")
    total = summarise(events)
    lines.append(
        f"\n{total.llm_calls} AI calls, {total.tokens:,} tokens, {total.usd:.4f} USD at paid "
        f"prices, {total.searches} new searches and {total.saved_searches} saved ones"
    )
    return "\n".join(lines)


def reason_for(problem: str) -> str:
    return next((name for name, pattern in REASONS if re.search(pattern, problem)), "Other")


def _first(events: list[dict], kind: str) -> dict | None:
    return next((event for event in events if event["kind"] == kind), None)


def _until_plan(events: list[dict]) -> list[dict]:
    """Later events depend on how often the user changes the plan."""
    position = next(i for i, event in enumerate(events) if event["kind"] == "plan")
    return events[:position]


def _decision(events: list[dict]) -> str:
    made = [event["action"] for event in events if event["kind"] == "decision"]
    return made[-1] if made else "none"


def _counts(label: str, counter: Counter) -> list[str]:
    return [f"{label}: " + ", ".join(f"{name} {n}" for name, n in counter.most_common())]


if __name__ == "__main__":
    sys.exit(main())
