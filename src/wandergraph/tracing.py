"""A record of what happened on each trip, kept only on this computer.

Every LLM call, tool call, search, rejected draft and decision is one line of JSON in
~/.wandergraph/traces. The user's message, their change requests and all keys are left out.
"""

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from secrets import token_hex

from pydantic import BaseModel

TRACE_FOLDER = Path.home() / ".wandergraph" / "traces"

# Paid prices in US dollars per million tokens (input, output), checked on 2026-12-14.
# https://aistudio.google.com/docs/pricing and https://console.groq.com/docs/models
PRICES = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "openai/gpt-oss-120b": (0.33, 0.71),
}


class TraceSummary(BaseModel):
    llm_calls: int = 0
    tokens: int = 0
    usd: float = 0.0  # what the tokens would cost on a paid plan
    llm_seconds: float = 0.0
    searches: int = 0
    saved_searches: int = 0  # answered from the cache
    tool_calls: int = 0
    tool_errors: int = 0
    drafts: int = 0
    rejected_drafts: int = 0


class Trace:
    """Collects the events of one trip. Without a folder they are only kept in memory."""

    def __init__(self, folder: Path | None = None):
        self.id = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{token_hex(3)}"
        self.events: list[dict] = []
        self._file = folder / f"{self.id}.jsonl" if folder else None
        self._started = time.perf_counter()

    def add(self, kind: str, **details: object) -> None:
        event = {"at": round(time.perf_counter() - self._started, 2), "kind": kind} | details
        self.events.append(event)
        if not self._file:
            return
        try:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            with self._file.open("a", encoding="utf-8") as file:
                file.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        except OSError:
            self._file = None  # a trip must not fail because its record can't be saved

    def summary(self) -> TraceSummary:
        return summarise(self.events)


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """The paid price of a call, or None for a model without a known price."""
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def summarise(events: list[dict]) -> TraceSummary:
    def of(kind: str) -> list[dict]:
        return [event for event in events if event["kind"] == kind]

    calls, searches, tools, drafts = of("llm"), of("search"), of("tool"), of("draft")
    return TraceSummary(
        llm_calls=len(calls),
        tokens=sum(call["input_tokens"] + call["output_tokens"] for call in calls),
        usd=sum(call["usd"] or 0 for call in calls),
        llm_seconds=round(sum(call["seconds"] for call in calls), 2),
        searches=sum(not search["saved"] for search in searches),
        saved_searches=sum(search["saved"] for search in searches),
        tool_calls=len(tools),
        tool_errors=sum(bool(tool["error"]) for tool in tools),
        drafts=len(drafts),
        rejected_drafts=sum(bool(draft["problems"]) for draft in drafts),
    )
