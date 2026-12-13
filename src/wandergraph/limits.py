"""A cap on how much LLM use one trip may consume."""

from wandergraph.schemas import LLMUsage


class UsageLimiter:
    """Shared by every LLM client working on one trip.

    It is checked before each call, so the last call can go slightly over the token limit.
    """

    def __init__(self, max_calls: int, max_tokens: int):
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.calls = 0
        self.tokens = 0

    @property
    def reached(self) -> bool:
        return self.calls >= self.max_calls or self.tokens >= self.max_tokens

    def add_call(self) -> None:
        self.calls += 1

    def add_tokens(self, usage: LLMUsage) -> None:
        self.tokens += usage.input_tokens + usage.output_tokens
