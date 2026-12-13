"""LLM calls: schema-validated answers and tool-calling turns."""

import time
from typing import Any, Protocol

import groq
from pydantic import BaseModel, ValidationError

from wandergraph.config import Settings
from wandergraph.limits import UsageLimiter
from wandergraph.schemas import LLMUsage

MAX_ATTEMPTS = 2  # the first try, then one repair
DEFAULT_MAX_TOKENS = 2000


class LLMUnavailableError(Exception):
    """The provider could not be reached or refused the request."""


class UsageLimitError(LLMUnavailableError):
    """This trip has used its share of LLM calls or tokens."""


class LLMOutputError(Exception):
    """The model answered, but never with valid output."""

    def __init__(self, message: str, usage: LLMUsage):
        super().__init__(message)
        self.usage = usage


class _RejectedOutput(Exception):
    """Groq refused to return what the model wrote, because it was malformed."""

    def __init__(self, text: str, problem: str):
        super().__init__(problem)
        self.text = text


class StructuredLLM(Protocol):
    """What the app needs from an LLM. Tests use a fake one."""

    def complete[T: BaseModel](
        self, schema: type[T], system: str, user: str, max_tokens: int = DEFAULT_MAX_TOKENS
    ) -> tuple[T, LLMUsage]: ...


class GroqLLM:
    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        model: str | None = None,
        limiter: UsageLimiter | None = None,
    ):
        self._limiter = limiter
        self._model = model or settings.groq_model
        # The SDK itself retries rate limits, timeouts and server errors with backoff.
        self._client = client or groq.Groq(
            api_key=settings.groq_api_key.get_secret_value(),
            timeout=settings.llm_timeout_seconds,
            max_retries=3,
        )

    def complete[T: BaseModel](
        self, schema: type[T], system: str, user: str, max_tokens: int = DEFAULT_MAX_TOKENS
    ) -> tuple[T, LLMUsage]:
        """Get an answer that matches the schema."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "strict": True,
                "schema": schema.model_json_schema(),
            },
        }
        usage = LLMUsage()
        problem = ""

        while usage.attempts < MAX_ATTEMPTS:
            content = ""
            try:
                message = self._call(
                    messages,
                    usage,
                    max_completion_tokens=max_tokens,
                    response_format=response_format,
                )
                content = message.content or ""
                return schema.model_validate_json(content), usage
            except ValidationError as error:
                problem = _describe(error)
            except _RejectedOutput as error:  # strict mode is not a full guarantee
                content, problem = error.text, str(error)
            messages = messages[:2] + [
                {"role": "assistant", "content": content or "(empty)"},
                {"role": "user", "content": f"That was invalid: {problem}. Return corrected JSON."},
            ]

        raise LLMOutputError(f"No valid {schema.__name__}: {problem}", usage)

    def chat(self, messages: list[dict], tools: list[dict]) -> tuple[dict, LLMUsage]:
        """Take one agent turn. The reply is either text or tool calls."""
        usage = LLMUsage()
        while True:
            try:
                message = self._call(
                    messages, usage, max_completion_tokens=DEFAULT_MAX_TOKENS, tools=tools
                )
                break
            except _RejectedOutput as error:
                if usage.attempts >= MAX_ATTEMPTS:
                    raise LLMOutputError(f"No valid tool call: {error}", usage) from error

        reply: dict = {"role": "assistant", "content": message.content or ""}
        if message.tool_calls:
            reply["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in message.tool_calls
            ]
        return reply, usage

    def _call(self, messages: list[dict], usage: LLMUsage, **options: Any) -> Any:
        if self._limiter:
            if self._limiter.reached:
                raise UsageLimitError("This trip has reached its AI usage limit.")
            self._limiter.add_call()
        usage.attempts += 1
        started = time.perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=0,
                reasoning_effort="low",
                **options,
            )
        except groq.APIError as error:
            if rejected := _rejected_output(error):
                raise rejected from error
            if isinstance(error, groq.RateLimitError):
                wait = error.response.headers.get("retry-after")
                when = f"in {wait} seconds" if wait else "later"
                raise LLMUnavailableError(
                    f"Groq's usage limit was reached. Try again {when}."
                ) from error
            # Keep only the error type: provider messages can contain account details.
            raise LLMUnavailableError(f"Groq request failed ({type(error).__name__})") from error
        finally:
            usage.latency_seconds += time.perf_counter() - started

        if response.usage:
            used = LLMUsage(
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
            )
            usage.input_tokens += used.input_tokens
            usage.output_tokens += used.output_tokens
            if self._limiter:
                self._limiter.add_tokens(used)
        return response.choices[0].message


def _rejected_output(error: groq.APIError) -> _RejectedOutput | None:
    body = error.body if isinstance(error.body, dict) else {}
    details = body.get("error", body)
    if details.get("code") not in ("json_validate_failed", "tool_use_failed"):
        return None
    return _RejectedOutput(
        details.get("failed_generation") or "", str(details.get("message", "malformed"))[:300]
    )


def _describe(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(map(str, e['loc'])) or 'response'}: {e['msg']}" for e in error.errors()
    )
