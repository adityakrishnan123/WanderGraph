"""LLM calls: schema-validated answers and tool-calling turns."""

import re
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any, Protocol

import openai
from pydantic import BaseModel, ValidationError

from wandergraph.config import Settings
from wandergraph.limits import UsageLimiter
from wandergraph.schemas import LLMUsage
from wandergraph.tracing import Trace, cost_usd

MAX_ATTEMPTS = 2  # the first try, then one repair
DEFAULT_MAX_TOKENS = 2000
MAX_SENDS = 4  # tries per call when the provider is busy or unreachable
MAX_WAIT_SECONDS = 60  # a longer wait means a daily limit, so give up instead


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
    """The provider refused to return what the model wrote, because it was malformed."""

    def __init__(self, text: str, problem: str):
        super().__init__(problem)
        self.text = text


class StructuredLLM(Protocol):
    """What the app needs from an LLM. Tests use a fake one."""

    def complete[T: BaseModel](
        self, schema: type[T], system: str, user: str, max_tokens: int = DEFAULT_MAX_TOKENS
    ) -> tuple[T, LLMUsage]: ...


class HostedLLM:
    """Talks to whichever provider the settings name."""

    def __init__(
        self,
        settings: Settings,
        client: Any | None = None,
        limiter: UsageLimiter | None = None,
        trace: Trace | None = None,
    ):
        self._limiter = limiter
        self._trace = trace or Trace()
        self._provider = settings.provider
        self._model = settings.model
        self._recent_calls: deque[float] = deque(maxlen=self._provider.calls_per_minute)
        self._pacing = threading.Lock()  # hotel agents call at the same time
        self._client = client or openai.OpenAI(
            api_key=settings.api_key,
            base_url=self._provider.base_url,
            timeout=settings.llm_timeout_seconds,
            max_retries=0,  # _send retries instead, so that each try is paced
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
            reply["tool_calls"] = [_tool_call(call) for call in message.tool_calls]
        return reply, usage

    def _call(self, messages: list[dict], usage: LLMUsage, **options: Any) -> Any:
        if self._limiter:
            if self._limiter.reached:
                raise UsageLimitError("This trip has reached its AI usage limit.")
            self._limiter.add_call()
        usage.attempts += 1
        started = time.perf_counter()
        used, problem = LLMUsage(), ""
        try:
            response = self._send(
                model=self._model,
                messages=messages,
                temperature=0,
                reasoning_effort="low",
                **options,
            )
        except openai.APIError as error:
            problem = type(error).__name__
            if rejected := _rejected_output(error):
                raise rejected from error
            if isinstance(error, openai.RateLimitError):
                wait = _requested_wait(error)
                when = f"in {wait:.0f} seconds" if wait else "later"
                raise LLMUnavailableError(
                    f"{self._provider.name}'s usage limit was reached. Try again {when}."
                ) from error
            # Keep only the error type: provider messages can contain account details.
            raise LLMUnavailableError(
                f"{self._provider.name} request failed ({type(error).__name__})"
            ) from error
        else:
            if response.usage:
                used.input_tokens = response.usage.prompt_tokens
                used.output_tokens = response.usage.completion_tokens
        finally:
            seconds = time.perf_counter() - started
            usage.latency_seconds += seconds
            answer = options.get("response_format", {}).get("json_schema", {})
            self._trace.add(
                "llm",
                provider=self._provider.name,
                model=self._model,
                purpose=answer.get("name", "choose tools"),
                input_tokens=used.input_tokens,
                output_tokens=used.output_tokens,
                usd=cost_usd(self._model, used.input_tokens, used.output_tokens),
                seconds=round(seconds, 2),
                error=problem,
            )

        usage.input_tokens += used.input_tokens
        usage.output_tokens += used.output_tokens
        if self._limiter:
            self._limiter.add_tokens(used)
        return response.choices[0].message

    def _send(self, **request: Any) -> Any:
        """Send one request, trying again after temporary failures."""
        for tries in range(1, MAX_SENDS + 1):
            self._keep_to_rate_limit()
            try:
                return self._client.chat.completions.create(**request)
            except (
                openai.RateLimitError,
                openai.InternalServerError,
                openai.APIConnectionError,
            ) as error:
                wait = _requested_wait(error) or 2**tries
                if tries == MAX_SENDS or wait > MAX_WAIT_SECONDS:
                    raise
                self._trace.add(
                    "retry",
                    provider=self._provider.name,
                    error=type(error).__name__,
                    wait_seconds=round(wait, 1),
                )
                time.sleep(wait)

    def _keep_to_rate_limit(self) -> None:
        """Wait if the last minute already holds as many calls as the provider allows.

        Waiting holds the lock, so calls made at the same time take turns.
        """
        with self._pacing:
            now = time.monotonic()
            if len(self._recent_calls) == self._recent_calls.maxlen:
                wait = 60 - (now - self._recent_calls[0])
                if wait > 0:
                    time.sleep(wait)
            self._recent_calls.append(time.monotonic())


class LLMWithBackup:
    """Switches to the backup when the main provider fails, and stays there for the trip.

    It doesn't switch back, as Gemini can't continue tool calls that Groq made.
    """

    def __init__(
        self,
        main: HostedLLM,
        backup: HostedLLM,
        on_switch: Callable[[str], None] = lambda why: None,
    ):
        self._main = main
        self._backup = backup
        self._on_switch = on_switch
        self._switched = False

    def complete[T: BaseModel](
        self, schema: type[T], system: str, user: str, max_tokens: int = DEFAULT_MAX_TOKENS
    ) -> tuple[T, LLMUsage]:
        return self._try(lambda llm: llm.complete(schema, system, user, max_tokens))

    def chat(self, messages: list[dict], tools: list[dict]) -> tuple[dict, LLMUsage]:
        return self._try(
            lambda llm: llm.chat(messages if llm is self._main else _unsigned(messages), tools)
        )

    def _try[R](self, call: Callable[[HostedLLM], R]) -> R:
        if not self._switched:
            try:
                return call(self._main)
            except UsageLimitError:
                raise  # our own limit for the trip, which covers both providers
            except LLMUnavailableError as error:
                self._switched = True
                self._on_switch(str(error))
        return call(self._backup)


def _unsigned(messages: list[dict]) -> list[dict]:
    """Remove Gemini's signatures from tool calls, as they mean nothing to other providers."""
    return [
        message
        | {
            "tool_calls": [
                {key: value for key, value in call.items() if key != "extra_content"}
                for call in message["tool_calls"]
            ]
        }
        if message.get("tool_calls")
        else message
        for message in messages
    ]


def _tool_call(call: Any) -> dict:
    result = {
        "id": call.id,
        "type": "function",
        "function": {"name": call.function.name, "arguments": call.function.arguments},
    }
    # Gemini rejects the next turn unless its signature comes back with the call.
    if extra := getattr(call, "extra_content", None):
        result["extra_content"] = extra
    return result


def _requested_wait(error: openai.APIError) -> float | None:
    """The wait in seconds that the provider asks for: Groq in a header, Gemini in the text."""
    if not isinstance(error, openai.APIStatusError):
        return None
    header = error.response.headers.get("retry-after", "")
    if re.fullmatch(r"\d+(\.\d+)?", header):
        return float(header)
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(error.body))
    return float(match[1]) + 1 if match else None


def _rejected_output(error: openai.APIError) -> _RejectedOutput | None:
    """Recognise Groq's errors for malformed output. Gemini returns the output itself."""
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
