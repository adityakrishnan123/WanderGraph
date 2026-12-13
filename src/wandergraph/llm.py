"""Schema-validated LLM calls."""

import time
from typing import Any, Protocol

import groq
from pydantic import BaseModel, ValidationError

from wandergraph.config import Settings
from wandergraph.schemas import LLMUsage

MAX_ATTEMPTS = 2  # the first try, then one repair


class LLMUnavailableError(Exception):
    """The provider could not be reached or refused the request."""


class LLMOutputError(Exception):
    """The model answered, but never with valid output."""

    def __init__(self, message: str, usage: LLMUsage):
        super().__init__(message)
        self.usage = usage


class StructuredLLM(Protocol):
    """What the app needs from an LLM. Tests use a fake one."""

    def complete[T: BaseModel](
        self, schema: type[T], system: str, user: str
    ) -> tuple[T, LLMUsage]: ...


class GroqLLM:
    def __init__(self, settings: Settings, client: Any | None = None):
        self._model = settings.groq_model
        # The SDK itself retries rate limits, timeouts and server errors with backoff.
        self._client = client or groq.Groq(
            api_key=settings.groq_api_key.get_secret_value(),
            timeout=settings.llm_timeout_seconds,
            max_retries=3,
        )

    def complete[T: BaseModel](self, schema: type[T], system: str, user: str) -> tuple[T, LLMUsage]:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        usage = LLMUsage()
        problem = ""

        while usage.attempts < MAX_ATTEMPTS:
            usage.attempts += 1
            content = self._call(schema, messages, usage)
            try:
                return schema.model_validate_json(content), usage
            except ValidationError as error:
                problem = _describe(error)
            messages = messages[:2] + [
                {"role": "assistant", "content": content or "(empty)"},
                {"role": "user", "content": f"That was invalid: {problem}. Return corrected JSON."},
            ]

        raise LLMOutputError(f"No valid {schema.__name__}: {problem}", usage)

    def _call(self, schema: type[BaseModel], messages: list[dict], usage: LLMUsage) -> str:
        started = time.perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=0,
                reasoning_effort="low",
                max_completion_tokens=2000,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema.__name__,
                        "strict": True,
                        "schema": schema.model_json_schema(),
                    },
                },
            )
        except groq.APIError as error:
            # Keep only the error type: provider messages can contain account details.
            raise LLMUnavailableError(f"Groq request failed ({type(error).__name__})") from error
        finally:
            usage.latency_seconds += time.perf_counter() - started

        if response.usage:
            usage.input_tokens += response.usage.prompt_tokens
            usage.output_tokens += response.usage.completion_tokens
        return response.choices[0].message.content or ""


def _describe(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(map(str, e['loc'])) or 'response'}: {e['msg']}" for e in error.errors()
    )
