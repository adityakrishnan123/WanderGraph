from types import SimpleNamespace

import groq
import httpx
import pytest
from pydantic import BaseModel

from wandergraph.config import Settings
from wandergraph.limits import UsageLimiter
from wandergraph.llm import GroqLLM, LLMOutputError, LLMUnavailableError, UsageLimitError
from wandergraph.schemas import TripDraft

SETTINGS = Settings(groq_api_key="test", _env_file=None)


class City(BaseModel):
    name: str


class FakeClient:
    """Stands in for the Groq client and replays scripted replies."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        # A list stands for tool calls, anything else is text.
        calls = reply if isinstance(reply, list) else None
        message = SimpleNamespace(content=None if calls else reply, tool_calls=calls)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )


def llm(client) -> GroqLLM:
    return GroqLLM(SETTINGS, client)


def test_valid_output():
    value, usage = llm(FakeClient('{"name": "Tokyo"}')).complete(City, "system", "user")
    assert value.name == "Tokyo"
    assert (usage.attempts, usage.input_tokens, usage.output_tokens) == (1, 10, 5)


def test_invalid_output_is_repaired_once():
    client = FakeClient('{"nme": "Tokyo"}', '{"name": "Tokyo"}')
    value, usage = llm(client).complete(City, "system", "user")
    assert value.name == "Tokyo"
    assert (usage.attempts, usage.input_tokens) == (2, 20)
    assert "name: Field required" in client.requests[1]["messages"][-1]["content"]


def test_gives_up_after_one_repair():
    client = FakeClient("not json", None)
    with pytest.raises(LLMOutputError) as caught:
        llm(client).complete(City, "system", "user")
    assert caught.value.usage.attempts == 2
    assert client.replies == []


def test_provider_errors_do_not_leak_details():
    error = groq.APIConnectionError(
        message="secret detail", request=httpx.Request("POST", "https://example.com")
    )
    with pytest.raises(LLMUnavailableError) as caught:
        llm(FakeClient(error)).complete(City, "system", "user")
    assert "secret detail" not in str(caught.value)


def test_trip_draft_meets_strict_mode_rules():
    schema = TripDraft.model_json_schema()
    assert set(schema["required"]) == set(schema["properties"])
    assert schema["additionalProperties"] is False


def rejected(code: str) -> groq.BadRequestError:
    response = httpx.Response(400, request=httpx.Request("POST", "https://example.com"))
    body = {"error": {"code": code, "message": "Bad JSON", "failed_generation": "I can't"}}
    return groq.BadRequestError("bad request", response=response, body=body)


def test_output_rejected_by_groq_is_repaired():
    """Strict mode still lets malformed JSON through sometimes, as an HTTP 400."""
    client = FakeClient(rejected("json_validate_failed"), '{"name": "Tokyo"}')
    value, usage = llm(client).complete(City, "system", "user")
    assert value.name == "Tokyo"
    assert usage.attempts == 2
    assert client.requests[1]["messages"][2]["content"] == "I can't"


def test_other_bad_requests_are_not_repaired():
    client = FakeClient(rejected("model_not_found"))
    with pytest.raises(LLMUnavailableError):
        llm(client).complete(City, "system", "user")


def test_chat_returns_tool_calls():
    call = SimpleNamespace(
        id="1", function=SimpleNamespace(name="get_weather", arguments='{"city": "Goa"}')
    )
    reply, _ = llm(FakeClient([call])).chat([], [])
    assert reply["tool_calls"][0]["function"]["name"] == "get_weather"


def test_malformed_tool_call_is_retried_once():
    reply, usage = llm(FakeClient(rejected("tool_use_failed"), "done")).chat([], [])
    assert (reply, usage.attempts) == ({"role": "assistant", "content": "done"}, 2)

    with pytest.raises(LLMOutputError):
        llm(FakeClient(rejected("tool_use_failed"), rejected("tool_use_failed"))).chat([], [])


def test_rate_limit_says_when_to_retry():
    response = httpx.Response(
        429, headers={"retry-after": "90"}, request=httpx.Request("POST", "https://example.com")
    )
    error = groq.RateLimitError("org_secret used its tokens", response=response, body=None)
    with pytest.raises(LLMUnavailableError, match="in 90 seconds") as caught:
        llm(FakeClient(error)).chat([], [])
    assert "org_secret" not in str(caught.value)


def test_the_limit_is_shared_and_stops_before_calling():
    limiter = UsageLimiter(max_calls=2, max_tokens=10_000)
    first, second = FakeClient("a", "b"), FakeClient("c")
    GroqLLM(SETTINGS, client=first, limiter=limiter).chat([], [])
    GroqLLM(SETTINGS, client=second, limiter=limiter).chat([], [])
    with pytest.raises(UsageLimitError):
        GroqLLM(SETTINGS, client=first, limiter=limiter).chat([], [])
    assert len(first.requests) == 1


def test_tokens_count_towards_the_limit():
    limiter = UsageLimiter(max_calls=100, max_tokens=1)
    GroqLLM(SETTINGS, client=FakeClient("a"), limiter=limiter).chat([], [])
    assert limiter.reached
