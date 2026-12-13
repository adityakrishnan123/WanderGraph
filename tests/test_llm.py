from types import SimpleNamespace

import httpx
import openai
import pytest
from pydantic import BaseModel, ValidationError

from wandergraph.config import Settings
from wandergraph.limits import UsageLimiter
from wandergraph.llm import (
    MAX_SENDS,
    HostedLLM,
    LLMOutputError,
    LLMUnavailableError,
    LLMWithBackup,
    UsageLimitError,
)
from wandergraph.schemas import TripDraft

SETTINGS = Settings(llm_provider="groq", groq_api_key="test", _env_file=None)


class City(BaseModel):
    name: str


class FakeClient:
    """Stands in for the OpenAI client and replays scripted replies."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        self.requests.append(request)
        # A final error repeats, like a provider that stays down.
        if len(self.replies) == 1 and isinstance(self.replies[0], Exception):
            raise self.replies[0]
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


@pytest.fixture(autouse=True)
def waits(monkeypatch) -> list[float]:
    waited = []
    monkeypatch.setattr("wandergraph.llm.time.sleep", waited.append)
    return waited


def llm(client) -> HostedLLM:
    return HostedLLM(SETTINGS, client)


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
    error = openai.APIConnectionError(
        message="secret detail", request=httpx.Request("POST", "https://example.com")
    )
    with pytest.raises(LLMUnavailableError) as caught:
        llm(FakeClient(error)).complete(City, "system", "user")
    assert "secret detail" not in str(caught.value)


def test_trip_draft_meets_strict_mode_rules():
    schema = TripDraft.model_json_schema()
    assert set(schema["required"]) == set(schema["properties"])
    assert schema["additionalProperties"] is False


def rejected(code: str) -> openai.BadRequestError:
    response = httpx.Response(400, request=httpx.Request("POST", "https://example.com"))
    body = {"error": {"code": code, "message": "Bad JSON", "failed_generation": "I can't"}}
    return openai.BadRequestError("bad request", response=response, body=body)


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
    error = openai.RateLimitError("org_secret used its tokens", response=response, body=None)
    with pytest.raises(LLMUnavailableError, match="in 90 seconds") as caught:
        llm(FakeClient(error)).chat([], [])
    assert "org_secret" not in str(caught.value)


def test_the_limit_is_shared_and_stops_before_calling():
    limiter = UsageLimiter(max_calls=2, max_tokens=10_000)
    first, second = FakeClient("a", "b"), FakeClient("c")
    HostedLLM(SETTINGS, client=first, limiter=limiter).chat([], [])
    HostedLLM(SETTINGS, client=second, limiter=limiter).chat([], [])
    with pytest.raises(UsageLimitError):
        HostedLLM(SETTINGS, client=first, limiter=limiter).chat([], [])
    assert len(first.requests) == 1


def test_tokens_count_towards_the_limit():
    limiter = UsageLimiter(max_calls=100, max_tokens=1)
    HostedLLM(SETTINGS, client=FakeClient("a"), limiter=limiter).chat([], [])
    assert limiter.reached


def test_gemini_signatures_are_sent_back():
    """Gemini answers HTTP 400 if a tool call comes back without its signature."""
    signature = {"google": {"thought_signature": "abc"}}
    call = SimpleNamespace(
        id="1", function=SimpleNamespace(name="t", arguments="{}"), extra_content=signature
    )
    reply, _ = llm(FakeClient([call])).chat([], [])
    assert reply["tool_calls"][0]["extra_content"] == signature


def test_errors_without_the_usual_body_are_handled():
    """Gemini sends its errors as a list."""
    response = httpx.Response(400, request=httpx.Request("POST", "https://example.com"))
    error = openai.BadRequestError("bad", response=response, body=[{"error": {"code": 400}}])
    with pytest.raises(LLMUnavailableError):
        llm(FakeClient(error)).chat([], [])


def test_calls_wait_for_the_minute_limit(waits):
    model = llm(FakeClient(*["ok"] * 31))  # Groq allows 30 a minute
    for _ in range(30):
        model.chat([], [])
    assert waits == []
    model.chat([], [])
    assert 59 < waits[0] <= 60


def test_the_provider_is_a_setting(monkeypatch):
    for name in ("LLM_PROVIDER", "LLM_MODEL", "GEMINI_API_KEY", "GROQ_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    gemini = Settings(gemini_api_key="g", _env_file=None)
    assert (gemini.model, gemini.api_key) == ("gemini-3.5-flash-lite", "g")
    assert SETTINGS.model == "openai/gpt-oss-120b"
    with pytest.raises(ValidationError, match="GROQ_API_KEY is missing"):
        Settings(llm_provider="groq", gemini_api_key="g", _env_file=None)


def limited(**details) -> openai.RateLimitError:
    request = httpx.Request("POST", "https://example.com")
    response = httpx.Response(429, request=request, headers=details.get("headers"))
    return openai.RateLimitError("slow down", response=response, body=details.get("body"))


def test_temporary_failures_are_retried_after_the_requested_wait(waits):
    gemini = limited(body=[{"error": {"message": "Please retry in 15.9s."}}])
    groq = limited(headers={"retry-after": "7"})
    reply, usage = llm(FakeClient(gemini, groq, down(), "ok")).chat([], [])
    assert reply["content"] == "ok"
    assert waits == [16.9, 7, 8]
    assert usage.attempts == 1  # the model itself was only asked once


def test_a_daily_limit_is_not_waited_for(waits):
    with pytest.raises(LLMUnavailableError, match="in 490 seconds"):
        llm(FakeClient(limited(headers={"retry-after": "490"}))).chat([], [])
    assert waits == []


def down() -> openai.APIConnectionError:
    return openai.APIConnectionError(request=httpx.Request("POST", "https://example.com"))


def with_backup(main, backup, limiter=None):
    switches = []
    pair = [HostedLLM(SETTINGS, client=client, limiter=limiter) for client in (main, backup)]
    return LLMWithBackup(*pair, switches.append), switches


def test_the_backup_takes_over_and_stays():
    main, backup = FakeClient(down()), FakeClient("one", "two")
    model, switches = with_backup(main, backup)
    signed = {"role": "assistant", "tool_calls": [{"id": "1", "extra_content": {"google": {}}}]}
    assert model.chat([signed], [])[0]["content"] == "one"
    assert model.chat([], [])[0]["content"] == "two"
    assert len(main.requests) == MAX_SENDS
    assert len(switches) == 1
    assert backup.requests[0]["messages"][0]["tool_calls"] == [{"id": "1"}]
    assert "extra_content" in signed["tool_calls"][0]  # the original is untouched


def test_the_backup_also_takes_over_structured_answers():
    model, _ = with_backup(FakeClient(down()), FakeClient('{"name": "Tokyo"}'))
    assert model.complete(City, "system", "user")[0].name == "Tokyo"


def test_the_backup_does_not_get_around_the_trip_limit():
    backup = FakeClient("ok")
    model, _ = with_backup(FakeClient(), backup, UsageLimiter(max_calls=0, max_tokens=1))
    with pytest.raises(UsageLimitError):
        model.chat([], [])
    assert backup.requests == []


def test_groq_is_the_backup_only_if_its_key_is_set():
    both = Settings(
        llm_provider="gemini", llm_model="x", gemini_api_key="g", groq_api_key="q", _env_file=None
    )
    assert (both.backup.api_key, both.backup.model) == ("q", "openai/gpt-oss-120b")
    assert SETTINGS.backup is None
