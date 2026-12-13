from types import SimpleNamespace

import groq
import httpx
import pytest
from pydantic import BaseModel

from wandergraph.config import Settings
from wandergraph.llm import GroqLLM, LLMOutputError, LLMUnavailableError
from wandergraph.schemas import TripDraft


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
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )


def llm(client) -> GroqLLM:
    return GroqLLM(Settings(groq_api_key="test", _env_file=None), client)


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
