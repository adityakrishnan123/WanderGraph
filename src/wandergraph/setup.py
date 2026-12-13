"""Builds the parts of one trip from the settings, for the terminal and the web page."""

from collections.abc import Callable

import httpx

from wandergraph.agent import AgentLLM
from wandergraph.config import Settings
from wandergraph.google_travel import SerpApiProvider
from wandergraph.limits import UsageLimiter
from wandergraph.llm import HostedLLM, LLMWithBackup
from wandergraph.tracing import Trace
from wandergraph.travel_options import SampleTravelProvider, TravelProvider


def new_llm(settings: Settings, trace: Trace, on_step: Callable[[str], None]) -> AgentLLM:
    """The main LLM with its backup. Both share the limits of one trip."""
    limiter = UsageLimiter(settings.max_llm_calls_per_trip, settings.max_tokens_per_trip)
    llm = HostedLLM(settings, limiter=limiter, trace=trace)
    if not settings.backup:
        return llm
    return LLMWithBackup(
        llm,
        HostedLLM(settings.backup, limiter=limiter, trace=trace),
        lambda why: on_step(f"{why} Switching to the backup provider."),
    )


def new_provider(settings: Settings, client: httpx.Client, trace: Trace) -> TravelProvider:
    if settings.serpapi_api_key:
        return SerpApiProvider(settings.serpapi_api_key, client, trace=trace)
    return SampleTravelProvider()
