from functools import lru_cache
from typing import Literal, Self

from pydantic import BaseModel, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Provider(BaseModel):
    """A hosted LLM service with an OpenAI-compatible API."""

    name: str
    base_url: str
    default_model: str
    calls_per_minute: int  # the free plan's limit


PROVIDERS = {
    "gemini": Provider(
        name="Gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        default_model="gemini-3.5-flash-lite",
        calls_per_minute=15,
    ),
    "groq": Provider(
        name="Groq",
        base_url="https://api.groq.com/openai/v1",
        default_model="openai/gpt-oss-120b",
        calls_per_minute=30,
    ),
}


class Settings(BaseSettings):
    """Configuration from environment variables or a local .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    llm_provider: Literal["gemini", "groq"] = "gemini"
    gemini_api_key: SecretStr | None = None  # SecretStr keeps keys out of logs and reprs
    groq_api_key: SecretStr | None = None
    serpapi_api_key: SecretStr | None = None  # without it, flights and hotels are sample data
    llm_model: str = ""  # empty means the provider's default
    llm_timeout_seconds: float = 60.0
    max_llm_calls_per_trip: int = 30
    max_tokens_per_trip: int = 40_000  # a typical trip uses about 8,000

    # For the web page, so that visitors can't use up the free plans.
    max_trips_per_day: int = 20
    max_trips_per_visitor_per_hour: int = 5
    max_browse_searches_per_day: int = 30  # new ones. Saved results don't count

    @model_validator(mode="after")
    def _has_key(self) -> Self:
        if not self.api_key:
            raise ValueError(f"{self.llm_provider.upper()}_API_KEY is missing.")
        return self

    @property
    def provider(self) -> Provider:
        return PROVIDERS[self.llm_provider]

    @property
    def backup(self) -> "Settings | None":
        """Groq, if its key is set, for when Gemini is overloaded or its limit is reached."""
        if self.llm_provider != "gemini" or not self.groq_api_key:
            return None
        return self.model_copy(update={"llm_provider": "groq", "llm_model": ""})

    @property
    def model(self) -> str:
        return self.llm_model or self.provider.default_model

    @property
    def api_key(self) -> str:
        key = self.gemini_api_key if self.llm_provider == "gemini" else self.groq_api_key
        return key.get_secret_value() if key else ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
