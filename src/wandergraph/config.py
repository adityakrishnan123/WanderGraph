from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration from environment variables or a local .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    groq_api_key: SecretStr  # SecretStr keeps the key out of logs and reprs
    groq_model: str = "openai/gpt-oss-20b"  # reads the request
    groq_planner_model: str = "openai/gpt-oss-120b"  # researches and plans the trip
    llm_timeout_seconds: float = 30.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
