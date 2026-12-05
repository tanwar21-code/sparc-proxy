"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for SPARC Proxy."""

    ollama_url: str = "http://127.0.0.1:11434/v1/chat/completions"
    local_model: str = "qwen2.5:7b"
    redis_url: str = "redis://localhost:6379"
    cache_similarity_threshold: float = 0.92
    cache_ttl_seconds: int = 86400
    frontier_api_url: str = "https://api.groq.com/openai/v1/chat/completions"
    frontier_api_key: str = ""
    frontier_model: str = "llama-3.3-70b-versatile"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


settings = get_settings()
