from __future__ import annotations

from functools import lru_cache
from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM / API keys
    anthropic_api_key: str = Field(..., description="Anthropic API key")
    tavily_api_key: str = Field(..., description="Tavily search API key")

    # LLM configuration
    llm_model: str = Field(default="claude-sonnet-4-6", description="Claude model identifier")
    llm_temperature: float = Field(default=0.0, ge=0.0, le=1.0, description="LLM sampling temperature")

    # Workflow limits
    max_iterations: int = Field(default=10, ge=1, description="Maximum agent iterations before forced stop")
    quality_threshold: float = Field(default=0.8, ge=0.0, le=1.0, description="Minimum quality score to skip re-planning")

    # Server / CORS
    cors_origins: List[str] = Field(
        default=["http://localhost:3000"],
        description="Allowed CORS origins",
    )
    debug: bool = Field(default=False, description="Enable debug mode (verbose logging, reload)")
    api_prefix: str = Field(default="/api/v1", description="URL prefix for all API routes")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()  # type: ignore[call-arg]
