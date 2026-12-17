"""Typed runtime configuration, loaded from environment variables and `.env`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

RESOURCES = Path(__file__).resolve().parent / "resources"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EVALS_", env_file=".env", extra="ignore", populate_by_name=True
    )

    database_url: str = "postgresql+psycopg://evals:evals@localhost:5432/evals"

    # --- the three things an eval run varies ------------------------------
    provider: str = "heuristic"  # anthropic | openai | heuristic | replay
    model: str = ""  # empty -> provider default
    prompt_version: str = "v1"
    workflow: str = "two_step"  # two_step | single_shot

    anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("ANTHROPIC_API_KEY", "EVALS_ANTHROPIC_API_KEY")
    )
    openai_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("OPENAI_API_KEY", "EVALS_OPENAI_API_KEY")
    )
    openai_base_url: str | None = None
    cassette: Path | None = None  # replay provider: recorded responses

    # --- per-case hard limits ---------------------------------------------
    max_llm_calls: int = 6
    max_cost_usd: float = 0.50
    llm_timeout_s: float = 120.0
    llm_max_retries: int = 3

    # --- input shaping ----------------------------------------------------
    max_log_chars: int = 24_000
    max_file_chars: int = 8_000

    # --- resources (override to bring your own prompts / thresholds) ------
    prompts_dir: Path = RESOURCES / "prompts"
    pricing_file: Path = RESOURCES / "pricing.yaml"
    gates_file: Path = RESOURCES / "gates.yaml"

    # --- observability ----------------------------------------------------
    log_json: bool = False
    otel_console: bool = False


@lru_cache
def get_settings() -> Settings:
    return Settings()
