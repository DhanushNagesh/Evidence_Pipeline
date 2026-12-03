"""Settings read from the environment and the project's `.env` file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    # The .env path is anchored to the project root, not the working directory, so scripts run
    # from eval/ or tests/ see the same file. Fragile: a git worktree has its own root and no .env
    # (it is gitignored), so copy .env into each worktree. Real env vars override the file.
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str | None = None
    gemini_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    ncbi_api_key: SecretStr | None = None
    ncbi_email: str | None = None
    phase_budget_usd: float = Field(default=25.0, gt=0)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
