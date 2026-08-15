from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "Hybrid Recommender API"
    app_env: str = "development"
    log_level: str = "INFO"
    artifact_path: Path = Path("artifacts/recommender.joblib")
    bootstrap_demo: bool = False
    database_url: str | None = None
    redis_url: str | None = None
    cache_ttl_seconds: int = Field(default=300, ge=1, le=86_400)
    default_limit: int = Field(default=10, ge=1, le=50)
    max_limit: int = Field(default=50, ge=1, le=100)


@lru_cache
def get_settings() -> Settings:
    return Settings()
