from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_local_files_only: bool = False
    min_relevance_score: float = 0.25
    data_path: Path = Path("app/data/seed_documents.json")
    input_cost_per_1m_tokens: float = 0.075
    output_cost_per_1m_tokens: float = 0.30
    fallback_without_gemini: bool = True

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="RA_",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
