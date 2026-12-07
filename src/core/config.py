from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized application settings with automatic validation."""

    app_name: str = "Enterprise Knowledge Engine"
    environment: str = "development"
    api_secret_key: str = "eke-secret-key-2026"

    groq_api_key: str
    fast_llm_model: str = "openai/gpt-oss-20b"
    reasoning_llm_model: str = "openai/gpt-oss-120b"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "BAAI/bge-reranker-base"

    qdrant_path: str = "./data/processed/qdrant_db"
    bm25_index_path: str = "./data/processed/bm25_index.pkl"
    sqlite_db_url: str = "sqlite:///./data/processed/observability.db"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache()
def get_settings() -> Settings:
    """Return a cached singleton instance of application settings."""
    return Settings()
