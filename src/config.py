"""Application configuration loaded from environment variables / .env."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized configuration for Crisis Lens Member 3 modules."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # PostgreSQL + PostGIS + pgvector
    database_url: str = (
        "postgresql+psycopg://crisislens:crisislens@localhost:5432/crisislens"
    )

    # JWT Authentication (Synopsis Section 5.2)
    jwt_secret_key: str = "dev-only-change-me-in-production-crisislens"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 120
    coordinator_username: str = "commander"
    coordinator_password: str = "crisislens2026"

    # LLM API for Grounded RAG (Google Gemini)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_embed_model: str = "gemini-embedding-001"
    embedding_dim: int = 768

    # OpenStreetMap caching
    osm_place_name: str = "Dehradun, Uttarakhand, India"
    osm_cache_dir: str = "data/osm_cache"


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
