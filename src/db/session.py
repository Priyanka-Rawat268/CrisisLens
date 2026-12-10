"""SQLAlchemy engine and PostgreSQL + PostGIS + pgvector session helpers."""

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.config import get_settings


def get_engine(database_url: str | None = None) -> Engine:
    """Create SQLAlchemy engine for PostgreSQL + PostGIS + pgvector."""
    url = database_url or get_settings().database_url
    return create_engine(
        url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 2},
        future=True,
    )


@contextmanager
def db_connection(database_url: str | None = None) -> Iterator:
    """Transactional database connection context manager."""
    engine = get_engine(database_url)
    with engine.begin() as conn:
        yield conn


def check_db_health(database_url: str | None = None) -> dict:
    """Verify PostgreSQL connectivity and that PostGIS + pgvector extensions are active."""
    try:
        with db_connection(database_url) as conn:
            pg_version = conn.execute(text("SELECT version()")).scalar_one()
            postgis = conn.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'postgis'")
            ).scalar_one_or_none()
            pgvector = conn.execute(
                text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
            ).scalar_one_or_none()
        return {
            "connected": True,
            "postgres_version": pg_version.split(",")[0] if pg_version else None,
            "postgis_version": postgis,
            "pgvector_version": pgvector,
        }
    except Exception as exc:
        return {
            "connected": False,
            "error": str(exc),
        }


def init_schema(database_url: str | None = None) -> None:
    """Apply src/db/schema.sql idempotently against PostgreSQL."""
    schema_path = Path(__file__).resolve().parent / "schema.sql"
    sql = schema_path.read_text(encoding="utf-8")
    with db_connection(database_url) as conn:
        conn.execute(text(sql))
