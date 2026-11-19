"""Kết nối PostgreSQL và cấu hình URL database."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from urllib.parse import quote_plus

import psycopg
from psycopg.rows import dict_row

from product_advisor.config import PROJECT_ROOT  # nạp .env tập trung


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_database_url(database_url: str | None = None) -> str:
    """Return an explicit URL or build one from POSTGRES_* environment values."""
    if database_url:
        return database_url

    configured_url = os.getenv("DATABASE_URL", "").strip()
    if configured_url:
        return configured_url

    password = os.getenv("POSTGRES_PASSWORD", "").strip()
    if not password:
        raise ValueError(
            "Thiếu POSTGRES_PASSWORD hoặc DATABASE_URL trong .env. "
            "Hãy cấu hình PostgreSQL trước khi chạy lệnh database."
        )

    user = os.getenv("POSTGRES_USER", "rag_user").strip() or "rag_user"
    database = os.getenv("POSTGRES_DB", "rag_products").strip() or "rag_products"
    host = os.getenv("POSTGRES_HOST", "localhost").strip() or "localhost"
    port = os.getenv("POSTGRES_PORT", "5432").strip() or "5432"
    return (
        f"postgresql://{quote_plus(user)}:{quote_plus(password)}@"
        f"{host}:{port}/{quote_plus(database)}"
    )


def connect_database(
    database_url: str | None = None,
    *,
    connect_timeout: int = 10,
) -> psycopg.Connection:
    """Open PostgreSQL using dict rows and explicit transaction blocks."""
    return psycopg.connect(
        get_database_url(database_url),
        autocommit=True,
        connect_timeout=connect_timeout,
        row_factory=dict_row,
    )

