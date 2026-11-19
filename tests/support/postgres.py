"""Helpers that isolate PostgreSQL integration tests from the real catalog."""

from __future__ import annotations

import unittest
import uuid
from contextlib import contextmanager
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import psycopg
from psycopg import sql

from product_advisor.db.connection import connect_database, get_database_url


_POSTGRES_UNAVAILABLE: str | None = None


def _url_with_search_path(database_url: str, schema: str) -> str:
    parts = urlsplit(database_url)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query["options"] = f"-csearch_path={schema}"
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


@contextmanager
def temporary_postgres_schema():
    """Create a unique schema and always remove it after one test."""
    global _POSTGRES_UNAVAILABLE
    if _POSTGRES_UNAVAILABLE:
        raise unittest.SkipTest(_POSTGRES_UNAVAILABLE)

    schema = f"test_{uuid.uuid4().hex}"
    database_url = get_database_url()
    try:
        admin_connection = connect_database(database_url, connect_timeout=2)
    except (psycopg.Error, ValueError) as error:
        _POSTGRES_UNAVAILABLE = (
            "PostgreSQL test chưa sẵn sàng; hãy chạy `docker compose up -d postgres`."
        )
        raise unittest.SkipTest(_POSTGRES_UNAVAILABLE) from error

    try:
        admin_connection.execute(
            sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema))
        )
        yield _url_with_search_path(database_url, schema)
    finally:
        admin_connection.execute(
            sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(schema))
        )
        admin_connection.close()
