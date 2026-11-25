"""Nhập dữ liệu SQLite cũ vào PostgreSQL đã chuẩn hóa."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path

from product_advisor.catalog.schema import CANONICAL_COLUMNS
from product_advisor.config import LEGACY_SQLITE_PATH
from product_advisor.db.connection import connect_database
from product_advisor.db.repository import _raise_for_issues, _upsert_normalized_product, validate_database, validate_database_rows
from product_advisor.db.schema import initialize_database


def _read_legacy_sqlite(sqlite_path: Path) -> tuple[list[dict], list[dict]]:
    if not sqlite_path.is_file():
        raise ValueError(f"Không tìm thấy SQLite backup: {sqlite_path}")
    uri = f"file:{sqlite_path.resolve().as_posix()}?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            connection.row_factory = sqlite3.Row
            product_columns = ", ".join(CANONICAL_COLUMNS)
            products = [
                dict(row)
                for row in connection.execute(
                    f"SELECT {product_columns}, created_at, updated_at "
                    "FROM products ORDER BY id"
                ).fetchall()
            ]
            histories = [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM price_availability_history ORDER BY history_id"
                ).fetchall()
            ]
    except sqlite3.Error as error:
        raise ValueError("SQLite backup không có schema hợp lệ để migration.") from error
    _raise_for_issues(validate_database_rows(products))
    return products, histories


def migrate_sqlite_database(
    sqlite_path: Path = LEGACY_SQLITE_PATH,
    database_url: str | None = None,
) -> tuple[int, int]:
    """Copy legacy SQLite products/history into normalized PostgreSQL."""
    products, histories = _read_legacy_sqlite(sqlite_path)
    initialize_database(database_url)
    connection = connect_database(database_url)
    try:
        destination_ids = {
            row["id"] for row in connection.execute("SELECT id FROM products").fetchall()
        }
        source_ids = {row["id"] for row in products}
        extra_ids = sorted(destination_ids - source_ids)
        if extra_ids:
            raise ValueError(
                "PostgreSQL có sản phẩm không tồn tại trong SQLite nguồn: "
                + ", ".join(extra_ids)
            )
        with connection.transaction():
            offer_ids: dict[str, int] = {}
            for row in products:
                offer_ids[row["id"]] = _upsert_normalized_product(
                    connection,
                    row,
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                )
            for row in histories:
                connection.execute(
                    """
                    INSERT INTO price_availability_history (
                        history_id, offer_id, product_id, estimated_price_vnd,
                        price_display_vnd, price_source_name, price_source_url,
                        price_source_product_id, price_checked_at,
                        availability_status, availability_checked_at, recorded_at
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT DO NOTHING
                    """,
                    (row["history_id"], offer_ids[row["product_id"]]) + tuple(
                        row[column]
                        for column in (
                            "product_id",
                            "estimated_price_vnd",
                            "price_display_vnd",
                            "price_source_name",
                            "price_source_url",
                            "price_source_product_id",
                            "price_checked_at",
                            "availability_status",
                            "availability_checked_at",
                            "recorded_at",
                        )
                    ),
                )
            connection.execute(
                """
                SELECT setval(
                    pg_get_serial_sequence('price_availability_history', 'history_id'),
                    COALESCE((SELECT MAX(history_id)
                              FROM price_availability_history), 1),
                    EXISTS(SELECT 1 FROM price_availability_history)
                )
                """
            )
            migrated_products = connection.execute(
                "SELECT COUNT(*) AS count FROM products"
            ).fetchone()["count"]
            migrated_histories = connection.execute(
                "SELECT COUNT(*) AS count FROM price_availability_history"
            ).fetchone()["count"]
            if migrated_products != len(products) or migrated_histories != len(histories):
                raise ValueError(
                    "Số lượng sau migration không khớp SQLite: "
                    f"products {migrated_products}/{len(products)}, "
                    f"history {migrated_histories}/{len(histories)}."
                )
    finally:
        connection.close()
    return validate_database(database_url)

