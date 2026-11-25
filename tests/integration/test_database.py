"""Integration tests for PostgreSQL as the catalog source of truth."""

from __future__ import annotations

import csv
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

import psycopg

from product_advisor.db.repository import (
    export_database,
    import_canonical_directory,
    import_product_rows,
    load_product_rows,
    validate_database,
)
from product_advisor.catalog.schema import CANONICAL_COLUMNS
from product_advisor.db.connection import connect_database
from product_advisor.db.schema import initialize_database
from product_advisor.db.transfer import migrate_sqlite_database
from tests.support.postgres import temporary_postgres_schema
from tests.unit.test_catalog import complete_product


def database_product(product_id: str, *, model_number: int = 1) -> dict:
    row = complete_product("tablet", product_id)
    today = date.today().isoformat()
    row.update(
        {
            "brand": f"Brand {model_number}",
            "model": f"Model {model_number}",
            "price_source_product_id": f"SKU-{model_number:03d}",
            "spec_verified_at": today,
            "price_checked_at": today,
            "availability_checked_at": today,
        }
    )
    return row


def create_legacy_sqlite(sqlite_path: Path, row: dict) -> None:
    """Create the smallest valid legacy SQLite catalog for migration tests."""
    product_columns = [
        f"{column} {'INTEGER' if column == 'estimated_price_vnd' else 'TEXT'} NOT NULL"
        for column in CANONICAL_COLUMNS
    ]
    product_columns[0] += " PRIMARY KEY"
    with closing(sqlite3.connect(sqlite_path)) as connection:
        connection.execute(
            f"CREATE TABLE products ({', '.join(product_columns)}, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
        )
        connection.execute(
            """
            CREATE TABLE price_availability_history (
                history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                product_id TEXT NOT NULL,
                estimated_price_vnd INTEGER NOT NULL,
                price_display_vnd TEXT NOT NULL,
                price_source_name TEXT NOT NULL,
                price_source_url TEXT NOT NULL,
                price_source_product_id TEXT NOT NULL,
                price_checked_at TEXT NOT NULL,
                availability_status TEXT NOT NULL,
                availability_checked_at TEXT NOT NULL,
                recorded_at TEXT NOT NULL
            )
            """
        )
        timestamp = "2026-11-16T00:00:00+00:00"
        values = [
            int(row[column]) if column == "estimated_price_vnd" else row[column]
            for column in CANONICAL_COLUMNS
        ]
        placeholders = ", ".join("?" for _ in range(len(CANONICAL_COLUMNS) + 2))
        connection.execute(
            f"INSERT INTO products ({', '.join(CANONICAL_COLUMNS)}, created_at, updated_at) VALUES ({placeholders})",
            (*values, timestamp, timestamp),
        )
        connection.execute(
            """
            INSERT INTO price_availability_history (
                product_id, estimated_price_vnd, price_display_vnd,
                price_source_name, price_source_url, price_source_product_id,
                price_checked_at, availability_status,
                availability_checked_at, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["id"],
                int(row["estimated_price_vnd"]),
                row["price_display_vnd"],
                row["price_source_name"],
                row["price_source_url"],
                row["price_source_product_id"],
                row["price_checked_at"],
                row["availability_status"],
                row["availability_checked_at"],
                timestamp,
            ),
        )
        connection.commit()


class DatabaseSchemaTests(unittest.TestCase):
    def test_init_is_idempotent_and_preserves_products(self):
        with temporary_postgres_schema() as database_url:
            initialize_database(database_url)
            import_product_rows([database_product("TAB301")], database_url)
            initialize_database(database_url)

            rows = load_product_rows(database_url)
            self.assertEqual([row["id"] for row in rows], ["TAB301"])
            with connect_database(database_url) as connection:
                versions = connection.execute(
                    "SELECT version FROM schema_migrations ORDER BY version"
                ).fetchall()
            self.assertEqual(
                versions,
                [{"version": 1}, {"version": 2}, {"version": 3}],
            )

    def test_normalized_tables_keep_one_specification_row_per_product(self):
        with temporary_postgres_schema() as database_url:
            rows = []
            for category, product_id, model_number in (
                ("laptop", "LAP301", 1),
                ("smartphone", "PHN301", 2),
                ("tablet", "TAB301", 3),
            ):
                row = complete_product(category, product_id)
                today = date.today().isoformat()
                row.update(
                    {
                        "brand": f"Brand {model_number}",
                        "model": f"Model {model_number}",
                        "price_source_product_id": f"SKU-{model_number:03d}",
                        "spec_verified_at": today,
                        "price_checked_at": today,
                        "availability_checked_at": today,
                    }
                )
                rows.append(row)

            import_product_rows(rows, database_url)
            with connect_database(database_url) as connection:
                counts = {
                    table: connection.execute(
                        f"SELECT COUNT(*) AS count FROM {table}"
                    ).fetchone()["count"]
                    for table in (
                        "products",
                        "laptop_specifications",
                        "smartphone_specifications",
                        "tablet_specifications",
                        "product_contents",
                        "product_offers",
                        "product_catalog_flat",
                    )
                }

            self.assertEqual(counts["products"], 3)
            self.assertEqual(counts["laptop_specifications"], 1)
            self.assertEqual(counts["smartphone_specifications"], 1)
            self.assertEqual(counts["tablet_specifications"], 1)
            self.assertEqual(counts["product_contents"], 3)
            self.assertEqual(counts["product_offers"], 3)
            self.assertEqual(counts["product_catalog_flat"], 3)

    def test_database_rejects_specification_in_wrong_category_table(self):
        with temporary_postgres_schema() as database_url:
            import_product_rows([database_product("TAB301")], database_url)

            with connect_database(database_url) as connection:
                with self.assertRaises(psycopg.errors.RaiseException):
                    connection.execute(
                        """
                        INSERT INTO laptop_specifications
                        SELECT * FROM tablet_specifications
                        WHERE product_id = 'TAB301'
                        """
                    )

    def test_import_is_atomic_when_one_row_is_invalid(self):
        with temporary_postgres_schema() as database_url:
            original = database_product("TAB301", model_number=1)
            import_product_rows([original], database_url)
            invalid = database_product("TAB303", model_number=3)
            invalid["spec_source_url"] = "https://untrusted.example/spec"

            with self.assertRaisesRegex(ValueError, "spec_source_url"):
                import_product_rows(
                    [database_product("TAB302", model_number=2), invalid],
                    database_url,
                )

            self.assertEqual(
                [row["id"] for row in load_product_rows(database_url)],
                ["TAB301"],
            )

    def test_import_rejects_missing_and_stale_fields(self):
        cases = []
        missing = database_product("TAB301", model_number=1)
        missing["processor"] = ""
        cases.append((missing, "processor"))
        stale_price = database_product("TAB302", model_number=2)
        stale_price["price_checked_at"] = (date.today() - timedelta(days=31)).isoformat()
        cases.append((stale_price, "price_checked_at"))
        stale_stock = database_product("TAB303", model_number=3)
        stale_stock["availability_checked_at"] = (
            date.today() - timedelta(days=8)
        ).isoformat()
        cases.append((stale_stock, "availability_checked_at"))

        for row, expected_field in cases:
            with self.subTest(field=expected_field), temporary_postgres_schema() as database_url:
                with self.assertRaisesRegex(ValueError, expected_field):
                    import_product_rows([row], database_url)

    def test_import_rejects_duplicate_brand_model_and_sku(self):
        first = database_product("TAB301", model_number=1)
        duplicate_model = database_product("TAB302", model_number=2)
        duplicate_model["brand"] = first["brand"].lower()
        duplicate_model["model"] = first["model"].upper()
        duplicate_sku = database_product("TAB303", model_number=3)
        duplicate_sku["price_source_product_id"] = first["price_source_product_id"]

        for rows, expected_field in (
            ([first, duplicate_model], "model"),
            ([first, duplicate_sku], "price_source_product_id"),
        ):
            with self.subTest(field=expected_field), temporary_postgres_schema() as database_url:
                with self.assertRaisesRegex(ValueError, expected_field):
                    import_product_rows(rows, database_url)


class DatabaseHistoryTests(unittest.TestCase):
    def test_multiple_retailer_offers_keep_lowest_in_stock_price(self):
        with temporary_postgres_schema() as database_url:
            fpt = database_product("TAB301")
            import_product_rows([fpt], database_url)
            cellphones = dict(fpt)
            cellphones.update(
                {
                    "estimated_price_vnd": "8000000",
                    "price_display_vnd": "8,000,000",
                    "price_source_name": "CellphoneS",
                    "price_source_url": "https://cellphones.com.vn/test.html",
                    "price_source_product_id": "CPS-001",
                }
            )
            import_product_rows([cellphones], database_url)

            with connect_database(database_url) as connection:
                offer_count = connection.execute(
                    "SELECT COUNT(*) AS count FROM product_offers WHERE product_id = 'TAB301'"
                ).fetchone()["count"]
            row = load_product_rows(database_url)[0]
            self.assertEqual(offer_count, 2)
            self.assertEqual(row["estimated_price_vnd"], "8000000")
            self.assertEqual(row["price_source_name"], "CellphoneS")

    def test_unchanged_import_does_not_duplicate_history(self):
        with temporary_postgres_schema() as database_url:
            row = database_product("TAB301")
            yesterday = (date.today() - timedelta(days=1)).isoformat()
            row["price_checked_at"] = yesterday
            row["availability_checked_at"] = yesterday
            import_product_rows([row], database_url)
            checked_again = dict(row)
            checked_again["price_checked_at"] = date.today().isoformat()
            checked_again["availability_checked_at"] = date.today().isoformat()
            import_product_rows([checked_again], database_url)

            product_count, history_count = validate_database(database_url)
            self.assertEqual(product_count, 1)
            self.assertEqual(history_count, 1)

    def test_price_or_availability_change_creates_history_snapshot(self):
        with temporary_postgres_schema() as database_url:
            row = database_product("TAB301")
            import_product_rows([row], database_url)
            changed = dict(row)
            changed["estimated_price_vnd"] = "12000000"
            changed["price_display_vnd"] = "12,000,000"
            changed["availability_status"] = "out_of_stock"
            import_product_rows([changed], database_url)

            products = load_product_rows(database_url)
            _, history_count = validate_database(database_url)
            self.assertEqual(products[0]["estimated_price_vnd"], "12000000")
            self.assertEqual(products[0]["availability_status"], "out_of_stock")
            self.assertEqual(history_count, 2)


class DatabaseRoundTripTests(unittest.TestCase):
    def test_export_can_be_imported_without_data_loss(self):
        with temporary_postgres_schema() as database_url, tempfile.TemporaryDirectory() as temporary_dir:
            export_path = Path(temporary_dir) / "canonical" / "products.csv"
            original_rows = [
                database_product("TAB301", model_number=1),
                database_product("TAB302", model_number=2),
            ]
            import_product_rows(original_rows, database_url)
            export_database(export_path, database_url)
            before = load_product_rows(database_url)

            with connect_database(database_url) as connection:
                connection.execute("TRUNCATE products CASCADE")
            imported_count = import_canonical_directory(export_path.parent, database_url)

            self.assertEqual(imported_count, 2)
            self.assertEqual(load_product_rows(database_url), before)
            with export_path.open(encoding="utf-8-sig", newline="") as file:
                self.assertEqual(len(list(csv.DictReader(file))), 2)


class DatabaseMigrationTests(unittest.TestCase):
    def test_sqlite_migration_is_read_only_and_idempotent(self):
        with temporary_postgres_schema() as database_url, tempfile.TemporaryDirectory() as temporary_dir:
            sqlite_path = Path(temporary_dir) / "legacy.db"
            row = database_product("TAB301")
            create_legacy_sqlite(sqlite_path, row)
            before = sqlite_path.read_bytes()

            self.assertEqual(
                migrate_sqlite_database(sqlite_path, database_url),
                (1, 1),
            )
            self.assertEqual(
                migrate_sqlite_database(sqlite_path, database_url),
                (1, 1),
            )
            self.assertEqual(sqlite_path.read_bytes(), before)
            self.assertEqual(load_product_rows(database_url)[0]["id"], "TAB301")


if __name__ == "__main__":
    unittest.main(verbosity=2)
