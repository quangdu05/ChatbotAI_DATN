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
    append_chat_turn,
    create_chat_session,
    delete_chat_session,
    export_database,
    get_chat_messages,
    get_chat_session,
    import_canonical_directory,
    import_product_rows,
    list_chat_sessions,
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
                [
                    {"version": 1},
                    {"version": 2},
                    {"version": 3},
                    {"version": 4},
                    {"version": 5},
                ],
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


class ChatSessionRepositoryTests(unittest.TestCase):
    def test_v4_migration_creates_chat_tables_and_indexes(self):
        with temporary_postgres_schema() as database_url:
            initialize_database(database_url)
            with connect_database(database_url) as connection:
                tables = {
                    row["tablename"]
                    for row in connection.execute(
                        """
                        SELECT tablename FROM pg_tables
                        WHERE schemaname = current_schema()
                        """
                    ).fetchall()
                }
                indexes = {
                    row["indexname"]
                    for row in connection.execute(
                        """
                        SELECT indexname FROM pg_indexes
                        WHERE schemaname = current_schema()
                        """
                    ).fetchall()
                }
            self.assertIn("chat_sessions", tables)
            self.assertIn("chat_messages", tables)
            self.assertIn("ix_chat_sessions_updated_at", indexes)
            self.assertIn("ix_chat_messages_session_id", indexes)

    def test_chat_session_crud_turn_persistence_and_cascade_delete(self):
        with temporary_postgres_schema() as database_url:
            created = create_chat_session(database_url=database_url)
            self.assertEqual(len(created["session_id"]), 12)
            self.assertEqual(created["title"], "Cuộc trò chuyện mới")
            self.assertEqual(created["summary_text"], "")
            self.assertEqual(created["summarized_message_count"], 0)
            self.assertIsNone(created["last_filter"])
            self.assertEqual(created["last_products"], [])

            idempotent = create_chat_session(
                created["session_id"],
                title="Tiêu đề khác",
                database_url=database_url,
            )
            self.assertEqual(idempotent["title"], "Cuộc trò chuyện mới")
            self.assertEqual(idempotent["created_at"], created["created_at"])

            fetched = get_chat_session(created["session_id"], database_url=database_url)
            self.assertEqual(fetched, created)
            self.assertIsNone(get_chat_session("missing-id", database_url=database_url))

            sample_products = [
                {
                    "document": "Laptop Asus Vivobook 15",
                    "metadata": {
                        "id": "LAP001",
                        "brand": "Asus",
                        "model": "Vivobook 15",
                        "price_display_vnd": "15,990,000",
                    },
                }
            ]
            sample_filter = {"$and": [{"category": "laptop"}, {"price_vnd": {"$lte": 20000000}}]}
            long_question = (
                "  Tìm giúp mình laptop sinh viên học tập pin lâu dưới 20 triệu để mang đi học hằng ngày  "
            )
            append_chat_turn(
                created["session_id"],
                user_content=long_question,
                assistant_content="Gợi ý Asus Vivobook 15.",
                mode="retrieve_new",
                standalone_query="laptop sinh viên dưới 20 triệu",
                where_filter=sample_filter,
                products=sample_products,
                latency_ms=320,
                database_url=database_url,
            )

            # Follow-up turn passes last_products, keeping them intact;
            # an empty retrieve_new turn clears last_products in sync with last_filter.
            append_chat_turn(
                "auto-created-session",
                user_content="So sánh thêm",
                assistant_content="Không tìm thấy sản phẩm phù hợp với điều kiện của bạn.",
                mode="retrieve_new",
                standalone_query="so sánh thêm",
                where_filter=None,
                products=[],
                latency_ms=45,
                summary_text="Tóm tắt ngắn",
                summarized_message_count=2,
                database_url=database_url,
            )
            append_chat_turn(
                created["session_id"],
                user_content="Máy đó có nhẹ không?",
                assistant_content="Máy nhẹ phù hợp mang đi học.",
                mode="follow_up_products",
                standalone_query="Máy đó có nhẹ không?",
                where_filter=None,
                products=sample_products,
                latency_ms=110,
                summary_text="Người dùng hỏi laptop dưới 20 triệu.",
                summarized_message_count=2,
                database_url=database_url,
            )

            updated_session = get_chat_session(created["session_id"], database_url=database_url)
            assert updated_session is not None
            self.assertEqual(updated_session["title"], long_question.strip()[:60])
            self.assertIsNone(updated_session["last_filter"])
            self.assertEqual(updated_session["last_products"], sample_products)
            self.assertEqual(updated_session["summary_text"], "Người dùng hỏi laptop dưới 20 triệu.")
            self.assertEqual(updated_session["summarized_message_count"], 2)

            empty_filter = {"$and": [{"category": {"$eq": "laptop"}}, {"price_vnd": {"$lt": 5000000}}]}
            append_chat_turn(
                created["session_id"],
                user_content="Có laptop dưới 5 triệu không?",
                assistant_content="Không tìm thấy sản phẩm phù hợp với điều kiện của bạn.",
                mode="retrieve_new",
                standalone_query="laptop dưới 5 triệu",
                where_filter=empty_filter,
                products=[],
                latency_ms=20,
                database_url=database_url,
            )
            cleared_session = get_chat_session(created["session_id"], database_url=database_url)
            assert cleared_session is not None
            self.assertEqual(cleared_session["last_filter"], empty_filter)
            self.assertEqual(cleared_session["last_products"], [])

            sessions = list_chat_sessions(limit=10, database_url=database_url)
            self.assertEqual(len(sessions), 2)
            self.assertEqual(sessions[0]["session_id"], created["session_id"])

            messages = get_chat_messages(created["session_id"], database_url=database_url)
            self.assertEqual(len(messages), 6)
            self.assertEqual(
                [m["role"] for m in messages],
                ["user", "assistant", "user", "assistant", "user", "assistant"],
            )
            self.assertEqual(messages[0]["content"], long_question)
            self.assertEqual(messages[1]["mode"], "retrieve_new")
            self.assertEqual(messages[1]["standalone_query"], "laptop sinh viên dưới 20 triệu")
            self.assertEqual(messages[1]["where_filter"], sample_filter)
            self.assertEqual(messages[1]["retrieved_ids"], ["LAP001"])
            self.assertEqual(messages[1]["products"], sample_products)
            self.assertEqual(messages[1]["latency_ms"], 320)

            self.assertTrue(delete_chat_session(created["session_id"], database_url=database_url))
            self.assertFalse(delete_chat_session(created["session_id"], database_url=database_url))
            self.assertIsNone(get_chat_session(created["session_id"], database_url=database_url))
            self.assertEqual(get_chat_messages(created["session_id"], database_url=database_url), [])
            self.assertTrue(delete_chat_session("auto-created-session", database_url=database_url))


class AdminAndKnowledgeRepositoryTests(unittest.TestCase):
    def test_v5_migration_creates_admin_tables_and_indexes(self):
        with temporary_postgres_schema() as database_url:
            initialize_database(database_url)
            with connect_database(database_url) as connection:
                tables = {
                    row["tablename"]
                    for row in connection.execute(
                        "SELECT tablename FROM pg_tables WHERE schemaname = current_schema()"
                    ).fetchall()
                }
                indexes = {
                    row["indexname"]
                    for row in connection.execute(
                        "SELECT indexname FROM pg_indexes WHERE schemaname = current_schema()"
                    ).fetchall()
                }
            for table in (
                "admin_users",
                "admin_sessions",
                "audit_logs",
                "knowledge_articles",
                "sync_settings",
            ):
                self.assertIn(table, tables)
            for idx in (
                "ix_admin_sessions_user_id",
                "ix_audit_logs_created_at",
                "ix_knowledge_articles_status_updated",
            ):
                self.assertIn(idx, indexes)

    def test_bootstrap_admin_rbac_sessions_and_last_admin_guard(self):
        from product_advisor.db.admin_repository import (
            authenticate_admin_user,
            change_user_password,
            create_admin_session,
            create_admin_user,
            delete_admin_session,
            ensure_bootstrap_admin,
            get_admin_session_user,
            list_admin_users,
            update_admin_user,
        )

        with temporary_postgres_schema() as database_url:
            admin = ensure_bootstrap_admin(database_url)
            self.assertEqual(admin["role"], "admin")
            self.assertEqual(ensure_bootstrap_admin(database_url)["user_id"], admin["user_id"])

            with self.assertRaisesRegex(ValueError, "cuối cùng"):
                update_admin_user(admin["user_id"], role="editor", database_url=database_url)
            with self.assertRaisesRegex(ValueError, "cuối cùng"):
                update_admin_user(admin["user_id"], is_active=False, database_url=database_url)

            editor = create_admin_user(
                username="editor01",
                password="secret123",
                full_name="Biên tập viên",
                role="editor",
                database_url=database_url,
            )
            self.assertEqual(editor["role"], "editor")
            self.assertEqual(len(list_admin_users(database_url)), 2)

            authed = authenticate_admin_user("editor01", "secret123", database_url=database_url)
            self.assertIsNotNone(authed)
            assert authed is not None
            sess = create_admin_session(authed["user_id"], database_url=database_url)
            self.assertEqual(
                get_admin_session_user(sess["session_token"], database_url=database_url)["username"],
                "editor01",
            )
            delete_admin_session(sess["session_token"], database_url=database_url)
            self.assertIsNone(get_admin_session_user(sess["session_token"], database_url=database_url))

            self.assertTrue(
                change_user_password(
                    editor["user_id"],
                    current_password="secret123",
                    new_password="newpass456",
                    database_url=database_url,
                )
            )
            self.assertIsNone(authenticate_admin_user("editor01", "secret123", database_url=database_url))
            self.assertIsNotNone(authenticate_admin_user("editor01", "newpass456", database_url=database_url))

    def test_knowledge_articles_crud_seed_audit_and_sync_settings(self):
        from product_advisor.db.admin_repository import (
            create_knowledge_article,
            delete_knowledge_article,
            get_knowledge_article,
            get_sync_settings,
            list_audit_logs,
            list_knowledge_articles,
            record_audit_log,
            seed_default_knowledge_articles,
            update_knowledge_article,
            update_sync_settings,
        )

        with temporary_postgres_schema() as database_url:
            seeded = seed_default_knowledge_articles(database_url)
            self.assertEqual(seeded, 5)
            self.assertEqual(seed_default_knowledge_articles(database_url), 0)

            created = create_knowledge_article(
                title="Cẩm nang chọn laptop đồ họa",
                topic="laptop",
                tags=["đồ họa", "màn hình"],
                content="Cần màn hình 100% sRGB và RAM từ 16GB.",
                status="draft",
                actor_username="editor01",
                database_url=database_url,
            )
            self.assertEqual(created["status"], "draft")
            updated = update_knowledge_article(
                created["article_id"],
                status="published",
                actor_username="admin",
                database_url=database_url,
            )
            assert updated is not None
            self.assertEqual(updated["status"], "published")
            self.assertEqual(len(list_knowledge_articles(status="published", database_url=database_url)), 6)
            self.assertTrue(delete_knowledge_article(created["article_id"], database_url=database_url))
            self.assertIsNone(get_knowledge_article(created["article_id"], database_url=database_url))

            settings = get_sync_settings(database_url)
            self.assertFalse(settings["enabled"])
            updated_settings = update_sync_settings(
                enabled=True,
                interval_hours=6,
                retailers=["fpt"],
                actor_username="admin",
                database_url=database_url,
            )
            self.assertTrue(updated_settings["enabled"])
            self.assertEqual(updated_settings["interval_hours"], 6)
            self.assertTrue(updated_settings["next_run_at"])

            record_audit_log(
                user_id=None,
                username="admin",
                action="update_sync_settings",
                entity_type="sync",
                entity_id="default",
                summary="Bật lịch 6 giờ",
                database_url=database_url,
            )
            logs = list_audit_logs(entity_type="sync", database_url=database_url)
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0]["summary"], "Bật lịch 6 giờ")

    def test_product_admin_helpers_status_history_next_id_stats_and_delete(self):
        from product_advisor.db.repository import (
            delete_product,
            finish_crawl_run,
            get_catalog_stats,
            get_product_by_id,
            get_product_price_history,
            list_crawl_errors,
            list_crawl_runs,
            next_product_id,
            start_crawl_run,
            update_product_status,
        )

        with temporary_postgres_schema() as database_url:
            import_product_rows([database_product("TAB301")], database_url)
            self.assertEqual(next_product_id("tablet", database_url=database_url), "TAB302")
            self.assertEqual(next_product_id("laptop", database_url=database_url), "LAP001")

            updated = update_product_status(
                "TAB301",
                "out_of_stock",
                database_url=database_url,
            )
            assert updated is not None
            self.assertEqual(updated["availability_status"], "out_of_stock")
            history = get_product_price_history("TAB301", database_url=database_url)
            self.assertEqual(len(history), 2)

            stats = get_catalog_stats(database_url)
            self.assertEqual(stats["total_products"], 1)
            self.assertEqual(stats["in_stock_products"], 0)

            run_id = start_crawl_run("refresh", "fpt", database_url=database_url)
            finish_crawl_run(
                run_id,
                attempted=2,
                succeeded=1,
                failures=[{"url": "https://fptshop.com.vn/x", "error_type": "Timeout", "message": "boom"}],
                database_url=database_url,
            )
            self.assertEqual(len(list_crawl_runs(database_url=database_url)), 1)
            self.assertEqual(len(list_crawl_errors(run_id, database_url=database_url)), 1)

            self.assertTrue(delete_product("TAB301", database_url=database_url))
            self.assertIsNone(get_product_by_id("TAB301", database_url=database_url))


if __name__ == "__main__":
    unittest.main(verbosity=2)
