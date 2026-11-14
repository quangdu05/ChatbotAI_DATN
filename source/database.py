"""SQLite repository and CLI for canonical product data.

SQLite là nguồn dữ liệu có cấu trúc chính. CSV chỉ được dùng để nhập/xuất,
còn ChromaDB được xây từ các sản phẩm ``in_stock`` trong SQLite.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from source.cli_utils import configure_utf8_stdio
from source.data_schema import (
    AVAILABILITY_STATUSES,
    CANONICAL_COLUMNS,
    SUPPORTED_CATEGORIES,
    ValidationIssue,
    validate_product_rows,
)
from source.prepare_data import normalize_product_row, write_csv_atomic


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_DIR / "data" / "products.db"
DATABASE_SCHEMA_VERSION = 1


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect_database(database_path: Path) -> sqlite3.Connection:
    """Mở SQLite với foreign key và trả row theo tên cột."""
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database(database_path: Path = DATABASE_PATH) -> None:
    """Tạo schema idempotent, không xóa hoặc thay dữ liệu đang có."""
    database_path.parent.mkdir(parents=True, exist_ok=True)
    categories = ", ".join(f"'{value}'" for value in SUPPORTED_CATEGORIES)
    statuses = ", ".join(f"'{value}'" for value in sorted(AVAILABILITY_STATUSES))

    with closing(connect_database(database_path)) as connection:
        with connection:
            connection.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS products (
                id TEXT PRIMARY KEY,
                category TEXT NOT NULL CHECK (category IN ({categories})),
                brand TEXT NOT NULL,
                model TEXT NOT NULL,
                estimated_price_vnd INTEGER NOT NULL CHECK (estimated_price_vnd > 0),
                price_display_vnd TEXT NOT NULL,
                processor TEXT NOT NULL,
                ram TEXT NOT NULL,
                storage TEXT NOT NULL,
                display TEXT NOT NULL,
                graphics TEXT NOT NULL DEFAULT '',
                estimated_battery_life TEXT NOT NULL DEFAULT '',
                weight TEXT NOT NULL DEFAULT '',
                camera TEXT NOT NULL DEFAULT '',
                battery_capacity TEXT NOT NULL DEFAULT '',
                charging TEXT NOT NULL DEFAULT '',
                os TEXT NOT NULL,
                connectivity TEXT NOT NULL,
                recommended_for TEXT NOT NULL,
                description TEXT NOT NULL,
                advantages TEXT NOT NULL,
                limitations TEXT NOT NULL,
                buying_advice TEXT NOT NULL,
                rag_document TEXT NOT NULL,
                spec_source_name TEXT NOT NULL,
                spec_source_url TEXT NOT NULL,
                spec_verified_at TEXT NOT NULL,
                price_source_name TEXT NOT NULL,
                price_source_url TEXT NOT NULL,
                price_source_product_id TEXT NOT NULL UNIQUE,
                price_checked_at TEXT NOT NULL,
                availability_status TEXT NOT NULL
                    CHECK (availability_status IN ({statuses})),
                availability_checked_at TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE UNIQUE INDEX IF NOT EXISTS uq_products_brand_model
            ON products(lower(brand), lower(model));

            CREATE TABLE IF NOT EXISTS price_availability_history (
                history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                product_id TEXT NOT NULL REFERENCES products(id) ON DELETE CASCADE,
                estimated_price_vnd INTEGER NOT NULL CHECK (estimated_price_vnd > 0),
                price_display_vnd TEXT NOT NULL,
                price_source_name TEXT NOT NULL,
                price_source_url TEXT NOT NULL,
                price_source_product_id TEXT NOT NULL,
                price_checked_at TEXT NOT NULL,
                availability_status TEXT NOT NULL
                    CHECK (availability_status IN ({statuses})),
                availability_checked_at TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                UNIQUE (
                    product_id,
                    estimated_price_vnd,
                    price_display_vnd,
                    price_source_name,
                    price_source_url,
                    price_source_product_id,
                    price_checked_at,
                    availability_status,
                    availability_checked_at
                )
            );
            """
        )
            connection.execute(
                "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                (DATABASE_SCHEMA_VERSION, _utc_timestamp()),
            )


def read_canonical_directory(data_dir: Path) -> list[dict]:
    """Đọc toàn bộ CSV theo thứ tự ổn định; không ghi dữ liệu."""
    csv_files = sorted(data_dir.rglob("*.csv"))
    if not csv_files:
        raise ValueError(f"Không tìm thấy CSV canonical trong {data_dir}.")

    rows: list[dict] = []
    for csv_file in csv_files:
        with csv_file.open(encoding="utf-8-sig", newline="") as file:
            rows.extend(csv.DictReader(file))
    return rows


def _database_uniqueness_issues(rows: list[dict]) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    seen_models: dict[tuple[str, str], str] = {}
    seen_skus: dict[str, str] = {}

    for row in rows:
        product_id = str(row.get("id") or "<missing-id>").strip()
        brand_model = (
            str(row.get("brand") or "").strip().casefold(),
            str(row.get("model") or "").strip().casefold(),
        )
        previous_model_id = seen_models.get(brand_model)
        if previous_model_id and previous_model_id != product_id:
            issues.append(
                ValidationIssue(
                    product_id,
                    "model",
                    f"Hãng và model trùng với sản phẩm {previous_model_id}.",
                )
            )
        else:
            seen_models[brand_model] = product_id

        sku = str(row.get("price_source_product_id") or "").strip().casefold()
        previous_sku_id = seen_skus.get(sku)
        if sku and previous_sku_id and previous_sku_id != product_id:
            issues.append(
                ValidationIssue(
                    product_id,
                    "price_source_product_id",
                    f"SKU nguồn trùng với sản phẩm {previous_sku_id}.",
                )
            )
        elif sku:
            seen_skus[sku] = product_id

    return issues


def validate_database_rows(rows: list[dict]) -> tuple[ValidationIssue, ...]:
    """Dùng schema 2.2 và thêm ràng buộc duy nhất của database."""
    report = validate_product_rows(rows)
    return report.issues + tuple(_database_uniqueness_issues(rows))


def _raise_for_issues(issues: tuple[ValidationIssue, ...]) -> None:
    if not issues:
        return
    details = "\n".join(
        f"{issue.product_id} | {issue.field}: {issue.message}" for issue in issues
    )
    raise ValueError(f"Dữ liệu chưa đạt schema SQLite:\n{details}")


def _row_from_sqlite(row: sqlite3.Row) -> dict:
    result: dict[str, str] = {}
    for column in CANONICAL_COLUMNS:
        value = row[column]
        result[column] = "" if value is None else str(value)
    return result


def load_product_rows(
    database_path: Path = DATABASE_PATH,
    *,
    connection: sqlite3.Connection | None = None,
) -> list[dict]:
    """Đọc sản phẩm theo đúng 33 cột canonical và thứ tự ID."""
    owns_connection = connection is None
    if owns_connection:
        if not database_path.exists():
            raise ValueError(
                f"Chưa có database {database_path}. Hãy chạy `python -m source.database init`."
            )
        connection = connect_database(database_path)

    assert connection is not None
    try:
        columns = ", ".join(CANONICAL_COLUMNS)
        rows = connection.execute(
            f"SELECT {columns} FROM products ORDER BY id"
        ).fetchall()
        return [_row_from_sqlite(row) for row in rows]
    except sqlite3.OperationalError as error:
        raise ValueError("Database chưa được khởi tạo đúng schema.") from error
    finally:
        if owns_connection:
            connection.close()


def _prepared_rows(rows: list[dict]) -> list[dict]:
    normalized = [normalize_product_row(row) for row in rows]
    _raise_for_issues(validate_database_rows(normalized))
    return normalized


def import_product_rows(
    rows: list[dict],
    database_path: Path = DATABASE_PATH,
) -> int:
    """Upsert nguyên tử một batch và ghi lịch sử giá/tồn kho không trùng."""
    if not rows:
        raise ValueError("Batch import không có sản phẩm.")

    prepared_rows = _prepared_rows(rows)
    initialize_database(database_path)
    connection = connect_database(database_path)
    try:
        existing_rows = load_product_rows(connection=connection)
        merged_by_id = {row["id"]: row for row in existing_rows}
        merged_by_id.update({row["id"]: row for row in prepared_rows})
        _raise_for_issues(validate_database_rows(list(merged_by_id.values())))

        columns = ", ".join(CANONICAL_COLUMNS)
        placeholders = ", ".join("?" for _ in CANONICAL_COLUMNS)
        updates = ", ".join(
            f"{column}=excluded.{column}"
            for column in CANONICAL_COLUMNS
            if column != "id"
        )
        product_sql = f"""
            INSERT INTO products ({columns}, created_at, updated_at)
            VALUES ({placeholders}, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                {updates},
                updated_at=excluded.updated_at
        """
        history_sql = """
            INSERT OR IGNORE INTO price_availability_history (
                product_id, estimated_price_vnd, price_display_vnd,
                price_source_name, price_source_url, price_source_product_id,
                price_checked_at, availability_status,
                availability_checked_at, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        connection.execute("BEGIN IMMEDIATE")
        for row in prepared_rows:
            timestamp = _utc_timestamp()
            previous_snapshot = connection.execute(
                """
                SELECT estimated_price_vnd, availability_status
                FROM price_availability_history
                WHERE product_id = ?
                ORDER BY history_id DESC
                LIMIT 1
                """,
                (row["id"],),
            ).fetchone()
            values = [
                int(row[column]) if column == "estimated_price_vnd" else row[column]
                for column in CANONICAL_COLUMNS
            ]
            connection.execute(product_sql, (*values, timestamp, timestamp))
            price_changed = (
                previous_snapshot is None
                or previous_snapshot["estimated_price_vnd"]
                != int(row["estimated_price_vnd"])
            )
            availability_changed = (
                previous_snapshot is None
                or previous_snapshot["availability_status"]
                != row["availability_status"]
            )
            if price_changed or availability_changed:
                connection.execute(
                    history_sql,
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
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    return len(prepared_rows)


def import_canonical_directory(
    data_dir: Path,
    database_path: Path = DATABASE_PATH,
) -> int:
    return import_product_rows(read_canonical_directory(data_dir), database_path)


def validate_database(database_path: Path = DATABASE_PATH) -> tuple[int, int]:
    rows = load_product_rows(database_path)
    _raise_for_issues(validate_database_rows(rows))
    with closing(connect_database(database_path)) as connection:
        history_count = connection.execute(
            "SELECT COUNT(*) FROM price_availability_history"
        ).fetchone()[0]
    return len(rows), int(history_count)


def export_database(
    output_path: Path,
    database_path: Path = DATABASE_PATH,
) -> int:
    rows = load_product_rows(database_path)
    _raise_for_issues(validate_database_rows(rows))
    write_csv_atomic(output_path, rows)
    return len(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Quản lý dữ liệu sản phẩm SQLite cho hệ thống RAG."
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=DATABASE_PATH,
        help=f"Đường dẫn SQLite (mặc định: {DATABASE_PATH}).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("init", help="Tạo schema SQLite nếu chưa tồn tại.")

    import_parser = subparsers.add_parser(
        "import-canonical",
        help="Kiểm định rồi import toàn bộ CSV canonical trong một transaction.",
    )
    import_parser.add_argument("data_dir", type=Path)

    subparsers.add_parser("validate", help="Kiểm tra toàn bộ dữ liệu SQLite.")

    export_parser = subparsers.add_parser(
        "export", help="Xuất snapshot SQLite thành CSV canonical."
    )
    export_parser.add_argument("output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args(argv)
    try:
        if args.command == "init":
            initialize_database(args.database)
            print(f"Đã khởi tạo SQLite tại: {args.database}")
        elif args.command == "import-canonical":
            count = import_canonical_directory(args.data_dir, args.database)
            print(f"Đã import {count} sản phẩm vào: {args.database}")
        elif args.command == "validate":
            product_count, history_count = validate_database(args.database)
            print(f"SQLite hợp lệ: {product_count} sản phẩm, {history_count} snapshot.")
        elif args.command == "export":
            count = export_database(args.output, args.database)
            print(f"Đã xuất {count} sản phẩm ra: {args.output}")
    except (OSError, sqlite3.Error, ValueError) as error:
        print(f"Lỗi: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
