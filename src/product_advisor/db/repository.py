"""Repository, import, export và kiểm định catalog PostgreSQL."""

from __future__ import annotations

import csv
from contextlib import closing
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import psycopg
from psycopg import sql

from product_advisor.catalog.preparation import normalize_product_row, write_csv_atomic
from product_advisor.catalog.schema import CANONICAL_COLUMNS, SUPPORTED_CATEGORIES, ValidationIssue, validate_product_rows
from product_advisor.db.connection import connect_database, utc_timestamp
from product_advisor.db.constants import CONTENT_COLUMNS, OFFER_COLUMNS, SPEC_SOURCE_COLUMNS, SPEC_TABLES, TECHNICAL_COLUMNS
from product_advisor.db.schema import initialize_database


def read_canonical_directory(data_dir: Path) -> list[dict]:
    """Read every canonical CSV in stable order without writing data."""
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
    seen_skus: dict[tuple[str, str], str] = {}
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
        retailer = retailer_key_from_row(row)
        sku_key = (retailer, sku)
        previous_sku_id = seen_skus.get(sku_key)
        if sku and previous_sku_id and previous_sku_id != product_id:
            issues.append(
                ValidationIssue(
                    product_id,
                    "price_source_product_id",
                    f"SKU nguồn trùng với sản phẩm {previous_sku_id}.",
                )
            )
        elif sku:
            seen_skus[sku_key] = product_id
    return issues


def validate_database_rows(rows: list[dict]) -> tuple[ValidationIssue, ...]:
    report = validate_product_rows(rows)
    return report.issues + tuple(_database_uniqueness_issues(rows))


def _raise_for_issues(issues: tuple[ValidationIssue, ...]) -> None:
    if not issues:
        return
    details = "\n".join(
        f"{issue.product_id} | {issue.field}: {issue.message}" for issue in issues
    )
    raise ValueError(f"Dữ liệu chưa đạt schema PostgreSQL:\n{details}")


def _canonical_row(row: dict) -> dict:
    result: dict[str, str] = {}
    for column in CANONICAL_COLUMNS:
        value = row[column]
        result[column] = "" if value is None else str(value)
    return result


def load_product_rows(
    database_url: str | None = None,
    *,
    connection: psycopg.Connection | None = None,
) -> list[dict]:
    """Load the normalized catalog through the stable 33-column view."""
    owns_connection = connection is None
    if owns_connection:
        connection = connect_database(database_url)
    assert connection is not None
    try:
        columns = ", ".join(CANONICAL_COLUMNS)
        rows = connection.execute(
            f"SELECT {columns} FROM product_catalog_flat ORDER BY id"
        ).fetchall()
        return [_canonical_row(row) for row in rows]
    except psycopg.errors.UndefinedTable as error:
        raise ValueError(
            "PostgreSQL chưa được khởi tạo. Hãy chạy `python -m product_advisor db init`."
        ) from error
    finally:
        if owns_connection:
            connection.close()


def _prepared_rows(rows: list[dict]) -> list[dict]:
    normalized = [normalize_product_row(row) for row in rows]
    _raise_for_issues(validate_database_rows(normalized))
    return normalized


def _upsert_named_columns(
    connection: psycopg.Connection,
    table_name: str,
    key_name: str,
    key_value: str,
    columns: tuple[str, ...],
    row: dict,
) -> None:
    names = (key_name,) + columns
    placeholders = sql.SQL(", ").join(sql.Placeholder() for _ in names)
    updates = sql.SQL(", ").join(
        sql.SQL("{} = excluded.{}").format(sql.Identifier(column), sql.Identifier(column))
        for column in columns
    )
    statement = sql.SQL(
        "INSERT INTO {} ({}) VALUES ({}) ON CONFLICT ({}) DO UPDATE SET {}"
    ).format(
        sql.Identifier(table_name),
        sql.SQL(", ").join(sql.Identifier(name) for name in names),
        placeholders,
        sql.Identifier(key_name),
        updates,
    )
    values = [key_value]
    for column in columns:
        value = row[column]
        values.append(int(value) if column == "estimated_price_vnd" else value)
    connection.execute(statement, values)


def _upsert_normalized_product(
    connection: psycopg.Connection,
    row: dict,
    *,
    created_at: str,
    updated_at: str,
) -> int:
    connection.execute(
        """
        INSERT INTO products(id, category, brand, model, created_at, updated_at)
        VALUES (%s, %s, %s, %s, %s, %s)
        ON CONFLICT(id) DO UPDATE SET
            category = excluded.category,
            brand = excluded.brand,
            model = excluded.model,
            updated_at = excluded.updated_at
        """,
        (
            row["id"],
            row["category"],
            row["brand"],
            row["model"],
            created_at,
            updated_at,
        ),
    )
    spec_table = SPEC_TABLES[row["category"]]
    for table_name in SPEC_TABLES.values():
        if table_name != spec_table:
            connection.execute(
                sql.SQL("DELETE FROM {} WHERE product_id = %s").format(
                    sql.Identifier(table_name)
                ),
                (row["id"],),
            )
    _upsert_named_columns(
        connection,
        spec_table,
        "product_id",
        row["id"],
        TECHNICAL_COLUMNS + SPEC_SOURCE_COLUMNS,
        row,
    )
    _upsert_named_columns(
        connection,
        "product_contents",
        "product_id",
        row["id"],
        CONTENT_COLUMNS,
        row,
    )
    retailer_key = retailer_key_from_row(row)
    timestamp = updated_at
    offer = connection.execute(
        """
        INSERT INTO product_offers (
            product_id, retailer_key, retailer_name,
            estimated_price_vnd, price_display_vnd, price_source_name,
            price_source_url, price_source_product_id, price_checked_at,
            availability_status, availability_checked_at, created_at, updated_at
        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (retailer_key, price_source_product_id) DO UPDATE SET
            product_id = excluded.product_id,
            retailer_name = excluded.retailer_name,
            estimated_price_vnd = excluded.estimated_price_vnd,
            price_display_vnd = excluded.price_display_vnd,
            price_source_name = excluded.price_source_name,
            price_source_url = excluded.price_source_url,
            price_checked_at = excluded.price_checked_at,
            availability_status = excluded.availability_status,
            availability_checked_at = excluded.availability_checked_at,
            updated_at = excluded.updated_at
        RETURNING offer_id
        """,
        (
            row["id"], retailer_key, row["price_source_name"],
            int(row["estimated_price_vnd"]), row["price_display_vnd"],
            row["price_source_name"], row["price_source_url"],
            row["price_source_product_id"], row["price_checked_at"],
            row["availability_status"], row["availability_checked_at"],
            timestamp, timestamp,
        ),
    ).fetchone()
    return int(offer["offer_id"])


def retailer_key_from_row(row: dict) -> str:
    host = (urlparse(str(row.get("price_source_url") or "")).hostname or "").casefold()
    if host.endswith("fptshop.com.vn"):
        return "fpt"
    if host.endswith("thegioididong.com"):
        return "tgdd"
    if host.endswith("cellphones.com.vn"):
        return "cellphones"
    name = str(row.get("price_source_name") or "retailer").casefold()
    return "-".join(part for part in name.replace("đ", "d").split() if part)


HISTORY_INSERT_SQL = """
    INSERT INTO price_availability_history (
        offer_id, product_id, estimated_price_vnd, price_display_vnd,
        price_source_name, price_source_url, price_source_product_id,
        price_checked_at, availability_status,
        availability_checked_at, recorded_at
    ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
    ON CONFLICT (
        offer_id, estimated_price_vnd, availability_status,
        price_checked_at, availability_checked_at
    ) DO NOTHING
"""


def import_product_rows(rows: list[dict], database_url: str | None = None) -> int:
    """Atomically upsert one batch and record price/availability changes."""
    if not rows:
        raise ValueError("Batch import không có sản phẩm.")
    prepared_rows = _prepared_rows(rows)
    initialize_database(database_url)
    connection = connect_database(database_url)
    try:
        existing_rows = load_product_rows(connection=connection)
        merged_by_id = {row["id"]: row for row in existing_rows}
        merged_by_id.update({row["id"]: row for row in prepared_rows})
        _raise_for_issues(validate_database_rows(list(merged_by_id.values())))
        with connection.transaction():
            for row in prepared_rows:
                timestamp = utc_timestamp()
                retailer_key = retailer_key_from_row(row)
                previous_snapshot = connection.execute(
                    """
                    SELECT estimated_price_vnd, availability_status
                    FROM price_availability_history
                    WHERE offer_id = (
                        SELECT offer_id FROM product_offers
                        WHERE retailer_key = %s AND price_source_product_id = %s
                    )
                    ORDER BY history_id DESC LIMIT 1
                    """,
                    (retailer_key, row["price_source_product_id"]),
                ).fetchone()
                offer_id = _upsert_normalized_product(
                    connection,
                    row,
                    created_at=timestamp,
                    updated_at=timestamp,
                )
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
                        HISTORY_INSERT_SQL,
                        (
                            offer_id,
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
    finally:
        connection.close()
    return len(prepared_rows)


def import_canonical_directory(data_dir: Path, database_url: str | None = None) -> int:
    return import_product_rows(read_canonical_directory(data_dir), database_url)


def load_retailer_offers(
    retailer_key: str | None = None,
    database_url: str | None = None,
) -> list[dict]:
    """Return approved offers that may be refreshed by ingestion workers."""
    initialize_database(database_url)
    with closing(connect_database(database_url)) as connection:
        if retailer_key:
            return connection.execute(
                "SELECT * FROM product_offers WHERE retailer_key = %s ORDER BY offer_id",
                (retailer_key,),
            ).fetchall()
        return connection.execute(
            "SELECT * FROM product_offers ORDER BY retailer_key, offer_id"
        ).fetchall()


def update_offer_snapshot(
    offer_id: int,
    *,
    price_vnd: int,
    availability_status: str,
    checked_on: date,
    database_url: str | None = None,
) -> bool:
    """Update one approved offer and append history only when facts changed."""
    if price_vnd <= 0:
        raise ValueError("Giá offer phải lớn hơn 0.")
    if availability_status not in {"in_stock", "out_of_stock", "preorder", "discontinued"}:
        raise ValueError(f"Trạng thái offer không hợp lệ: {availability_status!r}.")
    with closing(connect_database(database_url)) as connection:
        with connection.transaction():
            offer = connection.execute(
                "SELECT * FROM product_offers WHERE offer_id = %s FOR UPDATE",
                (offer_id,),
            ).fetchone()
            if offer is None:
                raise ValueError(f"Không tìm thấy offer_id={offer_id}.")
            changed = (
                int(offer["estimated_price_vnd"]) != price_vnd
                or offer["availability_status"] != availability_status
            )
            connection.execute(
                """
                UPDATE product_offers SET
                    estimated_price_vnd = %s,
                    price_display_vnd = %s,
                    price_checked_at = %s,
                    availability_status = %s,
                    availability_checked_at = %s,
                    updated_at = %s
                WHERE offer_id = %s
                """,
                (
                    price_vnd, f"{price_vnd:,}", checked_on.isoformat(),
                    availability_status, checked_on.isoformat(), utc_timestamp(), offer_id,
                ),
            )
            if changed:
                connection.execute(
                    HISTORY_INSERT_SQL,
                    (
                        offer_id, offer["product_id"], price_vnd, f"{price_vnd:,}",
                        offer["price_source_name"], offer["price_source_url"],
                        offer["price_source_product_id"], checked_on.isoformat(),
                        availability_status, checked_on.isoformat(), utc_timestamp(),
                    ),
                )
            return changed


def start_crawl_run(
    run_type: str,
    retailer_key: str,
    database_url: str | None = None,
) -> int:
    initialize_database(database_url)
    with closing(connect_database(database_url)) as connection:
        row = connection.execute(
            """
            INSERT INTO crawl_runs(run_type, retailer_key, started_at, status)
            VALUES (%s, %s, %s, 'running') RETURNING run_id
            """,
            (run_type, retailer_key, utc_timestamp()),
        ).fetchone()
        connection.commit()
        return int(row["run_id"])


def finish_crawl_run(
    run_id: int,
    *,
    attempted: int,
    succeeded: int,
    failures: list[dict],
    database_url: str | None = None,
) -> None:
    status = "succeeded" if not failures else ("partial" if succeeded else "failed")
    with closing(connect_database(database_url)) as connection:
        with connection.transaction():
            connection.execute(
                """
                UPDATE crawl_runs SET finished_at = %s, status = %s,
                    attempted_count = %s, success_count = %s, failure_count = %s
                WHERE run_id = %s
                """,
                (utc_timestamp(), status, attempted, succeeded, len(failures), run_id),
            )
            for failure in failures:
                connection.execute(
                    """
                    INSERT INTO crawl_errors(
                        run_id, source_url, error_type, message, created_at
                    ) VALUES (%s, %s, %s, %s, %s)
                    """,
                    (
                        run_id, failure.get("url", ""), failure.get("error_type", "Error"),
                        str(failure.get("message", ""))[:2000], utc_timestamp(),
                    ),
                )


def validate_database(database_url: str | None = None) -> tuple[int, int]:
    rows = load_product_rows(database_url)
    _raise_for_issues(validate_database_rows(rows))
    with closing(connect_database(database_url)) as connection:
        counts = connection.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM products) AS products,
                (SELECT COUNT(*) FROM product_catalog_flat) AS flat_rows,
                (SELECT COUNT(*) FROM price_availability_history) AS histories,
                (SELECT COUNT(*) FROM laptop_specifications) AS laptops,
                (SELECT COUNT(*) FROM smartphone_specifications) AS smartphones,
                (SELECT COUNT(*) FROM tablet_specifications) AS tablets
            """
        ).fetchone()
        invalid_spec_count = connection.execute(
            """
            SELECT COUNT(*) AS count
            FROM products p
            LEFT JOIN laptop_specifications ls ON ls.product_id = p.id
            LEFT JOIN smartphone_specifications ss ON ss.product_id = p.id
            LEFT JOIN tablet_specifications ts ON ts.product_id = p.id
            WHERE
                (CASE WHEN ls.product_id IS NULL THEN 0 ELSE 1 END +
                 CASE WHEN ss.product_id IS NULL THEN 0 ELSE 1 END +
                 CASE WHEN ts.product_id IS NULL THEN 0 ELSE 1 END) <> 1
                OR (p.category = 'laptop' AND ls.product_id IS NULL)
                OR (p.category = 'smartphone' AND ss.product_id IS NULL)
                OR (p.category = 'tablet' AND ts.product_id IS NULL)
            """
        ).fetchone()["count"]
    if counts["products"] != counts["flat_rows"] or invalid_spec_count:
        raise ValueError(
            "Schema PostgreSQL không đồng nhất: mỗi sản phẩm phải có đúng "
            "một dòng thông số theo category."
        )
    expected = {
        "laptop": counts["laptops"],
        "smartphone": counts["smartphones"],
        "tablet": counts["tablets"],
    }
    actual = {category: 0 for category in SUPPORTED_CATEGORIES}
    for row in rows:
        actual[row["category"]] += 1
    if actual != expected:
        raise ValueError(f"Phân bố bảng thông số không khớp: {actual} != {expected}.")
    return int(counts["products"]), int(counts["histories"])


def export_database(output_path: Path, database_url: str | None = None) -> int:
    rows = load_product_rows(database_url)
    _raise_for_issues(validate_database_rows(rows))
    write_csv_atomic(output_path, rows)
    return len(rows)

