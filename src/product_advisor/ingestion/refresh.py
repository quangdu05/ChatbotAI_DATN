"""Refresh price and availability from an approved retailer before indexing.

The command is intentionally fail-closed: every row in the batch must resolve
to an exact retailer SKU and pass the canonical schema before any output file
is replaced.
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from product_advisor.catalog.preparation import prepare_rows, read_csv_rows, write_csv_atomic
from product_advisor.console import configure_utf8_stdio
from product_advisor.ingestion.fpt_shop import fetch_fpt_product
from product_advisor.ingestion.models import RetailProduct
from product_advisor.ingestion.retailers import retailer_for_url


def sku_from_url(url: str) -> str:
    """Return the exact SKU in a retailer URL, if present."""
    return (parse_qs(urlparse(url).query).get("sku") or [""])[0].strip()


def refresh_product_row(
    row: dict,
    product: RetailProduct,
    *,
    checked_on: date,
) -> dict:
    """Attach current price/stock facts for the row's exact retailer SKU."""
    refreshed = dict(row)
    source_product_id = (
        str(row.get("price_source_product_id") or "").strip()
        or sku_from_url(str(row.get("price_source_url") or ""))
        or product.sku
    )
    matching_variant = next(
        (variant for variant in product.variants if variant.sku == source_product_id),
        None,
    )
    if matching_variant is None:
        raise ValueError(
            f"{row.get('id', '<missing-id>')}: không tìm thấy SKU "
            f"{source_product_id!r} trong trang nhà bán lẻ."
        )
    if product.sale_price_vnd <= 0:
        raise ValueError(
            f"{row.get('id', '<missing-id>')}: nguồn không trả về giá bán hợp lệ."
        )

    checked_at = checked_on.isoformat()
    refreshed.update(
        {
            "estimated_price_vnd": str(product.sale_price_vnd),
            "price_display_vnd": f"{product.sale_price_vnd:,}",
            "price_source_product_id": source_product_id,
            "price_checked_at": checked_at,
            "availability_status": (
                "in_stock" if matching_variant.in_stock else "out_of_stock"
            ),
            "availability_checked_at": checked_at,
        }
    )
    return refreshed


def refresh_rows(
    rows: list[dict],
    *,
    checked_on: date | None = None,
    fetcher=None,
) -> list[dict]:
    """Refresh an entire batch; one failed source blocks every output write."""
    current_date = checked_on or date.today()
    refreshed_rows = []
    for row in rows:
        url = str(row.get("price_source_url") or "")
        active_fetcher = fetcher or retailer_for_url(url).fetch_product
        product = active_fetcher(url)
        refreshed_rows.append(
            refresh_product_row(row, product, checked_on=current_date)
        )
    return prepare_rows(refreshed_rows)


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        prog="python -m product_advisor retail refresh",
        description="Làm mới giá và tồn kho rồi tạo canonical CSV đã kiểm định."
    )
    parser.add_argument("input", type=Path, help="Staging CSV cần làm mới")
    parser.add_argument("output", type=Path, help="Canonical CSV đầu ra")
    parser.add_argument(
        "--update-staging",
        action="store_true",
        help="Ghi lại staging bằng cùng dữ liệu đã làm mới và kiểm định",
    )
    args = parser.parse_args(argv)

    prepared_rows = refresh_rows(read_csv_rows(args.input))
    write_csv_atomic(args.output, prepared_rows)
    if args.update_staging:
        write_csv_atomic(args.input, prepared_rows)

    stocked = sum(row["availability_status"] == "in_stock" for row in prepared_rows)
    print(
        f"Đã xác minh {len(prepared_rows)} sản phẩm: "
        f"{stocked} còn hàng, {len(prepared_rows) - stocked} không phục vụ trong RAG."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
