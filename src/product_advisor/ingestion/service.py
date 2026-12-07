"""Scheduled multi-retailer discovery and offer refresh workflows."""

from __future__ import annotations

import argparse
import time
from datetime import date
from pathlib import Path
from typing import Callable

from product_advisor.config import DATA_DIR
from product_advisor.db.repository import (
    finish_crawl_run,
    load_retailer_offers,
    start_crawl_run,
    update_offer_snapshot,
)
from product_advisor.ingestion.discovery import (
    DEFAULT_TARGETS,
    collect_retailer_catalog,
    print_discovery_event,
    write_json_atomic,
)
from product_advisor.ingestion.models import RetailProduct, RetailVariant
from product_advisor.ingestion.retailers import get_retailer, retailer_keys


def _matching_variant(product: RetailProduct, sku: str) -> RetailVariant:
    exact = next((variant for variant in product.variants if variant.sku == sku), None)
    if exact:
        return exact
    if product.sku == sku and len(product.variants) == 1:
        return product.variants[0]
    raise ValueError(f"Không tìm thấy SKU chính xác {sku!r} trên trang sản phẩm.")


def refresh_retailer(
    retailer_key: str,
    *,
    event_callback: Callable[[str], None] | None = None,
) -> tuple[int, int, list[dict]]:
    def _emit(line: str) -> None:
        print(line, flush=True)
        if event_callback is not None:
            event_callback(line)

    adapter = get_retailer(retailer_key)
    offers = load_retailer_offers(retailer_key)
    run_id = start_crawl_run("refresh", retailer_key)
    succeeded = 0
    changed = 0
    failures: list[dict] = []
    for offer in offers:
        url = str(offer["price_source_url"])
        position = succeeded + len(failures) + 1
        _emit(
            f"[{retailer_key.upper()}][refresh] {position}/{len(offers)} "
            f"đang cập nhật SKU {offer['price_source_product_id']}: {url}"
        )
        try:
            product = adapter.fetch_product(url)
            variant = _matching_variant(product, str(offer["price_source_product_id"]))
            price = variant.sale_price_vnd or product.sale_price_vnd
            if update_offer_snapshot(
                int(offer["offer_id"]),
                price_vnd=price,
                availability_status="in_stock" if variant.in_stock else "out_of_stock",
                checked_on=date.today(),
            ):
                changed += 1
            succeeded += 1
            _emit(
                f"[{retailer_key.upper()}][refresh] xong: {product.name} | "
                f"{price:,} VND | "
                f"{'còn hàng' if variant.in_stock else 'hết hàng'}"
            )
        except Exception as error:
            failures.append(
                {"url": url, "error_type": type(error).__name__, "message": str(error)}
            )
            _emit(
                f"[{retailer_key.upper()}][refresh] lỗi: "
                f"{type(error).__name__} | {error}"
            )
        finally:
            if adapter.delay_seconds:
                time.sleep(adapter.delay_seconds)
    finish_crawl_run(
        run_id,
        attempted=len(offers),
        succeeded=succeeded,
        failures=failures,
    )
    return succeeded, changed, failures


def discover_retailer(retailer_key: str, output_dir: Path) -> dict:
    run_id = start_crawl_run("discovery", retailer_key)
    output_path = output_dir / f"{retailer_key}_candidates.json"
    try:
        catalog = collect_retailer_catalog(
            retailer_key,
            DEFAULT_TARGETS,
            checkpoint_path=output_path,
            event_callback=print_discovery_event,
        )
        write_json_atomic(output_path, catalog)
        failures = catalog["failures"]
        finish_crawl_run(
            run_id,
            attempted=len(catalog["candidates"]) + len(failures),
            succeeded=len(catalog["candidates"]),
            failures=failures,
        )
        return catalog
    except BaseException as error:
        failures = [{"url": "", "error_type": type(error).__name__, "message": str(error)}]
        finish_crawl_run(run_id, attempted=1, succeeded=0, failures=failures)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m product_advisor retail run",
        description="Chạy workflow định kỳ cho các nhà bán lẻ đã duyệt.",
    )
    parser.add_argument("job", choices=("discovery", "refresh"))
    parser.add_argument("--retailer", choices=(*retailer_keys(), "all"), default="all")
    parser.add_argument("--rebuild-index", action="store_true")
    args = parser.parse_args(argv)
    selected = retailer_keys() if args.retailer == "all" else (args.retailer,)

    total_changed = 0
    had_failure = False
    if args.job == "discovery":
        for key in selected:
            catalog = discover_retailer(key, DATA_DIR / "staging" / "retail")
            had_failure = had_failure or bool(catalog["failures"])
            print(f"{key}: {len(catalog['candidates'])} ứng viên, {len(catalog['failures'])} lỗi")
    else:
        for key in selected:
            succeeded, changed, failures = refresh_retailer(key)
            total_changed += changed
            had_failure = had_failure or bool(failures)
            print(f"{key}: {succeeded} offer thành công, {changed} thay đổi, {len(failures)} lỗi")
        if args.rebuild_index and total_changed:
            from product_advisor.rag.index import main as index_main

            index_main([])
    return 1 if had_failure else 0
