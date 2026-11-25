"""Collect a deduplicated retailer candidate catalog from public sitemaps."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict
from datetime import date
from pathlib import Path

import requests

from product_advisor.ingestion.fpt_shop import fetch_fpt_product
from product_advisor.ingestion.generic_shop import USER_AGENT
from product_advisor.ingestion.models import RetailProduct
from product_advisor.ingestion.retailers import get_retailer, retailer_keys


SITEMAPS = {
    "laptop": "https://fptshop.com.vn/products/sitemap-may-tinh-xach-tay.xml",
    "smartphone": "https://fptshop.com.vn/products/sitemap-dien-thoai.xml",
    "tablet": "https://fptshop.com.vn/products/sitemap-may-tinh-bang.xml",
}
DEFAULT_TARGETS = {"laptop": 35, "smartphone": 35, "tablet": 30}
MIN_CATEGORY_PRICE = {
    "laptop": 5_000_000,
    "smartphone": 1_000_000,
    "tablet": 2_000_000,
}
SITEMAP_NAMESPACE = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}


def read_sitemap_urls(
    sitemap_url: str,
    timeout: int = 30,
    *,
    delay_seconds: float = 0.0,
) -> list[str]:
    response = requests.get(
        sitemap_url,
        timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    root = ET.fromstring(response.content)
    locations = [
        element.text.strip()
        for element in root.findall(".//s:loc", SITEMAP_NAMESPACE)
        if element.text and element.text.strip()
    ]
    if root.tag.endswith("sitemapindex"):
        product_urls: list[str] = []
        child_sitemaps = [
            url
            for url in locations
            if any(token in url.casefold() for token in ("product", "san-pham", "laptop", "dien-thoai", "tablet"))
        ][-24:]
        for child_url in child_sitemaps:
            lowered = child_url.casefold()
            if any(token in lowered for token in ("product", "san-pham", "laptop", "dien-thoai", "tablet")):
                product_urls.extend(read_sitemap_urls(child_url, timeout=timeout))
                if delay_seconds:
                    time.sleep(delay_seconds)
        return product_urls
    return locations


def urls_for_category(urls: list[str], category: str) -> list[str]:
    tokens = {
        "laptop": (
            "laptop", "may-tinh-xach-tay", "macbook", "thinkpad", "ideapad",
            "vivobook", "zenbook", "aspire", "nitro", "legion", "pavilion",
            "victus", "inspiron",
        ),
        "smartphone": (
            "dien-thoai", "smartphone", "mobile", "/dtdd", "iphone-",
            "galaxy-s", "galaxy-a", "galaxy-z", "oppo-", "vivo-", "realme-",
            "honor-", "redmi-", "pixel-", "oneplus-", "nubia-",
        ),
        "tablet": ("tablet", "may-tinh-bang", "ipad-", "galaxy-tab", "xiaomi-pad", "redmi-pad"),
    }[category]
    excluded = (
        "op-lung", "bao-da", "cuong-luc", "dan-kinh", "day-deo", "sac-",
        "cap-", "adapter", "tai-nghe", "loa-", "pin-du-phong",
    )
    selected = [
        url for url in urls
        if any(token in url.casefold() for token in tokens)
        and not any(token in url.casefold() for token in excluded)
    ]
    return selected or urls


def candidate_key(product: RetailProduct) -> tuple[str, str, str]:
    """Màu/SKU không tạo sản phẩm mới; model/cấu hình hiển thị mới tạo key mới."""
    return (
        product.category,
        product.brand.casefold(),
        product.name.casefold(),
    )


def collect_category_candidates(
    category: str,
    urls: list[str],
    target: int,
    *,
    fetcher=fetch_fpt_product,
    delay_seconds: float = 0.5,
    progress_callback=None,
    event_callback=None,
    max_attempts: int | None = None,
) -> tuple[list[dict], list[dict]]:
    candidates: list[dict] = []
    failures: list[dict] = []
    seen: set[tuple[str, str, str]] = set()

    for attempt, url in enumerate(urls, start=1):
        if len(candidates) >= target:
            break
        if max_attempts is not None and attempt > max_attempts:
            break
        if event_callback:
            event_callback(
                "fetching",
                {"attempt": attempt, "total": len(urls), "url": url},
            )
        try:
            product = fetcher(url)
            if product.category != category:
                raise ValueError(
                    f"Category thực tế {product.category!r} khác sitemap {category!r}."
                )
            if product.sale_price_vnd < MIN_CATEGORY_PRICE[category]:
                raise ValueError("Sản phẩm không có giá bán hợp lệ.")
            key = candidate_key(product)
            if key in seen:
                continue
            seen.add(key)
            item = asdict(product)
            item["collected_at"] = date.today().isoformat()
            item["verification_status"] = "needs_official_source"
            candidates.append(item)
            if event_callback:
                event_callback(
                    "accepted",
                    {
                        "attempt": attempt,
                        "accepted": len(candidates),
                        "product": product,
                    },
                )
        except Exception as error:
            failures.append(
                {
                    "url": url,
                    "error_type": type(error).__name__,
                    "message": str(error),
                }
            )
            if event_callback:
                event_callback(
                    "failed",
                    {
                        "attempt": attempt,
                        "error_type": type(error).__name__,
                        "message": str(error),
                    },
                )
        finally:
            if progress_callback and attempt % 10 == 0:
                progress_callback(attempt, len(candidates), len(failures))
            if delay_seconds:
                time.sleep(delay_seconds)

    return candidates, failures


def collect_catalog(
    targets: dict[str, int],
    *,
    delay_seconds: float = 0.5,
    checkpoint_path: Path | None = None,
) -> dict:
    catalog = {
        "collected_at": date.today().isoformat(),
        "targets": targets,
        "candidates": [],
        "failures": [],
    }
    for category, target in targets.items():
        print(f"Bắt đầu {category}: mục tiêu {target}", flush=True)
        urls = read_sitemap_urls(SITEMAPS[category])

        def show_progress(attempt: int, accepted: int, failed: int) -> None:
            print(
                f"  {category}: đã thử {attempt}, nhận {accepted}, lỗi {failed}",
                flush=True,
            )

        candidates, failures = collect_category_candidates(
            category,
            urls,
            target,
            delay_seconds=delay_seconds,
            progress_callback=show_progress,
        )
        catalog["candidates"].extend(candidates)
        catalog["failures"].extend(failures)
        if checkpoint_path:
            write_json_atomic(checkpoint_path, catalog)
        print(
            f"Hoàn tất {category}: {len(candidates)}/{target}, lỗi {len(failures)}",
            flush=True,
        )
    return catalog


def collect_retailer_catalog(
    retailer_key: str,
    targets: dict[str, int],
    *,
    delay_seconds: float | None = None,
    checkpoint_path: Path | None = None,
    event_callback=None,
) -> dict:
    adapter = get_retailer(retailer_key)
    urls: list[str] = []
    for sitemap_url in adapter.sitemap_urls:
        urls.extend(
            read_sitemap_urls(
                sitemap_url,
                delay_seconds=adapter.delay_seconds if delay_seconds is None else max(0.0, delay_seconds),
            )
        )
    urls = list(dict.fromkeys(urls))
    catalog = {
        "collected_at": date.today().isoformat(),
        "retailer": adapter.key,
        "targets": targets,
        "candidates": [],
        "failures": [],
    }
    actual_delay = adapter.delay_seconds if delay_seconds is None else max(0.0, delay_seconds)
    for category, target in targets.items():
        def emit(event: str, payload: dict) -> None:
            if event_callback:
                event_callback(adapter.key, category, event, payload)

        candidates, failures = collect_category_candidates(
            category,
            urls_for_category(urls, category),
            target,
            fetcher=adapter.fetch_product,
            delay_seconds=actual_delay,
            event_callback=emit,
            max_attempts=max(100, target * 6),
        )
        catalog["candidates"].extend(candidates)
        catalog["failures"].extend(failures)
        if checkpoint_path:
            write_json_atomic(checkpoint_path, catalog)
    return catalog


def print_discovery_event(
    retailer_key: str,
    category: str,
    event: str,
    payload: dict,
) -> None:
    prefix = f"[{retailer_key.upper()}][{category}]"
    if event == "fetching":
        print(
            f"{prefix} {payload['attempt']}/{payload['total']} đang crawl: "
            f"{payload['url']}",
            flush=True,
        )
    elif event == "accepted":
        product = payload["product"]
        print(
            f"{prefix} nhận #{payload['accepted']}: {product.name} | "
            f"SKU {product.sku or '-'} | {product.sale_price_vnd:,} VND",
            flush=True,
        )
    elif event == "failed":
        message = str(payload.get("message") or "").replace("\n", " ")
        print(
            f"{prefix} bỏ qua: {payload.get('error_type')} | {message}",
            flush=True,
        )


def write_json_atomic(output_path: Path, value: dict) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}-",
        suffix=".tmp",
        dir=output_path.parent,
        text=True,
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump(value, file, ensure_ascii=False, indent=2)
        os.replace(temporary_name, output_path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m product_advisor retail collect",
        description="Thu danh mục ứng viên từ sitemap công khai của FPT Shop."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/staging/retail_candidates.json"),
    )
    parser.add_argument("--laptop", type=int, default=DEFAULT_TARGETS["laptop"])
    parser.add_argument(
        "--smartphone",
        type=int,
        default=DEFAULT_TARGETS["smartphone"],
    )
    parser.add_argument("--tablet", type=int, default=DEFAULT_TARGETS["tablet"])
    parser.add_argument(
        "--delay",
        type=float,
        default=None,
        help="Ghi đè crawl delay của adapter; mặc định tuân theo từng website.",
    )
    parser.add_argument(
        "--retailer",
        choices=(*retailer_keys(), "all"),
        default="fpt",
    )
    args = parser.parse_args(argv)

    targets = {
        "laptop": args.laptop,
        "smartphone": args.smartphone,
        "tablet": args.tablet,
    }
    selected = retailer_keys() if args.retailer == "all" else (args.retailer,)
    catalogs = [
        collect_retailer_catalog(
            key,
            targets,
            delay_seconds=args.delay,
            event_callback=print_discovery_event,
        )
        for key in selected
    ]
    catalog = {
        "collected_at": date.today().isoformat(),
        "retailers": list(selected),
        "targets": targets,
        "candidates": [item for result in catalogs for item in result["candidates"]],
        "failures": [item for result in catalogs for item in result["failures"]],
    }
    write_json_atomic(args.output, catalog)

    counts = {
        category: sum(
            item["category"] == category for item in catalog["candidates"]
        )
        for category in targets
    }
    print(f"Ứng viên đã thu: {counts}")
    print(f"Trang lỗi/bỏ qua: {len(catalog['failures'])}")
    print(f"Đã ghi: {args.output}")
    return 0 if all(counts[category] >= targets[category] for category in targets) else 1


if __name__ == "__main__":
    raise SystemExit(main())
