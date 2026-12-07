"""Đọc và dựng bản nháp duyệt ứng viên từ data/staging/retail/*_candidates.json."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

from product_advisor.catalog.schema import CANONICAL_COLUMNS
from product_advisor.config import STAGING_RETAIL_DIR
from product_advisor.db.repository import load_retailer_offers, next_product_id


_RAM_PATTERN = re.compile(r"\b(4|6|8|12|16|24|32|64)\s*GB\b", re.IGNORECASE)
_STORAGE_PATTERN = re.compile(r"\b(64|128|256|512)\s*GB\b|\b(1|2)\s*TB\b", re.IGNORECASE)


def _load_candidate_files(staging_dir: Path) -> list[dict]:
    if not staging_dir.exists():
        return []
    candidates: list[dict] = []
    for path in sorted(staging_dir.glob("*_candidates.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        file_retailer = str(payload.get("retailer") or "").strip().casefold()
        collected_at = str(payload.get("collected_at") or "").strip()
        for item in payload.get("candidates") or []:
            if not isinstance(item, dict):
                continue
            variants = item.get("variants") or []
            in_stock = any(bool(v.get("in_stock")) for v in variants if isinstance(v, dict))
            retailer_key = str(item.get("retailer_key") or file_retailer).strip().casefold()
            sku = str(item.get("sku") or "").strip()
            price_vnd = int(item.get("sale_price_vnd") or item.get("list_price_vnd") or 0)
            if not sku or not retailer_key:
                continue
            candidates.append(
                {
                    "retailer_key": retailer_key,
                    "retailer_name": str(item.get("retailer_name") or retailer_key.upper()),
                    "sku": sku,
                    "name": str(item.get("name") or ""),
                    "brand": str(item.get("brand") or ""),
                    "category": str(item.get("category") or "").casefold(),
                    "list_price_vnd": int(item.get("list_price_vnd") or 0),
                    "sale_price_vnd": price_vnd,
                    "price_display_vnd": f"{price_vnd:,}" if price_vnd > 0 else "",
                    "canonical_url": str(item.get("canonical_url") or ""),
                    "in_stock": in_stock,
                    "collected_at": str(item.get("collected_at") or collected_at),
                    "verification_status": str(item.get("verification_status") or ""),
                    "variants": variants,
                }
            )
    return candidates


def list_staging_candidates(
    *,
    staging_dir: Path = STAGING_RETAIL_DIR,
    database_url: str | None = None,
    retailer: str | None = None,
    category: str | None = None,
    only_new: bool = False,
    query: str | None = None,
) -> list[dict]:
    """Liệt kê ứng viên crawl kèm trạng thái đã có trong PostgreSQL hay chưa."""
    candidates = _load_candidate_files(staging_dir)
    existing_map: dict[tuple[str, str], str] = {}
    try:
        offers = load_retailer_offers(database_url=database_url)
        for offer in offers:
            key = (
                str(offer.get("retailer_key") or "").strip().casefold(),
                str(offer.get("price_source_product_id") or "").strip().casefold(),
            )
            existing_map[key] = str(offer.get("product_id") or "")
    except Exception:
        existing_map = {}

    clean_q = (query or "").strip().casefold()
    clean_retailer = (retailer or "").strip().casefold()
    clean_category = (category or "").strip().casefold()

    enriched: list[dict] = []
    for item in candidates:
        if clean_retailer and item["retailer_key"] != clean_retailer:
            continue
        if clean_category and item["category"] != clean_category:
            continue
        if clean_q and (
            clean_q not in item["name"].casefold()
            and clean_q not in item["brand"].casefold()
            and clean_q not in item["sku"].casefold()
        ):
            continue
        existing_pid = existing_map.get(
            (item["retailer_key"], item["sku"].casefold()),
            "",
        )
        if only_new and existing_pid:
            continue
        enriched.append(
            {
                **{k: v for k, v in item.items() if k != "variants"},
                "already_in_catalog": bool(existing_pid),
                "existing_product_id": existing_pid,
            }
        )
    return enriched


def build_candidate_draft(
    retailer_key: str,
    sku: str,
    *,
    staging_dir: Path = STAGING_RETAIL_DIR,
    database_url: str | None = None,
) -> dict | None:
    """Tạo bản nháp 33 cột điền sẵn giá/URL/SKU từ một ứng viên staging."""
    clean_retailer = retailer_key.strip().casefold()
    clean_sku = sku.strip().casefold()
    match = next(
        (
            item
            for item in _load_candidate_files(staging_dir)
            if item["retailer_key"] == clean_retailer
            and item["sku"].casefold() == clean_sku
        ),
        None,
    )
    if match is None:
        return None

    category = match["category"] if match["category"] in {"laptop", "smartphone", "tablet"} else "laptop"
    try:
        suggested_id = next_product_id(category, database_url=database_url)
    except Exception:
        prefix = {"laptop": "LAP", "smartphone": "PHN", "tablet": "TAB"}[category]
        suggested_id = f"{prefix}999"

    today_str = date.today().isoformat()
    variant_text = ""
    if match["variants"] and isinstance(match["variants"][0], dict):
        variant_text = str(match["variants"][0].get("name") or "")
    combined_name = f"{match['name']} {variant_text}"
    ram_match = _RAM_PATTERN.search(combined_name)
    storage_match = _STORAGE_PATTERN.search(combined_name)

    draft = {column: "" for column in CANONICAL_COLUMNS}
    draft.update(
        {
            "id": suggested_id,
            "category": category,
            "brand": match["brand"],
            "model": match["name"],
            "estimated_price_vnd": str(match["sale_price_vnd"] or ""),
            "price_display_vnd": match["price_display_vnd"],
            "ram": f"{ram_match.group(1)}GB" if ram_match else "",
            "storage": storage_match.group(0).replace(" ", "") if storage_match else "",
            "spec_source_name": f"{match['brand']} Official" if match["brand"] else "",
            "spec_verified_at": today_str,
            "price_source_name": match["retailer_name"],
            "price_source_url": match["canonical_url"],
            "price_source_product_id": match["sku"],
            "price_checked_at": match["collected_at"] or today_str,
            "availability_status": "in_stock" if match["in_stock"] else "out_of_stock",
            "availability_checked_at": match["collected_at"] or today_str,
        }
    )
    return draft
