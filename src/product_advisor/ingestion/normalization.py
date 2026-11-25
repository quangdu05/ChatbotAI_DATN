"""Create an auditable canonical draft from approved retail candidates."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path

from product_advisor.catalog.preparation import normalize_product_row, write_csv_atomic
from product_advisor.catalog.schema import CANONICAL_COLUMNS, ID_PREFIXES, validate_product_rows
from product_advisor.config import DATA_DIR
from product_advisor.db.repository import load_product_rows, retailer_key_from_row
from product_advisor.ingestion.generic_shop import normalize_brand
from product_advisor.ingestion.promotion import (
    apply_source_evidence,
    classify_candidates,
    load_candidate_directory,
    load_source_evidence,
)


ISSUE_COLUMNS = ("product_id", "field", "message")
ENRICHMENT_FIELDS = (
    "processor",
    "ram",
    "storage",
    "display",
    "graphics",
    "estimated_battery_life",
    "weight",
    "camera",
    "battery_capacity",
    "charging",
    "os",
    "connectivity",
)


def load_spec_enrichment(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    """Load reviewed official specifications keyed by retailer and source SKU."""
    if not path.exists():
        return {}
    rows: dict[tuple[str, str], dict[str, str]] = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for line_number, raw in enumerate(csv.DictReader(file), start=2):
            product_id = str(raw.get("id") or "").strip()
            retailer_key = str(raw.get("retailer_key") or "").strip()
            sku = str(raw.get("sku") or "").strip()
            if not product_id or not retailer_key or not sku:
                raise ValueError(
                    f"Thiếu id/retailer_key/sku trong {path} tại dòng {line_number}"
                )
            key = (retailer_key, sku)
            if key in rows:
                raise ValueError(f"Trùng retailer/SKU {retailer_key}/{sku} trong {path}")
            rows[key] = {
                field: str(raw.get(field) or "").strip()
                for field in ENRICHMENT_FIELDS
                if str(raw.get(field) or "").strip()
            }
            rows[key]["_expected_id"] = product_id
    return rows


def _exact_variant(candidate: dict) -> dict:
    sku = str(candidate.get("sku") or "")
    variants = [item for item in candidate.get("variants") or [] if isinstance(item, dict)]
    return next((item for item in variants if str(item.get("sku") or "") == sku), {})


def _variant_name(candidate: dict) -> str:
    variant = _exact_variant(candidate)
    return str(variant.get("name") or candidate.get("name") or "").strip()


def _clean_model(candidate: dict) -> str:
    brand = normalize_brand(candidate.get("brand"), str(candidate.get("name") or ""))
    value = _variant_name(candidate)
    value = re.sub(r"^(?:Laptop|Điện thoại|Máy tính bảng)\s+", "", value, flags=re.I)
    value = re.sub(rf"^{re.escape(brand)}\s+", "", value, flags=re.I)
    value = re.sub(r"\s*\([^)]*\)\s*$", "", value).strip()
    if candidate.get("category") in {"smartphone", "tablet"}:
        match = re.match(
            r"(.+?\b\d+\s*(?:GB|TB)(?:\s*[/+]\s*\d+\s*(?:GB|TB))?)\b",
            value,
            flags=re.I,
        )
        if match:
            value = match.group(1)
        ram, storage = _memory_fields(candidate)
        if ram and storage and storage.casefold() not in value.casefold():
            value = f"{value} {storage}"
    return re.sub(r"\s+", " ", value.replace(" / ", " ")).strip(" -")


def _memory_fields(candidate: dict) -> tuple[str, str]:
    value = _variant_name(candidate)
    pair = re.search(r"(\d+)\s*GB\s*[/+]\s*(\d+)\s*(GB|TB)\b", value, flags=re.I)
    if pair:
        return f"{pair.group(1)}GB", f"{pair.group(2)}{pair.group(3).upper()}"
    values = re.findall(r"(\d+)\s*(GB|TB)\b", value, flags=re.I)
    if len(values) >= 2:
        return f"{values[0][0]}{values[0][1].upper()}", f"{values[1][0]}{values[1][1].upper()}"
    if len(values) == 1:
        token = f"{values[0][0]}{values[0][1].upper()}"
        if candidate.get("category") == "laptop":
            return token, ""
        return "", token
    return "", ""


def _laptop_facts(candidate: dict) -> dict[str, str]:
    name = str(candidate.get("name") or "")
    facts = {"processor": "", "graphics": "", "display": "", "os": ""}
    parenthetical = re.search(r"\(([^)]*)\)", name)
    if parenthetical:
        tokens = [item.strip() for item in parenthetical.group(1).split(",")]
        if tokens:
            facts["processor"] = tokens[0]
        graphics = next((item for item in tokens if re.search(r"\bRTX\s*\d+", item, re.I)), "")
        facts["graphics"] = graphics
        display_tokens = [
            item for item in tokens
            if re.search(r"Full\s*HD|WUXGA|\b[234]K\b|OLED|QHD", item, re.I)
        ]
        facts["display"] = ", ".join(display_tokens)
        if any(re.search(r"Win(?:dows)?\s*11", item, re.I) for item in tokens):
            facts["os"] = "Windows 11"
    if not facts["processor"]:
        processor = re.search(
            r"\b(?:U[579]\s*\d{3}[A-Z]*|i[3579]-?\d{4,5}[A-Z]*|Core\s*[3579]\s*\d{3}[A-Z]*)\b",
            name,
            flags=re.I,
        )
        if processor:
            facts["processor"] = processor.group(0)
    return facts


def _next_ids(products: list[dict]) -> dict[str, int]:
    maximum = {category: 0 for category in ID_PREFIXES}
    for product in products:
        category = str(product.get("category") or "")
        prefix = ID_PREFIXES.get(category)
        match = re.fullmatch(rf"{prefix}(\d+)", str(product.get("id") or "")) if prefix else None
        if match:
            maximum[category] = max(maximum[category], int(match.group(1)))
    return maximum


def build_normalized_draft(
    candidates: list[dict],
    products: list[dict],
    evidence: dict[tuple[str, str], dict],
    enrichment: dict[tuple[str, str], dict[str, str]] | None = None,
    previous_rows: list[dict] | None = None,
) -> list[dict]:
    existing_offers = {
        (retailer_key_from_row(row), str(row.get("price_source_product_id") or ""))
        for row in products if row.get("price_source_product_id")
    }
    classified = apply_source_evidence(classify_candidates(candidates, products), evidence)
    approved = [
        item for item in classified
        if item.get("verification_status") == "approved"
        and item.get("classification") == "new_product"
        and (str(item.get("retailer_key") or ""), str(item.get("sku") or "")) not in existing_offers
    ]
    approved.sort(
        key=lambda item: (
            str(item.get("category") or ""),
            str(item.get("brand") or "").casefold(),
            _clean_model(item).casefold(),
            str(item.get("retailer_key") or ""),
            str(item.get("sku") or ""),
        )
    )
    # Reserve every staged ID, including incomplete rows, across partial imports.
    previous = {
        (retailer_key_from_row(row), row["price_source_product_id"]): row
        for row in previous_rows or []
    }
    counters = _next_ids(products + list(previous.values()))
    occupied = {row["id"] for row in products}
    allocated = set()
    today = date.today().isoformat()
    rows = []
    for candidate in approved:
        category = str(candidate.get("category") or "")
        key = (str(candidate.get("retailer_key") or ""), str(candidate.get("sku") or ""))
        saved = previous.get(key)
        if saved:
            product_id = saved["id"]
            if saved["category"] != category or product_id in occupied or product_id in allocated:
                raise ValueError(f"ID staging xung đột: {product_id} ({key})")
        else:
            counters[category] += 1
            product_id = f"{ID_PREFIXES[category]}{counters[category]:03d}"
        allocated.add(product_id)
        ram, storage = _memory_fields(candidate)
        laptop = _laptop_facts(candidate) if category == "laptop" else {}
        variant = _exact_variant(candidate)
        in_stock = bool(variant.get("in_stock", candidate.get("in_stock", True)))
        model = _clean_model(candidate)
        brand = normalize_brand(candidate.get("brand"), str(candidate.get("name") or ""))
        known = ", ".join(value for value in (ram, storage, laptop.get("display", "")) if value)
        row = {
            column: "" for column in CANONICAL_COLUMNS
        }
        row.update(
            {
                "id": product_id,
                "category": category,
                "brand": brand,
                "model": model,
                "estimated_price_vnd": str(candidate.get("sale_price_vnd") or ""),
                "processor": laptop.get("processor", ""),
                "ram": ram,
                "storage": storage,
                "display": laptop.get("display", ""),
                "graphics": laptop.get("graphics", ""),
                "os": laptop.get("os", ""),
                "recommended_for": "Chỉ tư vấn sau khi hoàn tất thông số chính hãng.",
                "description": f"{brand} {model}." + (f" Cấu hình đã xác định: {known}." if known else ""),
                "advantages": "Chưa kết luận trước khi hoàn tất đối chiếu thông số chính hãng.",
                "limitations": "Bản ghi đang ở bước chuẩn hóa; xem báo cáo trường còn thiếu.",
                "buying_advice": "Chưa đưa vào RAG cho đến khi canonical validator đạt.",
                "spec_source_name": str(candidate.get("official_source_name") or ""),
                "spec_source_url": str(candidate.get("official_source_url") or ""),
                "spec_verified_at": str(candidate.get("official_source_checked_at") or ""),
                "price_source_name": str(candidate.get("retailer_name") or candidate.get("retailer_key") or ""),
                "price_source_url": str(candidate.get("canonical_url") or ""),
                "price_source_product_id": str(candidate.get("sku") or ""),
                "price_checked_at": str(candidate.get("collected_at") or today)[:10],
                "availability_status": "in_stock" if in_stock else "out_of_stock",
                "availability_checked_at": str(candidate.get("collected_at") or today)[:10],
            }
        )
        enrichment_key = (
            str(candidate.get("retailer_key") or ""),
            str(candidate.get("sku") or ""),
        )
        reviewed = (enrichment or {}).get(enrichment_key, {})
        expected_id = reviewed.get("_expected_id")
        if expected_id and expected_id != row["id"]:
            raise ValueError(
                f"ID draft đã đổi cho {enrichment_key[0]}/{enrichment_key[1]}: "
                f"bảng thông số ghi {expected_id}, draft mới là {row['id']}"
            )
        for field, value in reviewed.items():
            if field in ENRICHMENT_FIELDS and value:
                row[field] = value
        rows.append(normalize_product_row(row))
    return rows


def write_issue_csv(path: Path, issues: tuple) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=ISSUE_COLUMNS)
        writer.writeheader()
        for issue in issues:
            writer.writerow(
                {"product_id": issue.product_id, "field": issue.field, "message": issue.message}
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m product_advisor retail normalize",
        description="Tạo draft canonical và báo cáo gap từ ứng viên retail đã duyệt.",
    )
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR / "staging" / "retail")
    parser.add_argument(
        "--source-evidence",
        type=Path,
        default=DATA_DIR / "staging" / "retail" / "promotion_source_evidence.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "staging" / "retail" / "approved_normalized_draft.csv",
    )
    parser.add_argument(
        "--spec-enrichment",
        type=Path,
        default=DATA_DIR / "staging" / "retail" / "approved_spec_enrichment.csv",
        help="CSV thông số chính hãng đã duyệt, khóa theo id của draft.",
    )
    parser.add_argument(
        "--issues-output",
        type=Path,
        default=DATA_DIR / "staging" / "retail" / "approved_normalization_issues.csv",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=DATA_DIR / "staging" / "retail" / "approved_normalization_report.json",
    )
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args(argv)

    products = load_product_rows()
    previous_rows = []
    if args.output.exists():
        with args.output.open(encoding="utf-8-sig", newline="") as stream:
            previous_rows = list(csv.DictReader(stream))
    rows = build_normalized_draft(
        load_candidate_directory(args.input_dir),
        products,
        load_source_evidence(args.source_evidence),
        load_spec_enrichment(args.spec_enrichment),
        previous_rows,
    )
    report = validate_product_rows(rows)
    write_csv_atomic(args.output, rows)
    write_issue_csv(args.issues_output, report.issues)
    fields = Counter(issue.field for issue in report.issues)
    summary = {
        "draft_rows": report.total_rows,
        "valid_rows": report.valid_rows,
        "invalid_rows": report.invalid_rows,
        "issue_count": len(report.issues),
        "issues_by_field": dict(sorted(fields.items(), key=lambda item: (-item[1], item[0]))),
    }
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Draft 33 cột: {args.output}")
    print(f"Báo cáo thiếu trường: {args.issues_output}")
    return 1 if args.strict and not report.passed else 0


if __name__ == "__main__":
    raise SystemExit(main())
