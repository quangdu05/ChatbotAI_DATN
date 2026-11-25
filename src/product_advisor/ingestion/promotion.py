"""Audit retail candidates against the canonical catalog and build a safe shortlist."""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

from product_advisor.config import DATA_DIR
from product_advisor.db.repository import load_product_rows
from product_advisor.ingestion.coverage import PRICE_BANDS, coverage_counts
from product_advisor.ingestion.discovery import write_json_atomic
from product_advisor.ingestion.generic_shop import normalize_brand


SOURCE_PRIORITY = {"fpt": 0, "tgdd": 1, "cellphones": 2}
GENERIC_TOKENS = frozenset(
    {
        "laptop", "dien", "thoai", "smartphone", "tablet", "may", "tinh",
        "bang", "chinh", "hang", "new", "wifi", "5g",
    }
)
SHORTLIST_COLUMNS = (
    "retailer_key", "category", "price_band", "brand", "name", "sku",
    "sale_price_vnd", "canonical_url", "in_stock", "classification",
    "matched_product_id", "match_score", "verification_status",
)
REVIEW_COLUMNS = (
    "priority", "review_required", "recommended_action", "recommendation_reason",
    "candidate_file", "candidate_index", "retailer_key", "category", "brand",
    "name", "sku", "sale_price_vnd", "canonical_url", "in_stock",
    "classification", "matched_product_id", "match_score", "issue",
    "verification_status", "official_source_status", "official_source_name",
    "official_source_url", "official_source_checked_at", "official_source_note",
)


def normalize_text(value: object) -> str:
    text = str(value or "").replace("đ", "d").replace("Đ", "D")
    text = "".join(
        character
        for character in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(character)
    ).casefold()
    return " ".join(re.findall(r"[a-z0-9]+", text))


def _brand_key(value: object) -> str:
    text = normalize_text(value)
    aliases = {
        "iphone apple": "apple",
        "apple iphone": "apple",
        "asus": "asus",
        "hp": "hp",
    }
    return aliases.get(text, text)


def _model_tokens(value: object, brand: object = "") -> set[str]:
    brand_tokens = set(normalize_text(brand).split())
    return {
        token
        for token in normalize_text(value).split()
        if token not in GENERIC_TOKENS and token not in brand_tokens
    }


def _candidate_texts(candidate: dict) -> list[str]:
    values = [str(candidate.get("name") or "")]
    values.extend(
        str(variant.get("name") or "")
        for variant in candidate.get("variants") or []
        if isinstance(variant, dict)
    )
    return [normalize_text(value) for value in values if value.strip()]


def _candidate_in_stock(candidate: dict) -> bool:
    variants = [
        variant
        for variant in candidate.get("variants") or []
        if isinstance(variant, dict)
    ]
    return any(bool(variant.get("in_stock")) for variant in variants) if variants else True


def _candidate_issue(candidate: dict) -> str:
    required = ("name", "brand", "category", "sku", "canonical_url")
    missing = [field for field in required if not str(candidate.get(field) or "").strip()]
    try:
        price = int(candidate.get("sale_price_vnd") or 0)
    except (TypeError, ValueError):
        price = 0
    if price <= 0:
        missing.append("sale_price_vnd")
    if missing:
        return "Thiếu trường dữ liệu thô: " + ", ".join(missing)
    if candidate.get("category") not in PRICE_BANDS:
        return f"Category không hỗ trợ: {candidate.get('category')!r}"
    return ""


def _match_candidate(candidate: dict, products: list[dict]) -> tuple[str, float]:
    category = str(candidate.get("category") or "")
    brand = _brand_key(candidate.get("brand"))
    texts = _candidate_texts(candidate)
    best_id = ""
    best_score = 0.0
    exact_id = ""
    for product in products:
        if product.get("category") != category or _brand_key(product.get("brand")) != brand:
            continue
        model = normalize_text(product.get("model"))
        model_tokens = _model_tokens(product.get("model"), product.get("brand"))
        for text in texts:
            candidate_tokens = _model_tokens(text, candidate.get("brand"))
            if model and len(model) >= 8 and (model in text or text in model):
                exact_id = str(product.get("id") or "")
                best_score = 1.0
                break
            union = model_tokens | candidate_tokens
            jaccard = len(model_tokens & candidate_tokens) / len(union) if union else 0.0
            sequence = SequenceMatcher(None, model, text).ratio()
            score = max(jaccard, sequence)
            if score > best_score:
                best_id = str(product.get("id") or "")
                best_score = score
        if exact_id:
            break
    return (exact_id or best_id), round(best_score, 4)


def classify_candidates(candidates: list[dict], products: list[dict]) -> list[dict]:
    results = []
    for candidate in candidates:
        item = dict(candidate)
        issue = _candidate_issue(candidate)
        matched_id, score = _match_candidate(candidate, products) if not issue else ("", 0.0)
        if issue:
            classification = "invalid"
        elif score == 1.0 or score >= 0.92:
            classification = "existing_offer"
        elif score >= 0.68:
            classification = "ambiguous_match"
        else:
            classification = "new_product"
            matched_id = ""
        item.update(
            {
                "classification": classification,
                "matched_product_id": matched_id,
                "match_score": score,
                "issue": issue,
                "in_stock": _candidate_in_stock(candidate),
            }
        )
        results.append(item)
    return results


def _price_band(category: str, price: int) -> tuple[int, str] | None:
    for index, (minimum, maximum) in enumerate(PRICE_BANDS[category]):
        if price >= minimum and (maximum is None or price < maximum):
            upper = "∞" if maximum is None else str(maximum)
            return index, f"{minimum}-{upper}"
    return None


def _too_similar(candidate: dict, selected: list[dict]) -> bool:
    name = normalize_text(candidate.get("name"))
    for item in selected:
        if item.get("category") != candidate.get("category"):
            continue
        if _brand_key(item.get("brand")) != _brand_key(candidate.get("brand")):
            continue
        if SequenceMatcher(None, name, normalize_text(item.get("name"))).ratio() >= 0.9:
            return True
    return False


def build_shortlist(
    classified: list[dict],
    products: list[dict],
    *,
    minimum_per_band: int = 5,
) -> tuple[list[dict], dict[str, list[int]]]:
    counts = coverage_counts(products)
    deficits = {
        category: [max(0, minimum_per_band - count) for count in category_counts]
        for category, category_counts in counts.items()
    }
    eligible = [
        item
        for item in classified
        if item["classification"] == "new_product" and item["in_stock"]
    ]
    eligible.sort(
        key=lambda item: (
            SOURCE_PRIORITY.get(str(item.get("retailer_key") or ""), 99),
            int(item.get("sale_price_vnd") or 0),
            normalize_text(item.get("name")),
        )
    )
    selected: list[dict] = []
    for category, category_deficits in deficits.items():
        for band_index, deficit in enumerate(category_deficits):
            if deficit <= 0:
                continue
            for candidate in eligible:
                if deficit <= 0:
                    break
                if candidate.get("category") != category or _too_similar(candidate, selected):
                    continue
                band = _price_band(category, int(candidate.get("sale_price_vnd") or 0))
                if not band or band[0] != band_index:
                    continue
                item = dict(candidate)
                item["price_band"] = band[1]
                selected.append(item)
                deficit -= 1
    return selected, deficits


def build_review_queue(classified: list[dict]) -> list[dict]:
    """Build a complete human-review queue without approving any candidate."""
    queue = []
    for candidate in classified:
        item = dict(candidate)
        status = str(item.get("verification_status") or "needs_official_source")
        classification = str(item.get("classification") or "")
        if status == "approved":
            priority, required, action, reason = (
                0, False, "already_approved", "Đã được người dùng duyệt trước đó."
            )
        elif classification == "ambiguous_match":
            priority, required, action, reason = (
                1, True, "compare_existing",
                "Có thể là biến thể hoặc offer của sản phẩm đã có; cần đối chiếu model/SKU.",
            )
        elif classification == "invalid":
            priority, required, action, reason = (
                2, True, "fix_or_reject", item.get("issue") or "Dữ liệu thô không hợp lệ."
            )
        elif (
            classification == "new_product"
            and item.get("in_stock")
            and item.get("official_source_status") == "verified"
        ):
            priority, required, action, reason = (
                2, True, "ready_for_human_approval",
                "Đã có nguồn hãng đúng model/SKU; chờ người dùng duyệt.",
            )
        elif classification == "new_product" and item.get("in_stock"):
            priority, required, action, reason = (
                3, True, "find_official_source",
                "Sản phẩm mới còn hàng; cần URL hãng và chuẩn hóa schema 33 cột.",
            )
        elif classification == "existing_offer":
            priority, required, action, reason = (
                4, True, "verify_offer_link",
                "Khớp mạnh với catalog; chỉ liên kết offer sau khi xác nhận đúng biến thể.",
            )
        else:
            priority, required, action, reason = (
                5, False, "defer_out_of_stock", "Sản phẩm mới nhưng hiện không còn hàng."
            )
        item.update(
            {
                "priority": priority,
                "review_required": required,
                "recommended_action": action,
                "recommendation_reason": reason,
            }
        )
        queue.append(item)
    return sorted(
        queue,
        key=lambda item: (
            item["priority"],
            SOURCE_PRIORITY.get(str(item.get("retailer_key") or ""), 99),
            str(item.get("candidate_file") or ""),
            int(item.get("candidate_index") or 0),
        ),
    )


def load_source_evidence(path: Path) -> dict[tuple[str, str], dict]:
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    return {
        (str(row.get("retailer_key") or ""), str(row.get("sku") or "")): row
        for row in rows
        if row.get("retailer_key") and row.get("sku")
    }


def apply_source_evidence(
    classified: list[dict],
    evidence: dict[tuple[str, str], dict],
) -> list[dict]:
    fields = (
        "official_source_status", "official_source_name", "official_source_url",
        "official_source_checked_at", "official_source_note",
    )
    enriched = []
    for candidate in classified:
        item = dict(candidate)
        row = evidence.get(
            (str(item.get("retailer_key") or ""), str(item.get("sku") or "")),
            {},
        )
        item.update({field: row.get(field, "") for field in fields})
        enriched.append(item)
    return enriched


def load_candidate_directory(input_dir: Path) -> list[dict]:
    candidates: list[dict] = []
    for path in sorted(input_dir.glob("*_candidates.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for index, candidate in enumerate(payload.get("candidates") or []):
            item = dict(candidate)
            item.setdefault("retailer_key", path.stem.removesuffix("_candidates"))
            item["brand"] = normalize_brand(item.get("brand"), str(item.get("name") or ""))
            item["candidate_file"] = path.name
            item["candidate_index"] = index
            candidates.append(item)
    if not candidates:
        raise ValueError(f"Không tìm thấy ứng viên retail trong {input_dir}.")
    return candidates


def write_shortlist_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=SHORTLIST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in SHORTLIST_COLUMNS})
    temporary.replace(path)


def write_review_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=REVIEW_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in REVIEW_COLUMNS})
    temporary.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m product_advisor retail promote",
        description="Đối chiếu ứng viên retail và tạo shortlist an toàn để duyệt.",
    )
    parser.add_argument("--input-dir", type=Path, default=DATA_DIR / "staging" / "retail")
    parser.add_argument(
        "--output",
        type=Path,
        default=DATA_DIR / "staging" / "retail" / "promotion_report.json",
    )
    parser.add_argument(
        "--shortlist-output",
        type=Path,
        default=DATA_DIR / "staging" / "retail" / "promotion_shortlist.csv",
    )
    parser.add_argument(
        "--review-output",
        type=Path,
        default=DATA_DIR / "staging" / "retail" / "promotion_review_queue.csv",
    )
    parser.add_argument(
        "--ready-output",
        type=Path,
        default=DATA_DIR / "staging" / "retail" / "promotion_ready_for_approval.csv",
    )
    parser.add_argument(
        "--source-evidence",
        type=Path,
        default=DATA_DIR / "staging" / "retail" / "promotion_source_evidence.csv",
    )
    parser.add_argument("--minimum-per-band", type=int, default=5)
    args = parser.parse_args(argv)
    if args.minimum_per_band < 1:
        parser.error("--minimum-per-band phải lớn hơn 0.")

    products = load_product_rows()
    candidates = load_candidate_directory(args.input_dir)
    classified = apply_source_evidence(
        classify_candidates(candidates, products),
        load_source_evidence(args.source_evidence),
    )
    review_queue = build_review_queue(classified)
    shortlist, deficits = build_shortlist(
        classified,
        products,
        minimum_per_band=args.minimum_per_band,
    )
    groups = {
        name: [item for item in classified if item["classification"] == name]
        for name in ("existing_offer", "ambiguous_match", "new_product", "invalid")
    }
    report = {
        "summary": {
            "catalog_products": len(products),
            "retail_candidates": len(candidates),
            **{name: len(items) for name, items in groups.items()},
            "shortlist": len(shortlist),
            "review_required": sum(bool(item["review_required"]) for item in review_queue),
            "official_source_verified": sum(
                item.get("official_source_status") == "verified" for item in classified
            ),
        },
        "minimum_per_price_band": args.minimum_per_band,
        "price_band_deficits_before_promotion": deficits,
        "shortlist": shortlist,
        **groups,
    }
    write_json_atomic(args.output, report)
    write_shortlist_csv(args.shortlist_output, shortlist)
    write_review_csv(args.review_output, review_queue)
    ready_for_approval = [
        item
        for item in review_queue
        if item.get("recommended_action") == "ready_for_human_approval"
    ]
    write_review_csv(args.ready_output, ready_for_approval)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Báo cáo: {args.output}")
    print(f"Shortlist: {args.shortlist_output}")
    print(f"Hàng đợi duyệt toàn bộ: {args.review_output}")
    print(f"Ứng viên đủ nguồn chờ duyệt: {args.ready_output}")
    return 0
