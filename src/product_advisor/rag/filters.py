"""Phân tích câu hỏi tiếng Việt thành thực thể, filter ChromaDB và mở rộng truy vấn."""

from __future__ import annotations

import re
from typing import Any


BATTERY_QUERY_EXPANSION = "long battery life large battery battery capacity"


SUPPORTED_BRANDS = {
    "acer": "Acer",
    "apple": "Apple",
    "asus": "ASUS",
    "dell": "Dell",
    "framework": "Framework",
    "gigabyte": "Gigabyte",
    "google": "Google",
    "hp": "HP",
    "honor": "HONOR",
    "huawei": "Huawei",
    "lenovo": "Lenovo",
    "microsoft": "Microsoft",
    "msi": "MSI",
    "nothing": "Nothing",
    "oneplus": "OnePlus",
    "oppo": "OPPO",
    "realme": "realme",
    "redmagic": "REDMAGIC",
    "samsung": "Samsung",
    "vivo": "vivo",
    "xiaomi": "Xiaomi",
}

# Ánh xạ dòng sản phẩm / sub-brand phổ biến sang (brand chuẩn, category mặc định).
# Xếp cụm dài trước để "galaxy tab", "redmi pad", "legion tab" khớp trước từ ngắn.
SUB_BRAND_ALIASES: tuple[tuple[str, str, str], ...] = (
    ("galaxy tab", "Samsung", "tablet"),
    ("redmi pad", "Xiaomi", "tablet"),
    ("poco pad", "Xiaomi", "tablet"),
    ("legion tab", "Lenovo", "tablet"),
    ("macbook", "Apple", "laptop"),
    ("iphone", "Apple", "smartphone"),
    ("ipad", "Apple", "tablet"),
    ("matepad", "Huawei", "tablet"),
    ("galaxy z fold", "Samsung", "smartphone"),
    ("galaxy z flip", "Samsung", "smartphone"),
    ("z fold", "Samsung", "smartphone"),
    ("z flip", "Samsung", "smartphone"),
    ("galaxy", "Samsung", "smartphone"),
    ("redmi", "Xiaomi", "smartphone"),
    ("poco", "Xiaomi", "smartphone"),
    ("find x", "OPPO", "smartphone"),
    ("vivobook", "ASUS", "laptop"),
    ("zenbook", "ASUS", "laptop"),
    ("expertbook", "ASUS", "laptop"),
    ("tuf gaming", "ASUS", "laptop"),
    ("rog", "ASUS", "laptop"),
    ("tuf", "ASUS", "laptop"),
    ("thinkpad", "Lenovo", "laptop"),
    ("ideapad", "Lenovo", "laptop"),
    ("legion", "Lenovo", "laptop"),
    ("aspire", "Acer", "laptop"),
    ("predator", "Acer", "laptop"),
    ("cyborg", "MSI", "laptop"),
    ("prestige", "MSI", "laptop"),
    ("katana", "MSI", "laptop"),
    ("omnibook", "HP", "laptop"),
    ("pavilion", "HP", "laptop"),
    ("victus", "HP", "laptop"),
    ("inspiron", "Dell", "laptop"),
    ("latitude", "Dell", "laptop"),
    ("xps", "Dell", "laptop"),
)

# Các phần regex dùng chung cho giá một đầu và khoảng giá.
PRICE_NUMBER_PATTERN = r"\d+(?:[.,]\d+)?"
PRICE_UNIT_PATTERN = r"(?:triệu|trieu|tr|củ|cu|m|vnd|đ)"
PRICE_VALUE_PATTERN = rf"({PRICE_NUMBER_PATTERN})\s*({PRICE_UNIT_PATTERN})(?!\w)"
PRICE_RANGE_PATTERN = (
    rf"(?:(?:từ|tu|khoảng|khoang|tầm|tam)\s*)?"
    rf"({PRICE_NUMBER_PATTERN})\s*({PRICE_UNIT_PATTERN})?"
    rf"\s*(?:đến|den|tới|toi|[-–~])\s*"
    rf"({PRICE_NUMBER_PATTERN})\s*({PRICE_UNIT_PATTERN})(?!\w)"
)
TARGET_PRICE_TOLERANCE = 0.10

RAM_GTE_PATTERNS = (
    r"\bram\s*:?\s*(?:từ|tu|tối\s+thiểu|toi\s+thieu|ít\s+nhất|it\s+nhat|>=)\s*(\d+)\s*gb\b",
    r"\bram\s*:?\s*(\d+)\s*gb\s*(?:trở\s+lên|tro\s+len|\+)",
    r"\b(?:từ|tu|tối\s+thiểu|toi\s+thieu|ít\s+nhất|it\s+nhat|>=)\s*(\d+)\s*gb\s*ram\b",
)
RAM_LTE_PATTERNS = (
    r"\bram\s*:?\s*(?:tối\s+đa|toi\s+da|không\s+quá|khong\s+qua|<=)\s*(\d+)\s*gb\b",
)
RAM_LT_PATTERNS = (
    r"\bram\s*:?\s*(?:dưới|duoi|<(?!=))\s*(\d+)\s*gb\b",
)
RAM_PATTERNS = (
    r"\bram\s*:?\s*(\d+)\s*gb\b",
    r"\b(\d+)\s*gb\s*ram\b",
)

STORAGE_KEYWORD_PATTERN = r"(?:ssd|ổ\s+cứng|o\s+cung|bộ\s+nhớ|bo\s+nho|dung\s+lượng|dung\s+luong|storage|rom)"
STORAGE_GTE_PATTERNS = (
    rf"(?<!\w){STORAGE_KEYWORD_PATTERN}\s*:?\s*(?:từ|tu|tối\s+thiểu|toi\s+thieu|ít\s+nhất|it\s+nhat|>=)\s*(\d+)\s*(gb|tb)\b",
    rf"(?<!\w){STORAGE_KEYWORD_PATTERN}\s*:?\s*(\d+)\s*(gb|tb)\s*(?:trở\s+lên|tro\s+len|\+)",
)
STORAGE_PATTERNS = (
    rf"(?<!\w){STORAGE_KEYWORD_PATTERN}\s*:?\s*(\d+)\s*(gb|tb)\b",
    rf"\b(\d+)\s*(gb|tb)\s*{STORAGE_KEYWORD_PATTERN}(?!\w)",
)

WEIGHT_BOUND_PATTERNS = (
    ("$lte", r"(?:không\s+quá|khong\s+qua|tối\s+đa|toi\s+da|<=)\s*(\d+(?:[.,]\d+)?)\s*(kg|g)\b"),
    ("$lt", r"(?:dưới|duoi|nhẹ\s+hơn|nhe\s+hon|<(?!=))\s*(\d+(?:[.,]\d+)?)\s*(kg|g)\b"),
)
BATTERY_MAH_BOUND_PATTERNS = (
    ("$gte", r"pin\s*(?:từ|tu|tối\s+thiểu|toi\s+thieu|ít\s+nhất|it\s+nhat|>=)\s*(\d+)\s*mah\b"),
    ("$gte", r"pin\s*(\d+)\s*mah\s*(?:trở\s+lên|tro\s+len|\+)"),
    ("$gt", r"pin\s*(?:trên|tren|hơn|hon|>(?!=))\s*(\d+)\s*mah\b"),
)
CHARGING_W_BOUND_PATTERNS = (
    ("$gte", r"(?:sạc|sac)(?:\s+nhanh)?\s*(?:từ|tu|tối\s+thiểu|toi\s+thieu|ít\s+nhất|it\s+nhat|>=)\s*(\d+)\s*w\b"),
    ("$gte", r"(?:sạc|sac)(?:\s+nhanh)?\s*(\d+)\s*w\s*(?:trở\s+lên|tro\s+len|\+)"),
    ("$gt", r"(?:sạc|sac)(?:\s+nhanh)?\s*(?:trên|tren|hơn|hon|>(?!=))\s*(\d+)\s*w\b"),
)
CAMERA_MP_BOUND_PATTERNS = (
    ("$gte", r"camera\s*(?:từ|tu|tối\s+thiểu|toi\s+thieu|ít\s+nhất|it\s+nhat|>=)\s*(\d+)\s*mp\b"),
    ("$gte", r"camera\s*(\d+)\s*mp\s*(?:trở\s+lên|tro\s+len|\+)"),
    ("$gt", r"camera\s*(?:trên|tren|hơn|hon|>(?!=))\s*(\d+)\s*mp\b"),
)


def _normalize_vietnamese_price_slang(text: str) -> str:
    """Chuẩn hóa cách nói tiếng Việt như '15tr5', '15 triệu rưỡi', '15 củ 5'."""
    normalized = re.sub(
        r"(\d+)\s*(?:triệu|trieu|tr|củ|cu)\s*(?:rưỡi|ruoi)\b",
        r"\1.5 triệu",
        text,
    )
    normalized = re.sub(
        r"\b(\d+)\s*(?:triệu|trieu|tr|củ|cu)\s*(\d)(?!\d|\s*(?:gb|tb|mah|mp|w|kg|g|inch))\b",
        r"\1.\2 triệu",
        normalized,
    )
    return normalized


def price_value_to_vnd(value: str, unit: str) -> int:
    """Đổi một số tiền và đơn vị đã tách thành số nguyên VND."""
    price = float(value.replace(",", "."))
    if unit in {"triệu", "trieu", "tr", "củ", "cu", "m"}:
        return int(round(price * 1_000_000))
    return int(round(price))


def price_match_to_vnd(match: re.Match) -> int:
    """Đổi phần số tiền regex tìm được thành số nguyên VND."""
    return price_value_to_vnd(match.group(1), match.group(2))


def extract_ram_constraint(text: str) -> tuple[str, int] | None:
    """Tách điều kiện RAM: hỗ trợ cận (>=, <=, <) và chính xác (=)."""
    for pattern in RAM_GTE_PATTERNS:
        match = re.search(pattern, text)
        if match:
            return "$gte", int(match.group(1))
    for pattern in RAM_LTE_PATTERNS:
        match = re.search(pattern, text)
        if match:
            return "$lte", int(match.group(1))
    for pattern in RAM_LT_PATTERNS:
        match = re.search(pattern, text)
        if match:
            return "$lt", int(match.group(1))
    for pattern in RAM_PATTERNS:
        match = re.search(pattern, text)
        if match:
            return "$eq", int(match.group(1))
    return None


def extract_exact_ram_gb(text: str) -> int | None:
    """Lấy dung lượng RAM khi câu hỏi ghi rõ từ RAM."""
    for pattern in RAM_PATTERNS:
        match = re.search(pattern, text)
        if match:
            return int(match.group(1))
    return None


def extract_storage_constraint(text: str) -> tuple[str, int] | None:
    """Tách điều kiện lưu trữ (SSD/bộ nhớ): hỗ trợ cận dưới (>=) và chính xác (=)."""
    for pattern in STORAGE_GTE_PATTERNS:
        match = re.search(pattern, text)
        if match:
            value = int(match.group(1))
            return "$gte", (value * 1024 if match.group(2) == "tb" else value)
    for pattern in STORAGE_PATTERNS:
        match = re.search(pattern, text)
        if match:
            value = int(match.group(1))
            return "$eq", (value * 1024 if match.group(2) == "tb" else value)
    return None


def extract_exact_storage_gb(text: str) -> int | None:
    """Lấy dung lượng lưu trữ khi có SSD, bộ nhớ, dung lượng hoặc storage."""
    for pattern in STORAGE_PATTERNS:
        match = re.search(pattern, text)
        if match:
            value = int(match.group(1))
            return value * 1024 if match.group(2) == "tb" else value
    return None


def _extract_weight_constraint(text: str) -> tuple[str, float] | None:
    for operator, pattern in WEIGHT_BOUND_PATTERNS:
        match = re.search(pattern, text)
        if match:
            raw_val = float(match.group(1).replace(",", "."))
            unit = match.group(2).casefold()
            weight_kg = raw_val / 1000.0 if unit == "g" else raw_val
            return operator, round(weight_kg, 3)
    return None


def _extract_int_bound(text: str, patterns: tuple[tuple[str, str], ...]) -> tuple[str, int] | None:
    for operator, pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return operator, int(match.group(1))
    return None


def extract_entities(question: str) -> dict[str, Any]:
    """Trích xuất có cấu trúc toàn bộ thực thể từ câu hỏi tiếng Việt."""
    text = _normalize_vietnamese_price_slang(question.casefold())

    # 1. Category rõ ràng
    explicit_category: str | None = None
    if (
        "laptop" in text
        or "máy tính xách tay" in text
        or "may tinh xach tay" in text
        or re.search(r"(?<!\w)lap(?!\w)", text)
    ):
        explicit_category = "laptop"
    elif (
        "máy tính bảng" in text
        or "may tinh bang" in text
        or re.search(r"(?<!\w)(?:tablet|mtb)(?!\w)", text)
    ):
        explicit_category = "tablet"
    elif (
        "điện thoại" in text
        or "dien thoai" in text
        or "smartphone" in text
        or re.search(r"(?<!\w)(?:đt|dt)(?!\w)", text)
    ):
        explicit_category = "smartphone"

    # 2. Brand + Sub-brand aliases (giữ thứ tự xuất hiện trong câu hỏi, hỗ trợ nhiều hãng)
    brand_hits: list[tuple[int, str]] = []
    aliases_matched: list[str] = []
    inferred_category: str | None = None
    occupied_spans: list[tuple[int, int]] = []

    for alias, canonical_brand, default_cat in SUB_BRAND_ALIASES:
        match = re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", text)
        if not match:
            continue
        span = match.span()
        if any(span[0] >= s and span[1] <= e for s, e in occupied_spans):
            continue
        occupied_spans.append(span)
        aliases_matched.append(alias)
        brand_hits.append((span[0], canonical_brand))
        if inferred_category is None:
            inferred_category = default_cat

    for brand_key, canonical_brand in SUPPORTED_BRANDS.items():
        match = re.search(rf"(?<!\w){re.escape(brand_key)}(?!\w)", text)
        if match:
            brand_hits.append((match.start(), canonical_brand))

    brand_hits.sort(key=lambda pair: pair[0])
    brands: list[str] = []
    for _, canonical_brand in brand_hits:
        if canonical_brand not in brands:
            brands.append(canonical_brand)

    category = explicit_category or inferred_category

    # 3. Price constraints
    price_conditions: list[dict[str, Any]] = []
    price_range_match = re.search(PRICE_RANGE_PATTERN, text)
    if price_range_match:
        lower_unit = price_range_match.group(2) or price_range_match.group(4)
        lower_price = price_value_to_vnd(price_range_match.group(1), lower_unit)
        upper_price = price_value_to_vnd(
            price_range_match.group(3),
            price_range_match.group(4),
        )
        if lower_price > upper_price:
            lower_price, upper_price = upper_price, lower_price
        price_conditions.extend(
            [
                {"price_vnd": {"$gte": lower_price}},
                {"price_vnd": {"$lte": upper_price}},
            ]
        )
    else:
        price_patterns = [
            ("$lte", r"(?:không quá|khong qua|tối đa|toi da|<=)\s*"),
            ("$gte", r"(?:ít nhất|it nhat|từ|tu|>=)\s*"),
            ("$lt", r"(?:dưới|duoi|<(?!=))\s*"),
            ("$gt", r"(?:trên|tren|hơn|hon|>(?!=))\s*"),
        ]
        matched_bound = False
        for operator, prefix_pattern in price_patterns:
            price_match = re.search(prefix_pattern + PRICE_VALUE_PATTERN, text)
            if price_match:
                price_conditions.append(
                    {"price_vnd": {operator: price_match_to_vnd(price_match)}}
                )
                matched_bound = True
                break
        if not matched_bound:
            target_match = re.search(PRICE_VALUE_PATTERN, text)
            if target_match:
                target_price = price_match_to_vnd(target_match)
                tolerance = int(target_price * TARGET_PRICE_TOLERANCE)
                price_conditions.extend(
                    [
                        {"price_vnd": {"$gte": target_price - tolerance}},
                        {"price_vnd": {"$lte": target_price + tolerance}},
                    ]
                )

    ram = extract_ram_constraint(text)
    storage = extract_storage_constraint(text)
    weight_kg = _extract_weight_constraint(text)
    battery_mah = _extract_int_bound(text, BATTERY_MAH_BOUND_PATTERNS)
    charging_w = _extract_int_bound(text, CHARGING_W_BOUND_PATTERNS)
    camera_mp = _extract_int_bound(text, CAMERA_MP_BOUND_PATTERNS)

    return {
        "category": category,
        "brands": brands,
        "aliases_matched": aliases_matched,
        "price_conditions": price_conditions,
        "ram": ram,
        "storage": storage,
        "weight_kg": weight_kg,
        "battery_mah": battery_mah,
        "charging_w": charging_w,
        "camera_mp": camera_mp,
    }


def compose_where_filter(entities: dict[str, Any]) -> dict | None:
    """Dựng bộ lọc ChromaDB hợp lệ từ dict thực thể đã kiểm chứng."""
    conditions: list[dict[str, Any]] = []

    category = entities.get("category")
    if category in {"laptop", "smartphone", "tablet"}:
        conditions.append({"category": {"$eq": category}})

    brands = [b for b in (entities.get("brands") or []) if b]
    if len(brands) == 1:
        conditions.append({"brand": {"$eq": brands[0]}})
    elif len(brands) > 1:
        conditions.append({"brand": {"$in": brands}})

    for price_cond in entities.get("price_conditions") or []:
        conditions.append(price_cond)

    for key, field_name in (
        ("ram", "ram_gb"),
        ("storage", "storage_gb"),
        ("weight_kg", "weight_kg"),
        ("battery_mah", "battery_mah"),
        ("charging_w", "charging_w"),
        ("camera_mp", "camera_mp"),
    ):
        constraint = entities.get(key)
        if constraint and len(constraint) == 2:
            op, val = constraint
            conditions.append({field_name: {op: val}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def extract_filter(question: str) -> dict | None:
    """Tách category, hãng (1 hoặc nhiều), giá, RAM, bộ nhớ và cận thông số từ câu hỏi."""
    return compose_where_filter(extract_entities(question))


def expand_retrieval_query(question: str) -> str:
    """Thêm từ khóa tiếng Anh cho intent pin để khớp dữ liệu tiếng Anh."""
    normalized_question = question.casefold()
    has_battery_intent = re.search(
        r"\b(?:pin|battery)\b",
        normalized_question,
    )
    if not has_battery_intent or BATTERY_QUERY_EXPANSION in normalized_question:
        return question

    base_question = question.strip().rstrip(".!?")
    return f"{base_question}. {BATTERY_QUERY_EXPANSION}"
