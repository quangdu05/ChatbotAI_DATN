"""Phân tích câu hỏi thành filter ChromaDB và mở rộng truy vấn."""

from __future__ import annotations

import re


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

# Các phần regex dùng chung cho giá một đầu và khoảng giá.
PRICE_NUMBER_PATTERN = r"\d+(?:[.,]\d+)?"
PRICE_UNIT_PATTERN = r"(?:triệu|trieu|tr|m|vnd|đ)"
PRICE_VALUE_PATTERN = rf"({PRICE_NUMBER_PATTERN})\s*({PRICE_UNIT_PATTERN})"
PRICE_RANGE_PATTERN = (
    rf"(?:từ|tu)\s*({PRICE_NUMBER_PATTERN})\s*({PRICE_UNIT_PATTERN})?"
    rf"\s*(?:đến|den)\s*({PRICE_NUMBER_PATTERN})\s*({PRICE_UNIT_PATTERN})"
)
TARGET_PRICE_TOLERANCE = 0.10
RAM_PATTERNS = (
    r"\bram\s*:?\s*(\d+)\s*gb\b",
    r"\b(\d+)\s*gb\s*ram\b",
)
STORAGE_KEYWORD_PATTERN = r"(?:ssd|bộ nhớ|bo nho|dung lượng|dung luong|storage)"
STORAGE_PATTERNS = (
    rf"(?<!\w){STORAGE_KEYWORD_PATTERN}\s*:?\s*(\d+)\s*(gb|tb)\b",
    rf"\b(\d+)\s*(gb|tb)\s*{STORAGE_KEYWORD_PATTERN}(?!\w)",
)


def price_value_to_vnd(value: str, unit: str) -> int:
    """Đổi một số tiền và đơn vị đã tách thành số nguyên VND."""
    price = float(value.replace(",", "."))
    if unit in {"triệu", "trieu", "tr", "m"}:
        return int(price * 1_000_000)
    return int(price)


def price_match_to_vnd(match: re.Match) -> int:
    """Đổi phần số tiền regex tìm được thành số nguyên VND."""
    return price_value_to_vnd(match.group(1), match.group(2))


def extract_exact_ram_gb(text: str) -> int | None:
    """Lấy dung lượng RAM khi câu hỏi ghi rõ từ RAM."""
    for pattern in RAM_PATTERNS:
        match = re.search(pattern, text)
        if match:
            return int(match.group(1))
    return None


def extract_exact_storage_gb(text: str) -> int | None:
    """Lấy dung lượng lưu trữ khi có SSD, bộ nhớ, dung lượng hoặc storage."""
    for pattern in STORAGE_PATTERNS:
        match = re.search(pattern, text)
        if match:
            value = int(match.group(1))
            return value * 1024 if match.group(2) == "tb" else value
    return None


def extract_filter(question: str) -> dict | None:
    """Tách category, hãng, giá, RAM và bộ nhớ từ câu hỏi tiếng Việt.

    Ví dụ: "laptop cho sinh viên dưới 15 triệu" sẽ tạo điều kiện
    category=laptop và price_vnd<15000000. Khoảng giá tạo hai cận
    inclusive; RAM và bộ nhớ chỉ được lọc khi câu hỏi ghi rõ từ khóa.
    """
    text = question.casefold()
    conditions = []

    # Chỉ thêm category khi người dùng nói rõ loại sản phẩm.
    if "laptop" in text or "máy tính xách tay" in text:
        conditions.append({"category": {"$eq": "laptop"}})
    elif "điện thoại" in text or "dien thoai" in text or "smartphone" in text:
        conditions.append({"category": {"$eq": "smartphone"}})
    elif (
        "máy tính bảng" in text
        or "may tinh bang" in text
        or re.search(r"(?<!\w)tablet(?!\w)", text)
    ):
        conditions.append({"category": {"$eq": "tablet"}})

    # So khớp không phân biệt hoa/thường nhưng trả về đúng tên hãng trong metadata.
    for brand_key, canonical_brand in SUPPORTED_BRANDS.items():
        if re.search(rf"(?<!\w){re.escape(brand_key)}(?!\w)", text):
            conditions.append({"brand": {"$eq": canonical_brand}})
            break

    # Khoảng giá phải được nhận dạng trước từ đơn lẻ để tạo đủ hai cận.
    price_range_match = re.search(PRICE_RANGE_PATTERN, text)
    if price_range_match:
        lower_unit = price_range_match.group(2) or price_range_match.group(4)
        lower_price = price_value_to_vnd(
            price_range_match.group(1),
            lower_unit,
        )
        upper_price = price_value_to_vnd(
            price_range_match.group(3),
            price_range_match.group(4),
        )
        conditions.extend(
            [
                {"price_vnd": {"$gte": lower_price}},
                {"price_vnd": {"$lte": upper_price}},
            ]
        )

    # Mỗi cách diễn đạt ánh xạ sang đúng một toán tử của ChromaDB.
    # Kiểm tra <= và >= trước < và > để không nhận nhầm toán tử có dấu bằng.
    price_patterns = [
        ("$lte", r"(?:không quá|khong qua|tối đa|toi da|<=)\s*"),
        ("$gte", r"(?:ít nhất|it nhat|từ|tu|>=)\s*"),
        ("$lt", r"(?:dưới|duoi|<(?!=))\s*"),
        ("$gt", r"(?:trên|tren|hơn|hon|>(?!=))\s*"),
    ]

    price_constraint_added = bool(price_range_match)
    if not price_range_match:
        for operator, prefix_pattern in price_patterns:
            price_match = re.search(prefix_pattern + PRICE_VALUE_PATTERN, text)
            if price_match:
                conditions.append(
                    {"price_vnd": {operator: price_match_to_vnd(price_match)}}
                )
                price_constraint_added = True
                break

    # "Laptop 30 triệu" thường chỉ mức giá mục tiêu. Nếu không có từ chỉ cận
    # như dưới/trên/từ, giới hạn trong ±10% để tránh trả máy quá xa ngân sách.
    # (?!\w) ngăn đơn vị rút gọn "m" nhận nhầm 5000mAh là một mức giá.
    if not price_constraint_added:
        target_match = re.search(PRICE_VALUE_PATTERN + r"(?!\w)", text)
        if target_match:
            target_price = price_match_to_vnd(target_match)
            tolerance = int(target_price * TARGET_PRICE_TOLERANCE)
            conditions.extend(
                [
                    {"price_vnd": {"$gte": target_price - tolerance}},
                    {"price_vnd": {"$lte": target_price + tolerance}},
                ]
            )

    # Chỉ nhận con số có từ khóa rõ ràng để không nhầm pin, camera hoặc màn hình.
    ram_gb = extract_exact_ram_gb(text)
    if ram_gb is not None:
        conditions.append({"ram_gb": {"$eq": ram_gb}})

    storage_gb = extract_exact_storage_gb(text)
    if storage_gb is not None:
        conditions.append({"storage_gb": {"$eq": storage_gb}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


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

