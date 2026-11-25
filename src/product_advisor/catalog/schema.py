"""Canonical product schema and data-quality validation.

Module này định nghĩa các trường bắt buộc trước khi một sản phẩm được phép
đưa vào PostgreSQL/ChromaDB. Các trường không áp dụng cho category khác không bị
coi là thiếu dữ liệu.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from urllib.parse import urlparse


SCHEMA_VERSION = "2.2"
SUPPORTED_CATEGORIES = ("laptop", "smartphone", "tablet")
MAX_PRICE_AGE_DAYS = 30
MAX_AVAILABILITY_AGE_DAYS = 7
AVAILABILITY_STATUSES = frozenset(
    {"in_stock", "out_of_stock", "preorder", "discontinued"}
)

# Nguồn thông số phải là website chính thức. Giá có thể lấy thêm từ các nhà
# bán lẻ lớn tại Việt Nam. Domain con (ví dụ support.apple.com) vẫn hợp lệ.
OFFICIAL_SPEC_DOMAINS = frozenset(
    {
        "acer.com",
        "apple.com",
        "asus.com",
        "dell.com",
        "frameworkcomputer.com",
        "gigabyte.com",
        "google.com",
        "honor.com",
        "hp.com",
        "huawei.com",
        "lenovo.com",
        "microsoft.com",
        "motorola.com",
        "motorola.in",
        "mi.com",
        "msi.com",
        "nubia.com",
        "nothing.tech",
        "oneplus.com",
        "oppo.com",
        "realme.com",
        "redmagic.gg",
        "samsung.com",
        "tecno-mobile.com",
        "vivo.com",
        "xiaomi.com",
    }
)
TRUSTED_RETAIL_DOMAINS = frozenset(
    {
        "cellphones.com.vn",
        "dienmayxanh.com",
        "fptshop.com.vn",
        "gearvn.com",
        "phongvu.vn",
        "thegioididong.com",
    }
)

# Giữ toàn bộ cột hiện tại và bổ sung provenance/hệ điều hành/kết nối.
CANONICAL_COLUMNS = (
    "id",
    "category",
    "brand",
    "model",
    "estimated_price_vnd",
    "price_display_vnd",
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
    "recommended_for",
    "description",
    "advantages",
    "limitations",
    "buying_advice",
    "rag_document",
    "spec_source_name",
    "spec_source_url",
    "spec_verified_at",
    "price_source_name",
    "price_source_url",
    "price_source_product_id",
    "price_checked_at",
    "availability_status",
    "availability_checked_at",
)

COMMON_REQUIRED_FIELDS = (
    "id",
    "category",
    "brand",
    "model",
    "estimated_price_vnd",
    "price_display_vnd",
    "processor",
    "ram",
    "storage",
    "display",
    "os",
    "connectivity",
    "recommended_for",
    "description",
    "advantages",
    "limitations",
    "buying_advice",
    "rag_document",
    "spec_source_name",
    "spec_source_url",
    "spec_verified_at",
    "price_source_name",
    "price_source_url",
    "price_source_product_id",
    "price_checked_at",
    "availability_status",
    "availability_checked_at",
)

CATEGORY_REQUIRED_FIELDS = {
    "laptop": (
        "graphics",
        "weight",
        "charging",
    ),
    "smartphone": (
        "camera",
        "battery_capacity",
        "charging",
        "weight",
    ),
    "tablet": (
        "camera",
        "battery_capacity",
        "charging",
        "weight",
    ),
}

ID_PREFIXES = {
    "laptop": "LAP",
    "smartphone": "PHN",
    "tablet": "TAB",
}


@dataclass(frozen=True)
class ValidationIssue:
    """Một lỗi dữ liệu có thể chỉ ra chính xác sản phẩm và trường bị lỗi."""

    product_id: str
    field: str
    message: str


@dataclass(frozen=True)
class DataQualityReport:
    """Kết quả audit toàn bộ tập dữ liệu."""

    total_rows: int
    valid_rows: int
    issues: tuple[ValidationIssue, ...]

    @property
    def invalid_rows(self) -> int:
        invalid_ids = {issue.product_id for issue in self.issues}
        return len(invalid_ids)

    @property
    def passed(self) -> bool:
        return not self.issues


def _text(row: dict, field: str) -> str:
    return str(row.get(field) or "").strip()


def required_fields_for(category: str) -> tuple[str, ...]:
    """Trả về đúng trường bắt buộc của category, không ép trường không áp dụng."""
    return COMMON_REQUIRED_FIELDS + CATEGORY_REQUIRED_FIELDS.get(category, ())


def _url_domain(value: str) -> str:
    parsed = urlparse(value)
    if parsed.scheme != "https":
        return ""
    return (parsed.hostname or "").casefold()


def _domain_is_allowed(domain: str, allowed_domains: frozenset[str]) -> bool:
    return any(domain == item or domain.endswith(f".{item}") for item in allowed_domains)


def _validate_iso_date(
    product_id: str,
    field: str,
    value: str,
    current_date: date,
) -> tuple[date | None, ValidationIssue | None]:
    try:
        parsed_date = date.fromisoformat(value)
    except ValueError:
        return None, ValidationIssue(
            product_id,
            field,
            "Ngày phải theo định dạng YYYY-MM-DD.",
        )
    if parsed_date > current_date:
        return None, ValidationIssue(
            product_id,
            field,
            "Ngày xác minh không được nằm trong tương lai.",
        )
    return parsed_date, None


def validate_product_row(
    row: dict,
    *,
    today: date | None = None,
) -> list[ValidationIssue]:
    """Kiểm tra một sản phẩm trước khi cho phép index."""
    current_date = today or date.today()
    product_id = _text(row, "id") or "<missing-id>"
    category = _text(row, "category").casefold()
    issues: list[ValidationIssue] = []

    if category not in SUPPORTED_CATEGORIES:
        issues.append(
            ValidationIssue(
                product_id,
                "category",
                f"Category phải thuộc {SUPPORTED_CATEGORIES}.",
            )
        )

    for field in required_fields_for(category):
        if not _text(row, field):
            issues.append(
                ValidationIssue(product_id, field, "Thiếu trường bắt buộc.")
            )

    if category == "laptop" and not (
        _text(row, "estimated_battery_life") or _text(row, "battery_capacity")
    ):
        issues.append(
            ValidationIssue(
                product_id,
                "battery",
                "Laptop phải có thời lượng pin hoặc dung lượng pin được xác minh.",
            )
        )

    expected_prefix = ID_PREFIXES.get(category)
    if expected_prefix and not re.fullmatch(rf"{expected_prefix}\d{{3,}}", product_id):
        issues.append(
            ValidationIssue(
                product_id,
                "id",
                f"ID {category} phải có dạng {expected_prefix}001.",
            )
        )

    price_digits = re.sub(r"[^\d]", "", _text(row, "estimated_price_vnd"))
    if not price_digits or int(price_digits) <= 0:
        issues.append(
            ValidationIssue(product_id, "estimated_price_vnd", "Giá phải lớn hơn 0.")
        )

    spec_url = _text(row, "spec_source_url")
    if spec_url:
        spec_domain = _url_domain(spec_url)
        if not spec_domain or not _domain_is_allowed(spec_domain, OFFICIAL_SPEC_DOMAINS):
            issues.append(
                ValidationIssue(
                    product_id,
                    "spec_source_url",
                    "Nguồn thông số phải là URL HTTPS thuộc domain chính hãng.",
                )
            )

    price_url = _text(row, "price_source_url")
    if price_url:
        price_domain = _url_domain(price_url)
        allowed_price_domains = OFFICIAL_SPEC_DOMAINS | TRUSTED_RETAIL_DOMAINS
        if not price_domain or not _domain_is_allowed(price_domain, allowed_price_domains):
            issues.append(
                ValidationIssue(
                    product_id,
                    "price_source_url",
                    "Nguồn giá phải là URL HTTPS thuộc domain đã được duyệt.",
                )
            )

    spec_verified_at = _text(row, "spec_verified_at")
    if spec_verified_at:
        _, date_issue = _validate_iso_date(
            product_id,
            "spec_verified_at",
            spec_verified_at,
            current_date,
        )
        if date_issue:
            issues.append(date_issue)

    price_checked_at = _text(row, "price_checked_at")
    if price_checked_at:
        checked_date, date_issue = _validate_iso_date(
            product_id,
            "price_checked_at",
            price_checked_at,
            current_date,
        )
        if date_issue:
            issues.append(date_issue)
        elif checked_date and checked_date < current_date - timedelta(days=MAX_PRICE_AGE_DAYS):
            issues.append(
                ValidationIssue(
                    product_id,
                    "price_checked_at",
                    f"Giá đã quá {MAX_PRICE_AGE_DAYS} ngày, cần kiểm tra lại.",
                )
            )

    availability_status = _text(row, "availability_status").casefold()
    if availability_status and availability_status not in AVAILABILITY_STATUSES:
        issues.append(
            ValidationIssue(
                product_id,
                "availability_status",
                "Trạng thái tồn kho phải là in_stock, out_of_stock, preorder hoặc discontinued.",
            )
        )

    availability_checked_at = _text(row, "availability_checked_at")
    if availability_checked_at:
        checked_date, date_issue = _validate_iso_date(
            product_id,
            "availability_checked_at",
            availability_checked_at,
            current_date,
        )
        if date_issue:
            issues.append(date_issue)
        elif (
            checked_date
            and checked_date
            < current_date - timedelta(days=MAX_AVAILABILITY_AGE_DAYS)
        ):
            issues.append(
                ValidationIssue(
                    product_id,
                    "availability_checked_at",
                    f"Tồn kho đã quá {MAX_AVAILABILITY_AGE_DAYS} ngày, cần kiểm tra lại.",
                )
            )

    return issues


def is_product_indexable(row: dict) -> bool:
    """Chỉ sản phẩm đã xác nhận còn hàng mới được phục vụ trong RAG."""
    return _text(row, "availability_status").casefold() == "in_stock"


def validate_product_rows(
    rows: list[dict],
    *,
    today: date | None = None,
) -> DataQualityReport:
    """Audit toàn bộ dữ liệu, gồm lỗi từng dòng và ID trùng."""
    issues: list[ValidationIssue] = []
    seen_ids: set[str] = set()
    invalid_ids: set[str] = set()

    for row in rows:
        product_id = _text(row, "id") or "<missing-id>"
        row_issues = validate_product_row(row, today=today)
        issues.extend(row_issues)
        if row_issues:
            invalid_ids.add(product_id)

        if product_id in seen_ids:
            issues.append(
                ValidationIssue(product_id, "id", "ID bị trùng trong tập dữ liệu.")
            )
            invalid_ids.add(product_id)
        seen_ids.add(product_id)

    return DataQualityReport(
        total_rows=len(rows),
        valid_rows=len(rows) - len(invalid_ids),
        issues=tuple(issues),
    )
