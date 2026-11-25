"""Hằng số ánh xạ giữa catalog chuẩn và schema PostgreSQL."""

DATABASE_SCHEMA_VERSION = 4

TECHNICAL_COLUMNS = (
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
SPEC_SOURCE_COLUMNS = (
    "spec_source_name",
    "spec_source_url",
    "spec_verified_at",
)
CONTENT_COLUMNS = (
    "recommended_for",
    "description",
    "advantages",
    "limitations",
    "buying_advice",
    "rag_document",
)
OFFER_COLUMNS = (
    "estimated_price_vnd",
    "price_display_vnd",
    "price_source_name",
    "price_source_url",
    "price_source_product_id",
    "price_checked_at",
    "availability_status",
    "availability_checked_at",
)
SPEC_TABLES = {
    "laptop": "laptop_specifications",
    "smartphone": "smartphone_specifications",
    "tablet": "tablet_specifications",
}

