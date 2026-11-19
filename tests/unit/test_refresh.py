"""Unit tests for exact-SKU retailer refresh and availability gating."""

import unittest
from datetime import date

from product_advisor.ingestion.models import RetailProduct, RetailVariant
from product_advisor.ingestion.refresh import refresh_product_row, sku_from_url


def retailer_product(*, in_stock: bool, sale_price: int = 12_990_000) -> RetailProduct:
    return RetailProduct(
        name="Test Product",
        brand="Samsung",
        category="tablet",
        sku="SKU-001",
        list_price_vnd=14_990_000,
        sale_price_vnd=sale_price,
        canonical_url="https://fptshop.com.vn/may-tinh-bang/test",
        variants=(
            RetailVariant(
                sku="SKU-001",
                name="Test Product",
                url="https://fptshop.com.vn/may-tinh-bang/test?sku=SKU-001",
                attributes=(("Màu sắc", "Xám"),),
                in_stock=in_stock,
            ),
        ),
    )


class RefreshRetailDataTests(unittest.TestCase):
    def test_sku_is_read_from_url(self):
        self.assertEqual(
            sku_from_url("https://fptshop.com.vn/test?sku=00917100"),
            "00917100",
        )

    def test_exact_in_stock_sku_updates_price_and_dates(self):
        row = {
            "id": "TAB101",
            "price_source_url": "https://fptshop.com.vn/test?sku=SKU-001",
        }

        refreshed = refresh_product_row(
            row,
            retailer_product(in_stock=True),
            checked_on=date(2026, 11, 12),
        )

        self.assertEqual(refreshed["price_source_product_id"], "SKU-001")
        self.assertEqual(refreshed["estimated_price_vnd"], "12990000")
        self.assertEqual(refreshed["availability_status"], "in_stock")
        self.assertEqual(refreshed["availability_checked_at"], "2026-11-12")

    def test_out_of_stock_sku_is_preserved_but_marked_unavailable(self):
        refreshed = refresh_product_row(
            {"id": "TAB102", "price_source_product_id": "SKU-001"},
            retailer_product(in_stock=False),
            checked_on=date(2026, 11, 12),
        )

        self.assertEqual(refreshed["availability_status"], "out_of_stock")

    def test_unknown_sku_or_missing_price_blocks_refresh(self):
        with self.assertRaisesRegex(ValueError, "không tìm thấy SKU"):
            refresh_product_row(
                {"id": "TAB103", "price_source_product_id": "UNKNOWN"},
                retailer_product(in_stock=True),
                checked_on=date(2026, 11, 12),
            )

        with self.assertRaisesRegex(ValueError, "giá bán hợp lệ"):
            refresh_product_row(
                {"id": "TAB104", "price_source_product_id": "SKU-001"},
                retailer_product(in_stock=True, sale_price=0),
                checked_on=date(2026, 11, 12),
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
