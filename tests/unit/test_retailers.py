"""Contract tests for multi-retailer adapters without network access."""

import json
import unittest

from product_advisor.ingestion.cellphones import extract_cellphones_product
from product_advisor.ingestion.retailers import retailer_for_url, retailer_keys
from product_advisor.ingestion.thegioididong import extract_tgdd_product


def product_html(*, sku: str = "SKU-1", price: int = 9_990_000, brand=None) -> str:
    payload = {
        "@context": "https://schema.org",
        "@type": "Product",
        "name": "Samsung Galaxy Test 8GB 256GB",
        "brand": brand if brand is not None else {"@type": "Brand", "name": "Samsung"},
        "sku": sku,
        "category": "Điện thoại",
        "offers": {
            "@type": "Offer",
            "price": price,
            "availability": "https://schema.org/InStock",
        },
    }
    return f'<script type="application/ld+json">{json.dumps(payload)}</script>'


class RetailerAdapterTests(unittest.TestCase):
    def test_registry_contains_three_approved_retailers(self):
        self.assertEqual(retailer_keys(), ("fpt", "tgdd", "cellphones"))
        self.assertEqual(
            retailer_for_url("https://www.thegioididong.com/dtdd/test").key,
            "tgdd",
        )

    def test_tgdd_json_ld_contract(self):
        product = extract_tgdd_product(
            product_html(),
            "https://www.thegioididong.com/dtdd/dien-thoai-test",
        )
        self.assertEqual(product.retailer_key, "tgdd")
        self.assertEqual(product.category, "smartphone")
        self.assertEqual(product.variants[0].sale_price_vnd, 9_990_000)

    def test_tgdd_brand_list_is_normalized(self):
        product = extract_tgdd_product(
            product_html(brand=["OPPO"]),
            "https://www.thegioididong.com/dtdd/oppo-test",
        )
        self.assertEqual(product.brand, "OPPO")

    def test_brand_casing_is_canonicalized(self):
        product = extract_tgdd_product(
            product_html(brand="Hp"),
            "https://www.thegioididong.com/laptop/hp-test",
        )
        self.assertEqual(product.brand, "HP")

    def test_cellphones_json_ld_contract(self):
        product = extract_cellphones_product(
            product_html(),
            "https://cellphones.com.vn/dien-thoai-test.html",
        )
        self.assertEqual(product.retailer_key, "cellphones")
        self.assertTrue(product.variants[0].in_stock)

    def test_unapproved_domain_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "domain"):
            extract_cellphones_product(product_html(), "https://example.com/test")

    def test_accessory_is_not_misclassified_as_phone(self):
        payload = {
            "@type": "Product",
            "name": "Ốp lưng iPhone 17",
            "sku": "CASE-1",
            "offers": {"price": 100000, "availability": "InStock"},
        }
        html = f'<script type="application/ld+json">{json.dumps(payload)}</script>'
        with self.assertRaisesRegex(ValueError, "phụ kiện"):
            extract_cellphones_product(
                html,
                "https://cellphones.com.vn/op-lung-iphone-17.html",
            )

    def test_used_device_is_not_added_to_new_product_catalog(self):
        payload = {
            "@type": "Product",
            "name": "Samsung Galaxy A52 5G - Cũ xước cấn",
            "sku": "USED-1",
            "offers": {"price": 2390000, "availability": "InStock"},
        }
        html = f'<script type="application/ld+json">{json.dumps(payload)}</script>'
        with self.assertRaisesRegex(ValueError, "catalog"):
            extract_cellphones_product(
                html,
                "https://cellphones.com.vn/samsung-galaxy-a52-5g-cu.html",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
