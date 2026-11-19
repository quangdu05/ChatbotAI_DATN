"""Tests for structured retailer extraction without network requests."""

import json
import unittest

from product_advisor.ingestion.fpt_shop import extract_fpt_product


def flight_html(initial_state: dict) -> str:
    payload = json.dumps(["$", "component", None, {"initialState": initial_state}])
    wrapper = json.dumps([1, f"f:{payload}"])
    return f"<html><script>self.__next_f.push({wrapper})</script></html>"


def sample_state() -> dict:
    return {
        "productDetail": {
            "upc": {
                "name": "Galaxy Test",
                "displayName": "Samsung Galaxy Test",
                "seo": {"canonical": "https://fptshop.com.vn/dien-thoai/test"},
            },
            "categories": [],
            "discontinued": False,
        },
        "productAdvanceInfo": {
            "sku": "001",
            "price": 12_000_000,
            "finalPrice": 10_000_000,
            "industry": {"name": "Điện thoại"},
            "brand": {"name": "Samsung"},
        },
        "variants": {
            "skuSlugs": [
                {
                    "sku": "001",
                    "skuDisplayName": "Samsung Galaxy Test 8GB 256GB",
                    "slug": "dien-thoai/test?sku=001",
                    "inventory": 1,
                    "attributes": [
                        {
                            "label": "Dung lượng",
                            "key": {"displayValue": "256 GB"},
                        }
                    ],
                }
            ]
        },
    }


class RetailerCollectorTests(unittest.TestCase):
    def test_extracts_product_price_category_and_variant(self):
        product = extract_fpt_product(
            flight_html(sample_state()),
            "https://fptshop.com.vn/dien-thoai/test",
        )

        self.assertEqual(product.name, "Samsung Galaxy Test")
        self.assertEqual(product.brand, "Samsung")
        self.assertEqual(product.category, "smartphone")
        self.assertEqual(product.list_price_vnd, 12_000_000)
        self.assertEqual(product.sale_price_vnd, 10_000_000)
        self.assertEqual(product.variants[0].attributes, (("Dung lượng", "256 GB"),))

    def test_rejects_unapproved_domain(self):
        with self.assertRaisesRegex(ValueError, "domain"):
            extract_fpt_product(
                flight_html(sample_state()),
                "https://untrusted.example/product",
            )

    def test_rejects_unknown_category(self):
        state = sample_state()
        state["productAdvanceInfo"]["industry"]["name"] = "Tivi"

        with self.assertRaisesRegex(ValueError, "Category"):
            extract_fpt_product(
                flight_html(state),
                "https://fptshop.com.vn/tivi/test",
            )

    def test_maps_retailer_computer_industry_to_laptop(self):
        state = sample_state()
        state["productAdvanceInfo"]["industry"]["name"] = "Máy tính"

        product = extract_fpt_product(
            flight_html(state),
            "https://fptshop.com.vn/may-tinh-xach-tay/test",
        )

        self.assertEqual(product.category, "laptop")

    def test_rejects_page_without_structured_state(self):
        with self.assertRaisesRegex(ValueError, "product state"):
            extract_fpt_product(
                "<html><body>Không có dữ liệu cấu trúc</body></html>",
                "https://fptshop.com.vn/dien-thoai/test",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
