"""Integration tests cho hard filter trên ChromaDB thật."""

import unittest

import chromadb

from product_advisor.config import CHROMA_DIR, COLLECTION_NAME
from product_advisor.rag.filters import extract_filter


class ChromaFilterTests(unittest.TestCase):
    """Kiểm tra điều kiện filter trên dữ liệu thật đã index."""

    @classmethod
    def setUpClass(cls):
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        cls.collection = client.get_collection(name=COLLECTION_NAME)

    def get_metadata(self, question: str) -> list[dict]:
        result = self.collection.get(
            where=extract_filter(question),
            include=["metadatas"],
        )
        return result["metadatas"]

    def test_no_laptops_below_14_million_in_current_index(self):
        metadata = self.get_metadata("laptop dưới 14 triệu")
        self.assertEqual(metadata, [])

    def test_no_laptops_at_most_10_million_in_current_index(self):
        metadata = self.get_metadata("laptop không quá 10 triệu")
        self.assertEqual(metadata, [])

    def test_bare_30_million_budget_excludes_distant_prices(self):
        metadata = self.get_metadata("laptop nào 30 triệu")
        self.assertTrue(metadata)
        self.assertTrue(
            all(
                item["category"] == "laptop"
                and 27_000_000 <= item["price_vnd"] <= 33_000_000
                for item in metadata
            )
        )

    def test_phones_above_20_million_are_expected_products(self):
        metadata = self.get_metadata("điện thoại trên 20 triệu")
        self.assertEqual(
            {item["id"] for item in metadata},
            {"PHN027", "PHN029", "PHN034", "PHN035", "PHN036", "PHN046", "PHN048", "PHN071", "PHN072"},
        )
        self.assertTrue(all(item["price_vnd"] > 20_000_000 for item in metadata))

    def test_phones_at_most_5_million_respect_filter(self):
        metadata = self.get_metadata("điện thoại tối đa 5 triệu")
        self.assertTrue(metadata)
        self.assertTrue(
            all(
                item["category"] == "smartphone"
                and item["price_vnd"] <= 5_000_000
                for item in metadata
            )
        )

    def test_phones_above_30_million_are_currently_available(self):
        metadata = self.get_metadata("smartphone trên 30 triệu")
        self.assertEqual(
            {item["id"] for item in metadata},
            {"PHN029", "PHN035", "PHN036"},
        )
        self.assertTrue(all(item["price_vnd"] > 30_000_000 for item in metadata))

    def test_laptop_category_never_returns_phone(self):
        metadata = self.get_metadata("laptop cho sinh viên")
        self.assertTrue(metadata)
        self.assertTrue(all(item["category"] == "laptop" for item in metadata))

    def test_dell_laptops_in_price_range_are_expected_products(self):
        metadata = self.get_metadata("laptop Dell từ 18 đến 25 triệu")

        self.assertEqual({item["id"] for item in metadata}, {"LAP036"})
        self.assertTrue(
            all(
                item["category"] == "laptop"
                and item["brand"] == "Dell"
                and 18_000_000 <= item["price_vnd"] <= 25_000_000
                for item in metadata
            )
        )

    def test_samsung_phones_in_price_range_include_upper_boundary(self):
        metadata = self.get_metadata(
            "điện thoại Samsung từ 5 đến 10 triệu"
        )

        self.assertEqual(
            {item["id"] for item in metadata},
            {"PHN028"},
        )
        self.assertTrue(
            all(
                item["category"] == "smartphone"
                and item["brand"] == "Samsung"
                and 5_000_000 <= item["price_vnd"] <= 10_000_000
                for item in metadata
            )
        )

    def test_asus_brand_filter_never_returns_another_brand(self):
        metadata = self.get_metadata("laptop ASUS")

        self.assertTrue(metadata)
        self.assertTrue(
            all(
                item["category"] == "laptop" and item["brand"] == "ASUS"
                for item in metadata
            )
        )

    def test_laptops_with_16gb_ram_and_1tb_storage_are_expected(self):
        metadata = self.get_metadata("laptop RAM 16GB SSD 1TB")

        self.assertEqual({item["id"] for item in metadata}, {"LAP038", "LAP048"})
        self.assertTrue(
            all(
                item["category"] == "laptop"
                and item["ram_gb"] == 16
                and item["storage_gb"] == 1024
                for item in metadata
            )
        )

    def test_samsung_phones_with_exact_ram_and_storage_are_expected(self):
        metadata = self.get_metadata(
            "điện thoại Samsung RAM 8GB bộ nhớ 256GB"
        )

        self.assertEqual({item["id"] for item in metadata}, set())
        self.assertTrue(
            all(
                item["category"] == "smartphone"
                and item["brand"] == "Samsung"
                and item["ram_gb"] == 8
                and item["storage_gb"] == 256
                for item in metadata
            )
        )

    def test_combined_asus_filters_return_expected_laptops(self):
        metadata = self.get_metadata(
            "laptop ASUS từ 20 đến 30 triệu RAM 16GB SSD 512GB"
        )

        self.assertEqual({item["id"] for item in metadata}, {"LAP032"})

    def test_samsung_tablets_below_20_million_are_current_products(self):
        metadata = self.get_metadata("tablet Samsung dưới 20 triệu")

        self.assertEqual(
            {item["id"] for item in metadata},
            {"TAB001", "TAB004", "TAB005", "TAB019"},
        )
        self.assertTrue(
            all(
                item["category"] == "tablet"
                and item["brand"] == "Samsung"
                and item["price_vnd"] < 20_000_000
                for item in metadata
            )
        )

    def test_tablets_with_12gb_ram_and_256gb_storage_are_current_products(self):
        metadata = self.get_metadata("tablet RAM 12GB bộ nhớ 256GB")

        self.assertEqual(
            {item["id"] for item in metadata},
            {"TAB002", "TAB003", "TAB007", "TAB008", "TAB016", "TAB017", "TAB019"},
        )
        self.assertTrue(
            all(
                item["category"] == "tablet"
                and item["ram_gb"] == 12
                and item["storage_gb"] == 256
                for item in metadata
            )
        )

if __name__ == "__main__":
    unittest.main(verbosity=2)

