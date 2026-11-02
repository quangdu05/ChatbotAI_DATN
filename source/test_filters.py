"""Kiểm thử bộ lọc category và giá trước khi thêm LLM."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import chromadb

from source.query import (
    CHROMA_DIR,
    COLLECTION_NAME,
    build_prompt,
    create_gemini_client,
    extract_filter,
    generate_answer,
    make_answer_cache_key,
)


class ExtractFilterTests(unittest.TestCase):
    """Kiểm tra câu hỏi được chuyển thành đúng điều kiện ChromaDB."""

    def test_laptop_below_15_million_is_strict(self):
        self.assertEqual(
            extract_filter("laptop dưới 15 triệu"),
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"price_vnd": {"$lt": 15_000_000}},
                ]
            },
        )

    def test_laptop_at_most_10_million_is_inclusive(self):
        self.assertEqual(
            extract_filter("laptop không quá 10 triệu"),
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"price_vnd": {"$lte": 10_000_000}},
                ]
            },
        )

    def test_phone_above_20_million_is_strict(self):
        self.assertEqual(
            extract_filter("điện thoại trên 20 triệu"),
            {
                "$and": [
                    {"category": {"$eq": "smartphone"}},
                    {"price_vnd": {"$gt": 20_000_000}},
                ]
            },
        )

    def test_phone_at_most_5_million(self):
        self.assertEqual(
            extract_filter("điện thoại tối đa 5 triệu"),
            {
                "$and": [
                    {"category": {"$eq": "smartphone"}},
                    {"price_vnd": {"$lte": 5_000_000}},
                ]
            },
        )

    def test_category_without_price(self):
        self.assertEqual(
            extract_filter("laptop cho sinh viên"),
            {"category": {"$eq": "laptop"}},
        )

    def test_unaccented_question(self):
        self.assertEqual(
            extract_filter("dien thoai tren 20 trieu"),
            {
                "$and": [
                    {"category": {"$eq": "smartphone"}},
                    {"price_vnd": {"$gt": 20_000_000}},
                ]
            },
        )

    def test_at_least_20_million_uses_gte(self):
        self.assertEqual(
            extract_filter("điện thoại ít nhất 20 triệu"),
            {
                "$and": [
                    {"category": {"$eq": "smartphone"}},
                    {"price_vnd": {"$gte": 20_000_000}},
                ]
            },
        )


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

    def test_laptops_below_15_million_respect_filter(self):
        metadata = self.get_metadata("laptop dưới 15 triệu")
        self.assertTrue(metadata)
        self.assertTrue(
            all(
                item["category"] == "laptop"
                and item["price_vnd"] < 15_000_000
                for item in metadata
            )
        )

    def test_laptops_at_most_10_million_include_boundary(self):
        metadata = self.get_metadata("laptop không quá 10 triệu")
        self.assertTrue(all(item["price_vnd"] <= 10_000_000 for item in metadata))
        self.assertIn(10_000_000, [item["price_vnd"] for item in metadata])

    def test_phones_above_20_million_are_expected_products(self):
        metadata = self.get_metadata("điện thoại trên 20 triệu")
        self.assertEqual(
            {item["model"] for item in metadata},
            {"iPhone 16", "iPhone 15 Pro"},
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

    def test_no_phone_above_30_million(self):
        self.assertEqual(self.get_metadata("smartphone trên 30 triệu"), [])

    def test_laptop_category_never_returns_phone(self):
        metadata = self.get_metadata("laptop cho sinh viên")
        self.assertTrue(metadata)
        self.assertTrue(all(item["category"] == "laptop" for item in metadata))


class GeminiRagTests(unittest.TestCase):
    """Kiểm tra phần tạo prompt và gọi Gemini mà không gửi request thật."""

    def setUp(self):
        self.products = [
            {
                "document": "Acer Aspire 3 có RAM 8GB và SSD 512GB.",
                "metadata": {
                    "brand": "Acer",
                    "model": "Aspire 3",
                    "category": "laptop",
                    "price_vnd": 9_500_000,
                    "source": "duong-dan-khong-gui-cho-llm.csv",
                },
            }
        ]

    def test_prompt_contains_question_and_retrieved_product(self):
        prompt_text = build_prompt("laptop cho sinh viên", self.products)

        self.assertIn("laptop cho sinh viên", prompt_text)
        self.assertIn("Acer Aspire 3 có RAM 8GB", prompt_text)
        self.assertIn("9500000", prompt_text)
        self.assertNotIn("duong-dan-khong-gui-cho-llm.csv", prompt_text)

    def test_generate_answer_calls_configured_model(self):
        client = MagicMock()
        client.interactions.create.return_value = SimpleNamespace(
            output_text="Acer Aspire 3 phù hợp với sinh viên."
        )

        answer = generate_answer(
            client,
            "laptop cho sinh viên",
            self.products,
            model_name="gemini-test-model",
        )

        self.assertEqual(answer, "Acer Aspire 3 phù hợp với sinh viên.")
        client.interactions.create.assert_called_once()
        self.assertEqual(
            client.interactions.create.call_args.kwargs["model"],
            "gemini-test-model",
        )
        self.assertEqual(
            client.interactions.create.call_args.kwargs["generation_config"],
            {"thinking_level": "low"},
        )

    def test_no_products_does_not_call_gemini(self):
        client = MagicMock()

        answer = generate_answer(client, "smartphone trên 30 triệu", [])

        self.assertEqual(
            answer,
            "Không tìm thấy sản phẩm phù hợp với điều kiện của bạn.",
        )
        client.interactions.create.assert_not_called()

    def test_missing_api_key_has_clear_error(self):
        with patch.dict("os.environ", {"GEMINI_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                create_gemini_client()

    def test_gemini_api_error_is_exposed_to_caller(self):
        client = MagicMock()
        client.interactions.create.side_effect = ConnectionError(
            "Không thể kết nối API"
        )

        with self.assertRaisesRegex(ConnectionError, "Không thể kết nối API"):
            generate_answer(client, "laptop cho sinh viên", self.products)

    def test_same_question_and_products_have_same_cache_key(self):
        first_key = make_answer_cache_key(" Laptop cho sinh viên ", self.products)
        second_key = make_answer_cache_key("laptop cho sinh viên", self.products)

        self.assertEqual(first_key, second_key)


if __name__ == "__main__":
    unittest.main(verbosity=2)
