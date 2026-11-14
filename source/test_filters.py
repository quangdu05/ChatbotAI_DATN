"""Kiểm thử bộ lọc category và giá trước khi thêm LLM."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import chromadb

from source.evaluate_rag import evaluate_semantic_retrieval, load_questions
from source.query import (
    CHROMA_DIR,
    COLLECTION_NAME,
    build_prompt,
    create_gemini_client,
    expand_retrieval_query,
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

    def test_price_range_with_shared_unit_is_inclusive(self):
        self.assertEqual(
            extract_filter("laptop từ 10 đến 15 triệu"),
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"price_vnd": {"$gte": 10_000_000}},
                    {"price_vnd": {"$lte": 15_000_000}},
                ]
            },
        )

    def test_price_range_with_unit_on_both_bounds(self):
        self.assertEqual(
            extract_filter("laptop từ 10 triệu đến 15 triệu"),
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"price_vnd": {"$gte": 10_000_000}},
                    {"price_vnd": {"$lte": 15_000_000}},
                ]
            },
        )

    def test_unaccented_price_range(self):
        self.assertEqual(
            extract_filter("dien thoai tu 5 den 10 trieu"),
            {
                "$and": [
                    {"category": {"$eq": "smartphone"}},
                    {"price_vnd": {"$gte": 5_000_000}},
                    {"price_vnd": {"$lte": 10_000_000}},
                ]
            },
        )

    def test_brand_is_case_insensitive(self):
        self.assertEqual(
            extract_filter("laptop asus"),
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"brand": {"$eq": "ASUS"}},
                ]
            },
        )

    def test_new_honor_brand_matches_canonical_metadata(self):
        self.assertEqual(
            extract_filter("điện thoại honor"),
            {
                "$and": [
                    {"category": {"$eq": "smartphone"}},
                    {"brand": {"$eq": "HONOR"}},
                ]
            },
        )

    def test_new_redmagic_brand_matches_canonical_metadata(self):
        self.assertEqual(
            extract_filter("redmagic chơi game"),
            {"brand": {"$eq": "REDMAGIC"}},
        )

    def test_brand_category_and_range_are_combined(self):
        self.assertEqual(
            extract_filter("laptop Dell từ 18 đến 25 triệu"),
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"brand": {"$eq": "Dell"}},
                    {"price_vnd": {"$gte": 18_000_000}},
                    {"price_vnd": {"$lte": 25_000_000}},
                ]
            },
        )

    def test_single_from_price_still_uses_gte(self):
        self.assertEqual(
            extract_filter("laptop từ 15 triệu"),
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"price_vnd": {"$gte": 15_000_000}},
                ]
            },
        )

    def test_ram_keyword_before_value(self):
        self.assertEqual(
            extract_filter("laptop RAM 16GB"),
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"ram_gb": {"$eq": 16}},
                ]
            },
        )

    def test_ram_keyword_after_value(self):
        self.assertEqual(
            extract_filter("điện thoại 8GB RAM"),
            {
                "$and": [
                    {"category": {"$eq": "smartphone"}},
                    {"ram_gb": {"$eq": 8}},
                ]
            },
        )

    def test_storage_keyword_before_value(self):
        self.assertEqual(
            extract_filter("điện thoại bộ nhớ 256GB"),
            {
                "$and": [
                    {"category": {"$eq": "smartphone"}},
                    {"storage_gb": {"$eq": 256}},
                ]
            },
        )

    def test_storage_keyword_after_value(self):
        self.assertEqual(
            extract_filter("laptop 512GB SSD"),
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"storage_gb": {"$eq": 512}},
                ]
            },
        )

    def test_one_tb_storage_is_converted_to_1024_gb(self):
        self.assertEqual(
            extract_filter("laptop SSD 1TB"),
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"storage_gb": {"$eq": 1024}},
                ]
            },
        )

    def test_all_supported_filters_are_combined(self):
        self.assertEqual(
            extract_filter(
                "laptop ASUS từ 20 đến 30 triệu RAM 16GB SSD 512GB"
            ),
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"brand": {"$eq": "ASUS"}},
                    {"price_vnd": {"$gte": 20_000_000}},
                    {"price_vnd": {"$lte": 30_000_000}},
                    {"ram_gb": {"$eq": 16}},
                    {"storage_gb": {"$eq": 512}},
                ]
            },
        )

    def test_battery_and_camera_numbers_are_not_ram_or_storage(self):
        self.assertEqual(
            extract_filter("điện thoại pin 5000mAh camera 50MP"),
            {"category": {"$eq": "smartphone"}},
        )

    def test_gb_without_keyword_is_not_guessed(self):
        self.assertEqual(
            extract_filter("laptop 16GB"),
            {"category": {"$eq": "laptop"}},
        )


class RetrievalQueryExpansionTests(unittest.TestCase):
    """Kiểm tra chỉ intent về pin được bổ sung từ khóa tiếng Anh."""

    def test_vietnamese_battery_question_is_expanded(self):
        self.assertEqual(
            expand_retrieval_query("điện thoại pin lâu cho sinh viên"),
            (
                "điện thoại pin lâu cho sinh viên. "
                "long battery life large battery battery capacity"
            ),
        )

    def test_english_battery_question_is_expanded(self):
        self.assertEqual(
            expand_retrieval_query("smartphone with good battery"),
            (
                "smartphone with good battery. "
                "long battery life large battery battery capacity"
            ),
        )

    def test_question_without_battery_intent_is_unchanged(self):
        question = "điện thoại chụp ảnh đẹp"
        self.assertEqual(expand_retrieval_query(question), question)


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

    def test_dell_laptops_in_price_range_are_expected_products(self):
        metadata = self.get_metadata("laptop Dell từ 18 đến 25 triệu")

        self.assertEqual({item["id"] for item in metadata}, {"LAP005", "LAP019"})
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
            {"PHN002", "PHN003", "PHN004"},
        )
        self.assertIn(10_000_000, [item["price_vnd"] for item in metadata])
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

        self.assertEqual({item["id"] for item in metadata}, {"LAP021", "LAP023"})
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

        self.assertEqual({item["id"] for item in metadata}, {"PHN004", "PHN025"})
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

        self.assertEqual({item["id"] for item in metadata}, {"LAP009", "LAP014"})


class SemanticRetrievalEvaluationTests(unittest.TestCase):
    """Kiểm tra cách chấm top 3 mà không gọi embedding hoặc Gemini."""

    @staticmethod
    def products(*product_ids: str) -> list[dict]:
        return [
            {"document": "", "metadata": {"id": product_id}}
            for product_id in product_ids
        ]

    def test_two_relevant_products_out_of_three_pass(self):
        relevant_count, status = evaluate_semantic_retrieval(
            self.products("PHN012", "PHN013", "PHN023"),
            frozenset({"PHN012", "PHN013", "PHN018"}),
        )

        self.assertEqual(relevant_count, 2)
        self.assertTrue(status)

    def test_one_relevant_product_out_of_three_fails(self):
        relevant_count, status = evaluate_semantic_retrieval(
            self.products("PHN012", "PHN023", "PHN024"),
            frozenset({"PHN012", "PHN013", "PHN018"}),
        )

        self.assertEqual(relevant_count, 1)
        self.assertFalse(status)

    def test_question_without_expected_ids_skips_semantic_score(self):
        relevant_count, status = evaluate_semantic_retrieval(
            self.products("LAP001", "LAP002", "LAP003"),
            frozenset(),
        )

        self.assertEqual(relevant_count, 0)
        self.assertIsNone(status)

    def test_markdown_contains_30_questions_and_6_semantic_cases(self):
        questions = load_questions()
        semantic_cases = [case for case in questions if case[3]]

        self.assertEqual(len(questions), 30)
        self.assertEqual(len(semantic_cases), 6)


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

    def test_prompt_requires_evaluation_of_every_retrieved_product(self):
        prompt_text = build_prompt("laptop dành cho dân văn phòng", self.products)

        self.assertIn("không được bỏ qua sản phẩm nào", prompt_text)
        self.assertIn('ghi rõ "Phù hợp" hoặc "Không ưu tiên"', prompt_text)
        self.assertIn("phải cảnh báo ngắn gọn lý do", prompt_text)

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
