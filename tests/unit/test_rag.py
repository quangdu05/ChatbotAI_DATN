"""Unit tests cho filter, rerank, evaluation và LLM mock."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from product_advisor.chat.service import make_answer_cache_key
from product_advisor.llm.deepseek import create_deepseek_client, generate_answer
from product_advisor.llm.prompts import build_prompt
from product_advisor.rag.evaluation import evaluate_semantic_retrieval, load_questions
from product_advisor.rag.filters import extract_filter, expand_retrieval_query
from product_advisor.rag.retrieval import rerank_products, retrieve_products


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

    def test_bare_price_is_treated_as_target_budget(self):
        self.assertEqual(
            extract_filter("laptop nào 30 triệu"),
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"price_vnd": {"$gte": 27_000_000}},
                    {"price_vnd": {"$lte": 33_000_000}},
                ]
            },
        )

    def test_unaccented_bare_price_is_treated_as_target_budget(self):
        self.assertEqual(
            extract_filter("laptop tam 30 trieu"),
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"price_vnd": {"$gte": 27_000_000}},
                    {"price_vnd": {"$lte": 33_000_000}},
                ]
            },
        )

    def test_tablet_with_price_is_recognized(self):
        self.assertEqual(
            extract_filter("tablet dưới 20 triệu"),
            {
                "$and": [
                    {"category": {"$eq": "tablet"}},
                    {"price_vnd": {"$lt": 20_000_000}},
                ]
            },
        )

    def test_unaccented_tablet_category_is_recognized(self):
        self.assertEqual(
            extract_filter("may tinh bang Samsung"),
            {
                "$and": [
                    {"category": {"$eq": "tablet"}},
                    {"brand": {"$eq": "Samsung"}},
                ]
            },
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

    def test_battery_mah_is_not_treated_as_bare_price(self):
        self.assertEqual(
            extract_filter("điện thoại pin 5000mAh"),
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

class RetrievalRerankingTests(unittest.TestCase):
    """Kiểm tra rerank cục bộ, không tải embedding hay gọi DeepSeek."""

    @staticmethod
    def product(product_id, recommended_for, **metadata):
        return {
            "document": (
                f"Sản phẩm. Phù hợp cho: {recommended_for}. Mô tả: dữ liệu kiểm thử."
            ),
            "metadata": {"id": product_id, **metadata},
        }

    def test_gaming_promotes_only_explicit_positive_recommendation(self):
        negative = self.product("NEGATIVE", "Nhu cầu cơ bản", battery_mah=9000)
        negative["document"] += " Lời khuyên mua: không nên chọn nếu chơi game nặng."
        positive = self.product("POSITIVE", "Chơi game và đa nhiệm", battery_mah=5000)

        results = rerank_products("điện thoại chơi game", [negative, positive], 2)

        self.assertEqual(
            [item["metadata"]["id"] for item in results],
            ["POSITIVE", "NEGATIVE"],
        )

    def test_battery_prefers_verified_runtime_then_capacity(self):
        results = rerank_products(
            "điện thoại pin lâu",
            [
                self.product("CAPACITY", "Nhu cầu pin lớn", battery_mah=9000),
                self.product(
                    "RUNTIME", "Nhu cầu pin lớn", battery_mah=7000, battery_min_h=12
                ),
                self.product("UNKNOWN", "Nhu cầu cơ bản", battery_mah=0, battery_min_h=0),
            ],
            3,
        )

        self.assertEqual(
            [item["metadata"]["id"] for item in results],
            ["RUNTIME", "CAPACITY", "UNKNOWN"],
        )

    def test_unsupported_intent_keeps_vector_order(self):
        products = [
            self.product("FIRST", "Nhu cầu cơ bản", battery_mah=5000),
            self.product("SECOND", "Chơi game", battery_mah=9000),
        ]

        self.assertEqual(rerank_products("điện thoại đẹp", products, 2), products)

    def test_retrieve_overfetches_without_changing_hard_filter(self):
        class FakeEmbeddingModel:
            def __init__(self):
                self.calls = []

            def encode(self, values, normalize_embeddings):
                self.calls.append((values, normalize_embeddings))
                return SimpleNamespace(tolist=lambda: [[0.1, 0.2]])

        class FakeCollection:
            def __init__(self):
                self.query_args = None

            def query(self, **kwargs):
                self.query_args = kwargs
                return {
                    "documents": [[
                        "Sản phẩm. Phù hợp cho: Nhu cầu cơ bản. Mô tả: x.",
                        "Sản phẩm. Phù hợp cho: Chơi game. Mô tả: x.",
                    ]],
                    "metadatas": [[{"id": "FIRST"}, {"id": "SECOND"}]],
                }

        collection = FakeCollection()
        embedding_model = FakeEmbeddingModel()
        where = {"category": {"$eq": "smartphone"}}

        products = retrieve_products(
            collection,
            embedding_model,
            "điện thoại chơi game",
            where=where,
            max_results=1,
        )

        self.assertGreater(collection.query_args["n_results"], 1)
        self.assertEqual(collection.query_args["where"], where)
        self.assertEqual(collection.query_args["include"], ["documents", "metadatas"])
        self.assertEqual(products[0]["metadata"]["id"], "SECOND")

class SemanticRetrievalEvaluationTests(unittest.TestCase):
    """Kiểm tra cách chấm top 3 mà không gọi embedding hoặc DeepSeek."""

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

class DeepSeekRagTests(unittest.TestCase):
    """Kiểm tra phần tạo prompt và gọi DeepSeek mà không gửi request thật."""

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
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="Acer Aspire 3 phù hợp với sinh viên."
            ))]
        )

        answer = generate_answer(
            client,
            "laptop cho sinh viên",
            self.products,
            model_name="deepseek-test-model",
        )

        self.assertEqual(answer, "Acer Aspire 3 phù hợp với sinh viên.")
        client.chat.completions.create.assert_called_once()
        self.assertEqual(
            client.chat.completions.create.call_args.kwargs["model"],
            "deepseek-test-model",
        )
        self.assertEqual(
            client.chat.completions.create.call_args.kwargs["extra_body"],
            {"thinking": {"type": "disabled"}},
        )

    def test_no_products_does_not_call_deepseek(self):
        client = MagicMock()

        answer = generate_answer(client, "smartphone trên 30 triệu", [])

        self.assertEqual(
            answer,
            "Không tìm thấy sản phẩm phù hợp với điều kiện của bạn.",
        )
        client.chat.completions.create.assert_not_called()

    def test_missing_api_key_has_clear_error(self):
        with patch.dict("os.environ", {"DEEPSEEK_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "DEEPSEEK_API_KEY"):
                create_deepseek_client()

    def test_deepseek_api_error_is_exposed_to_caller(self):
        client = MagicMock()
        client.chat.completions.create.side_effect = ConnectionError(
            "Không thể kết nối API"
        )

        with self.assertRaisesRegex(ConnectionError, "Không thể kết nối API"):
            generate_answer(client, "laptop cho sinh viên", self.products)

    def test_same_question_and_products_have_same_cache_key(self):
        first_key = make_answer_cache_key(" Laptop cho sinh viên ", self.products)
        second_key = make_answer_cache_key("laptop cho sinh viên", self.products)

        self.assertEqual(first_key, second_key)


class EnvSamplingConfigTests(unittest.TestCase):
    """Kiểm tra đọc biến .env cho temperature, top_p, top_k, max_tokens và RAG top-k."""

    def test_config_helpers_parse_and_clamp_env_values(self):
        from product_advisor.config import (
            knowledge_max_distance,
            knowledge_top_k,
            llm_max_tokens,
            llm_temperature,
            llm_top_k,
            llm_top_p,
            rag_top_k,
        )

        with patch.dict(
            "os.environ",
            {
                "LLM_TEMPERATURE": "0.35",
                "LLM_TOP_P": "0.88",
                "LLM_TOP_K": "40",
                "LLM_MAX_TOKENS": "1024",
                "RAG_TOP_K": "5",
                "KNOWLEDGE_TOP_K": "6",
                "KNOWLEDGE_MAX_DISTANCE": "0.4",
            },
            clear=False,
        ):
            self.assertAlmostEqual(llm_temperature(), 0.35)
            self.assertAlmostEqual(llm_top_p(), 0.88)
            self.assertEqual(llm_top_k(), 40)
            self.assertEqual(llm_max_tokens(), 1024)
            self.assertEqual(rag_top_k(), 5)
            self.assertEqual(knowledge_top_k(), 6)
            self.assertAlmostEqual(knowledge_max_distance(), 0.4)

    def test_create_chat_model_passes_env_sampling_parameters(self):
        from product_advisor.llm.deepseek import create_chat_model

        with (
            patch.dict(
                "os.environ",
                {
                    "DEEPSEEK_API_KEY": "test-key",
                    "DEEPSEEK_BASE_URL": "https://integrate.api.nvidia.com/v1",
                    "DEEPSEEK_MODEL": "test-model",
                    "LLM_TEMPERATURE": "0.15",
                    "LLM_TOP_P": "0.85",
                    "LLM_TOP_K": "32",
                    "LLM_MAX_TOKENS": "900",
                    "LLM_DISABLE_THINKING": "false",
                },
                clear=False,
            ),
            patch("product_advisor.llm.deepseek.ChatOpenAI") as mock_chat,
        ):
            create_chat_model()
            kwargs = mock_chat.call_args.kwargs
            self.assertAlmostEqual(kwargs["temperature"], 0.15)
            self.assertAlmostEqual(kwargs["top_p"], 0.85)
            self.assertEqual(kwargs["max_tokens"], 900)
            self.assertEqual(kwargs["extra_body"], {"top_k": 32})

    def test_create_chat_model_selects_disable_thinking_payload_by_provider(self):
        from product_advisor.llm.deepseek import create_chat_model

        cases = [
            (
                "https://api.deepseek.com",
                {"thinking": {"type": "disabled"}},
            ),
            (
                "https://integrate.api.nvidia.com/v1",
                {"chat_template_kwargs": {"enable_thinking": False}},
            ),
            (
                "https://openrouter.ai/api/v1",
                {"reasoning": {"enabled": False}},
            ),
            (
                "https://custom-endpoint.example.com/v1",
                None,
            ),
        ]
        for base_url, expected_extra in cases:
            with (
                patch.dict(
                    "os.environ",
                    {
                        "DEEPSEEK_API_KEY": "test-key",
                        "DEEPSEEK_BASE_URL": base_url,
                        "LLM_DISABLE_THINKING": "true",
                        "LLM_TOP_K": "",
                    },
                    clear=False,
                ),
                patch("product_advisor.llm.deepseek.ChatOpenAI") as mock_chat,
            ):
                create_chat_model()
                kwargs = mock_chat.call_args.kwargs
                self.assertEqual(kwargs.get("extra_body"), expected_extra, msg=base_url)

    def test_create_chat_model_omits_disable_thinking_when_false(self):
        from product_advisor.llm.deepseek import create_chat_model

        with (
            patch.dict(
                "os.environ",
                {
                    "DEEPSEEK_API_KEY": "test-key",
                    "DEEPSEEK_BASE_URL": "https://integrate.api.nvidia.com/v1",
                    "LLM_DISABLE_THINKING": "false",
                    "LLM_TOP_K": "",
                },
                clear=False,
            ),
            patch("product_advisor.llm.deepseek.ChatOpenAI") as mock_chat,
        ):
            create_chat_model()
            kwargs = mock_chat.call_args.kwargs
            self.assertNotIn("extra_body", kwargs)

if __name__ == "__main__":
    unittest.main(verbosity=2)

