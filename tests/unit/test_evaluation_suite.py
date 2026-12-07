"""Unit tests offline cho hệ thống đánh giá Retrieval Ablation, Knowledge & E2E."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from product_advisor.chat.evaluation import (
    E2E_BENCHMARK_SCENARIOS,
    build_consolidated_report,
    check_constraint_adherence,
    check_hallucination,
    check_price_grounding,
    check_source_citation,
    extract_prices_vnd,
    resolve_provider_settings,
    run_e2e_evaluation,
)
from product_advisor.chat.graph import AdvisorChatRunner
from product_advisor.chat.session_store import ChatSessionStore
from product_advisor.rag.evaluation import compute_ir_metrics, compute_latency_stats


class _FakeE2EChatModel(BaseChatModel):
    """Fake ChatModel trả câu trả lời grounded hoặc JSON hợp lệ cho unit test."""

    @property
    def _llm_type(self) -> str:
        return "fake-e2e"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        text = "\n".join(str(getattr(m, "content", "")) for m in messages)
        if "CÂU HỎI HIỆN TẠI" in text:
            if "nhẹ hơn" in text or "máy trên" in text:
                payload = {"mode": "follow_up_products", "standalone_query": "Trong mấy máy trên máy nào nhẹ hơn?"}
            elif "máy tính bảng" in text or "Đổi sang" in text:
                payload = {"mode": "retrieve_new", "standalone_query": "máy tính bảng dưới 15 triệu"}
            elif "Máy nào nhẹ nhất" in text:
                payload = {"mode": "retrieve_new", "standalone_query": "laptop nhẹ nhất dưới 10 triệu"}
            else:
                payload = {"mode": "retrieve_new", "standalone_query": "truy vấn"}
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=json.dumps(payload, ensure_ascii=False)))])

        if "truy xuất dữ liệu trả về 0 sản phẩm" in text:
            reply = "Hiện không có laptop dưới 10 triệu phù hợp trong cửa hàng. Bạn có muốn tìm ở mức giá khác không?"
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

        if "TÀI LIỆU TRI THỨC TƯ VẤN" in text:
            reply = (
                "Với nhu cầu này bạn nên chọn RAM 16GB và màn hình sáng rõ.\n"
                "Nguồn: Tiêu chí chọn laptop cho sinh viên Marketing và Kinh tế."
            )
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

        reply = "Đề xuất ASUS Zenbook 14 với giá 22.990.000 VND tại FPT Shop."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])


class _FakeRetriever:
    """Fake ProductCatalogRetriever không dùng ChromaDB thật."""

    def __init__(self) -> None:
        self.last_where: dict | None = None
        self._catalog = [
            {
                "document": "Laptop ASUS Zenbook 14 mỏng nhẹ pin lâu.",
                "metadata": {
                    "id": "LAP001",
                    "model": "ASUS Zenbook 14",
                    "brand": "ASUS",
                    "category": "laptop",
                    "price_vnd": 22_990_000,
                    "price_display_vnd": "22.990.000",
                    "price_source_name": "FPT Shop",
                    "ram_gb": 16,
                    "storage_gb": 512,
                    "weight_kg": 1.2,
                },
            },
            {
                "document": "Tablet Samsung Galaxy Tab A9 giá tốt.",
                "metadata": {
                    "id": "TAB001",
                    "model": "Samsung Galaxy Tab A9",
                    "brand": "Samsung",
                    "category": "tablet",
                    "price_vnd": 4_990_000,
                    "price_display_vnd": "4.990.000",
                    "price_source_name": "Thế Giới Di Động",
                    "ram_gb": 8,
                    "storage_gb": 128,
                },
            },
        ]

    def retrieve_with_plan(self, query, *, where=None, **kwargs):
        self.last_where = where
        q_low = query.casefold()
        if "10 triệu" in q_low and "dưới" in q_low and "laptop" in q_low:
            return []
        if "máy tính bảng" in q_low or "tablet" in q_low:
            return [self._catalog[1]]
        return [self._catalog[0]]

    def retrieve_for_comparison(self, targets, **kwargs):
        self.last_where = {"category": {"$eq": "laptop"}}
        return [self._catalog[0]]

    def invoke(self, query):
        return []


class _FakeKnowledgeRetriever:
    def retrieve(self, query, **kwargs):
        return [
            {
                "document": "[Tiêu chí chọn laptop cho sinh viên Marketing và Kinh tế]\nRAM 16GB.",
                "metadata": {
                    "title": "Tiêu chí chọn laptop cho sinh viên Marketing và Kinh tế",
                    "slug": "laptop-sinh-vien-marketing-kinh-te",
                    "topic": "laptop",
                },
                "distance": 0.18,
            }
        ]


class EvaluationMetricsTests(unittest.TestCase):
    def test_ir_metrics_compute_precision_recall_mrr_and_hit(self):
        expected = frozenset({"A", "B", "C", "D"})
        metrics = compute_ir_metrics(["X", "B", "A", "C"], expected, k=3)
        self.assertAlmostEqual(metrics["precision_at_k"], 2 / 3)
        self.assertAlmostEqual(metrics["recall_at_k"], 2 / 4)
        self.assertAlmostEqual(metrics["mrr_at_k"], 0.5)
        self.assertEqual(metrics["hit_at_k"], 1.0)

    def test_latency_stats_computes_mean_p50_p95(self):
        stats = compute_latency_stats([10.0, 20.0, 30.0, 40.0, 100.0])
        self.assertEqual(stats["count"], 5)
        self.assertAlmostEqual(stats["mean_ms"], 40.0)
        self.assertAlmostEqual(stats["p50_ms"], 30.0)
        self.assertGreater(stats["p95_ms"], 80.0)

    def test_price_extraction_grounding_citation_and_hallucination(self):
        prices = extract_prices_vnd("Giá tại FPT Shop là 14.990.000 VND (tầm 15 triệu) và pin 5000mAh.")
        self.assertEqual(prices, [14_990_000, 15_000_000])

        products = [
            {
                "metadata": {
                    "id": "PHN001",
                    "model": "iPhone 15 Pro Max",
                    "price_vnd": 29_790_000,
                    "price_display_vnd": "29.790.000",
                    "price_source_name": "FPT Shop",
                }
            }
        ]
        all_models = ["iPhone 15", "iPhone 15 Pro Max", "ASUS Zenbook 14"]

        grounded_answer = "iPhone 15 Pro Max đang có giá 29.790.000 VND tại FPT Shop."
        pg = check_price_grounding(grounded_answer, products, question="iPhone trên 20 triệu", mode="retrieve_new")
        self.assertTrue(pg["passed"])
        cite = check_source_citation(grounded_answer, mode="retrieve_new", products=products, knowledge_chunks=[])
        self.assertTrue(cite["passed"])
        hal_ok = check_hallucination(
            grounded_answer,
            mode="retrieve_new",
            products=products,
            all_catalog_models=all_models,
            question="iPhone trên 20 triệu",
        )
        self.assertFalse(hal_ok["hallucinated"])

        # Câu hỏi nhắc lại ngân sách ở nhánh rỗng không bị tính là ảo giác
        empty_ok = check_hallucination(
            "Hiện không có laptop dưới 10 triệu phù hợp.",
            mode="empty_result",
            products=[],
            all_catalog_models=all_models,
            question="laptop dưới 10 triệu",
        )
        self.assertFalse(empty_ok["hallucinated"])

        # Bịa model không có trong kết quả truy xuất phải bị bắt
        bad_hal = check_hallucination(
            "Bạn nên xem thêm ASUS Zenbook 14 giá 22.990.000 VND.",
            mode="empty_result",
            products=[],
            all_catalog_models=all_models,
            question="laptop dưới 10 triệu",
        )
        self.assertTrue(bad_hal["hallucinated"])
        self.assertEqual(check_constraint_adherence(None, products), True)

    def test_evaluator_ignores_static_examples_context_prices_diffs_and_followup(self):
        products = [
            {
                "metadata": {
                    "id": "LAP01",
                    "model": "ASUS ExpertBook P1",
                    "price_vnd": 14_790_000,
                    "price_display_vnd": "14.790.000",
                    "price_source_name": "FPT Shop",
                }
            },
            {
                "metadata": {
                    "id": "LAP02",
                    "model": "Lenovo IdeaPad Slim 3",
                    "price_vnd": 19_790_000,
                    "price_display_vnd": "19.790.000",
                    "price_source_name": "FPT Shop",
                }
            },
        ]
        all_models = ["ASUS ExpertBook P1", "Lenovo IdeaPad Slim 3"]

        # 1. smalltalk / clarify_underspecified có ví dụ giá vẫn không bị tính hallucination
        st_hal = check_hallucination(
            'Bạn có thể hỏi: "Laptop dưới 20 triệu" hoặc "So sánh tầm 10 triệu".',
            mode="smalltalk",
            products=[],
            all_catalog_models=all_models,
            question="Xin chào",
        )
        self.assertFalse(st_hal["hallucinated"])

        # 2. empty_followup nhắc lại mức giá từ lượt trước (context_prices) không bị tính hallucination
        ef_hal = check_hallucination(
            "Hiện không có sản phẩm nào phù hợp với điều kiện laptop dưới 10 triệu.",
            mode="empty_followup",
            products=[],
            all_catalog_models=all_models,
            question="Máy nào nhẹ nhất?",
            context_prices=[10_000_000],
        )
        self.assertFalse(ef_hal["hallucinated"])

        # 3. follow_up_products hỏi cân nặng/pin không cần bắt buộc lặp lại giá và nguồn
        fu_pg = check_price_grounding(
            "ASUS ExpertBook P1 nhẹ hơn (1.66 kg so với 1.8 kg).",
            products,
            question="Máy nào nhẹ hơn?",
            mode="follow_up_products",
        )
        self.assertFalse(fu_pg["applicable"])
        self.assertIsNone(fu_pg["passed"])
        fu_cite = check_source_citation(
            "ASUS ExpertBook P1 nhẹ hơn.",
            mode="follow_up_products",
            products=products,
            knowledge_chunks=[],
        )
        self.assertFalse(fu_cite["applicable"])

        # 4. Hiệu giá chính xác giữa 2 sản phẩm (19.79M - 14.79M = 5 triệu) không phải hallucination
        cmp_answer = (
            "ASUS ExpertBook P1 giá 14.790.000 VND (FPT Shop), "
            "rẻ hơn Lenovo IdeaPad Slim 3 (19.790.000 VND) khoảng 5 triệu."
        )
        cmp_pg = check_price_grounding(cmp_answer, products, question="So sánh ASUS và Lenovo", mode="compare_products")
        self.assertTrue(cmp_pg["passed"])
        cmp_hal = check_hallucination(
            cmp_answer,
            mode="compare_products",
            products=products,
            all_catalog_models=all_models,
            question="So sánh ASUS và Lenovo",
        )
        self.assertFalse(cmp_hal["hallucinated"])


class E2EEvaluationRunnerTests(unittest.TestCase):
    def test_benchmark_has_24_scenarios(self):
        self.assertEqual(len(E2E_BENCHMARK_SCENARIOS), 24)

    def test_run_e2e_resume_and_single_consolidated_report(self):
        runner = AdvisorChatRunner(
            retriever=_FakeRetriever(),
            llm=_FakeE2EChatModel(),
            session_store=ChatSessionStore(prefer_memory=True),
            knowledge_retriever=_FakeKnowledgeRetriever(),
        )
        settings = resolve_provider_settings(
            provider="default",
            profile_name="fake_profile",
            model="fake-model",
            disable_thinking=True,
            temperature=0.2,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            json_path = tmp / "e2e_fake.json"
            report_path = tmp / "full_evaluation_report.md"

            report1 = run_e2e_evaluation(
                settings=settings,
                output_json=json_path,
                delay_seconds=0.0,
                resume=False,
                limit=4,
                runner_override=runner,
                catalog_models_override=["ASUS Zenbook 14", "Samsung Galaxy Tab A9"],
            )
            self.assertEqual(report1["summary"]["scenario_count"], 4)
            self.assertTrue(json_path.exists())

            # Chạy resume giữ nguyên các scenario đã pass và chạy nốt phần thêm
            report2 = run_e2e_evaluation(
                settings=settings,
                output_json=json_path,
                delay_seconds=0.0,
                resume=True,
                limit=5,
                runner_override=runner,
                catalog_models_override=["ASUS Zenbook 14", "Samsung Galaxy Tab A9"],
            )
            self.assertEqual(report2["summary"]["scenario_count"], 5)

            mock_ablation = {
                "catalog_doc_count": 68,
                "knowledge_chunk_count": 9,
                "query_understanding": {
                    "total": 40,
                    "intent_passed": 40,
                    "filter_passed": 40,
                    "sort_passed": 40,
                    "overall_passed": 40,
                },
                "ablation": {
                    name: {
                        "total_questions": 30,
                        "filter_compliance_passed": 30,
                        "filter_compliance_pct": 100.0,
                        "combined_passed": 30,
                        "combined_pct": 100.0,
                        "semantic_passed": 6,
                        "semantic_total": 6,
                        "precision_at_3_micro_pct": 94.1,
                        "recall_at_3_pct": 70.0,
                        "mrr_at_3": 0.95,
                        "hit_at_3_pct": 100.0,
                        "latency": compute_latency_stats([15.0, 20.0]),
                    }
                    for name in ("vector_only", "hard_filter_vector", "full_pipeline")
                },
                "advanced_retrieval": {
                    "total": 12,
                    "passed": 12,
                    "sort_passed": 4,
                    "sort_total": 4,
                    "soft_pref_passed": 4,
                    "soft_pref_total": 4,
                    "compare_passed": 4,
                    "compare_total": 4,
                    "latency": compute_latency_stats([18.0]),
                },
                "knowledge_retrieval": {
                    "available": True,
                    "max_distance": 0.35,
                    "positive_total": 10,
                    "hit_at_4": 10,
                    "hit_at_4_pct": 100.0,
                    "top1_passed": 10,
                    "top1_pct": 100.0,
                    "mrr_at_4": 1.0,
                    "negative_total": 3,
                    "negative_rejected": 3,
                    "negative_rejection_pct": 100.0,
                    "latency": compute_latency_stats([12.0]),
                },
            }

            out = build_consolidated_report(
                ablation_report=mock_ablation,
                e2e_reports=[report2],
                output_path=report_path,
            )
            content = out.read_text(encoding="utf-8")
            self.assertIn("## 1. Tổng quan", content)
            self.assertIn("## 2. Đánh giá Tầng Hiểu Truy vấn", content)
            self.assertIn("## 3. Đánh giá Tầng Truy xuất & Ablation Study", content)
            self.assertIn("## 4. Đánh giá End-to-End & Đối chứng Model LLM", content)
            self.assertIn("## 5. Hướng dẫn Khảo sát Người dùng & Kịch bản Demo 5 phút", content)

    def test_rag_evaluation_does_not_import_chat(self):
        rag_eval_path = (
            Path(__file__).resolve().parents[2]
            / "src"
            / "product_advisor"
            / "rag"
            / "evaluation.py"
        )
        tree = ast.parse(rag_eval_path.read_text(encoding="utf-8"))
        imported_modules: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported_modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported_modules.append(node.module)
        self.assertFalse(
            any(mod.startswith("product_advisor.chat") or mod.startswith("product_advisor.cli") for mod in imported_modules)
        )

    def test_resolve_provider_settings_reads_openrouter_env(self):
        with patch.dict(
            "os.environ",
            {
                "OPENROUTER_API_KEY": "or-test-key",
                "OPENROUTER_MODEL": "baidu/ernie-5.5-flash-preview:free",
                "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
            },
            clear=False,
        ):
            settings = resolve_provider_settings(provider="openrouter", disable_thinking=True)
            self.assertEqual(settings["api_key"], "or-test-key")
            self.assertEqual(settings["model"], "baidu/ernie-5.5-flash-preview:free")
            self.assertEqual(settings["base_url"], "https://openrouter.ai/api/v1")


if __name__ == "__main__":
    unittest.main(verbosity=2)
