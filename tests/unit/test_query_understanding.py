"""Unit tests cho tầng Hybrid Query Understanding, entity/filter extraction, compare & sort rerank."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from product_advisor.chat.graph import AdvisorChatRunner
from product_advisor.chat.session_store import ChatSessionStore
from product_advisor.rag.evaluation import evaluate_query_understanding
from product_advisor.rag.filters import extract_filter
from product_advisor.rag.query_understanding import (
    analyze_query_rule,
    merge_llm_query_analysis,
)
from product_advisor.rag.retrieval import rerank_products
from product_advisor.rag.retriever import ProductCatalogRetriever


class _FakeEmbedding:
    def encode(self, values, normalize_embeddings=True):
        del normalize_embeddings
        return SimpleNamespace(tolist=lambda: [[0.1, 0.2, 0.3] for _ in values])


class _CompareFakeCollection:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def query(self, **kwargs):
        self.calls.append(kwargs)
        where_text = str(kwargs.get("where") or "")
        if "Xiaomi" in where_text:
            return {
                "documents": [["Điện thoại Xiaomi Redmi Note 17. Pin 5500mAh."]],
                "metadatas": [[
                    {
                        "id": "PHN060",
                        "category": "smartphone",
                        "brand": "Xiaomi",
                        "model": "Redmi Note 17",
                        "price_vnd": 9_490_000,
                        "price_display_vnd": "9,490,000",
                        "price_source_name": "FPT Shop",
                    }
                ]],
            }
        if "Samsung" in where_text:
            return {
                "documents": [["Điện thoại Samsung Galaxy A55. Camera 50MP."]],
                "metadatas": [[
                    {
                        "id": "PHN028",
                        "category": "smartphone",
                        "brand": "Samsung",
                        "model": "Galaxy A55",
                        "price_vnd": 9_990_000,
                        "price_display_vnd": "9,990,000",
                        "price_source_name": "The Gioi Di Dong",
                    }
                ]],
            }
        return {
            "documents": [["Laptop Dell Inspiron 15. Đồ họa rời, màn hình đẹp."]],
            "metadatas": [[
                {
                    "id": "LAP036",
                    "category": "laptop",
                    "brand": "Dell",
                    "model": "Inspiron 15",
                    "price_vnd": 22_000_000,
                    "price_display_vnd": "22,000,000",
                    "price_source_name": "FPT Shop",
                }
            ]],
        }


class QueryUnderstandingUnitTests(unittest.TestCase):
    def test_sub_brand_aliases_and_vietnamese_price_slang(self):
        self.assertEqual(
            extract_filter("iPhone dưới 25 triệu"),
            {
                "$and": [
                    {"category": {"$eq": "smartphone"}},
                    {"brand": {"$eq": "Apple"}},
                    {"price_vnd": {"$lt": 25_000_000}},
                ]
            },
        )
        self.assertEqual(
            extract_filter("MacBook 25 củ"),
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"brand": {"$eq": "Apple"}},
                    {"price_vnd": {"$gte": 22_500_000}},
                    {"price_vnd": {"$lte": 27_500_000}},
                ]
            },
        )
        self.assertEqual(
            extract_filter("laptop dưới 15tr5"),
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"price_vnd": {"$lt": 15_500_000}},
                ]
            },
        )
        self.assertEqual(
            extract_filter("laptop ASUS hoặc Lenovo 15-20 triệu"),
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"brand": {"$in": ["ASUS", "Lenovo"]}},
                    {"price_vnd": {"$gte": 15_000_000}},
                    {"price_vnd": {"$lte": 20_000_000}},
                ]
            },
        )

    def test_numeric_bounds_for_ram_storage_weight_battery_charging_camera(self):
        self.assertEqual(
            extract_filter(
                "laptop RAM từ 16GB trở lên SSD tối thiểu 512GB nặng dưới 1.5kg"
            ),
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"ram_gb": {"$gte": 16}},
                    {"storage_gb": {"$gte": 512}},
                    {"weight_kg": {"$lt": 1.5}},
                ]
            },
        )
        self.assertEqual(
            extract_filter(
                "điện thoại pin từ 5000mAh sạc nhanh trên 65W camera từ 50MP trở lên"
            ),
            {
                "$and": [
                    {"category": {"$eq": "smartphone"}},
                    {"battery_mah": {"$gte": 5000}},
                    {"charging_w": {"$gt": 65}},
                    {"camera_mp": {"$gte": 50}},
                ]
            },
        )

    def test_sort_by_reranking_supports_price_weight_and_charging(self):
        products = [
            {
                "document": "A",
                "metadata": {"id": "A", "price_vnd": 20_000_000, "weight_kg": 1.7, "charging_w": 45},
            },
            {
                "document": "B",
                "metadata": {"id": "B", "price_vnd": 14_000_000, "weight_kg": 1.2, "charging_w": 90},
            },
        ]
        self.assertEqual(
            [p["metadata"]["id"] for p in rerank_products("laptop rẻ nhất", products, 2)],
            ["B", "A"],
        )
        self.assertEqual(
            [p["metadata"]["id"] for p in rerank_products("laptop nhẹ nhất", products, 2)],
            ["B", "A"],
        )
        self.assertEqual(
            [p["metadata"]["id"] for p in rerank_products("máy sạc nhanh nhất", products, 2)],
            ["B", "A"],
        )

    def test_merge_llm_guard_preserves_rule_bounds_and_rejects_bad_brands(self):
        rule = analyze_query_rule("laptop 20 củ cho bạn làm 3D", has_history=False)
        merged = merge_llm_query_analysis(
            rule,
            {
                "intent": "out_of_scope",  # must be rejected since price filter exists
                "category": "laptop",
                "brands": ["UnknownFakeBrand", "dell"],
                "soft_preferences": ["design", "unknown_pref"],
                "sort_by": "invalid_sort",
                "standalone_query": "laptop thiết kế đồ họa 3D khoảng 20 triệu",
            },
            has_knowledge_base=True,
        )
        self.assertEqual(merged.strategy, "hybrid_llm")
        self.assertEqual(merged.intent, "product_search")
        self.assertEqual(merged.entities["brands"], ["Dell"])
        self.assertEqual(merged.soft_preferences, ["design"])
        self.assertIsNone(merged.sort_by)
        # Rule price bounds (+/-10% of 20M) preserved
        self.assertIn({"price_vnd": {"$gte": 18_000_000}}, merged.where_filter["$and"])

    def test_langgraph_handles_smalltalk_out_of_scope_clarify_compare_and_hybrid_llm(self):
        collection = _CompareFakeCollection()
        retriever = ProductCatalogRetriever(
            collection=collection,
            embedding_model=_FakeEmbedding(),
        )
        llm = GenericFakeChatModel(
            messages=iter(
                [
                    # 1. Compare turn answer
                    "So sánh Samsung Galaxy A55 và Xiaomi Redmi Note 17...",
                    # 2. Ambiguous Turn 1 -> Hybrid LLM query understanding JSON + answer
                    '{"intent": "product_search", "category": "laptop", "brands": ["Dell"], "soft_preferences": ["design"], "sort_by": null, "compare_targets": [], "standalone_query": "laptop Dell thiết kế kiến trúc 3D"}',
                    "Gợi ý Dell Inspiron 15 phù hợp thiết kế.",
                ]
            )
        )
        runner = AdvisorChatRunner(
            retriever=retriever,
            llm=llm,
            session_store=ChatSessionStore(prefer_memory=True),
        )
        sid = runner.new_session()["session_id"]

        # smalltalk: 0 Chroma calls (including "bạn có thể làm gì")
        r_hi = runner.ask(sid, "Xin chào")
        self.assertEqual(r_hi.mode, "smalltalk")
        self.assertEqual(len(collection.calls), 0)

        r_cap = runner.ask(sid, "bạn có thể làm gì")
        self.assertEqual(r_cap.mode, "smalltalk")
        self.assertEqual(r_cap.products, [])
        self.assertEqual(len(collection.calls), 0)

        r_cap2 = runner.ask(sid, "trợ lý có thể giúp mình những gì?")
        self.assertEqual(r_cap2.mode, "smalltalk")
        self.assertEqual(len(collection.calls), 0)

        # out_of_scope: 0 Chroma calls
        r_oos = runner.ask(sid, "Tư vấn mua tủ lạnh dưới 10 triệu")
        self.assertEqual(r_oos.mode, "out_of_scope")
        self.assertEqual(len(collection.calls), 0)

        # clarify_underspecified on fresh session: 0 Chroma calls
        sid2 = runner.new_session()["session_id"]
        r_clarify = runner.ask(sid2, "Tư vấn laptop đi")
        self.assertEqual(r_clarify.mode, "clarify_underspecified")
        self.assertEqual(len(collection.calls), 0)

        # compare_products: queries BOTH Samsung & Xiaomi!
        r_cmp = runner.ask(sid2, "So sánh Samsung và Xiaomi tầm 10 triệu")
        self.assertEqual(r_cmp.mode, "compare_products")
        self.assertEqual(len(collection.calls), 2)
        returned_brands = {p["metadata"]["brand"] for p in r_cmp.products}
        self.assertEqual(returned_brands, {"Samsung", "Xiaomi"})

        # Ambiguous Turn 1 triggers Hybrid LLM refinement
        sid3 = runner.new_session()["session_id"]
        r_amb = runner.ask(sid3, "Mình muốn sắm máy cho công việc kiến trúc 3D")
        self.assertEqual(r_amb.mode, "retrieve_new")
        self.assertEqual(r_amb.query_understanding.get("strategy"), "hybrid_llm")
        self.assertEqual(r_amb.products[0]["metadata"]["id"], "LAP036")

    def test_evaluate_query_understanding_passes_all_40_cases(self):
        report = evaluate_query_understanding()
        self.assertEqual(report["total"], 40)
        self.assertEqual(report["overall_passed"], 40, msg=f"Failures: {report['failures']}")

    def test_compare_products_to_dict_preserves_price_conditions(self):
        qu = analyze_query_rule("So sánh laptop ASUS và Lenovo dưới 25 triệu")
        serialized = qu.to_dict()
        self.assertEqual(serialized["intent"], "compare_products")
        self.assertEqual(
            serialized["entities"]["price_conditions"],
            [{"price_vnd": {"$lt": 25_000_000}}],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
