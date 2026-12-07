"""Đánh giá filter, retrieval cục bộ và tầng Query Understanding (không gọi DeepSeek API)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import chromadb
from chromadb.errors import NotFoundError
from sentence_transformers import SentenceTransformer

from product_advisor.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    DATA_DIR,
    EMBEDDING_MODEL,
    KNOWLEDGE_COLLECTION_NAME,
    PROJECT_ROOT,
    knowledge_max_distance,
)
from product_advisor.rag.filters import extract_filter
from product_advisor.rag.knowledge import KnowledgeRetriever
from product_advisor.rag.query_understanding import analyze_query_rule
from product_advisor.rag.retrieval import retrieve_products
from product_advisor.rag.retriever import ProductCatalogRetriever

EVALUATION_FILE = PROJECT_ROOT / "docs" / "evaluation" / "rag.md"
DEFAULT_ABLATION_JSON = DATA_DIR / "logs" / "evaluation" / "retrieval_ablation.json"
MIN_RELEVANT_IN_TOP_3 = 2


def matches_filter(where: dict | None, metadata: dict) -> bool:
    """Kiểm tra metadata có thỏa điều kiện ChromaDB đã tách hay không."""
    if not where:
        return True
    if "$and" in where:
        return all(matches_filter(item, metadata) for item in where["$and"])

    field, expression = next(iter(where.items()))
    actual = metadata.get(field)
    operator, expected = next(iter(expression.items()))

    if operator == "$eq":
        return actual == expected
    if operator == "$in":
        return actual in expected
    if operator == "$lt":
        return actual < expected
    if operator == "$lte":
        return actual <= expected
    if operator == "$gt":
        return actual > expected
    if operator == "$gte":
        return actual >= expected
    raise ValueError(f"Toán tử chưa được hỗ trợ: {operator}")


def parse_expected_ids(value: str) -> frozenset[str]:
    """Đổi ô ID trong bảng Markdown thành tập ID dùng làm đáp án."""
    cleaned_value = value.strip().strip("`").strip()
    if cleaned_value == "-":
        return frozenset()
    return frozenset(
        product_id.strip()
        for product_id in cleaned_value.split(",")
        if product_id.strip()
    )


def load_questions() -> list[tuple[int, str, bool, frozenset[str]]]:
    """Đọc câu hỏi, kết quả mong đợi và ID liên quan từ Markdown."""
    questions = []
    for line in EVALUATION_FILE.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells and cells[0].isdigit():
            if len(cells) < 6:
                raise ValueError(
                    f"Dòng đánh giá {cells[0]} thiếu cột ID sản phẩm liên quan."
                )
            number = int(cells[0])
            question = cells[1].strip("`")
            expected_has_results = not cells[3].startswith("Không")
            expected_ids = parse_expected_ids(cells[4])
            if expected_ids and len(expected_ids) < MIN_RELEVANT_IN_TOP_3:
                raise ValueError(
                    f"Câu {number} cần ít nhất {MIN_RELEVANT_IN_TOP_3} ID đáp án."
                )
            questions.append(
                (number, question, expected_has_results, expected_ids)
            )
    return questions


def evaluate_semantic_retrieval(
    products: list[dict],
    expected_ids: frozenset[str],
    minimum_relevant: int = MIN_RELEVANT_IN_TOP_3,
) -> tuple[int, bool | None]:
    """Đếm sản phẩm liên quan; trả về None nếu câu không chấm semantic."""
    if not expected_ids:
        return 0, None

    retrieved_ids = {
        product["metadata"].get("id")
        for product in products
        if product["metadata"].get("id")
    }
    relevant_count = len(retrieved_ids & expected_ids)
    return relevant_count, relevant_count >= minimum_relevant


QU_BENCHMARK_CASES: tuple[dict[str, Any], ...] = (
    # 1-8: Smalltalk, Out-of-scope, Underspecified, General advice
    {"question": "Xin chào bạn", "intent": "smalltalk", "where": None, "sort_by": None},
    {"question": "Cảm ơn bạn nhiều", "intent": "smalltalk", "where": None, "sort_by": None},
    {"question": "Tư vấn mua tủ lạnh dưới 10 triệu", "intent": "out_of_scope", "where": None, "sort_by": None},
    {"question": "Thời tiết Hà Nội hôm nay sao?", "intent": "out_of_scope", "where": None, "sort_by": None},
    {"question": "Tư vấn laptop đi", "intent": "clarify_underspecified", "where": {"category": {"$eq": "laptop"}}, "sort_by": None},
    {"question": "Mình muốn mua điện thoại", "intent": "clarify_underspecified", "where": {"category": {"$eq": "smartphone"}}, "sort_by": None},
    {"question": "Sinh viên học marketing dùng laptop thì có những yêu cầu gì?", "intent": "general_advice", "where": None, "sort_by": None},
    {"question": "Máy cho người lớn tuổi phải cần có những gì", "intent": "general_advice", "where": None, "sort_by": None},
    # 9-12: Compare products
    {"question": "So sánh điện thoại Samsung và Xiaomi tầm 10 triệu", "intent": "compare_products", "where": {"$and": [{"category": {"$eq": "smartphone"}}, {"brand": {"$in": ["Samsung", "Xiaomi"]}}, {"price_vnd": {"$gte": 9_000_000}}, {"price_vnd": {"$lte": 11_000_000}}]}, "sort_by": None},
    {"question": "So sánh Galaxy A55 và Redmi Note 17", "intent": "compare_products", "where": {"$and": [{"category": {"$eq": "smartphone"}}, {"brand": {"$in": ["Samsung", "Xiaomi"]}}]}, "sort_by": None},
    {"question": "So sánh laptop ASUS và Lenovo dưới 20 triệu", "intent": "compare_products", "where": {"$and": [{"category": {"$eq": "laptop"}}, {"brand": {"$in": ["ASUS", "Lenovo"]}}, {"price_vnd": {"$lt": 20_000_000}}]}, "sort_by": None},
    {"question": "Nên chọn iPad hay Galaxy Tab tầm 12 triệu", "intent": "compare_products", "where": {"$and": [{"category": {"$eq": "tablet"}}, {"brand": {"$in": ["Apple", "Samsung"]}}, {"price_vnd": {"$gte": 10_800_000}}, {"price_vnd": {"$lte": 13_200_000}}]}, "sort_by": None},
    # 13-22: Sub-brand aliases & abbreviations
    {"question": "MacBook cho sinh viên kinh tế", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "laptop"}}, {"brand": {"$eq": "Apple"}}]}, "sort_by": None},
    {"question": "iPhone dưới 25 triệu", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "smartphone"}}, {"brand": {"$eq": "Apple"}}, {"price_vnd": {"$lt": 25_000_000}}]}, "sort_by": None},
    {"question": "iPad học tập khoảng 12 triệu", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "tablet"}}, {"brand": {"$eq": "Apple"}}, {"price_vnd": {"$gte": 10_800_000}}, {"price_vnd": {"$lte": 13_200_000}}]}, "sort_by": None},
    {"question": "Redmi Note dưới 7 triệu", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "smartphone"}}, {"brand": {"$eq": "Xiaomi"}}, {"price_vnd": {"$lt": 7_000_000}}]}, "sort_by": None},
    {"question": "POCO chơi game tầm 8 triệu", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "smartphone"}}, {"brand": {"$eq": "Xiaomi"}}, {"price_vnd": {"$gte": 7_200_000}}, {"price_vnd": {"$lte": 8_800_000}}]}, "sort_by": None},
    {"question": "Galaxy Tab dưới 10 triệu", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "tablet"}}, {"brand": {"$eq": "Samsung"}}, {"price_vnd": {"$lt": 10_000_000}}]}, "sort_by": None},
    {"question": "Vivobook cho văn phòng", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "laptop"}}, {"brand": {"$eq": "ASUS"}}]}, "sort_by": None},
    {"question": "ThinkPad RAM 16GB", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "laptop"}}, {"brand": {"$eq": "Lenovo"}}, {"ram_gb": {"$eq": 16}}]}, "sort_by": None},
    {"question": "MatePad đọc tài liệu dưới 12 triệu", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "tablet"}}, {"brand": {"$eq": "Huawei"}}, {"price_vnd": {"$lt": 12_000_000}}]}, "sort_by": None},
    {"question": "đt Xiaomi dưới 5 triệu", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "smartphone"}}, {"brand": {"$eq": "Xiaomi"}}, {"price_vnd": {"$lt": 5_000_000}}]}, "sort_by": None},
    # 23-29: Natural Vietnamese price expressions & multi-brand $in
    {"question": "laptop 15 củ cho sinh viên", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "laptop"}}, {"price_vnd": {"$gte": 13_500_000}}, {"price_vnd": {"$lte": 16_500_000}}]}, "sort_by": None},
    {"question": "laptop dưới 15tr5", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "laptop"}}, {"price_vnd": {"$lt": 15_500_000}}]}, "sort_by": None},
    {"question": "điện thoại không quá 8 triệu rưỡi", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "smartphone"}}, {"price_vnd": {"$lte": 8_500_000}}]}, "sort_by": None},
    {"question": "laptop 15-20 triệu RAM 16GB", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "laptop"}}, {"price_vnd": {"$gte": 15_000_000}}, {"price_vnd": {"$lte": 20_000_000}}, {"ram_gb": {"$eq": 16}}]}, "sort_by": None},
    {"question": "tablet tầm 8-12tr", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "tablet"}}, {"price_vnd": {"$gte": 8_000_000}}, {"price_vnd": {"$lte": 12_000_000}}]}, "sort_by": None},
    {"question": "laptop ASUS hoặc Lenovo dưới 20 triệu", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "laptop"}}, {"brand": {"$in": ["ASUS", "Lenovo"]}}, {"price_vnd": {"$lt": 20_000_000}}]}, "sort_by": None},
    {"question": "điện thoại Samsung hay OPPO từ 10 đến 15 triệu", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "smartphone"}}, {"brand": {"$in": ["Samsung", "OPPO"]}}, {"price_vnd": {"$gte": 10_000_000}}, {"price_vnd": {"$lte": 15_000_000}}]}, "sort_by": None},
    # 30-35: Numeric constraints (RAM, SSD, weight, battery, charging, camera)
    {"question": "laptop RAM từ 16GB trở lên dưới 25 triệu", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "laptop"}}, {"price_vnd": {"$lt": 25_000_000}}, {"ram_gb": {"$gte": 16}}]}, "sort_by": None},
    {"question": "laptop SSD tối thiểu 512GB", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "laptop"}}, {"storage_gb": {"$gte": 512}}]}, "sort_by": None},
    {"question": "laptop nặng dưới 1.5kg", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "laptop"}}, {"weight_kg": {"$lt": 1.5}}]}, "sort_by": None},
    {"question": "tablet nặng không quá 500g", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "tablet"}}, {"weight_kg": {"$lte": 0.5}}]}, "sort_by": None},
    {"question": "điện thoại pin từ 5000mAh trở lên", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "smartphone"}}, {"battery_mah": {"$gte": 5000}}]}, "sort_by": None},
    {"question": "điện thoại sạc nhanh trên 65W", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "smartphone"}}, {"charging_w": {"$gt": 65}}]}, "sort_by": None},
    {"question": "điện thoại camera từ 50MP trở lên", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "smartphone"}}, {"camera_mp": {"$gte": 50}}]}, "sort_by": None},
    # 37-40: Sort intent recognition
    {"question": "laptop rẻ nhất dưới 20 triệu", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "laptop"}}, {"price_vnd": {"$lt": 20_000_000}}]}, "sort_by": "price_asc"},
    {"question": "laptop nhẹ nhất cho sinh viên", "intent": "product_search", "where": {"category": {"$eq": "laptop"}}, "sort_by": "weight_asc"},
    {"question": "điện thoại pin trâu nhất dưới 10 triệu", "intent": "product_search", "where": {"$and": [{"category": {"$eq": "smartphone"}}, {"price_vnd": {"$lt": 10_000_000}}]}, "sort_by": "battery_desc"},
    {"question": "điện thoại sạc nhanh nhất", "intent": "product_search", "where": {"category": {"$eq": "smartphone"}}, "sort_by": "charging_desc"},
)


def evaluate_query_understanding() -> dict[str, Any]:
    """Chấm tự động bộ 40 câu kiểm tra độ chính xác của tầng Query Understanding."""
    intent_passed = 0
    filter_passed = 0
    sort_passed = 0
    overall_passed = 0
    failures: list[dict[str, Any]] = []

    for index, case in enumerate(QU_BENCHMARK_CASES, start=1):
        result = analyze_query_rule(
            case["question"],
            has_history=False,
            has_last_products=False,
            has_knowledge_base=True,
        )
        intent_ok = result.intent == case["intent"]
        filter_ok = result.where_filter == case["where"]
        sort_ok = result.sort_by == case["sort_by"]
        all_ok = intent_ok and filter_ok and sort_ok

        intent_passed += int(intent_ok)
        filter_passed += int(filter_ok)
        sort_passed += int(sort_ok)
        overall_passed += int(all_ok)

        if not all_ok:
            failures.append(
                {
                    "index": index,
                    "question": case["question"],
                    "expected_intent": case["intent"],
                    "actual_intent": result.intent,
                    "expected_where": case["where"],
                    "actual_where": result.where_filter,
                    "expected_sort": case["sort_by"],
                    "actual_sort": result.sort_by,
                }
            )

    return {
        "total": len(QU_BENCHMARK_CASES),
        "intent_passed": intent_passed,
        "filter_passed": filter_passed,
        "sort_passed": sort_passed,
        "overall_passed": overall_passed,
        "failures": failures,
    }


def compute_ir_metrics(
    retrieved_ids: Sequence[str],
    expected_ids: frozenset[str],
    k: int = 3,
) -> dict[str, float]:
    """Tính Precision@K, Recall@K, MRR@K và Hit@K cho một lượt truy xuất."""
    deduped: list[str] = []
    seen: set[str] = set()
    for pid in retrieved_ids:
        clean = str(pid or "").strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        deduped.append(clean)
        if len(deduped) >= max(1, k):
            break

    if not expected_ids:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "mrr_at_k": 0.0, "hit_at_k": 0.0}

    hits = sum(1 for pid in deduped if pid in expected_ids)
    precision = hits / len(deduped) if deduped else 0.0
    recall = hits / len(expected_ids)
    mrr = 0.0
    for rank, pid in enumerate(deduped, start=1):
        if pid in expected_ids:
            mrr = 1.0 / rank
            break
    hit = 1.0 if hits > 0 else 0.0
    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "mrr_at_k": mrr,
        "hit_at_k": hit,
    }


def compute_latency_stats(samples_ms: Sequence[float]) -> dict[str, float]:
    """Tính Mean, p50, p95, min, max cho danh sách độ trễ (ms)."""
    clean = sorted(float(x) for x in samples_ms if x is not None and float(x) >= 0.0)
    if not clean:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}

    def _percentile(sorted_vals: list[float], pct: float) -> float:
        if len(sorted_vals) == 1:
            return sorted_vals[0]
        idx = (len(sorted_vals) - 1) * pct
        low = math.floor(idx)
        high = math.ceil(idx)
        if low == high:
            return sorted_vals[low]
        frac = idx - low
        return sorted_vals[low] * (1.0 - frac) + sorted_vals[high] * frac

    return {
        "count": len(clean),
        "mean_ms": sum(clean) / len(clean),
        "p50_ms": _percentile(clean, 0.50),
        "p95_ms": _percentile(clean, 0.95),
        "min_ms": clean[0],
        "max_ms": clean[-1],
    }


ADVANCED_RETRIEVAL_CASES: tuple[dict[str, Any], ...] = (
    # 1-4: Sắp xếp đơn điệu theo metadata (sort_by)
    {"question": "laptop rẻ nhất dưới 20 triệu", "kind": "sort_by", "sort_by": "price_asc"},
    {"question": "laptop nhẹ nhất cho sinh viên", "kind": "sort_by", "sort_by": "weight_asc"},
    {"question": "điện thoại pin trâu nhất dưới 10 triệu", "kind": "sort_by", "sort_by": "battery_desc"},
    {"question": "điện thoại sạc nhanh nhất", "kind": "sort_by", "sort_by": "charging_desc"},
    # 5-8: Nhu cầu mềm & mở rộng truy vấn (soft_preferences)
    {"question": "laptop mỏng nhẹ cho văn phòng dưới 25 triệu", "kind": "soft_preferences", "pref": "lightweight"},
    {"question": "laptop lập trình RAM từ 16GB", "kind": "soft_preferences", "pref": "programming"},
    {"question": "điện thoại chụp ảnh đẹp dưới 15 triệu", "kind": "soft_preferences", "pref": "camera"},
    {"question": "laptop cho sinh viên kinh tế dưới 20 triệu", "kind": "soft_preferences", "pref": "student"},
    # 9-12: So sánh đa đối tượng (compare_products)
    {"question": "So sánh điện thoại Samsung và Xiaomi dưới 15 triệu", "kind": "compare_products", "expected_brands": ("Samsung", "Xiaomi")},
    {"question": "So sánh laptop ASUS và Lenovo dưới 25 triệu", "kind": "compare_products", "expected_brands": ("ASUS", "Lenovo")},
    {"question": "Nên chọn iPad hay Galaxy Tab", "kind": "compare_products", "expected_brands": ("Apple", "Samsung")},
    {"question": "So sánh điện thoại Samsung và Apple trên 20 triệu", "kind": "compare_products", "expected_brands": ("Samsung", "Apple")},
)


KNOWLEDGE_RETRIEVAL_CASES: tuple[dict[str, Any], ...] = (
    # 10 câu hỏi thuộc 5 bài cẩm nang seeded
    {"question": "Sinh viên học marketing dùng laptop thì có những yêu cầu gì?", "expected_slug": "laptop-sinh-vien-marketing-kinh-te"},
    {"question": "Chọn laptop cho sinh viên kinh tế truyền thông cần tiêu chí gì?", "expected_slug": "laptop-sinh-vien-marketing-kinh-te"},
    {"question": "Sinh viên ngành CNTT lập trình nên chọn laptop theo tiêu chí nào?", "expected_slug": "laptop-sinh-vien-cntt-lap-trinh"},
    {"question": "Học lập trình và chạy Docker cần cấu hình laptop ra sao?", "expected_slug": "laptop-sinh-vien-cntt-lap-trinh"},
    {"question": "Máy cho người lớn tuổi phải cần có những gì?", "expected_slug": "thiet-bi-cho-nguoi-lon-tuoi"},
    {"question": "Chọn điện thoại cho ông bà bố mẹ cần ưu tiên tiêu chí nào?", "expected_slug": "thiet-bi-cho-nguoi-lon-tuoi"},
    {"question": "Nên chọn RAM 8GB hay 16GB và ổ cứng SSD bao nhiêu GB?", "expected_slug": "huong-dan-chon-ram-va-ssd"},
    {"question": "Dung lượng RAM và SSD tối thiểu cho nhu cầu học tập văn phòng là bao nhiêu?", "expected_slug": "huong-dan-chon-ram-va-ssd"},
    {"question": "Người làm văn phòng hay di chuyển nên chọn laptop theo tiêu chí nào?", "expected_slug": "laptop-van-phong-mong-nhe-pin-lau"},
    {"question": "Tiêu chí chọn laptop văn phòng mỏng nhẹ pin lâu bảo vệ mắt là gì?", "expected_slug": "laptop-van-phong-mong-nhe-pin-lau"},
    # 3 câu ngoài kho tri thức (kiểm tra Negative Rejection theo KNOWLEDGE_MAX_DISTANCE)
    {"question": "Tiêu chí chọn mua máy giặt cửa ngang inverter cho gia đình", "expected_slug": None},
    {"question": "Hướng dẫn chọn tủ lạnh tiết kiệm điện dung tích lớn", "expected_slug": None},
    {"question": "Cách chọn nồi chiên không dầu loại nào tốt và bền", "expected_slug": None},
)


def _raw_vector_query(
    collection: Any,
    embedding_model: Any,
    question: str,
    *,
    where: dict | None = None,
    n_results: int = 3,
) -> list[dict]:
    """Truy vấn ChromaDB trực tiếp không expansion và không rerank cho Ablation Study."""
    query_vector = embedding_model.encode(
        [f"query: {question}"],
        normalize_embeddings=True,
    ).tolist()
    query_args: dict[str, Any] = {
        "query_embeddings": query_vector,
        "n_results": n_results,
        "include": ["documents", "metadatas"],
    }
    if where:
        query_args["where"] = where
    results = collection.query(**query_args)
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    return [
        {"document": doc, "metadata": dict(meta or {})}
        for doc, meta in zip(documents, metadatas)
    ]


def evaluate_retrieval_ablation(
    collection: Any,
    embedding_model: Any,
    questions: Sequence[tuple[int, str, bool, frozenset[str]]],
) -> dict[str, Any]:
    """So sánh 3 cấu hình Retrieval (Vector-only, Hard Filter + Vector, Full Pipeline)."""
    modes = ("vector_only", "hard_filter_vector", "full_pipeline")
    ablation_summary: dict[str, Any] = {}

    for mode_name in modes:
        filter_compliance_passed = 0
        availability_passed = 0
        combined_passed = 0
        semantic_passed = 0
        semantic_total = 0
        semantic_rel_total = 0
        semantic_ret_total = 0
        precisions: list[float] = []
        recalls: list[float] = []
        mrrs: list[float] = []
        hits: list[float] = []
        latencies_ms: list[float] = []

        for _, question, expected_has_results, expected_ids in questions:
            expected_where = extract_filter(question)
            t0 = time.perf_counter()
            if mode_name == "vector_only":
                products = _raw_vector_query(collection, embedding_model, question, where=None, n_results=3)
            elif mode_name == "hard_filter_vector":
                products = _raw_vector_query(collection, embedding_model, question, where=expected_where, n_results=3)
            else:
                qu = analyze_query_rule(question, has_knowledge_base=False)
                products = retrieve_products(
                    collection=collection,
                    embedding_model=embedding_model,
                    question=question,
                    where=qu.where_filter,
                    max_results=3,
                    expanded_query=qu.expanded_query,
                    sort_by=qu.sort_by,
                    soft_preferences=qu.soft_preferences,
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            hard_ok = all(matches_filter(expected_where, p.get("metadata") or {}) for p in products)
            avail_ok = bool(products) == expected_has_results
            # Nếu không có sản phẩm nào trong vector_only dù expected_has_results=False thì hard_ok mới đúng
            if not expected_has_results and products:
                hard_ok = False
            filter_compliance_passed += int(hard_ok)
            availability_passed += int(avail_ok)
            combined_passed += int(hard_ok and avail_ok)

            if expected_ids:
                semantic_total += 1
                retrieved_ids = [str((p.get("metadata") or {}).get("id") or "") for p in products]
                rel_count, sem_ok = evaluate_semantic_retrieval(products, expected_ids)
                semantic_passed += int(bool(sem_ok))
                semantic_rel_total += rel_count
                semantic_ret_total += len(products)

                ir = compute_ir_metrics(retrieved_ids, expected_ids, k=3)
                precisions.append(ir["precision_at_k"])
                recalls.append(ir["recall_at_k"])
                mrrs.append(ir["mrr_at_k"])
                hits.append(ir["hit_at_k"])

        total_q = len(questions) or 1
        sem_n = semantic_total or 1
        ablation_summary[mode_name] = {
            "total_questions": len(questions),
            "filter_compliance_passed": filter_compliance_passed,
            "filter_compliance_pct": filter_compliance_passed / total_q * 100.0,
            "availability_passed": availability_passed,
            "combined_passed": combined_passed,
            "combined_pct": combined_passed / total_q * 100.0,
            "semantic_passed": semantic_passed,
            "semantic_total": semantic_total,
            "precision_at_3_micro_pct": (
                semantic_rel_total / semantic_ret_total * 100.0 if semantic_ret_total else 0.0
            ),
            "precision_at_3_relevant": semantic_rel_total,
            "precision_at_3_retrieved": semantic_ret_total,
            "precision_at_3_macro_pct": sum(precisions) / sem_n * 100.0,
            "recall_at_3_pct": sum(recalls) / sem_n * 100.0,
            "mrr_at_3": sum(mrrs) / sem_n,
            "hit_at_3_pct": sum(hits) / sem_n * 100.0,
            "latency": compute_latency_stats(latencies_ms),
        }

    return ablation_summary


def _sort_key_tuple(metadata: dict, sort_by: str) -> tuple:
    def _num(val: object) -> float:
        try:
            n = float(val) if val is not None else 0.0
        except (TypeError, ValueError):
            return 0.0
        return n if n > 0 else 0.0

    price = _num(metadata.get("price_vnd"))
    weight = _num(metadata.get("weight_kg"))
    runtime_h = _num(metadata.get("battery_min_h"))
    battery_mah = _num(metadata.get("battery_mah"))
    charging_w = _num(metadata.get("charging_w"))
    if sort_by == "price_asc":
        return (0 if price > 0 else 1, price)
    if sort_by == "weight_asc":
        return (0 if weight > 0 else 1, weight)
    if sort_by == "battery_desc":
        return (-runtime_h, -battery_mah)
    if sort_by == "charging_desc":
        return (0 if charging_w > 0 else 1, -charging_w)
    return (0,)


def evaluate_advanced_retrieval(
    collection: Any,
    embedding_model: Any,
) -> dict[str, Any]:
    """Đánh giá retrieval nâng cao: sort_by, soft_preferences và compare_products."""
    retriever = ProductCatalogRetriever(
        collection=collection,
        embedding_model=embedding_model,
        max_results=3,
    )
    sort_passed = 0
    sort_total = 0
    pref_passed = 0
    pref_total = 0
    compare_passed = 0
    compare_total = 0
    latencies_ms: list[float] = []
    details: list[dict[str, Any]] = []

    for case in ADVANCED_RETRIEVAL_CASES:
        question = case["question"]
        kind = case["kind"]
        t0 = time.perf_counter()
        qu = analyze_query_rule(question, has_knowledge_base=False)

        if kind == "compare_products" and qu.compare_targets:
            products = retriever.retrieve_for_comparison(
                qu.compare_targets,
                base_query=qu.standalone_query,
                shared_entities=qu.entities,
                per_target=2,
            )
        else:
            products = retriever.retrieve_with_plan(
                qu.standalone_query,
                where=qu.where_filter,
                expanded_query=qu.expanded_query,
                sort_by=qu.sort_by,
                soft_preferences=qu.soft_preferences,
                max_results=3,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        ok = False
        reason = ""
        if kind == "sort_by":
            sort_total += 1
            sort_field = case["sort_by"]
            filter_ok = bool(products) and all(
                matches_filter(qu.where_filter, p.get("metadata") or {}) for p in products
            )
            keys = [_sort_key_tuple(p.get("metadata") or {}, sort_field) for p in products]
            monotonic_ok = all(keys[i] <= keys[i + 1] for i in range(len(keys) - 1))
            ok = filter_ok and monotonic_ok and qu.sort_by == sort_field
            sort_passed += int(ok)
            reason = f"sort_by={qu.sort_by}, monotonic={monotonic_ok}, filter_ok={filter_ok}"
        elif kind == "soft_preferences":
            pref_total += 1
            pref = case["pref"]
            filter_ok = bool(products) and all(
                matches_filter(qu.where_filter, p.get("metadata") or {}) for p in products
            )
            pref_detected = pref in qu.soft_preferences
            ok = filter_ok and pref_detected
            pref_passed += int(ok)
            reason = f"prefs={qu.soft_preferences}, filter_ok={filter_ok}"
        else:
            compare_total += 1
            expected_brands = set(case["expected_brands"])
            retrieved_brands = {str((p.get("metadata") or {}).get("brand") or "") for p in products}
            both_sides = expected_brands.issubset(retrieved_brands)
            ok = both_sides and len(products) >= 2
            compare_passed += int(ok)
            reason = f"brands={sorted(retrieved_brands)}, expected={sorted(expected_brands)}"

        details.append(
            {
                "question": question,
                "kind": kind,
                "passed": ok,
                "result_count": len(products),
                "models": [str((p.get("metadata") or {}).get("model") or "") for p in products],
                "reason": reason,
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    total = len(ADVANCED_RETRIEVAL_CASES)
    passed = sort_passed + pref_passed + compare_passed
    return {
        "total": total,
        "passed": passed,
        "sort_passed": sort_passed,
        "sort_total": sort_total,
        "soft_pref_passed": pref_passed,
        "soft_pref_total": pref_total,
        "compare_passed": compare_passed,
        "compare_total": compare_total,
        "latency": compute_latency_stats(latencies_ms),
        "details": details,
    }


def evaluate_knowledge_retrieval(
    knowledge_retriever: KnowledgeRetriever | None,
) -> dict[str, Any]:
    """Đánh giá truy xuất kho cẩm nang advisory_knowledge (Hit@4, MRR@4, Rejection)."""
    if knowledge_retriever is None or knowledge_retriever.collection is None:
        return {
            "available": False,
            "total": len(KNOWLEDGE_RETRIEVAL_CASES),
            "positive_total": 0,
            "hit_at_4": 0,
            "mrr_at_4": 0.0,
            "top1_passed": 0,
            "negative_total": 0,
            "negative_rejected": 0,
            "latency": compute_latency_stats([]),
            "details": [],
        }

    positive_total = 0
    hit_count = 0
    top1_count = 0
    mrr_sum = 0.0
    negative_total = 0
    negative_rejected = 0
    latencies_ms: list[float] = []
    details: list[dict[str, Any]] = []
    max_dist = knowledge_max_distance()

    for case in KNOWLEDGE_RETRIEVAL_CASES:
        question = case["question"]
        expected_slug = case["expected_slug"]
        t0 = time.perf_counter()
        chunks = knowledge_retriever.retrieve(question, top_k=4, max_distance=max_dist)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        retrieved_slugs = [str((c.get("metadata") or {}).get("slug") or "") for c in chunks]
        if expected_slug is not None:
            positive_total += 1
            rank = next(
                (idx for idx, slug in enumerate(retrieved_slugs, start=1) if slug == expected_slug),
                0,
            )
            hit_ok = rank > 0
            top1_ok = rank == 1
            hit_count += int(hit_ok)
            top1_count += int(top1_ok)
            mrr_sum += (1.0 / rank) if rank > 0 else 0.0
            details.append(
                {
                    "question": question,
                    "expected_slug": expected_slug,
                    "retrieved_slugs": retrieved_slugs,
                    "passed": hit_ok,
                    "rank": rank,
                    "latency_ms": round(elapsed_ms, 2),
                }
            )
        else:
            negative_total += 1
            rejected = len(chunks) == 0
            negative_rejected += int(rejected)
            details.append(
                {
                    "question": question,
                    "expected_slug": None,
                    "retrieved_slugs": retrieved_slugs,
                    "passed": rejected,
                    "distances": [round(float(c.get("distance") or 0.0), 4) for c in chunks],
                    "latency_ms": round(elapsed_ms, 2),
                }
            )

    return {
        "available": True,
        "total": len(KNOWLEDGE_RETRIEVAL_CASES),
        "max_distance": max_dist,
        "positive_total": positive_total,
        "hit_at_4": hit_count,
        "hit_at_4_pct": (hit_count / positive_total * 100.0) if positive_total else 0.0,
        "top1_passed": top1_count,
        "top1_pct": (top1_count / positive_total * 100.0) if positive_total else 0.0,
        "mrr_at_4": (mrr_sum / positive_total) if positive_total else 0.0,
        "negative_total": negative_total,
        "negative_rejected": negative_rejected,
        "negative_rejection_pct": (negative_rejected / negative_total * 100.0) if negative_total else 0.0,
        "latency": compute_latency_stats(latencies_ms),
        "details": details,
    }


def run_ablation_evaluation(output_json: Path | None = None) -> dict[str, Any]:
    """Chạy toàn bộ đánh giá offline (QU + Ablation 3 cấu hình + Retrieval nâng cao + Knowledge)."""
    questions = load_questions()
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(COLLECTION_NAME)
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    try:
        knowledge_col = client.get_collection(KNOWLEDGE_COLLECTION_NAME)
        knowledge_retriever: KnowledgeRetriever | None = KnowledgeRetriever(knowledge_col, embedding_model)
    except NotFoundError:
        knowledge_retriever = None

    qu_report = evaluate_query_understanding()
    ablation = evaluate_retrieval_ablation(collection, embedding_model, questions)
    advanced = evaluate_advanced_retrieval(collection, embedding_model)
    knowledge = evaluate_knowledge_retrieval(knowledge_retriever)

    payload: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "embedding_model": EMBEDDING_MODEL,
        "catalog_doc_count": int(collection.count()),
        "knowledge_chunk_count": (
            int(knowledge_retriever.collection.count())
            if knowledge_retriever is not None
            else 0
        ),
        "query_understanding": qu_report,
        "ablation": ablation,
        "advanced_retrieval": advanced,
        "knowledge_retrieval": knowledge,
    }

    target_json = output_json or DEFAULT_ABLATION_JSON
    target_json.parent.mkdir(parents=True, exist_ok=True)
    target_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return payload


def run_qu_evaluation() -> int:
    report = evaluate_query_understanding()
    total = report["total"]
    print(f"Đánh giá Query Understanding ({total} câu tiếng Việt tự nhiên, 0 request LLM):")
    print(f"- Intent accuracy: {report['intent_passed']}/{total} ({report['intent_passed'] / total * 100:.1f}%)")
    print(f"- Filter exact match: {report['filter_passed']}/{total} ({report['filter_passed'] / total * 100:.1f}%)")
    print(f"- Sort detection: {report['sort_passed']}/{total} ({report['sort_passed'] / total * 100:.1f}%)")
    print(f"- Toàn bộ đạt chuẩn: {report['overall_passed']}/{total} ({report['overall_passed'] / total * 100:.1f}%)")
    for item in report["failures"]:
        print(f"  LỖI #{item['index']}: {item['question']!r} -> {item}")
    return 0 if report["overall_passed"] == total else 1


def _print_ablation_summary(report: dict[str, Any], output_json: Path) -> None:
    qu = report["query_understanding"]
    print(
        f"1. Query Understanding: {qu['overall_passed']}/{qu['total']} "
        f"({qu['overall_passed'] / qu['total'] * 100:.1f}%)"
    )
    print("2. Retrieval Ablation Study (30 câu rag.md):")
    for name in ("vector_only", "hard_filter_vector", "full_pipeline"):
        row = report["ablation"][name]
        print(
            f"   - {name}: Filter+Avail {row['combined_passed']}/{row['total_questions']} "
            f"({row['combined_pct']:.1f}%), Semantic {row['semantic_passed']}/{row['semantic_total']}, "
            f"P@3={row['precision_at_3_micro_pct']:.1f}%, R@3={row['recall_at_3_pct']:.1f}%, "
            f"MRR@3={row['mrr_at_3']:.3f}, Mean={row['latency']['mean_ms']:.1f}ms"
        )
    adv = report["advanced_retrieval"]
    print(
        f"3. Retrieval Nâng cao: {adv['passed']}/{adv['total']} "
        f"(sort={adv['sort_passed']}/{adv['sort_total']}, "
        f"soft_pref={adv['soft_pref_passed']}/{adv['soft_pref_total']}, "
        f"compare={adv['compare_passed']}/{adv['compare_total']})"
    )
    kn = report["knowledge_retrieval"]
    if kn["available"]:
        print(
            f"4. Knowledge Retrieval (advisory_knowledge): Hit@4={kn['hit_at_4']}/{kn['positive_total']} "
            f"({kn['hit_at_4_pct']:.1f}%), MRR@4={kn['mrr_at_4']:.3f}, "
            f"Negative Reject={kn['negative_rejected']}/{kn['negative_total']}"
        )
    else:
        print("4. Knowledge Retrieval: SKIPPED (chưa có collection advisory_knowledge).")
    print(f"Đã lưu JSON chi tiết: {output_json}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m product_advisor evaluate",
        description="Đánh giá retrieval cục bộ, Ablation Study hoặc Query Understanding.",
    )
    parser.add_argument(
        "--qu",
        action="store_true",
        help="Chạy bộ đánh giá 40 câu cho tầng Query Understanding.",
    )
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="Chạy Ablation Study 3 cấu hình + Retrieval nâng cao + Knowledge Retrieval (0 request LLM).",
    )
    parser.add_argument(
        "--output-json",
        default=str(DEFAULT_ABLATION_JSON),
        help="Đường dẫn lưu JSON kết quả khi chạy --ablation.",
    )
    args = parser.parse_args(argv)
    if args.qu:
        return run_qu_evaluation()
    if args.ablation:
        out_path = Path(args.output_json)
        report = run_ablation_evaluation(output_json=out_path)
        _print_ablation_summary(report, out_path)
        return 0

    """Chạy 30 câu qua embedding và ChromaDB nhưng không khởi tạo DeepSeek."""
    questions = load_questions()
    collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(
        COLLECTION_NAME
    )
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    filter_passed = 0
    semantic_passed = 0
    semantic_total = 0
    semantic_relevant_products = 0
    semantic_retrieved_products = 0
    expected_deepseek_requests = 0

    for number, question, expected_has_results, expected_ids in questions:
        where = extract_filter(question)
        products = retrieve_products(
            collection=collection,
            embedding_model=embedding_model,
            question=question,
            where=where,
        )

        availability_ok = bool(products) == expected_has_results
        hard_filter_ok = all(
            matches_filter(where, product["metadata"]) for product in products
        )
        filter_status = availability_ok and hard_filter_ok
        filter_passed += int(filter_status)
        expected_deepseek_requests += int(bool(products))

        relevant_count, semantic_status = evaluate_semantic_retrieval(
            products,
            expected_ids,
        )
        if semantic_status is not None:
            semantic_total += 1
            semantic_passed += int(semantic_status)
            semantic_relevant_products += relevant_count
            semantic_retrieved_products += len(products)

        models = [product["metadata"]["model"] for product in products]
        filter_label = "ĐẠT" if filter_status else "LỖI"
        semantic_label = ""
        if semantic_status is not None:
            semantic_result = "ĐẠT" if semantic_status else "CHƯA ĐẠT"
            semantic_label = (
                f" | semantic {relevant_count}/{len(products)} {semantic_result}"
            )
        print(
            f"{number:02d}. filter {filter_label}{semantic_label} "
            f"| {len(products)} kết quả | {models}"
        )

    print(f"\nFilter/khả dụng: {filter_passed}/{len(questions)} câu đạt")
    print(f"Semantic top 3: {semantic_passed}/{semantic_total} câu đạt")
    if semantic_retrieved_products:
        precision_at_3 = (
            semantic_relevant_products / semantic_retrieved_products * 100
        )
        print(
            "Precision@3 semantic: "
            f"{semantic_relevant_products}/{semantic_retrieved_products} "
            f"= {precision_at_3:.1f}%"
        )
    print(
        "Số request DeepSeek nếu chạy end-to-end: "
        f"{expected_deepseek_requests}"
    )
    return 0


if __name__ == "__main__":
    main()
