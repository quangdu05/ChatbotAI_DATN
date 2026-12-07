"""Truy xuất và rerank sản phẩm từ vector store."""

from __future__ import annotations

from collections.abc import Sequence
import re

from sentence_transformers import SentenceTransformer

from product_advisor.rag.filters import expand_retrieval_query
from product_advisor.rag.query_understanding import detect_sort_by


MAX_RESULTS = 3
RERANK_CANDIDATE_COUNT = 20


def _has_gaming_intent(question: str) -> bool:
    """Nhận biết câu hỏi nói rõ nhu cầu chơi game, có hoặc không có dấu."""
    return bool(
        re.search(r"\b(?:chơi\s+game|choi\s+game|gaming|game)\b", question.casefold())
    )


def _has_battery_intent(question: str) -> bool:
    """Nhận biết nhu cầu về pin mà không biến nó thành filter cứng."""
    return bool(re.search(r"\b(?:pin|battery)\b", question.casefold()))


def _positive_number(value: object) -> float:
    """Trả về số dương hợp lệ từ metadata; 0 hay dữ liệu lỗi là chưa biết."""
    if isinstance(value, bool):
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return number if number > 0 else 0.0


def _recommended_for_text(document: str) -> str:
    """Lấy riêng phần 'Phù hợp cho' để không nhầm câu cảnh báo là đề xuất."""
    match = re.search(
        r"Phù hợp cho:\s*(.*?)(?=\s*Mô tả:|$)",
        document,
        flags=re.IGNORECASE | re.DOTALL,
    )
    return match.group(1).casefold() if match else ""


def rerank_products(
    question: str,
    products: list[dict],
    limit: int,
    *,
    sort_by: str | None = None,
    soft_preferences: Sequence[str] | None = None,
) -> list[dict]:
    """Xếp lại một số intent có bằng chứng trực tiếp trong dữ liệu hoặc tiêu chí sắp xếp.

    Filter ChromaDB đã chạy trước khi vào hàm này. Với intent không được hỗ trợ,
    giữ nguyên thứ tự vector để không giả định thêm về sản phẩm.
    """
    if limit <= 0 or not products:
        return []

    effective_sort = sort_by or detect_sort_by(question)
    if effective_sort:
        ranked_sort = []
        for original_rank, product in enumerate(products):
            metadata = product.get("metadata", {}) or {}
            price = _positive_number(metadata.get("price_vnd"))
            weight = _positive_number(metadata.get("weight_kg"))
            runtime_hours = _positive_number(metadata.get("battery_min_h"))
            capacity_mah = _positive_number(metadata.get("battery_mah"))
            charging_w = _positive_number(metadata.get("charging_w"))
            camera_mp = _positive_number(metadata.get("camera_mp"))

            if effective_sort == "price_asc":
                key: tuple = (0 if price > 0 else 1, price, original_rank)
            elif effective_sort == "price_desc":
                key = (0 if price > 0 else 1, -price, original_rank)
            elif effective_sort == "weight_asc":
                key = (0 if weight > 0 else 1, weight, original_rank)
            elif effective_sort == "battery_desc":
                key = (-runtime_hours, -capacity_mah, original_rank)
            elif effective_sort == "charging_desc":
                key = (0 if charging_w > 0 else 1, -charging_w, original_rank)
            elif effective_sort == "camera_desc":
                key = (0 if camera_mp > 0 else 1, -camera_mp, original_rank)
            else:
                key = (original_rank,)
            ranked_sort.append((key, product))

        ranked_sort.sort(key=lambda item: item[0])
        return [item[1] for item in ranked_sort[:limit]]

    prefs = set(soft_preferences or ())
    gaming_intent = _has_gaming_intent(question) or ("gaming" in prefs)
    battery_intent = _has_battery_intent(question) or ("battery" in prefs)
    lightweight_intent = "lightweight" in prefs
    fast_charging_intent = "fast_charging" in prefs

    if not (gaming_intent or battery_intent or lightweight_intent or fast_charging_intent):
        return products[:limit]

    ranked = []
    for original_rank, product in enumerate(products):
        document = product.get("document", "")
        metadata = product.get("metadata", {}) or {}
        recommended_for = _recommended_for_text(document)

        if gaming_intent:
            positive_gaming = "chơi game" in recommended_for or "choi game" in recommended_for
            score = 1 if positive_gaming else 0
            ranked.append((-score, original_rank, product))
            continue

        if battery_intent:
            runtime_hours = _positive_number(metadata.get("battery_min_h"))
            capacity_mah = _positive_number(metadata.get("battery_mah"))
            student_use = "học tập" in recommended_for or "sinh viên" in recommended_for
            long_battery = "pin lâu" in recommended_for or "pin rất lớn" in recommended_for
            ranked.append(
                (
                    -int(student_use and long_battery),
                    -runtime_hours,
                    -int(long_battery),
                    -capacity_mah,
                    original_rank,
                    product,
                )
            )
            continue

        if lightweight_intent:
            weight = _positive_number(metadata.get("weight_kg"))
            ranked.append((0 if weight > 0 else 1, weight, original_rank, product))
            continue

        charging_w = _positive_number(metadata.get("charging_w"))
        ranked.append((0 if charging_w > 0 else 1, -charging_w, original_rank, product))

    ranked.sort(key=lambda item: item[:-1])
    return [item[-1] for item in ranked[:limit]]


def retrieve_products(
    collection,
    embedding_model: SentenceTransformer,
    question: str,
    where: dict | None = None,
    max_results: int = MAX_RESULTS,
    *,
    expanded_query: str | None = None,
    sort_by: str | None = None,
    soft_preferences: Sequence[str] | None = None,
) -> list[dict]:
    """Lấy các sản phẩm đúng filter rồi xếp hạng theo độ gần ngữ nghĩa."""
    retrieval_question = (
        expanded_query.strip()
        if expanded_query and expanded_query.strip()
        else expand_retrieval_query(question)
    )
    query_vector = embedding_model.encode(
        [f"query: {retrieval_question}"],
        normalize_embeddings=True,
    ).tolist()

    candidate_count = max(max_results, RERANK_CANDIDATE_COUNT)
    query_args = {
        "query_embeddings": query_vector,
        "n_results": candidate_count,
        "include": ["documents", "metadatas"],
    }
    if where:
        query_args["where"] = where

    results = collection.query(**query_args)
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]

    products = [
        {"document": document, "metadata": metadata or {}}
        for document, metadata in zip(documents, metadatas)
    ]
    return rerank_products(
        question,
        products,
        max_results,
        sort_by=sort_by,
        soft_preferences=soft_preferences,
    )

