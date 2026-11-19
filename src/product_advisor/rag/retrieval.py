"""Truy xuất và rerank sản phẩm từ vector store."""

from __future__ import annotations

import re

from sentence_transformers import SentenceTransformer

from product_advisor.rag.filters import expand_retrieval_query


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


def rerank_products(question: str, products: list[dict], limit: int) -> list[dict]:
    """Xếp lại một số intent có bằng chứng trực tiếp trong dữ liệu đã index.

    Filter ChromaDB đã chạy trước khi vào hàm này. Với intent không được hỗ trợ,
    giữ nguyên thứ tự vector để không giả định thêm về sản phẩm.
    """
    if limit <= 0 or not products:
        return []

    gaming_intent = _has_gaming_intent(question)
    battery_intent = _has_battery_intent(question)
    if not gaming_intent and not battery_intent:
        return products[:limit]

    ranked = []
    for original_rank, product in enumerate(products):
        document = product.get("document", "")
        metadata = product.get("metadata", {}) or {}
        recommended_for = _recommended_for_text(document)

        if gaming_intent:
            # Chỉ nâng tài liệu ghi rõ "chơi game" trong phần đề xuất. Một câu
            # phủ định ở phần lời khuyên không bao giờ được coi là bằng chứng.
            positive_gaming = "chơi game" in recommended_for or "choi game" in recommended_for
            score = 1 if positive_gaming else 0
            ranked.append((-score, original_rank, product))
            continue

        # "Pin lâu" được xếp theo thời lượng công bố (nếu có), sau đó đến dung
        # lượng pin. Không dùng giá, RAM hoặc suy đoán khả năng sử dụng.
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

    ranked.sort(key=lambda item: item[:-1])
    return [item[-1] for item in ranked[:limit]]


def retrieve_products(
    collection,
    embedding_model: SentenceTransformer,
    question: str,
    where: dict | None = None,
    max_results: int = MAX_RESULTS,
) -> list[dict]:
    """Lấy các sản phẩm đúng filter rồi xếp hạng theo độ gần ngữ nghĩa."""
    retrieval_question = expand_retrieval_query(question)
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
    return rerank_products(question, products, max_results)

