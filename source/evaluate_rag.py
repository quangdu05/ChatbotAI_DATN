"""Đánh giá filter và retrieval cục bộ, không gọi Gemini API."""

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from source.query import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    extract_filter,
    retrieve_products,
)

EVALUATION_FILE = Path(__file__).resolve().parents[1] / "BO_DANH_GIA_RAG.md"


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
    if operator == "$lt":
        return actual < expected
    if operator == "$lte":
        return actual <= expected
    if operator == "$gt":
        return actual > expected
    if operator == "$gte":
        return actual >= expected
    raise ValueError(f"Toán tử chưa được hỗ trợ: {operator}")


def load_questions() -> list[tuple[int, str, bool]]:
    """Đọc câu hỏi và trạng thái có/không kết quả từ bảng Markdown."""
    questions = []
    for line in EVALUATION_FILE.read_text(encoding="utf-8").splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells and cells[0].isdigit():
            number = int(cells[0])
            question = cells[1].strip("`")
            expected_has_results = not cells[3].startswith("Không")
            questions.append((number, question, expected_has_results))
    return questions


def main() -> None:
    """Chạy 30 câu qua embedding và ChromaDB nhưng không khởi tạo Gemini."""
    questions = load_questions()
    collection = chromadb.PersistentClient(path=str(CHROMA_DIR)).get_collection(
        COLLECTION_NAME
    )
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    passed = 0
    expected_gemini_requests = 0

    for number, question, expected_has_results in questions:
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
        status = availability_ok and hard_filter_ok
        passed += int(status)
        expected_gemini_requests += int(bool(products))

        models = [product["metadata"]["model"] for product in products]
        label = "ĐẠT" if status else "LỖI"
        print(f"{number:02d}. {label} | {len(products)} kết quả | {models}")

    print(f"\nTổng kết local: {passed}/{len(questions)} câu đạt")
    print(
        "Số request Gemini nếu chạy end-to-end: "
        f"{expected_gemini_requests}"
    )


if __name__ == "__main__":
    main()
