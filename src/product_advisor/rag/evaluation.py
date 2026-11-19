"""Đánh giá filter và retrieval cục bộ, không gọi DeepSeek API."""

from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from product_advisor.config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL, PROJECT_ROOT
from product_advisor.rag.filters import extract_filter
from product_advisor.rag.retrieval import retrieve_products

EVALUATION_FILE = PROJECT_ROOT / "docs" / "evaluation" / "rag.md"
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


def main(argv: list[str] | None = None) -> int:
    if argv:
        raise SystemExit("Lệnh evaluate không nhận thêm tham số.")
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
