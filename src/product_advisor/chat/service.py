"""Dịch vụ hỏi đáp tương tác trên terminal."""

from __future__ import annotations

import chromadb
from sentence_transformers import SentenceTransformer

from product_advisor.config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL
from product_advisor.llm.deepseek import create_deepseek_client, generate_answer
from product_advisor.rag.filters import extract_filter
from product_advisor.rag.retrieval import retrieve_products


def print_products(products: list[dict]) -> None:
    """In danh sách truy xuất để vẫn xem được kết quả nếu DeepSeek gặp lỗi."""
    print("\nSản phẩm được truy xuất:")
    for index, product in enumerate(products, start=1):
        metadata = product["metadata"]
        print(
            f"{index}. {metadata['brand']} {metadata['model']} "
            f"- {metadata['price_display_vnd']} VND"
        )


def make_answer_cache_key(question: str, products: list[dict]) -> tuple:
    """Tạo khóa cache để câu hỏi lặp lại không tiêu thêm request DeepSeek."""
    product_versions = tuple(
        (
            product["metadata"].get("id"),
            product["metadata"].get("price_vnd"),
        )
        for product in products
    )
    return question.strip().casefold(), product_versions


def main(argv: list[str] | None = None) -> int:
    """Mở ChromaDB và chạy chương trình hỏi đáp tương tác."""
    if argv:
        raise SystemExit("Lệnh chat không nhận thêm tham số.")
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma_client.get_collection(name=COLLECTION_NAME)

    # Tải model từ cache local; không tải lại dữ liệu CSV.
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    try:
        deepseek_client = create_deepseek_client()
        deepseek_config_error = None
    except ValueError as error:
        deepseek_client = None
        deepseek_config_error = str(error)

    # Cache chỉ tồn tại trong phiên chạy hiện tại, không làm thay đổi ChromaDB.
    answer_cache = {}

    while True:
        question = input("\nNhập câu hỏi (gõ exit để thoát): ")

        if question.lower() == "exit":
            break

        # Lọc cứng category/giá trước, sau đó xếp hạng theo ngữ nghĩa.
        where = extract_filter(question)
        if where:
            print(f"Điều kiện lọc: {where}")

        products = retrieve_products(
            collection=collection,
            embedding_model=embedding_model,
            question=question,
            where=where,
        )

        if not products:
            print("Không tìm thấy sản phẩm phù hợp với điều kiện của bạn.")
            continue

        print_products(products)

        if deepseek_client is None:
            print(f"\nKhông thể gọi DeepSeek: {deepseek_config_error}")
            continue

        cache_key = make_answer_cache_key(question, products)
        if cache_key in answer_cache:
            print(f"\nTư vấn từ cache (không gọi API):\n{answer_cache[cache_key]}")
            continue

        try:
            answer = generate_answer(
                client=deepseek_client,
                question=question,
                products=products,
            )
            answer_cache[cache_key] = answer
            print(f"\nTư vấn từ DeepSeek:\n{answer}")
        except Exception as error:
            print(
                "\nKhông thể tạo câu tư vấn từ DeepSeek "
                f"({type(error).__name__}): {error}"
            )
    return 0


if __name__ == "__main__":
    main()

