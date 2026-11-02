import chromadb
import re
from pathlib import Path
from sentence_transformers import SentenceTransformer

# Mở database đã tồn tại, không nạp lại CSV.
CHROMA_DIR = Path(__file__).resolve().parents[1] / "chroma_db"
COLLECTION_NAME = "product_catalog"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

# Phần số tiền dùng chung cho bốn cách so sánh giá.
PRICE_VALUE_PATTERN = r"(\d+(?:[.,]\d+)?)\s*(triệu|trieu|tr|m|vnd|đ)"


def price_match_to_vnd(match: re.Match) -> int:
    """Đổi phần số tiền regex tìm được thành số nguyên VND."""
    price = float(match.group(1).replace(",", "."))
    unit = match.group(2)
    if unit in {"triệu", "trieu", "tr", "m"}:
        return int(price * 1_000_000)
    return int(price)


def extract_filter(question: str) -> dict | None:
    """Tách category và ngân sách đơn giản từ câu hỏi tiếng Việt.

    Ví dụ: "laptop cho sinh viên dưới 15 triệu" sẽ tạo điều kiện
    category=laptop và price_vnd<15000000. Những yêu cầu phức tạp hơn sẽ
    được bổ sung dần hoặc do LLM xử lý ở giai đoạn sau.
    """
    text = question.lower()
    conditions = []

    # Chỉ thêm category khi người dùng nói rõ loại sản phẩm.
    if "laptop" in text or "máy tính xách tay" in text:
        conditions.append({"category": {"$eq": "laptop"}})
    elif "điện thoại" in text or "dien thoai" in text or "smartphone" in text:
        conditions.append({"category": {"$eq": "smartphone"}})

    # Mỗi cách diễn đạt ánh xạ sang đúng một toán tử của ChromaDB.
    # Kiểm tra <= và >= trước < và > để không nhận nhầm toán tử có dấu bằng.
    price_patterns = [
        ("$lte", r"(?:không quá|khong qua|tối đa|toi da|<=)\s*"),
        ("$gte", r"(?:ít nhất|it nhat|từ|tu|>=)\s*"),
        ("$lt", r"(?:dưới|duoi|<(?!=))\s*"),
        ("$gt", r"(?:trên|tren|hơn|hon|>(?!=))\s*"),
    ]

    for operator, prefix_pattern in price_patterns:
        price_match = re.search(prefix_pattern + PRICE_VALUE_PATTERN, text)
        if price_match:
            conditions.append(
                {"price_vnd": {operator: price_match_to_vnd(price_match)}}
            )
            break

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def main() -> None:
    """Mở ChromaDB và chạy chương trình hỏi đáp tương tác."""
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name=COLLECTION_NAME)

    # Tải model từ cache local; không tải lại dữ liệu CSV.
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    while True:
        question = input("\nNhập câu hỏi (gõ exit để thoát): ")

        if question.lower() == "exit":
            break

        # Biến câu hỏi thành vector.
        query_vector = embedding_model.encode(
            [f"query: {question}"],
            normalize_embeddings=True,
        ).tolist()

        # Lọc cứng category/giá trước, sau đó xếp hạng theo ngữ nghĩa.
        where = extract_filter(question)
        if where:
            print(f"Điều kiện lọc: {where}")

        query_args = {
            "query_embeddings": query_vector,
            "n_results": 3,
        }
        if where:
            query_args["where"] = where

        results = collection.query(**query_args)

        if not results["metadatas"][0]:
            print("Không có sản phẩm nào thỏa điều kiện lọc.")
            continue

        for index, metadata in enumerate(results["metadatas"][0], start=1):
            print(
                f"{index}. {metadata['brand']} {metadata['model']} "
                f"- {metadata['price_display_vnd']} VND"
            )


if __name__ == "__main__":
    main()
