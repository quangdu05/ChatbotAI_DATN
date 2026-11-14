import chromadb
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

# Mở database đã tồn tại, không nạp lại CSV.
CHROMA_DIR = Path(__file__).resolve().parents[1] / "chroma_db"
COLLECTION_NAME = "product_catalog"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Đọc API key và tên model từ file .env ở thư mục gốc của project.
load_dotenv(PROJECT_DIR / ".env")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash").strip()
MAX_RESULTS = 3
BATTERY_QUERY_EXPANSION = "long battery life large battery battery capacity"

# Tên chuẩn phải khớp chính xác metadata brand đang lưu trong ChromaDB.
SUPPORTED_BRANDS = {
    "acer": "Acer",
    "apple": "Apple",
    "asus": "ASUS",
    "dell": "Dell",
    "framework": "Framework",
    "gigabyte": "Gigabyte",
    "google": "Google",
    "hp": "HP",
    "honor": "HONOR",
    "huawei": "Huawei",
    "lenovo": "Lenovo",
    "microsoft": "Microsoft",
    "msi": "MSI",
    "nothing": "Nothing",
    "oneplus": "OnePlus",
    "oppo": "OPPO",
    "realme": "realme",
    "redmagic": "REDMAGIC",
    "samsung": "Samsung",
    "vivo": "vivo",
    "xiaomi": "Xiaomi",
}

# Các phần regex dùng chung cho giá một đầu và khoảng giá.
PRICE_NUMBER_PATTERN = r"\d+(?:[.,]\d+)?"
PRICE_UNIT_PATTERN = r"(?:triệu|trieu|tr|m|vnd|đ)"
PRICE_VALUE_PATTERN = rf"({PRICE_NUMBER_PATTERN})\s*({PRICE_UNIT_PATTERN})"
PRICE_RANGE_PATTERN = (
    rf"(?:từ|tu)\s*({PRICE_NUMBER_PATTERN})\s*({PRICE_UNIT_PATTERN})?"
    rf"\s*(?:đến|den)\s*({PRICE_NUMBER_PATTERN})\s*({PRICE_UNIT_PATTERN})"
)
RAM_PATTERNS = (
    r"\bram\s*:?\s*(\d+)\s*gb\b",
    r"\b(\d+)\s*gb\s*ram\b",
)
STORAGE_KEYWORD_PATTERN = r"(?:ssd|bộ nhớ|bo nho|dung lượng|dung luong|storage)"
STORAGE_PATTERNS = (
    rf"(?<!\w){STORAGE_KEYWORD_PATTERN}\s*:?\s*(\d+)\s*(gb|tb)\b",
    rf"\b(\d+)\s*(gb|tb)\s*{STORAGE_KEYWORD_PATTERN}(?!\w)",
)


def price_value_to_vnd(value: str, unit: str) -> int:
    """Đổi một số tiền và đơn vị đã tách thành số nguyên VND."""
    price = float(value.replace(",", "."))
    if unit in {"triệu", "trieu", "tr", "m"}:
        return int(price * 1_000_000)
    return int(price)


def price_match_to_vnd(match: re.Match) -> int:
    """Đổi phần số tiền regex tìm được thành số nguyên VND."""
    return price_value_to_vnd(match.group(1), match.group(2))


def extract_exact_ram_gb(text: str) -> int | None:
    """Lấy dung lượng RAM khi câu hỏi ghi rõ từ RAM."""
    for pattern in RAM_PATTERNS:
        match = re.search(pattern, text)
        if match:
            return int(match.group(1))
    return None


def extract_exact_storage_gb(text: str) -> int | None:
    """Lấy dung lượng lưu trữ khi có SSD, bộ nhớ, dung lượng hoặc storage."""
    for pattern in STORAGE_PATTERNS:
        match = re.search(pattern, text)
        if match:
            value = int(match.group(1))
            return value * 1024 if match.group(2) == "tb" else value
    return None


def extract_filter(question: str) -> dict | None:
    """Tách category, hãng, giá, RAM và bộ nhớ từ câu hỏi tiếng Việt.

    Ví dụ: "laptop cho sinh viên dưới 15 triệu" sẽ tạo điều kiện
    category=laptop và price_vnd<15000000. Khoảng giá tạo hai cận
    inclusive; RAM và bộ nhớ chỉ được lọc khi câu hỏi ghi rõ từ khóa.
    """
    text = question.casefold()
    conditions = []

    # Chỉ thêm category khi người dùng nói rõ loại sản phẩm.
    if "laptop" in text or "máy tính xách tay" in text:
        conditions.append({"category": {"$eq": "laptop"}})
    elif "điện thoại" in text or "dien thoai" in text or "smartphone" in text:
        conditions.append({"category": {"$eq": "smartphone"}})

    # So khớp không phân biệt hoa/thường nhưng trả về đúng tên hãng trong metadata.
    for brand_key, canonical_brand in SUPPORTED_BRANDS.items():
        if re.search(rf"(?<!\w){re.escape(brand_key)}(?!\w)", text):
            conditions.append({"brand": {"$eq": canonical_brand}})
            break

    # Khoảng giá phải được nhận dạng trước từ đơn lẻ để tạo đủ hai cận.
    price_range_match = re.search(PRICE_RANGE_PATTERN, text)
    if price_range_match:
        lower_unit = price_range_match.group(2) or price_range_match.group(4)
        lower_price = price_value_to_vnd(
            price_range_match.group(1),
            lower_unit,
        )
        upper_price = price_value_to_vnd(
            price_range_match.group(3),
            price_range_match.group(4),
        )
        conditions.extend(
            [
                {"price_vnd": {"$gte": lower_price}},
                {"price_vnd": {"$lte": upper_price}},
            ]
        )

    # Mỗi cách diễn đạt ánh xạ sang đúng một toán tử của ChromaDB.
    # Kiểm tra <= và >= trước < và > để không nhận nhầm toán tử có dấu bằng.
    price_patterns = [
        ("$lte", r"(?:không quá|khong qua|tối đa|toi da|<=)\s*"),
        ("$gte", r"(?:ít nhất|it nhat|từ|tu|>=)\s*"),
        ("$lt", r"(?:dưới|duoi|<(?!=))\s*"),
        ("$gt", r"(?:trên|tren|hơn|hon|>(?!=))\s*"),
    ]

    if not price_range_match:
        for operator, prefix_pattern in price_patterns:
            price_match = re.search(prefix_pattern + PRICE_VALUE_PATTERN, text)
            if price_match:
                conditions.append(
                    {"price_vnd": {operator: price_match_to_vnd(price_match)}}
                )
                break

    # Chỉ nhận con số có từ khóa rõ ràng để không nhầm pin, camera hoặc màn hình.
    ram_gb = extract_exact_ram_gb(text)
    if ram_gb is not None:
        conditions.append({"ram_gb": {"$eq": ram_gb}})

    storage_gb = extract_exact_storage_gb(text)
    if storage_gb is not None:
        conditions.append({"storage_gb": {"$eq": storage_gb}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def expand_retrieval_query(question: str) -> str:
    """Thêm từ khóa tiếng Anh cho intent pin để khớp dữ liệu tiếng Anh."""
    normalized_question = question.casefold()
    has_battery_intent = re.search(
        r"\b(?:pin|battery)\b",
        normalized_question,
    )
    if not has_battery_intent or BATTERY_QUERY_EXPANSION in normalized_question:
        return question

    base_question = question.strip().rstrip(".!?")
    return f"{base_question}. {BATTERY_QUERY_EXPANSION}"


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

    query_args = {
        "query_embeddings": query_vector,
        "n_results": max_results,
        "include": ["documents", "metadatas"],
    }
    if where:
        query_args["where"] = where

    results = collection.query(**query_args)
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]

    return [
        {"document": document, "metadata": metadata or {}}
        for document, metadata in zip(documents, metadatas)
    ]


def build_prompt(question: str, products: list[dict]) -> str:
    """Tạo prompt gồm câu hỏi và dữ liệu sản phẩm đã được ChromaDB chọn."""
    product_sections = []
    for index, product in enumerate(products, start=1):
        metadata = product["metadata"]
        safe_metadata = {
            key: value for key, value in metadata.items() if key != "source"
        }
        product_sections.append(
            "\n".join(
                [
                    f"Sản phẩm {index}:",
                    f"- Metadata: {safe_metadata}",
                    f"- Nội dung: {product['document']}",
                ]
            )
        )

    context = "\n\n".join(product_sections)
    return f"""Bạn là trợ lý tư vấn sản phẩm bằng tiếng Việt.

Quy tắc bắt buộc:
- Chỉ sử dụng thông tin trong phần DỮ LIỆU SẢN PHẨM bên dưới.
- Không tự tạo tên sản phẩm, giá, cấu hình hoặc tính năng.
- Đánh giá lần lượt tất cả sản phẩm được cung cấp, không được bỏ qua sản phẩm nào.
- Với mỗi sản phẩm, ghi rõ "Phù hợp" hoặc "Không ưu tiên" so với nhu cầu trong câu hỏi.
- Nếu sản phẩm không phù hợp nhu cầu, phải cảnh báo ngắn gọn lý do và không trình bày nó như một đề xuất.
- Với sản phẩm phù hợp, giải thích ngắn gọn lý do đề xuất.
- Nếu dữ liệu chưa đủ để kết luận, phải nói rõ điều đó.
- Không thay đổi hoặc bỏ qua giới hạn giá và loại sản phẩm trong câu hỏi.

CÂU HỎI:
{question}

DỮ LIỆU SẢN PHẨM:
{context}

Hãy trả lời rõ ràng, ngắn gọn và bằng tiếng Việt."""


def create_gemini_client() -> genai.Client:
    """Tạo Gemini client và báo lỗi rõ ràng khi chưa có API key."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Thiếu GEMINI_API_KEY trong file .env.")
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=60_000),
    )


def generate_answer(
    client: genai.Client,
    question: str,
    products: list[dict],
    model_name: str = GEMINI_MODEL,
) -> str:
    """Nhờ Gemini tạo câu tư vấn chỉ từ các sản phẩm đã truy xuất."""
    if not products:
        return "Không tìm thấy sản phẩm phù hợp với điều kiện của bạn."

    response = client.interactions.create(
        model=model_name,
        input=build_prompt(question, products),
        generation_config={"thinking_level": "low"},
    )
    answer = (response.output_text or "").strip()
    if not answer:
        raise RuntimeError("Gemini không trả về nội dung.")
    return answer


def print_products(products: list[dict]) -> None:
    """In danh sách truy xuất để vẫn xem được kết quả nếu Gemini gặp lỗi."""
    print("\nSản phẩm được truy xuất:")
    for index, product in enumerate(products, start=1):
        metadata = product["metadata"]
        print(
            f"{index}. {metadata['brand']} {metadata['model']} "
            f"- {metadata['price_display_vnd']} VND"
        )


def make_answer_cache_key(question: str, products: list[dict]) -> tuple:
    """Tạo khóa cache để câu hỏi lặp lại không tiêu thêm request Gemini."""
    product_versions = tuple(
        (
            product["metadata"].get("id"),
            product["metadata"].get("price_vnd"),
        )
        for product in products
    )
    return question.strip().casefold(), product_versions


def main() -> None:
    """Mở ChromaDB và chạy chương trình hỏi đáp tương tác."""
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma_client.get_collection(name=COLLECTION_NAME)

    # Tải model từ cache local; không tải lại dữ liệu CSV.
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    try:
        gemini_client = create_gemini_client()
        gemini_config_error = None
    except ValueError as error:
        gemini_client = None
        gemini_config_error = str(error)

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

        if gemini_client is None:
            print(f"\nKhông thể gọi Gemini: {gemini_config_error}")
            continue

        cache_key = make_answer_cache_key(question, products)
        if cache_key in answer_cache:
            print(f"\nTư vấn từ cache (không gọi API):\n{answer_cache[cache_key]}")
            continue

        try:
            answer = generate_answer(
                client=gemini_client,
                question=question,
                products=products,
            )
            answer_cache[cache_key] = answer
            print(f"\nTư vấn từ Gemini:\n{answer}")
        except Exception as error:
            print(
                "\nKhông thể tạo câu tư vấn từ Gemini "
                f"({type(error).__name__}): {error}"
            )


if __name__ == "__main__":
    main()
