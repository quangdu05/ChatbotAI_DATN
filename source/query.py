import chromadb
from sentence_transformers import SentenceTransformer

# Mở database đã tồn tại, không nạp lại CSV.
client = chromadb.PersistentClient(path="chroma_db")

# Lấy collection đã tạo trước đó.
collection = client.get_collection(name="product_catalog")

# Tải model từ cache local; không tải lại từ Internet.
embedding_model = SentenceTransformer("intfloat/multilingual-e5-small")

while True:
    question = input("\nNhập câu hỏi (gõ exit để thoát): ")

    if question.lower() == "exit":
        break

    # Biến câu hỏi thành vector.
    query_vector = embedding_model.encode(
        [f"query: {question}"],
        normalize_embeddings=True,
    ).tolist()

    # Chỉ tìm dữ liệu đã có trong ChromaDB.
    results = collection.query(
        query_embeddings=query_vector,
        n_results=3,
    )

    for index, metadata in enumerate(results["metadatas"][0], start=1):
        print(
            f"{index}. {metadata['brand']} {metadata['model']} "
            f"- {metadata['estimated_price_vnd']} VND"
        )