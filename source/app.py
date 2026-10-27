# Import module chuẩn của Python để đọc dữ liệu từ file CSV.
import csv
# Import Path để tạo đường dẫn file/thư mục an toàn trên Windows, macOS và Linux.
from pathlib import Path

# Import kiểu dữ liệu Document của LangChain: gồm page_content và metadata.
from langchain_core.documents import Document
# Import text splitter; hiện giữ lại để dùng cho Markdown/PDF ở giai đoạn sau.
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Lấy thư mục gốc project từ vị trí file app.py, sau đó trỏ tới thư mục data.
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


# Định nghĩa hàm nhận đường dẫn data và trả về danh sách Document cho RAG.
def load_csv_documents(data_dir: Path) -> list[Document]:
    # Mô tả ngắn: mỗi hàng sản phẩm trong CSV sẽ trở thành một Document.
    """Create one RAG Document for each product row in every CSV file."""
    # Khởi tạo danh sách rỗng để lưu các Document sau khi đọc dữ liệu.
    documents = []

    # Tìm tất cả file có đuôi .csv, kể cả trong các thư mục con của data.
    for csv_file in data_dir.rglob("*.csv"):
        # Mở CSV với utf-8-sig để đọc đúng cả file có BOM UTF-8; newline="" là cách đọc CSV chuẩn.
        with csv_file.open(encoding="utf-8-sig", newline="") as file:
            # DictReader biến mỗi hàng CSV thành dictionary: tên cột -> giá trị của hàng đó.
            for row in csv.DictReader(file):
                # Lấy cột rag_document, bỏ khoảng trắng đầu/cuối; nếu cột không có thì dùng chuỗi rỗng.
                content = (row.get("rag_document") or "").strip()
                # Bỏ qua hàng không có nội dung dùng cho RAG.
                if not content:
                    continue

                # Tạo metadata: thông tin phụ để truy vết và lọc kết quả sau này.
                metadata = {
                    # Lưu file nguồn của document.
                    "source": str(csv_file),
                    # Lưu mã sản phẩm.
                    "id": row.get("id", ""),
                    # Lưu loại sản phẩm, ví dụ laptop hoặc smartphone.
                    "category": row.get("category", ""),
                    # Lưu hãng sản xuất.
                    "brand": row.get("brand", ""),
                    # Lưu tên model sản phẩm.
                    "model": row.get("model", ""),
                    # Lưu giá ước tính để về sau có thể lọc theo ngân sách.
                    "estimated_price_vnd": row.get("estimated_price_vnd", ""),
                }
                # Tạo Document: page_content được embedding, metadata đi kèm để lọc/hiển thị.
                documents.append(Document(page_content=content, metadata=metadata))

    # Trả về toàn bộ document của tất cả file CSV đã tìm được.
    return documents


# Gọi hàm ở trên để nạp dữ liệu CSV từ thư mục data.
docs = load_csv_documents(DATA_DIR)

# Danh sách separator dự kiến dùng khi xử lý tài liệu Markdown trong tương lai.
MARKDOWN_SEPARATORS = [
    # Mẫu heading Markdown (# đến ######); chỉ là separator dự kiến, hiện chưa được dùng để split docs.
    "\n#{1,6}",
    # Mẫu bắt đầu code block Markdown.
    "```\n",
    # Mẫu đường phân cách gồm nhiều dấu ***.
    "\n\\*\\*\\*+\n",
    # Mẫu đường phân cách gồm dấu ---.
    "\n---+\n",
    # Dòng này đang lặp lại separator --- ở trên; có thể xóa khi bạn bắt đầu dùng Markdown.
    "\n---+\n",
    # Ưu tiên tách tại hai dòng xuống hàng liên tiếp (một đoạn văn mới).
    "\n\n",
    # Nếu chưa đủ, tách tại một dòng xuống hàng.
    "\n",
    # Nếu vẫn chưa đủ, tách tại dấu cách.
    " ",
    # Phương án cuối: tách theo từng ký tự để luôn giới hạn được kích thước chunk.
    "",
]


# Tạo splitter, nhưng chưa gọi split_documents() vì product CSV hiện không cần chia nhỏ.
text_splitter = RecursiveCharacterTextSplitter(
    # Mỗi chunk tối đa khoảng 900 ký tự.
    chunk_size=900,
    # Hai chunk liền kề sẽ lặp lại 100 ký tự để tránh mất ngữ cảnh ở ranh giới.
    chunk_overlap=100,
    # Thêm vị trí ký tự bắt đầu của chunk vào metadata khi splitter được sử dụng.
    add_start_index=True,
    # Loại khoảng trắng thừa đầu/cuối mỗi chunk.
    strip_whitespace=True,
    # Đưa danh sách separator ở trên cho splitter.
    separators=MARKDOWN_SEPARATORS,
)




# In số product document đã nạp để kiểm tra nhanh dữ liệu.
print(f"Loaded {len(docs)} product documents.")
# Chỉ in document đầu tiên nếu danh sách không rỗng.
if docs:
    # In cả page_content và metadata của product đầu tiên để quan sát cấu trúc Document.
    print(docs[0])

import chromadb

# Import model E5 đã tải ở bước trước.
from sentence_transformers import SentenceTransformer


# Thư mục lưu vector database trên máy.
CHROMA_DIR = "chroma_db"

# Tải model embedding từ cache máy.
embedding_model = SentenceTransformer("intfloat/multilingual-e5-small")

# E5 yêu cầu tiền tố "passage: " cho dữ liệu sản phẩm.
product_texts = [f"passage: {doc.page_content}" for doc in docs]

# Tạo vector cho toàn bộ sản phẩm.
product_vectors = embedding_model.encode(
    product_texts,
    normalize_embeddings=True,
).tolist()

# Tạo database local trong thư mục chroma_db.
client = chromadb.PersistentClient(path=CHROMA_DIR)

# Tạo hoặc lấy collection tên product_catalog.
collection = client.get_or_create_collection(name="product_catalog")

# Lưu document, metadata và vector vào ChromaDB.
collection.upsert(
    ids=[doc.metadata["id"] for doc in docs],
    documents=[doc.page_content for doc in docs],
    metadatas=[doc.metadata for doc in docs],
    embeddings=product_vectors,
)

print("Đã lưu sản phẩm vào ChromaDB.")

#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~