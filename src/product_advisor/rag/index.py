"""Build the ChromaDB product index from canonical PostgreSQL products.

Script này đọc PostgreSQL, tạo embedding cho từng
sản phẩm bằng model E5, rồi ghi vào ChromaDB với metadata kiểu số để có thể
lọc theo giá, RAM, cân nặng, pin, camera...

Chạy:
    python -m product_advisor index build
"""

import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import chromadb
from chromadb.errors import NotFoundError
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer

from product_advisor.catalog.schema import is_product_indexable, validate_product_rows
from product_advisor.config import (
    CHROMA_DIR,
    CHROMA_SYNC_MARKER,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    KNOWLEDGE_COLLECTION_NAME,
)
from product_advisor.db.repository import load_product_rows


# Lấy thư mục gốc project từ vị trí file build_index.py.
# Số document xử lý trong một lần encode/upsert.
BATCH_SIZE = 64


def first_number(value: object) -> float | None:
    """Trả về số đầu tiên tìm thấy trong một ô CSV, hoặc None nếu không có."""
    match = re.search(r"\d+(?:[.,]\d+)?", str(value))
    if not match:
        return None
    return float(match.group(0).replace(",", "."))


def parse_price_vnd(value: object) -> int:
    """Chuyển '9,500,000' hoặc '9500000' thành số nguyên VND."""
    digits = re.sub(r"[^\d]", "", str(value))
    return int(digits) if digits else 0


def parse_ram_gb(value: object) -> int:
    """Chuyển '16GB', '8GB unified memory' thành 16, 8."""
    number = first_number(value)
    return int(number) if number is not None else 0


def parse_storage_gb(value: object) -> int:
    """Chuyển '512GB SSD', '1TB SSD' thành 512, 1024."""
    text = str(value).upper()
    match = re.search(r"(\d+(?:[.,]\d+)?)\s*(TB|GB)", text)
    if not match:
        return 0

    amount = float(match.group(1).replace(",", "."))
    if match.group(2) == "TB":
        return int(round(amount * 1024))
    return int(round(amount))


def parse_weight_kg(value: object) -> float:
    """Chuyển '1.7 kg' hoặc '282 g' thành kilogram."""
    text = str(value).casefold()
    number = first_number(value)
    if number is None:
        return 0.0
    if re.search(r"\bg\b", text) and not re.search(r"\bkg\b", text):
        return float(number) / 1000
    return float(number)


def parse_battery_min_hours(value: object) -> int:
    """Chuyển '~6 hours', '~10–15 hours', '~1–2 days' thành số giờ tối thiểu."""
    text = str(value).lower().replace("–", "-").replace("—", "-")
    number = first_number(text)
    if number is None:
        return 0
    if "day" in text:
        number *= 24
    return int(round(number))


def parse_camera_mp(value: object) -> int:
    """Chuyển '200MP OIS main camera' thành 200."""
    match = re.search(r"(\d+(?:[.,]\d+)?)\s*MP", str(value), re.IGNORECASE)
    if not match:
        return 0
    return int(round(float(match.group(1).replace(",", "."))))


def parse_battery_mah(value: object) -> int:
    """Chuyển '5000mAh' hoặc '~3227mAh' thành 5000, 3227."""
    match = re.search(r"(\d+(?:[.,]\d+)?)\s*mAh", str(value), re.IGNORECASE)
    if not match:
        return 0
    return int(round(float(match.group(1).replace(",", "."))))


def parse_charging_w(value: object) -> int:
    """Chuyển '67W wired' thành 67; trả về 0 nếu không ghi công suất."""
    match = re.search(r"(\d+(?:[.,]\d+)?)\s*W\b", str(value), re.IGNORECASE)
    if not match:
        return 0
    return int(round(float(match.group(1).replace(",", "."))))


def document_with_current_offer(row: dict) -> str:
    """Keep derived RAG text consistent with the best offer selected by the DB view."""
    content = (row.get("rag_document") or "").strip()
    offer_line = (
        f"Giá tham khảo: {row.get('price_display_vnd', '')} VND "
        f"tại {row.get('price_source_name', '')}."
    )
    if re.search(r"(?im)^Giá tham khảo:.*$", content):
        return re.sub(r"(?im)^Giá tham khảo:.*$", offer_line, content)
    return f"{content}\n{offer_line}".strip()


def rows_to_documents(rows: list[dict], source: str) -> list[Document]:
    """Validate canonical rows và chỉ tạo Document cho sản phẩm còn hàng."""
    documents: dict[str, Document] = {}
    report = validate_product_rows(rows)
    if not report.passed:
        details = "\n".join(
            f"{issue.product_id} | {issue.field}: {issue.message}"
            for issue in report.issues
        )
        raise ValueError(f"Canonical data chưa đạt schema, không được build index:\n{details}")

    for row in rows:
        if not is_product_indexable(row):
            # Đây là hàm loader dùng cả trong test và CLI. Không in từng dòng
            # để kết quả không phụ thuộc encoding của terminal Windows.
            continue

        content = document_with_current_offer(row)
        if not content:
            continue

        product_id = (row.get("id") or "").strip()

        # Metadata kiểu số là bắt buộc để ChromaDB lọc được bằng $lte/$gte.
        metadata = {
            "source": source,
            "id": product_id,
            "category": (row.get("category") or "").strip(),
            "brand": (row.get("brand") or "").strip(),
            "model": (row.get("model") or "").strip(),
            "price_vnd": parse_price_vnd(row.get("estimated_price_vnd")),
            "price_display_vnd": (row.get("price_display_vnd") or "").strip(),
            "ram_gb": parse_ram_gb(row.get("ram")),
            "storage_gb": parse_storage_gb(row.get("storage")),
            "weight_kg": parse_weight_kg(row.get("weight")),
            "battery_min_h": parse_battery_min_hours(
                row.get("estimated_battery_life")
            ),
            "camera_mp": parse_camera_mp(row.get("camera")),
            "battery_mah": parse_battery_mah(row.get("battery_capacity")),
            "charging_w": parse_charging_w(row.get("charging")),
            "availability_status": row["availability_status"],
            "availability_checked_at": row["availability_checked_at"],
            "price_source_name": row["price_source_name"],
            "price_source_url": row["price_source_url"],
        }

        documents[product_id] = Document(
            page_content=content,
            metadata=metadata,
        )

    return list(documents.values())


def load_database_documents(database_url: str | None = None) -> list[Document]:
    """Đọc nguồn chính PostgreSQL để chuẩn bị rebuild ChromaDB."""
    rows = load_product_rows(database_url)
    return rows_to_documents(rows, "postgresql#products")


def row_to_document(row: dict, source: str = "postgresql#products") -> Document | None:
    """Chuyển một sản phẩm đạt chuẩn thành Document nếu đang còn hàng."""
    docs = rows_to_documents([row], source)
    return docs[0] if docs else None


def touch_chroma_sync_marker(chroma_dir: Path = CHROMA_DIR) -> None:
    """Cập nhật file đánh dấu phiên bản sync để tiến trình chat (Streamlit) tự reload."""
    chroma_dir.mkdir(parents=True, exist_ok=True)
    marker_path = (
        CHROMA_SYNC_MARKER
        if chroma_dir == CHROMA_DIR
        else chroma_dir / CHROMA_SYNC_MARKER.name
    )
    payload = datetime.now(timezone.utc).isoformat()
    handle, temporary_name = tempfile.mkstemp(
        prefix=".sync-",
        suffix=".tmp",
        dir=chroma_dir,
        text=True,
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            file.write(payload)
        os.replace(temporary_name, marker_path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def get_chroma_sync_stamp(chroma_dir: Path = CHROMA_DIR) -> tuple[int, int]:
    """Trả về dấu thời gian thay đổi của ChromaDB để nhận biết bản cập nhật mới."""
    marker_path = (
        CHROMA_SYNC_MARKER
        if chroma_dir == CHROMA_DIR
        else chroma_dir / CHROMA_SYNC_MARKER.name
    )
    sqlite_path = chroma_dir / "chroma.sqlite3"
    marker_ns = marker_path.stat().st_mtime_ns if marker_path.exists() else 0
    sqlite_ns = sqlite_path.stat().st_mtime_ns if sqlite_path.exists() else 0
    return (marker_ns, sqlite_ns)


def _get_or_create_cosine_collection(
    client: chromadb.ClientAPI,
    collection_name: str,
) -> tuple[chromadb.Collection, bool]:
    """Lấy collection cosine hiện có hoặc tạo mới; trả về (collection, recreated)."""
    try:
        existing = client.get_collection(name=collection_name)
        config = existing.configuration_json
        space = config.get("hnsw", {}).get("space") if isinstance(config, dict) else None
        if space == "cosine":
            return existing, False
        client.delete_collection(collection_name)
        print(f"Đã xóa collection cũ '{collection_name}' (hnsw:space={space!r}).")
    except NotFoundError:
        print(f"Chưa có collection '{collection_name}', sẽ tạo mới.")

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    return collection, True


def build_index(
    documents: list[Document],
    model: SentenceTransformer,
    *,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> chromadb.Collection:
    """Đồng bộ toàn bộ document sản phẩm vào ChromaDB tại chỗ (không gãy handle đang mở)."""
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection, _ = _get_or_create_cosine_collection(client, collection_name)

    for start in range(0, len(documents), BATCH_SIZE):
        batch = documents[start : start + BATCH_SIZE]

        # E5 yêu cầu tiền tố "passage: " cho dữ liệu được index.
        texts = [f"passage: {doc.page_content}" for doc in batch]
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        ).tolist()

        collection.upsert(
            ids=[doc.metadata["id"] for doc in batch],
            documents=[doc.page_content for doc in batch],
            metadatas=[doc.metadata for doc in batch],
            embeddings=embeddings,
        )
        print(f"  Đã index {min(start + BATCH_SIZE, len(documents))}/{len(documents)}")

    current_ids = {doc.metadata["id"] for doc in documents}
    existing_ids = set((collection.get(include=[]) or {}).get("ids") or [])
    stale_ids = sorted(existing_ids - current_ids)
    if stale_ids:
        collection.delete(ids=stale_ids)
        print(f"  Đã gỡ {len(stale_ids)} document không còn hợp lệ khỏi '{collection_name}'.")

    touch_chroma_sync_marker(chroma_dir)
    return collection


def sync_single_product(
    row: dict,
    model: SentenceTransformer,
    *,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> str:
    """Đồng bộ ngay 1 sản phẩm lên ChromaDB (upsert nếu in_stock, delete nếu ngừng/hết hàng)."""
    product_id = str(row.get("id") or "").strip()
    if not product_id:
        raise ValueError("Thiếu id sản phẩm khi đồng bộ ChromaDB.")

    document = row_to_document(row)
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection, _ = _get_or_create_cosine_collection(client, collection_name)

    if document is None:
        existing = collection.get(ids=[product_id], include=[])
        if existing and existing.get("ids"):
            collection.delete(ids=[product_id])
        touch_chroma_sync_marker(chroma_dir)
        return "deleted"

    embedding = model.encode(
        [f"passage: {document.page_content}"],
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()
    collection.upsert(
        ids=[product_id],
        documents=[document.page_content],
        metadatas=[document.metadata],
        embeddings=embedding,
    )
    touch_chroma_sync_marker(chroma_dir)
    return "upserted"


def delete_product_from_index(
    product_id: str,
    *,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
) -> None:
    """Gỡ một product_id khỏi ChromaDB nếu đang tồn tại."""
    client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        collection = client.get_collection(name=collection_name)
    except NotFoundError:
        touch_chroma_sync_marker(chroma_dir)
        return
    existing = collection.get(ids=[product_id], include=[])
    if existing and existing.get("ids"):
        collection.delete(ids=[product_id])
    touch_chroma_sync_marker(chroma_dir)


def get_chroma_stats(chroma_dir: Path = CHROMA_DIR) -> dict:
    """Đọc số lượng vector hiện có trong cả catalog sản phẩm lẫn kho cẩm nang."""
    stats = {
        "product_count": 0,
        "knowledge_chunk_count": 0,
        "collections": {},
    }
    if not chroma_dir.exists():
        return stats
    try:
        client = chromadb.PersistentClient(path=str(chroma_dir))
    except Exception:
        return stats

    for key, name in (
        ("product_count", COLLECTION_NAME),
        ("knowledge_chunk_count", KNOWLEDGE_COLLECTION_NAME),
    ):
        try:
            count = int(client.get_collection(name=name).count())
        except Exception:
            count = 0
        stats[key] = count
        stats["collections"][name] = count
    return stats


def verify_index(collection: chromadb.Collection, documents: list[Document]) -> None:
    """In vài thông tin để kiểm tra index đã đúng chưa."""
    print(f"\nTổng số document trong collection: {collection.count()}")

    config = collection.configuration_json
    space = config.get("hnsw", {}).get("space") if isinstance(config, dict) else None
    print(f"Không gian vector (hnsw:space): {space}")

    if documents:
        sample = collection.get(
            ids=[documents[0].metadata["id"]],
            include=["metadatas"],
        )
        print(f"Metadata mẫu: {sample['metadatas'][0]}")

    # Smoke test filter số trên tập canonical hiện tại.
    result = collection.get(
        where={
            "$and": [
                {"category": {"$eq": "laptop"}},
                {"price_vnd": {"$lte": 10_000_000}},
            ]
        },
        include=["metadatas"],
    )
    print(f"Laptop <= 10 triệu: {sorted(result['ids'])}")


def main(argv: list[str] | None = None) -> int:
    if argv:
        raise SystemExit("Lệnh index build không nhận thêm tham số.")
    print("Đọc sản phẩm từ PostgreSQL.")
    documents = load_database_documents()

    if not documents:
        raise SystemExit(
            "Không tìm thấy sản phẩm in_stock. Kiểm tra PostgreSQL và cột rag_document."
        )

    print(f"Đã nạp {len(documents)} document sản phẩm.")

    model = SentenceTransformer(EMBEDDING_MODEL)
    collection = build_index(documents, model)

    verify_index(collection, documents)
    print("\nHoàn tất. Collection đã sẵn sàng cho bước retrieval.")
    return 0


if __name__ == "__main__":
    main()
