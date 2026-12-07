"""Chunking, trích xuất file và truy xuất ChromaDB cho kho tài liệu tư vấn chung."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Sequence

import chromadb
from chromadb.errors import NotFoundError
from pypdf import PdfReader

from product_advisor.config import (
    CHROMA_DIR,
    KNOWLEDGE_COLLECTION_NAME,
    knowledge_max_distance,
    knowledge_top_k,
)
from product_advisor.rag.index import touch_chroma_sync_marker


SUPPORTED_KNOWLEDGE_EXTENSIONS = frozenset({".md", ".markdown", ".txt", ".pdf"})


def chunk_article_text(
    title: str,
    content: str,
    *,
    max_chars: int = 700,
    overlap: int = 100,
) -> list[str]:
    """Cắt bài viết tư vấn thành các đoạn có giữ tiêu đề để nhúng vector chính xác."""
    clean_title = title.strip()
    clean_content = content.strip()
    if not clean_content:
        return []

    paragraphs = [
        part.strip()
        for part in clean_content.replace("\r\n", "\n").split("\n\n")
        if part.strip()
    ]
    if not paragraphs:
        paragraphs = [clean_content]

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        candidate = f"{current}\n\n{para}".strip() if current else para
        if len(candidate) <= max_chars:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = current[-overlap:].strip() if overlap > 0 and len(current) > overlap else ""
            current = f"{tail}\n\n{para}".strip() if tail and len(para) + len(tail) + 2 <= max_chars else para
        else:
            current = para

        while len(current) > max_chars:
            cut = current.rfind(" ", 0, max_chars)
            if cut <= max_chars // 2:
                cut = max_chars
            piece = current[:cut].strip()
            if piece:
                chunks.append(piece)
            remainder_start = max(0, cut - overlap) if overlap > 0 else cut
            next_text = current[remainder_start:].strip()
            if len(next_text) >= len(current):
                next_text = current[cut:].strip()
            current = next_text

    if current:
        chunks.append(current)

    if not clean_title:
        return chunks
    return [f"[{clean_title}]\n{chunk}" for chunk in chunks]


def extract_text_from_uploaded_file(filename: str, raw_bytes: bytes) -> tuple[str, str]:
    """Đọc nội dung .md/.txt/.pdf thành (suggested_title, extracted_text)."""
    path = Path(filename or "tai-lieu.txt")
    suffix = path.suffix.casefold()
    if suffix not in SUPPORTED_KNOWLEDGE_EXTENSIONS:
        raise ValueError(
            f"Định dạng '{suffix or '(không có đuôi)'}' chưa được hỗ trợ. "
            "Chỉ chấp nhận .md, .txt hoặc .pdf."
        )
    if not raw_bytes:
        raise ValueError("File tải lên đang rỗng.")

    suggested_title = path.stem.replace("-", " ").replace("_", " ").strip() or "Tài liệu mới"
    if suffix in {".md", ".markdown", ".txt"}:
        try:
            text = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                text = raw_bytes.decode("cp1258", errors="replace")
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("File văn bản không có nội dung.")
        first_line = next((line.strip() for line in cleaned.splitlines() if line.strip()), "")
        if first_line.startswith("#"):
            suggested_title = first_line.lstrip("#").strip() or suggested_title
        return suggested_title, cleaned

    # PDF text extraction
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise ValueError(f"Không thể đọc file PDF: {exc}") from exc

    pages: list[str] = []
    for page in reader.pages:
        page_text = (page.extract_text() or "").strip()
        if page_text:
            pages.append(page_text)
    cleaned_pdf = "\n\n".join(pages).strip()
    if not cleaned_pdf:
        raise ValueError(
            "Không trích xuất được chữ từ PDF (file có thể là ảnh scan chưa OCR)."
        )
    return suggested_title, cleaned_pdf


def _get_or_create_knowledge_collection(
    chroma_dir: Path,
    collection_name: str,
) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        existing = client.get_collection(name=collection_name)
        config = existing.configuration_json
        space = config.get("hnsw", {}).get("space") if isinstance(config, dict) else None
        if space == "cosine":
            return existing
        client.delete_collection(collection_name)
    except NotFoundError:
        pass
    return client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def delete_article_from_chroma(
    article_id: int,
    *,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = KNOWLEDGE_COLLECTION_NAME,
) -> None:
    """Xóa toàn bộ chunk của một bài viết khỏi collection advisory_knowledge."""
    client = chromadb.PersistentClient(path=str(chroma_dir))
    try:
        collection = client.get_collection(name=collection_name)
    except NotFoundError:
        touch_chroma_sync_marker(chroma_dir)
        return
    collection.delete(where={"article_id": int(article_id)})
    touch_chroma_sync_marker(chroma_dir)


def sync_article_to_chroma(
    article: dict,
    model: Any,
    *,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = KNOWLEDGE_COLLECTION_NAME,
) -> int:
    """Đồng bộ 1 bài viết lên collection advisory_knowledge (xóa nếu chưa published)."""
    article_id = int(article["article_id"])
    collection = _get_or_create_knowledge_collection(chroma_dir, collection_name)
    collection.delete(where={"article_id": article_id})

    if str(article.get("status") or "").casefold() != "published":
        touch_chroma_sync_marker(chroma_dir)
        return 0

    chunks = chunk_article_text(
        str(article.get("title") or ""),
        str(article.get("content") or ""),
    )
    if not chunks:
        touch_chroma_sync_marker(chroma_dir)
        return 0

    ids = [f"ART{article_id}_C{idx:03d}" for idx in range(len(chunks))]
    metadatas = [
        {
            "article_id": article_id,
            "slug": str(article.get("slug") or ""),
            "title": str(article.get("title") or ""),
            "topic": str(article.get("topic") or "general"),
            "chunk_index": idx,
        }
        for idx in range(len(chunks))
    ]
    embeddings = model.encode(
        [f"passage: {chunk}" for chunk in chunks],
        normalize_embeddings=True,
        show_progress_bar=False,
    ).tolist()
    collection.upsert(
        ids=ids,
        documents=chunks,
        metadatas=metadatas,
        embeddings=embeddings,
    )
    touch_chroma_sync_marker(chroma_dir)
    return len(chunks)


def rebuild_knowledge_index(
    articles: Sequence[dict],
    model: Any,
    *,
    chroma_dir: Path = CHROMA_DIR,
    collection_name: str = KNOWLEDGE_COLLECTION_NAME,
) -> int:
    """Đồng bộ tại chỗ toàn bộ bài viết published vào collection advisory_knowledge."""
    collection = _get_or_create_knowledge_collection(chroma_dir, collection_name)
    active_ids: set[str] = set()
    total_chunks = 0

    for article in articles:
        if str(article.get("status") or "").casefold() != "published":
            continue
        article_id = int(article["article_id"])
        chunks = chunk_article_text(
            str(article.get("title") or ""),
            str(article.get("content") or ""),
        )
        if not chunks:
            continue
        ids = [f"ART{article_id}_C{idx:03d}" for idx in range(len(chunks))]
        metadatas = [
            {
                "article_id": article_id,
                "slug": str(article.get("slug") or ""),
                "title": str(article.get("title") or ""),
                "topic": str(article.get("topic") or "general"),
                "chunk_index": idx,
            }
            for idx in range(len(chunks))
        ]
        embeddings = model.encode(
            [f"passage: {chunk}" for chunk in chunks],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()
        collection.upsert(
            ids=ids,
            documents=chunks,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        active_ids.update(ids)
        total_chunks += len(chunks)

    existing_ids = set((collection.get(include=[]) or {}).get("ids") or [])
    stale_ids = sorted(existing_ids - active_ids)
    if stale_ids:
        collection.delete(ids=stale_ids)

    touch_chroma_sync_marker(chroma_dir)
    return total_chunks


class KnowledgeRetriever:
    """Truy xuất đoạn cẩm nang tư vấn chung từ collection advisory_knowledge."""

    def __init__(self, collection: Any, embedding_model: Any) -> None:
        self.collection = collection
        self.embedding_model = embedding_model

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        max_distance: float | None = None,
    ) -> list[dict]:
        clean_query = query.strip()
        if not clean_query or self.collection is None:
            return []

        resolved_top_k = knowledge_top_k() if top_k is None else top_k
        resolved_max_distance = (
            knowledge_max_distance() if max_distance is None else max_distance
        )

        count = int(self.collection.count()) if hasattr(self.collection, "count") else resolved_top_k
        if count <= 0:
            return []

        n_results = min(max(1, resolved_top_k), count)
        query_vector = self.embedding_model.encode(
            [f"query: {clean_query}"],
            normalize_embeddings=True,
        ).tolist()
        results = self.collection.query(
            query_embeddings=query_vector,
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        items: list[dict] = []
        for idx, doc in enumerate(documents):
            meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
            dist = (
                float(distances[idx])
                if idx < len(distances) and distances[idx] is not None
                else 0.0
            )
            if dist <= resolved_max_distance:
                items.append(
                    {
                        "document": doc,
                        "metadata": dict(meta),
                        "distance": dist,
                    }
                )
        return items
