"""LangChain retriever bọc quanh bộ lọc và rerank sản phẩm hiện có."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field, PrivateAttr

from product_advisor.config import rag_top_k
from product_advisor.rag.filters import extract_filter
from product_advisor.rag.retrieval import MAX_RESULTS, retrieve_products


def products_to_documents(products: Sequence[dict]) -> list[Document]:
    """Chuyển danh sách dict sản phẩm sang danh sách LangChain Document."""
    documents: list[Document] = []
    for product in products:
        metadata = dict(product.get("metadata", {}) or {})
        page_content = str(product.get("document", ""))
        product_id = metadata.get("id")
        doc_kwargs: dict[str, Any] = {
            "page_content": page_content,
            "metadata": metadata,
        }
        if product_id is not None:
            doc_kwargs["id"] = str(product_id)
        documents.append(Document(**doc_kwargs))
    return documents


def documents_to_products(documents: Sequence[Document]) -> list[dict]:
    """Chuyển danh sách LangChain Document về định dạng dict sản phẩm chuẩn."""
    return [
        {"document": d.page_content, "metadata": dict(d.metadata)}
        for d in documents
    ]


class ProductCatalogRetriever(BaseRetriever):
    """Retriever LangChain áp dụng hard filter ChromaDB và rerank cục bộ."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    collection: Any
    embedding_model: Any
    max_results: int = Field(default_factory=rag_top_k)
    _last_where: dict | None = PrivateAttr(default=None)

    @property
    def last_where(self) -> dict | None:
        """Trả về điều kiện lọc ChromaDB đã dùng ở lần truy xuất gần nhất."""
        return self._last_where

    def retrieve_with_plan(
        self,
        query: str,
        *,
        where: dict | None = None,
        expanded_query: str | None = None,
        sort_by: str | None = None,
        soft_preferences: Sequence[str] | None = None,
        max_results: int | None = None,
    ) -> list[dict]:
        """Truy xuất dùng kế hoạch từ tầng Query Understanding (hỗ trợ sort & mở rộng truy vấn)."""
        resolved_where = where if where is not None else extract_filter(query)
        self._last_where = resolved_where
        return retrieve_products(
            collection=self.collection,
            embedding_model=self.embedding_model,
            question=query,
            where=resolved_where,
            max_results=max_results if max_results is not None else self.max_results,
            expanded_query=expanded_query,
            sort_by=sort_by,
            soft_preferences=soft_preferences,
        )

    def retrieve_for_comparison(
        self,
        targets: Sequence[str],
        *,
        base_query: str,
        shared_entities: dict[str, Any] | None = None,
        per_target: int = 2,
    ) -> list[dict]:
        """Truy xuất đại diện cho từng đối tượng cần so sánh (không làm rơi hãng thứ 2)."""
        from product_advisor.rag.filters import compose_where_filter, extract_entities

        base_entities = dict(shared_entities or extract_entities(base_query))
        collected: list[dict] = []
        seen_ids: set[str] = set()
        used_filters: list[dict] = []

        for target in targets:
            target_entities = extract_entities(target)
            merged = dict(base_entities)
            if target_entities.get("category"):
                merged["category"] = target_entities["category"]
            if target_entities.get("brands"):
                merged["brands"] = target_entities["brands"]
            else:
                merged["brands"] = []
            target_where = compose_where_filter(merged)
            if target_where:
                used_filters.append(target_where)
            target_query = f"{target} {base_query}".strip()
            found = retrieve_products(
                collection=self.collection,
                embedding_model=self.embedding_model,
                question=target_query,
                where=target_where,
                max_results=per_target,
            )
            for item in found:
                pid = str((item.get("metadata") or {}).get("id") or "")
                if pid and pid in seen_ids:
                    continue
                if pid:
                    seen_ids.add(pid)
                collected.append(item)

        self._last_where = (
            compose_where_filter(base_entities)
            if base_entities
            else (used_filters[0] if used_filters else None)
        )
        return collected

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,
    ) -> list[Document]:
        del run_manager
        where = extract_filter(query)
        self._last_where = where
        products = retrieve_products(
            collection=self.collection,
            embedding_model=self.embedding_model,
            question=query,
            where=where,
            max_results=self.max_results,
        )
        return products_to_documents(products)
