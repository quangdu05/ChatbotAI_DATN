"""LangChain retriever bọc quanh bộ lọc và rerank sản phẩm hiện có."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, PrivateAttr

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
    max_results: int = MAX_RESULTS
    _last_where: dict | None = PrivateAttr(default=None)

    @property
    def last_where(self) -> dict | None:
        """Trả về điều kiện lọc ChromaDB đã dùng ở lần truy xuất gần nhất."""
        return self._last_where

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
