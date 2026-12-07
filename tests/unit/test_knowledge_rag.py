"""Unit tests cho chunking cẩm nang, trích xuất file, marker sync và nhánh general_advice."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from pypdf import PdfWriter

from product_advisor.chat.graph import AdvisorChatRunner
from product_advisor.chat.session_store import ChatSessionStore
from product_advisor.llm.deepseek import is_general_advice_question
from product_advisor.rag.index import get_chroma_sync_stamp, touch_chroma_sync_marker
from product_advisor.rag.knowledge import (
    KnowledgeRetriever,
    chunk_article_text,
    extract_text_from_uploaded_file,
)
from product_advisor.rag.retriever import ProductCatalogRetriever


class _DummyEmbedding:
    def encode(self, values, normalize_embeddings=True):
        del normalize_embeddings
        return SimpleNamespace(tolist=lambda: [[0.1, 0.2, 0.3] for _ in values])


class _DummyCatalogCollection:
    def query(self, **kwargs):
        del kwargs
        return {"documents": [[]], "metadatas": [[]]}


class _FakeKnowledgeCollection:
    def __init__(self, items: list[dict]) -> None:
        self.items = items
        self.calls: list[dict] = []

    def count(self) -> int:
        return len(self.items)

    def query(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "documents": [[item["document"] for item in self.items]],
            "metadatas": [[item["metadata"] for item in self.items]],
            "distances": [[item["distance"] for item in self.items]],
        }


class KnowledgeRagUnitTests(unittest.TestCase):
    def test_chunk_article_text_adds_title_and_splits_long_content(self):
        long_para = " ".join(["Tiêu chí chọn laptop cho sinh viên marketing."] * 35)
        content = f"Đoạn mở đầu ngắn.\n\n{long_para}"

        chunks = chunk_article_text("Cẩm nang Marketing", content, max_chars=260, overlap=40)

        self.assertGreaterEqual(len(chunks), 3)
        for chunk in chunks:
            self.assertTrue(chunk.startswith("[Cẩm nang Marketing]\n"))

    def test_extract_text_from_md_txt_and_pdf(self):
        title_md, body_md = extract_text_from_uploaded_file(
            "cam-nang-marketing.md",
            "# Chọn laptop Marketing\n\nCần RAM 16GB và SSD 512GB.".encode("utf-8"),
        )
        self.assertEqual(title_md, "Chọn laptop Marketing")
        self.assertIn("RAM 16GB", body_md)

        buf = io.BytesIO()
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        writer.write(buf)
        with self.assertRaisesRegex(ValueError, "Không trích xuất được chữ"):
            extract_text_from_uploaded_file("empty.pdf", buf.getvalue())

        with self.assertRaisesRegex(ValueError, "Chưa|chưa được hỗ trợ"):
            extract_text_from_uploaded_file("notes.docx", b"hello")

    def test_is_general_advice_question_distinguishes_general_vs_product_queries(self):
        self.assertTrue(
            is_general_advice_question(
                "Sinh viên học marketing dùng laptop thì có những yêu cầu gì?"
            )
        )
        self.assertTrue(
            is_general_advice_question("máy cho người lớn tuổi phải cần có những gì")
        )
        self.assertTrue(
            is_general_advice_question("kinh nghiệm chọn laptop cho sinh viên CNTT")
        )

        # Product queries with filters or shopping cues must stay in catalog search
        self.assertFalse(is_general_advice_question("Laptop dưới 20 triệu cho sinh viên"))
        self.assertFalse(is_general_advice_question("Tìm laptop cho sinh viên marketing"))
        self.assertFalse(is_general_advice_question("Điện thoại Samsung cho người lớn tuổi"))
        self.assertFalse(is_general_advice_question("Laptop RAM 16GB cần gì"))

    def test_touch_chroma_sync_marker_updates_stamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            chroma_dir = Path(tmp)
            before = get_chroma_sync_stamp(chroma_dir)
            self.assertEqual(before, (0, 0))
            touch_chroma_sync_marker(chroma_dir)
            after = get_chroma_sync_stamp(chroma_dir)
            self.assertGreater(after[0], 0)

    def test_langgraph_general_advice_branch_with_and_without_chunks(self):
        catalog_retriever = ProductCatalogRetriever(
            collection=_DummyCatalogCollection(),
            embedding_model=_DummyEmbedding(),
        )
        knowledge_col = _FakeKnowledgeCollection(
            [
                {
                    "document": "[Cẩm nang Marketing]\nNên chọn RAM 16GB, SSD 512GB và máy nhẹ dưới 1.6kg.",
                    "metadata": {"article_id": 1, "title": "Cẩm nang Marketing", "topic": "laptop"},
                    "distance": 0.14,
                },
                {
                    "document": "Bài viết không liên quan.",
                    "metadata": {"article_id": 99, "title": "Bài xa", "topic": "general"},
                    "distance": 0.72,
                },
            ]
        )
        knowledge_retriever = KnowledgeRetriever(
            collection=knowledge_col,
            embedding_model=_DummyEmbedding(),
        )
        llm = GenericFakeChatModel(
            messages=iter(
                [
                    "Sinh viên Marketing nên ưu tiên RAM 16GB, SSD 512GB và máy nhẹ dưới 1.6kg (Nguồn: Cẩm nang Marketing)."
                ]
            )
        )
        runner = AdvisorChatRunner(
            retriever=catalog_retriever,
            llm=llm,
            session_store=ChatSessionStore(prefer_memory=True),
            knowledge_retriever=knowledge_retriever,
        )
        sess = runner.new_session()
        result = runner.ask(
            sess["session_id"],
            "Sinh viên học marketing dùng laptop thì có những yêu cầu gì?",
        )

        self.assertEqual(result.mode, "general_advice")
        self.assertEqual(result.products, [])
        self.assertEqual(len(result.knowledge_chunks), 1)
        self.assertEqual(result.knowledge_chunks[0]["metadata"]["title"], "Cẩm nang Marketing")
        self.assertIn("Nguồn: Cẩm nang Marketing", result.answer)

        # When distance filters out all chunks, returns fallback without calling LLM
        empty_knowledge = KnowledgeRetriever(
            collection=_FakeKnowledgeCollection(
                [
                    {
                        "document": "Không khớp",
                        "metadata": {"article_id": 2, "title": "Khác"},
                        "distance": 0.85,
                    }
                ]
            ),
            embedding_model=_DummyEmbedding(),
        )
        empty_runner = AdvisorChatRunner(
            retriever=catalog_retriever,
            llm=GenericFakeChatModel(messages=iter([])),
            session_store=ChatSessionStore(prefer_memory=True),
            knowledge_retriever=empty_knowledge,
        )
        sess2 = empty_runner.new_session()
        res2 = empty_runner.ask(sess2["session_id"], "tiêu chí chọn máy cho người lớn tuổi")
        self.assertEqual(res2.mode, "general_advice")
        self.assertEqual(res2.knowledge_chunks, [])
        self.assertIn("chưa có bài viết phù hợp", res2.answer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
