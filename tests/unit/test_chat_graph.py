"""Unit tests cho ChatSessionStore, ProductCatalogRetriever và LangGraph StateGraph."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from product_advisor.chat.graph import AdvisorChatRunner, TurnResult
from product_advisor.chat.session_store import (
    ChatSessionStore,
    SessionChatMessageHistory,
    unsummarized_lc_messages,
)
from product_advisor.rag.retriever import (
    ProductCatalogRetriever,
    documents_to_products,
    products_to_documents,
)


class _FakeEmbeddingModel:
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], bool]] = []

    def encode(self, values, normalize_embeddings=True):
        self.calls.append((list(values), normalize_embeddings))
        return SimpleNamespace(tolist=lambda: [[0.1, 0.2, 0.3]])


class _FakeCollection:
    def __init__(self, responses_by_query: dict[str, list[dict]] | None = None) -> None:
        self.calls: list[dict] = []
        self.responses_by_query = responses_by_query or {}

    def query(self, **kwargs):
        self.calls.append(kwargs)
        query_texts = kwargs.get("where")
        docs = [
            "Laptop ASUS Vivobook 15. Phù hợp cho: Sinh viên và văn phòng. Mô tả: Nhẹ 1.7kg.",
            "Laptop Acer Aspire 5. Phù hợp cho: Học tập và làm việc. Mô tả: RAM 16GB.",
        ]
        metas = [
            {
                "id": "LAP001",
                "category": "laptop",
                "brand": "ASUS",
                "model": "Vivobook 15",
                "price_vnd": 14_500_000,
                "price_display_vnd": "14,500,000",
                "price_source_name": "FPT Shop",
                "price_source_url": "https://fptshop.com.vn/laptop/asus-vivobook-15",
            },
            {
                "id": "LAP002",
                "category": "laptop",
                "brand": "Acer",
                "model": "Aspire 5",
                "price_vnd": 13_900_000,
                "price_display_vnd": "13,900,000",
                "price_source_name": "The Gioi Di Dong",
                "price_source_url": "https://www.thegioididong.com/laptop/acer-aspire-5",
            },
        ]
        if query_texts and "smartphone" in str(query_texts):
            docs = [
                "Điện thoại Samsung Galaxy A55. Phù hợp cho: Chụp ảnh và giải trí. Mô tả: Pin 5000mAh."
            ]
            metas = [
                {
                    "id": "PHN001",
                    "category": "smartphone",
                    "brand": "Samsung",
                    "model": "Galaxy A55",
                    "price_vnd": 9_500_000,
                    "price_display_vnd": "9,500,000",
                    "price_source_name": "CellphoneS",
                    "price_source_url": "https://cellphones.com.vn/samsung-galaxy-a55.html",
                }
            ]
        elif query_texts and "tablet" in str(query_texts):
            docs = [
                "Máy tính bảng Xiaomi Redmi Pad 2 9.7 WiFi. Phù hợp cho: Đọc tài liệu và học tập. Mô tả: Giá tốt."
            ]
            metas = [
                {
                    "id": "TAB010",
                    "category": "tablet",
                    "brand": "Xiaomi",
                    "model": "Redmi Pad 2 9.7 WiFi",
                    "price_vnd": 4_790_000,
                    "price_display_vnd": "4,790,000",
                    "price_source_name": "FPT Shop",
                    "price_source_url": "https://fptshop.com.vn/may-tinh-bang/xiaomi-redmi-pad-2",
                }
            ]
        elif query_texts and "laptop" in str(query_texts) and "'$lt': 5000000" in str(query_texts):
            docs = []
            metas = []
        elif query_texts and "gt" in str(query_texts) and "50000000" in str(query_texts):
            docs = []
            metas = []

        return {"documents": [docs], "metadatas": [metas]}


class ProductCatalogRetrieverTests(unittest.TestCase):
    """Kiểm tra LangChain BaseRetriever bọc extract_filter và retrieve_products."""

    def test_retriever_returns_documents_and_records_last_where(self):
        collection = _FakeCollection()
        embedding_model = _FakeEmbeddingModel()
        retriever = ProductCatalogRetriever(
            collection=collection,
            embedding_model=embedding_model,
        )

        docs = retriever.invoke("laptop dưới 15 triệu")

        self.assertEqual(len(docs), 2)
        self.assertEqual(docs[0].metadata["id"], "LAP001")
        self.assertEqual(
            retriever.last_where,
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"price_vnd": {"$lt": 15_000_000}},
                ]
            },
        )
        products = documents_to_products(docs)
        roundtrip = products_to_documents(products)
        self.assertEqual(len(roundtrip), 2)
        self.assertEqual(roundtrip[1].metadata["model"], "Aspire 5")


class ChatSessionStoreTests(unittest.TestCase):
    """Kiểm tra lưu trữ phiên in-memory, fallback DB và BaseChatMessageHistory."""

    def test_db_error_falls_back_to_memory(self):
        with patch(
            "product_advisor.chat.session_store.initialize_database",
            side_effect=ValueError("Thiếu POSTGRES_PASSWORD"),
        ):
            store = ChatSessionStore()

        self.assertTrue(store.using_fallback)
        self.assertIn("POSTGRES_PASSWORD", store.fallback_reason or "")
        created = store.create_session("sess-1")
        self.assertEqual(created["session_id"], "sess-1")
        store.append_turn(
            "sess-1",
            user_content="laptop dưới 15 triệu",
            assistant_content="Gợi ý ASUS Vivobook 15.",
            mode="retrieve_new",
            standalone_query="laptop dưới 15 triệu",
            where_filter={"category": {"$eq": "laptop"}},
            products=[{"document": "doc", "metadata": {"id": "LAP001"}}],
            latency_ms=12,
        )
        session = store.get_session("sess-1")
        self.assertIsNotNone(session)
        assert session is not None
        self.assertEqual(session["title"], "laptop dưới 15 triệu")
        self.assertEqual(len(store.get_messages("sess-1")), 2)
        self.assertTrue(store.delete_session("sess-1"))
        self.assertIsNone(store.get_session("sess-1"))

    def test_session_chat_message_history_and_unsummarized_slice(self):
        store = ChatSessionStore(prefer_memory=True)
        store.create_session("s1")
        store.append_turn(
            "s1",
            user_content="câu 1",
            assistant_content="đáp 1",
            summary_text="Tóm tắt cũ",
            summarized_message_count=2,
        )
        store.append_turn("s1", user_content="câu 2", assistant_content="đáp 2")

        session = store.get_session("s1")
        raw_messages = store.get_messages("s1")
        assert session is not None
        unsummarized = unsummarized_lc_messages(session, raw_messages)
        self.assertEqual(len(unsummarized), 2)
        self.assertIsInstance(unsummarized[0], HumanMessage)
        self.assertEqual(unsummarized[0].content, "câu 2")

        history = SessionChatMessageHistory(store, "s1", only_unsummarized=True)
        self.assertEqual(len(history.messages), 2)
        history.add_messages(
            [HumanMessage(content="câu 3"), AIMessage(content="đáp 3")]
        )
        self.assertEqual(len(store.get_messages("s1")), 6)


class AdvisorChatGraphTests(unittest.TestCase):
    """Kiểm tra luồng LangGraph StateGraph với GenericFakeChatModel."""

    @staticmethod
    def _make_runner(
        responses: list[str],
        *,
        collection: _FakeCollection | None = None,
    ) -> tuple[AdvisorChatRunner, _FakeCollection, list[list]]:
        fake_collection = collection or _FakeCollection()
        retriever = ProductCatalogRetriever(
            collection=fake_collection,
            embedding_model=_FakeEmbeddingModel(),
        )
        llm = GenericFakeChatModel(messages=iter(responses))
        recorded_prompts: list[list] = []
        original_generate = llm._generate

        def spy_generate(messages, *args, **kwargs):
            recorded_prompts.append(list(messages))
            return original_generate(messages, *args, **kwargs)

        llm._generate = spy_generate  # type: ignore[method-assign]
        store = ChatSessionStore(prefer_memory=True)
        runner = AdvisorChatRunner(
            retriever=retriever,
            llm=llm,
            session_store=store,
        )
        return runner, fake_collection, recorded_prompts

    def test_turn_1_skips_contextualize_llm_call(self):
        runner, collection, recorded_prompts = self._make_runner(
            ["ASUS Vivobook 15 phù hợp cho sinh viên."]
        )
        session = runner.new_session()

        result = runner.ask(session["session_id"], "laptop dưới 15 triệu")

        self.assertIsInstance(result, TurnResult)
        self.assertEqual(result.mode, "retrieve_new")
        self.assertEqual(result.standalone_query, "laptop dưới 15 triệu")
        self.assertEqual(len(result.products), 2)
        self.assertEqual(len(collection.calls), 1)
        self.assertEqual(len(recorded_prompts), 1)
        self.assertIn("ASUS Vivobook 15", result.answer)

    def test_turn_2_retrieve_new_rewrites_query_and_retrieves_again(self):
        runner, collection, recorded_prompts = self._make_runner(
            [
                "Turn 1: ASUS Vivobook 15 và Acer Aspire 5.",
                '{"mode": "retrieve_new", "standalone_query": "điện thoại Samsung dưới 12 triệu"}',
                "Turn 2: Samsung Galaxy A55 phù hợp.",
            ]
        )
        session = runner.new_session()
        runner.ask(session["session_id"], "laptop dưới 15 triệu")

        result2 = runner.ask(session["session_id"], "còn điện thoại Samsung dưới 12 triệu?")

        self.assertEqual(result2.mode, "retrieve_new")
        self.assertEqual(result2.standalone_query, "điện thoại Samsung dưới 12 triệu")
        self.assertEqual(len(collection.calls), 2)
        self.assertEqual(result2.products[0]["metadata"]["id"], "PHN001")
        self.assertEqual(len(recorded_prompts), 3)

    def test_turn_2_follow_up_products_skips_retriever(self):
        runner, collection, recorded_prompts = self._make_runner(
            [
                "Turn 1: Có ASUS Vivobook 15 và Acer Aspire 5.",
                '{"mode": "follow_up_products", "standalone_query": "so sánh pin của 2 máy trên"}',
                "Turn 2: Vivobook 15 nhẹ hơn còn Aspire 5 có RAM 16GB.",
            ]
        )
        session = runner.new_session()
        runner.ask(session["session_id"], "laptop dưới 15 triệu")

        result2 = runner.ask(session["session_id"], "so sánh 2 máy trên giúp mình")

        self.assertEqual(result2.mode, "follow_up_products")
        self.assertEqual(len(collection.calls), 1)
        self.assertEqual(len(result2.products), 2)
        self.assertEqual(result2.products[0]["metadata"]["id"], "LAP001")
        self.assertEqual(len(recorded_prompts), 3)

    def test_empty_result_makes_zero_llm_answer_calls(self):
        runner, collection, recorded_prompts = self._make_runner([])
        session = runner.new_session()

        result = runner.ask(session["session_id"], "laptop trên 50 triệu")

        self.assertEqual(result.mode, "retrieve_new")
        self.assertEqual(result.products, [])
        self.assertEqual(
            result.answer,
            "Không tìm thấy sản phẩm phù hợp với điều kiện của bạn.",
        )
        self.assertEqual(len(collection.calls), 1)
        self.assertEqual(len(recorded_prompts), 0)

    def test_malformed_json_in_contextualize_uses_fallback(self):
        runner, collection, _ = self._make_runner(
            [
                "Turn 1: ASUS Vivobook 15 và Acer Aspire 5.",
                "not valid json at all",
                "Turn 2: So sánh dựa trên sản phẩm trước đó.",
            ]
        )
        session = runner.new_session()
        runner.ask(session["session_id"], "laptop dưới 15 triệu")

        result2 = runner.ask(session["session_id"], "so sánh 2 máy đó giúp mình")

        self.assertEqual(result2.mode, "follow_up_products")
        self.assertEqual(len(collection.calls), 1)
        self.assertEqual(len(result2.products), 2)

    def test_seventh_turn_triggers_rolling_summarization_and_keeps_raw_messages(self):
        responses: list[str] = ["Câu trả lời lượt 1"]
        for turn in range(2, 7):
            responses.append(
                f'{{"mode": "follow_up_products", "standalone_query": "hỏi tiếp lượt {turn}"}}'
            )
            responses.append(f"Câu trả lời lượt {turn}")
        # Turn 7: contextualize + generate + summarize
        responses.extend(
            [
                '{"mode": "follow_up_products", "standalone_query": "hỏi tiếp lượt 7"}',
                "Câu trả lời lượt 7",
                "Người dùng đang tìm laptop dưới 15 triệu và so sánh ASUS Vivobook 15 với Acer Aspire 5.",
            ]
        )

        runner, _, _ = self._make_runner(responses)
        session = runner.new_session()
        session_id = session["session_id"]

        for turn in range(1, 8):
            result = runner.ask(
                session_id,
                "laptop dưới 15 triệu" if turn == 1 else f"so sánh thêm lượt {turn}",
            )

        self.assertEqual(result.summarized_message_count, 8)
        self.assertIn("ASUS Vivobook 15", result.summary_text)
        raw_messages = runner.get_messages(session_id)
        self.assertEqual(len(raw_messages), 14)

        stored_session = runner.get_session(session_id)
        assert stored_session is not None
        self.assertEqual(stored_session["summarized_message_count"], 8)
        active = unsummarized_lc_messages(stored_session, raw_messages)
        self.assertEqual(len(active), 6)

    def test_empty_turn_clears_last_products_and_followup_asks_for_new_price(self):
        runner, collection, recorded_prompts = self._make_runner(
            [
                # Turn 1: laptop ~20tr
                "Có 2 mẫu laptop khoảng 20 triệu: ASUS Vivobook 15 và Acer Aspire 5.",
                # Turn 2 (Turn 4 in user's table): contextualize -> laptop < 5tr (empty, 0 generate call)
                '{"mode": "retrieve_new", "standalone_query": "laptop dưới 5 triệu"}',
                # Turn 3 (Turn 5 in user's table): contextualize (even if LLM omits price, guard keeps < 5tr) + empty_followup LLM answer
                '{"mode": "retrieve_new", "standalone_query": "laptop nhẹ nhất"}',
                "Hiện không có laptop nào dưới 5 triệu như bạn yêu cầu phía trên nên mình chưa thể chọn mẫu nhẹ nhất. Bạn có muốn tìm ở mức giá khác không?",
                # Turn 4 (Turn 6A): "Có" -> clarify_budget (0 LLM call)
                # Turn 5 (Turn 6B): "Đổi sang tablet đi" -> contextualize switches to tablet while keeping < 5tr + generate
                '{"mode": "retrieve_new", "standalone_query": "máy tính bảng"}',
                "Với tầm giá dưới 5 triệu cho máy tính bảng, có Xiaomi Redmi Pad 2 9.7 WiFi giá 4,790,000 VND.",
            ]
        )
        session = runner.new_session()
        sid = session["session_id"]

        # 1) Turn with results
        t1 = runner.ask(sid, "laptop tầm 20 triệu")
        self.assertEqual(len(t1.products), 2)
        self.assertEqual(len(runner.get_session(sid)["last_products"]), 2)

        # 2) Empty search clears last_products in sync with last_filter
        t2 = runner.ask(sid, "Có laptop dưới 5 triệu không?")
        self.assertEqual(t2.mode, "retrieve_new")
        self.assertEqual(t2.products, [])
        self.assertEqual(
            t2.answer,
            "Không tìm thấy sản phẩm phù hợp với điều kiện của bạn.",
        )
        stored_after_empty = runner.get_session(sid)
        assert stored_after_empty is not None
        self.assertEqual(stored_after_empty["last_products"], [])
        self.assertEqual(
            stored_after_empty["last_filter"],
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"price_vnd": {"$lt": 5_000_000}},
                ]
            },
        )

        # 3) Follow-up after empty search does NOT leak Turn 1 laptops; asks about another price
        t3 = runner.ask(sid, "Máy nào nhẹ nhất?")
        self.assertEqual(t3.mode, "empty_followup")
        self.assertEqual(t3.products, [])
        self.assertEqual(
            t3.where_filter,
            {
                "$and": [
                    {"category": {"$eq": "laptop"}},
                    {"price_vnd": {"$lt": 5_000_000}},
                ]
            },
        )
        self.assertIn("dưới 5 triệu", t3.answer)
        self.assertNotIn("Vivobook", t3.answer)

        # 4) User affirms ("Có") -> clarify_budget asks what price range (0 LLM call)
        prompts_before_affirm = len(recorded_prompts)
        t4 = runner.ask(sid, "Có")
        self.assertEqual(t4.mode, "clarify_budget")
        self.assertEqual(t4.products, [])
        self.assertEqual(t4.answer, "Bạn muốn tìm laptop trong khoảng giá bao nhiêu?")
        self.assertEqual(len(recorded_prompts), prompts_before_affirm)

        # 5) User switches category without stating a new price -> switches to tablet & keeps < 5tr
        t5 = runner.ask(sid, "Đổi sang tablet đi")
        self.assertEqual(t5.mode, "retrieve_new")
        self.assertEqual(
            t5.where_filter,
            {
                "$and": [
                    {"category": {"$eq": "tablet"}},
                    {"price_vnd": {"$lt": 5_000_000}},
                ]
            },
        )
        self.assertEqual(len(t5.products), 1)
        self.assertEqual(t5.products[0]["metadata"]["id"], "TAB010")
        self.assertIn("Redmi Pad 2", t5.answer)


if __name__ == "__main__":
    unittest.main(verbosity=2)
