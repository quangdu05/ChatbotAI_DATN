"""LangGraph StateGraph điều phối hội thoại tư vấn sản phẩm nhiều lượt."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from product_advisor.chat.session_store import ChatSessionStore, unsummarized_lc_messages
from product_advisor.config import MAX_UNSUMMARIZED_TURNS, RECENT_TURNS_AFTER_SUMMARY
from product_advisor.llm.deepseek import (
    contextualize_question,
    fallback_contextualize,
    generate_chat_answer,
    summarize_conversation,
)
from product_advisor.rag.retriever import ProductCatalogRetriever, documents_to_products


EMPTY_RESULT_MESSAGE = "Không tìm thấy sản phẩm phù hợp với điều kiện của bạn."


@dataclass(slots=True)
class TurnResult:
    """Kết quả chuẩn hóa của một lượt hỏi đáp qua LangGraph."""

    session_id: str
    question: str
    answer: str
    mode: str
    standalone_query: str
    where_filter: dict | None
    products: list[dict]
    summary_text: str
    summarized_message_count: int
    latency_ms: int
    used_fallback_storage: bool


class AdvisorState(TypedDict, total=False):
    """Trạng thái truyền qua các node của LangGraph."""

    session_id: str
    question: str
    active_history: list[BaseMessage]
    summary_text: str
    summarized_message_count: int
    last_where: dict | None
    last_products: list[dict]
    mode: str
    standalone_query: str
    where_filter: dict | None
    products: list[dict]
    answer: str
    new_summary_text: str
    new_summarized_message_count: int


def build_advisor_graph(
    retriever: ProductCatalogRetriever,
    llm: BaseChatModel | None = None,
    llm_error: str | None = None,
):
    """Xây dựng và compile LangGraph StateGraph cho tư vấn đa lượt."""

    def contextualize(state: AdvisorState) -> dict:
        question = state["question"]
        active_history = list(state.get("active_history") or [])
        summary_text = state.get("summary_text") or ""
        last_products = list(state.get("last_products") or [])
        last_where = state.get("last_where")

        if not active_history and not summary_text:
            mode = "retrieve_new"
            standalone_query = question
        else:
            if llm is not None:
                decision = contextualize_question(
                    llm,
                    question=question,
                    summary_text=summary_text,
                    history=active_history,
                    last_products=last_products,
                )
            else:
                decision = fallback_contextualize(
                    question,
                    active_history,
                    last_products,
                )
            mode = decision.mode
            standalone_query = (decision.standalone_query or "").strip() or question

        if mode == "follow_up_products" and not last_products:
            mode = "retrieve_new"

        if mode == "follow_up_products":
            return {
                "mode": "follow_up_products",
                "standalone_query": question,
                "products": last_products,
                "where_filter": last_where,
            }

        return {
            "mode": "retrieve_new",
            "standalone_query": standalone_query,
        }

    def route_after_contextualize(state: AdvisorState) -> str:
        if state.get("mode") == "follow_up_products":
            return "follow_up_products"
        return "retrieve_new"

    def retrieve(state: AdvisorState) -> dict:
        query = state.get("standalone_query") or state["question"]
        documents = retriever.invoke(query)
        products = documents_to_products(documents)
        return {
            "products": products,
            "where_filter": retriever.last_where,
        }

    def route_after_retrieve(state: AdvisorState) -> str:
        if not state.get("products"):
            return "empty"
        return "generate"

    def empty_result(state: AdvisorState) -> dict:
        return {"answer": EMPTY_RESULT_MESSAGE}

    def generate(state: AdvisorState) -> dict:
        if llm is None:
            reason = llm_error or "Chưa cấu hình API key."
            return {"answer": f"Không thể gọi mô hình tư vấn: {reason}"}

        answer = generate_chat_answer(
            llm,
            question=state["question"],
            products=list(state.get("products") or []),
            history=list(state.get("active_history") or []),
            summary_text=state.get("summary_text") or "",
            mode=state.get("mode") or "retrieve_new",
        )
        return {"answer": answer}

    def route_after_answer(state: AdvisorState) -> str:
        active_history = list(state.get("active_history") or [])
        if llm is not None and len(active_history) + 2 > MAX_UNSUMMARIZED_TURNS * 2:
            return "summarize"
        return "end"

    def summarize(state: AdvisorState) -> dict:
        if llm is None:
            return {}
        active_history = list(state.get("active_history") or [])
        combined = active_history + [
            HumanMessage(content=state["question"]),
            AIMessage(content=state.get("answer") or ""),
        ]
        keep_count = RECENT_TURNS_AFTER_SUMMARY * 2
        if len(combined) <= keep_count:
            return {}
        older = combined[:-keep_count]
        if not older:
            return {}

        previous_summary = state.get("summary_text") or ""
        summarized_count = int(state.get("summarized_message_count") or 0)
        try:
            new_summary = summarize_conversation(
                llm,
                previous_summary=previous_summary,
                messages_to_summarize=older,
            )
        except Exception:
            return {}

        cleaned_summary = new_summary.strip()
        if not cleaned_summary:
            return {}
        return {
            "new_summary_text": cleaned_summary,
            "new_summarized_message_count": summarized_count + len(older),
        }

    builder = StateGraph(AdvisorState)
    builder.add_node("contextualize", contextualize)
    builder.add_node("retrieve", retrieve)
    builder.add_node("empty_result", empty_result)
    builder.add_node("generate", generate)
    builder.add_node("summarize", summarize)

    builder.add_edge(START, "contextualize")
    builder.add_conditional_edges(
        "contextualize",
        route_after_contextualize,
        {
            "follow_up_products": "generate",
            "retrieve_new": "retrieve",
        },
    )
    builder.add_conditional_edges(
        "retrieve",
        route_after_retrieve,
        {
            "empty": "empty_result",
            "generate": "generate",
        },
    )
    builder.add_conditional_edges(
        "generate",
        route_after_answer,
        {
            "summarize": "summarize",
            "end": END,
        },
    )
    builder.add_conditional_edges(
        "empty_result",
        route_after_answer,
        {
            "summarize": "summarize",
            "end": END,
        },
    )
    builder.add_edge("summarize", END)
    return builder.compile()


class AdvisorChatRunner:
    """Điều phối chạy đồ thị tư vấn và lưu trữ phiên hội thoại."""

    def __init__(
        self,
        retriever: ProductCatalogRetriever,
        llm: BaseChatModel | None = None,
        session_store: ChatSessionStore | None = None,
        llm_error: str | None = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.llm_error = llm_error
        self.session_store = (
            session_store if session_store is not None else ChatSessionStore()
        )
        self._graph = build_advisor_graph(retriever, llm=llm, llm_error=llm_error)

    def new_session(self, title: str = "Cuộc trò chuyện mới") -> dict:
        return self.session_store.create_session(title=title)

    def get_session(self, session_id: str) -> dict | None:
        return self.session_store.get_session(session_id)

    def list_sessions(self, limit: int = 20) -> list[dict]:
        return self.session_store.list_sessions(limit=limit)

    def get_messages(self, session_id: str) -> list[dict]:
        return self.session_store.get_messages(session_id)

    def delete_session(self, session_id: str) -> bool:
        return self.session_store.delete_session(session_id)

    def ask(self, session_id: str, question: str) -> TurnResult:
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Câu hỏi không được để trống.")

        session = self.session_store.get_session(session_id)
        if session is None:
            session = self.session_store.create_session(session_id)

        raw_messages = self.session_store.get_messages(session_id)
        active_history = unsummarized_lc_messages(session, raw_messages)

        initial_state: AdvisorState = {
            "session_id": session_id,
            "question": cleaned_question,
            "active_history": active_history,
            "summary_text": session.get("summary_text") or "",
            "summarized_message_count": int(
                session.get("summarized_message_count") or 0
            ),
            "last_where": session.get("last_filter"),
            "last_products": list(session.get("last_products") or []),
        }

        started = time.perf_counter()
        final_state = self._graph.invoke(initial_state)
        latency_ms = max(0, int((time.perf_counter() - started) * 1000))

        answer = str(final_state.get("answer") or "")
        mode = str(final_state.get("mode") or "retrieve_new")
        standalone_query = str(
            final_state.get("standalone_query") or cleaned_question
        )
        where_filter = final_state.get("where_filter")
        products = list(final_state.get("products") or [])
        new_summary_text = final_state.get("new_summary_text")
        new_summarized_count = final_state.get("new_summarized_message_count")

        summary_text = (
            new_summary_text
            if new_summary_text is not None
            else (session.get("summary_text") or "")
        )
        summarized_message_count = (
            int(new_summarized_count)
            if new_summarized_count is not None
            else int(session.get("summarized_message_count") or 0)
        )

        self.session_store.append_turn(
            session_id,
            user_content=cleaned_question,
            assistant_content=answer,
            mode=mode,
            standalone_query=standalone_query,
            where_filter=where_filter,
            products=products,
            latency_ms=latency_ms,
            summary_text=new_summary_text,
            summarized_message_count=new_summarized_count,
        )

        return TurnResult(
            session_id=session_id,
            question=cleaned_question,
            answer=answer,
            mode=mode,
            standalone_query=standalone_query,
            where_filter=where_filter,
            products=products,
            summary_text=summary_text,
            summarized_message_count=summarized_message_count,
            latency_ms=latency_ms,
            used_fallback_storage=self.session_store.using_fallback,
        )
