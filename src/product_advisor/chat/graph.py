"""LangGraph StateGraph điều phối hội thoại tư vấn sản phẩm nhiều lượt."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import time
from typing import Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from product_advisor.chat.session_store import ChatSessionStore, unsummarized_lc_messages
from product_advisor.config import MAX_UNSUMMARIZED_TURNS, RECENT_TURNS_AFTER_SUMMARY
from product_advisor.llm.deepseek import (
    contextualize_question,
    fallback_contextualize,
    generate_chat_answer,
    generate_empty_followup_answer,
    generate_general_advice_answer,
    refine_query_understanding_with_llm,
    summarize_conversation,
)
from product_advisor.llm.prompts import extract_category_label_vi
from product_advisor.rag.filters import extract_filter
from product_advisor.rag.query_understanding import (
    analyze_query_rule,
    build_out_of_scope_reply,
    build_smalltalk_reply,
)
from product_advisor.rag.retriever import ProductCatalogRetriever, documents_to_products


EMPTY_RESULT_MESSAGE = "Không tìm thấy sản phẩm phù hợp với điều kiện của bạn."
_AFFIRMATIVE_BUDGET_REPLIES = frozenset(
    {
        "có",
        "co",
        "có ạ",
        "co a",
        "có chứ",
        "co chu",
        "ok",
        "okay",
        "oke",
        "được",
        "duoc",
        "ừ",
        "u",
        "vâng",
        "vang",
        "yes",
        "muốn",
        "muon",
        "có muốn",
        "co muon",
        "tìm đi",
        "tim di",
        "đổi đi",
        "doi di",
        "đổi mức giá",
        "doi muc gia",
    }
)


def _is_affirmative_budget_reply(question: str) -> bool:
    if extract_filter(question) is not None:
        return False
    normalized = re.sub(r"[.!?,~]+$", "", " ".join(question.casefold().split()))
    if normalized in _AFFIRMATIVE_BUDGET_REPLIES:
        return True
    return bool(
        re.fullmatch(
            r"(?:có|co|ok|oke|được|duoc|vâng|vang|ừ|yes)"
            r"(?:[,\s]+(?:tìm|tim|đổi|doi|xem)\s+(?:ở\s+)?(?:mức\s+)?giá\s+khác)?",
            normalized,
        )
    )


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
    knowledge_chunks: list[dict] = field(default_factory=list)
    query_understanding: dict[str, Any] = field(default_factory=dict)
    stage_timings_ms: dict[str, int] = field(default_factory=dict)


class AdvisorState(TypedDict, total=False):
    """Trạng thái truyền qua các node của LangGraph."""

    session_id: str
    question: str
    active_history: list[BaseMessage]
    summary_text: str
    summarized_message_count: int
    last_where: dict | None
    last_products: list[dict]
    previous_turn_empty: bool
    previous_asked_budget: bool
    mode: str
    standalone_query: str
    where_filter: dict | None
    products: list[dict]
    knowledge_chunks: list[dict]
    query_understanding: dict[str, Any]
    stage_timings_ms: dict[str, int]
    answer: str
    new_summary_text: str
    new_summarized_message_count: int


def build_advisor_graph(
    retriever: ProductCatalogRetriever,
    llm: BaseChatModel | None = None,
    llm_error: str | None = None,
    knowledge_retriever: Any = None,
):
    """Xây dựng và compile LangGraph StateGraph cho tư vấn đa lượt."""

    def _route_non_search_intent(qu) -> dict | None:
        if qu.intent == "smalltalk":
            return {
                "mode": "smalltalk",
                "standalone_query": qu.standalone_query,
                "products": [],
                "where_filter": None,
                "query_understanding": qu.to_dict(),
                "answer": build_smalltalk_reply(qu.original_query),
            }
        if qu.intent == "out_of_scope":
            return {
                "mode": "out_of_scope",
                "standalone_query": qu.standalone_query,
                "products": [],
                "where_filter": None,
                "query_understanding": qu.to_dict(),
                "answer": build_out_of_scope_reply(),
            }
        if qu.intent == "clarify_underspecified":
            return {
                "mode": "clarify_underspecified",
                "standalone_query": qu.standalone_query,
                "products": [],
                "where_filter": None,
                "query_understanding": qu.to_dict(),
                "answer": qu.clarification_message,
            }
        if qu.intent == "general_advice" and knowledge_retriever is not None:
            return {
                "mode": "general_advice",
                "standalone_query": qu.standalone_query,
                "products": [],
                "where_filter": None,
                "query_understanding": qu.to_dict(),
            }
        if qu.intent == "compare_products" and qu.compare_targets:
            return {
                "mode": "compare_products",
                "standalone_query": qu.standalone_query,
                "where_filter": qu.where_filter,
                "query_understanding": qu.to_dict(),
            }
        return None

    def _with_timing(
        state: AdvisorState,
        result: dict[str, Any],
        stage: str,
        started_at: float,
    ) -> dict[str, Any]:
        timings = dict(state.get("stage_timings_ms") or {})
        timings[stage] = max(0, int((time.perf_counter() - started_at) * 1000))
        result["stage_timings_ms"] = timings
        return result

    def _contextualize_impl(state: AdvisorState) -> dict:
        question = state["question"]
        active_history = list(state.get("active_history") or [])
        summary_text = state.get("summary_text") or ""
        last_products = list(state.get("last_products") or [])
        last_where = state.get("last_where")
        has_history = bool(active_history or summary_text)
        has_kb = knowledge_retriever is not None

        if state.get("previous_asked_budget") and _is_affirmative_budget_reply(question):
            return {
                "mode": "clarify_budget",
                "standalone_query": question,
                "products": [],
                "where_filter": last_where,
                "query_understanding": {
                    "intent": "clarify_budget",
                    "strategy": "context_rule",
                    "standalone_query": question,
                    "where_filter": last_where,
                },
            }

        rule_qu = analyze_query_rule(
            question,
            has_history=has_history,
            has_last_products=bool(last_products),
            has_knowledge_base=has_kb,
        )
        direct_route = _route_non_search_intent(rule_qu)
        if direct_route is not None:
            return direct_route

        if not has_history:
            qu = (
                refine_query_understanding_with_llm(
                    llm,
                    rule_qu,
                    has_knowledge_base=has_kb,
                )
                if (llm is not None and rule_qu.needs_llm_refinement)
                else rule_qu
            )
            hybrid_route = _route_non_search_intent(qu)
            if hybrid_route is not None:
                return hybrid_route
            return {
                "mode": "retrieve_new",
                "standalone_query": qu.standalone_query,
                "where_filter": qu.where_filter,
                "query_understanding": qu.to_dict(),
            }

        if llm is not None:
            decision = contextualize_question(
                llm,
                question=question,
                summary_text=summary_text,
                history=active_history,
                last_products=last_products,
                last_where=last_where,
            )
        else:
            decision = fallback_contextualize(
                question,
                active_history,
                last_products,
                last_where=last_where,
            )
        mode = decision.mode
        standalone_query = (decision.standalone_query or "").strip() or question

        if mode == "smalltalk":
            return {
                "mode": "smalltalk",
                "standalone_query": question,
                "products": [],
                "where_filter": None,
                "query_understanding": {
                    "intent": "smalltalk",
                    "strategy": "context_llm",
                    "standalone_query": question,
                    "where_filter": None,
                },
                "answer": build_smalltalk_reply(question),
            }

        if mode == "out_of_scope":
            return {
                "mode": "out_of_scope",
                "standalone_query": question,
                "products": [],
                "where_filter": None,
                "query_understanding": {
                    "intent": "out_of_scope",
                    "strategy": "context_llm",
                    "standalone_query": question,
                    "where_filter": None,
                },
                "answer": build_out_of_scope_reply(),
            }

        if mode == "follow_up_products" and not last_products:
            mode = "retrieve_new"

        if mode == "follow_up_products":
            return {
                "mode": "follow_up_products",
                "standalone_query": question,
                "products": last_products,
                "where_filter": last_where,
                "query_understanding": {
                    "intent": "follow_up_products",
                    "strategy": "context_llm" if llm is not None else "context_rule",
                    "standalone_query": question,
                    "expanded_query": question,
                    "where_filter": last_where,
                    "entities": rule_qu.entities,
                    "soft_preferences": rule_qu.soft_preferences,
                    "sort_by": rule_qu.sort_by,
                    "compare_targets": [],
                },
            }

        rewritten_qu = analyze_query_rule(
            standalone_query,
            has_history=True,
            has_last_products=bool(last_products),
            has_knowledge_base=has_kb,
        )
        if rewritten_qu.intent == "compare_products" and rewritten_qu.compare_targets:
            return {
                "mode": "compare_products",
                "standalone_query": standalone_query,
                "where_filter": rewritten_qu.where_filter,
                "query_understanding": rewritten_qu.to_dict(),
            }

        return {
            "mode": "retrieve_new",
            "standalone_query": standalone_query,
            "where_filter": rewritten_qu.where_filter,
            "query_understanding": rewritten_qu.to_dict(),
        }

    def contextualize(state: AdvisorState) -> dict:
        started = time.perf_counter()
        return _with_timing(state, _contextualize_impl(state), "qu_ms", started)

    def route_after_contextualize(state: AdvisorState) -> str:
        mode = state.get("mode")
        if mode in {"smalltalk", "out_of_scope", "clarify_underspecified"}:
            return "static_reply"
        if mode == "clarify_budget":
            return "clarify_budget"
        if mode == "general_advice":
            return "general_advice"
        if mode == "compare_products":
            return "compare_products"
        if mode == "follow_up_products":
            return "follow_up_products"
        return "retrieve_new"

    def static_reply(state: AdvisorState) -> dict:
        return {
            "products": [],
            "answer": str(state.get("answer") or ""),
        }

    def retrieve_knowledge(state: AdvisorState) -> dict:
        started = time.perf_counter()
        query = state.get("standalone_query") or state["question"]
        chunks = (
            knowledge_retriever.retrieve(query)
            if knowledge_retriever is not None
            else []
        )
        return _with_timing(
            state,
            {
                "knowledge_chunks": chunks,
                "products": [],
                "where_filter": None,
            },
            "retrieve_ms",
            started,
        )

    def generate_advice(state: AdvisorState) -> dict:
        started = time.perf_counter()
        chunks = list(state.get("knowledge_chunks") or [])
        if llm is None and chunks:
            answer = generate_general_advice_answer(
                None,
                question=state["question"],
                chunks=chunks,
                history=list(state.get("active_history") or []),
                summary_text=state.get("summary_text") or "",
            )
            return _with_timing(state, {"answer": answer}, "llm_ms", started)
        answer = generate_general_advice_answer(
            llm,
            question=state["question"],
            chunks=chunks,
            history=list(state.get("active_history") or []),
            summary_text=state.get("summary_text") or "",
        )
        return _with_timing(state, {"answer": answer}, "llm_ms", started)

    def clarify_budget(state: AdvisorState) -> dict:
        where_filter = state.get("where_filter") or state.get("last_where")
        category_label = extract_category_label_vi(where_filter)
        return {
            "products": [],
            "answer": f"Bạn muốn tìm {category_label} trong khoảng giá bao nhiêu?",
        }

    def retrieve(state: AdvisorState) -> dict:
        started = time.perf_counter()
        query = state.get("standalone_query") or state["question"]
        qu = state.get("query_understanding") or {}
        if qu and hasattr(retriever, "retrieve_with_plan"):
            products = retriever.retrieve_with_plan(
                query,
                where=qu.get("where_filter"),
                expanded_query=qu.get("expanded_query"),
                sort_by=qu.get("sort_by"),
                soft_preferences=qu.get("soft_preferences"),
            )
        else:
            documents = retriever.invoke(query)
            products = documents_to_products(documents)
        return _with_timing(
            state,
            {
                "products": products,
                "where_filter": retriever.last_where,
            },
            "retrieve_ms",
            started,
        )

    def retrieve_compare(state: AdvisorState) -> dict:
        started = time.perf_counter()
        query = state.get("standalone_query") or state["question"]
        qu = state.get("query_understanding") or {}
        targets = list(qu.get("compare_targets") or [])
        if targets and hasattr(retriever, "retrieve_for_comparison"):
            products = retriever.retrieve_for_comparison(
                targets,
                base_query=query,
                shared_entities=qu.get("entities"),
            )
        else:
            documents = retriever.invoke(query)
            products = documents_to_products(documents)
        return _with_timing(
            state,
            {
                "products": products,
                "where_filter": retriever.last_where,
            },
            "retrieve_ms",
            started,
        )

    def route_after_retrieve(state: AdvisorState) -> str:
        if not state.get("products"):
            return "empty"
        return "generate"

    def empty_result(state: AdvisorState) -> dict:
        where_filter = state.get("where_filter")
        last_where = state.get("last_where")
        if state.get("previous_turn_empty") and where_filter == last_where:
            started = time.perf_counter()
            answer = generate_empty_followup_answer(
                llm,
                question=state["question"],
                where_filter=where_filter or last_where,
                history=list(state.get("active_history") or []),
                summary_text=state.get("summary_text") or "",
            )
            return _with_timing(
                state,
                {
                    "mode": "empty_followup",
                    "answer": answer,
                },
                "llm_ms",
                started,
            )
        return {"answer": EMPTY_RESULT_MESSAGE}

    def generate(state: AdvisorState) -> dict:
        if llm is None:
            reason = llm_error or "Chưa cấu hình API key."
            return {"answer": f"Không thể gọi mô hình tư vấn: {reason}"}

        started = time.perf_counter()
        answer = generate_chat_answer(
            llm,
            question=state["question"],
            products=list(state.get("products") or []),
            history=list(state.get("active_history") or []),
            summary_text=state.get("summary_text") or "",
            mode=state.get("mode") or "retrieve_new",
        )
        return _with_timing(state, {"answer": answer}, "llm_ms", started)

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
    builder.add_node("static_reply", static_reply)
    builder.add_node("clarify_budget", clarify_budget)
    builder.add_node("retrieve_knowledge", retrieve_knowledge)
    builder.add_node("generate_advice", generate_advice)
    builder.add_node("retrieve", retrieve)
    builder.add_node("retrieve_compare", retrieve_compare)
    builder.add_node("empty_result", empty_result)
    builder.add_node("generate", generate)
    builder.add_node("summarize", summarize)

    builder.add_edge(START, "contextualize")
    builder.add_conditional_edges(
        "contextualize",
        route_after_contextualize,
        {
            "static_reply": "static_reply",
            "clarify_budget": "clarify_budget",
            "general_advice": "retrieve_knowledge",
            "compare_products": "retrieve_compare",
            "follow_up_products": "generate",
            "retrieve_new": "retrieve",
        },
    )
    builder.add_conditional_edges(
        "static_reply",
        route_after_answer,
        {
            "summarize": "summarize",
            "end": END,
        },
    )
    builder.add_edge("retrieve_knowledge", "generate_advice")
    builder.add_conditional_edges(
        "generate_advice",
        route_after_answer,
        {
            "summarize": "summarize",
            "end": END,
        },
    )
    builder.add_conditional_edges(
        "clarify_budget",
        route_after_answer,
        {
            "summarize": "summarize",
            "end": END,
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
        "retrieve_compare",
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
        knowledge_retriever: Any = None,
    ) -> None:
        self.retriever = retriever
        self.llm = llm
        self.llm_error = llm_error
        self.knowledge_retriever = knowledge_retriever
        self.session_store = (
            session_store if session_store is not None else ChatSessionStore()
        )
        self._graph = build_advisor_graph(
            retriever,
            llm=llm,
            llm_error=llm_error,
            knowledge_retriever=knowledge_retriever,
        )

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
        last_assistant = next(
            (msg for msg in reversed(raw_messages) if msg.get("role") == "assistant"),
            None,
        )
        previous_turn_empty = bool(
            last_assistant is not None
            and not (last_assistant.get("products") or [])
            and last_assistant.get("mode")
            in {"retrieve_new", "empty_followup", "clarify_budget"}
        )
        previous_asked_budget = bool(
            last_assistant is not None
            and last_assistant.get("mode") == "empty_followup"
        )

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
            "previous_turn_empty": previous_turn_empty,
            "previous_asked_budget": previous_asked_budget,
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
        knowledge_chunks = list(final_state.get("knowledge_chunks") or [])
        query_understanding = dict(final_state.get("query_understanding") or {})
        stage_timings_ms = dict(final_state.get("stage_timings_ms") or {})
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
            knowledge_chunks=knowledge_chunks,
            query_understanding=query_understanding,
            stage_timings_ms=stage_timings_ms,
        )
