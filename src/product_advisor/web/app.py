"""Giao diện web Streamlit cho hệ thống tư vấn sản phẩm Product Advisor."""

from __future__ import annotations

import json
from typing import Any

import chromadb
from chromadb.errors import NotFoundError
import streamlit as st
from sentence_transformers import SentenceTransformer

from product_advisor.chat.graph import AdvisorChatRunner
from product_advisor.chat.session_store import ChatSessionStore
from product_advisor.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    KNOWLEDGE_COLLECTION_NAME,
    deepseek_model,
)
from product_advisor.db.repository import list_crawl_runs
from product_advisor.llm.deepseek import create_chat_model
from product_advisor.rag.index import get_chroma_sync_stamp
from product_advisor.rag.knowledge import KnowledgeRetriever
from product_advisor.rag.retriever import ProductCatalogRetriever

SAMPLE_PROMPTS = (
    "Laptop dưới 20 triệu cho sinh viên học tập, pin lâu",
    "Sinh viên học marketing dùng laptop thì có những yêu cầu gì?",
    "Điện thoại và máy tính bảng cho người lớn tuổi cần những gì?",
    "Laptop gaming RAM 16GB giá từ 20 đến 30 triệu",
)


@st.cache_resource(show_spinner="Đang tải mô hình embedding...")
def load_embedding_model() -> SentenceTransformer:
    """Tải và cache mô hình embedding một lần cho tiến trình Streamlit."""
    return SentenceTransformer(EMBEDDING_MODEL)


@st.cache_resource(max_entries=2, show_spinner="Đang tải ChromaDB...")
def load_chroma_retrievers(
    sync_stamp: tuple[int, int],
) -> tuple[ProductCatalogRetriever, KnowledgeRetriever | None, int, int]:
    """Nạp ChromaDB theo dấu thời gian đồng bộ để tự động hot-reload khi dữ liệu đổi."""
    del sync_stamp
    embedding_model = load_embedding_model()
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
    doc_count = int(collection.count())
    retriever = ProductCatalogRetriever(
        collection=collection,
        embedding_model=embedding_model,
    )

    knowledge_retriever: KnowledgeRetriever | None = None
    knowledge_count = 0
    try:
        knowledge_collection = chroma_client.get_collection(
            name=KNOWLEDGE_COLLECTION_NAME
        )
        knowledge_count = int(knowledge_collection.count())
        knowledge_retriever = KnowledgeRetriever(
            collection=knowledge_collection,
            embedding_model=embedding_model,
        )
    except NotFoundError:
        knowledge_retriever = None
        knowledge_count = 0

    return retriever, knowledge_retriever, doc_count, knowledge_count


@st.cache_resource
def get_session_store() -> ChatSessionStore:
    """Khởi tạo và cache kho lưu phiên trò chuyện (PostgreSQL v5 hoặc RAM fallback)."""
    return ChatSessionStore()


def _create_runner() -> tuple[AdvisorChatRunner, int, int, str | None]:
    """Tạo AdvisorChatRunner cùng thông tin trạng thái hệ thống."""
    sync_stamp = get_chroma_sync_stamp(CHROMA_DIR)
    retriever, knowledge_retriever, doc_count, knowledge_count = load_chroma_retrievers(
        sync_stamp
    )
    session_store = get_session_store()

    try:
        llm = create_chat_model()
        llm_error = None
    except Exception as exc:
        llm = None
        llm_error = str(exc)

    runner = AdvisorChatRunner(
        retriever=retriever,
        llm=llm,
        session_store=session_store,
        llm_error=llm_error,
        knowledge_retriever=knowledge_retriever,
    )
    return runner, doc_count, knowledge_count, llm_error


def _ensure_active_session(runner: AdvisorChatRunner) -> str:
    """Bảo đảm luôn có một session hợp lệ đang được chọn trong st.session_state."""
    active_id = st.session_state.get("active_session_id")
    if active_id and runner.get_session(active_id) is not None:
        return active_id

    sessions = runner.list_sessions(limit=50)
    if sessions:
        active_id = sessions[0]["session_id"]
    else:
        active_id = runner.new_session()["session_id"]
    st.session_state["active_session_id"] = active_id
    return active_id


def _render_product_card(product: dict[str, Any]) -> None:
    """Hiển thị thông tin tóm tắt của một sản phẩm đã truy xuất."""
    meta = product.get("metadata", product) or {}
    brand = meta.get("brand", "")
    model = meta.get("model", "")
    title = f"{brand} {model}".strip() or meta.get("id", "Sản phẩm")
    price_display = meta.get("price_display_vnd", "")
    source_name = meta.get("price_source_name", "")
    source_url = meta.get("price_source_url", "")

    with st.container(border=True):
        st.markdown(f"**{title}**")
        price_text = f"{price_display} VND" if price_display else "Chưa rõ giá"
        if source_name and source_url:
            st.markdown(f"Giá tham khảo: **{price_text}** · [{source_name}]({source_url})")
        elif source_name:
            st.markdown(f"Giá tham khảo: **{price_text}** · {source_name}")
        else:
            st.markdown(f"Giá tham khảo: **{price_text}**")


def _render_rag_details(
    *,
    mode: str,
    standalone_query: str,
    where_filter: dict[str, Any] | None,
    latency_ms: int,
    products: list[dict[str, Any]],
    knowledge_chunks: list[dict[str, Any]] | None = None,
    query_understanding: dict[str, Any] | None = None,
) -> None:
    """Hiển thị thông tin Query Understanding, truy xuất RAG và danh sách sản phẩm/tài liệu."""
    col1, col2, col3 = st.columns(3)
    col1.metric("Chế độ (mode)", mode or "N/A")
    col2.metric("Độ trễ", f"{latency_ms} ms")
    if mode == "general_advice":
        col3.metric("Đoạn cẩm nang", len(knowledge_chunks or []))
    else:
        col3.metric("Số sản phẩm", len(products))

    st.markdown(f"**Truy vấn độc lập (`standalone_query`):** `{standalone_query or 'N/A'}`")
    filter_text = (
        json.dumps(where_filter, ensure_ascii=False)
        if where_filter
        else "Không có"
    )
    st.markdown(f"**Bộ lọc (`where_filter`):** `{filter_text}`")

    if query_understanding:
        strategy = query_understanding.get("strategy") or "rule"
        soft_prefs = query_understanding.get("soft_preferences") or []
        sort_by = query_understanding.get("sort_by")
        compare_targets = query_understanding.get("compare_targets") or []
        expanded = query_understanding.get("expanded_query") or ""
        entities = query_understanding.get("entities") or {}
        aliases = entities.get("aliases_matched") or []

        summary_parts = [f"chiến lược: `{strategy}`"]
        if aliases:
            summary_parts.append(f"alias dòng máy: `{', '.join(aliases)}`")
        if soft_prefs:
            summary_parts.append(f"nhu cầu mềm: `{', '.join(soft_prefs)}`")
        if sort_by:
            summary_parts.append(f"sắp xếp: `{sort_by}`")
        if compare_targets:
            summary_parts.append(f"so sánh: `{', '.join(compare_targets)}`")
        st.markdown("**Query Understanding:** " + " · ".join(summary_parts))
        if expanded and expanded != standalone_query:
            st.markdown(f"**Truy vấn mở rộng (`expanded_query`):** `{expanded}`")

    if mode in {"smalltalk", "out_of_scope", "clarify_underspecified", "clarify_budget"}:
        st.caption("Không cần truy xuất ChromaDB cho lượt định tuyến hội thoại này.")
        return

    if mode == "general_advice":
        if knowledge_chunks:
            st.markdown("**Nguồn tài liệu tư vấn đã truy xuất:**")
            for chunk in knowledge_chunks:
                meta = chunk.get("metadata", {}) or {}
                title = meta.get("title") or "Tài liệu tư vấn"
                topic = meta.get("topic") or "general"
                with st.container(border=True):
                    st.markdown(f"**{title}** · `{topic}`")
                    st.caption(str(chunk.get("document") or "")[:360])
        else:
            st.caption("Đã trả lời theo kho tài liệu cẩm nang tư vấn.")
        return

    if products:
        st.markdown("**Sản phẩm truy xuất:**")
        for product in products:
            _render_product_card(product)
    else:
        st.caption("Không có sản phẩm nào được truy xuất ở lượt này.")


def _latest_sync_summary() -> str:
    try:
        runs = list_crawl_runs(limit=1)
    except Exception:
        return ""
    if not runs:
        return "Chưa có lần đồng bộ giá nào."
    latest = runs[0]
    finished = latest.get("finished_at") or latest.get("started_at") or ""
    return (
        f"{latest['run_type']} ({latest['retailer_key']}) · "
        f"`{latest['status']}` · {latest['success_count']}/{latest['attempted_count']}"
        + (f" · {finished[:19].replace('T', ' ')}" if finished else "")
    )


def _render_sidebar(
    runner: AdvisorChatRunner,
    *,
    doc_count: int,
    knowledge_count: int,
    active_session_id: str,
    active_session: dict[str, Any] | None,
    llm_error: str | None,
) -> None:
    """Vẽ thanh bên với trạng thái hệ thống, danh sách phiên và tóm tắt ngữ cảnh."""
    with st.sidebar:
        st.title("💻 Product Advisor")
        st.caption("Hệ thống RAG tư vấn laptop, điện thoại và máy tính bảng")

        storage_label = (
            "RAM Fallback" if runner.session_store.using_fallback else "PostgreSQL v5"
        )
        st.markdown(
            f"- **ChromaDB sản phẩm:** `{doc_count}` (`in_stock`)\n"
            f"- **Kho cẩm nang RAG:** `{knowledge_count}` đoạn\n"
            f"- **Lưu trữ phiên:** `{storage_label}`\n"
            f"- **Model:** `{deepseek_model()}`"
        )
        sync_note = _latest_sync_summary()
        if sync_note:
            st.caption(f"Đồng bộ gần nhất: {sync_note}")
        st.caption("Trang quản trị tri thức: `http://127.0.0.1:8000` (`product_advisor admin`)")
        if runner.session_store.using_fallback and runner.session_store.fallback_reason:
            st.caption(f"Chi tiết fallback: {runner.session_store.fallback_reason}")

        if llm_error:
            st.warning(f"Chưa sẵn sàng gọi DeepSeek: {llm_error}")

        st.divider()

        if st.button("+ Cuộc trò chuyện mới", use_container_width=True, type="primary"):
            created = runner.new_session()
            st.session_state["active_session_id"] = created["session_id"]
            st.rerun()

        st.subheader("Lịch sử trò chuyện")
        sessions = runner.list_sessions(limit=30)
        for sess in sessions:
            sess_id = sess["session_id"]
            title = (sess.get("title") or "Cuộc trò chuyện mới").strip()
            is_active = sess_id == active_session_id
            col_select, col_delete = st.columns([0.82, 0.18])
            with col_select:
                if st.button(
                    title,
                    key=f"select_{sess_id}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                ):
                    st.session_state["active_session_id"] = sess_id
                    st.rerun()
            with col_delete:
                if st.button(
                    "🗑️",
                    key=f"delete_{sess_id}",
                    help="Xóa cuộc trò chuyện",
                    use_container_width=True,
                ):
                    runner.delete_session(sess_id)
                    if is_active:
                        st.session_state.pop("active_session_id", None)
                    st.rerun()

        summary_text = (active_session or {}).get("summary_text", "").strip()
        if summary_text:
            with st.expander("Tóm tắt ngữ cảnh (> 6 lượt)", expanded=False):
                st.markdown(summary_text)
                st.caption(
                    f"Đã tóm tắt {(active_session or {}).get('summarized_message_count', 0)} tin nhắn đầu."
                )


def render_app() -> None:
    """Khởi tạo và hiển thị toàn bộ giao diện Streamlit."""
    st.set_page_config(
        page_title="Product Advisor RAG",
        page_icon="💻",
        layout="wide",
    )

    try:
        runner, doc_count, knowledge_count, llm_error = _create_runner()
    except Exception as exc:
        st.error(
            "Không thể khởi tạo ChromaDB hoặc mô hình embedding. "
            f"Hãy chạy `python -m product_advisor index build` trước.\n\nChi tiết: {exc}"
        )
        st.stop()
        return

    active_session_id = _ensure_active_session(runner)
    active_session = runner.get_session(active_session_id)

    _render_sidebar(
        runner,
        doc_count=doc_count,
        knowledge_count=knowledge_count,
        active_session_id=active_session_id,
        active_session=active_session,
        llm_error=llm_error,
    )

    session_title = (active_session or {}).get("title") or "Cuộc trò chuyện mới"
    st.header(session_title)
    if llm_error:
        st.info(
            "Hiện chưa cấu hình `DEEPSEEK_API_KEY`. Bạn vẫn có thể gửi câu hỏi để xem "
            "kết quả lọc và sản phẩm truy xuất từ ChromaDB."
        )

    messages = runner.get_messages(active_session_id)
    selected_prompt: str | None = None

    if not messages:
        st.markdown("Chọn nhanh một câu hỏi mẫu hoặc nhập nhu cầu của bạn bên dưới:")
        cols = st.columns(2)
        for idx, sample in enumerate(SAMPLE_PROMPTS):
            with cols[idx % 2]:
                if st.button(sample, key=f"sample_{idx}", use_container_width=True):
                    selected_prompt = sample

    turn_extras = st.session_state.setdefault("turn_extras", {})
    assistant_idx = 0
    for msg in messages:
        role = msg.get("role", "assistant")
        with st.chat_message(role):
            st.markdown(msg.get("content", ""))
            if role == "assistant":
                extra = turn_extras.get(f"{active_session_id}:{assistant_idx}", {})
                assistant_idx += 1
                with st.expander("Chi tiết truy xuất RAG & Query Understanding"):
                    _render_rag_details(
                        mode=msg.get("mode", ""),
                        standalone_query=msg.get("standalone_query", ""),
                        where_filter=msg.get("where_filter"),
                        latency_ms=int(msg.get("latency_ms") or 0),
                        products=msg.get("products") or [],
                        knowledge_chunks=extra.get("knowledge_chunks"),
                        query_understanding=extra.get("query_understanding"),
                    )

    chat_input_prompt = st.chat_input(
        "Nhập câu hỏi tư vấn laptop, điện thoại hoặc máy tính bảng..."
    )
    prompt = selected_prompt or chat_input_prompt

    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Đang phân tích câu hỏi, truy xuất và tạo câu tư vấn..."):
                result = runner.ask(active_session_id, prompt)
            turn_extras[f"{active_session_id}:{assistant_idx}"] = {
                "knowledge_chunks": result.knowledge_chunks,
                "query_understanding": result.query_understanding,
            }
            st.markdown(result.answer)
            with st.expander("Chi tiết truy xuất RAG & Query Understanding"):
                _render_rag_details(
                    mode=result.mode,
                    standalone_query=result.standalone_query,
                    where_filter=result.where_filter,
                    latency_ms=result.latency_ms,
                    products=result.products,
                    knowledge_chunks=result.knowledge_chunks,
                    query_understanding=result.query_understanding,
                )
        st.rerun()


if __name__ == "__main__":
    render_app()
