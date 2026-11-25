"""Giao diện web Streamlit cho hệ thống tư vấn sản phẩm Product Advisor."""

from __future__ import annotations

import json
from typing import Any

import chromadb
import streamlit as st
from sentence_transformers import SentenceTransformer

from product_advisor.chat.graph import AdvisorChatRunner
from product_advisor.chat.session_store import ChatSessionStore
from product_advisor.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    deepseek_model,
)
from product_advisor.llm.deepseek import create_chat_model
from product_advisor.rag.retriever import ProductCatalogRetriever

SAMPLE_PROMPTS = (
    "Laptop dưới 20 triệu cho sinh viên học tập, pin lâu",
    "Điện thoại Samsung chụp ảnh đẹp khoảng 15 triệu",
    "Máy tính bảng nhẹ dưới 12 triệu để ghi chú và đọc tài liệu",
    "Laptop gaming RAM 16GB giá từ 20 đến 30 triệu",
)


@st.cache_resource(show_spinner="Đang tải ChromaDB và mô hình embedding...")
def load_retriever_resources() -> tuple[Any, SentenceTransformer, ProductCatalogRetriever]:
    """Tải và cache ChromaDB collection cùng mô hình embedding."""
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma_client.get_collection(name=COLLECTION_NAME)
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    retriever = ProductCatalogRetriever(
        collection=collection,
        embedding_model=embedding_model,
    )
    return collection, embedding_model, retriever


@st.cache_resource
def get_session_store() -> ChatSessionStore:
    """Khởi tạo và cache kho lưu phiên trò chuyện (PostgreSQL v4 hoặc RAM fallback)."""
    return ChatSessionStore()


def _create_runner() -> tuple[AdvisorChatRunner, int, str | None]:
    """Tạo AdvisorChatRunner cùng thông tin trạng thái hệ thống."""
    collection, _, retriever = load_retriever_resources()
    doc_count = int(collection.count())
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
    )
    return runner, doc_count, llm_error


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
) -> None:
    """Hiển thị thông tin truy xuất RAG và danh sách sản phẩm trong expander."""
    col1, col2, col3 = st.columns(3)
    col1.metric("Chế độ (mode)", mode or "N/A")
    col2.metric("Độ trễ", f"{latency_ms} ms")
    col3.metric("Số sản phẩm", len(products))

    st.markdown(f"**Truy vấn độc lập (`standalone_query`):** `{standalone_query or 'N/A'}`")
    filter_text = (
        json.dumps(where_filter, ensure_ascii=False)
        if where_filter
        else "Không có"
    )
    st.markdown(f"**Bộ lọc (`where_filter`):** `{filter_text}`")

    if products:
        st.markdown("**Sản phẩm truy xuất:**")
        for product in products:
            _render_product_card(product)
    else:
        st.caption("Không có sản phẩm nào được truy xuất ở lượt này.")


def _render_sidebar(
    runner: AdvisorChatRunner,
    *,
    doc_count: int,
    active_session_id: str,
    active_session: dict[str, Any] | None,
    llm_error: str | None,
) -> None:
    """Vẽ thanh bên với trạng thái hệ thống, danh sách phiên và tóm tắt ngữ cảnh."""
    with st.sidebar:
        st.title("💻 Product Advisor")
        st.caption("Hệ thống RAG tư vấn laptop, điện thoại và máy tính bảng")

        storage_label = (
            "RAM Fallback" if runner.session_store.using_fallback else "PostgreSQL v4"
        )
        st.markdown(
            f"- **ChromaDB:** `{doc_count}` sản phẩm (`in_stock`)\n"
            f"- **Lưu trữ phiên:** `{storage_label}`\n"
            f"- **Model:** `{deepseek_model()}`"
        )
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
        runner, doc_count, llm_error = _create_runner()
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

    for msg in messages:
        role = msg.get("role", "assistant")
        with st.chat_message(role):
            st.markdown(msg.get("content", ""))
            if role == "assistant":
                with st.expander("Chi tiết truy xuất RAG & Sản phẩm"):
                    _render_rag_details(
                        mode=msg.get("mode", ""),
                        standalone_query=msg.get("standalone_query", ""),
                        where_filter=msg.get("where_filter"),
                        latency_ms=int(msg.get("latency_ms") or 0),
                        products=msg.get("products") or [],
                    )

    chat_input_prompt = st.chat_input(
        "Nhập câu hỏi tư vấn laptop, điện thoại hoặc máy tính bảng..."
    )
    prompt = selected_prompt or chat_input_prompt

    if prompt:
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Đang truy xuất sản phẩm và tạo câu tư vấn..."):
                result = runner.ask(active_session_id, prompt)
            st.markdown(result.answer)
            with st.expander("Chi tiết truy xuất RAG & Sản phẩm"):
                _render_rag_details(
                    mode=result.mode,
                    standalone_query=result.standalone_query,
                    where_filter=result.where_filter,
                    latency_ms=result.latency_ms,
                    products=result.products,
                )
        st.rerun()


if __name__ == "__main__":
    render_app()
