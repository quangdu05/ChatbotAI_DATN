"""Dịch vụ hỏi đáp tương tác đa lượt trên terminal."""

from __future__ import annotations

import chromadb
from chromadb.errors import NotFoundError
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
from product_advisor.llm.deepseek import create_chat_model
from product_advisor.rag.knowledge import KnowledgeRetriever
from product_advisor.rag.retriever import ProductCatalogRetriever


def print_products(products: list[dict]) -> None:
    """In danh sách truy xuất để vẫn xem được kết quả nếu DeepSeek gặp lỗi."""
    print("\nSản phẩm được truy xuất:")
    for index, product in enumerate(products, start=1):
        metadata = product["metadata"]
        print(
            f"{index}. {metadata['brand']} {metadata['model']} "
            f"- {metadata['price_display_vnd']} VND"
        )


def make_answer_cache_key(question: str, products: list[dict]) -> tuple:
    """Tạo khóa cache để câu hỏi lặp lại không tiêu thêm request DeepSeek."""
    product_versions = tuple(
        (
            product["metadata"].get("id"),
            product["metadata"].get("price_vnd"),
        )
        for product in products
    )
    return question.strip().casefold(), product_versions


def _print_sessions(sessions: list[dict], active_session_id: str) -> None:
    if not sessions:
        print("Chưa có phiên hội thoại nào.")
        return
    print("\nDanh sách phiên hội thoại:")
    for session in sessions:
        marker = "*" if session["session_id"] == active_session_id else " "
        print(
            f"{marker} {session['session_id']} | {session['title']} "
            f"(cập nhật: {session['updated_at']})"
        )


def _print_history(session: dict | None, messages: list[dict]) -> None:
    if session and session.get("summary_text"):
        print(
            f"\nTóm tắt ngữ cảnh ({session.get('summarized_message_count', 0)} tin nhắn cũ):"
        )
        print(session["summary_text"])
    if not messages:
        print("Phiên hiện tại chưa có tin nhắn nào.")
        return
    print("\nLịch sử hội thoại:")
    for message in messages:
        role_label = "Bạn" if message.get("role") == "user" else "Trợ lý"
        print(f"[{role_label}] {message.get('content', '')}")


def main(argv: list[str] | None = None) -> int:
    """Mở ChromaDB, kết nối session store và chạy hội thoại đa lượt."""
    if argv:
        raise SystemExit("Lệnh chat không nhận thêm tham số.")

    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma_client.get_collection(name=COLLECTION_NAME)

    # Tải model từ cache local; không tải lại dữ liệu CSV.
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    retriever = ProductCatalogRetriever(
        collection=collection,
        embedding_model=embedding_model,
    )
    knowledge_retriever: KnowledgeRetriever | None = None
    try:
        knowledge_collection = chroma_client.get_collection(
            name=KNOWLEDGE_COLLECTION_NAME
        )
        knowledge_retriever = KnowledgeRetriever(
            collection=knowledge_collection,
            embedding_model=embedding_model,
        )
    except NotFoundError:
        knowledge_retriever = None

    try:
        llm = create_chat_model()
        llm_error = None
    except ValueError as error:
        llm = None
        llm_error = str(error)

    session_store = ChatSessionStore()
    runner = AdvisorChatRunner(
        retriever=retriever,
        llm=llm,
        session_store=session_store,
        llm_error=llm_error,
        knowledge_retriever=knowledge_retriever,
    )

    storage_label = (
        f"RAM Fallback ({session_store.fallback_reason})"
        if session_store.using_fallback
        else "PostgreSQL v4"
    )
    print(f"Lưu trữ phiên: {storage_label} | Mô hình: {deepseek_model()}")
    if llm_error:
        print(f"Cảnh báo LLM: {llm_error}")

    current_session = runner.new_session()
    print(f"Phiên hiện tại: {current_session['session_id']}")
    print("Lệnh hỗ trợ: /new, /sessions, /session <id>, /history, exit")

    while True:
        try:
            raw_input = input(
                f"\n[{current_session['session_id']}] Nhập câu hỏi: "
            )
        except (EOFError, KeyboardInterrupt):
            print()
            break

        text = raw_input.strip()
        if not text:
            continue
        if text.lower() in {"exit", "quit"}:
            break

        if text == "/new":
            current_session = runner.new_session()
            print(f"Đã tạo phiên mới: {current_session['session_id']}")
            continue

        if text == "/sessions":
            _print_sessions(runner.list_sessions(), current_session["session_id"])
            continue

        if text == "/session" or text.startswith("/session "):
            parts = text.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                print("Cú pháp: /session <id>")
                continue
            target_id = parts[1].strip()
            found = runner.get_session(target_id)
            if found is None:
                print(f"Không tìm thấy phiên: {target_id}")
                continue
            current_session = found
            print(
                f"Đã chuyển sang phiên: {current_session['session_id']} "
                f"({current_session['title']})"
            )
            continue

        if text == "/history":
            session_id = current_session["session_id"]
            _print_history(runner.get_session(session_id), runner.get_messages(session_id))
            continue

        try:
            result = runner.ask(current_session["session_id"], text)
        except Exception as error:
            print(
                "\nKhông thể xử lý câu hỏi "
                f"({type(error).__name__}): {error}"
            )
            continue

        if result.where_filter:
            print(f"Điều kiện lọc: {result.where_filter}")
        qu = result.query_understanding or {}
        qu_notes = []
        if qu.get("strategy"):
            qu_notes.append(f"chiến lược={qu['strategy']}")
        if qu.get("sort_by"):
            qu_notes.append(f"sắp xếp={qu['sort_by']}")
        if qu.get("soft_preferences"):
            qu_notes.append(f"nhu cầu={','.join(qu['soft_preferences'])}")
        qu_suffix = f" | QU({'; '.join(qu_notes)})" if qu_notes else ""
        print(f"Chế độ: {result.mode} | Truy vấn: {result.standalone_query}{qu_suffix}")

        if result.products:
            print_products(result.products)

        print(f"\nTư vấn ({result.latency_ms} ms):\n{result.answer}")

    return 0


if __name__ == "__main__":
    main()
