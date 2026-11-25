"""Lưu trữ phiên hội thoại trên PostgreSQL với fallback sang bộ nhớ RAM."""

from __future__ import annotations

import copy
from typing import Sequence
import uuid

import psycopg
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from product_advisor.db.connection import utc_timestamp
from product_advisor.db.repository import (
    append_chat_turn,
    create_chat_session,
    delete_chat_session,
    get_chat_messages,
    get_chat_session,
    list_chat_sessions,
)
from product_advisor.db.schema import initialize_database


class InMemorySessionStore:
    """Kho lưu phiên và lịch sử hội thoại trong RAM khi không dùng PostgreSQL."""

    def __init__(self) -> None:
        self._sessions: dict[str, dict] = {}
        self._messages: dict[str, list[dict]] = {}
        self._session_order: dict[str, int] = {}
        self._next_message_id: int = 1
        self._order_counter: int = 0

    def create_session(
        self,
        session_id: str | None = None,
        *,
        title: str = "Cuộc trò chuyện mới",
    ) -> dict:
        """Tạo phiên mới hoặc trả về phiên đã tồn tại nếu trùng session_id."""
        resolved_id = (session_id or "").strip() or uuid.uuid4().hex[:12]
        if resolved_id in self._sessions:
            return copy.deepcopy(self._sessions[resolved_id])

        now = utc_timestamp()
        self._order_counter += 1
        session = {
            "session_id": resolved_id,
            "title": title,
            "summary_text": "",
            "summarized_message_count": 0,
            "last_filter": None,
            "last_products": [],
            "created_at": now,
            "updated_at": now,
        }
        self._sessions[resolved_id] = session
        self._messages[resolved_id] = []
        self._session_order[resolved_id] = self._order_counter
        return copy.deepcopy(session)

    def get_session(self, session_id: str) -> dict | None:
        """Lấy thông tin một phiên hội thoại theo session_id."""
        session = self._sessions.get(session_id)
        return copy.deepcopy(session) if session is not None else None

    def list_sessions(self, limit: int = 20) -> list[dict]:
        """Liệt kê các phiên gần nhất theo thứ tự updated_at giảm dần."""
        if limit <= 0:
            return []
        ordered = sorted(
            self._sessions.values(),
            key=lambda item: (
                item["updated_at"],
                self._session_order.get(item["session_id"], 0),
            ),
            reverse=True,
        )
        return [copy.deepcopy(item) for item in ordered[:limit]]

    def get_messages(self, session_id: str) -> list[dict]:
        """Trả về toàn bộ danh sách tin nhắn thô của một phiên."""
        return [copy.deepcopy(msg) for msg in self._messages.get(session_id, [])]

    def append_turn(
        self,
        session_id: str,
        *,
        user_content: str,
        assistant_content: str,
        mode: str = "",
        standalone_query: str = "",
        where_filter: dict | None = None,
        products: list[dict] | None = None,
        latency_ms: int = 0,
        summary_text: str | None = None,
        summarized_message_count: int | None = None,
    ) -> None:
        """Ghi một lượt hỏi-đáp và cập nhật trạng thái phiên."""
        if session_id not in self._sessions:
            self.create_session(session_id)

        session = self._sessions[session_id]
        now = utc_timestamp()
        self._order_counter += 1
        self._session_order[session_id] = self._order_counter

        products_copy = copy.deepcopy(products) if products else []
        where_copy = copy.deepcopy(where_filter) if where_filter is not None else None
        retrieved_ids = [
            str(item.get("metadata", {}).get("id", ""))
            for item in products_copy
            if item.get("metadata", {}).get("id")
        ]

        user_message = {
            "message_id": self._next_message_id,
            "session_id": session_id,
            "role": "user",
            "content": user_content,
            "mode": "",
            "standalone_query": "",
            "where_filter": None,
            "retrieved_ids": [],
            "products": [],
            "latency_ms": 0,
            "created_at": now,
        }
        self._next_message_id += 1

        assistant_message = {
            "message_id": self._next_message_id,
            "session_id": session_id,
            "role": "assistant",
            "content": assistant_content,
            "mode": mode,
            "standalone_query": standalone_query,
            "where_filter": where_copy,
            "retrieved_ids": retrieved_ids,
            "products": products_copy,
            "latency_ms": max(0, int(latency_ms)),
            "created_at": now,
        }
        self._next_message_id += 1

        self._messages[session_id].extend([user_message, assistant_message])

        if session["title"] == "Cuộc trò chuyện mới" and user_content.strip():
            session["title"] = user_content.strip()[:60]
        session["last_filter"] = copy.deepcopy(where_copy)
        if products_copy:
            session["last_products"] = copy.deepcopy(products_copy)
        if summary_text is not None:
            session["summary_text"] = summary_text
        if summarized_message_count is not None:
            session["summarized_message_count"] = summarized_message_count
        session["updated_at"] = now

    def delete_session(self, session_id: str) -> bool:
        """Xóa phiên hội thoại và trả về True nếu phiên tồn tại."""
        if session_id not in self._sessions:
            return False
        del self._sessions[session_id]
        self._messages.pop(session_id, None)
        self._session_order.pop(session_id, None)
        return True


class ChatSessionStore:
    """Facade quản lý phiên chat: ưu tiên PostgreSQL v4, fallback RAM khi lỗi kết nối."""

    def __init__(
        self,
        database_url: str | None = None,
        *,
        prefer_memory: bool = False,
    ) -> None:
        self.database_url = database_url
        self.using_fallback = False
        self.fallback_reason: str | None = None
        self._memory = InMemorySessionStore()
        self._use_memory = prefer_memory

        if not prefer_memory:
            try:
                initialize_database(database_url)
            except (psycopg.Error, ValueError, OSError) as error:
                self._use_memory = True
                self.using_fallback = True
                self.fallback_reason = str(error)

    def create_session(
        self,
        session_id: str | None = None,
        *,
        title: str = "Cuộc trò chuyện mới",
    ) -> dict:
        if self._use_memory:
            return self._memory.create_session(session_id, title=title)
        return create_chat_session(
            session_id,
            title=title,
            database_url=self.database_url,
        )

    def get_session(self, session_id: str) -> dict | None:
        if self._use_memory:
            return self._memory.get_session(session_id)
        return get_chat_session(session_id, database_url=self.database_url)

    def list_sessions(self, limit: int = 20) -> list[dict]:
        if self._use_memory:
            return self._memory.list_sessions(limit=limit)
        return list_chat_sessions(limit=limit, database_url=self.database_url)

    def get_messages(self, session_id: str) -> list[dict]:
        if self._use_memory:
            return self._memory.get_messages(session_id)
        return get_chat_messages(session_id, database_url=self.database_url)

    def append_turn(
        self,
        session_id: str,
        *,
        user_content: str,
        assistant_content: str,
        mode: str = "",
        standalone_query: str = "",
        where_filter: dict | None = None,
        products: list[dict] | None = None,
        latency_ms: int = 0,
        summary_text: str | None = None,
        summarized_message_count: int | None = None,
    ) -> None:
        if self._use_memory:
            self._memory.append_turn(
                session_id,
                user_content=user_content,
                assistant_content=assistant_content,
                mode=mode,
                standalone_query=standalone_query,
                where_filter=where_filter,
                products=products,
                latency_ms=latency_ms,
                summary_text=summary_text,
                summarized_message_count=summarized_message_count,
            )
            return

        append_chat_turn(
            session_id,
            user_content=user_content,
            assistant_content=assistant_content,
            mode=mode,
            standalone_query=standalone_query,
            where_filter=where_filter,
            products=products,
            latency_ms=latency_ms,
            summary_text=summary_text,
            summarized_message_count=summarized_message_count,
            database_url=self.database_url,
        )

    def delete_session(self, session_id: str) -> bool:
        if self._use_memory:
            return self._memory.delete_session(session_id)
        return delete_chat_session(session_id, database_url=self.database_url)


def unsummarized_lc_messages(
    session: dict,
    messages: list[dict],
) -> list[BaseMessage]:
    """Chuyển phần tin nhắn chưa tóm tắt thành danh sách LangChain BaseMessage."""
    summarized_count = max(0, int(session.get("summarized_message_count") or 0))
    lc_messages: list[BaseMessage] = []
    for message in messages[summarized_count:]:
        content = str(message.get("content") or "")
        if message.get("role") == "user":
            lc_messages.append(HumanMessage(content=content))
        else:
            lc_messages.append(AIMessage(content=content))
    return lc_messages


class SessionChatMessageHistory(BaseChatMessageHistory):
    """Adapter BaseChatMessageHistory đọc/ghi lịch sử từ ChatSessionStore."""

    def __init__(
        self,
        store: ChatSessionStore,
        session_id: str,
        *,
        only_unsummarized: bool = False,
    ) -> None:
        super().__init__()
        self.store = store
        self.session_id = session_id
        self.only_unsummarized = only_unsummarized
        self._pending_user_content: str | None = None

    @property
    def messages(self) -> list[BaseMessage]:
        raw_messages = self.store.get_messages(self.session_id)
        if self.only_unsummarized:
            session = self.store.get_session(self.session_id) or {
                "summarized_message_count": 0
            }
            return unsummarized_lc_messages(session, raw_messages)
        return unsummarized_lc_messages({"summarized_message_count": 0}, raw_messages)

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        for message in messages:
            if isinstance(message, HumanMessage):
                if self._pending_user_content is not None:
                    self.store.append_turn(
                        self.session_id,
                        user_content=self._pending_user_content,
                        assistant_content="",
                    )
                self._pending_user_content = str(message.content)
            elif isinstance(message, AIMessage):
                user_content = self._pending_user_content or ""
                self._pending_user_content = None
                self.store.append_turn(
                    self.session_id,
                    user_content=user_content,
                    assistant_content=str(message.content),
                )

    def clear(self) -> None:
        self._pending_user_content = None
        self.store.delete_session(self.session_id)
        self.store.create_session(self.session_id)
