"""Client và thao tác sinh câu trả lời bằng DeepSeek."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from openai import OpenAI
from pydantic import BaseModel, ValidationError

from product_advisor.config import (
    deepseek_base_url,
    deepseek_model,
    llm_disable_thinking,
)
from product_advisor.llm.prompts import (
    ADVISOR_CHAT_PROMPT,
    CONTEXTUALIZE_PROMPT,
    SUMMARIZE_HISTORY_PROMPT,
    build_prompt,
    format_last_products_brief,
    format_products_context,
)
from product_advisor.rag.filters import extract_filter


DEEPSEEK_MODEL = deepseek_model()
DEEPSEEK_BASE_URL = deepseek_base_url()

_EMPTY_PRODUCTS_MESSAGE = "Không tìm thấy sản phẩm phù hợp với điều kiện của bạn."
_CATEGORY_QUERY_TERMS = {
    "laptop": "laptop",
    "smartphone": "điện thoại",
    "tablet": "máy tính bảng",
}
_FOLLOW_UP_CUE_PATTERN = re.compile(
    r"(?:"
    r"so\s*sánh|so\s*sanh|"
    r"máy\s+trên|may\s+tren|sản\s+phẩm\s+trên|san\s+pham\s+tren|"
    r"mẫu\s+trên|mau\s+tren|lựa\s+chọn\s+trên|lua\s+chon\s+tren|"
    r"vừa\s+rồi|vua\s+roi|vừa\s+gợi\s+ý|vua\s+goi\s+y|vừa\s+nêu|vua\s+neu|"
    r"máy\s+đầu|may\s+dau|máy\s+thứ|may\s+thu|"
    r"cái\s+đầu|cai\s+dau|cái\s+thứ|cai\s+thu|"
    r"mẫu\s+đầu|mau\s+dau|mẫu\s+thứ|mau\s+thu|"
    r"con\s+đầu|con\s+dau|con\s+thứ|con\s+thu|"
    r"máy\s+nào|may\s+nao|cái\s+nào|cai\s+nao|mẫu\s+nào|mau\s+nao|"
    r"chiếc\s+nào|chiec\s+nao|con\s+nào|con\s+nao|"
    r"giữa\s+(?:2|hai|3|ba)|giua\s+(?:2|hai|3|ba)|"
    r"trong\s+(?:số\s+đó|so\s+do|mấy|may|các|cac|những|nhung|2|hai|3|ba)|"
    r"tốt\s+hơn|tot\s+hon|mạnh\s+hơn|manh\s+hon|nhẹ\s+hơn|nhe\s+hon|"
    r"rẻ\s+hơn|re\s+hon|đáng\s+mua\s+hơn|dang\s+mua\s+hon|phù\s+hợp\s+hơn|phu\s+hop\s+hon|"
    r"nên\s+chọn|nen\s+chon|chọn\s+máy|chon\s+may|lấy\s+máy|lay\s+may|"
    r"ưu\s+nhược|uu\s+nhuoc|nhược\s+điểm|nhuoc\s+diem|"
    r"chi\s+tiết\s+hơn|chi\s+tiet\s+hon|cụ\s+thể\s+hơn|cu\s+the\s+hon|"
    r"thông\s+số\s+của|thong\s+so\s+cua"
    r")"
)
_NEW_SEARCH_CUE_PATTERN = re.compile(
    r"\b(?:"
    r"tìm\s+thêm|tim\s+them|gợi\s+ý\s+thêm|goi\s+y\s+them|đề\s+xuất\s+thêm|de\s+xuat\s+them|"
    r"mẫu\s+khác|mau\s+khac|máy\s+khác|may\s+khac|sản\s+phẩm\s+khác|san\s+pham\s+khac|"
    r"lựa\s+chọn\s+khác|lua\s+chon\s+khac|loại\s+khác|loai\s+khac"
    r")\b"
)


class TurnContextDecision(BaseModel):
    """Kết quả phân tích ngữ cảnh lượt hỏi hiện tại."""

    mode: Literal["retrieve_new", "follow_up_products"] = "retrieve_new"
    standalone_query: str


def _iter_filter_conditions(where: dict | None) -> list[dict]:
    if not where:
        return []
    if "$and" in where and isinstance(where["$and"], list):
        return [item for item in where["$and"] if isinstance(item, dict)]
    return [where]


def _has_filter_key(where: dict | None, key: str) -> bool:
    return any(key in condition for condition in _iter_filter_conditions(where))


def _extract_category_from_filter(where: dict | None) -> str | None:
    for condition in _iter_filter_conditions(where):
        category_cond = condition.get("category")
        if isinstance(category_cond, dict) and "$eq" in category_cond:
            value = category_cond["$eq"]
            if isinstance(value, str) and value:
                return value
    return None


def _message_text(content: object) -> str:
    """Chuẩn hóa content của LangChain message về chuỗi thuần."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(part for part in parts if part).strip()
    if content is None:
        return ""
    return str(content).strip()


def _extract_json_payload(raw_text: str) -> str | None:
    cleaned = raw_text.strip()
    if not cleaned:
        return None

    fence_match = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fence_match:
        return fence_match.group(1).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return None


def create_chat_model(
    model_name: str | None = None,
    *,
    temperature: float = 0.2,
) -> ChatOpenAI:
    """Tạo LangChain ChatOpenAI trỏ tới endpoint DeepSeek/OpenAI-compatible."""
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Thiếu DEEPSEEK_API_KEY trong file .env.")

    kwargs: dict[str, object] = {
        "model": model_name or deepseek_model(),
        "api_key": api_key,
        "base_url": deepseek_base_url(),
        "temperature": temperature,
        "timeout": 130.0,
        "max_retries": 0,
    }
    if llm_disable_thinking():
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    return ChatOpenAI(**kwargs)


def fallback_contextualize(
    question: str,
    history: Sequence[BaseMessage],
    last_products: Sequence[dict],
) -> TurnContextDecision:
    """Phân tích ngữ cảnh bằng luật cục bộ khi không dùng hoặc lỗi LLM."""
    clean_question = question.strip()
    if not clean_question:
        return TurnContextDecision(mode="retrieve_new", standalone_query=clean_question)

    current_filter = extract_filter(clean_question)
    has_new_category = _has_filter_key(current_filter, "category")
    has_new_price = _has_filter_key(current_filter, "price_vnd")
    has_new_brand = _has_filter_key(current_filter, "brand")
    normalized = clean_question.casefold()

    if (
        last_products
        and not has_new_category
        and not has_new_price
        and not has_new_brand
        and not _NEW_SEARCH_CUE_PATTERN.search(normalized)
        and _FOLLOW_UP_CUE_PATTERN.search(normalized)
    ):
        return TurnContextDecision(
            mode="follow_up_products",
            standalone_query=clean_question,
        )

    standalone_query = clean_question
    if not has_new_category:
        for message in reversed(history):
            if getattr(message, "type", "") != "human":
                continue
            hist_text = _message_text(getattr(message, "content", ""))
            if not hist_text:
                continue
            hist_category = _extract_category_from_filter(extract_filter(hist_text))
            if hist_category and hist_category in _CATEGORY_QUERY_TERMS:
                category_term = _CATEGORY_QUERY_TERMS[hist_category]
                standalone_query = f"{category_term} {clean_question}"
                break

    return TurnContextDecision(
        mode="retrieve_new",
        standalone_query=standalone_query,
    )


def parse_turn_context_decision(
    raw_text: str,
    fallback: TurnContextDecision,
) -> TurnContextDecision:
    """Parse JSON quyết định ngữ cảnh từ LLM, hỗ trợ code fence và văn bản bao quanh."""
    payload_text = _extract_json_payload(raw_text)
    if not payload_text:
        return fallback

    try:
        data = json.loads(payload_text)
        if not isinstance(data, dict):
            return fallback
        decision = TurnContextDecision.model_validate(data)
    except (json.JSONDecodeError, ValidationError):
        return fallback

    cleaned_query = decision.standalone_query.strip()
    if not cleaned_query:
        return fallback
    return TurnContextDecision(
        mode=decision.mode,
        standalone_query=cleaned_query,
    )


def contextualize_question(
    llm: BaseChatModel,
    *,
    question: str,
    summary_text: str,
    history: Sequence[BaseMessage],
    last_products: Sequence[dict],
) -> TurnContextDecision:
    """Dùng LLM phân loại lượt hỏi và viết standalone_query, tự fallback nếu lỗi."""
    fallback = fallback_contextualize(question, history, last_products)
    prompt_value = CONTEXTUALIZE_PROMPT.invoke(
        {
            "question": question,
            "summary_text": summary_text.strip() or "Chưa có tóm tắt.",
            "history": list(history),
            "last_products_brief": format_last_products_brief(last_products),
        }
    )
    try:
        response = llm.invoke(prompt_value)
        raw_text = _message_text(getattr(response, "content", response))
        decision = parse_turn_context_decision(raw_text, fallback)
    except Exception:
        return fallback

    if decision.mode == "follow_up_products" and not last_products:
        return TurnContextDecision(
            mode="retrieve_new",
            standalone_query=decision.standalone_query,
        )
    return decision


def generate_chat_answer(
    llm: BaseChatModel,
    *,
    question: str,
    products: list[dict],
    history: Sequence[BaseMessage],
    summary_text: str = "",
    mode: str = "retrieve_new",
) -> str:
    """Sinh câu trả lời tư vấn đa lượt từ danh sách sản phẩm đã truy xuất."""
    if not products:
        return _EMPTY_PRODUCTS_MESSAGE

    prompt_value = ADVISOR_CHAT_PROMPT.invoke(
        {
            "question": question,
            "products_context": format_products_context(products),
            "history": list(history),
            "summary_text": summary_text.strip() or "Chưa có tóm tắt.",
            "mode": mode,
        }
    )
    response = llm.invoke(prompt_value)
    answer = _message_text(getattr(response, "content", response))
    if not answer:
        raise RuntimeError("DeepSeek không trả về nội dung.")
    return answer


def summarize_conversation(
    llm: BaseChatModel,
    *,
    previous_summary: str,
    messages_to_summarize: Sequence[BaseMessage],
) -> str:
    """Nén các lượt hội thoại cũ thành bản tóm tắt tiếng Việt ngắn gọn."""
    clean_previous = previous_summary.strip()
    if not messages_to_summarize:
        return clean_previous

    prompt_value = SUMMARIZE_HISTORY_PROMPT.invoke(
        {
            "previous_summary": clean_previous or "Chưa có tóm tắt trước đó.",
            "messages": list(messages_to_summarize),
        }
    )
    response = llm.invoke(prompt_value)
    summary = _message_text(getattr(response, "content", response))
    return summary or clean_previous


def create_deepseek_client() -> OpenAI:
    """Tạo DeepSeek client và báo lỗi rõ ràng khi chưa có API key."""
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Thiếu DEEPSEEK_API_KEY trong file .env.")
    return OpenAI(
        api_key=api_key,
        base_url=DEEPSEEK_BASE_URL,
        # Cho DeepSeek tối đa 120 giây phản hồi khi dịch vụ đang tải cao.
        # Không tự động retry để tránh tiêu tốn thêm quota API.
        timeout=130.0,
        max_retries=0,
    )


def generate_answer(
    client: OpenAI,
    question: str,
    products: list[dict],
    model_name: str = DEEPSEEK_MODEL,
) -> str:
    """Nhờ DeepSeek tạo câu tư vấn chỉ từ các sản phẩm đã truy xuất."""
    if not products:
        return "Không tìm thấy sản phẩm phù hợp với điều kiện của bạn."

    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": build_prompt(question, products)}],
        stream=False,
        extra_body={"thinking": {"type": "disabled"}},
    )
    answer = (response.choices[0].message.content or "").strip()
    if not answer:
        raise RuntimeError("DeepSeek không trả về nội dung.")
    return answer

