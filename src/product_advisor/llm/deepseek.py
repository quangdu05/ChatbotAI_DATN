"""Client và thao tác sinh câu trả lời bằng DeepSeek."""

from __future__ import annotations

import os

from openai import OpenAI

from product_advisor.config import deepseek_base_url, deepseek_model
from product_advisor.llm.prompts import build_prompt


DEEPSEEK_MODEL = deepseek_model()
DEEPSEEK_BASE_URL = deepseek_base_url()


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

