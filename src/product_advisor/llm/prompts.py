"""Prompt sinh câu tư vấn có ràng buộc dữ liệu nguồn."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


def format_products_context(products: Sequence[dict]) -> str:
    """Định dạng danh sách sản phẩm đã truy xuất làm ngữ cảnh cho LLM."""
    if not products:
        return "Không có sản phẩm nào được truy xuất."

    product_sections = []
    for index, product in enumerate(products, start=1):
        metadata = product.get("metadata", {}) or {}
        safe_metadata = {
            key: value for key, value in metadata.items() if key != "source"
        }
        product_sections.append(
            "\n".join(
                [
                    f"Sản phẩm {index}:",
                    f"- Metadata: {safe_metadata}",
                    f"- Nội dung: {product.get('document', '')}",
                ]
            )
        )
    return "\n\n".join(product_sections)


def format_last_products_brief(products: Sequence[dict]) -> str:
    """Tóm tắt ngắn gọn các sản phẩm ở lượt trước cho bước phân tích ngữ cảnh."""
    if not products:
        return "Chưa có sản phẩm ở lượt trước."

    lines = []
    for index, product in enumerate(products, start=1):
        metadata = product.get("metadata", {}) or {}
        product_id = metadata.get("id", "?")
        brand = metadata.get("brand", "")
        model = metadata.get("model", "")
        category = metadata.get("category", "")
        price_display = (
            metadata.get("price_display_vnd")
            or metadata.get("price_vnd")
            or "Chưa rõ giá"
        )
        source_name = metadata.get("price_source_name", "")
        source_note = f", nguồn: {source_name}" if source_name else ""
        lines.append(
            f"{index}. [{product_id}] {brand} {model} ({category}) - "
            f"{price_display} VND{source_note}".strip()
        )
    return "\n".join(lines)


CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Bạn là bộ phân tích ngữ cảnh hội thoại cho hệ thống tư vấn sản phẩm công nghệ tiếng Việt (laptop, điện thoại, máy tính bảng).

Nhiệm vụ: dựa vào TÓM TẮT HỘI THOẠI, LỊCH SỬ GẦN ĐÂY, SẢN PHẨM LƯỢT TRƯỚC và CÂU HỎI HIỆN TẠI, hãy quyết định chế độ xử lý và viết câu truy vấn độc lập bằng tiếng Việt.

Quy tắc phân loại `mode`:
1. `"follow_up_products"`: CHỈ chọn khi `SẢN PHẨM LƯỢT TRƯỚC` đã có sản phẩm VÀ người dùng đang hỏi tiếp, so sánh, làm rõ thông số/ưu nhược điểm của chính các sản phẩm ở lượt trước mà KHÔNG đổi loại sản phẩm, KHÔNG đổi hãng, KHÔNG đặt mức giá/cấu hình tìm kiếm mới và KHÔNG yêu cầu tìm mẫu khác/mới.
2. `"retrieve_new"`: Chọn trong mọi trường hợp còn lại (câu hỏi tìm sản phẩm mới, đổi ngân sách/hãng/loại sản phẩm/RAM/ổ cứng, hỏi thêm mẫu khác, hoặc chưa có sản phẩm lượt trước).

Quy tắc viết `standalone_query`:
- Nếu `mode` là `"follow_up_products"`: giữ câu hỏi rõ nghĩa gắn với ngữ cảnh đang so sánh.
- Nếu `mode` là `"retrieve_new"`: viết lại thành câu truy vấn tìm kiếm tiếng Việt đầy đủ, tự chứa các ràng buộc còn hiệu lực từ lịch sử (như loại sản phẩm: laptop / điện thoại / máy tính bảng, hoặc nhu cầu sử dụng nếu câu hiện tại nói tắt). Không tự bịa thêm giá, hãng, RAM hay thông số mà người dùng chưa nêu.

Chỉ trả về DUY NHẤT một đối tượng JSON hợp lệ, không giải thích thêm:
{{"mode": "retrieve_new" hoặc "follow_up_products", "standalone_query": "..."}}""",
        ),
        (
            "system",
            "TÓM TẮT HỘI THOẠI TRƯỚC ĐÓ:\n{summary_text}\n\n"
            "SẢN PHẨM LƯỢT TRƯỚC:\n{last_products_brief}",
        ),
        MessagesPlaceholder("history"),
        ("human", "CÂU HỎI HIỆN TẠI: {question}"),
    ]
)


ADVISOR_CHAT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Bạn là trợ lý tư vấn sản phẩm công nghệ (laptop, điện thoại, máy tính bảng) bằng tiếng Việt.

Quy tắc bắt buộc:
- Luôn trả lời hoàn toàn bằng tiếng Việt, rõ ràng, ngắn gọn và trung thực.
- CHỈ sử dụng thông tin có trong phần DỮ LIỆU SẢN PHẨM bên dưới. Tuyệt đối không bịa hoặc suy đoán tên sản phẩm, giá, cấu hình, thời lượng pin, camera hay tính năng không có trong dữ liệu.
- Khi nêu giá sản phẩm, phải trích dẫn đúng giá theo `price_display_vnd` (kèm đơn vị VND) và nêu rõ nguồn giá theo `price_source_name` (nếu có trong metadata).
- Nếu dữ liệu chưa đủ để kết luận một tiêu chí nào đó, phải nói rõ là dữ liệu hiện tại chưa có thông tin đó.
- Không thay đổi hoặc bỏ qua giới hạn giá và loại sản phẩm trong câu hỏi.
- Khi chế độ hiện tại là `retrieve_new`: đánh giá lần lượt tất cả sản phẩm được cung cấp, không được bỏ qua sản phẩm nào; với mỗi sản phẩm ghi rõ "Phù hợp" hoặc "Không ưu tiên" so với nhu cầu; nếu không phù hợp phải cảnh báo ngắn gọn lý do và không trình bày nó như một đề xuất; với sản phẩm phù hợp giải thích ngắn gọn lý do đề xuất.
- Khi chế độ hiện tại là `follow_up_products`: trả lời trực tiếp câu hỏi so sánh hoặc làm rõ về các sản phẩm đã truy xuất ở lượt trước dựa trên DỮ LIỆU SẢN PHẨM, chỉ nêu các thông số và nhận định có căn cứ trong dữ liệu.""",
        ),
        (
            "system",
            "TÓM TẮT HỘI THOẠI TRƯỚC ĐÓ:\n{summary_text}",
        ),
        MessagesPlaceholder("history"),
        (
            "human",
            """CHẾ ĐỘ XỬ LÝ: {mode}

CÂU HỎI:
{question}

DỮ LIỆU SẢN PHẨM:
{products_context}

Hãy trả lời rõ ràng, ngắn gọn và bằng tiếng Việt.""",
        ),
    ]
)


SUMMARIZE_HISTORY_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Bạn là bộ nén ngữ cảnh hội thoại tư vấn sản phẩm bằng tiếng Việt.

Hãy cập nhật bản tóm tắt ngắn gọn bằng tiếng Việt từ TÓM TẮT TRƯỚC ĐÓ và CÁC LƯỢT HỘI THOẠI CŨ CẦN NÉN.
Yêu cầu:
- Giữ lại đầy đủ các ràng buộc của người dùng còn liên quan (loại sản phẩm, hãng, khoảng giá, RAM, dung lượng, nhu cầu sử dụng).
- Ghi nhận ngắn gọn các sản phẩm đã được gợi ý hoặc loại trừ nếu quan trọng cho lượt sau.
- Không bịa thêm thông số hoặc sản phẩm không xuất hiện trong hội thoại.
- Trả về đoạn tóm tắt súc tích bằng tiếng Việt (khoảng 3-6 câu hoặc gạch đầu dòng ngắn).""",
        ),
        (
            "system",
            "TÓM TẮT TRƯỚC ĐÓ:\n{previous_summary}",
        ),
        MessagesPlaceholder("messages"),
        ("human", "Hãy tổng hợp thành bản tóm tắt hội thoại mới nhất bằng tiếng Việt."),
    ]
)


def build_prompt(question: str, products: list[dict]) -> str:
    """Tạo prompt gồm câu hỏi và dữ liệu sản phẩm đã được ChromaDB chọn."""
    product_sections = []
    for index, product in enumerate(products, start=1):
        metadata = product["metadata"]
        safe_metadata = {
            key: value for key, value in metadata.items() if key != "source"
        }
        product_sections.append(
            "\n".join(
                [
                    f"Sản phẩm {index}:",
                    f"- Metadata: {safe_metadata}",
                    f"- Nội dung: {product['document']}",
                ]
            )
        )

    context = "\n\n".join(product_sections)
    return f"""Bạn là trợ lý tư vấn sản phẩm bằng tiếng Việt.

Quy tắc bắt buộc:
- Chỉ sử dụng thông tin trong phần DỮ LIỆU SẢN PHẨM bên dưới.
- Không tự tạo tên sản phẩm, giá, cấu hình hoặc tính năng.
- Đánh giá lần lượt tất cả sản phẩm được cung cấp, không được bỏ qua sản phẩm nào.
- Với mỗi sản phẩm, ghi rõ "Phù hợp" hoặc "Không ưu tiên" so với nhu cầu trong câu hỏi.
- Nếu sản phẩm không phù hợp nhu cầu, phải cảnh báo ngắn gọn lý do và không trình bày nó như một đề xuất.
- Với sản phẩm phù hợp, giải thích ngắn gọn lý do đề xuất.
- Nếu dữ liệu chưa đủ để kết luận, phải nói rõ điều đó.
- Không thay đổi hoặc bỏ qua giới hạn giá và loại sản phẩm trong câu hỏi.

CÂU HỎI:
{question}

DỮ LIỆU SẢN PHẨM:
{context}

Hãy trả lời rõ ràng, ngắn gọn và bằng tiếng Việt."""

