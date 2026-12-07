"""Prompt sinh câu tư vấn có ràng buộc dữ liệu nguồn."""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


_CATEGORY_LABELS_VI = {
    "laptop": "laptop",
    "smartphone": "điện thoại",
    "tablet": "máy tính bảng",
}


def _iter_filter_conditions(where: dict | None) -> list[dict]:
    if not where:
        return []
    if "$and" in where and isinstance(where["$and"], list):
        return [item for item in where["$and"] if isinstance(item, dict)]
    return [where]


def _format_million_number(amount: int) -> str:
    return f"{amount / 1_000_000:.4f}".rstrip("0").rstrip(".")


def _format_price_token(amount: int) -> str:
    if amount >= 1_000_000:
        return f"{_format_million_number(amount)} triệu"
    return f"{amount} vnd"


def extract_category_label_vi(where: dict | None) -> str:
    """Lấy nhãn loại sản phẩm tiếng Việt từ filter ChromaDB."""
    for condition in _iter_filter_conditions(where):
        category_cond = condition.get("category")
        if isinstance(category_cond, dict) and "$eq" in category_cond:
            category = str(category_cond["$eq"])
            if category in _CATEGORY_LABELS_VI:
                return _CATEGORY_LABELS_VI[category]
    return "sản phẩm"


def format_price_constraint_vi(where: dict | None) -> str:
    """Chuyển điều kiện price_vnd trong filter sang cụm tiếng Việt có thể parse lại."""
    bounds: dict[str, int] = {}
    for condition in _iter_filter_conditions(where):
        price_cond = condition.get("price_vnd")
        if not isinstance(price_cond, dict):
            continue
        for operator, value in price_cond.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                bounds[operator] = int(value)

    if "$gte" in bounds and "$lte" in bounds:
        low, high = bounds["$gte"], bounds["$lte"]
        if low >= 1_000_000 and high >= 1_000_000:
            return f"từ {_format_million_number(low)} đến {_format_million_number(high)} triệu"
        return f"từ {_format_price_token(low)} đến {_format_price_token(high)}"
    if "$lt" in bounds:
        return f"dưới {_format_price_token(bounds['$lt'])}"
    if "$lte" in bounds:
        return f"tối đa {_format_price_token(bounds['$lte'])}"
    if "$gt" in bounds:
        return f"trên {_format_price_token(bounds['$gt'])}"
    if "$gte" in bounds:
        return f"từ {_format_price_token(bounds['$gte'])}"
    return ""


def format_filter_vi(where: dict | None) -> str:
    """Diễn giải bộ lọc ChromaDB thành cụm mô tả tiếng Việt ngắn gọn."""
    if not where:
        return ""

    category = ""
    brands: list[str] = []
    ram_text = ""
    storage_text = ""
    weight_text = ""
    battery_text = ""
    charging_text = ""
    camera_text = ""

    def _format_num_op(cond: dict, unit: str) -> str:
        if "$eq" in cond:
            return f"{cond['$eq']}{unit}"
        if "$gte" in cond:
            return f"từ {cond['$gte']}{unit}"
        if "$gt" in cond:
            return f"trên {cond['$gt']}{unit}"
        if "$lte" in cond:
            return f"tối đa {cond['$lte']}{unit}"
        if "$lt" in cond:
            return f"dưới {cond['$lt']}{unit}"
        return ""

    for condition in _iter_filter_conditions(where):
        if "category" in condition and isinstance(condition["category"], dict):
            val = str(condition["category"].get("$eq") or "")
            category = _CATEGORY_LABELS_VI.get(val, val)
        if "brand" in condition and isinstance(condition["brand"], dict):
            brand_cond = condition["brand"]
            if "$eq" in brand_cond:
                brands = [str(brand_cond["$eq"])]
            elif "$in" in brand_cond and isinstance(brand_cond["$in"], list):
                brands = [str(item) for item in brand_cond["$in"] if item]
        if "ram_gb" in condition and isinstance(condition["ram_gb"], dict):
            val_text = _format_num_op(condition["ram_gb"], "GB")
            if val_text:
                ram_text = f"RAM {val_text}"
        if "storage_gb" in condition and isinstance(condition["storage_gb"], dict):
            cond = condition["storage_gb"]
            op_key, raw_val = next(iter(cond.items())) if cond else ("", 0)
            if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                val_num = int(raw_val)
                size_str = (
                    f"{val_num // 1024}TB"
                    if val_num >= 1024 and val_num % 1024 == 0
                    else f"{val_num}GB"
                )
                prefix = {"\$gte": "từ ", "$gt": "trên ", "$lte": "tối đa ", "$lt": "dưới "}.get(op_key, "")
                storage_text = f"bộ nhớ {prefix}{size_str}"
        if "weight_kg" in condition and isinstance(condition["weight_kg"], dict):
            val_text = _format_num_op(condition["weight_kg"], "kg")
            if val_text:
                weight_text = f"nặng {val_text}"
        if "battery_mah" in condition and isinstance(condition["battery_mah"], dict):
            val_text = _format_num_op(condition["battery_mah"], "mAh")
            if val_text:
                battery_text = f"pin {val_text}"
        if "charging_w" in condition and isinstance(condition["charging_w"], dict):
            val_text = _format_num_op(condition["charging_w"], "W")
            if val_text:
                charging_text = f"sạc {val_text}"
        if "camera_mp" in condition and isinstance(condition["camera_mp"], dict):
            val_text = _format_num_op(condition["camera_mp"], "MP")
            if val_text:
                camera_text = f"camera {val_text}"

    parts: list[str] = []
    if category:
        parts.append(category)
    if brands:
        parts.append("/".join(brands))
    price_text = format_price_constraint_vi(where)
    if price_text:
        parts.append(price_text)
    for extra in (ram_text, storage_text, weight_text, battery_text, charging_text, camera_text):
        if extra:
            parts.append(extra)
    return " ".join(parts)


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


def format_knowledge_context(chunks: Sequence[dict]) -> str:
    """Định dạng các đoạn tài liệu cẩm nang đã truy xuất làm ngữ cảnh cho LLM."""
    if not chunks:
        return "Không có tài liệu tư vấn phù hợp trong kho tri thức."

    sections: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        metadata = chunk.get("metadata", {}) or {}
        title = metadata.get("title") or "Tài liệu tư vấn"
        topic = metadata.get("topic") or "general"
        sections.append(
            "\n".join(
                [
                    f"Tài liệu {index} — Nguồn: {title} (chủ đề: {topic}):",
                    str(chunk.get("document") or "").strip(),
                ]
            )
        )
    return "\n\n".join(sections)


GENERAL_ADVICE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Bạn là trợ lý tư vấn công nghệ bằng tiếng Việt cho hệ thống.

Nhiệm vụ: trả lời câu hỏi về tiêu chí, yêu cầu hoặc kinh nghiệm chọn mua thiết bị CHỈ DỰA TRÊN phần `TÀI LIỆU TRI THỨC TƯ VẤN` được cung cấp bên dưới.

Quy tắc bắt buộc:
- Luôn trả lời hoàn toàn bằng tiếng Việt, rõ ràng, có cấu trúc gạch đầu dòng dễ đọc.
- CHỈ sử dụng kiến thức có trong `TÀI LIỆU TRI THỨC TƯ VẤN`. Không tự bịa thêm tên model sản phẩm cụ thể, giá bán tại cửa hàng hoặc thông số không có trong tài liệu.
- Trả lời tự nhiên như một chuyên viên tư vấn thực thụ; KHÔNG dùng các cụm mở đầu máy móc như "Dựa trên tài liệu tư vấn", "Theo tài liệu được cung cấp", "Theo kho tri thức". Hãy đi thẳng vào câu trả lời (ví dụ: "Với nhu cầu làm việc văn phòng, bạn nên ưu tiên các tiêu chí sau:").
- Cuối câu trả lời, lịch sự gợi ý người dùng cho biết ngân sách hoặc yêu cầu cụ thể nếu muốn tìm các mẫu máy đang còn hàng phù hợp.""",
        ),
        (
            "system",
            "TÓM TẮT HỘI THOẠI TRƯỚC ĐÓ:\n{summary_text}",
        ),
        MessagesPlaceholder("history"),
        (
            "human",
            """CÂU HỎI:
{question}

TÀI LIỆU TRI THỨC TƯ VẤN:
{knowledge_context}

Hãy tổng hợp câu trả lời súc tích, thực tế bằng tiếng Việt và nêu rõ nguồn trích dẫn.""",
        ),
    ]
)


QUERY_UNDERSTANDING_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Bạn là bộ hiểu truy vấn (Query Understanding) cho hệ thống tư vấn sản phẩm công nghệ tiếng Việt (laptop, điện thoại, máy tính bảng).

Hãy phân tích câu hỏi hiện tại thành JSON chuẩn gồm các trường sau:
- "intent": chọn đúng 1 giá trị trong:
  + "product_search": muốn tìm hoặc được gợi ý thiết bị cụ thể (laptop/điện thoại/máy tính bảng).
  + "compare_products": muốn so sánh trực tiếp 2 hãng hoặc 2 mẫu sản phẩm cụ thể.
  + "general_advice": hỏi tiêu chí, kinh nghiệm hoặc yêu cầu chọn máy chung chung (không tìm model cụ thể).
  + "clarify_underspecified": câu quá mơ hồ không có nhu cầu lẫn loại máy/ngân sách.
  + "smalltalk": chào hỏi, cảm ơn, hỏi danh tính/chức năng chatbot.
  + "out_of_scope": hỏi sản phẩm/chủ đề ngoài laptop, điện thoại và máy tính bảng (ví dụ: tủ lạnh, tivi, thời tiết, nấu ăn...).
- "category": "laptop", "smartphone", "tablet" hoặc null nếu không rõ.
- "brands": danh sách tên hãng chuẩn (ví dụ ["ASUS"], ["Samsung", "Xiaomi"]) hoặc [].
- "soft_preferences": danh sách các nhu cầu suy ra từ ngữ cảnh trong tập:
  ["battery", "lightweight", "camera", "fast_charging", "gaming", "programming", "design", "student", "office", "elderly"].
- "sort_by": null hoặc 1 giá trị trong ["price_asc", "price_desc", "weight_asc", "battery_desc", "charging_desc", "camera_desc"].
- "compare_targets": danh sách 2 đối tượng nếu intent là "compare_products", ngược lại [].
- "standalone_query": câu truy vấn tiếng Việt ngắn gọn, rõ nghĩa để tìm kiếm ngữ nghĩa.

Chỉ trả về DUY NHẤT một đối tượng JSON hợp lệ, không giải thích thêm.""",
        ),
        (
            "human",
            "CÂU HỎI: {question}\nTHỰC THỂ ĐÃ NHẬN DIỆN TỪ RULE: {rule_entities_json}",
        ),
    ]
)


CONTEXTUALIZE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Bạn là bộ phân tích ngữ cảnh hội thoại cho hệ thống tư vấn sản phẩm công nghệ tiếng Việt (laptop, điện thoại, máy tính bảng).

Nhiệm vụ: dựa vào TÓM TẮT HỘI THOẠI, LỊCH SỬ GẦN ĐÂY, SẢN PHẨM LƯỢT TRƯỚC và CÂU HỎI HIỆN TẠI, hãy quyết định chế độ xử lý và viết câu truy vấn độc lập bằng tiếng Việt.

Quy tắc phân loại `mode`:
1. `"smalltalk"`: Khi người dùng chào hỏi, cảm ơn, tạm biệt hoặc hỏi chức năng/danh tính của trợ lý (ví dụ: "bạn có thể làm gì", "bạn là ai", "cảm ơn").
2. `"out_of_scope"`: Khi người dùng hỏi chủ đề/sản phẩm hoàn toàn ngoài laptop, điện thoại và máy tính bảng (ví dụ: tủ lạnh, thời tiết, nấu ăn...).
3. `"follow_up_products"`: CHỈ chọn khi `SẢN PHẨM LƯỢT TRƯỚC` đã có sản phẩm (KHÔNG phải "Chưa có sản phẩm ở lượt trước.") VÀ người dùng đang hỏi tiếp, so sánh, làm rõ thông số/ưu nhược điểm của chính các sản phẩm ở lượt trước mà KHÔNG đổi loại sản phẩm, KHÔNG đổi hãng, KHÔNG đặt mức giá/cấu hình tìm kiếm mới và KHÔNG yêu cầu tìm mẫu khác/mới. Nếu `SẢN PHẨM LƯỢT TRƯỚC` trống, KHÔNG BAO GIỜ chọn `"follow_up_products"`.
4. `"retrieve_new"`: Chọn trong mọi trường hợp còn lại (câu hỏi tìm sản phẩm mới, đổi ngân sách/hãng/loại sản phẩm/RAM/ổ cứng, hỏi thêm mẫu khác, hoặc lượt trước không có sản phẩm).

Quy tắc viết `standalone_query`:
- Nếu `mode` là `"smalltalk"` hoặc `"out_of_scope"`: giữ nguyên câu hỏi hiện tại, KHÔNG ghép thêm điều kiện sản phẩm cũ.
- Nếu `mode` là `"follow_up_products"`: giữ câu hỏi rõ nghĩa gắn với ngữ cảnh đang so sánh.
- Nếu `mode` là `"retrieve_new"`: viết lại thành câu truy vấn tìm kiếm tiếng Việt đầy đủ, tự chứa các ràng buộc còn hiệu lực từ `BỘ LỌC LƯỢT TRƯỚC` và lịch sử:
  + Nếu lượt trước không có sản phẩm và câu hiện tại hỏi tiếp nhưng không nêu mức giá mới (ví dụ: "Máy nào nhẹ nhất?"), phải giữ nguyên cả loại sản phẩm và mức giá trong `BỘ LỌC LƯỢT TRƯỚC`.
  + Nếu người dùng đổi sang loại sản phẩm khác (ví dụ đổi từ laptop sang tablet/điện thoại) nhưng KHÔNG nêu mức giá mới và KHÔNG yêu cầu bỏ giới hạn giá, hãy đổi sang loại sản phẩm mới và giữ nguyên mức giá trong `BỘ LỌC LƯỢT TRƯỚC` (ví dụ: "máy tính bảng dưới 5 triệu").
  + Nếu người dùng nêu mức giá mới hoặc yêu cầu bỏ giới hạn giá thì cập nhật hoặc bỏ mức giá tương ứng. Không tự bịa thêm hãng, RAM hay thông số mà người dùng chưa nêu.

Chỉ trả về DUY NHẤT một đối tượng JSON hợp lệ, không giải thích thêm:
{{"mode": "retrieve_new" | "follow_up_products" | "smalltalk" | "out_of_scope", "standalone_query": "..."}}""",
        ),
        (
            "system",
            "TÓM TẮT HỘI THOẠI TRƯỚC ĐÓ:\n{summary_text}\n\n"
            "BỘ LỌC LƯỢT TRƯỚC:\n{last_filter_description}\n\n"
            "SẢN PHẨM LƯỢT TRƯỚC:\n{last_products_brief}",
        ),
        MessagesPlaceholder("history"),
        ("human", "CÂU HỎI HIỆN TẠI: {question}"),
    ]
)


EMPTY_FOLLOW_UP_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """Bạn là trợ lý tư vấn sản phẩm công nghệ bằng tiếng Việt.

Tình huống hiện tại: truy xuất dữ liệu trả về 0 sản phẩm cho điều kiện `{filter_description}`.

Quy tắc bắt buộc:
- Luôn trả lời ngắn gọn, tự nhiên và lịch sự hoàn toàn bằng tiếng Việt.
- CẤM TUYỆT ĐỐI nhắc tên model, giá tiền hay thông số của bất kỳ sản phẩm nào (kể cả những sản phẩm ở các lượt trước đó hoặc kiến thức bên ngoài).
- Nêu rõ rằng hiện không có sản phẩm nào phù hợp với điều kiện `{filter_description}` như người dùng đã yêu cầu phía trên, nên bạn chưa thể chọn hoặc so sánh theo tiêu chí người dùng vừa hỏi.
- Hỏi rõ người dùng có muốn tìm ở mức giá khác không.""",
        ),
        (
            "system",
            "TÓM TẮT HỘI THOẠI TRƯỚC ĐÓ:\n{summary_text}",
        ),
        MessagesPlaceholder("history"),
        ("human", "CÂU HỎI HIỆN TẠI CỦA NGƯỜI DÙNG: {question}"),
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
- Khi chế độ hiện tại là `compare_products`: lập bảng hoặc mục đối chiếu trực tiếp từng sản phẩm được truy xuất (giá tham khảo theo `price_display_vnd` kèm `price_source_name`, cấu hình chính, ưu điểm, hạn chế) và rút ra gợi ý nên chọn máy nào theo từng nhu cầu dựa hoàn toàn trên DỮ LIỆU SẢN PHẨM.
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

