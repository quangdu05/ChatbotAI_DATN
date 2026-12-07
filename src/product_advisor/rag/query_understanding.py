"""Tầng Query Understanding lai (Rule/Regex + kiểm chứng kết quả LLM Structured Output)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from product_advisor.rag.filters import (
    SUPPORTED_BRANDS,
    compose_where_filter,
    expand_retrieval_query,
    extract_entities,
)


VALID_INTENTS = frozenset(
    {
        "product_search",
        "follow_up_products",
        "compare_products",
        "general_advice",
        "clarify_underspecified",
        "smalltalk",
        "out_of_scope",
    }
)

VALID_SORT_BY = frozenset(
    {
        "price_asc",
        "price_desc",
        "weight_asc",
        "battery_desc",
        "charging_desc",
        "camera_desc",
    }
)

_CANONICAL_BRAND_SET = frozenset(SUPPORTED_BRANDS.values())
_BRAND_BY_LOWER = {name.casefold(): name for name in SUPPORTED_BRANDS.values()}

_SMALLTALK_PATTERN = re.compile(
    r"^(?:"
    r"(?:xin\s+)?chào(?:\s+(?:bạn|shop|ad|admin|trợ\s+lý|mình|em|anh|chị|nhé|nha|ạ))*|"
    r"(?:xin\s+)?chao(?:\s+(?:ban|shop|ad|admin|tro\s+ly|nha|nhe|a))*|"
    r"hello|hi|hey|alo|good\s+(?:morning|afternoon|evening)|"
    r"cảm\s+ơn(?:\s+(?:bạn|nhiều|rất\s+nhiều|shop|ad|ạ|nhé))*|"
    r"cam\s+on(?:\s+(?:ban|nhieu|rat\s+nhieu|shop|ad|a|nhe))*|thanks|thank\s+you|"
    r"tạm\s+biệt(?:\s+(?:bạn|nhé|ạ))*|tam\s+biet(?:\s+ban)?|bye|goodbye|"
    r"(?:bạn|ban|bot|trợ\s+lý|tro\s+ly|em)\s+(?:là\s+ai|la\s+ai)(?:\s+(?:vậy|nhỉ|thế|ạ))?|"
    r"(?:bạn|ban|bot|ai|trợ\s+lý|tro\s+ly|hệ\s+thống|he\s+thong|shop|ad|em)"
    r"(?:\s+này|\s+nay)?"
    r"\s+(?:có\s+thể\s+|co\s+the\s+|biết\s+|biet\s+)?"
    r"(?:làm|lam|giúp|giup|hỗ\s+trợ|ho\s+tro|tư\s+vấn|tu\s+van)"
    r"(?:\s+(?:được|duoc|cho\s+(?:mình|tôi|em)|mình|tôi|em))*"
    r"\s+(?:những\s+|nhung\s+)?gì(?:\s+(?:vậy|vay|nhỉ|nhi|thế|the|ạ|a|được|cho\s+mình))?|"
    r"giới\s+thiệu\s+về\s+(?:bạn|hệ\s+thống)|hướng\s+dẫn\s+sử\s+dụng"
    r")[\s!?.,~]*$",
    re.IGNORECASE,
)

_OUT_OF_SCOPE_PATTERN = re.compile(
    r"(?:"
    r"tủ\s+lạnh|tu\s+lanh|máy\s+giặt|may\s+giat|điều\s+hòa|dieu\s+hoa|máy\s+lạnh|may\s+lanh|"
    r"\btivi\b|\btv\b|nồi\s+cơm|noi\s+com|bếp\s+từ|bep\s+tu|lò\s+vi\s+sóng|lo\s+vi\s+song|"
    r"máy\s+lọc\s+không\s+khí|robot\s+hút\s+bụi|"
    r"xe\s+máy|xe\s+may|ô\s+tô|o\s+to|xe\s+đạp|xe\s+dap|"
    r"thời\s+tiết|thoi\s+tiet|dự\s+báo\s+thời\s+tiết|"
    r"nấu\s+ăn|nau\s+an|công\s+thức\s+nấu|món\s+ăn|phở\s+bò|"
    r"chứng\s+khoán|chung\s+khoan|tiền\s+ảo|bitcoin|giá\s+vàng|gia\s+vang|"
    r"vé\s+máy\s+bay|khách\s+sạn|du\s+lịch|du\s+lich|"
    r"đồng\s+hồ\s+thông\s+minh|smartwatch|tai\s+nghe|loa\s+bluetooth|máy\s+ảnh\s+dslr|"
    r"quần\s+áo|giày\s+dép|mỹ\s+phẩm|thuốc\s+chữa\s+bệnh"
    r")",
    re.IGNORECASE,
)

_COMPARE_CUE_PATTERN = re.compile(
    r"(?:so\s*sánh|so\s*sanh|đối\s+chiếu|doi\s+chieu|khác\s+nhau\s+gì\s+giữa|nên\s+chọn\s+.*?\s+(?:hay|hoặc|vs|với))",
    re.IGNORECASE,
)

_PREVIOUS_REF_PATTERN = re.compile(
    r"(?:máy\s+trên|may\s+tren|mẫu\s+trên|mau\s+tren|sản\s+phẩm\s+trên|"
    r"vừa\s+rồi|vua\s+roi|vừa\s+gợi\s+ý|2\s+máy\s+(?:đó|này|trên)|hai\s+máy\s+(?:đó|này|trên)|"
    r"3\s+máy\s+(?:đó|này|trên)|mấy\s+máy\s+(?:đó|này|trên))",
    re.IGNORECASE,
)

_SOFT_PREFERENCE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("battery", r"\b(?:pin|battery)\b|pin\s+(?:trâu|lâu|khỏe|bền|lớn)"),
    ("lightweight", r"mỏng\s+nhẹ|mong\s+nhe|\bnhẹ\b|\bnhe\b|gọn\s+nhẹ|di\s+động|mang\s+đi\s+(?:học|làm)"),
    ("camera", r"chụp\s+ảnh|chup\s+anh|camera|quay\s+phim|quay\s+video|chụp\s+hình|selfie"),
    ("fast_charging", r"sạc\s+nhanh|sac\s+nhanh|fast\s+charg"),
    ("gaming", r"\b(?:chơi\s+game|choi\s+game|gaming|game)\b"),
    ("programming", r"lập\s+trình|lap\s+trinh|\bcode\b|\bcntt\b|công\s+nghệ\s+thông\s+tin|kỹ\s+thuật|docker"),
    ("design", r"đồ\s+họa|do\s+hoa|thiết\s+kế|thiet\s+ke|dựng\s+video|edit\s+video|photoshop|premiere|kiến\s+trúc|3d"),
    ("student", r"sinh\s+viên|sinh\s+vien|học\s+tập|hoc\s+tap|học\s+sinh|học\s+online|marketing|kinh\s+tế"),
    ("office", r"văn\s+phòng|van\s+phong|word|excel|powerpoint|làm\s+việc|công\s+việc|công\s+tác"),
    ("elderly", r"người\s+lớn\s+tuổi|nguoi\s+lon\s+tuoi|ông\s+bà|bố\s+mẹ|ba\s+mẹ|người\s+già"),
)

_PREFERENCE_EXPANSIONS: dict[str, str] = {
    "battery": "long battery life large battery battery capacity pin lâu",
    "lightweight": "mỏng nhẹ di động gọn nhẹ lightweight portable",
    "camera": "camera chụp ảnh đẹp sắc nét OIS quay phim",
    "fast_charging": "sạc nhanh công suất cao fast charging",
    "gaming": "chơi game gaming đồ họa rời tản nhiệt hiệu năng cao",
    "programming": "lập trình CNTT đa nhiệm CPU mạnh RAM lớn",
    "design": "đồ họa thiết kế màn hình chuẩn màu hiệu năng cao GPU",
    "student": "sinh viên học tập văn phòng pin lâu bền bỉ",
    "office": "văn phòng làm việc mỏng nhẹ pin lâu bàn phím tốt",
    "elderly": "người lớn tuổi màn hình lớn dễ nhìn pin lâu loa to",
}

_SORT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("price_asc", r"rẻ\s+nhất|re\s+nhat|giá\s+thấp\s+nhất|gia\s+thap\s+nhat|tiết\s+kiệm\s+nhất"),
    ("price_desc", r"đắt\s+nhất|dat\s+nhat|cao\s+cấp\s+nhất|cao\s+cap\s+nhat|xịn\s+nhất|mắc\s+nhất"),
    ("weight_asc", r"nhẹ\s+nhất|nhe\s+nhat|mỏng\s+nhẹ\s+nhất|gọn\s+nhẹ\s+nhất"),
    ("battery_desc", r"pin\s+(?:trâu|lâu|khỏe|lớn)\s+nhất|pin\s+tot\s+nhat|pin\s+tốt\s+nhất"),
    ("charging_desc", r"sạc\s+nhanh\s+nhất|sac\s+nhanh\s+nhat"),
    ("camera_desc", r"camera\s+(?:đẹp|tốt|xịn|cao)\s+nhất|chụp\s+ảnh\s+đẹp\s+nhất"),
)

_GENERAL_ADVICE_CUE_PATTERN = re.compile(
    r"(?:"
    r"cần\s+(?:có\s+)?những\s+gì|can\s+(?:co\s+)?nhung\s+gi|"
    r"phải\s+(?:cần\s+|có\s+)+những\s+gì|phai\s+(?:can\s+|co\s+)+nhung\s+gi|"
    r"(?:có\s+)?những\s+yêu\s+cầu\s+gì|(?:co\s+)?nhung\s+yeu\s+cau\s+gi|"
    r"yêu\s+cầu\s+(?:những\s+)?gì|yeu\s+cau\s+(?:nhung\s+)?gi|"
    r"tiêu\s+chí|tieu\s+chi|"
    r"cần\s+chú\s+ý\s+(?:những\s+)?gì|can\s+chu\s+y\s+(?:nhung\s+)?gi|"
    r"cần\s+lưu\s+ý\s+(?:những\s+)?gì|can\s+luu\s+y\s+(?:nhung\s+)?gi|"
    r"kinh\s+nghiệm\s+chọn|kinh\s+nghiem\s+chon|"
    r"cách\s+chọn|cach\s+chon|"
    r"nên\s+chọn\s+cấu\s+hình|nen\s+chon\s+cau\s+hinh|"
    r"cấu\s+hình\s+tối\s+thiểu|cau\s+hinh\s+toi\s+thieu|"
    r"cần\s+cấu\s+hình\s+(?:như\s+thế\s+nào|ra\s+sao|gì)|"
    r"can\s+cau\s+hinh\s+(?:nhu\s+the\s+nao|ra\s+sao|gi)|"
    r"bao\s+nhiêu\s*(?:gb\s*)?ram|ram\s+bao\s+nhiêu\s+(?:là\s+)?đủ|"
    r"chọn\s+mua\s+.*?(?:như\s+thế\s+nào|ra\s+sao|cần\s+gì)|"
    r"mua\s+.*?cần\s+lưu\s+ý"
    r")",
    re.IGNORECASE,
)

_CATALOG_SEARCH_CUE_PATTERN = re.compile(
    r"(?:"
    r"tìm\s+(?:máy|laptop|điện\s+thoại|tablet|máy\s+tính\s+bảng)|"
    r"tim\s+(?:may|laptop|dien\s+thoai|tablet|may\s+tinh\s+bang)|"
    r"gợi\s+ý\s+(?:mẫu|máy|vài|một\s+vài)|goi\s+y\s+(?:mau|may|vai|mot\s+vai)|"
    r"giới\s+thiệu\s+(?:mẫu|máy)|gioi\s+thieu\s+(?:mau|may)|"
    r"có\s+(?:máy|laptop|mẫu|điện\s+thoại|tablet)\s+nào|"
    r"co\s+(?:may|laptop|mau|dien\s+thoai|tablet)\s+nao|"
    r"mẫu\s+nào|mau\s+nao|so\s+sánh\s+\d|máy\s+trên|may\s+tren"
    r")",
    re.IGNORECASE,
)

_UNDERSPECIFIED_PATTERN = re.compile(
    r"^(?:"
    r"(?:hãy\s+|giúp\s+mình\s+|mình\s+muốn\s+|em\s+muốn\s+|cho\s+mình\s+|cần\s+)?"
    r"(?:tư\s+vấn|tu\s+van|gợi\s+ý|goi\s+y|tìm|tim|mua|chọn|chon|xem)"
    r"(?:\s+(?:giúp|cho\s+mình|một\s+chiếc|1\s+chiếc|một\s+cái|vài\s+mẫu))?"
    r"\s+(?:laptop|máy\s+tính\s+xách\s+tay|điện\s+thoại|dien\s+thoai|smartphone|"
    r"máy\s+tính\s+bảng|may\s+tinh\s+bang|tablet|máy)"
    r"(?:\s+(?:đi|di|nhé|nhe|ạ|a|với|voi|giúp\s+mình|nào|tốt))?"
    r")[\s?!.,~]*$",
    re.IGNORECASE,
)


@dataclass(slots=True)
class QueryUnderstandingResult:
    """Kết quả phân tích câu hỏi có cấu trúc của tầng Query Understanding."""

    intent: str
    strategy: str
    original_query: str
    standalone_query: str
    expanded_query: str
    where_filter: dict | None
    entities: dict[str, Any] = field(default_factory=dict)
    soft_preferences: list[str] = field(default_factory=list)
    sort_by: str | None = None
    compare_targets: list[str] = field(default_factory=list)
    needs_llm_refinement: bool = False
    clarification_message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "strategy": self.strategy,
            "standalone_query": self.standalone_query,
            "expanded_query": self.expanded_query,
            "where_filter": self.where_filter,
            "entities": {
                "category": self.entities.get("category"),
                "brands": list(self.entities.get("brands") or []),
                "aliases_matched": list(self.entities.get("aliases_matched") or []),
                "price_conditions": list(self.entities.get("price_conditions") or []),
                "ram": self.entities.get("ram"),
                "storage": self.entities.get("storage"),
                "weight_kg": self.entities.get("weight_kg"),
                "battery_mah": self.entities.get("battery_mah"),
                "charging_w": self.entities.get("charging_w"),
                "camera_mp": self.entities.get("camera_mp"),
            },
            "soft_preferences": list(self.soft_preferences),
            "sort_by": self.sort_by,
            "compare_targets": list(self.compare_targets),
        }


def detect_smalltalk(question: str) -> bool:
    clean = " ".join(question.strip().split())
    if not clean:
        return False
    return bool(_SMALLTALK_PATTERN.fullmatch(clean))


def detect_out_of_scope(question: str, entities: dict[str, Any] | None = None) -> bool:
    clean = question.strip()
    if not clean:
        return False
    parsed = entities if entities is not None else extract_entities(clean)
    if parsed.get("category") or parsed.get("brands"):
        return False
    return bool(_OUT_OF_SCOPE_PATTERN.search(clean))


def detect_soft_preferences(question: str) -> list[str]:
    lowered = question.casefold()
    found: list[str] = []
    for name, pattern in _SOFT_PREFERENCE_PATTERNS:
        if re.search(pattern, lowered):
            found.append(name)
    return found


def detect_sort_by(question: str) -> str | None:
    lowered = question.casefold()
    for sort_key, pattern in _SORT_PATTERNS:
        if re.search(pattern, lowered):
            return sort_key
    return None


def detect_compare_targets(question: str, entities: dict[str, Any]) -> list[str]:
    """Tách các hãng hoặc tên model cụ thể khi người dùng yêu cầu so sánh trực tiếp."""
    clean = question.strip()
    if not clean or _PREVIOUS_REF_PATTERN.search(clean):
        return []
    if not _COMPARE_CUE_PATTERN.search(clean):
        return []

    brands = list(entities.get("brands") or [])
    pair_match = re.search(
        r"(?:so\s*sánh|so\s*sanh|đối\s+chiếu|nên\s+chọn)\s+(.+?)\s+(?:và|với|hay|hoặc|vs\.?)\s+([^?.!]+)",
        clean,
        re.IGNORECASE,
    )
    if pair_match:
        left = re.sub(
            r"^(?:điện\s+thoại|laptop|máy\s+tính\s+bảng|tablet|máy|giữa)\s+",
            "",
            pair_match.group(1).strip(),
            flags=re.IGNORECASE,
        ).strip(" ,")
        right = re.sub(
            r"\s+(?:tầm|khoảng|dưới|trên|từ|cái\s+nào|máy\s+nào|tốt\s+hơn|đáng\s+mua).*$",
            "",
            pair_match.group(2).strip(),
            flags=re.IGNORECASE,
        ).strip(" ,")
        if left and right and left.casefold() != right.casefold():
            return [left, right]

    if len(brands) >= 2:
        return brands[:3]
    return []


def is_rule_general_advice(question: str, entities: dict[str, Any] | None = None) -> bool:
    clean = question.strip()
    if not clean:
        return False
    parsed = entities if entities is not None else extract_entities(clean)
    if (
        parsed.get("price_conditions")
        or parsed.get("brands")
        or parsed.get("ram")
        or parsed.get("storage")
        or parsed.get("weight_kg")
        or parsed.get("battery_mah")
        or parsed.get("charging_w")
        or parsed.get("camera_mp")
    ):
        return False
    lowered = clean.casefold()
    if _CATALOG_SEARCH_CUE_PATTERN.search(lowered):
        return False
    return bool(_GENERAL_ADVICE_CUE_PATTERN.search(lowered))


def detect_underspecified(
    question: str,
    entities: dict[str, Any],
    soft_preferences: Sequence[str],
    sort_by: str | None,
) -> bool:
    """Phát hiện câu quá chung chung thiếu cả ngân sách, hãng, thông số lẫn nhu cầu."""
    if (
        entities.get("brands")
        or entities.get("price_conditions")
        or entities.get("ram")
        or entities.get("storage")
        or entities.get("weight_kg")
        or entities.get("battery_mah")
        or entities.get("charging_w")
        or entities.get("camera_mp")
        or soft_preferences
        or sort_by
    ):
        return False
    return bool(_UNDERSPECIFIED_PATTERN.fullmatch(question.strip()))


def expand_query_with_preferences(
    query: str,
    soft_preferences: Sequence[str],
) -> str:
    """Mở rộng câu truy vấn đa nhu cầu cho tìm kiếm ngữ nghĩa ChromaDB."""
    base = expand_retrieval_query(query).strip().rstrip(".!?")
    lowered = base.casefold()
    additions: list[str] = []
    for pref in soft_preferences:
        if pref == "battery":
            continue
        expansion = _PREFERENCE_EXPANSIONS.get(pref)
        if expansion and expansion.casefold() not in lowered:
            additions.append(expansion)
    if not additions:
        return expand_retrieval_query(query)
    return f"{base}. {' '.join(additions)}"


def build_clarification_message(category: str | None) -> str:
    labels = {
        "laptop": "laptop",
        "smartphone": "điện thoại",
        "tablet": "máy tính bảng",
    }
    target = labels.get(category or "", "thiết bị (laptop, điện thoại hay máy tính bảng)")
    return (
        f"Để tư vấn chính xác mẫu {target} phù hợp nhất, bạn cho mình biết thêm:\n"
        "1. **Ngân sách dự kiến** (ví dụ: dưới 15 triệu, từ 15–20 triệu...)\n"
        "2. **Nhu cầu chính** (học tập, văn phòng, chơi game, chụp ảnh, mỏng nhẹ hay pin lâu)?"
    )


def build_smalltalk_reply(question: str) -> str:
    lowered = question.casefold()
    if "cảm ơn" in lowered or "cam on" in lowered or "thank" in lowered:
        return (
            "Không có gì ạ! Nếu bạn cần tìm thêm laptop, điện thoại hoặc máy tính bảng "
            "theo mức giá và nhu cầu cụ thể thì cứ nhắn mình nhé."
        )
    if "tạm biệt" in lowered or "tam biet" in lowered or "bye" in lowered:
        return "Chào tạm biệt bạn! Hẹn gặp lại khi bạn cần tư vấn chọn thiết bị công nghệ."
    return (
        "Xin chào! Mình là trợ lý chuyên tư vấn **laptop, điện thoại "
        "và máy tính bảng** theo giá bán lẻ thực tế.\n\n"
        "Bạn có thể hỏi mình theo các cách như:\n"
        "- *\"Laptop mỏng nhẹ dưới 20 triệu RAM từ 16GB cho sinh viên\"*\n"
        "- *\"So sánh điện thoại Samsung và Xiaomi tầm 10 triệu\"*\n"
        "- *\"Sinh viên học marketing dùng laptop thì có những yêu cầu gì?\"*"
    )


def build_out_of_scope_reply() -> str:
    return (
        "Xin lỗi, hiện tại mình chỉ hỗ trợ tư vấn **laptop, điện thoại và máy tính bảng** "
        "(cùng các tiêu chí chọn mua liên quan), chưa hỗ trợ lĩnh vực ngoài phạm vi này.\n\n"
        "Nếu bạn đang tìm mua hoặc so sánh laptop, smartphone hay tablet, hãy cho mình biết "
        "ngân sách và nhu cầu để mình gợi ý nhé!"
    )


def analyze_query_rule(
    question: str,
    *,
    has_history: bool = False,
    has_last_products: bool = False,
    has_knowledge_base: bool = False,
) -> QueryUnderstandingResult:
    """Phân tích câu hỏi bằng lớp Rule/Regex tốc độ 0ms trước khi cân nhắc LLM."""
    del has_last_products
    clean = question.strip()
    entities = extract_entities(clean)
    where_filter = compose_where_filter(entities)
    soft_preferences = detect_soft_preferences(clean)
    sort_by = detect_sort_by(clean)
    expanded_query = expand_query_with_preferences(clean, soft_preferences)

    if not entities.get("category") and not entities.get("brands") and detect_smalltalk(clean):
        return QueryUnderstandingResult(
            intent="smalltalk",
            strategy="rule",
            original_query=clean,
            standalone_query=clean,
            expanded_query=clean,
            where_filter=None,
            entities=entities,
        )

    if detect_out_of_scope(clean, entities):
        return QueryUnderstandingResult(
            intent="out_of_scope",
            strategy="rule",
            original_query=clean,
            standalone_query=clean,
            expanded_query=clean,
            where_filter=None,
            entities=entities,
        )

    if has_knowledge_base and is_rule_general_advice(clean, entities):
        return QueryUnderstandingResult(
            intent="general_advice",
            strategy="rule",
            original_query=clean,
            standalone_query=clean,
            expanded_query=clean,
            where_filter=None,
            entities=entities,
            soft_preferences=soft_preferences,
        )

    compare_targets = detect_compare_targets(clean, entities)
    if compare_targets:
        return QueryUnderstandingResult(
            intent="compare_products",
            strategy="rule",
            original_query=clean,
            standalone_query=clean,
            expanded_query=expanded_query,
            where_filter=where_filter,
            entities=entities,
            soft_preferences=soft_preferences,
            sort_by=sort_by,
            compare_targets=compare_targets,
        )

    if not has_history and detect_underspecified(clean, entities, soft_preferences, sort_by):
        return QueryUnderstandingResult(
            intent="clarify_underspecified",
            strategy="rule",
            original_query=clean,
            standalone_query=clean,
            expanded_query=clean,
            where_filter=where_filter,
            entities=entities,
            clarification_message=build_clarification_message(entities.get("category")),
        )

    needs_llm = (
        not has_history
        and where_filter is None
        and len(clean.split()) >= 3
    )

    return QueryUnderstandingResult(
        intent="product_search",
        strategy="rule",
        original_query=clean,
        standalone_query=clean,
        expanded_query=expanded_query,
        where_filter=where_filter,
        entities=entities,
        soft_preferences=soft_preferences,
        sort_by=sort_by,
        needs_llm_refinement=needs_llm,
    )


def merge_llm_query_analysis(
    rule_result: QueryUnderstandingResult,
    llm_payload: dict[str, Any],
    *,
    has_knowledge_base: bool = False,
) -> QueryUnderstandingResult:
    """Gộp kết quả LLM Structured Output vào Rule result với kiểm chứng chặt chống bịa filter."""
    raw_intent = str(llm_payload.get("intent") or "").strip()
    intent = raw_intent if raw_intent in VALID_INTENTS else rule_result.intent
    if intent == "general_advice" and not has_knowledge_base:
        intent = "product_search"
    if intent == "follow_up_products":
        intent = "product_search"

    if rule_result.where_filter is not None and intent in {"smalltalk", "out_of_scope"}:
        intent = rule_result.intent

    entities = dict(rule_result.entities)
    llm_category = str(llm_payload.get("category") or "").strip().casefold()
    if not entities.get("category") and llm_category in {"laptop", "smartphone", "tablet"}:
        entities["category"] = llm_category

    llm_brands_raw = llm_payload.get("brands")
    if not entities.get("brands") and isinstance(llm_brands_raw, list):
        validated_brands: list[str] = []
        for item in llm_brands_raw:
            canonical = _BRAND_BY_LOWER.get(str(item).strip().casefold())
            if canonical and canonical in _CANONICAL_BRAND_SET and canonical not in validated_brands:
                validated_brands.append(canonical)
        if validated_brands:
            entities["brands"] = validated_brands

    verified_where = compose_where_filter(entities)

    soft_prefs = list(rule_result.soft_preferences)
    raw_prefs = llm_payload.get("soft_preferences")
    if isinstance(raw_prefs, list):
        for pref in raw_prefs:
            key = str(pref).strip().casefold()
            if key in _PREFERENCE_EXPANSIONS and key not in soft_prefs:
                soft_prefs.append(key)

    raw_sort = str(llm_payload.get("sort_by") or "").strip().casefold()
    sort_by = rule_result.sort_by or (raw_sort if raw_sort in VALID_SORT_BY else None)

    standalone = str(llm_payload.get("standalone_query") or "").strip() or rule_result.standalone_query
    compare_targets = list(rule_result.compare_targets)
    if intent == "compare_products" and not compare_targets:
        raw_targets = llm_payload.get("compare_targets")
        if isinstance(raw_targets, list):
            compare_targets = [str(t).strip() for t in raw_targets if str(t).strip()][:3]

    expanded = expand_query_with_preferences(standalone, soft_prefs)
    clarification = (
        build_clarification_message(entities.get("category"))
        if intent == "clarify_underspecified"
        else rule_result.clarification_message
    )

    return QueryUnderstandingResult(
        intent=intent,
        strategy="hybrid_llm",
        original_query=rule_result.original_query,
        standalone_query=standalone,
        expanded_query=expanded,
        where_filter=verified_where if intent in {"product_search", "compare_products"} else None,
        entities=entities,
        soft_preferences=soft_prefs,
        sort_by=sort_by,
        compare_targets=compare_targets,
        needs_llm_refinement=False,
        clarification_message=clarification,
    )
