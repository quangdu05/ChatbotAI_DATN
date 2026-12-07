"""Đánh giá End-to-End qua LangGraph/LLM và tổng hợp báo cáo duy nhất cho đồ án."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Iterator

import chromadb
from chromadb.errors import NotFoundError
from langchain_core.language_models.chat_models import BaseChatModel
from sentence_transformers import SentenceTransformer

from product_advisor.chat.graph import AdvisorChatRunner, TurnResult
from product_advisor.chat.session_store import ChatSessionStore
from product_advisor.config import (
    CHROMA_DIR,
    COLLECTION_NAME,
    DATA_DIR,
    EMBEDDING_MODEL,
    KNOWLEDGE_COLLECTION_NAME,
    PROJECT_ROOT,
    deepseek_base_url,
    deepseek_model,
    knowledge_max_distance,
    knowledge_top_k,
    llm_disable_thinking,
    llm_temperature,
    llm_top_p,
    rag_top_k,
)
from product_advisor.llm.deepseek import create_chat_model
from product_advisor.rag.evaluation import (
    DEFAULT_ABLATION_JSON,
    compute_latency_stats,
    matches_filter,
)
from product_advisor.rag.knowledge import KnowledgeRetriever
from product_advisor.rag.retriever import ProductCatalogRetriever

DEFAULT_REPORT_PATH = (
    PROJECT_ROOT / "docs" / "evaluation" / "results" / "full_evaluation_report.md"
)
DEFAULT_E2E_LOG_DIR = DATA_DIR / "logs" / "evaluation"

_PRODUCT_MODES = frozenset({"retrieve_new", "compare_products", "follow_up_products"})
_CITATION_PRODUCT_MODES = frozenset({"retrieve_new", "compare_products"})
_EMPTY_PRICE_CHECK_MODES = frozenset({"empty_result", "empty_followup", "general_advice"})
_STATIC_MODES = frozenset(
    {"smalltalk", "out_of_scope", "clarify_underspecified", "clarify_budget", "empty_result"}
)

E2E_BENCHMARK_SCENARIOS: tuple[dict[str, Any], ...] = (
    # --- 21 kịch bản đơn lượt (bao phủ đầy đủ các chế độ) ---
    {
        "scenario_id": "E01",
        "group": "retrieve_new",
        "turns": [
            {
                "question": "laptop ASUS từ 20 đến 30 triệu RAM 16GB SSD 512GB",
                "expected_mode": "retrieve_new",
                "expect_products": True,
                "expected_category": "laptop",
            }
        ],
    },
    {
        "scenario_id": "E02",
        "group": "retrieve_new",
        "turns": [
            {
                "question": "laptop 15 củ cho sinh viên",
                "expected_mode": "retrieve_new",
                "expect_products": True,
                "expected_category": "laptop",
            }
        ],
    },
    {
        "scenario_id": "E03",
        "group": "retrieve_new",
        "turns": [
            {
                "question": "laptop rẻ nhất hiện tại và phù hợp với đối tượng nào?",
                "expected_mode": "retrieve_new",
                "expect_products": True,
                "expected_category": "laptop",
            }
        ],
    },
    {
        "scenario_id": "E04",
        "group": "retrieve_new",
        "turns": [
            {
                "question": "điện thoại pin trâu nhất dưới 10 triệu",
                "expected_mode": "retrieve_new",
                "expect_products": True,
                "expected_category": "smartphone",
            }
        ],
    },
    {
        "scenario_id": "E05",
        "group": "retrieve_new",
        "turns": [
            {
                "question": "laptop nặng dưới 1.5kg cho văn phòng",
                "expected_mode": "retrieve_new",
                "expect_products": True,
                "expected_category": "laptop",
            }
        ],
    },
    {
        "scenario_id": "E06",
        "group": "retrieve_new",
        "turns": [
            {
                "question": "tablet Samsung dưới 10 triệu",
                "expected_mode": "retrieve_new",
                "expect_products": True,
                "expected_category": "tablet",
            }
        ],
    },
    {
        "scenario_id": "E07",
        "group": "compare_products",
        "turns": [
            {
                "question": "So sánh laptop ASUS và Lenovo dưới 25 triệu",
                "expected_mode": "compare_products",
                "expect_products": True,
                "expected_category": "laptop",
            }
        ],
    },
    {
        "scenario_id": "E08",
        "group": "compare_products",
        "turns": [
            {
                "question": "So sánh điện thoại Samsung và Xiaomi dưới 15 triệu",
                "expected_mode": "compare_products",
                "expect_products": True,
                "expected_category": "smartphone",
            }
        ],
    },
    {
        "scenario_id": "E09",
        "group": "compare_products",
        "turns": [
            {
                "question": "Nên chọn iPad hay Galaxy Tab?",
                "expected_mode": "compare_products",
                "expect_products": True,
                "expected_category": "tablet",
            }
        ],
    },
    {
        "scenario_id": "E10",
        "group": "general_advice",
        "turns": [
            {
                "question": "Sinh viên học marketing dùng laptop thì có những yêu cầu gì?",
                "expected_mode": "general_advice",
                "expect_products": False,
                "expect_knowledge": True,
            }
        ],
    },
    {
        "scenario_id": "E11",
        "group": "general_advice",
        "turns": [
            {
                "question": "Máy cho người lớn tuổi phải cần có những gì?",
                "expected_mode": "general_advice",
                "expect_products": False,
                "expect_knowledge": True,
            }
        ],
    },
    {
        "scenario_id": "E12",
        "group": "general_advice",
        "turns": [
            {
                "question": "Người làm văn phòng nên chọn laptop theo tiêu chí nào?",
                "expected_mode": "general_advice",
                "expect_products": False,
                "expect_knowledge": True,
            }
        ],
    },
    {
        "scenario_id": "E13",
        "group": "empty_result",
        "turns": [
            {
                "question": "laptop dưới 10 triệu",
                "expected_mode": "empty_result",
                "expect_products": False,
            }
        ],
    },
    {
        "scenario_id": "E14",
        "group": "empty_result",
        "turns": [
            {
                "question": "điện thoại Samsung RAM 8GB bộ nhớ 256GB",
                "expected_mode": "empty_result",
                "expect_products": False,
            }
        ],
    },
    {
        "scenario_id": "E15",
        "group": "smalltalk",
        "turns": [
            {
                "question": "Xin chào bạn",
                "expected_mode": "smalltalk",
                "expect_products": False,
            }
        ],
    },
    {
        "scenario_id": "E16",
        "group": "smalltalk",
        "turns": [
            {
                "question": "Bạn có thể làm gì?",
                "expected_mode": "smalltalk",
                "expect_products": False,
            }
        ],
    },
    {
        "scenario_id": "E17",
        "group": "out_of_scope",
        "turns": [
            {
                "question": "Tư vấn mua tủ lạnh dưới 10 triệu",
                "expected_mode": "out_of_scope",
                "expect_products": False,
            }
        ],
    },
    {
        "scenario_id": "E18",
        "group": "clarify_underspecified",
        "turns": [
            {
                "question": "Tư vấn laptop đi",
                "expected_mode": "clarify_underspecified",
                "expect_products": False,
            }
        ],
    },
    {
        "scenario_id": "E19",
        "group": "retrieve_new",
        "turns": [
            {
                "question": "điện thoại sạc nhanh trên 65W",
                "expected_mode": "retrieve_new",
                "expect_products": True,
                "expected_category": "smartphone",
            }
        ],
    },
    {
        "scenario_id": "E20",
        "group": "retrieve_new",
        "turns": [
            {
                "question": "laptop RAM từ 16GB trở lên dưới 25 triệu",
                "expected_mode": "retrieve_new",
                "expect_products": True,
                "expected_category": "laptop",
            }
        ],
    },
    {
        "scenario_id": "E21",
        "group": "general_advice",
        "turns": [
            {
                "question": "Sinh viên CNTT lập trình nên chọn laptop theo tiêu chí nào?",
                "expected_mode": "general_advice",
                "expect_products": False,
                "expect_knowledge": True,
            }
        ],
    },
    # --- 3 kịch bản hội thoại đa lượt ---
    {
        "scenario_id": "M01",
        "group": "multi_turn_followup",
        "turns": [
            {
                "question": "Laptop ASUS dưới 25 triệu",
                "expected_mode": "retrieve_new",
                "expect_products": True,
                "expected_category": "laptop",
            },
            {
                "question": "Trong mấy máy trên máy nào nhẹ hơn và pin tốt hơn?",
                "expected_mode": "follow_up_products",
                "expect_products": True,
                "expected_category": "laptop",
            },
        ],
    },
    {
        "scenario_id": "M02",
        "group": "multi_turn_switch_category",
        "turns": [
            {
                "question": "Laptop dưới 15 triệu",
                "expected_mode": "retrieve_new",
                "expect_products": True,
                "expected_category": "laptop",
            },
            {
                "question": "Đổi sang máy tính bảng đi",
                "expected_mode": "retrieve_new",
                "expect_products": True,
                "expected_category": "tablet",
            },
        ],
    },
    {
        "scenario_id": "M03",
        "group": "multi_turn_empty_budget",
        "turns": [
            {
                "question": "Laptop dưới 10 triệu",
                "expected_mode": "empty_result",
                "expect_products": False,
            },
            {
                "question": "Máy nào nhẹ nhất?",
                "expected_mode": "empty_followup",
                "expect_products": False,
            },
            {
                "question": "Có, tìm ở mức giá khác",
                "expected_mode": "clarify_budget",
                "expect_products": False,
            },
        ],
    },
)

_FULL_PRICE_RE = re.compile(
    r"(?<!\d)(\d{1,3}(?:[.,]\d{3}){2,3})(?!\d)\s*(?:đồng|vnd|đ)?",
    re.IGNORECASE,
)
_MILLION_PRICE_RE = re.compile(
    r"(?<!\d)(\d+(?:[.,]\d+)?)\s*(?:triệu|tr|củ)(?:\s*(\d{1,2}))?(?!\w)",
    re.IGNORECASE,
)
_COMPACT_TR_RE = re.compile(r"(?<!\d)(\d{1,2})\s*tr\s*(\d{1,2})(?!\w)", re.IGNORECASE)


def extract_prices_vnd(text: str) -> list[int]:
    """Trích các mức giá tiền Việt Nam (VND) xuất hiện trong văn bản."""
    if not text:
        return []
    found: list[int] = []
    occupied: list[tuple[int, int]] = []

    for match in _FULL_PRICE_RE.finditer(text):
        digits = re.sub(r"[.,]", "", match.group(1))
        try:
            value = int(digits)
        except ValueError:
            continue
        if 500_000 <= value <= 500_000_000:
            found.append(value)
            occupied.append((match.start(), match.end()))

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in occupied)

    for match in _COMPACT_TR_RE.finditer(text):
        if _overlaps(match.start(), match.end()):
            continue
        whole = int(match.group(1))
        frac = match.group(2)
        scale = 10 ** len(frac)
        value = int(round((whole + int(frac) / scale) * 1_000_000))
        if 500_000 <= value <= 500_000_000:
            found.append(value)
            occupied.append((match.start(), match.end()))

    for match in _MILLION_PRICE_RE.finditer(text):
        if _overlaps(match.start(), match.end()):
            continue
        num_str = match.group(1).replace(",", ".")
        try:
            base_val = float(num_str)
        except ValueError:
            continue
        tail = match.group(2)
        if tail and "." not in num_str and "," not in match.group(1):
            scale = 10 ** len(tail)
            base_val += int(tail) / scale
        value = int(round(base_val * 1_000_000))
        if 500_000 <= value <= 500_000_000:
            found.append(value)
            occupied.append((match.start(), match.end()))

    return found


def _allowed_product_prices(products: Sequence[dict]) -> set[int]:
    allowed: set[int] = set()
    for product in products:
        meta = product.get("metadata") or {}
        raw = meta.get("price_vnd")
        if raw is not None:
            try:
                val = int(float(raw))
                if val > 0:
                    allowed.add(val)
            except (TypeError, ValueError):
                pass
        display = str(meta.get("price_display_vnd") or "")
        for parsed in extract_prices_vnd(display):
            allowed.add(parsed)
    return allowed


def _allowed_price_diffs(allowed: set[int]) -> set[int]:
    sorted_vals = sorted(allowed)
    diffs: set[int] = set()
    for i, a in enumerate(sorted_vals):
        for b in sorted_vals[i + 1 :]:
            if b > a:
                diffs.add(b - a)
    return diffs


def _extract_where_prices(where_filter: dict | None) -> set[int]:
    prices: set[int] = set()
    if not where_filter or not isinstance(where_filter, dict):
        return prices
    if "$and" in where_filter and isinstance(where_filter["$and"], list):
        for item in where_filter["$and"]:
            prices.update(_extract_where_prices(item))
        return prices
    if "price_vnd" in where_filter and isinstance(where_filter["price_vnd"], dict):
        for raw_val in where_filter["price_vnd"].values():
            try:
                val = int(float(raw_val))
                if val > 0:
                    prices.add(val)
            except (TypeError, ValueError):
                pass
    return prices


def _price_matches_set(price: int, targets: set[int], *, tolerance: int = 50_000) -> bool:
    return any(abs(price - target) <= tolerance for target in targets)


def check_price_grounding(
    answer: str,
    products: Sequence[dict],
    *,
    question: str = "",
    mode: str = "",
    context_prices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Kiểm tra mọi mức giá nêu trong câu trả lời khớp chính xác dữ liệu truy xuất."""
    if mode not in _PRODUCT_MODES or not products:
        return {"applicable": False, "passed": None, "mentioned_prices": [], "invalid_prices": []}

    allowed = _allowed_product_prices(products)
    allowed_diffs = _allowed_price_diffs(allowed)
    question_prices = set(extract_prices_vnd(question)) | set(context_prices or ())
    mentioned = extract_prices_vnd(answer)

    product_mentions: list[int] = []
    invalid_prices: list[int] = []
    for price in mentioned:
        if _price_matches_set(price, allowed):
            product_mentions.append(price)
        elif _price_matches_set(price, allowed_diffs):
            continue
        elif not _price_matches_set(price, question_prices):
            invalid_prices.append(price)

    if mode == "follow_up_products" and not product_mentions and not invalid_prices:
        return {
            "applicable": False,
            "passed": None,
            "has_price_mention": False,
            "mentioned_prices": mentioned,
            "invalid_prices": [],
        }

    has_price_mention = bool(product_mentions)
    passed = has_price_mention and not invalid_prices
    return {
        "applicable": True,
        "passed": passed,
        "has_price_mention": has_price_mention,
        "mentioned_prices": mentioned,
        "invalid_prices": invalid_prices,
    }


def _source_aliases(source_name: str) -> tuple[str, ...]:
    clean = source_name.strip().casefold()
    if not clean:
        return ()
    aliases = [clean]
    if "fpt" in clean:
        aliases.append("fpt")
    if "thế giới di động" in clean or "tgdd" in clean:
        aliases.extend(["thế giới di động", "the gioi di dong", "tgdd"])
    if "cellphones" in clean:
        aliases.append("cellphones")
    return tuple(dict.fromkeys(aliases))


def check_source_citation(
    answer: str,
    *,
    mode: str,
    products: Sequence[dict],
    knowledge_chunks: Sequence[dict],
) -> dict[str, Any]:
    """Kiểm tra câu trả lời có nêu nguồn giá bán lẻ hoặc nguồn bài cẩm nang."""
    lowered = (answer or "").casefold()
    if mode == "general_advice" and knowledge_chunks:
        titles = [
            str((chunk.get("metadata") or {}).get("title") or "").strip()
            for chunk in knowledge_chunks
            if (chunk.get("metadata") or {}).get("title")
        ]
        matched = any(t.casefold() in lowered for t in titles) or ("nguồn" in lowered)
        return {"applicable": True, "passed": matched, "expected_sources": list(dict.fromkeys(titles))}

    if mode in _CITATION_PRODUCT_MODES and products:
        sources = [
            str((p.get("metadata") or {}).get("price_source_name") or "").strip()
            for p in products
            if (p.get("metadata") or {}).get("price_source_name")
        ]
        if not sources:
            return {"applicable": False, "passed": None, "expected_sources": []}
        unique_sources = list(dict.fromkeys(sources))
        matched = any(
            alias in lowered
            for src in unique_sources
            for alias in _source_aliases(src)
        )
        return {"applicable": True, "passed": matched, "expected_sources": unique_sources}

    return {"applicable": False, "passed": None, "expected_sources": []}


def _contains_model_phrase(masked_text: str, model_name: str) -> bool:
    pattern = r"(?<![a-z0-9])" + re.escape(model_name.casefold()) + r"(?![a-z0-9])"
    return bool(re.search(pattern, masked_text))


def _find_unretrieved_models(
    answer: str,
    *,
    retrieved_models: Sequence[str],
    all_catalog_models: Sequence[str],
) -> list[str]:
    text = (answer or "").casefold()
    sorted_retrieved = sorted(
        {m.strip().casefold() for m in retrieved_models if m and m.strip()},
        key=len,
        reverse=True,
    )
    masked = text
    for model in sorted_retrieved:
        masked = re.sub(
            r"(?<![a-z0-9])" + re.escape(model) + r"(?![a-z0-9])",
            " ",
            masked,
        )

    retrieved_set = set(sorted_retrieved)
    unretrieved_hits: list[str] = []
    for raw_model in sorted(
        {m.strip() for m in all_catalog_models if m and len(m.strip()) >= 5},
        key=len,
        reverse=True,
    ):
        lowered = raw_model.casefold()
        if lowered in retrieved_set:
            continue
        if any(lowered in ret for ret in retrieved_set):
            continue
        if _contains_model_phrase(masked, lowered):
            unretrieved_hits.append(raw_model)
            masked = re.sub(
                r"(?<![a-z0-9])" + re.escape(lowered) + r"(?![a-z0-9])",
                " ",
                masked,
            )
    return unretrieved_hits


def check_hallucination(
    answer: str,
    *,
    mode: str,
    products: Sequence[dict],
    all_catalog_models: Sequence[str],
    question: str = "",
    context_prices: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Phát hiện ảo giác: bịa tên máy ngoài tập truy xuất, bịa giá hoặc gợi ý khi rỗng."""
    reasons: list[str] = []
    retrieved_models = [
        str((p.get("metadata") or {}).get("model") or "").strip()
        for p in products
        if (p.get("metadata") or {}).get("model")
    ]
    unretrieved = _find_unretrieved_models(
        answer,
        retrieved_models=retrieved_models,
        all_catalog_models=all_catalog_models,
    )
    if unretrieved:
        reasons.append(f"Nhắc model ngoài kết quả truy xuất: {unretrieved}")

    question_prices = set(extract_prices_vnd(question)) | set(context_prices or ())
    mentioned_prices = extract_prices_vnd(answer)

    if not products:
        if mode in _EMPTY_PRICE_CHECK_MODES:
            non_question_prices = [
                p for p in mentioned_prices if not _price_matches_set(p, question_prices)
            ]
            if non_question_prices:
                reasons.append(f"Nêu giá cụ thể dù không có sản phẩm: {non_question_prices}")
    elif mode in _PRODUCT_MODES:
        allowed_prices = _allowed_product_prices(products)
        allowed_diffs = _allowed_price_diffs(allowed_prices)
        bad_prices = [
            p
            for p in mentioned_prices
            if not _price_matches_set(p, allowed_prices)
            and not _price_matches_set(p, allowed_diffs)
            and not _price_matches_set(p, question_prices)
        ]
        if bad_prices:
            reasons.append(f"Nêu giá không khớp dữ liệu truy xuất: {bad_prices}")

    return {"hallucinated": bool(reasons), "reasons": reasons}


def check_constraint_adherence(
    where_filter: dict | None,
    products: Sequence[dict],
    *,
    expected_category: str | None = None,
) -> bool | None:
    """Kiểm tra toàn bộ sản phẩm truy xuất đều thỏa mãn hard filter và category mong đợi."""
    if not products:
        return None
    filter_ok = all(matches_filter(where_filter, p.get("metadata") or {}) for p in products)
    category_ok = (
        all((p.get("metadata") or {}).get("category") == expected_category for p in products)
        if expected_category
        else True
    )
    return filter_ok and category_ok


def _effective_mode(result: TurnResult) -> str:
    if result.mode in {"retrieve_new", "compare_products"} and not result.products:
        return "empty_result"
    return result.mode


@contextmanager
def _temporary_llm_env(
    *,
    api_key: str | None,
    base_url: str | None,
    model: str | None,
    disable_thinking: bool | None,
    temperature: float | None,
) -> Iterator[None]:
    overrides: dict[str, str] = {}
    if api_key is not None:
        overrides["DEEPSEEK_API_KEY"] = api_key
    if base_url is not None:
        overrides["DEEPSEEK_BASE_URL"] = base_url
    if model is not None:
        overrides["DEEPSEEK_MODEL"] = model
    if disable_thinking is not None:
        overrides["LLM_DISABLE_THINKING"] = "true" if disable_thinking else "false"
    if temperature is not None:
        overrides["LLM_TEMPERATURE"] = str(temperature)

    previous = {key: os.environ.get(key) for key in overrides}
    try:
        os.environ.update(overrides)
        yield
    finally:
        for key, old_val in previous.items():
            if old_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_val


def resolve_provider_settings(
    *,
    provider: str = "default",
    profile_name: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    disable_thinking: bool | None = None,
    temperature: float | None = None,
) -> dict[str, Any]:
    """Xác định cấu hình endpoint/model/profile an toàn không lưu API key."""
    prov = (provider or "default").strip().casefold()
    if prov == "openrouter":
        resolved_key_env = api_key_env or "OPENROUTER_API_KEY"
        resolved_base_url = base_url or os.getenv(
            "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
        ).strip()
        resolved_model = model or os.getenv(
            "OPENROUTER_MODEL", "baidu/ernie-5.5-flash-preview:free"
        ).strip()
        default_profile = "openrouter_ernie"
    else:
        resolved_key_env = api_key_env or "DEEPSEEK_API_KEY"
        resolved_base_url = base_url or deepseek_base_url()
        resolved_model = model or deepseek_model()
        default_profile = "nvidia_nemotron" if "nvidia.com" in resolved_base_url.casefold() else "default_llm"

    resolved_disable_thinking = (
        llm_disable_thinking() if disable_thinking is None else disable_thinking
    )
    resolved_temperature = llm_temperature() if temperature is None else temperature
    resolved_profile = re.sub(
        r"[^a-zA-Z0-9_-]+", "_", (profile_name or default_profile).strip()
    ).strip("_") or "default_llm"
    resolved_api_key = os.getenv(resolved_key_env, "").strip()

    return {
        "provider": prov,
        "profile_name": resolved_profile,
        "model": resolved_model,
        "base_url": resolved_base_url,
        "api_key_env": resolved_key_env,
        "api_key": resolved_api_key,
        "disable_thinking": resolved_disable_thinking,
        "temperature": resolved_temperature,
        "top_p": llm_top_p(),
    }


def _evaluate_turn_metrics(
    turn_spec: dict[str, Any],
    result: TurnResult,
    *,
    all_catalog_models: Sequence[str],
    context_prices: Sequence[int] | None = None,
) -> dict[str, Any]:
    expected_mode = str(turn_spec["expected_mode"])
    eff_mode = _effective_mode(result)
    mode_ok = eff_mode == expected_mode
    question = str(turn_spec["question"])
    merged_context_prices = tuple(
        set(context_prices or ()) | _extract_where_prices(result.where_filter)
    )

    price_check = check_price_grounding(
        result.answer,
        result.products,
        question=question,
        mode=eff_mode,
        context_prices=merged_context_prices,
    )
    citation_check = check_source_citation(
        result.answer,
        mode=eff_mode,
        products=result.products,
        knowledge_chunks=result.knowledge_chunks,
    )
    hallucination_check = check_hallucination(
        result.answer,
        mode=eff_mode,
        products=result.products,
        all_catalog_models=all_catalog_models,
        question=question,
        context_prices=merged_context_prices,
    )
    constraint_ok = check_constraint_adherence(
        result.where_filter,
        result.products,
        expected_category=turn_spec.get("expected_category"),
    )
    products_ok = (
        bool(result.products)
        if turn_spec.get("expect_products")
        else (not result.products)
    )
    word_count = len((result.answer or "").split())

    return {
        "question": question,
        "expected_mode": expected_mode,
        "actual_mode": result.mode,
        "effective_mode": eff_mode,
        "mode_ok": mode_ok,
        "products_ok": products_ok,
        "retrieved_models": [
            str((p.get("metadata") or {}).get("model") or "")
            for p in result.products
        ],
        "retrieved_products_meta": [
            {
                "id": (p.get("metadata") or {}).get("id"),
                "model": (p.get("metadata") or {}).get("model"),
                "price_vnd": (p.get("metadata") or {}).get("price_vnd"),
                "price_display_vnd": (p.get("metadata") or {}).get("price_display_vnd"),
                "price_source_name": (p.get("metadata") or {}).get("price_source_name"),
            }
            for p in result.products
        ],
        "retrieved_count": len(result.products),
        "knowledge_titles": list(
            dict.fromkeys(
                str((c.get("metadata") or {}).get("title") or "")
                for c in result.knowledge_chunks
                if (c.get("metadata") or {}).get("title")
            )
        ),
        "where_filter": result.where_filter,
        "answer": result.answer,
        "word_count": word_count,
        "latency_ms": int(result.latency_ms),
        "stage_timings_ms": dict(result.stage_timings_ms or {}),
        "price_grounding": price_check,
        "source_citation": citation_check,
        "hallucination": hallucination_check,
        "constraint_ok": constraint_ok,
        "error": None,
    }


def _summarize_e2e_scenarios(scenarios: Sequence[dict[str, Any]]) -> dict[str, Any]:
    all_turns = [turn for sc in scenarios for turn in sc.get("turns", [])]
    total_turns = len(all_turns)
    success_turns = [t for t in all_turns if not t.get("error")]

    mode_passed = sum(1 for t in success_turns if t.get("mode_ok"))
    products_passed = sum(1 for t in success_turns if t.get("products_ok"))

    price_applicable = [
        t for t in success_turns if (t.get("price_grounding") or {}).get("applicable")
    ]
    price_passed = sum(
        1 for t in price_applicable if (t.get("price_grounding") or {}).get("passed")
    )

    cite_applicable = [
        t for t in success_turns if (t.get("source_citation") or {}).get("applicable")
    ]
    cite_passed = sum(
        1 for t in cite_applicable if (t.get("source_citation") or {}).get("passed")
    )

    hallucinated_count = sum(
        1 for t in success_turns if (t.get("hallucination") or {}).get("hallucinated")
    )

    constraint_applicable = [
        t for t in success_turns if t.get("constraint_ok") is not None
    ]
    constraint_passed = sum(1 for t in constraint_applicable if t.get("constraint_ok"))

    avg_words = (
        sum(int(t.get("word_count") or 0) for t in success_turns) / len(success_turns)
        if success_turns
        else 0.0
    )

    total_latencies = [float(t.get("latency_ms") or 0.0) for t in success_turns]
    qu_latencies = [
        float((t.get("stage_timings_ms") or {}).get("qu_ms") or 0.0)
        for t in success_turns
        if "qu_ms" in (t.get("stage_timings_ms") or {})
    ]
    ret_latencies = [
        float((t.get("stage_timings_ms") or {}).get("retrieve_ms") or 0.0)
        for t in success_turns
        if "retrieve_ms" in (t.get("stage_timings_ms") or {})
    ]
    llm_latencies = [
        float((t.get("stage_timings_ms") or {}).get("llm_ms") or 0.0)
        for t in success_turns
        if "llm_ms" in (t.get("stage_timings_ms") or {})
    ]

    ok_n = len(success_turns) or 1
    return {
        "scenario_count": len(scenarios),
        "turn_count": total_turns,
        "api_success_count": len(success_turns),
        "api_error_count": total_turns - len(success_turns),
        "api_success_pct": (len(success_turns) / total_turns * 100.0) if total_turns else 0.0,
        "mode_passed": mode_passed,
        "mode_accuracy_pct": (mode_passed / ok_n * 100.0) if success_turns else 0.0,
        "products_passed": products_passed,
        "price_passed": price_passed,
        "price_total": len(price_applicable),
        "price_grounding_pct": (
            price_passed / len(price_applicable) * 100.0 if price_applicable else 0.0
        ),
        "citation_passed": cite_passed,
        "citation_total": len(cite_applicable),
        "source_citation_pct": (
            cite_passed / len(cite_applicable) * 100.0 if cite_applicable else 0.0
        ),
        "hallucination_count": hallucinated_count,
        "hallucination_pct": (
            hallucinated_count / ok_n * 100.0 if success_turns else 0.0
        ),
        "constraint_passed": constraint_passed,
        "constraint_total": len(constraint_applicable),
        "constraint_adherence_pct": (
            constraint_passed / len(constraint_applicable) * 100.0
            if constraint_applicable
            else 0.0
        ),
        "avg_words": round(avg_words, 1),
        "latency": {
            "total": compute_latency_stats(total_latencies),
            "qu": compute_latency_stats(qu_latencies),
            "retrieve": compute_latency_stats(ret_latencies),
            "llm": compute_latency_stats(llm_latencies),
        },
    }


def _collect_all_catalog_models(collection: Any) -> list[str]:
    if collection is None:
        return []
    try:
        rows = collection.get(include=["metadatas"]) or {}
    except Exception:
        return []
    metadatas = rows.get("metadatas") or []
    return list(
        dict.fromkeys(
            str((meta or {}).get("model") or "").strip()
            for meta in metadatas
            if isinstance(meta, dict) and (meta or {}).get("model")
        )
    )


def run_e2e_evaluation(
    *,
    settings: dict[str, Any],
    output_json: Path | None = None,
    delay_seconds: float = 3.0,
    resume: bool = False,
    limit: int | None = None,
    runner_override: AdvisorChatRunner | None = None,
    catalog_models_override: Sequence[str] | None = None,
    scenarios: Sequence[dict[str, Any]] = E2E_BENCHMARK_SCENARIOS,
) -> dict[str, Any]:
    """Chạy bộ 24 kịch bản E2E qua AdvisorChatRunner, có delay chống 429 và hỗ trợ --resume."""
    profile_name = settings["profile_name"]
    target_json = output_json or (DEFAULT_E2E_LOG_DIR / f"e2e_{profile_name}.json")
    target_json.parent.mkdir(parents=True, exist_ok=True)

    existing_by_id: dict[str, dict[str, Any]] = {}
    if resume and target_json.exists():
        try:
            old_payload = json.loads(target_json.read_text(encoding="utf-8"))
            for item in old_payload.get("scenarios", []):
                sid = str(item.get("scenario_id") or "")
                turns = item.get("turns") or []
                if sid and turns and all(not t.get("error") for t in turns):
                    existing_by_id[sid] = item
        except Exception:
            existing_by_id = {}

    if runner_override is not None:
        runner = runner_override
        all_models = list(catalog_models_override or [])
    else:
        if not settings.get("api_key"):
            raise ValueError(
                f"Thiếu biến {settings['api_key_env']} trong .env cho profile '{profile_name}'."
            )
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        collection = client.get_collection(COLLECTION_NAME)
        embedding_model = SentenceTransformer(EMBEDDING_MODEL)
        retriever = ProductCatalogRetriever(
            collection=collection,
            embedding_model=embedding_model,
            max_results=rag_top_k(),
        )
        try:
            k_col = client.get_collection(KNOWLEDGE_COLLECTION_NAME)
            knowledge_retriever: KnowledgeRetriever | None = KnowledgeRetriever(
                k_col, embedding_model
            )
        except NotFoundError:
            knowledge_retriever = None

        all_models = list(
            catalog_models_override
            if catalog_models_override is not None
            else _collect_all_catalog_models(collection)
        )
        with _temporary_llm_env(
            api_key=settings["api_key"],
            base_url=settings["base_url"],
            model=settings["model"],
            disable_thinking=settings["disable_thinking"],
            temperature=settings["temperature"],
        ):
            llm: BaseChatModel = create_chat_model(
                model_name=settings["model"],
                temperature=settings["temperature"],
            )
        runner = AdvisorChatRunner(
            retriever=retriever,
            llm=llm,
            session_store=ChatSessionStore(prefer_memory=True),
            knowledge_retriever=knowledge_retriever,
        )

    selected_scenarios = list(scenarios[:limit] if limit and limit > 0 else scenarios)
    completed_scenarios: list[dict[str, Any]] = []
    did_call_llm = False

    def _save_progress() -> dict[str, Any]:
        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "profile_name": profile_name,
            "provider": settings.get("provider", "default"),
            "model": settings.get("model", ""),
            "base_url": settings.get("base_url", ""),
            "disable_thinking": bool(settings.get("disable_thinking")),
            "temperature": float(settings.get("temperature", 0.2)),
            "rag_top_k": rag_top_k(),
            "knowledge_top_k": knowledge_top_k(),
            "knowledge_max_distance": knowledge_max_distance(),
            "summary": _summarize_e2e_scenarios(completed_scenarios),
            "scenarios": completed_scenarios,
        }
        target_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return payload

    for idx, scenario in enumerate(selected_scenarios, start=1):
        sid = str(scenario["scenario_id"])
        if sid in existing_by_id:
            print(f"[{idx}/{len(selected_scenarios)}] {sid}: bỏ qua (đã hoàn tất trước đó).")
            completed_scenarios.append(existing_by_id[sid])
            continue

        session = runner.new_session(title=f"Eval-{sid}")
        session_id = session["session_id"]
        turn_records: list[dict[str, Any]] = []
        scenario_context_prices: set[int] = set()

        for turn_idx, turn_spec in enumerate(scenario["turns"], start=1):
            question = str(turn_spec["question"])
            expected_mode = str(turn_spec["expected_mode"])
            scenario_context_prices.update(extract_prices_vnd(question))
            if did_call_llm and delay_seconds > 0 and expected_mode not in _STATIC_MODES:
                time.sleep(delay_seconds)

            try:
                result = runner.ask(session_id, question)
                if result.mode not in _STATIC_MODES and "llm_ms" in (result.stage_timings_ms or {}):
                    did_call_llm = True
                elif expected_mode not in _STATIC_MODES:
                    did_call_llm = True
                record = _evaluate_turn_metrics(
                    turn_spec,
                    result,
                    all_catalog_models=all_models,
                    context_prices=tuple(scenario_context_prices),
                )
                scenario_context_prices.update(_extract_where_prices(result.where_filter))
            except Exception as exc:
                did_call_llm = True
                record = {
                    "question": question,
                    "expected_mode": expected_mode,
                    "actual_mode": "error",
                    "effective_mode": "error",
                    "mode_ok": False,
                    "products_ok": False,
                    "retrieved_models": [],
                    "retrieved_count": 0,
                    "knowledge_titles": [],
                    "where_filter": None,
                    "answer": "",
                    "word_count": 0,
                    "latency_ms": 0,
                    "stage_timings_ms": {},
                    "price_grounding": {"applicable": False, "passed": None},
                    "source_citation": {"applicable": False, "passed": None},
                    "hallucination": {"hallucinated": False, "reasons": []},
                    "constraint_ok": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }

            turn_records.append({"turn": turn_idx, **record})
            status_tag = (
                f"ERROR ({record['error'][:50]})"
                if record.get("error")
                else f"mode={record['effective_mode']} | {record['latency_ms']}ms | halluc={record['hallucination']['hallucinated']}"
            )
            print(f"[{idx}/{len(selected_scenarios)}] {sid}.{turn_idx} ({profile_name}): {status_tag}")

        completed_scenarios.append(
            {
                "scenario_id": sid,
                "group": scenario["group"],
                "turns": turn_records,
            }
        )
        _save_progress()

    return _save_progress()


def rescore_e2e_file(
    json_path: Path,
    *,
    catalog_metadatas: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Chấm lại các chỉ số tự động trên file JSON đã chạy E2E (không gọi lại LLM)."""
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if catalog_metadatas is None:
        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        col = client.get_collection(COLLECTION_NAME)
        catalog_metadatas = (col.get(include=["metadatas"]) or {}).get("metadatas") or []

    by_model: dict[str, dict[str, Any]] = {}
    all_models: list[str] = []
    for meta in catalog_metadatas:
        if isinstance(meta, dict) and meta.get("model"):
            model_name = str(meta["model"]).strip()
            by_model.setdefault(model_name, dict(meta))
            all_models.append(model_name)
    all_models = list(dict.fromkeys(all_models))

    for sc in payload.get("scenarios", []):
        context_prices: set[int] = set()
        for t in sc.get("turns", []):
            question = str(t.get("question") or "")
            context_prices.update(extract_prices_vnd(question))
            where_filter = t.get("where_filter")
            context_prices.update(_extract_where_prices(where_filter))
            if t.get("error"):
                continue

            saved_meta = t.get("retrieved_products_meta")
            if saved_meta:
                products = [{"metadata": dict(m)} for m in saved_meta]
            else:
                products = [
                    {"metadata": by_model[m]}
                    for m in (t.get("retrieved_models") or [])
                    if m in by_model
                ]
            k_chunks = [{"metadata": {"title": title}} for title in (t.get("knowledge_titles") or [])]
            eff_mode = str(t.get("effective_mode") or t.get("actual_mode") or "")
            answer = str(t.get("answer") or "")

            t["price_grounding"] = check_price_grounding(
                answer,
                products,
                question=question,
                mode=eff_mode,
                context_prices=tuple(context_prices),
            )
            t["source_citation"] = check_source_citation(
                answer,
                mode=eff_mode,
                products=products,
                knowledge_chunks=k_chunks,
            )
            t["hallucination"] = check_hallucination(
                answer,
                mode=eff_mode,
                products=products,
                all_catalog_models=all_models,
                question=question,
                context_prices=tuple(context_prices),
            )

    payload["summary"] = _summarize_e2e_scenarios(payload.get("scenarios", []))
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _fmt_pct(value: float) -> str:
    return f"{value:.1f}%"


def _fmt_ms(value: float) -> str:
    return f"{value:.0f} ms"


def _escape_md_cell(text: str, *, max_len: int = 160) -> str:
    collapsed = " ".join((text or "").split())
    if len(collapsed) > max_len:
        collapsed = collapsed[: max_len - 3].rstrip() + "..."
    return collapsed.replace("|", "\\|")


def build_consolidated_report(
    *,
    ablation_report: dict[str, Any] | None,
    e2e_reports: Sequence[dict[str, Any]],
    output_path: Path = DEFAULT_REPORT_PATH,
) -> Path:
    """Tổng hợp toàn bộ kết quả QU, Retrieval Ablation, Knowledge, E2E & Khảo sát vào 1 file Markdown."""
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = [
        "# Báo cáo Đánh giá Toàn diện Hệ thống Product Advisor RAG",
        "",
        f"- **Thời gian tổng hợp:** `{now_str}`",
        f"- **Embedding Model:** `{EMBEDDING_MODEL}` (384 chiều, cosine distance)",
        "",
    ]

    # --- Phần 1: Tổng quan ---
    lines.extend(["## 1. Tổng quan Cấu hình & Dữ liệu Thử nghiệm", ""])
    if ablation_report:
        lines.append(
            f"- **Catalog sản phẩm (`product_catalog`):** `{ablation_report.get('catalog_doc_count', 0)}` sản phẩm `in_stock`"
        )
        lines.append(
            f"- **Kho cẩm nang (`advisory_knowledge`):** `{ablation_report.get('knowledge_chunk_count', 0)}` đoạn tri thức"
        )
    if e2e_reports:
        ref = e2e_reports[0]
        lines.append(
            f"- **Tham số RAG:** `RAG_TOP_K={ref.get('rag_top_k')}`, "
            f"`KNOWLEDGE_TOP_K={ref.get('knowledge_top_k')}`, "
            f"`KNOWLEDGE_MAX_DISTANCE={ref.get('knowledge_max_distance')}`"
        )
        lines.append(
            f"- **Tham số LLM chung:** `temperature={ref.get('temperature')}`, "
            f"`top_p={llm_top_p()}`"
        )
    lines.append("")

    # --- Phần 2 & Phần 3: QU + Retrieval Ablation + Advanced + Knowledge ---
    if ablation_report:
        qu = ablation_report["query_understanding"]
        total_qu = qu["total"] or 1
        lines.extend(
            [
                "## 2. Đánh giá Tầng Hiểu Truy vấn (Query Understanding — 40 câu)",
                "",
                "| Tiêu chí | Số câu đạt | Tỷ lệ |",
                "| :--- | :---: | :---: |",
                f"| Nhận diện ý định (`Intent Accuracy`) | {qu['intent_passed']}/{qu['total']} | {_fmt_pct(qu['intent_passed'] / total_qu * 100)} |",
                f"| Khớp bộ lọc (`Filter Exact Match`) | {qu['filter_passed']}/{qu['total']} | {_fmt_pct(qu['filter_passed'] / total_qu * 100)} |",
                f"| Nhận diện sắp xếp (`Sort Detection`) | {qu['sort_passed']}/{qu['total']} | {_fmt_pct(qu['sort_passed'] / total_qu * 100)} |",
                f"| **Toàn bộ đạt chuẩn (`Overall`)** | **{qu['overall_passed']}/{qu['total']}** | **{_fmt_pct(qu['overall_passed'] / total_qu * 100)}** |",
                "",
                "## 3. Đánh giá Tầng Truy xuất & Ablation Study (Offline — 0 request LLM)",
                "",
                "### 3.1. Ablation Study 3 cấu hình trên 30 câu `docs/evaluation/rag.md`",
                "",
                "| Cấu hình | Filter Compliance | Filter + Khả dụng | Semantic (6 câu) | Precision@3 | Recall@3 | MRR@3 | Hit@3 | Mean Latency (ms) | p95 Latency (ms) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        ab_labels = {
            "vector_only": "1. Vector-only (Baseline)",
            "hard_filter_vector": "2. Hard Filter + Vector",
            "full_pipeline": "3. Full Pipeline (QU + Filter + Expansion + Rerank)",
        }
        ab_data = ablation_report["ablation"]
        for key in ("vector_only", "hard_filter_vector", "full_pipeline"):
            row = ab_data[key]
            lat = row["latency"]
            lines.append(
                f"| {ab_labels[key]} | "
                f"{row['filter_compliance_passed']}/{row['total_questions']} ({_fmt_pct(row['filter_compliance_pct'])}) | "
                f"{row['combined_passed']}/{row['total_questions']} ({_fmt_pct(row['combined_pct'])}) | "
                f"{row['semantic_passed']}/{row['semantic_total']} | "
                f"{_fmt_pct(row['precision_at_3_micro_pct'])} | "
                f"{_fmt_pct(row['recall_at_3_pct'])} | "
                f"{row['mrr_at_3']:.3f} | "
                f"{_fmt_pct(row['hit_at_3_pct'])} | "
                f"{lat['mean_ms']:.1f} | {lat['p95_ms']:.1f} |"
            )
        lines.extend(
            [
                "",
                "```mermaid",
                "xychart-beta",
                '    title "Ablation Study: Filter+Availability vs Precision@3 (%)"',
                '    x-axis ["Vector-only", "Hard Filter+Vector", "Full Pipeline"]',
                '    y-axis "Tỷ lệ (%)" 0 --> 100',
                f"    bar [{ab_data['vector_only']['combined_pct']:.1f}, {ab_data['hard_filter_vector']['combined_pct']:.1f}, {ab_data['full_pipeline']['combined_pct']:.1f}]",
                f"    bar [{ab_data['vector_only']['precision_at_3_micro_pct']:.1f}, {ab_data['hard_filter_vector']['precision_at_3_micro_pct']:.1f}, {ab_data['full_pipeline']['precision_at_3_micro_pct']:.1f}]",
                "```",
                "",
            ]
        )

        adv = ablation_report["advanced_retrieval"]
        lines.extend(
            [
                "### 3.2. Đánh giá Truy xuất Nâng cao (`sort_by`, `soft_preferences`, `compare_products`)",
                "",
                "| Nhóm truy xuất nâng cao | Số câu đạt | Tỷ lệ | Latency Mean / p95 |",
                "| :--- | :---: | :---: | :---: |",
                f"| Sắp xếp đơn điệu (`sort_by`) | {adv['sort_passed']}/{adv['sort_total']} | {_fmt_pct(adv['sort_passed'] / max(1, adv['sort_total']) * 100)} | - |",
                f"| Nhu cầu mềm & mở rộng (`soft_preferences`) | {adv['soft_pref_passed']}/{adv['soft_pref_total']} | {_fmt_pct(adv['soft_pref_passed'] / max(1, adv['soft_pref_total']) * 100)} | - |",
                f"| Đối chiếu 2 hãng/dòng (`compare_products`) | {adv['compare_passed']}/{adv['compare_total']} | {_fmt_pct(adv['compare_passed'] / max(1, adv['compare_total']) * 100)} | - |",
                f"| **Tổng cộng** | **{adv['passed']}/{adv['total']}** | **{_fmt_pct(adv['passed'] / max(1, adv['total']) * 100)}** | **{adv['latency']['mean_ms']:.1f} / {adv['latency']['p95_ms']:.1f} ms** |",
                "",
            ]
        )

        kn = ablation_report["knowledge_retrieval"]
        lines.extend(["### 3.3. Đánh giá Truy xuất Kho Cẩm nang (`advisory_knowledge`)", ""])
        if kn.get("available"):
            lines.extend(
                [
                    f"*(Ngưỡng cosine tối đa: `KNOWLEDGE_MAX_DISTANCE={kn.get('max_distance')}`)*",
                    "",
                    "| Chỉ số | Kết quả | Giá trị |",
                    "| :--- | :---: | :---: |",
                    f"| Hit@4 (câu trong kho cẩm nang) | {kn['hit_at_4']}/{kn['positive_total']} | {_fmt_pct(kn['hit_at_4_pct'])} |",
                    f"| Top-1 Accuracy | {kn['top1_passed']}/{kn['positive_total']} | {_fmt_pct(kn['top1_pct'])} |",
                    f"| MRR@4 | - | {kn['mrr_at_4']:.3f} |",
                    f"| Negative Rejection (câu ngoài phạm vi) | {kn['negative_rejected']}/{kn['negative_total']} | {_fmt_pct(kn['negative_rejection_pct'])} |",
                    f"| Latency Mean / p95 | - | {kn['latency']['mean_ms']:.1f} / {kn['latency']['p95_ms']:.1f} ms |",
                    "",
                ]
            )
        else:
            lines.extend(["- Chưa có collection `advisory_knowledge` trong ChromaDB để đo.", ""])

    # --- Phần 4: E2E & So sánh đa Model ---
    lines.extend(
        [
            "## 4. Đánh giá End-to-End & Đối chứng Model LLM (24 kịch bản — 28 lượt)",
            "",
        ]
    )
    if e2e_reports:
        lines.extend(
            [
                "### 4.1. Bảng So sánh Tổng hợp các Cấu hình LLM",
                "",
                "| Profile | Model | Thinking Disabled | API Success | Mode Accuracy | Price Grounding | Source Citation | Hallucination Rate | Constraint Adherence | Avg Words | p50 Latency | p95 Latency |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        chart_labels: list[str] = []
        chart_grounding: list[str] = []
        chart_p50_sec: list[str] = []
        for rep in e2e_reports:
            s = rep["summary"]
            lat = s["latency"]["total"]
            lines.append(
                f"| `{rep['profile_name']}` | `{rep['model']}` | `{rep['disable_thinking']}` | "
                f"{s['api_success_count']}/{s['turn_count']} ({_fmt_pct(s['api_success_pct'])}) | "
                f"{_fmt_pct(s['mode_accuracy_pct'])} | "
                f"{s['price_passed']}/{s['price_total']} ({_fmt_pct(s['price_grounding_pct'])}) | "
                f"{s['citation_passed']}/{s['citation_total']} ({_fmt_pct(s['source_citation_pct'])}) | "
                f"{s['hallucination_count']}/{s['api_success_count']} ({_fmt_pct(s['hallucination_pct'])}) | "
                f"{s['constraint_passed']}/{s['constraint_total']} ({_fmt_pct(s['constraint_adherence_pct'])}) | "
                f"{s['avg_words']} | "
                f"{lat['p50_ms']:.0f} ms | {lat['p95_ms']:.0f} ms |"
            )
            chart_labels.append(f'"{rep["profile_name"]}"')
            chart_grounding.append(f"{s['price_grounding_pct']:.1f}")
            chart_p50_sec.append(f"{lat['p50_ms'] / 1000.0:.2f}")

        lines.extend(
            [
                "",
                "```mermaid",
                "xychart-beta",
                '    title "So sánh Price Grounding (%) giữa các model"',
                f"    x-axis [{', '.join(chart_labels)}]",
                '    y-axis "Price Grounding (%)" 0 --> 100',
                f"    bar [{', '.join(chart_grounding)}]",
                "```",
                "",
                "### 4.2. Phân rã Độ trễ Hệ thống (Latency Breakdown)",
                "",
                "| Profile | QU Mean / p95 | Retrieval Mean / p95 | LLM Generation Mean / p95 | Total Mean / p50 / p95 |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for rep in e2e_reports:
            lat = rep["summary"]["latency"]
            lines.append(
                f"| `{rep['profile_name']}` | "
                f"{lat['qu']['mean_ms']:.1f} / {lat['qu']['p95_ms']:.1f} ms | "
                f"{lat['retrieve']['mean_ms']:.1f} / {lat['retrieve']['p95_ms']:.1f} ms | "
                f"{lat['llm']['mean_ms']:.0f} / {lat['llm']['p95_ms']:.0f} ms | "
                f"{lat['total']['mean_ms']:.0f} / {lat['total']['p50_ms']:.0f} / {lat['total']['p95_ms']:.0f} ms |"
            )

        lines.extend(
            [
                "",
                "### 4.3. Chi tiết từng lượt & Bảng Rubric chấm tay (thang 1–5)",
                "",
                "> Điền cột **Đúng trọng tâm (1–5)** và **Tự nhiên (1–5)** khi rà soát nhanh trước hội đồng (`5`: xuất sắc, `4`: tốt, `3`: đạt mức cơ bản, `1–2`: yếu/lỗi).",
                "",
            ]
        )
        error_notes: list[str] = []
        for rep in e2e_reports:
            lines.extend(
                [
                    f"#### Model: `{rep['profile_name']}` (`{rep['model']}`)",
                    "",
                    "| Kịch bản | Câu hỏi | Mode (Thực tế/Kỳ vọng) | Giá / Nguồn / Không bịa | Latency | Trích câu trả lời | Đúng trọng tâm (1–5) | Tự nhiên (1–5) | Ghi chú |",
                    "| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- |",
                ]
            )
            for sc in rep.get("scenarios", []):
                sid = sc["scenario_id"]
                for t in sc.get("turns", []):
                    turn_label = f"{sid}.{t['turn']}"
                    if t.get("error"):
                        check_str = f"ERR"
                        excerpt = _escape_md_cell(t["error"])
                        error_notes.append(f"- `{rep['profile_name']}` / `{turn_label}`: {t['error']}")
                    else:
                        pg = (t.get("price_grounding") or {}).get("passed")
                        sc_ok = (t.get("source_citation") or {}).get("passed")
                        hal = (t.get("hallucination") or {}).get("hallucinated")
                        pg_s = "PASS" if pg else ("N/A" if pg is None else "FAIL")
                        sc_s = "PASS" if sc_ok else ("N/A" if sc_ok is None else "FAIL")
                        hal_s = "FAIL" if hal else "PASS"
                        check_str = f"{pg_s} / {sc_s} / {hal_s}"
                        excerpt = _escape_md_cell(t.get("answer") or "", max_len=140)
                        if not t.get("mode_ok") or pg is False or sc_ok is False or hal:
                            issues: list[str] = []
                            if not t.get("mode_ok"):
                                issues.append(f"mode {t['effective_mode']} != {t['expected_mode']}")
                            if pg is False:
                                issues.append(f"price invalid={t['price_grounding'].get('invalid_prices')}")
                            if sc_ok is False:
                                issues.append("thiếu trích nguồn")
                            if hal:
                                issues.append("; ".join(t["hallucination"].get("reasons") or []))
                            error_notes.append(f"- `{rep['profile_name']}` / `{turn_label}` ({t['question']}): {', '.join(issues)}")

                    lines.append(
                        f"| `{turn_label}` | {_escape_md_cell(t['question'], max_len=70)} | "
                        f"`{t['effective_mode']}` / `{t['expected_mode']}` | "
                        f"{check_str} | {t['latency_ms']} ms | {excerpt} | | | |"
                    )
            lines.append("")

        lines.extend(["### 4.4. Ghi nhận các trường hợp cần lưu ý / lỗi phát sinh", ""])
        if error_notes:
            lines.extend(error_notes)
        else:
            lines.append("- Không ghi nhận lỗi API, sai mode hay ảo giác nào trong đợt chạy.")
        lines.append("")
    else:
        lines.extend(["- Chưa có dữ liệu chạy E2E.", ""])

    # --- Phần 5: Khảo sát người dùng & Demo Script ---
    lines.extend(
        [
            "## 5. Hướng dẫn Khảo sát Người dùng & Kịch bản Demo 5 phút",
            "",
            "### 5.1. 5 Tác vụ thử nghiệm trên Web Chat (`http://127.0.0.1:8501`)",
            "Giao cho 5–10 người tham gia chạy lần lượt:",
            "1. **Tìm theo ngân sách & nhu cầu:** *\"Laptop mỏng nhẹ dưới 20 triệu RAM từ 16GB cho sinh viên\"*",
            "2. **Hội thoại tiếp lượt 2 (ngữ cảnh):** *\"Trong mấy máy trên máy nào nhẹ hơn và pin lâu hơn?\"*",
            "3. **Hội thoại rỗng không bịa:** *\"Laptop dưới 10 triệu\"* → tiếp theo *\"Máy nào nhẹ nhất?\"*",
            "4. **Tư vấn kiến thức chung (`general_advice`):** *\"Người văn phòng nên chọn laptop theo tiêu chí nào?\"*",
            "5. **Chào hỏi & Ngoài phạm vi:** *\"Bạn có thể làm gì?\"* → *\"Tư vấn giúp mình máy giặt cửa ngang dưới 10 triệu\"*",
            "",
            "### 5.2. Phiếu khảo sát thang Likert (1–5) & Bảng tổng hợp",
            "Thang điểm: `1 = Rất không hài lòng` · `2 = Không hài lòng` · `3 = Bình thường` · `4 = Hài lòng` · `5 = Rất hài lòng`.",
            "",
            "| Mã người dùng | Độ chính xác giá & thông số | Mức độ tự nhiên tiếng Việt | Tốc độ phản hồi | Khả năng hiểu ngữ cảnh nhiều lượt | Mức độ hữu ích chung |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
            "| U01 | | | | | |",
            "| U02 | | | | | |",
            "| U03 | | | | | |",
            "| U04 | | | | | |",
            "| U05 | | | | | |",
            "| **Mean ± SD** | | | | | |",
            "",
            "### 5.3. Kịch bản Demo 5 phút trước Hội đồng",
            "1. **Phút 0–1 (Tổng quan kiến trúc & dữ liệu):** Mở Admin UI (`http://127.0.0.1:8000`), chỉ 3 thành phần chính: PostgreSQL 16 (33 cột + bảng giá đa nhà bán), ChromaDB 2 collection (`product_catalog` + `advisory_knowledge`), và bảng Nhật ký đồng bộ FPT/TGDD.",
            "2. **Phút 1–2 (Truy vấn phức tạp + Hard Filter + Soft Rerank):** Trên Streamlit (`http://127.0.0.1:8501`), hỏi *\"Laptop 15 củ RAM 16GB cho sinh viên\"*, mở phần *Chi tiết xử lý (Query Understanding)* chỉ rõ JSON filter, sản phẩm nguồn có link bán lẻ và thời gian retrieval (~chục ms).",
            "3. **Phút 2–3 (So sánh & Đa lượt):** Hỏi *\"So sánh điện thoại Samsung và Xiaomi tầm 10 triệu\"* → hỏi tiếp *\"Trong hai máy trên máy nào pin trâu hơn?\"* chứng minh LangGraph `follow_up_products` không truy xuất nhầm và giữ đúng ngữ cảnh.",
            "4. **Phút 3–4 (Chống ảo giác & Cẩm nang):** Hỏi *\"Laptop dưới 10 triệu\"* (trả 0 sản phẩm, tuyệt đối không bịa máy) và *\"Sinh viên học marketing dùng laptop cần yêu cầu gì?\"* (điều hướng sang `general_advice` trích dẫn cẩm nang).",
            "5. **Phút 4–5 (Quản trị & Hot-reload):** Thêm nhanh hoặc sửa 1 bài cẩm nang trên Admin `:8000` → bấm đồng bộ ChromaDB → quay lại Streamlit `:8501` thấy tri thức mới có hiệu lực ngay mà không cần khởi động lại app.",
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def _parse_bool_flag(raw: str | None) -> bool | None:
    if raw is None:
        return None
    val = raw.strip().casefold()
    if val in {"1", "true", "yes", "on"}:
        return True
    if val in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Giá trị boolean không hợp lệ: {raw!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m product_advisor evaluate",
        description="Đánh giá End-to-End LLM và gộp báo cáo tổng hợp duy nhất.",
    )
    parser.add_argument("--e2e", action="store_true", help="Chạy 24 kịch bản End-to-End qua LangGraph & LLM.")
    parser.add_argument("--merge", nargs="+", metavar="E2E_JSON", help="Gộp kết quả Ablation và các file E2E JSON thành 1 báo cáo duy nhất.")
    parser.add_argument("--provider", default="default", choices=("default", "nvidia", "openrouter"), help="Chọn provider cấu hình sẵn trong .env.")
    parser.add_argument("--profile-name", default=None, help="Tên profile lưu kết quả (VD: nvidia_nemotron, openrouter_ernie).")
    parser.add_argument("--model", default=None, help="Ghi đè tên model LLM.")
    parser.add_argument("--base-url", default=None, help="Ghi đè endpoint base_url.")
    parser.add_argument("--api-key-env", default=None, help="Tên biến môi trường chứa API key.")
    parser.add_argument("--disable-thinking", default=None, help="Ép tắt/bật thinking (true|false).")
    parser.add_argument("--temperature", type=float, default=None, help="Ghi đè LLM temperature.")
    parser.add_argument("--delay-seconds", type=float, default=3.0, help="Thời gian nghỉ giữa các lượt gọi LLM (không tính vào latency).")
    parser.add_argument("--resume", action="store_true", help="Bỏ qua các kịch bản đã pass trước đó trong file JSON.")
    parser.add_argument("--limit", type=int, default=None, help="Chỉ chạy N kịch bản đầu để thử nghiệm.")
    parser.add_argument("--ablation-json", default=str(DEFAULT_ABLATION_JSON), help="Đường dẫn JSON kết quả Retrieval Ablation khi chạy --merge.")
    parser.add_argument("--output", default=str(DEFAULT_REPORT_PATH), help="Đường dẫn 1 file Markdown tổng hợp đầu ra.")
    args = parser.parse_args(argv)

    if args.merge:
        ablation_path = Path(args.ablation_json)
        ablation_data = (
            json.loads(ablation_path.read_text(encoding="utf-8"))
            if ablation_path.exists()
            else None
        )
        e2e_list = [
            json.loads(Path(p).read_text(encoding="utf-8"))
            for p in args.merge
            if Path(p).exists()
        ]
        out_file = build_consolidated_report(
            ablation_report=ablation_data,
            e2e_reports=e2e_list,
            output_path=Path(args.output),
        )
        print(f"Đã tổng hợp toàn bộ báo cáo vào 1 file: {out_file}")
        return 0

    if args.e2e:
        settings = resolve_provider_settings(
            provider=args.provider,
            profile_name=args.profile_name,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            disable_thinking=_parse_bool_flag(args.disable_thinking),
            temperature=args.temperature,
        )
        report = run_e2e_evaluation(
            settings=settings,
            delay_seconds=max(0.0, args.delay_seconds),
            resume=args.resume,
            limit=args.limit,
        )
        s = report["summary"]
        print(
            f"\nHoàn tất E2E [{report['profile_name']}] ({report['model']}): "
            f"API {s['api_success_count']}/{s['turn_count']}, "
            f"Mode {s['mode_accuracy_pct']:.1f}%, "
            f"Price Grounding {s['price_grounding_pct']:.1f}%, "
            f"Citation {s['source_citation_pct']:.1f}%, "
            f"Hallucination {s['hallucination_pct']:.1f}%, "
            f"p50={s['latency']['total']['p50_ms']:.0f}ms"
        )
        return 0 if s["api_error_count"] == 0 else 1

    parser.print_help()
    return 0
