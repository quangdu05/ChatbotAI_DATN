"""Cấu hình dùng chung cho toàn bộ ứng dụng."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
CHROMA_SYNC_MARKER = CHROMA_DIR / ".sync_version"
DATA_DIR = PROJECT_ROOT / "data"
STAGING_RETAIL_DIR = DATA_DIR / "staging" / "retail"
LOGS_DIR = DATA_DIR / "logs"
LEGACY_SQLITE_PATH = DATA_DIR / "products.db"

COLLECTION_NAME = "product_catalog"
KNOWLEDGE_COLLECTION_NAME = "advisory_knowledge"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
DEEPSEEK_MODEL_DEFAULT = "deepseek-chat"
DEEPSEEK_BASE_URL_DEFAULT = "https://api.deepseek.com"
MAX_UNSUMMARIZED_TURNS = 6
RECENT_TURNS_AFTER_SUMMARY = 3

load_dotenv(PROJECT_ROOT / ".env")


def admin_bootstrap_username() -> str:
    """Tài khoản quản trị khởi tạo mặc định khi chưa có user nào trong DB."""
    return os.getenv("ADMIN_BOOTSTRAP_USERNAME", "admin").strip() or "admin"


def admin_bootstrap_password() -> str:
    """Mật khẩu khởi tạo mặc định cho tài khoản quản trị đầu tiên."""
    return os.getenv("ADMIN_BOOTSTRAP_PASSWORD", "admin123").strip() or "admin123"


def admin_session_ttl_hours() -> int:
    """Thời hạn phiên đăng nhập trang quản trị (giờ)."""
    raw = os.getenv("ADMIN_SESSION_TTL_HOURS", "24").strip()
    try:
        hours = int(raw)
    except ValueError:
        return 24
    return max(1, min(168, hours))


def deepseek_model() -> str:
    return os.getenv("DEEPSEEK_MODEL", DEEPSEEK_MODEL_DEFAULT).strip()


def deepseek_base_url() -> str:
    return os.getenv("DEEPSEEK_BASE_URL", DEEPSEEK_BASE_URL_DEFAULT).strip()


def llm_disable_thinking() -> bool:
    """Xác định có tắt chế độ thinking của model hay không qua biến môi trường."""
    raw_value = os.getenv("LLM_DISABLE_THINKING")
    if raw_value is not None:
        normalized = raw_value.strip().casefold()
        if normalized in {"1", "true", "yes"}:
            return True
        if normalized in {"0", "false", "no"}:
            return False
    return "api.deepseek.com" in deepseek_base_url().casefold()


def llm_temperature() -> float:
    """Độ sáng tạo của LLM (0.0 - 2.0; mặc định 0.2 cho RAG chính xác)."""
    raw = os.getenv("LLM_TEMPERATURE", "").strip()
    if not raw:
        return 0.2
    try:
        value = float(raw)
    except ValueError:
        return 0.2
    return max(0.0, min(2.0, value))


def llm_top_p() -> float | None:
    """Nucleus sampling top_p của LLM (0.0 < top_p <= 1.0; rỗng = mặc định API)."""
    raw = os.getenv("LLM_TOP_P", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    if value <= 0.0:
        return None
    return min(1.0, value)


def llm_top_k() -> int | None:
    """Token sampling top_k (chỉ gửi qua extra_body khi đặt giá trị > 0)."""
    raw = os.getenv("LLM_TOP_K", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def llm_max_tokens() -> int | None:
    """Giới hạn số token tối đa cho mỗi câu trả lời LLM (rỗng = mặc định model)."""
    raw = os.getenv("LLM_MAX_TOKENS", "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def rag_top_k() -> int:
    """Số lượng sản phẩm tối đa trả về từ ChromaDB (mặc định 3)."""
    raw = os.getenv("RAG_TOP_K", "").strip()
    if not raw:
        return 3
    try:
        value = int(raw)
    except ValueError:
        return 3
    return max(1, min(10, value))


def knowledge_top_k() -> int:
    """Số lượng đoạn cẩm nang tối đa lấy từ advisory_knowledge (mặc định 4)."""
    raw = os.getenv("KNOWLEDGE_TOP_K", "").strip()
    if not raw:
        return 4
    try:
        value = int(raw)
    except ValueError:
        return 4
    return max(1, min(10, value))


def knowledge_max_distance() -> float:
    """Ngưỡng khoảng cách cosine tối đa cho cẩm nang tư vấn (mặc định 0.35)."""
    raw = os.getenv("KNOWLEDGE_MAX_DISTANCE", "").strip()
    if not raw:
        return 0.35
    try:
        value = float(raw)
    except ValueError:
        return 0.35
    return max(0.05, min(1.0, value))
