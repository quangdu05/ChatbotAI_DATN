"""Cấu hình dùng chung cho toàn bộ ứng dụng."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHROMA_DIR = PROJECT_ROOT / "chroma_db"
DATA_DIR = PROJECT_ROOT / "data"
LEGACY_SQLITE_PATH = DATA_DIR / "products.db"

COLLECTION_NAME = "product_catalog"
EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
DEEPSEEK_MODEL_DEFAULT = "deepseek-chat"
DEEPSEEK_BASE_URL_DEFAULT = "https://api.deepseek.com"
MAX_UNSUMMARIZED_TURNS = 6
RECENT_TURNS_AFTER_SUMMARY = 3

load_dotenv(PROJECT_ROOT / ".env")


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
