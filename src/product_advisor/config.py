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
DEEPSEEK_MODEL_DEFAULT = "deepseek-flash"
DEEPSEEK_BASE_URL_DEFAULT = "https://api.deepseek.com"

load_dotenv(PROJECT_ROOT / ".env")


def deepseek_model() -> str:
    return os.getenv("DEEPSEEK_MODEL", DEEPSEEK_MODEL_DEFAULT).strip()


def deepseek_base_url() -> str:
    return os.getenv("DEEPSEEK_BASE_URL", DEEPSEEK_BASE_URL_DEFAULT).strip()
