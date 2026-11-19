"""Tiện ích dùng chung cho các lệnh chạy trong terminal."""

from __future__ import annotations

import sys


def configure_utf8_stdio() -> None:
    """Cho phép CLI in tiếng Việt ổn định trên Windows và khi redirect output."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")
