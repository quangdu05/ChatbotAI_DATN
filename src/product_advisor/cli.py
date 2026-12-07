"""Giao diện lệnh thống nhất của product_advisor."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from product_advisor.console import configure_utf8_stdio


HELP = """Hệ thống RAG tư vấn sản phẩm.

Cách dùng:
  python -m product_advisor chat
  python -m product_advisor web [--port 8501] [--host 127.0.0.1] [--headless]
  python -m product_advisor admin [--port 8000] [--host 127.0.0.1]
  python -m product_advisor db init|import|validate|export|migrate-sqlite
  python -m product_advisor data prepare|validate
  python -m product_advisor index build
  python -m product_advisor retail collect|refresh|review|run|coverage|promote|normalize
  python -m product_advisor evaluate [--qu | --ablation | --e2e | --merge ...]
"""


def _run_admin(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m product_advisor admin",
        description="Khởi chạy trang Web Quản trị tri thức (FastAPI) cho Product Advisor.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Cổng chạy máy chủ FastAPI Admin (mặc định: 8000).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Địa chỉ lắng nghe (mặc định: 127.0.0.1).",
    )
    args = parser.parse_args(argv)
    import uvicorn

    from product_advisor.admin.app import create_admin_app

    app = create_admin_app()
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _run_web(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m product_advisor web",
        description="Khởi chạy giao diện web Streamlit cho Product Advisor.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Cổng chạy Streamlit (mặc định: 8501).",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Địa chỉ lắng nghe (mặc định: 127.0.0.1).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Chạy Streamlit ở chế độ headless.",
    )
    args = parser.parse_args(argv)
    app_path = Path(__file__).resolve().parent / "web" / "app.py"
    headless_args = ["--server.headless", "true"] if args.headless else []
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.port",
            str(args.port),
            "--server.address",
            args.host,
            *headless_args,
        ],
        check=False,
    )
    return completed.returncode


def _take_action(
    args: list[str], group: str, actions: str
) -> tuple[str | None, list[str]]:
    if not args or args[0] in {"-h", "--help"}:
        print(f"Cách dùng: python -m product_advisor {group} {actions}")
        return None, []
    return args[0], args[1:]


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdio()
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        print(HELP)
        return 0

    command, rest = args[0], args[1:]
    if command == "chat":
        if rest and rest[0] in {"-h", "--help"}:
            print("Cách dùng: python -m product_advisor chat")
            return 0
        from product_advisor.chat.service import main as chat_main

        return chat_main(rest)
    if command == "web":
        return _run_web(rest)
    if command == "admin":
        return _run_admin(rest)
    if command == "db":
        from product_advisor.db.cli import main as db_main

        return db_main(rest)
    if command == "data":
        action, action_args = _take_action(rest, command, "prepare|validate")
        if action is None:
            return 0
        if action == "prepare":
            from product_advisor.catalog.preparation import main as prepare_main

            return prepare_main(action_args)
        if action == "validate":
            from product_advisor.catalog.validation import main as validate_main

            return validate_main(action_args)
    if command == "index":
        action, action_args = _take_action(rest, command, "build")
        if action is None:
            return 0
        if action == "build":
            if action_args and action_args[0] in {"-h", "--help"}:
                print("Cách dùng: python -m product_advisor index build")
                return 0
            from product_advisor.rag.index import main as index_main

            return index_main(action_args)
    if command == "retail":
        action, action_args = _take_action(
            rest,
            command,
            "collect|refresh|review|run|coverage|promote|normalize",
        )
        if action is None:
            return 0
        if action == "collect":
            from product_advisor.ingestion.discovery import main as collect_main

            return collect_main(action_args)
        if action == "refresh":
            from product_advisor.ingestion.refresh import main as refresh_main

            return refresh_main(action_args)
        if action == "review":
            from product_advisor.ingestion.review import main as review_main

            return review_main(action_args)
        if action == "run":
            from product_advisor.ingestion.service import main as service_main

            return service_main(action_args)
        if action == "coverage":
            from product_advisor.ingestion.coverage import main as coverage_main

            return coverage_main(action_args)
        if action == "promote":
            from product_advisor.ingestion.promotion import main as promotion_main

            return promotion_main(action_args)
        if action == "normalize":
            from product_advisor.ingestion.normalization import main as normalization_main

            return normalization_main(action_args)
    if command == "evaluate":
        if rest and rest[0] in {"-h", "--help"}:
            print(
                "Cách dùng:\n"
                "  python -m product_advisor evaluate              # Baseline 30 câu retrieval offline\n"
                "  python -m product_advisor evaluate --qu         # 40 câu Query Understanding offline\n"
                "  python -m product_advisor evaluate --ablation   # Ablation 3 cấu hình + Retrieval nâng cao + Knowledge offline\n"
                "  python -m product_advisor evaluate --e2e ...    # 24 kịch bản End-to-End qua LangGraph & LLM\n"
                "  python -m product_advisor evaluate --merge ...  # Gộp kết quả thành 1 file báo cáo duy nhất"
            )
            return 0
        if "--e2e" in rest or "--merge" in rest:
            from product_advisor.chat.evaluation import main as chat_eval_main

            return chat_eval_main(rest)
        from product_advisor.rag.evaluation import main as evaluation_main

        return evaluation_main(rest)

    print(f"Lệnh không hợp lệ: {' '.join(args)}\n\n{HELP}", file=sys.stderr)
    return 2
