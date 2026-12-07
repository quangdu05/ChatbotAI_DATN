"""Lệnh quản trị PostgreSQL."""

from __future__ import annotations

import argparse
from pathlib import Path

from product_advisor.config import LEGACY_SQLITE_PATH
from product_advisor.console import configure_utf8_stdio
from product_advisor.db.constants import DATABASE_SCHEMA_VERSION
from product_advisor.db.repository import (
    export_database,
    import_canonical_directory,
    validate_database,
)
from product_advisor.db.schema import initialize_database
from product_advisor.db.transfer import migrate_sqlite_database


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m product_advisor db",
        description="Quản lý dữ liệu sản phẩm PostgreSQL cho hệ thống RAG.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="Tạo và nâng schema PostgreSQL an toàn.")
    import_parser = commands.add_parser(
        "import", help="Kiểm định và import thư mục canonical CSV."
    )
    import_parser.add_argument("data_dir", type=Path)
    migrate_parser = commands.add_parser(
        "migrate-sqlite", help="Sao chép SQLite cũ sang PostgreSQL."
    )
    migrate_parser.add_argument(
        "sqlite_path", type=Path, nargs="?", default=LEGACY_SQLITE_PATH
    )
    commands.add_parser("validate", help="Kiểm tra toàn bộ dữ liệu PostgreSQL.")
    export_parser = commands.add_parser("export", help="Xuất PostgreSQL thành CSV.")
    export_parser.add_argument("output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdio()
    args = build_parser().parse_args(argv)
    if args.command == "init":
        initialize_database()
        from product_advisor.db.admin_repository import (
            ensure_bootstrap_admin,
            get_sync_settings,
            seed_default_knowledge_articles,
        )

        admin_user = ensure_bootstrap_admin()
        seeded_articles = seed_default_knowledge_articles()
        get_sync_settings()
        print(
            f"Đã khởi tạo PostgreSQL schema version {DATABASE_SCHEMA_VERSION} "
            f"(admin mặc định: {admin_user['username']}, "
            f"bài cẩm nang khởi tạo: {seeded_articles})."
        )
    elif args.command == "import":
        count = import_canonical_directory(args.data_dir)
        print(f"Đã import {count} sản phẩm vào PostgreSQL.")
    elif args.command == "migrate-sqlite":
        products, histories = migrate_sqlite_database(args.sqlite_path)
        print(f"Migration hoàn tất: {products} sản phẩm, {histories} snapshot.")
    elif args.command == "validate":
        products, histories = validate_database()
        print(f"PostgreSQL hợp lệ: {products} sản phẩm, {histories} snapshot.")
    elif args.command == "export":
        count = export_database(args.output)
        print(f"Đã xuất {count} sản phẩm vào {args.output}.")
    return 0
