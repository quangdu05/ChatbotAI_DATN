"""Audit dữ liệu CSV theo schema chuẩn mà không thay đổi dữ liệu nguồn."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from product_advisor.catalog.schema import validate_product_rows
from product_advisor.console import configure_utf8_stdio


PROJECT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_DATA_DIR = PROJECT_DIR / "data" / "canonical"


def load_csv_rows(data_dir: Path) -> list[dict]:
    """Đọc mọi CSV để validator phát hiện lỗi xuyên nhiều file và ID trùng."""
    rows: list[dict] = []
    for csv_file in sorted(data_dir.rglob("*.csv")):
        with csv_file.open(encoding="utf-8-sig", newline="") as file:
            rows.extend(csv.DictReader(file))
    return rows


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        prog="python -m product_advisor data validate",
        description="Kiểm tra chất lượng canonical data trước khi build index."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Trả exit code 1 nếu còn bất kỳ lỗi dữ liệu nào.",
    )
    args = parser.parse_args(argv)

    rows = load_csv_rows(args.data_dir)
    report = validate_product_rows(rows)

    print(f"Tổng số sản phẩm: {report.total_rows}")
    print(f"Sản phẩm đạt schema: {report.valid_rows}")
    print(f"Sản phẩm chưa đạt: {report.invalid_rows}")
    print(f"Tổng số lỗi: {len(report.issues)}")

    for issue in report.issues:
        print(f"- {issue.product_id} | {issue.field}: {issue.message}")

    if args.strict and not report.passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
