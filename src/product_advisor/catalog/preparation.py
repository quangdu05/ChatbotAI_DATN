"""Normalize staged product data and generate deterministic Vietnamese RAG text."""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from pathlib import Path

from product_advisor.catalog.schema import CANONICAL_COLUMNS, validate_product_rows
from product_advisor.console import configure_utf8_stdio


CATEGORY_LABELS = {
    "laptop": "laptop",
    "smartphone": "điện thoại thông minh",
    "tablet": "máy tính bảng",
}


def normalize_price(value: object) -> int:
    """Đổi giá có dấu phân cách thành số nguyên VND."""
    digits = "".join(character for character in str(value) if character.isdigit())
    return int(digits) if digits else 0


def normalize_product_row(row: dict) -> dict:
    """Chuẩn hóa whitespace, category và giá mà không đoán dữ liệu bị thiếu."""
    normalized = {
        column: str(row.get(column) or "").strip()
        for column in CANONICAL_COLUMNS
    }
    normalized["category"] = normalized["category"].casefold()
    normalized["availability_status"] = normalized["availability_status"].casefold()

    price_vnd = normalize_price(normalized["estimated_price_vnd"])
    normalized["estimated_price_vnd"] = str(price_vnd) if price_vnd else ""
    if price_vnd:
        normalized["price_display_vnd"] = f"{price_vnd:,}"

    normalized["rag_document"] = build_rag_document_vi(normalized)
    return normalized


def build_rag_document_vi(row: dict) -> str:
    """Sinh nội dung embedding từ schema để thông số và document không lệch nhau."""
    category = row.get("category", "")
    parts = [
        f"{row.get('brand', '')} {row.get('model', '')} là "
        f"{CATEGORY_LABELS.get(category, category)}.",
        f"Giá tham khảo: {row.get('price_display_vnd', '')} VND.",
        f"Bộ xử lý: {row.get('processor', '')}.",
        f"RAM: {row.get('ram', '')}.",
        f"Lưu trữ: {row.get('storage', '')}.",
        f"Màn hình: {row.get('display', '')}.",
    ]

    if category == "laptop":
        parts.append(f"Đồ họa: {row.get('graphics', '')}.")
        parts.append(f"Thời lượng pin: {row.get('estimated_battery_life', '')}.")
        parts.append(f"Dung lượng pin: {row.get('battery_capacity', '')}.")
    else:
        parts.append(f"Camera: {row.get('camera', '')}.")
        parts.append(f"Dung lượng pin: {row.get('battery_capacity', '')}.")

    parts.extend(
        [
            f"Sạc: {row.get('charging', '')}.",
            f"Trọng lượng: {row.get('weight', '')}.",
            f"Hệ điều hành: {row.get('os', '')}.",
            f"Kết nối: {row.get('connectivity', '')}.",
            f"Phù hợp cho: {row.get('recommended_for', '')}.",
            f"Mô tả: {row.get('description', '')}.",
            f"Ưu điểm: {row.get('advantages', '')}.",
            f"Hạn chế: {row.get('limitations', '')}.",
            f"Lời khuyên mua: {row.get('buying_advice', '')}.",
        ]
    )
    return " ".join(part for part in parts if not part.endswith(": ."))


def read_csv_rows(input_path: Path) -> list[dict]:
    with input_path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def prepare_rows(rows: list[dict]) -> list[dict]:
    """Normalize rồi chặn toàn bộ batch nếu còn một bản ghi không hợp lệ."""
    normalized_rows = [normalize_product_row(row) for row in rows]
    report = validate_product_rows(normalized_rows)
    if not report.passed:
        details = "\n".join(
            f"{issue.product_id} | {issue.field}: {issue.message}"
            for issue in report.issues
        )
        raise ValueError(f"Dữ liệu chưa đạt schema:\n{details}")
    return normalized_rows


def write_csv_atomic(output_path: Path, rows: list[dict]) -> None:
    """Chỉ thay file đích sau khi toàn bộ batch đã hợp lệ."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}-",
        suffix=".tmp",
        dir=output_path.parent,
        text=True,
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=CANONICAL_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary_name, output_path)
    except Exception:
        Path(temporary_name).unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    configure_utf8_stdio()
    parser = argparse.ArgumentParser(
        prog="python -m product_advisor data prepare",
        description="Chuẩn hóa staging CSV thành canonical CSV đã kiểm định."
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)

    prepared_rows = prepare_rows(read_csv_rows(args.input))
    write_csv_atomic(args.output, prepared_rows)
    print(f"Đã chuẩn hóa {len(prepared_rows)} sản phẩm vào {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
