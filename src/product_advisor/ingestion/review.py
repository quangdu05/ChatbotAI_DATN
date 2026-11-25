"""Review discovery staging without bypassing canonical validation."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from product_advisor.ingestion.discovery import write_json_atomic


def apply_batch_review(review_file: Path, input_dir: Path, status: str) -> int:
    """Apply a validated review CSV to staging candidate JSON files."""
    with review_file.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"Danh sách duyệt trống: {review_file}")

    payloads: dict[Path, dict] = {}
    targets: list[tuple[dict, dict]] = []
    seen: set[tuple[str, int]] = set()
    for row in rows:
        candidate_file = str(row.get("candidate_file") or "").strip()
        try:
            candidate_index = int(row.get("candidate_index") or "")
        except ValueError as error:
            raise ValueError("candidate_index trong CSV không hợp lệ.") from error
        key = (candidate_file, candidate_index)
        if not candidate_file or key in seen:
            raise ValueError(f"Khóa ứng viên thiếu hoặc trùng trong CSV: {key!r}")
        seen.add(key)
        if status == "approved" and (
            row.get("recommended_action") != "ready_for_human_approval"
            or row.get("official_source_status") != "verified"
        ):
            raise ValueError(
                f"Không thể duyệt {key!r}: ứng viên chưa có nguồn hãng verified."
            )

        path = input_dir / candidate_file
        if path.parent.resolve() != input_dir.resolve() or not path.is_file():
            raise ValueError(f"File ứng viên không hợp lệ: {candidate_file!r}")
        payload = payloads.setdefault(
            path,
            json.loads(path.read_text(encoding="utf-8")),
        )
        candidates = payload.get("candidates") or []
        if not 0 <= candidate_index < len(candidates):
            raise ValueError(f"Index ngoài phạm vi: {key!r}")
        candidate = candidates[candidate_index]
        if str(candidate.get("sku") or "") != str(row.get("sku") or ""):
            raise ValueError(f"SKU staging không khớp CSV tại {key!r}")
        targets.append((candidate, row))

    for candidate, _row in targets:
        candidate["verification_status"] = status
    for path, payload in payloads.items():
        write_json_atomic(path, payload)
    return len(targets)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m product_advisor retail review",
        description="Liệt kê hoặc gắn trạng thái duyệt cho ứng viên staging.",
    )
    parser.add_argument("file", type=Path)
    parser.add_argument("--set", choices=("approved", "rejected"))
    parser.add_argument("--index", type=int)
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="Thư mục chứa candidate_file khi duyệt hàng loạt từ CSV.",
    )
    args = parser.parse_args(argv)
    if args.file.suffix.casefold() == ".csv":
        if not args.set or args.index is not None:
            raise SystemExit("Duyệt CSV yêu cầu --set và không dùng --index.")
        input_dir = args.input_dir or args.file.parent
        count = apply_batch_review(args.file, input_dir, args.set)
        print(f"Đã gắn {args.set} cho {count} ứng viên từ {args.file}.")
        print("Ứng viên approved vẫn phải được chuẩn hóa và qua validator trước khi import.")
        return 0

    payload = json.loads(args.file.read_text(encoding="utf-8"))
    candidates = payload.get("candidates", [])
    if args.set:
        if args.index is None or not 0 <= args.index < len(candidates):
            raise SystemExit("--index phải trỏ tới một ứng viên hợp lệ.")
        candidates[args.index]["verification_status"] = args.set
        write_json_atomic(args.file, payload)
    for index, item in enumerate(candidates):
        print(
            f"[{index}] {item.get('verification_status', 'pending'):>12} | "
            f"{item.get('retailer_name') or item.get('retailer_key')} | "
            f"{item.get('category')} | {item.get('name')} | {item.get('sale_price_vnd')}"
        )
    print("Ứng viên approved vẫn phải được chuẩn hóa và qua validator trước khi import.")
    return 0
