"""Report in-stock product coverage across agreed price segments."""

from __future__ import annotations

from product_advisor.db.repository import load_product_rows


PRICE_BANDS = {
    "smartphone": ((0, 5_000_000), (5_000_000, 10_000_000), (10_000_000, 20_000_000), (20_000_000, None)),
    "laptop": ((0, 15_000_000), (15_000_000, 25_000_000), (25_000_000, 40_000_000), (40_000_000, None)),
    "tablet": ((0, 8_000_000), (8_000_000, 15_000_000), (15_000_000, 25_000_000), (25_000_000, None)),
}


def coverage_counts(rows: list[dict]) -> dict[str, list[int]]:
    counts = {category: [0] * len(bands) for category, bands in PRICE_BANDS.items()}
    for row in rows:
        category = str(row.get("category") or "")
        if category not in PRICE_BANDS or row.get("availability_status") != "in_stock":
            continue
        price = int(str(row.get("estimated_price_vnd") or "0").replace(",", ""))
        for index, (minimum, maximum) in enumerate(PRICE_BANDS[category]):
            if price >= minimum and (maximum is None or price < maximum):
                counts[category][index] += 1
                break
    return counts


def _label(minimum: int, maximum: int | None) -> str:
    if maximum is None:
        return f">= {minimum / 1_000_000:g} triệu"
    return f"{minimum / 1_000_000:g}–<{maximum / 1_000_000:g} triệu"


def main(argv: list[str] | None = None) -> int:
    if argv and argv[0] in {"-h", "--help"}:
        print("Cách dùng: python -m product_advisor retail coverage")
        return 0
    if argv:
        raise SystemExit("Lệnh retail coverage không nhận tham số.")
    counts = coverage_counts(load_product_rows())
    has_gap = False
    for category, bands in PRICE_BANDS.items():
        print(category)
        for band, count in zip(bands, counts[category]):
            warning = "  <- cần bổ sung" if count < 5 else ""
            has_gap = has_gap or count < 5
            print(f"  {_label(*band)}: {count}{warning}")
    return 1 if has_gap else 0
