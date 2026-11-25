"""Separate specification completeness from readiness for catalog import."""
import csv
from pathlib import Path

from product_advisor.catalog.preparation import write_csv_atomic
from product_advisor.catalog.schema import validate_product_rows
from product_advisor.config import DATA_DIR


def main():
    directory = DATA_DIR / "staging" / "retail"
    with (directory / "approved_normalized_draft.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    report = validate_product_rows(rows)
    invalid = {issue.product_id for issue in report.issues}
    complete = [row for row in rows if row["id"] not in invalid]
    write_csv_atomic(directory / "spec_complete_review.csv", complete)
    write_csv_atomic(
        directory / "spec_incomplete_review.csv",
        [row for row in rows if row["id"] in invalid],
    )
    markers = ("Chỉ tư vấn sau", "Chưa kết luận", "Bản ghi đang", "Chưa đưa vào RAG")
    fields = ("recommended_for", "description", "advantages", "limitations", "buying_advice")
    blocked = [
        row["id"] for row in complete
        if any(marker in row[field] for field in fields for marker in markers)
    ]
    print(f"Specification-complete: {len(complete)}; incomplete: {len(invalid)}")
    print(f"Still containing draft advice: {len(blocked)}")
    print("No database import performed.")


if __name__ == "__main__":
    main()
