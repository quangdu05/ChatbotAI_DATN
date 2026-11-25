import csv
import json
import tempfile
import unittest
from pathlib import Path

from product_advisor.ingestion.promotion import (
    build_review_queue,
    build_shortlist,
    classify_candidates,
    apply_source_evidence,
)
from product_advisor.ingestion.review import apply_batch_review


def product(product_id="LAP001", model="Vivobook 14 X1404VA", price="18000000"):
    return {
        "id": product_id,
        "category": "laptop",
        "brand": "ASUS",
        "model": model,
        "estimated_price_vnd": price,
        "availability_status": "in_stock",
    }


def candidate(name, price=12_000_000, **values):
    row = {
        "name": name,
        "brand": "ASUS",
        "category": "laptop",
        "sku": values.pop("sku", "SKU-1"),
        "canonical_url": values.pop("canonical_url", "https://fptshop.com.vn/test"),
        "sale_price_vnd": price,
        "retailer_key": values.pop("retailer_key", "fpt"),
        "verification_status": "needs_official_source",
        "variants": [{"in_stock": True, "name": name}],
    }
    row.update(values)
    return row


class PromotionTests(unittest.TestCase):
    def test_batch_review_approves_only_matching_verified_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate_path = root / "fpt_candidates.json"
            candidate_path.write_text(
                json.dumps({"candidates": [{"sku": "SKU-1"}]}),
                encoding="utf-8",
            )
            review_path = root / "ready.csv"
            with review_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=(
                        "candidate_file", "candidate_index", "sku",
                        "recommended_action", "official_source_status",
                    ),
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "candidate_file": candidate_path.name,
                        "candidate_index": 0,
                        "sku": "SKU-1",
                        "recommended_action": "ready_for_human_approval",
                        "official_source_status": "verified",
                    }
                )

            self.assertEqual(apply_batch_review(review_path, root, "approved"), 1)
            payload = json.loads(candidate_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["candidates"][0]["verification_status"], "approved")

    def test_batch_review_rejects_unverified_approval(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "fpt_candidates.json").write_text(
                json.dumps({"candidates": [{"sku": "SKU-1"}]}),
                encoding="utf-8",
            )
            review_path = root / "ready.csv"
            review_path.write_text(
                "candidate_file,candidate_index,sku,recommended_action,official_source_status\n"
                "fpt_candidates.json,0,SKU-1,find_official_source,not_found\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "verified"):
                apply_batch_review(review_path, root, "approved")

    def test_exact_model_becomes_existing_offer(self):
        result = classify_candidates(
            [candidate("Laptop ASUS Vivobook 14 X1404VA")],
            [product()],
        )[0]
        self.assertEqual(result["classification"], "existing_offer")
        self.assertEqual(result["matched_product_id"], "LAP001")

    def test_missing_sku_is_invalid(self):
        result = classify_candidates(
            [candidate("ASUS New Model", sku="")],
            [],
        )[0]
        self.assertEqual(result["classification"], "invalid")
        self.assertIn("sku", result["issue"])

    def test_shortlist_fills_only_price_band_deficit(self):
        products = [
            product(f"LAP{index:03d}", f"Existing {index}", "30000000")
            for index in range(1, 6)
        ]
        names = (
            "ASUS Vivobook Go 14",
            "ASUS ExpertBook P1",
            "ASUS TUF Gaming A15",
            "ASUS Zenbook 14 OLED",
            "ASUS Chromebook CX14",
            "ASUS ProArt PX13",
        )
        classified = classify_candidates(
            [
                candidate(name, price=10_000_000 + index, sku=f"SKU-{index}")
                for index, name in enumerate(names)
            ],
            products,
        )
        shortlist, deficits = build_shortlist(classified, products, minimum_per_band=5)
        low_price_laptops = [item for item in shortlist if item["category"] == "laptop"]
        self.assertEqual(deficits["laptop"][0], 5)
        self.assertEqual(len(low_price_laptops), 5)

    def test_review_queue_never_auto_approves(self):
        classified = classify_candidates(
            [candidate("ASUS New Product", verification_status="needs_official_source")],
            [],
        )
        queue = build_review_queue(classified)
        self.assertTrue(queue[0]["review_required"])
        self.assertEqual(queue[0]["recommended_action"], "find_official_source")
        self.assertEqual(queue[0]["verification_status"], "needs_official_source")

    def test_ambiguous_match_is_reviewed_before_new_product(self):
        ambiguous = classify_candidates(
            [candidate("ASUS Vivobook 14 X1404VB")],
            [product()],
        )[0]
        new_product = classify_candidates([candidate("ASUS Zenbook Duo UX99")], [product()])[0]
        queue = build_review_queue([new_product, ambiguous])
        self.assertEqual(queue[0]["recommended_action"], "compare_existing")

    def test_verified_source_still_requires_human_approval(self):
        classified = classify_candidates([candidate("ASUS Zenbook Duo UX99")], [product()])
        enriched = apply_source_evidence(
            classified,
            {
                ("fpt", "SKU-1"): {
                    "official_source_status": "verified",
                    "official_source_url": "https://www.asus.com/test",
                }
            },
        )
        queue = build_review_queue(enriched)
        self.assertEqual(queue[0]["recommended_action"], "ready_for_human_approval")
        self.assertTrue(queue[0]["review_required"])
        self.assertEqual(queue[0]["verification_status"], "needs_official_source")


if __name__ == "__main__":
    unittest.main(verbosity=2)
