import tempfile
import unittest
from pathlib import Path

from product_advisor.ingestion.normalization import build_normalized_draft, load_spec_enrichment, _clean_model


def candidate(**values):
    row = {
        "name": "Laptop Acer Nitro X (Core 5 210H, 16GB, 512GB, RTX 5050 8GB, Full HD 180Hz, Win11)",
        "brand": "Acer",
        "category": "laptop",
        "sku": "SKU-1",
        "sale_price_vnd": 20_000_000,
        "canonical_url": "https://example.test/product",
        "retailer_key": "fpt",
        "retailer_name": "FPT Shop",
        "collected_at": "2026-11-23",
        "verification_status": "approved",
        "variants": [
            {"sku": "SKU-1", "name": "Acer Nitro X 16GB 512GB", "in_stock": True}
        ],
    }
    row.update(values)
    return row


class ApprovedNormalizationTests(unittest.TestCase):
    def test_existing_sku_is_excluded_even_when_model_was_corrected(self):
        existing = {"id": "LAP053", "category": "laptop", "brand": "Acer",
                    "model": "Corrected official model", "price_source_product_id": "SKU-1",
                    "price_source_url": "https://fptshop.com.vn/product"}
        self.assertEqual(build_normalized_draft([candidate()], [existing], {}), [])

    def test_partial_import_keeps_reserved_staging_id(self):
        saved = {"id": "LAP053", "category": "laptop",
                 "price_source_product_id": "SKU-1",
                 "price_source_url": "https://fptshop.com.vn/product"}
        rows = build_normalized_draft(
            [candidate()],
            [{"id": "LAP075", "category": "laptop", "brand": "Other", "model": "Imported"}],
            {}, {("fpt", "SKU-1"): {"_expected_id": "LAP053"}}, [saved],
        )
        self.assertEqual(rows[0]["id"], "LAP053")

    def test_reserved_id_collision_is_rejected(self):
        saved = {"id": "LAP053", "category": "laptop",
                 "price_source_product_id": "SKU-1",
                 "price_source_url": "https://fptshop.com.vn/product"}
        with self.assertRaisesRegex(ValueError, "ID staging"):
            build_normalized_draft(
                [candidate()],
                [{"id": "LAP053", "category": "laptop", "brand": "Other", "model": "Existing"}],
                {}, previous_rows=[saved],
            )

    def test_phone_variants_keep_storage_in_model(self):
        names = []
        for storage in ("128GB", "256GB"):
            item = candidate(
                category="smartphone", brand="OPPO",
                variants=[{"sku": "SKU-1", "name": f"OPPO A7 Pro 5G 8GB/{storage}"}],
            )
            names.append(_clean_model(item))
            self.assertIn(storage, names[-1])
        self.assertNotEqual(*names)

    def test_builds_new_product_draft_with_next_id_and_exact_sku(self):
        evidence = {
            ("fpt", "SKU-1"): {
                "official_source_status": "verified",
                "official_source_name": "Acer",
                "official_source_url": "https://www.acer.com/specs",
                "official_source_checked_at": "2026-11-23",
            }
        }
        rows = build_normalized_draft(
            [candidate()],
            [{"id": "LAP052", "category": "laptop", "brand": "Other", "model": "Old"}],
            evidence,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "LAP053")
        self.assertEqual(rows[0]["ram"], "16GB")
        self.assertEqual(rows[0]["storage"], "512GB")
        self.assertEqual(rows[0]["price_source_product_id"], "SKU-1")
        self.assertEqual(rows[0]["spec_source_url"], "https://www.acer.com/specs")

    def test_excludes_approved_existing_offer(self):
        existing = {
            "id": "LAP052",
            "category": "laptop",
            "brand": "Acer",
            "model": "Nitro X 16GB 512GB",
        }
        self.assertEqual(build_normalized_draft([candidate()], [existing], {}), [])

    def test_overlays_only_reviewed_spec_fields(self):
        rows = build_normalized_draft(
            [candidate()],
            [{"id": "LAP052", "category": "laptop", "brand": "Other", "model": "Old"}],
            {},
            {
                ("fpt", "SKU-1"): {
                    "_expected_id": "LAP053",
                    "battery_capacity": "76Wh",
                    "charging": "135W",
                    "connectivity": "Wi-Fi 6, HDMI 2.1",
                    "estimated_price_vnd": "1",
                }
            },
        )
        self.assertEqual(rows[0]["battery_capacity"], "76Wh")
        self.assertEqual(rows[0]["charging"], "135W")
        self.assertEqual(rows[0]["estimated_price_vnd"], "20000000")

    def test_load_spec_enrichment_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "specs.csv"
            path.write_text(
                "id,retailer_key,sku,charging\n"
                "LAP053,fpt,SKU-1,100W\n"
                "LAP053,fpt,SKU-1,120W\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "Trùng retailer/SKU fpt/SKU-1"):
                load_spec_enrichment(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
