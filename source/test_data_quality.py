"""Unit test cho schema và cổng chất lượng dữ liệu sản phẩm."""

import csv
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

from source.data_schema import (
    CANONICAL_COLUMNS,
    is_product_indexable,
    validate_product_row,
    validate_product_rows,
)
from source.build_index import (
    load_database_documents,
    parse_weight_kg,
    rows_to_documents,
)
from source.database import import_product_rows
from source.prepare_data import build_rag_document_vi, normalize_product_row, prepare_rows


PROJECT_DIR = Path(__file__).resolve().parents[1]


def complete_product(category: str, product_id: str) -> dict:
    """Tạo fixture đầy đủ; giá trị tập trung kiểm tra schema, không dùng làm dữ liệu thật."""
    row = {column: "fixture-value" for column in CANONICAL_COLUMNS}
    row.update(
        {
            "id": product_id,
            "category": category,
            "brand": "Test Brand",
            "model": "Test Model",
            "estimated_price_vnd": "10000000",
            "price_display_vnd": "10,000,000",
            "spec_source_name": "Samsung",
            "spec_source_url": "https://www.samsung.com/vn/test-product",
            "spec_verified_at": "2026-11-12",
            "price_source_name": "Thế Giới Di Động",
            "price_source_url": "https://www.thegioididong.com/test-product",
            "price_source_product_id": "TEST-SKU-001",
            "price_checked_at": "2026-11-12",
            "availability_status": "in_stock",
            "availability_checked_at": "2026-11-12",
        }
    )
    return row


class ProductSchemaTests(unittest.TestCase):
    def test_complete_laptop_passes(self):
        issues = validate_product_row(
            complete_product("laptop", "LAP101"),
            today=date(2026, 11, 12),
        )
        self.assertEqual(issues, [])

    def test_complete_smartphone_passes_without_graphics(self):
        row = complete_product("smartphone", "PHN101")
        row["graphics"] = ""
        row["estimated_battery_life"] = ""

        issues = validate_product_row(row, today=date(2026, 11, 12))

        self.assertEqual(issues, [])

    def test_complete_tablet_passes(self):
        issues = validate_product_row(
            complete_product("tablet", "TAB101"),
            today=date(2026, 11, 12),
        )
        self.assertEqual(issues, [])

    def test_missing_category_specific_field_is_rejected(self):
        row = complete_product("tablet", "TAB102")
        row["camera"] = ""

        issues = validate_product_row(row, today=date(2026, 11, 12))

        self.assertTrue(
            any(issue.field == "camera" and "Thiếu" in issue.message for issue in issues)
        )

    def test_laptop_accepts_verified_battery_capacity_instead_of_runtime(self):
        row = complete_product("laptop", "LAP106")
        row["estimated_battery_life"] = ""
        row["battery_capacity"] = "50Wh"

        issues = validate_product_row(row, today=date(2026, 11, 12))

        self.assertEqual(issues, [])

    def test_laptop_without_any_battery_fact_is_rejected(self):
        row = complete_product("laptop", "LAP107")
        row["estimated_battery_life"] = ""
        row["battery_capacity"] = ""

        issues = validate_product_row(row, today=date(2026, 11, 12))

        self.assertTrue(any(issue.field == "battery" for issue in issues))

    def test_invalid_id_price_source_and_date_are_rejected(self):
        row = complete_product("laptop", "WRONG")
        row["estimated_price_vnd"] = "0"
        row["spec_source_url"] = "http://example.com/product"
        row["spec_verified_at"] = "12/11/2026"

        issues = validate_product_row(row, today=date(2026, 11, 12))
        fields = {issue.field for issue in issues}

        self.assertTrue(
            {"id", "estimated_price_vnd", "spec_source_url", "spec_verified_at"}
            <= fields
        )

    def test_untrusted_https_domains_are_rejected(self):
        row = complete_product("tablet", "TAB103")
        row["spec_source_url"] = "https://unknown.example/spec"
        row["price_source_url"] = "https://unknown.example/price"

        issues = validate_product_row(row, today=date(2026, 11, 12))
        fields = {issue.field for issue in issues}

        self.assertTrue({"spec_source_url", "price_source_url"} <= fields)

    def test_official_subdomain_and_trusted_retailer_are_accepted(self):
        row = complete_product("smartphone", "PHN102")
        row["spec_source_url"] = "https://support.apple.com/vi-vn/spec"
        row["price_source_url"] = "https://fptshop.com.vn/dien-thoai/test"

        issues = validate_product_row(row, today=date(2026, 11, 12))

        self.assertEqual(issues, [])

    def test_redmagic_official_domain_is_accepted(self):
        row = complete_product("tablet", "TAB106")
        row["spec_source_name"] = "REDMAGIC Global"
        row["spec_source_url"] = (
            "https://global.redmagic.gg/products/redmagic-astra-2-gaming-tablet"
        )

        issues = validate_product_row(row, today=date(2026, 11, 12))

        self.assertEqual(issues, [])

    def test_stale_price_is_rejected(self):
        row = complete_product("laptop", "LAP102")
        row["price_checked_at"] = "2026-10-01"

        issues = validate_product_row(row, today=date(2026, 11, 12))

        self.assertTrue(
            any(issue.field == "price_checked_at" and "quá 30 ngày" in issue.message for issue in issues)
        )

    def test_invalid_or_stale_availability_is_rejected(self):
        invalid_status = complete_product("laptop", "LAP104")
        invalid_status["availability_status"] = "available"
        stale_status = complete_product("laptop", "LAP105")
        stale_status["availability_checked_at"] = "2026-11-01"

        invalid_issues = validate_product_row(
            invalid_status,
            today=date(2026, 11, 12),
        )
        stale_issues = validate_product_row(
            stale_status,
            today=date(2026, 11, 12),
        )

        self.assertTrue(
            any(issue.field == "availability_status" for issue in invalid_issues)
        )
        self.assertTrue(
            any(
                issue.field == "availability_checked_at" and "quá 7 ngày" in issue.message
                for issue in stale_issues
            )
        )

    def test_only_in_stock_product_is_indexable(self):
        row = complete_product("tablet", "TAB105")
        self.assertTrue(is_product_indexable(row))

        for unavailable_status in ("out_of_stock", "preorder", "discontinued"):
            with self.subTest(status=unavailable_status):
                row["availability_status"] = unavailable_status
                self.assertFalse(is_product_indexable(row))

    def test_duplicate_ids_are_rejected(self):
        rows = [
            complete_product("smartphone", "PHN101"),
            complete_product("smartphone", "PHN101"),
        ]

        report = validate_product_rows(rows, today=date(2026, 11, 12))

        self.assertFalse(report.passed)
        self.assertEqual(report.invalid_rows, 1)
        self.assertTrue(any("trùng" in issue.message for issue in report.issues))

    def test_current_legacy_dataset_is_audited_instead_of_silently_passing(self):
        data_file = PROJECT_DIR / "data" / "datasets all.csv"
        with data_file.open(encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file))

        report = validate_product_rows(rows, today=date(2026, 11, 12))

        self.assertEqual(report.total_rows, 50)
        self.assertFalse(report.passed)
        self.assertTrue(any(issue.field == "spec_source_url" for issue in report.issues))


class PrepareDataTests(unittest.TestCase):
    def test_price_and_category_are_normalized(self):
        row = complete_product("Laptop", "LAP103")
        row["estimated_price_vnd"] = "24.990.000 đ"

        normalized = normalize_product_row(row)

        self.assertEqual(normalized["category"], "laptop")
        self.assertEqual(normalized["estimated_price_vnd"], "24990000")
        self.assertEqual(normalized["price_display_vnd"], "24,990,000")

    def test_rag_document_is_generated_from_canonical_fields(self):
        row = complete_product("tablet", "TAB104")
        row.update(
            {
                "brand": "Samsung",
                "model": "Galaxy Tab Test",
                "processor": "Exynos Test",
                "ram": "8GB",
                "storage": "128GB",
                "camera": "13MP sau, 12MP trước",
            }
        )

        document = build_rag_document_vi(row)

        for expected in (
            "Samsung Galaxy Tab Test",
            "Bộ xử lý: Exynos Test",
            "RAM: 8GB",
            "Lưu trữ: 128GB",
            "Camera: 13MP sau, 12MP trước",
        ):
            self.assertIn(expected, document)

    def test_invalid_batch_is_blocked_before_output(self):
        row = complete_product("smartphone", "PHN103")
        row["spec_source_url"] = "https://untrusted.example/spec"

        with self.assertRaisesRegex(ValueError, "spec_source_url"):
            prepare_rows([row])

    def test_cli_help_supports_vietnamese_when_parent_encoding_is_cp1252(self):
        environment = os.environ.copy()
        environment["PYTHONIOENCODING"] = "cp1252"

        expected_text = {
            "source.database": "Quản lý",
            "source.prepare_data": "Chuẩn hóa",
            "source.validate_data": "Kiểm tra",
        }
        for module_name, expected in expected_text.items():
            with self.subTest(module=module_name):
                result = subprocess.run(
                    [sys.executable, "-m", module_name, "--help"],
                    cwd=PROJECT_DIR,
                    env=environment,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
                self.assertIn(expected, result.stdout.decode("utf-8"))


class BuildIndexDataGateTests(unittest.TestCase):
    def test_weight_parser_normalizes_grams_and_kilograms(self):
        self.assertAlmostEqual(parse_weight_kg("282 g"), 0.282)
        self.assertAlmostEqual(parse_weight_kg("1.50 kg"), 1.5)

    def test_loader_indexes_only_in_stock_canonical_rows(self):
        current_date = date.today().isoformat()
        stocked = complete_product("tablet", "TAB201")
        stocked["spec_verified_at"] = current_date
        stocked["price_checked_at"] = current_date
        stocked["availability_checked_at"] = current_date
        unavailable = complete_product("tablet", "TAB202")
        unavailable["spec_verified_at"] = current_date
        unavailable["price_checked_at"] = current_date
        unavailable["availability_checked_at"] = current_date
        unavailable["availability_status"] = "out_of_stock"
        unavailable["brand"] = "Other Brand"
        unavailable["model"] = "Other Model"
        unavailable["price_source_product_id"] = "TEST-SKU-002"

        with tempfile.TemporaryDirectory() as temporary_dir:
            database_path = Path(temporary_dir) / "products.db"
            import_product_rows([stocked, unavailable], database_path)
            documents = load_database_documents(database_path)

        self.assertEqual(
            [document.metadata["id"] for document in documents],
            ["TAB201"],
        )
        self.assertEqual(documents[0].metadata["availability_status"], "in_stock")

    def test_loader_blocks_invalid_database_rows(self):
        current_date = date.today().isoformat()
        invalid = complete_product("smartphone", "PHN201")
        invalid["spec_verified_at"] = current_date
        invalid["price_checked_at"] = current_date
        invalid["availability_checked_at"] = current_date
        invalid["spec_source_url"] = "https://untrusted.example/spec"

        with self.assertRaisesRegex(ValueError, "không được build index"):
            rows_to_documents([invalid], "test#products")


if __name__ == "__main__":
    unittest.main(verbosity=2)
