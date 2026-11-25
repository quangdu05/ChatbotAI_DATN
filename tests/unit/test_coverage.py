import unittest

from product_advisor.ingestion.coverage import coverage_counts


class CoverageTests(unittest.TestCase):
    def test_counts_only_in_stock_rows_in_expected_band(self):
        rows = [
            {"category": "smartphone", "estimated_price_vnd": "4990000", "availability_status": "in_stock"},
            {"category": "smartphone", "estimated_price_vnd": "5000000", "availability_status": "in_stock"},
            {"category": "smartphone", "estimated_price_vnd": "3000000", "availability_status": "out_of_stock"},
        ]
        self.assertEqual(coverage_counts(rows)["smartphone"], [1, 1, 0, 0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
