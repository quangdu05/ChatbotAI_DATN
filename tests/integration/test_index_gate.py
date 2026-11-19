"""Integration tests giữa quality gate, PostgreSQL và index loader."""

import unittest
from datetime import date

from product_advisor.db.repository import import_product_rows
from product_advisor.rag.index import load_database_documents
from tests.support.postgres import temporary_postgres_schema
from tests.unit.test_catalog import complete_product


class BuildIndexDatabaseGateTests(unittest.TestCase):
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

        with temporary_postgres_schema() as database_url:
            import_product_rows([stocked, unavailable], database_url)
            documents = load_database_documents(database_url)

        self.assertEqual([item.metadata["id"] for item in documents], ["TAB201"])
        self.assertEqual(documents[0].metadata["availability_status"], "in_stock")
