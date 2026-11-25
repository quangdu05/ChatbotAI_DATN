"""Tests for candidate selection without network access."""

import unittest

from product_advisor.ingestion.discovery import collect_category_candidates
from product_advisor.ingestion.models import RetailProduct


def product(name: str, price: int = 10_000_000) -> RetailProduct:
    return RetailProduct(
        name=name,
        brand="Samsung",
        category="tablet",
        sku=name,
        list_price_vnd=price + 1_000_000,
        sale_price_vnd=price,
        canonical_url=f"https://fptshop.com.vn/may-tinh-bang/{name}",
        variants=(),
    )


class CandidateCollectorTests(unittest.TestCase):
    def test_emits_live_events_for_each_attempt(self):
        events = []
        products = {"url-1": product("Tab A")}

        collect_category_candidates(
            "tablet",
            ["url-1"],
            1,
            fetcher=products.__getitem__,
            delay_seconds=0,
            event_callback=lambda event, payload: events.append(event),
        )

        self.assertEqual(events, ["fetching", "accepted"])

    def test_attempt_limit_bounds_large_invalid_sitemap(self):
        calls = []

        def failing_fetcher(url):
            calls.append(url)
            raise ValueError("invalid")

        candidates, failures = collect_category_candidates(
            "tablet",
            [f"url-{index}" for index in range(1000)],
            30,
            fetcher=failing_fetcher,
            delay_seconds=0,
            max_attempts=12,
        )

        self.assertEqual(candidates, [])
        self.assertEqual(len(failures), 12)
        self.assertEqual(len(calls), 12)

    def test_deduplicates_same_model_and_stops_at_target(self):
        products = {
            "url-1": product("Tab A"),
            "url-2": product("Tab A"),
            "url-3": product("Tab B"),
            "url-4": product("Tab C"),
        }

        candidates, failures = collect_category_candidates(
            "tablet",
            list(products),
            2,
            fetcher=products.__getitem__,
            delay_seconds=0,
            progress_callback=None,
        )

        self.assertEqual([item["name"] for item in candidates], ["Tab A", "Tab B"])
        self.assertEqual(failures, [])

    def test_zero_price_and_wrong_category_are_recorded_as_failures(self):
        zero_price = product("Tab Zero", price=0)
        wrong_category = RetailProduct(
            name="Phone",
            brand="Samsung",
            category="smartphone",
            sku="phone",
            list_price_vnd=10,
            sale_price_vnd=10,
            canonical_url="https://fptshop.com.vn/dien-thoai/phone",
            variants=(),
        )
        products = {"zero": zero_price, "wrong": wrong_category}

        candidates, failures = collect_category_candidates(
            "tablet",
            list(products),
            2,
            fetcher=products.__getitem__,
            delay_seconds=0,
            progress_callback=None,
        )

        self.assertEqual(candidates, [])
        self.assertEqual(len(failures), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
