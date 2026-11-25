"""Thế Giới Di Động collector using public Product JSON-LD."""

from functools import partial

from product_advisor.ingestion.generic_shop import extract_json_ld_product, fetch_json_ld_product
from product_advisor.ingestion.retailers import RetailerAdapter


DOMAINS = ("thegioididong.com",)
extract_tgdd_product = partial(
    extract_json_ld_product,
    retailer_key="tgdd",
    retailer_name="Thế Giới Di Động",
    domains=DOMAINS,
)
fetch_tgdd_product = partial(
    fetch_json_ld_product,
    retailer_key="tgdd",
    retailer_name="Thế Giới Di Động",
    domains=DOMAINS,
)
ADAPTER = RetailerAdapter(
    key="tgdd",
    name="Thế Giới Di Động",
    domains=DOMAINS,
    sitemap_urls=("https://www.thegioididong.com/newsitemap/sitemap-product",),
    delay_seconds=5.0,
    fetch_product=fetch_tgdd_product,
)
