"""CellphoneS collector using public Product JSON-LD."""

from functools import partial

from product_advisor.ingestion.generic_shop import extract_json_ld_product, fetch_json_ld_product
from product_advisor.ingestion.retailers import RetailerAdapter


DOMAINS = ("cellphones.com.vn",)
extract_cellphones_product = partial(
    extract_json_ld_product,
    retailer_key="cellphones",
    retailer_name="CellphoneS",
    domains=DOMAINS,
)
fetch_cellphones_product = partial(
    fetch_json_ld_product,
    retailer_key="cellphones",
    retailer_name="CellphoneS",
    domains=DOMAINS,
)
ADAPTER = RetailerAdapter(
    key="cellphones",
    name="CellphoneS",
    domains=DOMAINS,
    sitemap_urls=("https://cellphones.com.vn/sitemap/sitemap_index.xml?v=google",),
    delay_seconds=2.0,
    fetch_product=fetch_cellphones_product,
)
