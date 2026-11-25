"""Registry and shared contracts for approved retailer collectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlparse

from product_advisor.ingestion.models import RetailProduct


Fetcher = Callable[[str, int], RetailProduct]


@dataclass(frozen=True)
class RetailerAdapter:
    key: str
    name: str
    domains: tuple[str, ...]
    sitemap_urls: tuple[str, ...]
    delay_seconds: float
    fetch_product: Fetcher


def get_retailer(key: str) -> RetailerAdapter:
    """Load an adapter lazily so optional parsers cannot create import cycles."""
    if key == "fpt":
        from product_advisor.ingestion.fpt_shop import ADAPTER
    elif key == "tgdd":
        from product_advisor.ingestion.thegioididong import ADAPTER
    elif key == "cellphones":
        from product_advisor.ingestion.cellphones import ADAPTER
    else:
        raise ValueError(f"Nhà bán lẻ chưa được hỗ trợ: {key!r}.")
    return ADAPTER


def retailer_keys() -> tuple[str, ...]:
    return ("fpt", "tgdd", "cellphones")


def retailer_for_url(url: str) -> RetailerAdapter:
    hostname = (urlparse(url).hostname or "").casefold()
    for key in retailer_keys():
        adapter = get_retailer(key)
        if any(hostname == domain or hostname.endswith(f".{domain}") for domain in adapter.domains):
            return adapter
    raise ValueError(f"URL không thuộc nhà bán lẻ được hỗ trợ: {url!r}.")
