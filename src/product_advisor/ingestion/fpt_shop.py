"""Read structured product facts from approved retailer product pages.

Collector chỉ tạo dữ liệu thô. Nó không đoán thông số, không tạo nội dung tư
vấn và không được dùng để bỏ qua canonical validator.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from product_advisor.ingestion.models import RetailProduct, RetailVariant
from product_advisor.ingestion.retailers import RetailerAdapter


ALLOWED_RETAILER_DOMAINS = frozenset({"fptshop.com.vn"})
USER_AGENT = "DATN-RAG-DataCollector/1.0 (educational project)"
HTTP_SESSION = requests.Session()
HTTP_SESSION.headers.update({"User-Agent": USER_AGENT})


def _domain_allowed(url: str) -> bool:
    hostname = (urlparse(url).hostname or "").casefold()
    return any(
        hostname == domain or hostname.endswith(f".{domain}")
        for domain in ALLOWED_RETAILER_DOMAINS
    )


def _walk(value):
    yield value
    if isinstance(value, dict):
        for child in value.values():
            yield from _walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk(child)


def _decode_next_flight_payload(script_text: str):
    prefix = "self.__next_f.push("
    if not script_text.startswith(prefix) or not script_text.endswith(")"):
        return None
    wrapper = json.loads(script_text[len(prefix) : -1])
    if not isinstance(wrapper, list) or len(wrapper) < 2 or not isinstance(wrapper[1], str):
        return None
    encoded_payload = wrapper[1]
    if ":" not in encoded_payload:
        return None
    _, raw_json = encoded_payload.split(":", 1)
    try:
        return json.loads(raw_json)
    except json.JSONDecodeError:
        return None


def _find_product_state(html: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    for script in soup.find_all("script"):
        text = script.get_text()
        if "productDetail" not in text or "productAdvanceInfo" not in text:
            continue
        payload = _decode_next_flight_payload(text)
        if payload is None:
            continue
        for value in _walk(payload):
            if not isinstance(value, dict):
                continue
            detail = value.get("productDetail")
            advance = value.get("productAdvanceInfo")
            if isinstance(detail, dict) and isinstance(advance, dict):
                return value
    raise ValueError("Không tìm thấy product state có cấu trúc trong trang.")


def extract_fpt_product(html: str, page_url: str) -> RetailProduct:
    """Extract only facts explicitly present in FPT's structured page state."""
    if not _domain_allowed(page_url):
        raise ValueError("URL nhà bán lẻ không thuộc domain được duyệt.")

    state = _find_product_state(html)
    detail = state["productDetail"]
    advance = state["productAdvanceInfo"]
    upc = detail.get("upc") or {}
    category_name = ((advance.get("industry") or {}).get("name") or "").strip()
    category_map = {
        "Điện thoại": "smartphone",
        "Máy tính": "laptop",
        "Máy tính xách tay": "laptop",
        "Laptop": "laptop",
        "Máy tính bảng": "tablet",
    }
    category = category_map.get(category_name)
    if not category:
        raise ValueError(f"Category nhà bán lẻ chưa được hỗ trợ: {category_name!r}")

    variants = []
    for variant in (state.get("variants") or {}).get("skuSlugs", []):
        attributes = tuple(
            (
                str(attribute.get("label") or "").strip(),
                str((attribute.get("key") or {}).get("displayValue") or "").strip(),
            )
            for attribute in variant.get("attributes", [])
        )
        variants.append(
            RetailVariant(
                sku=str(variant.get("sku") or "").strip(),
                name=str(variant.get("skuDisplayName") or "").strip(),
                url=urljoin("https://fptshop.com.vn/", str(variant.get("slug") or "")),
                attributes=attributes,
                in_stock=bool(variant.get("inventory")),
            )
        )

    canonical_url = str(((upc.get("seo") or {}).get("canonical")) or page_url).strip()
    return RetailProduct(
        name=str(upc.get("displayName") or upc.get("name") or "").strip(),
        brand=str((advance.get("brand") or {}).get("name") or "").strip(),
        category=category,
        sku=str(advance.get("sku") or "").strip(),
        list_price_vnd=int(advance.get("price") or 0),
        sale_price_vnd=int(advance.get("finalPrice") or 0),
        canonical_url=canonical_url,
        variants=tuple(variants),
        retailer_key="fpt",
        retailer_name="FPT Shop",
    )


def fetch_fpt_product(url: str, timeout: int = 10) -> RetailProduct:
    if not _domain_allowed(url):
        raise ValueError("URL nhà bán lẻ không thuộc domain được duyệt.")
    response = HTTP_SESSION.get(url, timeout=timeout)
    response.raise_for_status()
    return extract_fpt_product(response.text, url)


ADAPTER = RetailerAdapter(
    key="fpt",
    name="FPT Shop",
    domains=("fptshop.com.vn",),
    sitemap_urls=(
        "https://fptshop.com.vn/products/sitemap-may-tinh-xach-tay.xml",
        "https://fptshop.com.vn/products/sitemap-dien-thoai.xml",
        "https://fptshop.com.vn/products/sitemap-may-tinh-bang.xml",
    ),
    delay_seconds=1.0,
    fetch_product=fetch_fpt_product,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Đọc dữ liệu thô từ trang FPT Shop.")
    parser.add_argument("url")
    args = parser.parse_args()
    product = fetch_fpt_product(args.url)
    print(json.dumps(asdict(product), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
