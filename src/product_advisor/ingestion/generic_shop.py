"""Conservative JSON-LD product parser shared by retailer adapters."""

from __future__ import annotations

import json
import re
from urllib.parse import urlparse, urlsplit, urlunsplit

import requests
from bs4 import BeautifulSoup

from product_advisor.ingestion.models import RetailProduct, RetailVariant


USER_AGENT = "ProductAdvisor-DATN/1.0 (educational catalog collector)"


def domain_allowed(url: str, domains: tuple[str, ...]) -> bool:
    hostname = (urlparse(url).hostname or "").casefold()
    return any(hostname == item or hostname.endswith(f".{item}") for item in domains)


def _walk_json(value):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_json(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_json(child)


def _product_json_ld(html: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            payload = json.loads(script.get_text(strip=True))
        except (json.JSONDecodeError, TypeError):
            continue
        for item in _walk_json(payload):
            item_type = item.get("@type")
            types = item_type if isinstance(item_type, list) else [item_type]
            if "Product" in types and item.get("name"):
                return item
    raise ValueError("Không tìm thấy Product JSON-LD có cấu trúc trong trang.")


def _integer_price(value) -> int:
    if isinstance(value, (int, float)):
        return int(value)
    digits = re.sub(r"[^\d]", "", str(value or ""))
    return int(digits) if digits else 0


def _category(page_url: str, value: str = "") -> str:
    text = f"{urlparse(page_url).path} {value}".casefold()
    if any(token in text for token in ("laptop", "may-tinh-xach-tay", "máy tính xách tay")):
        return "laptop"
    if any(token in text for token in ("tablet", "may-tinh-bang", "máy tính bảng")):
        return "tablet"
    if any(token in text for token in ("dien-thoai", "điện thoại", "smartphone", "mobile", "/dtdd", "iphone-", "galaxy-s", "galaxy-a", "galaxy-z")):
        return "smartphone"
    raise ValueError("Không xác định được category laptop/smartphone/tablet.")


def normalize_brand(value: object, product_name: str) -> str:
    """Return a plain brand name from common JSON-LD shapes."""
    if isinstance(value, dict):
        value = value.get("name") or ""
    if isinstance(value, list):
        value = next(
            (normalize_brand(item, product_name) for item in value if item),
            "",
        )
    text = str(value or "").strip()
    list_string = re.fullmatch(r"\[\s*['\"](.+?)['\"]\s*\]", text)
    if list_string:
        text = list_string.group(1).strip()
    if text:
        canonical_names = {
            "acer": "Acer", "apple": "Apple", "asus": "ASUS", "benco": "Benco",
            "colorful": "Colorful", "dell": "Dell", "gigabyte": "Gigabyte",
            "honor": "HONOR", "hp": "HP", "huawei": "Huawei", "lenovo": "Lenovo",
            "motorola": "Motorola", "moto": "Motorola", "msi": "MSI",
            "nubia": "Nubia", "oneplus": "OnePlus", "oppo": "OPPO",
            "realme": "realme", "samsung": "Samsung", "tecno": "Tecno",
            "thunderobot": "Thunderobot", "vivo": "vivo", "xiaomi": "Xiaomi",
        }
        return canonical_names.get(text.casefold(), text)
    folded = product_name.casefold()
    brands = (
        "Apple", "Samsung", "Xiaomi", "OPPO", "vivo", "realme", "HONOR",
        "ASUS", "Acer", "Dell", "HP", "Lenovo", "MSI", "Huawei", "Nubia",
        "OnePlus", "Google", "Microsoft",
    )
    return next((item for item in brands if item.casefold() in folded), "")


def _reject_accessory(product_name: str, category: str) -> None:
    text = f"{product_name} {category}".casefold()
    accessory_tokens = (
        "ốp lưng", "op lung", "bao da", "cường lực", "cuong luc",
        "dán màn", "dan man", "kính bảo vệ", "sạc dự phòng", "cáp sạc",
        "tai nghe", "adapter", "phụ kiện", "dây đeo", "- cũ", "máy cũ",
        "cũ xước", "cũ trầy", "trầy xước", "đã kích hoạt",
    )
    if any(token in text for token in accessory_tokens):
        raise ValueError("Trang là phụ kiện, không phải thiết bị thuộc catalog.")


def extract_json_ld_product(
    html: str,
    page_url: str,
    *,
    retailer_key: str,
    retailer_name: str,
    domains: tuple[str, ...],
) -> RetailProduct:
    if not domain_allowed(page_url, domains):
        raise ValueError("URL nhà bán lẻ không thuộc domain được duyệt.")
    product = _product_json_ld(html)
    offers = product.get("offers") or {}
    if isinstance(offers, list):
        offers = next((item for item in offers if isinstance(item, dict)), {})
    brand = product.get("brand") or ""
    sku = str(product.get("sku") or product.get("mpn") or offers.get("sku") or "").strip()
    price = _integer_price(offers.get("price") or offers.get("lowPrice"))
    high_price = _integer_price(offers.get("highPrice")) or price
    availability = str(offers.get("availability") or "").casefold()
    in_stock = not any(token in availability for token in ("outofstock", "soldout", "discontinued"))
    raw_url = str(product.get("url") or page_url).strip()
    parsed_url = urlsplit(raw_url)
    canonical_url = urlunsplit((parsed_url.scheme, parsed_url.netloc, parsed_url.path, "", ""))
    product_name = str(product.get("name") or "").strip()
    product_category = str(product.get("category") or "")
    _reject_accessory(product_name, product_category)
    variant = RetailVariant(
        sku=sku,
        name=product_name,
        url=canonical_url,
        attributes=(),
        in_stock=in_stock,
        sale_price_vnd=price,
    )
    return RetailProduct(
        name=variant.name,
        brand=normalize_brand(brand, product_name),
        category=_category(page_url, product_category),
        sku=sku,
        list_price_vnd=high_price,
        sale_price_vnd=price,
        canonical_url=canonical_url,
        variants=(variant,),
        retailer_key=retailer_key,
        retailer_name=retailer_name,
    )


def fetch_json_ld_product(
    url: str,
    timeout: int = 10,
    *,
    retailer_key: str,
    retailer_name: str,
    domains: tuple[str, ...],
) -> RetailProduct:
    if not domain_allowed(url, domains):
        raise ValueError("URL nhà bán lẻ không thuộc domain được duyệt.")
    response = requests.get(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    response.raise_for_status()
    return extract_json_ld_product(
        response.content.decode("utf-8", errors="replace"),
        url,
        retailer_key=retailer_key,
        retailer_name=retailer_name,
        domains=domains,
    )
