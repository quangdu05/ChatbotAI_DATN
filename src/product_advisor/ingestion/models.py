"""Kiểu dữ liệu chuẩn cho sản phẩm và biến thể từ nhà bán lẻ."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetailVariant:
    sku: str
    name: str
    url: str
    attributes: tuple[tuple[str, str], ...]
    in_stock: bool
    sale_price_vnd: int = 0


@dataclass(frozen=True)
class RetailProduct:
    name: str
    brand: str
    category: str
    sku: str
    list_price_vnd: int
    sale_price_vnd: int
    canonical_url: str
    variants: tuple[RetailVariant, ...]
    retailer_key: str = ""
    retailer_name: str = ""
