"""Load product categories from Amazon metadata."""
from pathlib import Path

from .ingest import read_records


def load_products(path: str | Path) -> dict[str, str]:
    products = {}
    for record in read_records(path):
        if not record:
            continue
        item = record.get("parent_asin")
        categories = record.get("categories")
        category = next((x for x in reversed(categories) if isinstance(x, str) and x.strip()), None) if isinstance(categories, list) else None
        category = category or record.get("main_category")
        if isinstance(item, str) and item.strip() and isinstance(category, str) and category.strip():
            products[item.strip()] = category.strip()
    return products
