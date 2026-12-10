"""Read line-delimited JSON without losing malformed record counts."""
import gzip
import json
from pathlib import Path
from typing import Iterator


def read_records(path: str | Path) -> Iterator[dict | None]:
    """Yield objects or None for malformed lines. Support gzip source files."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        for line in source:
            try:
                record = json.loads(line)
            except (ValueError, UnicodeError):
                record = None
            yield record if isinstance(record, dict) else None


def valid_review_fields(record: dict | None) -> bool:
    """Check JSON types before Spark or pandas can coerce them."""
    import math
    if not isinstance(record, dict):
        return False
    user, item = record.get("user_id"), record.get("parent_asin")
    rating, timestamp = record.get("rating"), record.get("timestamp")
    if not all(isinstance(x, str) and x.strip() for x in (user, item)):
        return False
    if type(rating) not in (int, float) or type(timestamp) not in (int, float):
        return False
    try:
        return math.isfinite(rating) and 1 <= rating <= 5 and math.isfinite(timestamp) and int(timestamp) == timestamp
    except (OverflowError, ValueError):
        return False


def valid_review_json(line: str) -> bool:
    try:
        return valid_review_fields(json.loads(line))
    except (ValueError, TypeError):
        return False
