"""Create a reproducible bounded sample from the public Amazon Reviews files."""
import argparse
import gzip
import json
import random
import subprocess
from collections import Counter
from pathlib import Path

import pandas as pd

BASE = "https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw"
REVIEWS = BASE + "/review_categories/Electronics.jsonl.gz"
PRODUCTS = BASE + "/meta_categories/meta_Electronics.jsonl.gz"


def read_prefix(url: str, limit: int):
    """Read at most limit records from a compressed source using curl."""
    process = subprocess.Popen(["curl", "-fsSL", "--connect-timeout", "20", "--max-time", "300", url], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    count = 0
    try:
        with gzip.GzipFile(fileobj=process.stdout) as source:
            for line in source:
                try:
                    value = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                count += 1
                if isinstance(value, dict):
                    yield value
                if count >= limit:
                    break
        if count == 0:
            raise RuntimeError("The source returned no records")
    finally:
        process.stdout.close()
        if process.poll() is None:
            process.terminate()
        process.wait()


def sample(output: Path, review_limit: int, metadata_limit: int, max_users: int, seed: int, top_items: int = 1000):
    if min(review_limit, metadata_limit, max_users, top_items) < 1:
        raise ValueError("Sample limits must be positive")
    reviews = []
    for record in read_prefix(REVIEWS, review_limit):
        if all(key in record for key in ("user_id", "parent_asin", "rating", "timestamp")):
            reviews.append({key: record[key] for key in ("user_id", "parent_asin", "rating", "timestamp")})
    item_counts = Counter(r["parent_asin"] for r in reviews if isinstance(r["parent_asin"], str))
    popular_items = {item for item, _ in item_counts.most_common(top_items)}
    reviews = [r for r in reviews if isinstance(r["parent_asin"], str) and r["parent_asin"] in popular_items]
    positive_pairs = {(r["user_id"], r["parent_asin"]) for r in reviews
                      if isinstance(r["user_id"], str) and isinstance(r["rating"], (int, float))
                      and r["rating"] >= 4}
    counts = Counter(user for user, _ in positive_pairs)
    candidates = sorted(user for user, count in counts.items() if count >= 3)
    if not candidates:
        raise RuntimeError("No users with three positive reviews in the selected prefix")
    users = set(random.Random(seed).sample(candidates, min(max_users, len(candidates))))
    reviews = [r for r in reviews if r["user_id"] in users and isinstance(r["timestamp"], (int, float))]
    items = {r["parent_asin"] for r in reviews if isinstance(r["parent_asin"], str)}
    products = {}
    scanned = 0
    for record in read_prefix(PRODUCTS, metadata_limit):
        scanned += 1
        item = record.get("parent_asin")
        if item in items:
            products[item] = {key: record[key] for key in ("parent_asin", "title", "categories", "main_category") if key in record}
        if len(products) == len(items):
            break
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in [("reviews.jsonl", reviews), ("products.jsonl", list(products.values()))]:
        (output / name).write_text("".join(json.dumps(row) + chr(10) for row in rows), encoding="utf-8")
    timestamps = pd.Series([r["timestamp"] for r in reviews]).sort_values().reset_index(drop=True)
    validation = int(timestamps.iloc[int(len(timestamps) * 0.7)])
    test = int(timestamps.iloc[int(len(timestamps) * 0.85)])
    if validation >= test:
        raise ValueError("Sample has insufficient timestamp diversity")
    dates = [pd.to_datetime(x, unit="ms", utc=True).isoformat() for x in (validation, test)]
    manifest = {"review_source": REVIEWS, "metadata_source": PRODUCTS, "review_limit": review_limit,
                "metadata_limit": metadata_limit, "metadata_scanned": scanned, "max_users": max_users, "top_items": top_items,
                "seed": seed, "selection": "users with at least three positive items among the most reviewed items in the source prefix",
                "review_rows": len(reviews), "users": len(users), "items": len(items),
                "matched_metadata": len(products), "timestamp_unit": "ms",
                "validation_start": dates[0], "test_start": dates[1]}
    (output / "sample.json").write_text(json.dumps(manifest, indent=2) + chr(10), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--review-limit", type=int, default=100000)
    parser.add_argument("--top-items", type=int, default=1000)
    parser.add_argument("--metadata-limit", type=int, default=200000)
    parser.add_argument("--max-users", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(sample(args.output, args.review_limit, args.metadata_limit, args.max_users, args.seed, args.top_items), indent=2))


if __name__ == "__main__":
    main()
