"""Generate a small synthetic dataset for local demonstrations."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def make_demo(directory: str | Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    products = [{"parent_asin": f"P{i:03}", "title": f"Demo product {i}",
                 "categories": ["Electronics", ["Audio", "Input", "Display"][i % 3]]}
                for i in range(12)]
    reviews = []
    dates = ["2020-01-02", "2020-01-05", "2020-01-10", "2020-01-15",
             "2020-02-10", "2020-03-10"]
    for user in range(8):
        for step, date in enumerate(dates):
            timestamp = int(datetime.fromisoformat(date).replace(tzinfo=timezone.utc).timestamp() * 1000)
            reviews.append({"user_id": f"U{user:03}", "parent_asin": f"P{(user + step * 2) % 12:03}",
                            "rating": 4 if step == 1 else 5, "timestamp": timestamp})
    for name, records in [("products.jsonl", products), ("reviews.jsonl", reviews)]:
        (directory / name).write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    make_demo(parser.parse_args().output)


if __name__ == "__main__":
    main()
