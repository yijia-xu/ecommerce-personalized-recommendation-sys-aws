"""Validate review records and persist clean data."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .ingest import read_records, valid_review_fields

COLUMNS = ["user_id", "parent_asin", "rating", "timestamp"]


def clean_reviews(path: str | Path, timestamp_unit: str) -> tuple[pd.DataFrame, dict]:
    if timestamp_unit not in {"s", "ms", "us", "ns"}:
        raise ValueError("timestamp_unit must be s, ms, us or ns")
    report = dict(input_lines=0, rejected=0, duplicates=0, output_rows=0)
    rows = []
    seen = set()
    for record in read_records(path):
        report["input_lines"] += 1
        if not valid_review_fields(record):
            report["rejected"] += 1
            continue
        user, item = record["user_id"], record["parent_asin"]
        rating, timestamp = record["rating"], record["timestamp"]
        try:
            time = pd.to_datetime(timestamp, unit=timestamp_unit, utc=True).as_unit("ns")
            if pd.isna(time):
                raise ValueError("Invalid timestamp")
        except (ValueError, OverflowError, TypeError):
            report["rejected"] += 1
            continue
        row = (user.strip(), item.strip(), float(rating), time)
        if row in seen:
            report["duplicates"] += 1
            continue
        seen.add(row)
        rows.append(row)
    frame = pd.DataFrame(rows, columns=COLUMNS)
    frame = frame.astype({"user_id": "object", "parent_asin": "object", "rating": "float64"})
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    report["output_rows"] = len(frame)
    return frame, report


def write_clean_data(frame: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean Amazon review JSONL into Parquet.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--timestamp-unit", choices=["s", "ms", "us", "ns"], required=True)
    args = parser.parse_args()
    frame, report = clean_reviews(args.input, args.timestamp_unit)
    write_clean_data(frame, args.output)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
