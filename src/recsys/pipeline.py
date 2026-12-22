"""Run the local batch training and evaluation pipeline."""
import argparse
import json
from pathlib import Path

import pandas as pd

from .artifacts import save_bundle
from .evaluate import evaluate
from .features import split_by_time
from .metadata import load_products
from .popularity import rank_popularity
from .preprocess import clean_reviews, write_clean_data
from .retrieval import retrieve
from .train import TrainConfig, train_model


def positive_targets(frame: pd.DataFrame) -> dict[str, set[str]]:
    return {user: set(group.parent_asin)
            for user, group in frame[frame.rating >= 4].groupby("user_id")}


def run_pipeline(reviews_path, products_path, timestamp_unit, validation_start, test_start,
                 output, config: TrainConfig | None = None, model_version: str = "local-v1") -> dict:
    config = config or TrainConfig()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reviews, quality = clean_reviews(reviews_path, timestamp_unit)
    products = load_products(products_path)
    train, validation, test = split_by_time(reviews, validation_start, test_start)
    if train.empty or validation.empty or test.empty:
        raise ValueError("Train, validation and test partitions must all contain records")
    write_clean_data(reviews, output / "clean.parquet")
    for name, frame in [("train", train), ("validation", validation), ("test", test)]:
        write_clean_data(frame, output / f"{name}.parquet")
    bundle = train_model(train, products, config, model_version, validation_start)
    save_bundle(bundle, output / "bundle.pt")
    catalog = set(bundle.catalog)
    seen = {u: set(items) for u, items in bundle.seen.items()}

    def two_tower(user):
        return retrieve(bundle, user, bundle.histories.get(user, []), seen.get(user, set()))

    def popularity(user):
        return rank_popularity(bundle.popularity, seen.get(user, set()))

    def measure(frame):
        targets = positive_targets(frame)
        result = {
            "popularity": evaluate(popularity, targets, seen, catalog),
            "two_tower": evaluate(two_tower, targets, seen, catalog),
        }
        result["cold_start_users"] = sum(u not in bundle.encoder.users for u in targets)
        result["out_of_catalog_positive_items"] = len(set().union(*targets.values()) - catalog) if targets else 0
        return result

    from dataclasses import asdict
    report = {"model_version": bundle.version, "quality": quality, "config": asdict(config),
              "validation_start": validation_start, "test_start": test_start,
              "evaluation_history": "training snapshot", "validation": measure(validation),
              "test": measure(test)}
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a recommendation bundle.")
    parser.add_argument("--reviews", required=True)
    parser.add_argument("--products", required=True)
    parser.add_argument("--timestamp-unit", choices=["s", "ms", "us", "ns"], required=True)
    parser.add_argument("--validation-start", required=True)
    parser.add_argument("--test-start", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-version", default="local-v1")
    args = parser.parse_args()
    run_pipeline(args.reviews, args.products, args.timestamp_unit, args.validation_start,
                 args.test_start, args.output, model_version=args.model_version)


if __name__ == "__main__":
    main()
