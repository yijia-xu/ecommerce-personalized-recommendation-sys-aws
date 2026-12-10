import json
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("pyspark")

from pyspark.sql import SparkSession, functions as F
from recsys.preprocess import clean_reviews
from recsys.spark_etl import clean_spark


def test_spark_matches_local(tmp_path):
    spark = (SparkSession.builder.master("local[2]").appName("review-parity")
             .config("spark.ui.enabled", "false").config("spark.pyspark.python", sys.executable).getOrCreate())
    try:
        source = Path(__file__).resolve().parents[1] / "src" / "recsys"
        package = tmp_path / "recsys.zip"
        with zipfile.ZipFile(package, "w") as archive:
            for module in source.glob("*.py"):
                archive.write(module, "recsys/" + module.name)
        spark.sparkContext.addPyFile(str(package))
        path = tmp_path / "reviews.jsonl"
        record = {"user_id": "U", "parent_asin": "P", "rating": 5, "timestamp": 1690000000000}
        lines = [record, record, {**record, "user_id": ""}, {**record, "rating": 9},
                 {**record, "timestamp": "bad"}, {**record, "user_id": 123},
                 {**record, "rating": "5"}, {**record, "timestamp": "1690000000000"},
                 {**record, "timestamp": True}]
        path.write_text(chr(10).join(map(json.dumps, lines)) + chr(10) + "invalid json" + chr(10))
        local, expected = clean_reviews(path, "ms")
        actual, report = clean_spark(spark.read.text(str(path)), "ms")
        assert report == expected
        rows = actual.select("user_id", "parent_asin", "rating", F.unix_micros("timestamp").alias("micros")).collect()
        assert {(r.user_id, r.parent_asin, r.rating, r.micros) for r in rows} == {
            (r.user_id, r.parent_asin, r.rating, pd.Timestamp(r.timestamp).value // 1000)
            for r in local.itertuples()
        }
    finally:
        spark.stop()
