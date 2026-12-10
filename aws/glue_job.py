"""AWS Glue entry point for review cleaning."""
import argparse
from pyspark.sql import SparkSession

from recsys.spark_etl import clean_spark


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    parser.add_argument("--timestamp-unit", required=True, choices=["s", "ms", "us"])
    args, _ = parser.parse_known_args()
    spark = SparkSession.builder.getOrCreate()
    clean, report = clean_spark(spark.read.text(args.input), args.timestamp_unit)
    clean.write.mode("errorifexists").parquet(args.output)
    spark.createDataFrame([report]).write.mode("errorifexists").json(args.report)


if __name__ == "__main__":
    main()
