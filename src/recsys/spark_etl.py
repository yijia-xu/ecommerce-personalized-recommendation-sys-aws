"""Spark transformations shared by local parity checks and the Glue job."""
from pyspark.sql import DataFrame, functions as F, types as T

from .ingest import valid_review_json


def clean_spark(raw: DataFrame, timestamp_unit: str) -> tuple[DataFrame, dict]:
    if timestamp_unit not in {"s", "ms", "us"}:
        raise ValueError("Spark processing supports s, ms and us timestamp units")
    schema = T.StructType([
        T.StructField("user_id", T.StringType()),
        T.StructField("parent_asin", T.StringType()),
        T.StructField("rating", T.DoubleType()),
        T.StructField("timestamp", T.DecimalType(24, 3)),
    ])
    raw.sparkSession.conf.set("spark.sql.session.timeZone", "UTC")
    # Spark can coerce JSON numbers into strings. Validate source types first.
    valid_json = F.udf(valid_review_json, T.BooleanType())
    typed = raw.filter(valid_json(F.col("value")))
    parsed = typed.select(F.from_json("value", schema).alias("r")).select("r.*")
    valid = parsed.filter(
        F.col("user_id").isNotNull() & (F.length(F.trim("user_id")) > 0)
        & F.col("parent_asin").isNotNull() & (F.length(F.trim("parent_asin")) > 0)
        & F.col("rating").between(1, 5) & F.col("timestamp").isNotNull()
    )
    factor = {"s": 1000000, "ms": 1000, "us": 1}[timestamp_unit]
    micros = (F.col("timestamp") * F.lit(factor)).cast("long")
    valid = valid.filter(micros.between(-9223372036854775, 9223372036854775))
    normalized = valid.select(F.trim("user_id").alias("user_id"),
                              F.trim("parent_asin").alias("parent_asin"),
                              F.col("rating"),
                              F.timestamp_micros(micros).alias("timestamp"))
    total = raw.count()
    valid_count = normalized.count()
    clean = normalized.dropDuplicates()
    output = clean.count()
    return clean, {"input_lines": total, "rejected": total - valid_count,
                   "duplicates": valid_count - output, "output_rows": output}
