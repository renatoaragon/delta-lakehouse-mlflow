"""Bronze layer.

Land raw events into an append-only Delta table, untouched except for ingest
metadata. Bronze is the audit floor of the lakehouse: whatever the sources sent,
it is preserved here exactly, so any later mistake in silver or gold can be
recomputed from the raw truth.
"""
from __future__ import annotations

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StringType, StructField, StructType

# The raw event contract, declared explicitly. An explicit schema makes a
# malformed or drifting source fail loudly instead of being inferred differently
# from one run to the next.
EVENT_SCHEMA = StructType(
    [
        StructField("event_id", StringType(), False),
        StructField("user_id", StringType(), False),
        StructField("event_type", StringType(), False),
        StructField("event_time", StringType(), False),
        StructField("plan", StringType(), True),
        StructField("feature", StringType(), True),
        StructField("country", StringType(), True),
    ]
)


def read_raw(spark: SparkSession, raw_path: str) -> DataFrame:
    """Read raw JSONL events with the declared schema, no inference."""
    return spark.read.schema(EVENT_SCHEMA).json(raw_path)


def add_ingest_metadata(df: DataFrame) -> DataFrame:
    """Stamp each row with when and from where it was ingested. Pure transform."""
    return df.withColumn("_ingested_at", F.current_timestamp()).withColumn(
        "_source_file", F.input_file_name()
    )


def write_bronze(df: DataFrame, bronze_path: str) -> None:
    """Append into the bronze Delta table. Bronze is never updated in place."""
    df.write.format("delta").mode("append").save(bronze_path)


def ingest(spark: SparkSession, raw_path: str, bronze_path: str) -> int:
    """Read raw events, stamp ingest metadata, append to bronze.

    Returns the total row count of the bronze table after the append.
    """
    stamped = add_ingest_metadata(read_raw(spark, raw_path))
    write_bronze(stamped, bronze_path)
    return spark.read.format("delta").load(bronze_path).count()


if __name__ == "__main__":
    import argparse

    from lakehouse.spark import get_spark

    p = argparse.ArgumentParser(description="Ingest raw events into the bronze Delta table.")
    p.add_argument("--raw", default="lakehouse_data/raw")
    p.add_argument("--bronze", default="lakehouse_data/bronze/events")
    a = p.parse_args()

    spark = get_spark("bronze-ingest")
    total = ingest(spark, a.raw, a.bronze)
    print(f"bronze rows: {total}")
    spark.stop()
