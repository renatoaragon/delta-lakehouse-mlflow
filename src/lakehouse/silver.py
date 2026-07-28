"""Silver layer.

Turn the raw bronze events into a clean, typed, deduplicated table that the rest
of the lakehouse can trust. Three jobs:

- **Type**: parse ``event_time`` from string to a real timestamp.
- **Validate**: keep only well-formed events (known type, non-null keys and time).
- **Deduplicate**: one row per ``event_id``. Bronze is append-only, so ingesting
  the same source twice lands duplicates here; silver collapses them, keeping the
  earliest ingest.

The write is an idempotent Delta ``MERGE`` keyed on ``event_id``: rebuilding
silver from the same bronze never creates duplicates and never double-counts.
"""
from __future__ import annotations

from delta.tables import DeltaTable
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# The silver validity contract: only these event types are allowed through.
VALID_EVENT_TYPES = (
    "signup",
    "login",
    "feature_used",
    "subscription_started",
    "subscription_cancelled",
)

SILVER_COLUMNS = ["event_id", "user_id", "event_type", "event_time", "plan", "feature", "country"]


def clean(bronze: DataFrame) -> DataFrame:
    """Type, validate and deduplicate bronze events. Pure transform.

    Returns one row per ``event_id`` with ``event_time`` as a timestamp, keeping
    only events with a known type and non-null keys.
    """
    # The generator writes ISO-8601 with a 'T' separator; parse it explicitly so
    # a stray format does not silently become a null timestamp.
    typed = bronze.withColumn("event_time", F.to_timestamp("event_time", "yyyy-MM-dd'T'HH:mm:ss"))

    valid = typed.filter(
        F.col("event_id").isNotNull()
        & F.col("user_id").isNotNull()
        & F.col("event_time").isNotNull()
        & F.col("event_type").isin(list(VALID_EVENT_TYPES))
    )

    # One row per event_id. Bronze is append-only, so a re-ingest duplicates the
    # event; keep the earliest ingest as the canonical copy.
    order = F.col("_ingested_at").asc() if "_ingested_at" in bronze.columns else F.col("event_time").asc()
    ranked = valid.withColumn("_rn", F.row_number().over(Window.partitionBy("event_id").orderBy(order)))

    return ranked.filter(F.col("_rn") == 1).select(*SILVER_COLUMNS)


def upsert_silver(spark: SparkSession, clean_df: DataFrame, silver_path: str) -> int:
    """Idempotently merge clean events into the silver Delta table on event_id.

    Creates the table on first run; afterwards inserts only genuinely new events.
    Returns the total row count of silver after the merge.
    """
    if DeltaTable.isDeltaTable(spark, silver_path):
        target = DeltaTable.forPath(spark, silver_path)
        (
            target.alias("t")
            .merge(clean_df.alias("s"), "t.event_id = s.event_id")
            .whenNotMatchedInsertAll()
            .execute()
        )
    else:
        clean_df.write.format("delta").save(silver_path)

    return spark.read.format("delta").load(silver_path).count()


def build_silver(spark: SparkSession, bronze_path: str, silver_path: str) -> int:
    """Read bronze, clean it, and merge into silver. Returns silver row count."""
    bronze = spark.read.format("delta").load(bronze_path)
    return upsert_silver(spark, clean(bronze), silver_path)


if __name__ == "__main__":
    import argparse

    from lakehouse.spark import get_spark

    p = argparse.ArgumentParser(description="Build the silver table from bronze.")
    p.add_argument("--bronze", default="lakehouse_data/bronze/events")
    p.add_argument("--silver", default="lakehouse_data/silver/events")
    a = p.parse_args()

    spark = get_spark("silver-build")
    total = build_silver(spark, a.bronze, a.silver)
    print(f"silver rows: {total}")
    spark.stop()
