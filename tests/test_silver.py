"""Silver must type, validate, deduplicate, and merge idempotently. These run a
real local Spark + Delta session."""
from datetime import datetime

import pytest

from lakehouse.generate import generate_events, write_jsonl


@pytest.fixture(scope="module")
def spark():
    from lakehouse.spark import get_spark

    session = get_spark("test-silver")
    yield session
    session.stop()


def test_clean_dedups_and_types(spark, tmp_path):
    from lakehouse.bronze import ingest
    from lakehouse.silver import VALID_EVENT_TYPES, clean

    events = generate_events(n_users=30, days=20, seed=11)
    raw = str(tmp_path / "raw")
    write_jsonl(events, raw + "/events.jsonl")
    bronze = str(tmp_path / "bronze")
    ingest(spark, raw, bronze)
    ingest(spark, raw, bronze)  # same source twice -> duplicates in bronze
    bronze_df = spark.read.format("delta").load(bronze)
    assert bronze_df.count() == len(events) * 2

    silver_df = clean(bronze_df)
    # deduplicated back to one row per event
    assert silver_df.count() == len(events)
    assert silver_df.select("event_id").distinct().count() == len(events)
    # event_time is now a real timestamp
    assert dict(silver_df.dtypes)["event_time"] == "timestamp"
    # only valid event types survive
    kinds = {r[0] for r in silver_df.select("event_type").distinct().collect()}
    assert kinds <= set(VALID_EVENT_TYPES)


def test_clean_drops_invalid_rows(spark):
    from pyspark.sql.types import StringType, StructField, StructType, TimestampType

    from lakehouse.silver import clean

    schema = StructType(
        [
            StructField("event_id", StringType()),
            StructField("user_id", StringType()),
            StructField("event_type", StringType()),
            StructField("event_time", StringType()),
            StructField("plan", StringType()),
            StructField("feature", StringType()),
            StructField("country", StringType()),
            StructField("_ingested_at", TimestampType()),
            StructField("_source_file", StringType()),
        ]
    )
    now = datetime(2026, 1, 1, 0, 0, 0)
    rows = [
        ("e1", "u1", "login", "2026-01-01T10:00:00", None, None, "PT", now, "f"),  # valid
        ("e2", "u2", "bogus", "2026-01-01T10:00:00", None, None, "PT", now, "f"),  # unknown type
        ("e3", None, "login", "2026-01-01T10:00:00", None, None, "PT", now, "f"),  # null user
        ("e4", "u4", "login", None, None, None, "PT", now, "f"),  # null time
    ]
    out = clean(spark.createDataFrame(rows, schema))
    assert {r[0] for r in out.select("event_id").collect()} == {"e1"}


def test_silver_merge_is_idempotent(spark, tmp_path):
    from lakehouse.bronze import ingest
    from lakehouse.silver import build_silver

    events = generate_events(n_users=25, days=20, seed=13)
    raw = str(tmp_path / "raw")
    write_jsonl(events, raw + "/events.jsonl")
    bronze = str(tmp_path / "bronze")
    silver = str(tmp_path / "silver")
    ingest(spark, raw, bronze)

    first = build_silver(spark, bronze, silver)
    second = build_silver(spark, bronze, silver)  # MERGE on event_id, nothing new
    assert first == len(events)
    assert second == first
