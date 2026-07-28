"""Bronze must preserve every raw row, keep the source columns, add ingest
metadata, and never overwrite. These run a real local Spark + Delta session."""
import pytest

from lakehouse.generate import generate_events, write_jsonl


@pytest.fixture(scope="module")
def spark():
    from lakehouse.spark import get_spark

    session = get_spark("test-bronze")
    yield session
    session.stop()


def test_ingest_lands_all_rows_with_metadata(spark, tmp_path):
    from lakehouse.bronze import EVENT_SCHEMA, ingest

    events = generate_events(n_users=20, days=15, seed=5)
    raw = str(tmp_path / "raw")
    write_jsonl(events, raw + "/events.jsonl")
    bronze = str(tmp_path / "bronze")

    total = ingest(spark, raw, bronze)
    assert total == len(events)

    df = spark.read.format("delta").load(bronze)
    for field in EVENT_SCHEMA.fields:
        assert field.name in df.columns
    assert "_ingested_at" in df.columns
    assert "_source_file" in df.columns


def test_bronze_is_append_only(spark, tmp_path):
    from lakehouse.bronze import ingest

    events = generate_events(n_users=10, days=10, seed=9)
    raw = str(tmp_path / "raw")
    write_jsonl(events, raw + "/events.jsonl")
    bronze = str(tmp_path / "bronze")

    first = ingest(spark, raw, bronze)
    second = ingest(spark, raw, bronze)  # same source ingested again
    # Append semantics: the table grows, it is not replaced.
    assert second == first * 2
