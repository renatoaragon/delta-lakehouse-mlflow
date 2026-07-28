"""Gold marts: the feature grain (one row per user, counted correctly) and the
KPI roll-up are the two things a refactor breaks silently, so they are pinned on
fixtures and on the generated sample."""
from datetime import datetime

import pytest

from lakehouse.generate import generate_events, write_jsonl


@pytest.fixture(scope="module")
def spark():
    from lakehouse.spark import get_spark

    session = get_spark("test-gold")
    yield session
    session.stop()


SILVER_SCHEMA_FIELDS = [
    ("event_id", "string"),
    ("user_id", "string"),
    ("event_type", "string"),
    ("event_time", "timestamp"),
    ("plan", "string"),
    ("feature", "string"),
    ("country", "string"),
]


def _silver_df(spark, rows):
    from pyspark.sql.types import (
        StringType,
        StructField,
        StructType,
        TimestampType,
    )

    type_map = {"string": StringType(), "timestamp": TimestampType()}
    schema = StructType([StructField(n, type_map[t]) for n, t in SILVER_SCHEMA_FIELDS])
    return spark.createDataFrame(rows, schema)


def test_user_features_count_correctly(spark):
    from lakehouse.gold import build_user_features

    rows = [
        # User A: signup + 2 logins + 1 feature, subscribed to pro, not churned.
        ("e1", "A", "signup", datetime(2026, 1, 1, 9, 0), None, None, "PT"),
        ("e2", "A", "login", datetime(2026, 1, 2, 9, 0), None, None, "PT"),
        ("e3", "A", "login", datetime(2026, 1, 3, 9, 0), None, None, "PT"),
        ("e4", "A", "feature_used", datetime(2026, 1, 3, 9, 5), None, "export", None),
        ("e5", "A", "subscription_started", datetime(2026, 1, 1, 10, 0), "pro", None, None),
        # User B: signup, subscribed to basic, then cancelled -> churned.
        ("e6", "B", "signup", datetime(2026, 1, 1, 9, 0), None, None, "ES"),
        ("e7", "B", "subscription_started", datetime(2026, 1, 1, 10, 0), "basic", None, None),
        ("e8", "B", "subscription_cancelled", datetime(2026, 1, 10, 10, 0), "basic", None, None),
    ]
    feats = {r["user_id"]: r for r in build_user_features(_silver_df(spark, rows)).collect()}

    a = feats["A"]
    assert a["n_logins"] == 2
    assert a["n_feature_uses"] == 1
    assert a["n_distinct_features"] == 1
    assert a["active_days"] == 3  # Jan 1, 2, 3
    assert a["subscribed"] is True
    assert a["plan"] == "pro"
    assert a["churned"] is False
    assert a["country"] == "PT"

    b = feats["B"]
    assert b["subscribed"] is True
    assert b["churned"] is True
    assert b["n_logins"] == 0


def test_kpis_are_consistent_with_features(spark):
    from lakehouse.gold import build_kpis, build_user_features

    events = generate_events(n_users=120, days=45, seed=21)

    # go straight from generated events to a silver-shaped frame
    rows = [
        (
            e["event_id"],
            e["user_id"],
            e["event_type"],
            datetime.fromisoformat(e["event_time"]),
            e["plan"],
            e["feature"],
            e["country"],
        )
        for e in events
    ]
    silver = _silver_df(spark, rows)
    features = build_user_features(silver)
    kpis = build_kpis(features).first()

    assert kpis["total_users"] == features.count()
    assert kpis["subscribers"] == features.filter("subscribed").count()
    assert kpis["churned_users"] == features.filter("churned").count()
    assert kpis["mrr_eur"] > 0
    # churn rate is churned over subscribers, within [0, 1]
    assert 0.0 <= kpis["churn_rate"] <= 1.0


def test_gold_build_writes_both_marts(spark, tmp_path):
    from lakehouse.bronze import ingest
    from lakehouse.gold import build_gold
    from lakehouse.silver import build_silver

    events = generate_events(n_users=40, days=30, seed=8)
    raw = str(tmp_path / "raw")
    write_jsonl(events, raw + "/events.jsonl")
    bronze = str(tmp_path / "bronze")
    silver = str(tmp_path / "silver")
    ingest(spark, raw, bronze)
    build_silver(spark, bronze, silver)

    summary = build_gold(
        spark, silver, str(tmp_path / "gold/features"), str(tmp_path / "gold/kpis")
    )
    feats = spark.read.format("delta").load(str(tmp_path / "gold/features"))
    # one row per user
    assert feats.count() == feats.select("user_id").distinct().count()
    assert summary["total_users"] == feats.count()
    # churned users are a subset of subscribers (no one cancels without subscribing)
    assert feats.filter("churned AND NOT subscribed").count() == 0
