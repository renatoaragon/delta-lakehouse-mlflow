"""Stage 5: the end-to-end pipeline.

One command that runs every stage in order: generate synthetic events, land
bronze, build silver, build gold, and train the churn model. A single Spark
session serves the Delta stages; the gold feature table is then handed to the
model. This is the whole medallion in one call, the thing you would schedule.
"""
from __future__ import annotations

import os

from lakehouse.bronze import ingest
from lakehouse.churn_model import train
from lakehouse.generate import generate_events, write_jsonl
from lakehouse.gold import build_gold
from lakehouse.silver import build_silver
from lakehouse.spark import get_spark


def run_pipeline(
    work_dir: str,
    users: int = 200,
    days: int = 60,
    seed: int = 42,
    tracking_uri: str | None = None,
) -> dict:
    """Run generate -> bronze -> silver -> gold -> churn model. Returns a summary."""
    paths = {
        "raw": os.path.join(work_dir, "raw"),
        "bronze": os.path.join(work_dir, "bronze", "events"),
        "silver": os.path.join(work_dir, "silver", "events"),
        "features": os.path.join(work_dir, "gold", "user_features"),
        "kpis": os.path.join(work_dir, "gold", "kpis"),
    }

    events = generate_events(users, days, seed)
    write_jsonl(events, os.path.join(paths["raw"], "events.jsonl"))

    spark = get_spark("lakehouse-pipeline")
    try:
        bronze_rows = ingest(spark, paths["raw"], paths["bronze"])
        silver_rows = build_silver(spark, paths["bronze"], paths["silver"])
        kpis = build_gold(spark, paths["silver"], paths["features"], paths["kpis"])
        features = spark.read.format("delta").load(paths["features"]).toPandas()
    finally:
        spark.stop()

    # The model stage is pure pandas + sklearn + MLflow, no Spark needed.
    churn = train(features, tracking_uri=tracking_uri, seed=seed)

    return {
        "events": len(events),
        "bronze_rows": bronze_rows,
        "silver_rows": silver_rows,
        "gold_users": len(features),
        "kpis": kpis,
        "churn": churn,
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Run the full lakehouse pipeline end to end.")
    p.add_argument("--work-dir", default="lakehouse_data")
    p.add_argument("--users", type=int, default=200)
    p.add_argument("--days", type=int, default=60)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tracking-uri", default=None, help="MLflow tracking URI (default ./mlruns)")
    a = p.parse_args()

    s = run_pipeline(a.work_dir, a.users, a.days, a.seed, a.tracking_uri)
    print("=" * 60)
    print(f"events generated : {s['events']}")
    print(f"bronze rows      : {s['bronze_rows']}")
    print(f"silver rows      : {s['silver_rows']}")
    print(f"gold users       : {s['gold_users']}")
    print(f"KPIs             : {s['kpis']}")
    print(f"churn run        : {s['churn']}")
