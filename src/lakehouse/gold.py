"""Gold layer.

Business tables built from silver. Two marts:

- ``user_features``: one row per user with their activity, subscription and a
  churn label. This is both an analytics table and the feature table the ML
  stage trains on.
- ``kpis``: the headline numbers (users, subscribers, churn rate, recurring
  revenue) rolled up from the feature table.

Gold is a derived, full-recompute layer: each build overwrites from silver, so
the marts are always a pure function of the clean events.
"""
from __future__ import annotations

from itertools import chain

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

# Synthetic monthly price per plan, in euros. Used for the recurring-revenue KPI.
PLAN_PRICE = {"basic": 10, "pro": 25, "team": 60}


def build_user_features(silver: DataFrame) -> DataFrame:
    """One row per user: activity counts, subscription state and churn label."""
    agg = silver.groupBy("user_id").agg(
        F.first("country", ignorenulls=True).alias("country"),
        F.min("event_time").alias("first_seen"),
        F.max("event_time").alias("last_seen"),
        F.countDistinct(F.to_date("event_time")).alias("active_days"),
        F.sum(F.when(F.col("event_type") == "login", 1).otherwise(0)).alias("n_logins"),
        F.sum(F.when(F.col("event_type") == "feature_used", 1).otherwise(0)).alias("n_feature_uses"),
        F.countDistinct(
            F.when(F.col("event_type") == "feature_used", F.col("feature"))
        ).alias("n_distinct_features"),
        F.max(F.when(F.col("event_type") == "subscription_started", F.col("event_time"))).alias(
            "subscribed_at"
        ),
        F.max(F.when(F.col("event_type") == "subscription_started", F.col("plan"))).alias("plan"),
        F.max(F.when(F.col("event_type") == "subscription_cancelled", F.col("event_time"))).alias(
            "cancelled_at"
        ),
    )

    return agg.select(
        "user_id",
        "country",
        F.to_date("first_seen").alias("signup_date"),
        "first_seen",
        "last_seen",
        "active_days",
        "n_logins",
        "n_feature_uses",
        "n_distinct_features",
        F.col("subscribed_at").isNotNull().alias("subscribed"),
        "plan",
        F.col("cancelled_at").isNotNull().alias("churned"),
        F.datediff(F.col("last_seen"), F.col("first_seen")).alias("tenure_days"),
    )


def build_kpis(features: DataFrame) -> DataFrame:
    """Roll the feature table up into headline KPIs (a single summary row)."""
    price_map = F.create_map(*[F.lit(x) for x in chain.from_iterable(PLAN_PRICE.items())])
    # Recurring revenue counts only subscribers who have not churned.
    active_sub = F.col("subscribed") & ~F.col("churned")
    with_mrr = features.withColumn(
        "mrr", F.when(active_sub, price_map[F.col("plan")]).otherwise(F.lit(0))
    )

    subscribers = F.sum(F.col("subscribed").cast("int"))
    churned = F.sum(F.col("churned").cast("int"))
    return with_mrr.agg(
        F.count("*").alias("total_users"),
        subscribers.alias("subscribers"),
        churned.alias("churned_users"),
        # Churn rate among subscribers; guard the divide-by-zero.
        F.round(churned / F.greatest(subscribers, F.lit(1)), 4).alias("churn_rate"),
        F.sum("mrr").alias("mrr_eur"),
    )


def _write(df: DataFrame, path: str) -> None:
    df.write.format("delta").mode("overwrite").save(path)


def build_gold(
    spark: SparkSession, silver_path: str, features_path: str, kpis_path: str
) -> dict:
    """Build both gold marts from silver. Returns the KPI row as a dict."""
    silver = spark.read.format("delta").load(silver_path)
    features = build_user_features(silver)
    _write(features, features_path)
    kpis = build_kpis(features)
    _write(kpis, kpis_path)
    return kpis.first().asDict()


if __name__ == "__main__":
    import argparse

    from lakehouse.spark import get_spark

    p = argparse.ArgumentParser(description="Build the gold marts from silver.")
    p.add_argument("--silver", default="lakehouse_data/silver/events")
    p.add_argument("--features", default="lakehouse_data/gold/user_features")
    p.add_argument("--kpis", default="lakehouse_data/gold/kpis")
    a = p.parse_args()

    spark = get_spark("gold-build")
    summary = build_gold(spark, a.silver, a.features, a.kpis)
    print("KPIs:", summary)
    spark.stop()
