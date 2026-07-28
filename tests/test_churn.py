"""The churn stage: the training frame is subscribers-only, and a run with a
learnable signal logs metrics and a model to MLflow. The pure-pandas tests need
no Spark; the end-to-end test proves the gold-to-model wiring."""
import random

import pandas as pd
import pytest


def test_training_frame_is_subscribers_only():
    from lakehouse.churn_model import CATEGORICAL, NUMERIC, training_frame

    df = pd.DataFrame(
        {
            "subscribed": [True, False, True],
            "churned": [True, False, False],
            "active_days": [3, 1, 5],
            "n_logins": [2, 0, 4],
            "n_feature_uses": [1, 0, 3],
            "n_distinct_features": [1, 0, 2],
            "tenure_days": [10, 2, 20],
            "plan": ["pro", None, "basic"],
            "country": ["PT", "ES", "BR"],
        }
    )
    frame = training_frame(df)
    assert len(frame) == 2  # the non-subscriber is dropped
    assert set(frame.columns) == set(NUMERIC + CATEGORICAL + ["churned"])
    assert frame["churned"].tolist() == [1, 0]
    assert frame["churned"].dtype.kind in "iu"  # integer label


def _separable_subscribers(n: int = 240) -> pd.DataFrame:
    """Subscribers where churners are clearly less active. A model should learn it."""
    rnd = random.Random(0)
    rows = []
    for i in range(n):
        churn = i % 2 == 0
        rows.append(
            {
                "subscribed": True,
                "churned": churn,
                "active_days": rnd.randint(0, 3) if churn else rnd.randint(10, 30),
                "n_logins": rnd.randint(0, 2) if churn else rnd.randint(10, 40),
                "n_feature_uses": rnd.randint(0, 1) if churn else rnd.randint(5, 20),
                "n_distinct_features": rnd.randint(0, 1) if churn else rnd.randint(2, 5),
                "tenure_days": rnd.randint(1, 5) if churn else rnd.randint(20, 60),
                "plan": rnd.choice(["basic", "pro", "team"]),
                "country": rnd.choice(["PT", "ES", "BR"]),
            }
        )
    return pd.DataFrame(rows)


def test_train_logs_run_and_learns_signal(tmp_path):
    import mlflow

    from lakehouse.churn_model import train

    uri = f"file:{tmp_path / 'mlruns'}"
    result = train(_separable_subscribers(), tracking_uri=uri, seed=1)

    assert "run_id" in result
    assert 0.0 <= result["accuracy"] <= 1.0
    # the signal is separable, so the model should be well above chance
    assert result["accuracy"] > 0.7

    # the run and its metrics are recorded in the tracking store
    mlflow.set_tracking_uri(uri)
    run = mlflow.get_run(result["run_id"])
    assert run.data.metrics.get("accuracy") is not None


@pytest.fixture(scope="module")
def spark():
    from lakehouse.spark import get_spark

    session = get_spark("test-churn")
    yield session
    session.stop()


def test_end_to_end_gold_to_model(spark, tmp_path):
    from lakehouse.bronze import ingest
    from lakehouse.churn_model import train
    from lakehouse.generate import generate_events, write_jsonl
    from lakehouse.gold import build_gold
    from lakehouse.silver import build_silver

    events = generate_events(n_users=300, days=60, seed=42)
    raw = str(tmp_path / "raw")
    write_jsonl(events, raw + "/events.jsonl")
    bronze = str(tmp_path / "bronze")
    silver = str(tmp_path / "silver")
    ingest(spark, raw, bronze)
    build_silver(spark, bronze, silver)
    build_gold(spark, silver, str(tmp_path / "gold/features"), str(tmp_path / "gold/kpis"))

    features = spark.read.format("delta").load(str(tmp_path / "gold/features")).toPandas()
    result = train(features, tracking_uri=f"file:{tmp_path / 'mlruns'}", seed=7)
    assert "run_id" in result
    assert 0.0 <= result["accuracy"] <= 1.0
