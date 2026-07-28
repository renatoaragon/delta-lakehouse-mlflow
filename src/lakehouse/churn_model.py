"""Stage 4: churn model, tracked in MLflow.

Train a classifier that predicts whether a subscriber will churn, over the gold
``user_features`` table. Every run is logged to MLflow (params, metrics and the
fitted model), so results are reproducible and comparable across runs, and the
best model can be promoted through the registry when a backing store is set up.

A note on leakage, because being honest about it is the point: this is a
demonstration. In a real setting the features would be computed as of a cutoff
date, strictly before the churn event, so the model never sees the future. Here
we keep the pipeline simple and train on the full feature table; the modelling
machinery (tracking, evaluation, a clean sklearn pipeline) is what this stage
shows.
"""
from __future__ import annotations

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["active_days", "n_logins", "n_feature_uses", "n_distinct_features", "tenure_days"]
CATEGORICAL = ["plan", "country"]


def training_frame(features: pd.DataFrame) -> pd.DataFrame:
    """Subscribers only (churn is only defined for them), model columns only."""
    subs = features[features["subscribed"]].copy()
    subs["churned"] = subs["churned"].astype(int)
    return subs[NUMERIC + CATEGORICAL + ["churned"]].reset_index(drop=True)


def build_pipeline(seed: int = 42) -> Pipeline:
    """Preprocess (scale numeric, one-hot categorical) then a random forest."""
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    clf = RandomForestClassifier(n_estimators=100, random_state=seed)
    return Pipeline([("pre", pre), ("clf", clf)])


def train(features: pd.DataFrame, tracking_uri: str | None = None, seed: int = 42) -> dict:
    """Train the churn model and log the run to MLflow. Returns run id + metrics."""
    frame = training_frame(features)
    X = frame[NUMERIC + CATEGORICAL]
    y = frame["churned"]
    stratify = y if y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=stratify
    )

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("churn")

    with mlflow.start_run() as run:
        model = build_pipeline(seed)
        model.fit(X_train, y_train)

        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        metrics = {
            "accuracy": float(accuracy_score(y_test, pred)),
            "precision": float(precision_score(y_test, pred, zero_division=0)),
            "recall": float(recall_score(y_test, pred, zero_division=0)),
            "f1": float(f1_score(y_test, pred, zero_division=0)),
        }
        if y_test.nunique() > 1:
            metrics["roc_auc"] = float(roc_auc_score(y_test, proba))

        mlflow.log_params(
            {
                "model": "random_forest",
                "n_estimators": 100,
                "seed": seed,
                "n_train": len(X_train),
                "n_test": len(X_test),
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, artifact_path="model")

        return {"run_id": run.info.run_id, **metrics}


if __name__ == "__main__":
    import argparse

    from lakehouse.spark import get_spark

    p = argparse.ArgumentParser(description="Train the churn model over gold user_features.")
    p.add_argument("--features", default="lakehouse_data/gold/user_features")
    p.add_argument("--tracking-uri", default=None, help="MLflow tracking URI (default ./mlruns)")
    a = p.parse_args()

    spark = get_spark("churn-train")
    pdf = spark.read.format("delta").load(a.features).toPandas()
    spark.stop()

    result = train(pdf, tracking_uri=a.tracking_uri)
    print("churn run:", result)
