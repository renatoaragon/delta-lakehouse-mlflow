"""The capstone: the whole medallion in one call. Generate to bronze to silver to
gold to a trained, logged model, with the counts staying consistent across
layers."""


def test_pipeline_runs_end_to_end(tmp_path):
    from lakehouse.pipeline import run_pipeline

    summary = run_pipeline(
        str(tmp_path / "lh"),
        users=200,
        days=60,
        seed=42,
        tracking_uri=f"file:{tmp_path / 'mlruns'}",
    )

    # Every generated event lands in bronze; generated events are all valid and
    # unique, so silver keeps them all.
    assert summary["events"] > 0
    assert summary["bronze_rows"] == summary["events"]
    assert summary["silver_rows"] == summary["events"]

    # Every user has at least a signup, so gold has one row per generated user.
    assert summary["gold_users"] == 200
    assert summary["kpis"]["total_users"] == 200

    # The churn model trained and was logged.
    assert "run_id" in summary["churn"]
    assert 0.0 <= summary["churn"]["accuracy"] <= 1.0
