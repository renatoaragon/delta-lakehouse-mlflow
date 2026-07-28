"""A local SparkSession wired for Delta Lake."""
from __future__ import annotations

from delta import configure_spark_with_delta_pip
from pyspark.sql import SparkSession


def get_spark(app_name: str = "lakehouse") -> SparkSession:
    """Return a SparkSession configured for Delta.

    ``configure_spark_with_delta_pip`` pulls the Delta jars that match the
    installed ``delta-spark``, so the same code runs on a laptop and in CI with
    no manual jar management.
    """
    builder = (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.showConsoleProgress", "false")
    )
    return configure_spark_with_delta_pip(builder).getOrCreate()
