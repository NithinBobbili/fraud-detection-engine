"""
Verifies that the batch pandas feature implementation (src/features.py,
used by the offline benchmark) and the Spark SQL window-function
implementation (src/streaming_processor.add_batch_features, used by the
live streaming job) agree on the same input data.

This is the test that catches the single most common bug class in
streaming systems: the online and offline feature logic quietly
drifting apart over time until a model trained on one and served on
the other starts making decisions on inputs it was never validated
against.

Requires a local Spark session (pyspark must be installed — see
requirements.txt) but does NOT require Kafka or Docker; it exercises
`add_batch_features` directly as a plain batch DataFrame transform.
"""

import os
import sys
from datetime import datetime, timedelta

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from features import add_windowed_features  # noqa: E402

pyspark = pytest.importorskip("pyspark", reason="pyspark not installed; skipping Spark parity test")


@pytest.fixture(scope="module")
def spark():
    from pyspark.sql import SparkSession

    session = (
        SparkSession.builder.appName("feature-parity-test")
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def make_sample_transactions() -> pd.DataFrame:
    base = datetime(2026, 1, 1, 12, 0, 0)
    rows = []
    accounts = ["a1", "a2"]
    for acc_i, account_id in enumerate(accounts):
        for i in range(6):
            rows.append(
                {
                    "transaction_id": f"{account_id}_{i}",
                    "account_id": account_id,
                    "merchant_id": f"m{i % 3}",
                    "amount": 50.0 + (i * 15) + (acc_i * 5),
                    "event_time": base + timedelta(minutes=i * 1.5),
                }
            )
    return pd.DataFrame(rows)


def test_spark_and_pandas_features_agree(spark):
    from streaming_processor import add_batch_features

    pdf = make_sample_transactions()

    pandas_result = add_windowed_features(pdf).sort_values(
        ["account_id", "event_time"]
    ).reset_index(drop=True)

    spark_df = spark.createDataFrame(pdf)
    spark_result = (
        add_batch_features(spark_df)
        .orderBy("account_id", "event_time")
        .toPandas()
        .reset_index(drop=True)
    )

    compare_cols = [
        "txn_count_5m",
        "amount_sum_5m",
        "distinct_merchants_5m",
    ]
    for col in compare_cols:
        pd.testing.assert_series_equal(
            pandas_result[col].astype("int64"),
            spark_result[col].astype("int64"),
            check_names=False,
            obj=f"column '{col}'",
        )

    # Zscore/avg are float computations across two different engines
    # (pandas' std vs Spark's stddev_pop) — assert close, not exact equal.
    pd.testing.assert_series_equal(
        pandas_result["amount_avg_5m"].astype(float),
        spark_result["amount_avg_5m"].astype(float),
        check_names=False,
        atol=1e-6,
        obj="column 'amount_avg_5m'",
    )
