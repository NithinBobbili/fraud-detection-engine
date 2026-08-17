#!/usr/bin/env python3
"""
Structured Streaming job: consumes the `transactions` Kafka topic,
computes sliding-window behavioral features per account, scores each
transaction with the hybrid rule + IsolationForest engine (src/scoring.py),
and writes flagged transactions to a Delta table for downstream alerting.

Design note on feature computation
-----------------------------------
Structured Streaming's native `groupBy(window(...))` aggregation produces
one row *per window bucket*, not "features as of this specific event" —
which is what a fraud model needs (you want the account's last-5-minutes
behavior at the moment of the current transaction, not a rolled-up bucket).

To get point-in-time-correct features in a streaming job, this pipeline
uses the standard `foreachBatch` pattern: each micro-batch is a regular
(bounded) DataFrame, so we can use full Spark SQL window functions
(`Window.partitionBy(...).orderBy(...).rangeBetween(...)`) inside it,
exactly like a batch job would. This is a common, well-documented
pattern for streaming feature engineering where correctness matters
more than sub-second latency.

Run with:
    spark-submit \
        --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3,io.delta:delta-spark_2.12:3.2.0 \
        src/streaming_processor.py
"""

from __future__ import annotations

import argparse
import os

import joblib
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from schema import TRANSACTIONS_TOPIC, TRANSACTION_SCHEMA
from scoring import score_batch, MODEL_FEATURE_COLUMNS

MODEL_PATH = os.environ.get("FRAUD_MODEL_PATH", "models/isolation_forest.joblib")
THRESHOLD_PATH = os.environ.get("FRAUD_THRESHOLD_PATH", "models/model_threshold.txt")
CHECKPOINT_PATH = os.environ.get("FRAUD_CHECKPOINT_PATH", "checkpoints/fraud_stream")
ALERTS_OUTPUT_PATH = os.environ.get("FRAUD_ALERTS_PATH", "output/flagged_transactions")
SCORED_OUTPUT_PATH = os.environ.get("FRAUD_SCORED_PATH", "output/scored_transactions")


def build_spark_session(app_name: str = "fraud-detection-streaming") -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.sql.streaming.stateStore.providerClass",
                "org.apache.spark.sql.execution.streaming.state.RocksDBStateStoreProvider")
        .getOrCreate()
    )


def read_transaction_stream(spark: SparkSession, bootstrap_servers: str, starting_offsets: str = "latest") -> DataFrame:
    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", bootstrap_servers)
        .option("subscribe", TRANSACTIONS_TOPIC)
        .option("startingOffsets", starting_offsets)
        .option("failOnDataLoss", "false")
        .load()
    )
    parsed = raw.select(
        F.from_json(F.col("value").cast("string"), TRANSACTION_SCHEMA).alias("data")
    ).select("data.*")

    # Watermark bounds how long we wait for late-arriving events before a
    # micro-batch's state for a given time range is considered final. 10
    # minutes is generous for a payments feed where clock skew and network
    # retries are the usual causes of lateness.
    return parsed.withWatermark("event_time", "10 minutes")


def add_batch_features(batch_df: DataFrame, window_minutes: int = 5) -> DataFrame:
    """
    Point-in-time sliding-window features, computed with Spark SQL window
    functions over a bounded micro-batch. Mirrors src/features.py's pandas
    implementation — see tests/test_feature_parity.py.
    """
    seconds = F.col("event_time").cast("long")
    window_spec = (
        Window.partitionBy("account_id")
        .orderBy(seconds)
        .rangeBetween(-window_minutes * 60, 0)
    )
    prev_time_spec = Window.partitionBy("account_id").orderBy(seconds)

    df = batch_df.withColumn("_event_time_sec", seconds)
    df = df.withColumn("txn_count_5m", F.count("transaction_id").over(window_spec))
    df = df.withColumn("amount_sum_5m", F.sum("amount").over(window_spec))
    df = df.withColumn("amount_avg_5m", F.avg("amount").over(window_spec))
    df = df.withColumn("_amount_std_5m", F.coalesce(F.stddev_pop("amount").over(window_spec), F.lit(0.0)))
    df = df.withColumn(
        "amount_zscore_5m",
        F.when(F.col("_amount_std_5m") > 1e-9,
               (F.col("amount") - F.col("amount_avg_5m")) / F.col("_amount_std_5m"))
         .otherwise(F.lit(0.0)),
    )
    df = df.withColumn("distinct_merchants_5m", F.approx_count_distinct("merchant_id").over(window_spec))

    prev_time = F.lag("_event_time_sec").over(prev_time_spec)
    df = df.withColumn(
        "time_since_prev_txn_sec",
        F.coalesce(F.col("_event_time_sec") - prev_time, F.lit(999999.0)).cast("double"),
    )

    return df.drop("_event_time_sec", "_amount_std_5m")


def make_batch_processor(model, threshold: float, spark: SparkSession):
    """
    Returns the function passed to `.foreachBatch(...)`. Closes over the
    (already-fitted, driver-side) IsolationForest model and threshold so
    every micro-batch is scored with the same calibrated model rather
    than refitting on the fly, which would make scores incomparable
    batch to batch.
    """

    def process_batch(batch_df: DataFrame, batch_id: int) -> None:
        if batch_df.rdd.isEmpty():
            return

        featured = add_batch_features(batch_df)
        pdf = featured.toPandas()

        scored = score_batch(pdf, model=model, model_score_threshold=threshold)

        scored_spark = spark.createDataFrame(scored)
        scored_spark = scored_spark.withColumn("batch_id", F.lit(batch_id))

        (scored_spark.write.mode("append").parquet(SCORED_OUTPUT_PATH))

        flagged = scored_spark.filter(F.col("is_flagged"))
        if flagged.limit(1).count() > 0:
            (flagged.write.mode("append").parquet(ALERTS_OUTPUT_PATH))
            print(f"[batch {batch_id}] flagged {flagged.count()} of {scored_spark.count()} transactions")

    return process_batch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap-servers", default=os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"))
    parser.add_argument("--starting-offsets", default="latest")
    parser.add_argument("--trigger-seconds", type=int, default=10)
    args = parser.parse_args()

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"No calibrated model found at {MODEL_PATH}. "
            "Run scripts/train_calibration_model.py first."
        )

    model = joblib.load(MODEL_PATH)
    with open(THRESHOLD_PATH) as f:
        threshold = float(f.read().strip())

    spark = build_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    stream = read_transaction_stream(spark, args.bootstrap_servers, args.starting_offsets)

    query = (
        stream.writeStream.foreachBatch(make_batch_processor(model, threshold, spark))
        .option("checkpointLocation", CHECKPOINT_PATH)
        .trigger(processingTime=f"{args.trigger_seconds} seconds")
        .start()
    )

    print(f"Streaming job started. Writing scored events to {SCORED_OUTPUT_PATH} "
          f"and flagged alerts to {ALERTS_OUTPUT_PATH}.")
    query.awaitTermination()


if __name__ == "__main__":
    main()
