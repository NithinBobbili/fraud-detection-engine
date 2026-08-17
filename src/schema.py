"""
Shared schema definitions for transaction events.

The same schema is used by:
  - the synthetic producer (scripts/generate_synthetic_data.py, src/producer.py)
  - the Structured Streaming job (src/streaming_processor.py)
  - the offline benchmark (scripts/benchmark_evaluation.py)

Keeping one source of truth avoids the classic "producer and consumer
silently drift apart" bug in event-driven systems.
"""

from __future__ import annotations

from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    DoubleType,
    LongType,
    TimestampType,
    BooleanType,
)

# Kafka topic the producer writes to and the streaming job reads from.
TRANSACTIONS_TOPIC = "transactions"

# JSON schema for a single transaction event, as it lands on the wire.
TRANSACTION_SCHEMA = StructType(
    [
        StructField("transaction_id", StringType(), nullable=False),
        StructField("account_id", StringType(), nullable=False),
        StructField("merchant_id", StringType(), nullable=False),
        StructField("merchant_category", StringType(), nullable=False),
        StructField("amount", DoubleType(), nullable=False),
        StructField("currency", StringType(), nullable=False),
        StructField("event_time", TimestampType(), nullable=False),
        StructField("lat", DoubleType(), nullable=True),
        StructField("lon", DoubleType(), nullable=True),
        StructField("device_id", StringType(), nullable=True),
        StructField("channel", StringType(), nullable=False),  # card_present | ecom | atm
        # Only present in synthetic/training data — never trust a label
        # arriving from production traffic; it exists here purely so the
        # offline benchmark can measure precision/recall against ground truth.
        StructField("is_fraud_synthetic_label", BooleanType(), nullable=True),
    ]
)

# Columns produced by the feature-engineering stage, appended to each
# scored event before it is written to the sink.
FEATURE_COLUMNS = [
    "txn_count_5m",
    "amount_sum_5m",
    "amount_avg_5m",
    "amount_zscore_5m",
    "distinct_merchants_5m",
    "time_since_prev_txn_sec",
]
