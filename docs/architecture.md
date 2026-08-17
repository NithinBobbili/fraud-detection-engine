# Architecture

```mermaid
flowchart LR
    subgraph Ingest
        P[producer.py<br/>replays transactions] -->|JSON events| K[(Kafka topic<br/>transactions)]
    end

    subgraph Offline["Offline (batch, scheduled)"]
        D[data/transactions.json] --> F1[features.py<br/>pandas windowed features]
        F1 --> T[train_calibration_model.py]
        T --> M[(models/isolation_forest.joblib<br/>+ threshold)]
    end

    subgraph Streaming["Online (Structured Streaming)"]
        K --> S[streaming_processor.py]
        M -.loaded at startup.-> S
        S --> W[add_batch_features<br/>Spark SQL window functions]
        W --> SC[scoring.py<br/>rules + IsolationForest]
        SC -->|is_flagged=true| A[(output/flagged_transactions)]
        SC -->|all scored events| G[(output/scored_transactions)]
    end

    subgraph Evaluation
        D --> B[benchmark_evaluation.py]
        B -->|precision / recall / FP rate| R[Console report]
    end
```

## Why `foreachBatch` instead of native streaming aggregation

Structured Streaming's built-in `groupBy(window(...))` produces **one row
per time-bucket per key** — useful for dashboards ("txns per 5-minute
bucket"), not for fraud scoring, which needs *this specific transaction's*
trailing 5-minute behavior at the moment it happens.

`foreachBatch` gives each micro-batch to your code as an ordinary bounded
DataFrame, so `Window.partitionBy(...).orderBy(...).rangeBetween(...)` —
the same window-function API you'd use in a nightly batch job — works
exactly as expected. This is a standard, well-documented pattern for
streaming feature engineering where point-in-time correctness matters
more than shaving the last few hundred milliseconds of latency.

## Why the model is trained offline, not online

The IsolationForest is fit once (`train_calibration_model.py`) against
historical data and saved to disk. The streaming job loads that fixed
model at startup and never refits it. Two reasons:

1. **Comparability.** If every micro-batch fit its own model, transaction
   #1000 and transaction #50,000,000 would be scored by different,
   incomparable models — a "high" anomaly score would mean something
   different depending on when it happened.
2. **Latency.** Fitting an IsolationForest is not free; doing it on
   every 10-second trigger would make the streaming job slower and
   less predictable for no benefit.

In a real deployment this offline job would run on a schedule (e.g.
nightly or weekly) against a growing window of recent history, and the
streaming job would hot-reload the new model on a fixed cadence.

## Why online and offline features are tested for parity

`tests/test_feature_parity.py` runs the exact same input transactions
through both `features.py` (pandas, used by the offline benchmark) and
`streaming_processor.add_batch_features` (Spark SQL, used live) and
asserts they agree. This exists because "training/serving skew" — the
online feature pipeline silently drifting from the one the model was
validated against — is one of the most common and hardest-to-detect bug
classes in real fraud/ML systems. Catching it in CI, on every commit
that touches either implementation, is cheaper than catching it in
production.
