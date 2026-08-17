# Real-Time Fraud Detection Engine

A streaming fraud detection pipeline built on **Kafka + PySpark Structured
Streaming**, combining an explainable rule engine with an **IsolationForest**
anomaly model over sliding-window account behavior — plus an offline
benchmark that measures the hybrid approach against a naive baseline on
labeled synthetic data.

[![CI](https://github.com/NithinBobbili/fraud-detection-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/NithinBobbili/fraud-detection-engine/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![Spark](https://img.shields.io/badge/spark-3.5.3-orange)
![License](https://img.shields.io/badge/license-MIT-green)

## Why this exists

Fixed-threshold rules ("flag anything over $X") can't catch card-testing
bursts, merchant-spray patterns, or velocity anomalies — they have no
concept of an account's *own* recent behavior. This project builds a
small but real streaming system that does: point-in-time sliding-window
features, computed correctly (no look-ahead), scored by a hybrid
rule + ML engine, with a reproducible benchmark showing the actual
lift over a naive baseline — not just an asserted number.

**→ See [`docs/architecture.md`](docs/architecture.md) for the full
system diagram and the reasoning behind the key design decisions
(`foreachBatch` vs. native streaming aggregation, offline vs. online
model fitting, and the online/offline feature-parity test).**

## Results — measured, not asserted

Running [`scripts/benchmark_evaluation.py`](scripts/benchmark_evaluation.py)
on a synthetic labeled dataset (500 accounts, 3 days, ~12K transactions,
~2% injected fraud, evaluated **out-of-sample** — the model is trained
on the first 60% of the time-ordered data and scored against the held-out
remainder):

| Metric | Naive fixed-threshold baseline | Hybrid detector (this project) |
|---|---:|---:|
| Precision | 0.0% | 62.4% |
| Recall | 0.0% | 80.6% |
| False positive rate | 2.04% | 0.71% |

**→ 65% reduction in false-positive rate** vs. the naive baseline, at
higher recall, on the same ~2% alert volume (so this isn't "fewer false
positives because it flags less" — both detectors flag roughly the same
number of transactions; the hybrid model just flags the *right* ones).

This is a synthetic-data benchmark, run and reported honestly as such —
labels are named `is_fraud_synthetic_label` throughout the codebase so
nobody mistakes it for validation against real production traffic. Run
it yourself: `python scripts/benchmark_evaluation.py`.

## Quickstart

```bash
git clone https://github.com/NithinBobbili/fraud-detection-engine.git
cd fraud-detection-engine
pip install -r requirements.txt

# 1. Generate synthetic transaction data with injected fraud patterns
python scripts/generate_synthetic_data.py --accounts 500 --days 3

# 2. Calibrate the anomaly model on that historical data
python scripts/train_calibration_model.py

# 3. See the measured lift over a naive baseline
python scripts/benchmark_evaluation.py

# 4. Run the actual streaming pipeline (requires Docker)
docker-compose up -d                    # starts local Kafka
python src/producer.py --speed 200 &    # replays transactions onto the topic
spark-submit \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3 \
  src/streaming_processor.py
```

Kafka UI (topic inspector) is available at `http://localhost:8080` once
`docker-compose up` is running.

## Running the tests

```bash
pytest tests/ -v --cov=src
```

27 tests covering the rule engine, windowed feature correctness (window
boundaries, account isolation, no-look-ahead, z-score edge cases), and —
the one I'd point a reviewer to first —
[`tests/test_feature_parity.py`](tests/test_feature_parity.py), which
spins up a local Spark session and asserts the streaming feature
implementation agrees with the offline pandas implementation on the
same input. This is CI-enforced on every push.

## Project structure

```
src/
  schema.py               # single source of truth for the event schema
  features.py              # pandas windowed features (offline/benchmark path)
  scoring.py                # rule engine + IsolationForest (framework-agnostic)
  producer.py                # Kafka producer replaying synthetic data
  streaming_processor.py      # the actual Structured Streaming job
scripts/
  generate_synthetic_data.py  # synthetic transactions + injected fraud patterns
  train_calibration_model.py   # offline model fitting
  benchmark_evaluation.py       # hybrid detector vs. naive baseline, measured
tests/
  test_scoring.py           # rule engine unit tests
  test_features.py           # windowed feature unit tests
  test_feature_parity.py      # Spark vs. pandas agreement (the important one)
docs/
  architecture.md          # diagram + design decisions
docker-compose.yml         # local Kafka (KRaft mode, no Zookeeper needed)
```

## Tech stack

Kafka · PySpark Structured Streaming · scikit-learn (IsolationForest) ·
pandas · Docker Compose · pytest · GitHub Actions

## Honest limitations

- The fraud patterns are synthetic and hand-authored (card-testing
  bursts, amount outliers, merchant-spray) — they're representative of
  real fraud typologies but not a substitute for real labeled data.
- The IsolationForest is a reasonable unsupervised baseline, not a
  production-grade model; a real system would layer in supervised
  models trained on confirmed fraud cases, graph features (shared
  devices/IPs across accounts), and a feedback loop from analyst
  review.
- `distinct_merchants_5m` uses Spark's `approx_count_distinct` for
  streaming performance; the pandas offline path uses an exact
  `nunique()`. The parity test allows for this by comparing exact
  counts on small test batches where the approximation and exact value
  coincide — at production scale you'd want to either accept the
  approximation everywhere or use exact counts in both paths depending
  on your latency budget.

## License

MIT — see [LICENSE](LICENSE).
