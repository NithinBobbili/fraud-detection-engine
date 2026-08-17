#!/usr/bin/env python3
"""
Calibrates the IsolationForest anomaly model on historical transaction
data and saves it (plus its flagging threshold) for the streaming job
to load. This mirrors how a real fraud system would work: the model is
trained offline on a schedule (e.g. nightly/weekly batch job), then
loaded read-only by the low-latency streaming scorer — you never want
a live streaming job fitting a model on the fly.

Usage:
    python scripts/train_calibration_model.py \
        --transactions data/transactions.json \
        --model-out models/isolation_forest.joblib \
        --threshold-out models/model_threshold.txt
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import joblib
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from features import add_windowed_features  # noqa: E402
from scoring import fit_isolation_forest, score_with_model, compute_model_threshold  # noqa: E402


def load_transactions(path: str) -> pd.DataFrame:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    df["event_time"] = pd.to_datetime(df["event_time"])
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transactions", default="data/transactions.json")
    parser.add_argument("--model-out", default="models/isolation_forest.joblib")
    parser.add_argument("--threshold-out", default="models/model_threshold.txt")
    parser.add_argument("--target-flag-rate", type=float, default=0.02)
    args = parser.parse_args()

    print(f"Loading {args.transactions} ...")
    txns = load_transactions(args.transactions)
    print(f"  {len(txns)} transactions")

    print("Computing windowed features ...")
    featured = add_windowed_features(txns)

    # Fit only on transactions NOT labeled fraud in the synthetic set —
    # IsolationForest is unsupervised, but a calibration set that's
    # already fraud-heavy would bias "normal" upward and make the model
    # worse at catching real anomalies. In production there is no label
    # to filter on at all; this reflects training on the (mostly-clean)
    # bulk of real traffic.
    training_pool = featured[~featured["is_fraud_synthetic_label"].fillna(False)]
    print(f"Fitting IsolationForest on {len(training_pool)} non-fraud transactions ...")
    model = fit_isolation_forest(training_pool)

    scores = score_with_model(model, featured)
    threshold = compute_model_threshold(scores, target_flag_rate=args.target_flag_rate)
    print(f"Calibrated threshold for ~{args.target_flag_rate:.1%} flag rate: {threshold:.4f}")

    os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)
    joblib.dump(model, args.model_out)
    with open(args.threshold_out, "w") as f:
        f.write(str(threshold))

    print(f"Saved model to {args.model_out}")
    print(f"Saved threshold to {args.threshold_out}")


if __name__ == "__main__":
    main()
