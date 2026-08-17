#!/usr/bin/env python3
"""
Compares this project's hybrid (rule engine + IsolationForest on
sliding-window features) detector against a naive fixed-threshold
batch baseline, on the same synthetic labeled dataset.

This produces the methodology and numbers referenced in the README —
it is an honest, reproducible benchmark on synthetic data, not a claim
about performance on real production traffic (no such data exists here).

Baseline definition
--------------------
The "naive batch baseline" flags any single transaction whose amount
exceeds a fixed dollar threshold (calibrated on the same data to hit
the same ~2% flag rate as the hybrid model, so the comparison is
apples-to-apples on volume of alerts an analyst would have to review).
This mirrors the kind of static rule ("flag anything over $X") that
predates windowed, behavioral features in a lot of legacy systems —
it has no concept of an account's own recent behavior, so it can't
catch card-testing bursts or merchant-spray patterns at all, only
single large-amount outliers.

Usage:
    python scripts/benchmark_evaluation.py --transactions data/transactions.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from features import add_windowed_features  # noqa: E402
from scoring import (  # noqa: E402
    fit_isolation_forest,
    score_batch,
    compute_model_threshold,
    score_with_model,
)


def load_transactions(path: str) -> pd.DataFrame:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    df["event_time"] = pd.to_datetime(df["event_time"])
    return df


def evaluate(flags: pd.Series, labels: pd.Series) -> dict:
    flags = flags.astype(bool)
    labels = labels.fillna(False).astype(bool)

    tp = int((flags & labels).sum())
    fp = int((flags & ~labels).sum())
    fn = int((~flags & labels).sum())
    tn = int((~flags & ~labels).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    flag_rate = flags.mean()

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": fpr,
        "flag_rate": flag_rate,
    }


def run_naive_baseline(featured: pd.DataFrame, target_flag_rate: float) -> pd.Series:
    """Fixed dollar-amount threshold, calibrated to the same overall flag rate."""
    threshold = float(np.quantile(featured["amount"], 1 - target_flag_rate))
    return featured["amount"] >= threshold


def run_hybrid_detector(featured: pd.DataFrame, target_flag_rate: float, seed_split: float = 0.6) -> pd.Series:
    """
    Trains the IsolationForest on the first `seed_split` fraction of the
    (time-ordered) data and evaluates the hybrid detector on the rest,
    so the reported numbers are out-of-sample rather than the model
    grading its own training data.
    """
    featured = featured.sort_values("event_time").reset_index(drop=True)
    split_idx = int(len(featured) * seed_split)
    train, test = featured.iloc[:split_idx], featured.iloc[split_idx:]

    train_pool = train[~train["is_fraud_synthetic_label"].fillna(False)]
    model = fit_isolation_forest(train_pool)

    train_scores = score_with_model(model, train)
    threshold = compute_model_threshold(train_scores, target_flag_rate=target_flag_rate)

    scored_test = score_batch(test, model=model, model_score_threshold=threshold)
    return scored_test["is_flagged"], test


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transactions", default="data/transactions.json")
    parser.add_argument("--target-flag-rate", type=float, default=0.02)
    args = parser.parse_args()

    print(f"Loading {args.transactions} ...")
    txns = load_transactions(args.transactions)
    print("Computing windowed features ...")
    featured = add_windowed_features(txns)

    print("\nRunning hybrid detector (rules + IsolationForest on windowed features) ...")
    hybrid_flags, test_slice = run_hybrid_detector(featured, args.target_flag_rate)
    hybrid_metrics = evaluate(hybrid_flags, test_slice["is_fraud_synthetic_label"])

    print("Running naive fixed-amount-threshold baseline on the same test slice ...")
    baseline_flags = run_naive_baseline(test_slice, args.target_flag_rate)
    baseline_metrics = evaluate(baseline_flags, test_slice["is_fraud_synthetic_label"])

    fp_reduction = (
        (baseline_metrics["false_positive_rate"] - hybrid_metrics["false_positive_rate"])
        / baseline_metrics["false_positive_rate"]
        if baseline_metrics["false_positive_rate"] > 0
        else float("nan")
    )

    print("\n" + "=" * 60)
    print(f"{'Metric':<24}{'Naive baseline':>16}{'Hybrid detector':>18}")
    print("-" * 60)
    for key in ["precision", "recall", "false_positive_rate", "flag_rate"]:
        print(f"{key:<24}{baseline_metrics[key]:>16.2%}{hybrid_metrics[key]:>18.2%}")
    print("=" * 60)
    print(f"\nFalse-positive rate reduction vs. naive baseline: {fp_reduction:.1%}")
    print(f"(Evaluated out-of-sample on {len(test_slice)} held-out synthetic transactions,")
    print(f" {int(test_slice['is_fraud_synthetic_label'].fillna(False).sum())} labeled fraud.)")


if __name__ == "__main__":
    main()
