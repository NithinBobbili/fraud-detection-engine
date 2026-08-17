"""
Anomaly scoring logic for the fraud detection engine.

Deliberately framework-agnostic: every function here takes and returns
plain pandas objects, so the exact same code path can be:

  1. unit tested in isolation (tests/test_scoring.py), and
  2. wrapped in a Spark pandas_udf and applied to micro-batches inside
     the Structured Streaming job (src/streaming_processor.py), and
  3. reused unchanged by the offline benchmark (scripts/benchmark_evaluation.py)
     so the number reported there is not a different implementation
     pretending to be the same system.

Detection strategy is intentionally hybrid, which is standard practice
in production fraud systems:

  - Rule-based checks catch known, explainable patterns cheaply and
    give analysts a reason code they can act on immediately.
  - An IsolationForest model catches the "doesn't look like anything
    we've seen before" cases the rules don't cover, at the cost of
    being a black box.

A transaction is flagged if EITHER layer flags it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

# ---------------------------------------------------------------------------
# Rule-based layer
# ---------------------------------------------------------------------------

# Tunable thresholds. In production these would live in a config service
# / feature store rather than being hardcoded, so they can be adjusted
# without a redeploy — kept as constants here for a self-contained demo.
RULE_THRESHOLDS = {
    "high_amount_zscore": 3.5,       # amount is a big outlier vs the account's own recent behavior
    "velocity_txn_count_5m": 8,      # more than N transactions in a 5-minute window
    "velocity_distinct_merchants_5m": 5,  # spread across many different merchants quickly
    "rapid_repeat_sec": 3,           # two transactions within N seconds (card-testing pattern)
}


def apply_rules(features: pd.DataFrame) -> pd.Series:
    """
    Vectorized rule engine. Returns a boolean Series aligned to `features`.

    Each rule is independently explainable, which matters in fraud ops:
    an analyst reviewing a flagged transaction needs to know *why* it
    was flagged, not just that a model didn't like it.
    """
    high_amount = features["amount_zscore_5m"].abs() >= RULE_THRESHOLDS["high_amount_zscore"]
    high_velocity = features["txn_count_5m"] >= RULE_THRESHOLDS["velocity_txn_count_5m"]
    merchant_spray = features["distinct_merchants_5m"] >= RULE_THRESHOLDS["velocity_distinct_merchants_5m"]
    rapid_repeat = features["time_since_prev_txn_sec"] <= RULE_THRESHOLDS["rapid_repeat_sec"]

    return high_amount | high_velocity | merchant_spray | rapid_repeat


def rule_reason_codes(features: pd.DataFrame) -> pd.Series:
    """Human-readable reason string per row, for whichever rules fired."""

    def _reasons(row: pd.Series) -> str:
        reasons = []
        if abs(row["amount_zscore_5m"]) >= RULE_THRESHOLDS["high_amount_zscore"]:
            reasons.append("amount_outlier")
        if row["txn_count_5m"] >= RULE_THRESHOLDS["velocity_txn_count_5m"]:
            reasons.append("high_velocity")
        if row["distinct_merchants_5m"] >= RULE_THRESHOLDS["velocity_distinct_merchants_5m"]:
            reasons.append("merchant_spray")
        if row["time_since_prev_txn_sec"] <= RULE_THRESHOLDS["rapid_repeat_sec"]:
            reasons.append("rapid_repeat")
        return ",".join(reasons) if reasons else ""

    return features.apply(_reasons, axis=1)


# ---------------------------------------------------------------------------
# Model-based layer
# ---------------------------------------------------------------------------

MODEL_FEATURE_COLUMNS = [
    "amount",
    "txn_count_5m",
    "amount_avg_5m",
    "amount_zscore_5m",
    "distinct_merchants_5m",
    "time_since_prev_txn_sec",
]


def fit_isolation_forest(training_features: pd.DataFrame, contamination: float = 0.02) -> IsolationForest:
    """
    Fit an IsolationForest on historical (batch) feature data.

    `contamination` is the expected proportion of anomalies in the
    training set — 2% is a reasonable starting prior for transaction
    fraud and should be recalibrated against real labeled data before
    being trusted in production.
    """
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    X = training_features[MODEL_FEATURE_COLUMNS].fillna(0.0).to_numpy()
    model.fit(X)
    return model


def score_with_model(model: IsolationForest, features: pd.DataFrame) -> pd.Series:
    """
    Returns a continuous anomaly score per row (higher = more anomalous).

    sklearn's IsolationForest.score_samples returns higher-is-normal;
    we flip the sign so downstream code can treat "higher = worse"
    consistently with the rule-based layer.
    """
    X = features[MODEL_FEATURE_COLUMNS].fillna(0.0).to_numpy()
    raw = model.score_samples(X)  # higher = more normal
    return pd.Series(-raw, index=features.index, name="model_anomaly_score")


def score_batch(
    features: pd.DataFrame,
    model: IsolationForest,
    model_score_threshold: float,
) -> pd.DataFrame:
    """
    Full scoring pipeline for one micro-batch / evaluation batch.

    Returns the input frame with three columns appended:
      - rule_flag: bool
      - model_score: float
      - is_flagged: bool  (rule_flag OR model_score over threshold)
      - reason_code: str
    """
    out = features.copy()
    out["rule_flag"] = apply_rules(out)
    out["model_score"] = score_with_model(model, out)
    out["reason_code"] = rule_reason_codes(out)

    model_flag = out["model_score"] >= model_score_threshold
    out.loc[model_flag & (out["reason_code"] == ""), "reason_code"] = "model_anomaly"

    out["is_flagged"] = out["rule_flag"] | model_flag
    return out


def compute_model_threshold(scores: pd.Series, target_flag_rate: float = 0.02) -> float:
    """
    Picks a model_score threshold that flags roughly `target_flag_rate`
    of the given score distribution. Used both when calibrating on
    historical data and inside the benchmark script.
    """
    return float(np.quantile(scores, 1 - target_flag_rate))
