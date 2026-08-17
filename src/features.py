"""
Feature engineering, expressed as plain pandas so it is trivially unit
testable (tests/test_features.py) and reusable by the offline benchmark
(scripts/benchmark_evaluation.py).

The Structured Streaming job (src/streaming_processor.py) computes the
*same* features using Spark's native windowed aggregations, because
Structured Streaming needs watermarking and stateful groupBy that don't
map cleanly onto a pandas rolling window. The two implementations are
covered by tests/test_feature_parity.py, which checks they agree on a
shared batch of data — a real, common failure mode in streaming systems
is the streaming feature logic silently drifting from the offline
version it was validated against.
"""

from __future__ import annotations

import pandas as pd


def add_windowed_features(transactions: pd.DataFrame, window_minutes: int = 5) -> pd.DataFrame:
    """
    Adds sliding-window behavioral features per account, computed as of
    each transaction's own event_time (no look-ahead).

    Input columns required: account_id, merchant_id, amount, event_time
    (event_time must be a pandas datetime64 column).
    """
    df = transactions.sort_values(["account_id", "event_time"]).copy()
    window = pd.Timedelta(minutes=window_minutes)

    txn_count = []
    amount_sum = []
    amount_avg = []
    amount_zscore = []
    distinct_merchants = []
    time_since_prev = []

    for account_id, group in df.groupby("account_id", sort=False):
        group = group.reset_index(drop=True)
        times = group["event_time"]
        amounts = group["amount"]
        merchants = group["merchant_id"]

        prev_time = None
        for i in range(len(group)):
            t = times.iloc[i]
            window_mask = (times <= t) & (times > t - window)
            window_amounts = amounts[window_mask]
            window_merchants = merchants[window_mask]

            txn_count.append(int(window_mask.sum()))
            amount_sum.append(float(window_amounts.sum()))
            avg = float(window_amounts.mean()) if len(window_amounts) else 0.0
            amount_avg.append(avg)

            std = float(window_amounts.std(ddof=0)) if len(window_amounts) > 1 else 0.0
            z = (amounts.iloc[i] - avg) / std if std > 1e-9 else 0.0
            amount_zscore.append(z)

            distinct_merchants.append(int(window_merchants.nunique()))

            if prev_time is None:
                time_since_prev.append(float("inf"))
            else:
                time_since_prev.append((t - prev_time).total_seconds())
            prev_time = t

    df["txn_count_5m"] = txn_count
    df["amount_sum_5m"] = amount_sum
    df["amount_avg_5m"] = amount_avg
    df["amount_zscore_5m"] = amount_zscore
    df["distinct_merchants_5m"] = distinct_merchants
    df["time_since_prev_txn_sec"] = time_since_prev

    # First-ever transaction for an account has no "previous" — treat as
    # a neutral, non-suspicious gap rather than infinity so it doesn't
    # break downstream numeric comparisons.
    df["time_since_prev_txn_sec"] = df["time_since_prev_txn_sec"].replace(
        float("inf"), 999_999.0
    )

    return df
