import os
import sys
from datetime import datetime, timedelta

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from features import add_windowed_features  # noqa: E402


def make_txn(account_id: str, minutes_offset: float, amount: float, merchant_id: str = "m1") -> dict:
    base = datetime(2026, 1, 1, 12, 0, 0)
    return {
        "account_id": account_id,
        "merchant_id": merchant_id,
        "amount": amount,
        "event_time": base + timedelta(minutes=minutes_offset),
    }


class TestWindowedCounts:
    def test_single_transaction_has_count_one(self):
        df = pd.DataFrame([make_txn("a1", 0, 50.0)])
        out = add_windowed_features(df)
        assert out.iloc[0]["txn_count_5m"] == 1

    def test_transactions_outside_window_are_excluded(self):
        df = pd.DataFrame([
            make_txn("a1", 0, 50.0),
            make_txn("a1", 10, 60.0),  # 10 min later — outside the 5-min window
        ])
        out = add_windowed_features(df, window_minutes=5)
        second_row = out.iloc[1]
        assert second_row["txn_count_5m"] == 1  # only itself, the first has aged out

    def test_transactions_inside_window_are_included(self):
        df = pd.DataFrame([
            make_txn("a1", 0, 50.0),
            make_txn("a1", 2, 60.0),
            make_txn("a1", 4, 70.0),
        ])
        out = add_windowed_features(df, window_minutes=5)
        last_row = out.iloc[-1]
        assert last_row["txn_count_5m"] == 3

    def test_no_lookahead_future_transactions_dont_count(self):
        df = pd.DataFrame([
            make_txn("a1", 0, 50.0),
            make_txn("a1", 4, 999.0),
        ])
        out = add_windowed_features(df, window_minutes=5)
        first_row = out.iloc[0]
        # The first transaction must only see itself, never the one after it.
        assert first_row["txn_count_5m"] == 1


class TestAccountIsolation:
    def test_different_accounts_dont_share_window_state(self):
        df = pd.DataFrame([
            make_txn("a1", 0, 50.0),
            make_txn("a2", 1, 60.0),
            make_txn("a1", 2, 70.0),
        ])
        out = add_windowed_features(df, window_minutes=5)
        a1_last = out[out["account_id"] == "a1"].iloc[-1]
        assert a1_last["txn_count_5m"] == 2  # only a1's own transactions


class TestDistinctMerchants:
    def test_same_merchant_repeated_counts_once(self):
        df = pd.DataFrame([
            make_txn("a1", 0, 50.0, merchant_id="m1"),
            make_txn("a1", 1, 60.0, merchant_id="m1"),
        ])
        out = add_windowed_features(df, window_minutes=5)
        assert out.iloc[-1]["distinct_merchants_5m"] == 1

    def test_different_merchants_counted_separately(self):
        df = pd.DataFrame([
            make_txn("a1", 0, 50.0, merchant_id="m1"),
            make_txn("a1", 1, 60.0, merchant_id="m2"),
            make_txn("a1", 2, 70.0, merchant_id="m3"),
        ])
        out = add_windowed_features(df, window_minutes=5)
        assert out.iloc[-1]["distinct_merchants_5m"] == 3


class TestTimeSincePrevious:
    def test_first_transaction_gets_sentinel_value(self):
        df = pd.DataFrame([make_txn("a1", 0, 50.0)])
        out = add_windowed_features(df)
        assert out.iloc[0]["time_since_prev_txn_sec"] == 999_999.0

    def test_gap_is_computed_correctly_in_seconds(self):
        df = pd.DataFrame([
            make_txn("a1", 0, 50.0),
            make_txn("a1", 1, 60.0),  # 1 minute = 60 seconds later
        ])
        out = add_windowed_features(df)
        assert out.iloc[-1]["time_since_prev_txn_sec"] == pytest.approx(60.0)


class TestAmountZscore:
    def test_zscore_is_zero_when_no_variance(self):
        df = pd.DataFrame([
            make_txn("a1", 0, 50.0),
            make_txn("a1", 1, 50.0),
        ])
        out = add_windowed_features(df)
        assert out.iloc[-1]["amount_zscore_5m"] == 0.0

    def test_outlier_amount_produces_large_zscore(self):
        df = pd.DataFrame([
            make_txn("a1", 0, 50.0),
            make_txn("a1", 1, 55.0),
            make_txn("a1", 2, 45.0),
            make_txn("a1", 3, 52.0),
            make_txn("a1", 4, 48.0),
            make_txn("a1", 4.5, 5000.0),  # wildly larger than the rest
        ])
        out = add_windowed_features(df, window_minutes=10)
        # With more baseline points established before the outlier, its
        # z-score should clearly separate it from normal spend (a lone
        # outlier's z-score within its own small sample is statistically
        # bounded by ~sqrt(n-1), so this needs enough prior data points
        # to be meaningful rather than an artifact of a tiny window).
        assert abs(out.iloc[-1]["amount_zscore_5m"]) > 2.0


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
