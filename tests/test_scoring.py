import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from scoring import apply_rules, rule_reason_codes, RULE_THRESHOLDS  # noqa: E402


def make_features(**overrides) -> pd.DataFrame:
    base = {
        "amount_zscore_5m": 0.0,
        "txn_count_5m": 1,
        "distinct_merchants_5m": 1,
        "time_since_prev_txn_sec": 3600.0,
    }
    base.update(overrides)
    return pd.DataFrame([base])


class TestAmountOutlierRule:
    def test_normal_amount_not_flagged(self):
        features = make_features(amount_zscore_5m=1.2)
        assert not apply_rules(features).iloc[0]

    def test_extreme_amount_is_flagged(self):
        features = make_features(amount_zscore_5m=4.0)
        assert apply_rules(features).iloc[0]

    def test_negative_zscore_uses_absolute_value(self):
        features = make_features(amount_zscore_5m=-4.0)
        assert apply_rules(features).iloc[0]

    def test_threshold_boundary_is_inclusive(self):
        features = make_features(amount_zscore_5m=RULE_THRESHOLDS["high_amount_zscore"])
        assert apply_rules(features).iloc[0]


class TestVelocityRule:
    def test_low_txn_count_not_flagged(self):
        features = make_features(txn_count_5m=3)
        assert not apply_rules(features).iloc[0]

    def test_high_txn_count_is_flagged(self):
        features = make_features(txn_count_5m=10)
        assert apply_rules(features).iloc[0]


class TestMerchantSprayRule:
    def test_few_merchants_not_flagged(self):
        features = make_features(distinct_merchants_5m=2)
        assert not apply_rules(features).iloc[0]

    def test_many_distinct_merchants_is_flagged(self):
        features = make_features(distinct_merchants_5m=6)
        assert apply_rules(features).iloc[0]


class TestRapidRepeatRule:
    def test_normal_gap_not_flagged(self):
        features = make_features(time_since_prev_txn_sec=120.0)
        assert not apply_rules(features).iloc[0]

    def test_near_instant_repeat_is_flagged(self):
        features = make_features(time_since_prev_txn_sec=1.0)
        assert apply_rules(features).iloc[0]

    def test_first_ever_transaction_not_flagged_by_this_rule(self):
        # time_since_prev_txn_sec is set to a large sentinel for an
        # account's first transaction (see features.py) — must not be
        # mistaken for a rapid repeat.
        features = make_features(time_since_prev_txn_sec=999_999.0)
        assert not apply_rules(features).iloc[0]


class TestReasonCodes:
    def test_no_rules_fired_gives_empty_reason(self):
        features = make_features()
        reasons = rule_reason_codes(features)
        assert reasons.iloc[0] == ""

    def test_multiple_rules_fired_are_all_listed(self):
        features = make_features(amount_zscore_5m=5.0, txn_count_5m=10)
        reasons = rule_reason_codes(features).iloc[0]
        assert "amount_outlier" in reasons
        assert "high_velocity" in reasons

    def test_single_rule_reason_is_named_correctly(self):
        features = make_features(distinct_merchants_5m=7)
        reasons = rule_reason_codes(features).iloc[0]
        assert reasons == "merchant_spray"


class TestMultipleRowsVectorized:
    def test_apply_rules_handles_a_batch(self):
        features = pd.DataFrame(
            [
                {"amount_zscore_5m": 0.5, "txn_count_5m": 1, "distinct_merchants_5m": 1, "time_since_prev_txn_sec": 500.0},
                {"amount_zscore_5m": 6.0, "txn_count_5m": 1, "distinct_merchants_5m": 1, "time_since_prev_txn_sec": 500.0},
                {"amount_zscore_5m": 0.1, "txn_count_5m": 12, "distinct_merchants_5m": 1, "time_since_prev_txn_sec": 500.0},
            ]
        )
        flags = apply_rules(features)
        assert list(flags) == [False, True, True]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
