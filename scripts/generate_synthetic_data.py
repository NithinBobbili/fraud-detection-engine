#!/usr/bin/env python3
"""
Generates synthetic transaction data with injected fraud patterns.

There is no public dataset of real transactions with real fraud
labels (for obvious reasons), so every fraud-detection portfolio
project needs a synthetic generator. This one is written to be
honest about that: labels are named `is_fraud_synthetic_label`
throughout the codebase, never just `is_fraud`, so nobody mistakes
this for validation against real-world ground truth.

Usage:
    python scripts/generate_synthetic_data.py --accounts 500 --days 3 \
        --out data/transactions.json
"""

from __future__ import annotations

import argparse
import json
import random
import uuid
from datetime import datetime, timedelta, timezone

MERCHANT_CATEGORIES = [
    "grocery", "restaurant", "gas_station", "electronics", "travel",
    "utilities", "pharmacy", "clothing", "entertainment", "online_retail",
]
CHANNELS = ["card_present", "ecom", "atm"]


def random_time(start: datetime, end: datetime) -> datetime:
    delta = end - start
    return start + timedelta(seconds=random.uniform(0, delta.total_seconds()))


def gen_normal_transaction(account_id: str, t: datetime) -> dict:
    category = random.choice(MERCHANT_CATEGORIES)
    amount = {
        "grocery": random.uniform(15, 180),
        "restaurant": random.uniform(10, 120),
        "gas_station": random.uniform(20, 90),
        "electronics": random.uniform(50, 900),
        "travel": random.uniform(80, 1200),
        "utilities": random.uniform(40, 300),
        "pharmacy": random.uniform(8, 150),
        "clothing": random.uniform(20, 250),
        "entertainment": random.uniform(10, 100),
        "online_retail": random.uniform(15, 400),
    }[category]

    return {
        "transaction_id": str(uuid.uuid4()),
        "account_id": account_id,
        "merchant_id": f"merch_{random.randint(1, 4000)}",
        "merchant_category": category,
        "amount": round(amount, 2),
        "currency": "USD",
        "event_time": t.isoformat(),
        "lat": round(random.uniform(25.0, 49.0), 4),
        "lon": round(random.uniform(-124.0, -67.0), 4),
        "device_id": f"device_{random.randint(1, 3)}_{account_id}",
        "channel": random.choices(CHANNELS, weights=[0.55, 0.4, 0.05])[0],
        "is_fraud_synthetic_label": False,
    }


def gen_card_testing_burst(account_id: str, start_t: datetime) -> list[dict]:
    """Fraud pattern: many small transactions across many merchants, seconds apart."""
    events = []
    t = start_t
    for _ in range(random.randint(6, 14)):
        t += timedelta(seconds=random.uniform(1, 3))
        e = gen_normal_transaction(account_id, t)
        e["amount"] = round(random.uniform(1.0, 5.0), 2)
        e["merchant_category"] = "online_retail"
        e["channel"] = "ecom"
        e["is_fraud_synthetic_label"] = True
        events.append(e)
    return events


def gen_amount_outlier(account_id: str, t: datetime) -> dict:
    """Fraud pattern: a single transaction far outside the account's normal spend."""
    e = gen_normal_transaction(account_id, t)
    e["amount"] = round(random.uniform(2500, 9000), 2)
    e["merchant_category"] = "electronics"
    e["is_fraud_synthetic_label"] = True
    return e


def gen_merchant_spray(account_id: str, start_t: datetime) -> list[dict]:
    """Fraud pattern: rapid purchases across many distinct merchants (stolen card being 'tested' at scale)."""
    events = []
    t = start_t
    for _ in range(random.randint(5, 9)):
        t += timedelta(seconds=random.uniform(10, 40))
        e = gen_normal_transaction(account_id, t)
        e["amount"] = round(random.uniform(20, 200), 2)
        e["is_fraud_synthetic_label"] = True
        events.append(e)
    return events


def generate(num_accounts: int, days: int, fraud_rate: float, seed: int) -> list[dict]:
    random.seed(seed)
    accounts = [f"acct_{i:05d}" for i in range(num_accounts)]
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)

    events: list[dict] = []
    for account_id in accounts:
        # Baseline behavior: a handful of ordinary transactions per account.
        for _ in range(random.randint(8, 40)):
            events.append(gen_normal_transaction(account_id, random_time(start, end)))

        # Inject a fraud scenario onto a subset of accounts.
        if random.random() < fraud_rate:
            pattern = random.choice(["card_testing", "amount_outlier", "merchant_spray"])
            burst_start = random_time(start, end)
            if pattern == "card_testing":
                events.extend(gen_card_testing_burst(account_id, burst_start))
            elif pattern == "amount_outlier":
                events.append(gen_amount_outlier(account_id, burst_start))
            else:
                events.extend(gen_merchant_spray(account_id, burst_start))

    events.sort(key=lambda e: e["event_time"])
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accounts", type=int, default=500)
    parser.add_argument("--days", type=int, default=3)
    parser.add_argument("--fraud-rate", type=float, default=0.06,
                         help="Fraction of accounts that get a fraud scenario injected.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="data/transactions.json")
    args = parser.parse_args()

    events = generate(args.accounts, args.days, args.fraud_rate, args.seed)

    with open(args.out, "w") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")

    n_fraud = sum(1 for e in events if e["is_fraud_synthetic_label"])
    print(f"Wrote {len(events)} events ({n_fraud} labeled fraud, "
          f"{n_fraud / len(events):.2%}) to {args.out}")


if __name__ == "__main__":
    main()
