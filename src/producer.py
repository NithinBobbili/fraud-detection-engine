#!/usr/bin/env python3
"""
Replays a JSON-lines transaction file onto a Kafka topic, simulating a
live feed. Used for local development against the docker-compose Kafka
cluster (see README "Quickstart").

Usage:
    python src/producer.py --file data/transactions.json --topic transactions \
        --bootstrap-servers localhost:9092 --speed 200
"""

from __future__ import annotations

import argparse
import json
import time

from kafka import KafkaProducer

from schema import TRANSACTIONS_TOPIC


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default="data/transactions.json")
    parser.add_argument("--topic", default=TRANSACTIONS_TOPIC)
    parser.add_argument("--bootstrap-servers", default="localhost:9092")
    parser.add_argument(
        "--speed", type=float, default=200.0,
        help="Playback speed multiplier. 1.0 replays at original wall-clock "
             "pace; higher values compress the timeline for faster demos.",
    )
    args = parser.parse_args()

    producer = KafkaProducer(
        bootstrap_servers=args.bootstrap_servers,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda k: k.encode("utf-8") if k else None,
        linger_ms=20,
    )

    with open(args.file) as f:
        lines = [json.loads(line) for line in f if line.strip()]

    print(f"Replaying {len(lines)} events to topic '{args.topic}' "
          f"at {args.speed}x speed...")

    prev_time = None
    sent = 0
    for event in lines:
        cur_time = event["event_time"]
        if prev_time is not None:
            # Sleep proportionally to the real gap between events, scaled
            # by --speed, so the stream has realistic (if compressed) burstiness
            # instead of firing every event at a flat interval.
            from datetime import datetime
            gap = (
                datetime.fromisoformat(cur_time) - datetime.fromisoformat(prev_time)
            ).total_seconds()
            sleep_for = max(0.0, gap / args.speed)
            time.sleep(min(sleep_for, 2.0))  # cap so a data gap doesn't stall the demo
        prev_time = cur_time

        producer.send(args.topic, key=event["account_id"], value=event)
        sent += 1
        if sent % 500 == 0:
            print(f"  ...sent {sent}/{len(lines)}")

    producer.flush()
    print(f"Done. Sent {sent} events.")


if __name__ == "__main__":
    main()
