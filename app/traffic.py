"""Generate valid API requests from real SynCCFD output: the simulated payment system.

Bounded mode (--count N) sends N requests. Continuous mode (--count 0) cycles
through the simulated transactions until --duration elapses (0 = forever) and
is what the in-cluster generator Deployment runs. Defaults come from
TRAFFIC_* environment variables so the Deployment can be reconfigured with
`kubectl set env` to simulate drift, new input patterns or a load spike.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
import threading
import time

import httpx
import numpy as np

from app.train import generate_transactions

UNSEEN_CHANNEL = "WALLET"
LIVE_SEED = 43


def to_payload(row) -> dict:
    return {
        "tx_amount": float(row.TX_AMOUNT), "tx_type": row.TX_TYPE,
        "tx_datetime": row.TX_DATETIME.isoformat(), "terminal_id": int(row.TERMINAL_ID),
        "merchant_id": int(row.MERCHANT_ID), "bill_lat": float(row.TX_BILL_LAT),
        "bill_long": float(row.TX_BILL_LONG), "term_lat": float(row.TX_TERM_LAT),
        "term_long": float(row.TX_TERM_LONG), "shipp_lat": float(row.TX_SHIPP_LAT),
        "shipp_long": float(row.TX_SHIPP_LONG),
    }


def apply_scenario(payload: dict, amount_multiplier: float, anomaly_rate: float, rng: random.Random) -> dict:
    """Shift amounts (drift) and optionally emit new live patterns the training data never had."""
    payload = dict(payload, tx_amount=payload["tx_amount"] * amount_multiplier)
    if anomaly_rate and rng.random() < anomaly_rate:
        if rng.random() < 0.5:
            payload.pop("shipp_lat")
            payload.pop("shipp_long")
        else:
            payload["tx_type"] = UNSEEN_CHANNEL
    return payload


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.sent = self.ok = self.failed = 0
        self.latencies: list[float] = []
        self.started = time.monotonic()

    def add(self, ok: bool, latency: float):
        with self.lock:
            self.sent += 1
            self.ok += ok
            self.failed += not ok
            self.latencies.append(latency)
            if len(self.latencies) > 50000:
                del self.latencies[:25000]

    def snapshot(self, reset: bool = False) -> dict:
        with self.lock:
            elapsed = time.monotonic() - self.started
            result = {"sent": self.sent, "ok": self.ok, "failed": self.failed, "elapsed_seconds": round(elapsed, 2),
                      "throughput_rps": round(self.ok / elapsed, 2) if elapsed else 0.0,
                      "p95_latency_seconds": round(float(np.percentile(self.latencies, 95)), 4) if self.latencies else None}
            if reset:
                self.__init__()
            return result


def env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def main():
    parser = argparse.ArgumentParser(description="Generate or send SynCCFD transactions")
    parser.add_argument("--output", help="Write API transactions as JSON Lines")
    parser.add_argument("--url", default=os.getenv("TRAFFIC_URL"), help="Send transactions to the given API base URL")
    parser.add_argument("--count", type=int, default=100, help="Requests to send; 0 means continuous")
    parser.add_argument("--duration", type=float, default=env_float("TRAFFIC_DURATION", 0), help="Stop continuous mode after this many seconds; 0 means never")
    parser.add_argument("--interval", type=float, default=0.0, help="Sleep between requests of one worker")
    parser.add_argument("--rate", type=float, default=env_float("TRAFFIC_RATE", 0), help="Target total requests per second; 0 means unthrottled")
    parser.add_argument("--workers", type=int, default=int(env_float("TRAFFIC_WORKERS", 1)))
    parser.add_argument("--amount-multiplier", type=float, default=env_float("TRAFFIC_AMOUNT_MULTIPLIER", 1.0))
    parser.add_argument("--anomaly-rate", type=float, default=env_float("TRAFFIC_ANOMALY_RATE", 0.0),
                        help="Fraction of requests with missing shipping fields or an unseen channel")
    parser.add_argument("--report-every", type=float, default=60.0, help="Continuous mode: seconds between progress lines")
    parser.add_argument("--summary", action="store_true", help="Print a JSON throughput summary at the end")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if not args.output and not args.url:
        parser.error("provide --output, --url, or both")
    if args.count < 0 or args.interval < 0 or args.amount_multiplier <= 0 or args.rate < 0 or args.workers < 1 or not 0 <= args.anomaly_rate <= 1:
        parser.error("count, interval and rate must be nonnegative; workers and amount multiplier positive; anomaly rate in [0, 1]")
    if args.output and args.count == 0:
        parser.error("--output requires a bounded --count")
    # Same simulated population as training (customers and terminals), but an
    # independent seed: live transactions the model has never seen. A smaller
    # population would differ in terminal geography and look like drift; ten
    # days keep the generator's memory small on the demo cluster.
    data = generate_transactions(n_customers=500, n_terminals=750, days=10, random_state=LIVE_SEED)
    if args.count > len(data):
        parser.error(f"simulation produced only {len(data)} transactions")
    rows = data.head(args.count).itertuples(index=False) if args.count else itertools.cycle(list(data.itertuples(index=False)))
    rng = random.Random(args.seed)
    source_lock = threading.Lock()
    deadline = time.monotonic() + args.duration if args.duration else None
    stats = Stats()
    output = open(args.output, "w", encoding="utf-8") if args.output else None
    per_worker_interval = args.workers / args.rate if args.rate else 0.0

    def next_payload():
        with source_lock:
            if deadline and time.monotonic() >= deadline:
                return None
            row = next(rows, None)
            if row is None:
                return None
            payload = apply_scenario(to_payload(row), args.amount_multiplier, args.anomaly_rate, rng)
            if output:
                output.write(json.dumps(payload) + "\n")
            return payload

    def worker():
        # A fresh connection per request lets Kubernetes Services spread the
        # generator's traffic across stable and canary endpoints.
        with httpx.Client(timeout=5, headers={"Connection": "close"}) as client:
            while (payload := next_payload()) is not None:
                started = time.monotonic()
                if args.url:
                    try:
                        response = client.post(args.url.rstrip("/") + "/predict", json=payload)
                        response.raise_for_status()
                        stats.add(True, time.monotonic() - started)
                    except httpx.HTTPError as error:
                        stats.add(False, time.monotonic() - started)
                        if args.count:
                            print(f"Request failed: {type(error).__name__}", file=sys.stderr, flush=True)
                pause = max(args.interval, per_worker_interval - (time.monotonic() - started))
                if pause > 0:
                    time.sleep(pause)

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    try:
        for thread in threads:
            thread.start()
        last_report = time.monotonic()
        while any(thread.is_alive() for thread in threads):
            time.sleep(0.5)
            if not args.count and time.monotonic() - last_report >= args.report_every:
                print(json.dumps({"event": "traffic_progress", "amount_multiplier": args.amount_multiplier,
                                  "anomaly_rate": args.anomaly_rate, **stats.snapshot(reset=True)}), flush=True)
                last_report = time.monotonic()
    finally:
        if output:
            output.close()
    summary = stats.snapshot()
    if args.summary:
        print(json.dumps({"event": "traffic_summary", "workers": args.workers, **summary}), flush=True)
    if args.count and summary["failed"]:
        raise SystemExit(f"{summary['failed']} of {summary['sent']} traffic requests failed")


if __name__ == "__main__":
    main()
