"""Generate valid API requests from real SynCCFD output."""

import argparse
import json
import sys
import time

import httpx

from app.train import generate_transactions


def to_payload(row) -> dict:
    return {
        "tx_amount": float(row.TX_AMOUNT), "tx_type": row.TX_TYPE,
        "tx_datetime": row.TX_DATETIME.isoformat(), "terminal_id": int(row.TERMINAL_ID),
        "merchant_id": int(row.MERCHANT_ID), "bill_lat": float(row.TX_BILL_LAT),
        "bill_long": float(row.TX_BILL_LONG), "term_lat": float(row.TX_TERM_LAT),
        "term_long": float(row.TX_TERM_LONG), "shipp_lat": float(row.TX_SHIPP_LAT),
        "shipp_long": float(row.TX_SHIPP_LONG),
    }


def main():
    parser = argparse.ArgumentParser(description="Generate or send SynCCFD transactions")
    parser.add_argument("--output", help="Write API transactions as JSON Lines")
    parser.add_argument("--url", help="Send transactions to the given API base URL")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--interval", type=float, default=0.0)
    parser.add_argument("--amount-multiplier", type=float, default=1.0)
    args = parser.parse_args()
    if not args.output and not args.url:
        parser.error("provide --output, --url, or both")
    if args.count < 1 or args.interval < 0 or args.amount_multiplier <= 0:
        parser.error("count and amount multiplier must be positive; interval must be nonnegative")
    data = generate_transactions(n_customers=150, n_terminals=250, days=20)
    if args.count > len(data):
        parser.error(f"simulation produced only {len(data)} transactions")
    output = open(args.output, "w", encoding="utf-8") if args.output else None
    failures = 0
    try:
        # A fresh connection per request allows Kubernetes Services to distribute
        # the generator's traffic across stable and canary endpoints.
        with httpx.Client(timeout=5, headers={"Connection": "close"}) as client:
            for row in data.head(args.count).itertuples(index=False):
                payload = to_payload(row)
                payload["tx_amount"] *= args.amount_multiplier
                if output:
                    output.write(json.dumps(payload) + "\n")
                if args.url:
                    try:
                        response = client.post(args.url.rstrip("/") + "/predict", json=payload)
                        response.raise_for_status()
                    except httpx.HTTPError as error:
                        failures += 1
                        print(f"Request failed: {type(error).__name__}", file=sys.stderr, flush=True)
                if args.interval:
                    time.sleep(args.interval)
    finally:
        if output:
            output.close()
    if failures:
        raise SystemExit(f"{failures} of {args.count} traffic requests failed")


if __name__ == "__main__":
    main()
