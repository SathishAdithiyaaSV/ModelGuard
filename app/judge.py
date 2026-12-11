"""Evaluate stable and canary on the same requests, without fraud labels."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass

import httpx
import numpy as np
from scipy.stats import ks_2samp
from app.observations import recent


@dataclass
class Observation:
    status: int
    latency: float
    score: float | None
    flagged: bool | None


def judge(stable: list[Observation], canary: list[Observation], minimum: int = 30,
          max_errors: float = 0.05, latency_ratio: float = 2.0,
          max_flag_delta: float = 0.15, min_ks_pvalue: float = 0.01, score_resolution: float = 0.01) -> dict:
    """Return pass, fail, or wait; every observation pair must represent the same request."""
    if len(stable) != len(canary):
        raise ValueError("Stable and canary observations must be paired")
    if len(stable) < minimum:
        return {"result": "wait", "reason": "insufficient requests", "requests": len(stable)}
    error_rate = sum(o.status < 200 or o.status >= 300 or o.score is None or o.flagged is None for o in canary) / len(canary)
    pairs = [(a, b) for a, b in zip(stable, canary) if a.status == b.status == 200 and a.score is not None and b.score is not None and a.flagged is not None and b.flagged is not None]
    if error_rate > max_errors:
        return {"result": "fail", "reason": "canary error rate", "error_rate": error_rate}
    if len(pairs) < minimum:
        return {"result": "wait", "reason": "insufficient successful pairs", "requests": len(pairs)}
    a, b = zip(*pairs)
    p95_stable = float(np.percentile([o.latency for o in a], 95))
    p95_canary = float(np.percentile([o.latency for o in b], 95))
    flag_delta = abs(np.mean([o.flagged for o in a]) - np.mean([o.flagged for o in b]))
    # Most fraud scores are close to zero. KS is rank-based, so a harmless shift
    # from 0.001 to 0.002 on every request would look like a complete change.
    # Comparing at a practical resolution keeps the test sensitive to wild
    # changes while ignoring differences below one percentage point.
    quantize = lambda scores: np.round(np.asarray(scores, dtype=float) / score_resolution) * score_resolution
    ks_pvalue = float(ks_2samp(quantize([o.score for o in a]), quantize([o.score for o in b]), method="asymp").pvalue)
    checks = {"latency": bool(p95_canary <= max(p95_stable * latency_ratio, 0.005)),
              "flag_rate": bool(flag_delta <= max_flag_delta), "score_distribution": bool(ks_pvalue >= min_ks_pvalue)}
    return {"result": "pass" if all(checks.values()) else "fail", "checks": checks,
            "requests": len(pairs), "error_rate": error_rate, "p95_stable": p95_stable,
            "p95_canary": p95_canary, "flag_rate_delta": float(flag_delta), "ks_pvalue": ks_pvalue}


def sample(client: httpx.Client, url: str, payload: dict) -> Observation:
    started = time.perf_counter()
    try:
        response = client.post(url.rstrip("/") + "/predict", json=payload, headers={"X-ModelGuard-Shadow": "1"})
        body = response.json()
        return Observation(response.status_code, time.perf_counter() - started,
                           body.get("fraud_probability"), body.get("is_fraud"))
    except (httpx.HTTPError, ValueError):
        return Observation(0, time.perf_counter() - started, None, None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare stable and canary using JSON Lines transactions")
    parser.add_argument("--stable", required=True)
    parser.add_argument("--canary", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="JSON Lines file with one API transaction per line")
    source.add_argument("--database", help="Shared request sample database; wait for new live requests")
    parser.add_argument("--minimum", type=int, default=30)
    parser.add_argument("--interval", type=float, default=10)
    args = parser.parse_args()
    if args.minimum < 1 or args.interval <= 0:
        parser.error("minimum and interval must be positive")
    def evaluate(payloads):
        stable, canary = [], []
        with httpx.Client(timeout=5) as client:
            for payload in payloads:
                stable.append(sample(client, args.stable, payload))
                canary.append(sample(client, args.canary, payload))
        return judge(stable, canary, minimum=args.minimum)

    if args.database:
        # Keep collecting live requests until the judge can decide; the
        # AnalysisTemplate's activeDeadlineSeconds bounds the total wait.
        started = time.time()
        while True:
            payloads = recent(args.database, since=started)
            if len(payloads) < args.minimum:
                print(f"Waiting for live requests: {len(payloads)}/{args.minimum}", flush=True)
            else:
                result = evaluate(payloads)
                if result["result"] != "wait":
                    break
                print(f"Judge needs more data: {result['reason']} ({result['requests']})", flush=True)
            time.sleep(args.interval)
    else:
        with open(args.input, encoding="utf-8") as source_file:
            result = evaluate([json.loads(line) for line in source_file if line.strip()])
    result["canary_url"], result["stable_url"] = args.canary, args.stable
    print(json.dumps(result, indent=2))
    raise SystemExit({"pass": 0, "fail": 1, "wait": 2}[result["result"]])


if __name__ == "__main__":
    main()
