"""Evaluate stable and canary on the same requests, without fraud labels."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass

import httpx
import numpy as np
from scipy.stats import binomtest, ks_2samp, wilcoxon
from app.observations import recent


@dataclass
class Observation:
    status: int
    latency: float
    score: float | None
    flagged: bool | None

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300 and self.score is not None and self.flagged is not None


def mcnemar_pvalue(only_canary: int, only_stable: int, alternative: str = "greater") -> float:
    """Exact McNemar test on the discordant pairs of a paired yes/no outcome.

    Requests where stable and canary agree say nothing about which is worse.
    If both revisions were equally likely to produce the outcome, each
    disagreement would go either way with probability 1/2.
    """
    if only_canary + only_stable == 0:
        return 1.0
    return float(binomtest(only_canary, only_canary + only_stable, 0.5, alternative=alternative).pvalue)


def signed_rank_pvalue(differences: list[float]) -> float:
    """One-sided Wilcoxon signed-rank p-value that the differences are typically positive."""
    if not any(differences):
        return 1.0
    return float(wilcoxon(differences, alternative="greater").pvalue)


def _decide(effect: bool, pvalue: float, alpha: float) -> bool | None:
    """A check fails only on a difference that is both large and significant; a large
    difference without enough evidence yet is inconclusive (None) and the judge waits."""
    if not effect:
        return True
    return False if pvalue < alpha else None


def judge(stable: list[Observation], canary: list[Observation], minimum: int = 30,
          error_alpha: float = 0.05, min_error_delta: float = 0.02, max_error_ceiling: float = 0.25,
          latency_alpha: float = 0.01, latency_ratio: float = 1.5, min_latency_delta: float = 0.005,
          flag_alpha: float = 0.05, max_flag_delta: float = 0.15,
          min_ks_pvalue: float = 0.01, score_resolution: float = 0.01) -> dict:
    """Return pass, fail, or wait; every observation pair must represent the same request.

    Each check compares the canary with the stable revision on the same requests
    and fails only when the difference is both practically large (effect size)
    and unlikely to be chance (paired significance test).
    """
    if len(stable) != len(canary):
        raise ValueError("Stable and canary observations must be paired")
    if len(stable) < minimum:
        return {"result": "wait", "reason": "insufficient requests", "requests": len(stable)}
    error_rate = sum(not o.ok for o in canary) / len(canary)
    stable_error_rate = sum(not o.ok for o in stable) / len(stable)
    # Errors: exact McNemar on requests where exactly one revision failed. A
    # request both revisions fail is bad input, not evidence against the canary.
    only_canary_failed = sum(s.ok and not c.ok for s, c in zip(stable, canary))
    only_stable_failed = sum(c.ok and not s.ok for s, c in zip(stable, canary))
    error_pvalue = mcnemar_pvalue(only_canary_failed, only_stable_failed)
    errors = {"error_rate": error_rate, "stable_error_rate": stable_error_rate,
              "only_canary_failed": only_canary_failed, "only_stable_failed": only_stable_failed,
              "error_pvalue": error_pvalue}
    if error_rate > max_error_ceiling:
        # Safety net: a canary failing this often is stopped without waiting for a test.
        return {"result": "fail", "reason": "canary error rate above ceiling", **errors}
    error_check = _decide(error_rate - stable_error_rate >= min_error_delta, error_pvalue, error_alpha)
    if error_check is False:
        return {"result": "fail", "reason": "canary error rate", "checks": {"errors": False}, **errors}
    pairs = [(a, b) for a, b in zip(stable, canary) if a.ok and b.ok]
    if len(pairs) < minimum:
        return {"result": "wait", "reason": "insufficient successful pairs", "requests": len(pairs)}
    a, b = zip(*pairs)
    stable_latency = np.array([o.latency for o in a])
    canary_latency = np.array([o.latency for o in b])
    median_stable, median_canary = float(np.median(stable_latency)), float(np.median(canary_latency))
    # Latency: one-sided Wilcoxon signed-rank on per-request differences. Ranks
    # keep one slow outlier from deciding the outcome, as it can for a p95.
    latency_pvalue = signed_rank_pvalue((canary_latency - stable_latency).tolist())
    latency_check = _decide(median_canary >= median_stable * latency_ratio
                            and median_canary - median_stable >= min_latency_delta, latency_pvalue, latency_alpha)
    # Flag rate: two-sided exact McNemar on requests only one revision flags.
    only_canary_flagged = sum(c.flagged and not s.flagged for s, c in pairs)
    only_stable_flagged = sum(s.flagged and not c.flagged for s, c in pairs)
    flag_delta = abs(only_canary_flagged - only_stable_flagged) / len(pairs)
    flag_pvalue = mcnemar_pvalue(only_canary_flagged, only_stable_flagged, alternative="two-sided")
    flag_check = _decide(flag_delta > max_flag_delta, flag_pvalue, flag_alpha)
    # Most fraud scores are close to zero. KS is rank-based, so a harmless shift
    # from 0.001 to 0.002 on every request would look like a complete change.
    # Comparing at a practical resolution keeps the test sensitive to wild
    # changes while ignoring differences below one percentage point.
    quantize = lambda scores: np.round(np.asarray(scores, dtype=float) / score_resolution) * score_resolution
    ks_pvalue = float(ks_2samp(quantize([o.score for o in a]), quantize([o.score for o in b]), method="asymp").pvalue)
    checks = {"errors": error_check, "latency": latency_check, "flag_rate": flag_check,
              "score_distribution": bool(ks_pvalue >= min_ks_pvalue)}
    inconclusive = [name for name, passed in checks.items() if passed is None]
    if any(passed is False for passed in checks.values()):
        result = {"result": "fail"}
    elif inconclusive:
        result = {"result": "wait", "reason": "large difference, not yet significant: " + ", ".join(inconclusive)}
    else:
        result = {"result": "pass"}
    return {**result, "checks": checks, "requests": len(pairs), **errors,
            "median_latency_stable": median_stable, "median_latency_canary": median_canary,
            "latency_pvalue": latency_pvalue,
            "p95_stable": float(np.percentile(stable_latency, 95)), "p95_canary": float(np.percentile(canary_latency, 95)),
            "flag_rate_delta": float(flag_delta), "flag_pvalue": flag_pvalue, "ks_pvalue": ks_pvalue}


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
