"""Compare recent observable features with a stored training baseline."""

import argparse
import json

import pandas as pd
from scipy.stats import ks_2samp

from app.features import transaction_to_features

# IDs are nominal and a short time window has a deliberately narrow hour/day range.
DRIFT_FEATURES = ["TX_AMOUNT", "TX_TYPE_CNP", "BILL_TERM_DISTANCE_KM", "BILL_SHIPP_DISTANCE_KM"]


def compare(baseline: pd.DataFrame, recent: pd.DataFrame, minimum: int = 30,
            p_threshold: float = 0.01, min_statistic: float = 0.15) -> dict:
    # min_statistic is a practical effect size: independent samples of the
    # training population reach KS 0.08-0.09 on distance features, while the
    # demo's eightfold amount shift reaches about 0.6.
    if len(baseline) < minimum or len(recent) < minimum:
        return {"result": "wait", "reason": "insufficient samples"}
    results = {}
    # Bonferroni adjustment limits false alerts across the feature tests.
    for feature in DRIFT_FEATURES:
        left, right = baseline[feature].dropna(), recent[feature].dropna()
        if len(left) < minimum or len(right) < minimum:
            return {"result": "wait", "reason": f"insufficient values for {feature}"}
        ks = ks_2samp(left, right)
        results[feature] = {"statistic": float(ks.statistic), "pvalue": float(ks.pvalue),
                            "drifted": bool(ks.pvalue < p_threshold / len(DRIFT_FEATURES) and ks.statistic >= min_statistic)}
    return {"result": "drift" if any(v["drifted"] for v in results.values()) else "stable", "features": results}


def main():
    parser = argparse.ArgumentParser(description="Compare training features with recent JSON Lines requests")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--recent", required=True)
    args = parser.parse_args()
    with open(args.recent, encoding="utf-8") as source:
        recent = pd.DataFrame([transaction_to_features(json.loads(line)) for line in source if line.strip()])
    result = compare(pd.read_csv(args.baseline), recent)
    print(json.dumps(result, indent=2))
    raise SystemExit({"stable": 0, "drift": 1, "wait": 2}[result["result"]])


if __name__ == "__main__":
    main()
