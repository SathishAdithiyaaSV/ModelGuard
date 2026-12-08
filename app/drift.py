"""Compare recent observable features with a stored training baseline."""

import argparse
import json

import pandas as pd
from scipy.stats import ks_2samp

from app.features import FEATURE_COLUMNS, transaction_to_features


def compare(baseline: pd.DataFrame, recent: pd.DataFrame, minimum: int = 30,
            p_threshold: float = 0.01, min_statistic: float = 0.1) -> dict:
    if len(baseline) < minimum or len(recent) < minimum:
        return {"result": "wait", "reason": "insufficient samples"}
    results = {}
    # Bonferroni adjustment limits false alerts across the feature tests.
    for feature in FEATURE_COLUMNS:
        left, right = baseline[feature].dropna(), recent[feature].dropna()
        if len(left) < minimum or len(right) < minimum:
            return {"result": "wait", "reason": f"insufficient values for {feature}"}
        ks = ks_2samp(left, right)
        results[feature] = {"statistic": float(ks.statistic), "pvalue": float(ks.pvalue),
                            "drifted": bool(ks.pvalue < p_threshold / len(FEATURE_COLUMNS) and ks.statistic >= min_statistic)}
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
