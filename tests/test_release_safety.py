import pytest
import json

from app.judge import Observation, judge
from app.train import gate_model
from app.drift import compare
from app.features import FEATURE_COLUMNS
import pandas as pd


def test_offline_gate_rejects_bad_models():
    with pytest.raises(ValueError, match="Offline model gate failed"):
        gate_model({"test_fraud_rows": 20, "roc_auc": 0.5, "average_precision": 0.01})
    with pytest.raises(ValueError, match="Offline model gate failed"):
        gate_model({"test_fraud_rows": 20, "roc_auc": float("nan"), "average_precision": 0.9})


def test_judge_waits_for_enough_samples():
    obs = [Observation(200, 0.1, 0.2, False)]
    assert judge(obs, obs, minimum=2)["result"] == "wait"


def test_judge_accepts_matching_scores_and_flags_changed_model():
    baseline = [Observation(200, 0.1, 0.1, False)] * 30
    changed = [Observation(200, 0.1, 0.9, True)] * 30
    assert json.loads(json.dumps(judge(baseline, baseline)))["result"] == "pass"
    assert judge(baseline, changed)["result"] == "fail"


def test_judge_rejects_server_errors():
    baseline = [Observation(200, 0.1, 0.1, False)] * 30
    broken = [Observation(500, 0.1, None, None)] * 30
    assert judge(baseline, broken)["result"] == "fail"


OK = Observation(200, 0.01, 0.1, False)
FAILED = Observation(500, 0.01, None, None)


def test_judge_does_not_blame_canary_for_requests_both_revisions_fail():
    # 20% of requests are bad input that both revisions reject: no evidence against the canary.
    both = [FAILED] * 12 + [OK] * 48
    result = judge(both, both)
    assert result["result"] == "pass" and result["only_canary_failed"] == 0


def test_judge_waits_on_few_canary_errors_and_fails_once_significant():
    # 3 of 33 canary-only errors (9%): large, but p = 0.5**3 = 0.125 is not yet evidence.
    stable = [OK] * 33
    few = [FAILED] * 3 + [OK] * 30
    result = judge(stable, few)
    assert result["result"] == "wait" and result["checks"]["errors"] is None
    # 6 of 40 (15%, the brittle canary's rate): p = 0.5**6 = 0.016 < 0.05.
    stable, many = [OK] * 40, [FAILED] * 6 + [OK] * 34
    result = judge(stable, many)
    assert result["result"] == "fail" and result["reason"] == "canary error rate"
    assert result["error_pvalue"] == pytest.approx(0.5 ** 6)


def test_judge_ignores_a_negligible_error_difference():
    # 1 canary-only error in 60 requests (1.7%) is below the 2-point effect size.
    assert judge([OK] * 60, [FAILED] + [OK] * 59)["result"] == "pass"


def test_judge_fails_a_canary_above_the_error_ceiling_immediately():
    result = judge([OK] * 30, [FAILED] * 9 + [OK] * 21)
    assert result["result"] == "fail" and result["reason"] == "canary error rate above ceiling"


def test_judge_latency_is_robust_to_outliers_but_catches_consistent_slowdowns():
    latencies = [0.010 + 0.001 * (i % 5) for i in range(40)]
    stable = [Observation(200, t, 0.1, False) for t in latencies]
    # One 2-second pause on the canary moves its p95 but not the typical request.
    outlier = [Observation(200, t, 0.1, False) for t in latencies[:-1]] + [Observation(200, 2.0, 0.1, False)]
    assert judge(stable, outlier)["result"] == "pass"
    slow = [Observation(200, 3 * t, 0.1, False) for t in latencies]
    result = judge(stable, slow)
    assert result["result"] == "fail" and result["checks"]["latency"] is False


def test_drift_waits_and_detects_distribution_shift():
    baseline = pd.DataFrame({column: [1.0] * 100 for column in FEATURE_COLUMNS})
    shifted = baseline.copy()
    shifted["TX_AMOUNT"] = 100.0
    assert compare(baseline, baseline.head(2))["result"] == "wait"
    assert compare(baseline, baseline)["result"] == "stable"
    assert compare(baseline, shifted)["result"] == "drift"


def test_judge_ignores_tiny_score_shifts_but_catches_wild_changes():
    scores = [0.001 * (i % 7) for i in range(60)]
    stable = [Observation(200, 0.01, s, False) for s in scores]
    nudged = [Observation(200, 0.01, s + 0.002, False) for s in scores]
    wild = [Observation(200, 0.01, s + 0.2, False) for s in scores]
    assert judge(stable, nudged)["result"] == "pass"
    result = judge(stable, wild)
    assert result["result"] == "fail" and result["checks"]["score_distribution"] is False


def test_offline_gate_error_is_distinguishable():
    from app.train import OfflineGateError
    with pytest.raises(OfflineGateError):
        gate_model({"test_fraud_rows": 2, "roc_auc": 0.99, "average_precision": 0.9})


def test_robust_training_adds_missing_value_examples():
    from app.train import add_missing_value_examples
    frame = pd.DataFrame({column: [1.0] * 2000 for column in FEATURE_COLUMNS})
    augmented = add_missing_value_examples(frame)
    assert 0 < augmented["BILL_SHIPP_DISTANCE_KM"].isna().sum() < 200
    assert 0 < augmented["TX_TYPE_CNP"].isna().sum() < 100
    assert not frame.isna().any().any()
