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


def test_drift_waits_and_detects_distribution_shift():
    baseline = pd.DataFrame({column: [1.0] * 100 for column in FEATURE_COLUMNS})
    shifted = baseline.copy()
    shifted["TX_AMOUNT"] = 100.0
    assert compare(baseline, baseline.head(2))["result"] == "wait"
    assert compare(baseline, baseline)["result"] == "stable"
    assert compare(baseline, shifted)["result"] == "drift"
