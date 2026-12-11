from app.delivery_metrics import summary


def test_metrics_use_only_measured_completed_deployments():
    rows = [{"finished": 1000, "deploy_started": 900, "commit_time": 800, "promoted": True, "training_seconds": 20},
            {"finished": 1000, "deploy_started": 950, "promoted": False, "deploy_outcome": "failed"},
            {"finished": 1000, "promoted": False}]
    result = summary(rows, days=1, now=1000)
    assert result["promoted_count"] == 1
    assert result["failed_count"] == 1
    assert result["predeploy_failure_count"] == 1
    assert result["change_failure_ratio"] == 0.5
    assert result["lead_time_seconds_mean"] == 200
    assert result["adaptation_seconds_mean"] is None


def test_gate_counts_blast_radius_and_medians():
    rows = [
        {"finished": 1000, "promoted": False, "stopped_by": "offline-gate"},
        {"finished": 1000, "deploy_started": 100, "promoted": False, "deploy_outcome": "failed", "failure_reason": "judge",
         "failure_detected": 160, "restored": 180, "canary_served": 20, "window_served": 200, "stopped_by": "canary"},
        {"finished": 1000, "deploy_started": 100, "promoted": False, "deploy_outcome": "failed", "failure_reason": "analysis-timeout",
         "failure_detected": 50100, "restored": 50110},
        {"finished": 1000, "deploy_started": 100, "commit_time": 0, "promoted": True},
        {"finished": 1000, "deploy_started": 100, "commit_time": 600, "promoted": True},
        {"finished": 1000, "deploy_started": 100, "commit_time": 900, "promoted": True},
    ]
    result = summary(rows, days=1, now=1000)
    assert result["offline_gate_stopped_count"] == 1
    assert result["canary_stopped_count"] == 1 and result["analysis_timeout_count"] == 1
    # Detection covers judge verdicts only; a traffic timeout is not a detection.
    assert result["detection_seconds_median"] == 60
    assert result["restore_seconds_median"] == (80 + 50010) / 2
    assert result["lead_time_seconds_median"] == 400
    assert result["blast_radius_requests_mean"] == 20 and result["blast_radius_ratio_mean"] == 0.1


def test_lead_time_excludes_drift_retraining_of_old_commits():
    rows = [{"finished": 1000, "deploy_started": 900, "commit_time": 0, "drift_detected": 800, "promoted": True},
            {"finished": 1000, "deploy_started": 900, "commit_time": 700, "promoted": True}]
    result = summary(rows, days=1, now=1000)
    assert result["lead_time_seconds_median"] == 300
    assert result["adaptation_seconds_median"] == 200
