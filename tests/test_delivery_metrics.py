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
