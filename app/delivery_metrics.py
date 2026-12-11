"""Record release outcomes in MLflow and export measured delivery metrics."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import mlflow
from prometheus_client import Gauge, start_http_server

EXPERIMENT = "modelguard-releases"
CAPACITY_EXPERIMENT = "modelguard-capacity"
CAPACITY_KEYS = ("max_rps_per_pod", "hpa_scale_out_seconds", "hpa_new_pods_ready_seconds", "traceability_ratio", "load_p95_latency_seconds")


def duration(end: float | None, start: float | None) -> float | None:
    if end is None or start is None or not math.isfinite(end) or not math.isfinite(start) or end < start:
        return None
    return end - start


def summary(records: list[dict], days: float = 30.0, now: float | None = None) -> dict:
    now = time.time() if now is None else now
    window = [r for r in records if r.get("finished", 0) >= now - days * 86400]
    deployed = [r for r in window if r.get("deploy_started") is not None]
    promoted = [r for r in deployed if r.get("promoted")]
    failed = [r for r in deployed if r.get("deploy_outcome") == "failed"]
    unknown = [r for r in deployed if not r.get("promoted") and r.get("deploy_outcome") != "failed"]
    # A canary stopped by the judge's verdict, as opposed to an analysis that
    # timed out because no live traffic arrived.
    judged = [r for r in failed if r.get("failure_reason") == "judge"]
    blast = [r for r in failed if r.get("canary_served") is not None and r.get("window_served")]
    def average(values):
        values = [x for x in values if x is not None]
        return sum(values) / len(values) if values else None
    def median(values):
        values = sorted(x for x in values if x is not None)
        if not values:
            return None
        middle = len(values) // 2
        return values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
    # Lead time measures code changes; drift-triggered retraining of an older
    # commit is measured by adaptation time instead.
    lead = [duration(r["finished"], r.get("commit_time")) for r in promoted if r.get("drift_detected") is None]
    adaptation = [duration(r["finished"], r.get("drift_detected")) for r in promoted]
    detection = [duration(r.get("failure_detected"), r.get("deploy_started")) for r in judged]
    restore = [duration(r.get("restored"), r.get("deploy_started")) for r in failed]
    return {
        "promoted_count": len(promoted), "failed_count": len(failed),
        "unknown_count": len(unknown),
        "predeploy_failure_count": sum(not r.get("promoted") and r.get("deploy_started") is None for r in window),
        "offline_gate_stopped_count": sum(r.get("stopped_by") == "offline-gate" for r in window),
        "canary_stopped_count": len(judged),
        "analysis_timeout_count": sum(r.get("failure_reason") == "analysis-timeout" for r in failed),
        "frequency_per_day": len(promoted) / days,
        "change_failure_ratio": len(failed) / (len(failed) + len(promoted)) if failed or promoted else None,
        "lead_time_seconds_mean": average(lead),
        "lead_time_seconds_median": median(lead),
        "rollout_duration_seconds_mean": average([duration(r["finished"], r.get("deploy_started")) for r in deployed]),
        "training_seconds_mean": average([r.get("training_seconds") for r in window]),
        "adaptation_seconds_mean": average(adaptation),
        "adaptation_seconds_median": median(adaptation),
        "detection_seconds_mean": average(detection),
        "detection_seconds_median": median(detection),
        "restore_seconds_mean": average(restore),
        "restore_seconds_median": median(restore),
        "blast_radius_requests_mean": average([r["canary_served"] for r in blast]),
        "blast_radius_ratio_mean": average([r["canary_served"] / r["window_served"] for r in blast]),
    }


def number(name: str) -> float | None:
    value = os.getenv(name, "")
    try:
        return float(value) if value else None
    except ValueError:
        return None


def record() -> None:
    started, commit, deploy = number("MG_BUILD_STARTED"), number("MG_COMMIT_TIME"), number("MG_DEPLOY_STARTED")
    train = duration(number("MG_TRAIN_FINISHED"), number("MG_TRAIN_STARTED"))
    drift = number("DRIFT_DETECTED_AT")
    metrics = {"finished": time.time()}
    for key, value in (("started", started), ("commit_time", commit), ("deploy_started", deploy),
                       ("training_seconds", train), ("drift_detected", drift)):
        if value is not None and math.isfinite(value):
            metrics[key] = value
    observation_path = os.getenv("MG_RELEASE_OBSERVATION")
    if deploy is not None and observation_path and Path(observation_path).is_file():
        observation = json.loads(Path(observation_path).read_text(encoding="utf-8"))
        for key in ("failure_detected", "restored"):
            value = observation.get(key)
            if isinstance(value, (int, float)) and math.isfinite(value) and value >= deploy:
                metrics[key] = value
        for key in ("canary_served", "window_served"):
            value = observation.get(key)
            if isinstance(value, int) and value >= 0:
                metrics[key] = value
        failure_reason = observation.get("failure_reason")
    else:
        failure_reason = None
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run():
        mlflow.set_tags({"git_sha": os.getenv("GIT_COMMIT", "unknown"), "build": os.getenv("BUILD_NUMBER", "unknown"),
                         "outcome": os.getenv("MG_BUILD_RESULT", "UNKNOWN"), "stage": os.getenv("MG_STAGE", "unknown"),
                         "promoted": os.getenv("MG_PROMOTED", "false"), "deploy_outcome": os.getenv("MG_DEPLOY_OUTCOME", "unknown"),
                         "stopped_by": os.getenv("MG_STOPPED_BY", ""), "model_variant": os.getenv("MODEL_VARIANT", "standard"),
                         "failure_reason": failure_reason or ""})
        mlflow.log_metrics(metrics)
    print(json.dumps({"event": "release_recorded", "outcome": os.getenv("MG_BUILD_RESULT"), **metrics}))


def records_from_mlflow() -> list[dict]:
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        return []
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id], output_format="list", max_results=10000)
    return [{**run.data.metrics, "promoted": run.data.tags.get("promoted") == "true",
             "deploy_outcome": run.data.tags.get("deploy_outcome", "unknown"),
             "failure_reason": run.data.tags.get("failure_reason") or None,
             "stopped_by": run.data.tags.get("stopped_by") or None} for run in runs]


def capacity_from_mlflow() -> dict:
    """Latest measured value of each serving-capacity metric from load-test runs."""
    experiment = mlflow.get_experiment_by_name(CAPACITY_EXPERIMENT)
    values = {key: None for key in CAPACITY_KEYS}
    if experiment is None:
        return values
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id], output_format="list",
                              order_by=["attributes.start_time DESC"], max_results=200)
    for run in runs:
        for key in CAPACITY_KEYS:
            if values[key] is None and key in run.data.metrics:
                values[key] = run.data.metrics[key]
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["record", "report", "serve"])
    parser.add_argument("--port", type=int, default=9102)
    args = parser.parse_args()
    if args.action == "record":
        record()
    elif args.action == "report":
        print(json.dumps({**summary(records_from_mlflow()), **capacity_from_mlflow()}, indent=2))
    else:
        gauges = {key: Gauge("modelguard_delivery_" + key, "Measured ModelGuard delivery metric " + key)
                  for key in summary([])}
        capacity = {key: Gauge("modelguard_capacity_" + key, "Measured ModelGuard serving metric " + key)
                    for key in CAPACITY_KEYS}
        start_http_server(args.port, addr="0.0.0.0")
        while True:
            try:
                for key, value in summary(records_from_mlflow()).items():
                    gauges[key].set(float(value) if value is not None else float("nan"))
                for key, value in capacity_from_mlflow().items():
                    capacity[key].set(float(value) if value is not None else float("nan"))
            except Exception as error:
                print(f"Could not refresh delivery metrics: {error}", flush=True)
            time.sleep(30)


if __name__ == "__main__":
    main()
