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
    def average(values):
        values = [x for x in values if x is not None]
        return sum(values) / len(values) if values else None
    return {
        "promoted_count": len(promoted), "failed_count": len(failed),
        "unknown_count": len(unknown),
        "predeploy_failure_count": sum(not r.get("promoted") and r.get("deploy_started") is None for r in window),
        "frequency_per_day": len(promoted) / days,
        "change_failure_ratio": len(failed) / (len(failed) + len(promoted)) if failed or promoted else None,
        "lead_time_seconds_mean": average([duration(r["finished"], r.get("commit_time")) for r in promoted]),
        "rollout_duration_seconds_mean": average([duration(r["finished"], r.get("deploy_started")) for r in deployed]),
        "training_seconds_mean": average([r.get("training_seconds") for r in window]),
        "adaptation_seconds_mean": average([duration(r["finished"], r.get("drift_detected")) for r in promoted]),
        "detection_seconds_mean": average([duration(r.get("failure_detected"), r.get("deploy_started")) for r in failed]),
        "restore_seconds_mean": average([duration(r.get("restored"), r.get("deploy_started")) for r in failed]),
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
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run():
        mlflow.set_tags({"git_sha": os.getenv("GIT_COMMIT", "unknown"), "build": os.getenv("BUILD_NUMBER", "unknown"),
                         "outcome": os.getenv("MG_BUILD_RESULT", "UNKNOWN"), "stage": os.getenv("MG_STAGE", "unknown"),
                         "promoted": os.getenv("MG_PROMOTED", "false"), "deploy_outcome": os.getenv("MG_DEPLOY_OUTCOME", "unknown")})
        mlflow.log_metrics(metrics)
    print(json.dumps({"event": "release_recorded", "outcome": os.getenv("MG_BUILD_RESULT"), **metrics}))


def records_from_mlflow() -> list[dict]:
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None:
        return []
    runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id], output_format="list", max_results=10000)
    return [{**run.data.metrics, "promoted": run.data.tags.get("promoted") == "true",
             "deploy_outcome": run.data.tags.get("deploy_outcome", "unknown")} for run in runs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["record", "report", "serve"])
    parser.add_argument("--port", type=int, default=9102)
    args = parser.parse_args()
    if args.action == "record":
        record()
    elif args.action == "report":
        print(json.dumps(summary(records_from_mlflow()), indent=2))
    else:
        gauges = {key: Gauge("modelguard_delivery_" + key, "Measured ModelGuard delivery metric " + key)
                  for key in summary([])}
        start_http_server(args.port, addr="0.0.0.0")
        while True:
            try:
                for key, value in summary(records_from_mlflow()).items():
                    gauges[key].set(float(value) if value is not None else float("nan"))
            except Exception as error:
                print(f"Could not refresh delivery metrics: {error}", flush=True)
            time.sleep(30)


if __name__ == "__main__":
    main()
