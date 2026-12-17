"""Scheduled local-demo drift detector that queues the normal Jenkins pipeline."""

import argparse
import json
import os
import time
from pathlib import Path

import httpx
import pandas as pd

from app.drift import compare
from app.features import transaction_to_features
from app.observations import connect, recent, record_drift_check


def vault_credentials(address: str, role: str, jwt_path: str) -> tuple[str, str]:
    """Use the pod's Kubernetes identity to read the Jenkins trigger credential."""
    jwt = Path(jwt_path).read_text(encoding="utf-8").strip()
    login = httpx.post(address.rstrip("/") + "/v1/auth/kubernetes/login", json={"role": role, "jwt": jwt}, timeout=10)
    login.raise_for_status()
    token = login.json()["auth"]["client_token"]
    response = httpx.get(address.rstrip("/") + "/v1/secret/data/modelguard/jenkins", headers={"X-Vault-Token": token}, timeout=10)
    response.raise_for_status()
    data = response.json()["data"]["data"]
    return data["username"], data["api_token"]


def require_queued(response: httpx.Response, what: str = "build") -> str:
    """Return the queue item URL of an accepted Jenkins build request.

    Jenkins answers 201 for a new queue item and may answer 303 pointing at the
    queue item instead; both mean the build is queued.
    """
    location = response.headers.get("Location", "")
    if response.status_code in (200, 201, 202) or (response.status_code in (302, 303) and "/queue/item/" in location):
        return location
    raise RuntimeError(f"Jenkins did not accept the {what}: HTTP {response.status_code} {location}".rstrip())


def jenkins_busy(url: str, user: str, token: str) -> bool:
    """True while a ModelGuard build is queued or running.

    Drift stays visible until a retrained model is promoted, so without this check
    every scheduled run would queue another retrain while the first one builds.
    """
    response = httpx.get(url.rstrip("/") + "/job/ModelGuard/api/json", params={"tree": "inQueue,lastBuild[building]"},
                         auth=(user, token), timeout=10)
    response.raise_for_status()
    job = response.json()
    return bool(job.get("inQueue")) or bool((job.get("lastBuild") or {}).get("building"))


def suggested_multiplier(baseline: pd.DataFrame, current: pd.DataFrame) -> float:
    baseline_median = float(baseline["TX_AMOUNT"].median())
    current_median = float(current["TX_AMOUNT"].median())
    if baseline_median <= 0 or not pd.notna(current_median):
        raise ValueError("Invalid amount baseline or recent samples")
    return max(0.25, min(4.0, current_median / baseline_median))


def run(database: str, *args, **kwargs) -> dict:
    """Run one drift check and remember its outcome for the Prometheus drift alert."""
    result = _run(database, *args, **kwargs)
    record_drift_check(database, result)
    return result


def _run(database: str, baseline_path: str, url: str, user: str, token: str, baseline_multiplier: float = 1.0,
        window_seconds: int = 3600) -> dict:
    now = time.time()
    samples = recent(database, since=now - window_seconds, limit=1000)
    baseline = pd.read_csv(baseline_path)
    current = pd.DataFrame([transaction_to_features(payload) for payload in samples])
    result = compare(baseline, current)
    if result["result"] != "drift":
        return result
    if jenkins_busy(url, user, token):
        return {"result": "pending", "reason": "a ModelGuard build is already queued or running",
                "features": result["features"]}
    with connect(database) as db:
        db.execute("CREATE TABLE IF NOT EXISTS drift_triggers (timestamp REAL NOT NULL)")
        multiplier = max(0.25, min(4.0, baseline_multiplier * suggested_multiplier(baseline, current)))
        endpoint = url.rstrip("/") + "/job/ModelGuard/buildWithParameters"
        response = httpx.post(endpoint, auth=(user, token), data={"AMOUNT_MULTIPLIER": str(multiplier), "DRIFT_DETECTED_AT": str(now)}, timeout=10, follow_redirects=False)
        require_queued(response, "retraining")
        db.execute("INSERT INTO drift_triggers (timestamp) VALUES (?)", (now,))
    return {"result": "triggered", "amount_multiplier": multiplier, "samples": len(samples), "features": result["features"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--jenkins-url", required=True)
    parser.add_argument("--metadata", required=True)
    args = parser.parse_args()
    address = os.getenv("VAULT_ADDR")
    if not address:
        raise SystemExit("VAULT_ADDR is required")
    user, token = vault_credentials(address, os.getenv("VAULT_ROLE", "modelguard-drift"),
                                    os.getenv("KUBERNETES_TOKEN_PATH", "/var/run/secrets/kubernetes.io/serviceaccount/token"))
    with open(args.metadata, encoding="utf-8") as source:
        multiplier = float(json.load(source).get("simulation_amount_multiplier", 1.0))
    print(json.dumps(run(args.database, args.baseline, args.jenkins_url, user, token, baseline_multiplier=multiplier)))


if __name__ == "__main__":
    main()
