"""Install the delivery dashboard without overwriting existing Grafana objects."""

import argparse
import base64
import json
import subprocess

import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:3000")
    parser.add_argument("--context", default="modelguard")
    args = parser.parse_args()
    raw = subprocess.check_output(["kubectl", "--context", args.context, "-n", "modelguard", "get", "secret", "modelguard-grafana", "-o", "json"], text=True)
    password = base64.b64decode(json.loads(raw)["data"]["admin-password"]).decode()
    config_raw = subprocess.check_output(["kubectl", "--context", args.context, "-n", "modelguard", "get", "configmap", "modelguard-grafana-provisioning", "-o", "json"], text=True)
    config = json.loads(config_raw)
    dashboard = json.loads(config["data"]["delivery.json"])
    with httpx.Client(base_url=args.url.rstrip("/"), auth=("admin", password), timeout=10) as client:
        existing = client.get("/api/dashboards/uid/modelguard-delivery")
        if existing.status_code == 200:
            print("Delivery dashboard already exists; leaving it unchanged")
            return
        if existing.status_code != 404:
            existing.raise_for_status()
        response = client.post("/api/dashboards/db", json={"dashboard": dashboard, "overwrite": False})
        response.raise_for_status()
    print("Delivery dashboard created")


if __name__ == "__main__":
    main()
