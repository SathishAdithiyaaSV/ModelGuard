"""Wait for a specific Argo Rollout generation to finish or fail."""

import argparse
import json
import subprocess
import time
from pathlib import Path


def classify(rollout: dict, image: str) -> str:
    spec, status = rollout["spec"], rollout.get("status", {})
    current_image = spec["template"]["spec"]["containers"][0]["image"]
    if current_image != image:
        return "superseded"
    if str(status.get("observedGeneration")) != str(rollout["metadata"]["generation"]):
        return "wait"
    if status.get("abort") or status.get("phase") in {"Degraded", "Error"}:
        return "failed"
    if (status.get("phase") == "Healthy" and status.get("stableRS")
            and status.get("stableRS") == status.get("currentPodHash")):
        return "healthy"
    return "wait"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--context", default="modelguard")
    parser.add_argument("--timeout", type=int, default=3900)
    parser.add_argument("--output", help="Write observed failure and restoration times as JSON")
    args = parser.parse_args()
    deadline = time.monotonic() + args.timeout
    observation = {}
    def save():
        if args.output:
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(observation), encoding="utf-8")
    save()
    while time.monotonic() < deadline:
        output = subprocess.check_output(["kubectl", "--context", args.context, "-n", "modelguard", "get", "rollout", "modelguard", "-o", "json"], text=True)
        rollout = json.loads(output)
        result = classify(rollout, args.image)
        print(f"Rollout status: {result}; phase={rollout.get('status', {}).get('phase')}", flush=True)
        if result == "healthy":
            return
        if result == "failed":
            observation.setdefault("failure_detected", time.time())
            status = rollout.get("status", {})
            if status.get("abort") and (status.get("updatedReplicas") or 0) == 0 and status.get("availableReplicas", 0) >= rollout["spec"].get("replicas", 1):
                observation["restored"] = time.time()
                save()
                print("Stable replicas restored after abort", flush=True)
                raise SystemExit(10)
            save()
            if status.get("abort"):
                print("Waiting for stable replicas after abort", flush=True)
                time.sleep(10)
                continue
            raise SystemExit(10)
        if result == "superseded":
            print(f"Release {result}; inspect the rollout and analysis runs.", flush=True)
            raise SystemExit(11)
        time.sleep(10)
    print("Timed out waiting for rollout; inspect its analysis and rollback state.", flush=True)
    raise SystemExit(10 if "failure_detected" in observation else 12)


if __name__ == "__main__":
    main()
