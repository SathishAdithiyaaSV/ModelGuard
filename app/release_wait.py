"""Wait for a specific Argo Rollout generation to finish or fail."""

import argparse
import json
import subprocess
import time
from pathlib import Path

PULL_ERRORS = {"ErrImagePull", "ImagePullBackOff"}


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


def kubectl(context: str, *args: str) -> str:
    return subprocess.check_output(["kubectl", "--context", context, "-n", "modelguard", *args], text=True)


def failure_reason(context: str, canary_hash: str) -> str:
    """Distinguish a judge verdict from an analysis that timed out waiting for traffic."""
    runs = json.loads(kubectl(context, "get", "analysisrun", "-o", "json"))["items"]
    failed = [r for r in runs if r["metadata"]["name"].startswith(f"modelguard-{canary_hash}-")
              and r.get("status", {}).get("phase") in {"Failed", "Error"}]
    if not failed:
        return "unknown"
    run = max(failed, key=lambda r: r["metadata"]["creationTimestamp"])
    for metric in run["status"].get("metricResults", []):
        for measurement in metric.get("measurements", []):
            job = measurement.get("metadata", {}).get("job-name")
            if not job:
                continue
            try:
                conditions = json.loads(kubectl(context, "get", "job", job, "-o", "json")).get("status", {}).get("conditions", [])
            except subprocess.CalledProcessError:
                return "judge"
            if any(c.get("reason") == "DeadlineExceeded" for c in conditions):
                return "analysis-timeout"
            return "judge"
    return "unknown"


def waiting_pods(pods: dict, image: str) -> dict[str, str]:
    """Pods running `image` whose container is waiting, with the reason (for example ImagePullBackOff)."""
    waiting = {}
    for pod in pods.get("items", []):
        if pod["spec"]["containers"][0]["image"] != image:
            continue
        for container in pod.get("status", {}).get("containerStatuses", []):
            reason = container.get("state", {}).get("waiting", {}).get("reason")
            if reason:
                waiting[pod["metadata"]["name"]] = reason
    return waiting


def side_load(context: str, node: str, image: str, pods: list[str]) -> bool:
    """Copy the image Jenkins just built into the Minikube node when the registry pull fails."""
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode != 0:
        print(f"Image {image} is not in the local Docker daemon; cannot side-load it", flush=True)
        return False
    print(f"Registry pull is failing for {', '.join(pods)}; loading {image} from the local Docker daemon "
          f"into node {node}", flush=True)
    save = subprocess.Popen(["docker", "save", image], stdout=subprocess.PIPE)
    load = subprocess.run(["docker", "exec", "-i", node, "ctr", "-n", "k8s.io", "images", "import", "-"],
                          stdin=save.stdout, capture_output=True, text=True)
    save.stdout.close()
    if save.wait() != 0 or load.returncode != 0:
        print(f"Side-load failed: {load.stderr.strip()}", flush=True)
        return False
    kubectl(context, "delete", "pod", *pods, "--wait=false")
    print("Image loaded; restarted the waiting pods", flush=True)
    return True


def blast_radius(context: str, stable_hash: str, canary_hash: str, since: float, until: float) -> dict:
    """Ask a stable pod how many live predictions the canary served before rollback."""
    pods = kubectl(context, "get", "pods", "-l", f"rollouts-pod-template-hash={stable_hash}",
                   "--field-selector=status.phase=Running", "-o", "jsonpath={.items[*].metadata.name}").split()
    if not pods:
        return {}
    output = kubectl(context, "exec", pods[0], "--", "python", "-m", "app.observations", "stats",
                     "--version", canary_hash, "--since", str(since), "--until", str(until))
    return json.loads(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--context", default="modelguard")
    parser.add_argument("--timeout", type=int, default=3900)
    parser.add_argument("--output", help="Write observed failure and restoration times as JSON")
    parser.add_argument("--since", type=float, help="Unix time the candidate was deployed, for blast-radius counting")
    parser.add_argument("--node", default="modelguard", help="Minikube node container for the image side-load fallback")
    parser.add_argument("--pull-grace", type=int, default=60,
                        help="Seconds a candidate pod may fail to pull before the local image is side-loaded")
    args = parser.parse_args()
    pull_failing_since, side_loaded = None, False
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
        status = rollout.get("status", {})
        observed = str(status.get("observedGeneration")) == str(rollout["metadata"]["generation"])
        # Only trust currentPodHash once Argo has observed this candidate's spec;
        # before that it can still name a previously aborted revision.
        if observed and result in {"wait", "failed"} and status.get("currentPodHash") and status.get("currentPodHash") != status.get("stableRS"):
            observation.setdefault("canary_hash", status["currentPodHash"])
            observation.setdefault("stable_hash", status.get("stableRS"))
        detail = ""
        if result == "wait":
            waiting = waiting_pods(json.loads(kubectl(args.context, "get", "pods", "-o", "json")), args.image)
            if waiting:
                detail = "; candidate pods waiting: " + ", ".join(f"{pod} {reason}" for pod, reason in waiting.items())
            pulling = [pod for pod, reason in waiting.items() if reason in PULL_ERRORS]
            pull_failing_since = (pull_failing_since or time.monotonic()) if pulling else None
            # A registry outage must not stall the release: the image was built
            # on this host, so load it into the node directly.
            if pulling and not side_loaded and time.monotonic() - pull_failing_since >= args.pull_grace:
                side_loaded = side_load(args.context, args.node, args.image, pulling)
        print(f"Rollout status: {result}; phase={rollout.get('status', {}).get('phase')}{detail}", flush=True)
        if result == "healthy":
            return
        if result == "failed":
            observation.setdefault("failure_detected", time.time())
            status = rollout.get("status", {})
            if status.get("abort") and (status.get("updatedReplicas") or 0) == 0 and status.get("availableReplicas", 0) >= rollout["spec"].get("replicas", 1):
                observation["restored"] = time.time()
                if "canary_hash" in observation:
                    try:
                        observation["failure_reason"] = failure_reason(args.context, observation["canary_hash"])
                        if args.since:
                            stats = blast_radius(args.context, observation["stable_hash"], observation["canary_hash"],
                                                 args.since, observation["restored"])
                            if stats.get("complete"):
                                observation["canary_served"] = stats["canary_served"]
                                observation["window_served"] = stats["total_served"]
                    except (subprocess.CalledProcessError, ValueError, KeyError) as error:
                        print(f"Could not collect rollback details: {error}", flush=True)
                save()
                print(json.dumps({"event": "rollback_observed", **observation}), flush=True)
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
