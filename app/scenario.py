"""Drive the demo and measurement scenarios on the local cluster.

  normal       generator sends ordinary traffic
  drift        generator shifts transaction amounts (default x8): the drift job retrains
  new-patterns generator mixes in unseen channels and missing shipping fields
  bad          new-patterns traffic plus a brittle candidate release (canary must roll back)
  offline      a degraded candidate that the offline gate must stop
  status       show generator settings, rollout and recent analysis runs

With --follow, bad and drift stay attached to the release they start and
print its Jenkins console, rollout steps, analysis runs and judge verdicts
(see app.demo_watch). Every kubectl command that changes something is echoed
with a leading "+", like `set -x`.
"""

import argparse
import json
import shlex
import subprocess
import time
from pathlib import Path

from app.demo_watch import follow, jenkins_builds

NAMESPACE = "modelguard"
JENKINS_HOME = Path("/var/lib/jenkins")


def kubectl(context, *args, stdin=None, echo=True):
    command = ["kubectl", "--context", context, "-n", NAMESPACE, *args]
    if echo:
        print("+ " + shlex.join(command) + (" <<< (Job manifest)" if stdin else ""), flush=True)
    return subprocess.run(command, input=stdin, text=True, capture_output=True, check=True).stdout


def note(message):
    print(f"# {message}", flush=True)


def set_generator(context, amount=1.0, anomaly=0.0, rate=None):
    settings = [f"TRAFFIC_AMOUNT_MULTIPLIER={amount}", f"TRAFFIC_ANOMALY_RATE={anomaly}"]
    if rate is not None:
        settings.append(f"TRAFFIC_RATE={rate}")
    kubectl(context, "set", "env", "deployment/modelguard-traffic", *settings)
    kubectl(context, "rollout", "status", "deployment/modelguard-traffic", "--timeout=180s")
    print(json.dumps({"event": "generator_configured", "amount_multiplier": amount, "anomaly_rate": anomaly, "rate": rate}))


def queue_release(context, variant):
    rollout = json.loads(kubectl(context, "get", "rollout", "modelguard", "-o", "json", echo=False))
    image = rollout["spec"]["template"]["spec"]["containers"][0]["image"]
    name = f"modelguard-trigger-{variant}-{int(time.time())}"
    job = {"apiVersion": "batch/v1", "kind": "Job", "metadata": {"name": name, "namespace": NAMESPACE},
           "spec": {"backoffLimit": 0, "ttlSecondsAfterFinished": 3600, "template": {"spec": {
               "restartPolicy": "Never", "serviceAccountName": "modelguard-drift",
               "containers": [{"name": "trigger", "image": image, "imagePullPolicy": "IfNotPresent",
                               "command": ["python", "-m", "app.trigger_release", "--variant", variant],
                               "env": [{"name": "JENKINS_URL", "valueFrom": {"configMapKeyRef": {"name": "modelguard-runtime", "key": "jenkins-url"}}},
                                       {"name": "VAULT_ADDR", "value": "http://modelguard-vault:8200"}]}]}}}}
    kubectl(context, "apply", "-f", "-", stdin=json.dumps(job))
    note(f"Waiting for Job {name} to queue the Jenkins build")
    deadline = time.time() + 120
    while time.time() < deadline:
        status = json.loads(kubectl(context, "get", "job", name, "-o", "json", echo=False)).get("status", {})
        if status.get("succeeded") or status.get("failed"):
            break
        time.sleep(2)
    print(kubectl(context, "logs", f"job/{name}").strip(), flush=True)
    if not status.get("succeeded"):
        raise SystemExit(f"# Job {name} did not queue the build; see its log above")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario", choices=["normal", "drift", "new-patterns", "bad", "offline", "status"])
    parser.add_argument("--context", default="modelguard")
    parser.add_argument("--amount-multiplier", type=float, default=8.0, help="drift scenario amount shift")
    parser.add_argument("--anomaly-rate", type=float, default=0.3, help="new-patterns/bad scenario anomaly share")
    parser.add_argument("--rate", type=float, help="Also change the generator's requests per second")
    parser.add_argument("--follow", action="store_true", help="bad/drift: follow the release until it ends")
    parser.add_argument("--reset", action="store_true", help="bad: send ordinary traffic again once the release ends")
    parser.add_argument("--timeout", type=int, help="--follow limit in seconds (bad 1800, drift 2700)")
    parser.add_argument("--jenkins-home", type=Path, default=JENKINS_HOME)
    args = parser.parse_args()
    started = time.time()
    after_build = (jenkins_builds(args.jenkins_home) or [0])[-1]
    status = 0
    if args.scenario == "normal":
        note("Generator back to ordinary transactions")
        set_generator(args.context, rate=args.rate)
    elif args.scenario == "drift":
        note(f"Step 1: the traffic generator multiplies transaction amounts by {args.amount_multiplier:g}")
        set_generator(args.context, amount=args.amount_multiplier, rate=args.rate)
        if args.follow:
            note("Step 2: drift check fires the alert and queues retraining; step 3: the retrained model goes through the canary gate")
            status = follow(args.context, "promote", started, after_build, args.timeout or 2700, drift=True,
                            jenkins_home=args.jenkins_home)
    elif args.scenario == "new-patterns":
        set_generator(args.context, anomaly=args.anomaly_rate, rate=args.rate)
    elif args.scenario == "bad":
        note(f"Step 1: {args.anomaly_rate:.0%} of requests use an unseen transaction type or omit shipping fields")
        set_generator(args.context, anomaly=args.anomaly_rate, rate=args.rate)
        try:
            note("Step 2: queue a release of the brittle model (passes offline tests, fails on unseen inputs)")
            queue_release(args.context, "brittle")
            if args.follow:
                note("Step 3: follow the release; the live judge must stop the canary at 10%")
                status = follow(args.context, "rollback", started, after_build, args.timeout or 1800,
                                jenkins_home=args.jenkins_home)
        finally:
            # Also runs when the demo console stops the scenario (SIGINT).
            if args.reset:
                note("Step 4: generator back to ordinary transactions")
                set_generator(args.context, rate=args.rate)
    elif args.scenario == "offline":
        queue_release(args.context, "degraded")
    else:
        env = json.loads(kubectl(args.context, "get", "deployment", "modelguard-traffic", "-o", "json"))["spec"]["template"]["spec"]["containers"][0].get("env", [])
        print(json.dumps({e["name"]: e.get("value") for e in env}))
        print(kubectl(args.context, "get", "rollout,analysisrun,hpa"))
    raise SystemExit(status)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        print(error.stderr or error, flush=True)
        raise SystemExit(1) from None
    except KeyboardInterrupt:
        print("# Stopped", flush=True)
        raise SystemExit(130) from None
