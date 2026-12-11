"""Drive the demo and measurement scenarios on the local cluster.

  normal       generator sends ordinary traffic
  drift        generator shifts transaction amounts (default x8): the drift job retrains
  new-patterns generator mixes in unseen channels and missing shipping fields
  bad          new-patterns traffic plus a brittle candidate release (canary must roll back)
  offline      a degraded candidate that the offline gate must stop
  status       show generator settings, rollout and recent analysis runs
"""

import argparse
import json
import subprocess
import time

NAMESPACE = "modelguard"


def kubectl(context, *args, stdin=None):
    return subprocess.run(["kubectl", "--context", context, "-n", NAMESPACE, *args], input=stdin,
                          text=True, capture_output=True, check=True).stdout


def set_generator(context, amount=1.0, anomaly=0.0, rate=None):
    settings = [f"TRAFFIC_AMOUNT_MULTIPLIER={amount}", f"TRAFFIC_ANOMALY_RATE={anomaly}"]
    if rate is not None:
        settings.append(f"TRAFFIC_RATE={rate}")
    kubectl(context, "set", "env", "deployment/modelguard-traffic", *settings)
    kubectl(context, "rollout", "status", "deployment/modelguard-traffic", "--timeout=180s")
    print(json.dumps({"event": "generator_configured", "amount_multiplier": amount, "anomaly_rate": anomaly, "rate": rate}))


def queue_release(context, variant):
    rollout = json.loads(kubectl(context, "get", "rollout", "modelguard", "-o", "json"))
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
    kubectl(context, "wait", "--for=condition=complete", f"job/{name}", "--timeout=120s")
    print(kubectl(context, "logs", f"job/{name}").strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scenario", choices=["normal", "drift", "new-patterns", "bad", "offline", "status"])
    parser.add_argument("--context", default="modelguard")
    parser.add_argument("--amount-multiplier", type=float, default=8.0, help="drift scenario amount shift")
    parser.add_argument("--anomaly-rate", type=float, default=0.3, help="new-patterns/bad scenario anomaly share")
    parser.add_argument("--rate", type=float, help="Also change the generator's requests per second")
    args = parser.parse_args()
    if args.scenario == "normal":
        set_generator(args.context, rate=args.rate)
    elif args.scenario == "drift":
        set_generator(args.context, amount=args.amount_multiplier, rate=args.rate)
    elif args.scenario == "new-patterns":
        set_generator(args.context, anomaly=args.anomaly_rate, rate=args.rate)
    elif args.scenario == "bad":
        set_generator(args.context, anomaly=args.anomaly_rate, rate=args.rate)
        queue_release(args.context, "brittle")
    elif args.scenario == "offline":
        queue_release(args.context, "degraded")
    else:
        env = json.loads(kubectl(args.context, "get", "deployment", "modelguard-traffic", "-o", "json"))["spec"]["template"]["spec"]["containers"][0].get("env", [])
        print(json.dumps({e["name"]: e.get("value") for e in env}))
        print(kubectl(args.context, "get", "rollout,analysisrun,hpa"))


if __name__ == "__main__":
    main()
