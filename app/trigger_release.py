"""Queue a parameterized ModelGuard Jenkins build from inside the cluster.

Uses the same Vault Kubernetes-auth identity as the drift job, so demo and
measurement scenarios never handle the Jenkins credential directly.
"""

import argparse
import json
import os
import time

import httpx

from app.drift_trigger import vault_credentials
from app.train import VARIANTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jenkins-url", default=os.getenv("JENKINS_URL"))
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="standard")
    parser.add_argument("--amount-multiplier", type=float, default=1.0)
    args = parser.parse_args()
    address = os.getenv("VAULT_ADDR")
    if not address or not args.jenkins_url:
        raise SystemExit("VAULT_ADDR and a Jenkins URL are required")
    user, token = vault_credentials(address, os.getenv("VAULT_ROLE", "modelguard-drift"),
                                    os.getenv("KUBERNETES_TOKEN_PATH", "/var/run/secrets/kubernetes.io/serviceaccount/token"))
    response = httpx.post(args.jenkins_url.rstrip("/") + "/job/ModelGuard/buildWithParameters", auth=(user, token),
                          data={"MODEL_VARIANT": args.variant, "AMOUNT_MULTIPLIER": str(args.amount_multiplier)},
                          timeout=10, follow_redirects=False)
    response.raise_for_status()
    if response.status_code not in (200, 201, 202):
        raise SystemExit(f"Jenkins did not accept the build: HTTP {response.status_code}")
    print(json.dumps({"event": "release_queued", "variant": args.variant, "queued_at": time.time(),
                      "queue_item": response.headers.get("Location")}))


if __name__ == "__main__":
    main()
