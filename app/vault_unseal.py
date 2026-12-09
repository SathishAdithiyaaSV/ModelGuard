"""Unseal the initialized local Vault with a Jenkins-held recovery file."""

import argparse
import json
import time
import urllib.error
import urllib.request
from pathlib import Path


def request(url: str, body: dict | None = None) -> dict:
    headers = {"Content-Type": "application/json"} if body is not None else {}
    data = json.dumps(body).encode() if body is not None else None
    method = "PUT" if body is not None else "GET"
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers, method=method), timeout=5) as response:
        return json.load(response)


def ensure_unsealed(address: str, recovery_path: str) -> str:
    base = address.rstrip("/")
    status = request(base + "/v1/sys/seal-status")
    if not status.get("initialized"):
        raise RuntimeError("Vault is not initialized; refusing to initialize it automatically")
    if not status.get("sealed"):
        return "already unsealed"
    recovery = json.loads(Path(recovery_path).read_text(encoding="utf-8"))
    for key in recovery["keys_base64"]:
        status = request(base + "/v1/sys/unseal", {"key": key})
        if not status.get("sealed"):
            return "unsealed"
    raise RuntimeError("Recovery keys did not unseal Vault")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18210")
    parser.add_argument("--recovery", required=True)
    args = parser.parse_args()
    for attempt in range(30):
        try:
            print("Vault", ensure_unsealed(args.url, args.recovery))
            return
        except (urllib.error.URLError, TimeoutError):
            if attempt == 29:
                raise
            time.sleep(1)


if __name__ == "__main__":
    main()
