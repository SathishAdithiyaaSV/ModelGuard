"""Run the demo scenarios on this machine for the frontend's scenario console.

    python -m app.demo_runner            # listens on http://127.0.0.1:8765

The frontend (served by the cluster on http://127.0.0.1:8000) only displays:
each button asks this runner to start one fixed command from SCENARIOS, and
the runner streams the command and its output back. Commands run here, as the
user who started the runner, and are mirrored to this terminal.

Only the commands below can run, the server listens on loopback only, and
requests must come from an allowed page origin with the X-ModelGuard-Demo
header (which a cross-site page cannot send without a CORS preflight).
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PORT = 8765
# The frontend through the port-forward, and through the Minikube NodePort (minikube ip -p modelguard).
DEFAULT_ORIGINS = ("http://127.0.0.1:8000", "http://localhost:8000", "http://192.168.58.2:30080")
HEADER = "X-ModelGuard-Demo"
MAX_LINES = 20000
PYTHON = sys.executable

SCENARIOS = {
    "bad": {
        "title": "Bad release",
        "summary": "30% of traffic uses unseen transaction types or omits shipping fields, and a model that passed "
                   "its offline tests but breaks on those inputs is released.",
        "expect": "The live judge stops the canary at 10% and Argo rolls back. Traffic returns to normal afterwards.",
        "minutes": "6-8",
        "group": "generator",
        "command": [PYTHON, "-m", "app.scenario", "bad", "--follow", "--reset"],
    },
    "drift": {
        "title": "Data drift",
        "summary": "The traffic generator multiplies transaction amounts by 4. The drift job compares live requests "
                   "with the training baseline every 5 minutes.",
        "expect": "The drift alert fires, Jenkins retrains on the shifted data, and the new model passes the same "
                  "canary gate. The next drift check is stable.",
        "minutes": "10-15",
        "group": "generator",
        "command": [PYTHON, "-m", "app.scenario", "drift", "--amount-multiplier", "4", "--follow"],
    },
    "load": {
        "title": "Load spike",
        "summary": "An in-cluster load Job sends requests from 24 workers for 3 minutes.",
        "expect": "CPU rises and the HPA adds serving pods (up to 16).",
        "minutes": "4",
        "group": "load",
        "command": [PYTHON, "-m", "app.loadtest", "spike", "--spike-workers", "24", "--spike-duration", "180",
                    "--no-mlflow"],
    },
    "normal": {
        "title": "Reset traffic",
        "summary": "The traffic generator goes back to ordinary transactions.",
        "expect": "Generator restarts with no amount shift and no anomalies.",
        "minutes": "<1",
        "group": "generator",
        "command": [PYTHON, "-m", "app.scenario", "normal"],
    },
    "status": {
        "title": "Cluster status",
        "summary": "Generator settings, the rollout, recent analysis runs and the HPA.",
        "expect": "A snapshot; nothing changes.",
        "minutes": "<1",
        "group": None,
        "command": [PYTHON, "-m", "app.scenario", "status"],
    },
}


@dataclass
class Run:
    id: int
    scenario: str
    command: list[str]
    started: float = field(default_factory=time.time)
    events: list[dict] = field(default_factory=list)
    process: subprocess.Popen | None = None
    returncode: int | None = None
    finished: float | None = None
    stopping: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, kind: str, text: str = "", **extra) -> None:
        with self.lock:
            self.events.append({"i": len(self.events), "type": kind, "text": text, "time": time.time(), **extra})
            if len(self.events) > MAX_LINES:
                # Keep the command line and the latest output; indices stay unique.
                del self.events[1:len(self.events) - MAX_LINES + 1]
        print(f"[{self.scenario}] {text}" if kind != "exit" else f"[{self.scenario}] exit status {extra.get('code')}",
              flush=True)

    def since(self, index: int) -> list[dict]:
        with self.lock:
            return [event for event in self.events if event["i"] >= index]

    @property
    def running(self) -> bool:
        return self.returncode is None

    def describe(self) -> dict:
        return {"id": self.id, "scenario": self.scenario, "started": self.started, "finished": self.finished,
                "running": self.running, "returncode": self.returncode}


def display(command: list[str]) -> str:
    return shlex.join(command)


class Runner:
    def __init__(self, scenarios: dict = SCENARIOS, cwd: Path = REPO_ROOT):
        self.scenarios, self.cwd = scenarios, cwd
        self.runs: dict[int, Run] = {}
        self.latest: dict[str, int] = {}
        self.ids = itertools.count(1)
        self.lock = threading.Lock()

    def start(self, scenario: str) -> Run:
        if scenario not in self.scenarios:
            raise HTTPException(404, "Unknown scenario")
        spec = self.scenarios[scenario]
        with self.lock:
            for other, run_id in self.latest.items():
                run = self.runs[run_id]
                if not run.running:
                    continue
                if other == scenario:
                    raise HTTPException(409, f"{spec['title']} is already running")
                group = self.scenarios[other]["group"]
                if group and group == spec["group"]:
                    raise HTTPException(409, f"{self.scenarios[other]['title']} is running and also changes the "
                                             "traffic generator; stop it or wait for it to finish")
            run = Run(next(self.ids), scenario, list(spec["command"]))
            self.runs[run.id] = run
            self.latest[scenario] = run.id
        run.add("command", f"$ {display(run.command)}")
        environment = {**os.environ, "PYTHONUNBUFFERED": "1", "MLFLOW_DISABLE_AGENT_HINT": "1"}
        try:
            run.process = subprocess.Popen(run.command, cwd=self.cwd, env=environment, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, text=True,
                                           bufsize=1, start_new_session=True)
        except OSError as error:
            run.add("output", f"could not start: {error}")
            self.complete(run, 127)
            return run
        threading.Thread(target=self.pump, args=(run,), daemon=True).start()
        return run

    def pump(self, run: Run) -> None:
        for line in run.process.stdout:
            run.add("output", line.rstrip("\n"))
        self.complete(run, run.process.wait())

    def complete(self, run: Run, code: int) -> None:
        run.finished = time.time()
        run.returncode = code
        run.add("exit", code=code, seconds=round(run.finished - run.started, 1), stopped=run.stopping)

    def stop(self, run_id: int) -> Run:
        run = self.runs.get(run_id)
        if run is None:
            raise HTTPException(404, "Unknown run")
        if run.running and run.process is not None and not run.stopping:
            run.stopping = True
            run.add("info", "^C  stop requested: sending SIGINT so the scenario can clean up")
            os.killpg(run.process.pid, signal.SIGINT)
            threading.Thread(target=self.escalate, args=(run,), daemon=True).start()
        return run

    @staticmethod
    def escalate(run: Run, grace: float = 30.0) -> None:
        try:
            run.process.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            run.add("info", "still running after SIGINT: sending SIGTERM")
            os.killpg(run.process.pid, signal.SIGTERM)

    def listing(self) -> list[dict]:
        listing = []
        for key, spec in self.scenarios.items():
            run = self.runs.get(self.latest.get(key, -1))
            listing.append({"id": key, "title": spec["title"], "summary": spec["summary"], "expect": spec["expect"],
                            "minutes": spec["minutes"], "command": display(spec["command"]),
                            "run": run.describe() if run else None})
        return listing


def create_app(runner: Runner | None = None, origins: tuple[str, ...] = DEFAULT_ORIGINS,
               port: int = DEFAULT_PORT) -> FastAPI:
    runner = runner or Runner()
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    app = FastAPI(title="ModelGuard demo runner", docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        # Loopback Host only (blocks DNS rebinding), an allowed Origin when a
        # browser sends one, and the custom header on every state change.
        if request.headers.get("host") not in hosts:
            return JSONResponse({"detail": "Host not allowed"}, status_code=403)
        origin = request.headers.get("origin")
        if origin is not None and origin not in origins:
            return JSONResponse({"detail": "Origin not allowed"}, status_code=403)
        if request.method == "POST" and request.headers.get(HEADER) != "1":
            return JSONResponse({"detail": f"{HEADER} header required"}, status_code=403)
        return await call_next(request)

    # Added after the guard so it runs first and answers preflights itself.
    app.add_middleware(CORSMiddleware, allow_origins=list(origins), allow_methods=["GET", "POST"],
                       allow_headers=[HEADER])

    @app.get("/api/health")
    def health():
        return {"status": "ok", "cwd": str(runner.cwd)}

    @app.get("/api/scenarios")
    def scenarios():
        return runner.listing()

    @app.post("/api/scenarios/{scenario}/run")
    def start(scenario: str):
        return runner.start(scenario).describe()

    @app.post("/api/runs/{run_id}/stop")
    def stop(run_id: int):
        return runner.stop(run_id).describe()

    @app.get("/api/runs/{run_id}/events")
    async def events(run_id: int, request: Request, after: int = -1):
        run = runner.runs.get(run_id)
        if run is None:
            raise HTTPException(404, "Unknown run")
        last = request.headers.get("last-event-id")
        index = int(last) + 1 if last and last.isdigit() else after + 1

        async def stream():
            nonlocal index
            while True:
                batch = run.since(index)
                for event in batch:
                    yield f"id: {event['i']}\ndata: {json.dumps(event)}\n\n"
                    index = event["i"] + 1
                if batch and batch[-1]["type"] == "exit":
                    return
                if await request.is_disconnected():
                    return
                if not batch:
                    yield ": keep-alive\n\n"
                await asyncio.sleep(0.25)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--origin", action="append", help="Allowed frontend origin (repeatable); "
                                                          f"default {', '.join(DEFAULT_ORIGINS)}")
    args = parser.parse_args()
    origins = tuple(args.origin or DEFAULT_ORIGINS)
    print(f"ModelGuard demo runner on http://127.0.0.1:{args.port} for {', '.join(origins)}", flush=True)
    print(f"Commands run in {REPO_ROOT} with {PYTHON}; their output is mirrored here.", flush=True)
    uvicorn.run(create_app(origins=origins, port=args.port), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
