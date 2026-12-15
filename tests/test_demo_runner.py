import json
import sys
import time

from fastapi.testclient import TestClient

from app.demo_runner import HEADER, Runner, create_app

ORIGIN = "http://127.0.0.1:8000"
SCENARIOS = {
    "echo": {"title": "Echo", "summary": "", "expect": "", "minutes": "<1", "group": "generator",
             "command": [sys.executable, "-c", "print('hello'); print('world')"]},
    "sleep": {"title": "Sleep", "summary": "", "expect": "", "minutes": "<1", "group": "generator",
              "command": [sys.executable, "-c", "import time; print('started', flush=True); time.sleep(30)"]},
    "other": {"title": "Other", "summary": "", "expect": "", "minutes": "<1", "group": "load",
              "command": [sys.executable, "-c", "print('ok')"]},
}


def client():
    runner = Runner(SCENARIOS)
    return TestClient(create_app(runner), base_url="http://127.0.0.1:8765"), runner


def post(test_client, path, **headers):
    return test_client.post(path, headers={HEADER: "1", "origin": ORIGIN, **headers})


def wait(run, timeout=10):
    deadline = time.time() + timeout
    while run.running and time.time() < deadline:
        time.sleep(0.05)
    assert not run.running


def test_runs_fixed_command_and_streams_output():
    test_client, runner = client()
    response = post(test_client, "/api/scenarios/echo/run")
    assert response.status_code == 200
    run = runner.runs[response.json()["id"]]
    wait(run)
    with test_client.stream("GET", f"/api/runs/{run.id}/events", headers={"origin": ORIGIN}) as stream:
        events = [json.loads(line[6:]) for line in stream.iter_lines() if line.startswith("data: ")]
    assert events[0]["type"] == "command" and events[0]["text"].startswith("$ ")
    assert [e["text"] for e in events if e["type"] == "output"] == ["hello", "world"]
    assert events[-1] == {**events[-1], "type": "exit", "code": 0}
    # Resuming after a reconnect skips what the browser already has.
    with test_client.stream("GET", f"/api/runs/{run.id}/events", headers={"last-event-id": "1"}) as stream:
        resumed = [json.loads(line[6:]) for line in stream.iter_lines() if line.startswith("data: ")]
    assert [e["i"] for e in resumed] == [2, 3]


def test_rejects_unknown_scenario_and_cross_site_requests():
    test_client, _ = client()
    assert post(test_client, "/api/scenarios/rm/run").status_code == 404
    assert post(test_client, "/api/scenarios/echo/run", origin="https://evil.example").status_code == 403
    assert test_client.post("/api/scenarios/echo/run", headers={"origin": ORIGIN}).status_code == 403
    evil_host = TestClient(create_app(Runner(SCENARIOS)), base_url="http://attacker.example:8765")
    assert post(evil_host, "/api/scenarios/echo/run").status_code == 403


def test_preflight_allows_only_frontend_origin():
    test_client, _ = client()
    allowed = test_client.options("/api/scenarios/echo/run", headers={
        "origin": ORIGIN, "access-control-request-method": "POST", "access-control-request-headers": HEADER})
    assert allowed.headers["access-control-allow-origin"] == ORIGIN
    denied = test_client.options("/api/scenarios/echo/run", headers={
        "origin": "https://evil.example", "access-control-request-method": "POST"})
    assert "access-control-allow-origin" not in denied.headers


def test_one_traffic_scenario_at_a_time_and_stop():
    test_client, runner = client()
    first = post(test_client, "/api/scenarios/sleep/run").json()
    assert post(test_client, "/api/scenarios/sleep/run").status_code == 409
    assert post(test_client, "/api/scenarios/echo/run").status_code == 409
    assert post(test_client, "/api/scenarios/other/run").status_code == 200
    run = runner.runs[first["id"]]
    deadline = time.time() + 10
    while not any(e["text"] == "started" for e in run.since(0)) and time.time() < deadline:
        time.sleep(0.05)
    assert post(test_client, f"/api/runs/{run.id}/stop").status_code == 200
    wait(run)
    assert run.returncode != 0 and run.events[-1]["stopped"] is True
    listing = {item["id"]: item for item in test_client.get("/api/scenarios").json()}
    assert listing["sleep"]["run"]["running"] is False
    assert listing["echo"]["command"].endswith(" -c 'print('\"'\"'hello'\"'\"'); print('\"'\"'world'\"'\"')'")


def test_nodeport_frontend_origin_is_allowed():
    from app import demo_runner
    assert "http://192.168.58.2:30080" in demo_runner.DEFAULT_ORIGINS
