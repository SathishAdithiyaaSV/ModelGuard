import pandas as pd

from app.drift_trigger import require_queued, run, vault_credentials
from app.features import FEATURE_COLUMNS
from app.observations import record


def test_drift_waits_for_a_running_build_but_has_no_time_freeze(tmp_path, monkeypatch):
    baseline = pd.DataFrame({column: [1.0] * 100 for column in FEATURE_COLUMNS})
    baseline_path = tmp_path / "baseline.csv"
    baseline.to_csv(baseline_path, index=False)
    database = str(tmp_path / "requests.sqlite")
    payload = {"tx_amount": 10, "tx_type": "CP", "tx_datetime": "2025-01-01T13:00:00",
               "terminal_id": 1, "merchant_id": 1, "bill_lat": 0, "bill_long": 0,
               "term_lat": 0, "term_long": 0, "shipp_lat": 0, "shipp_long": 0}
    for _ in range(100):
        record(database, payload)
    calls = []
    jenkins = {"inQueue": False, "lastBuild": {"building": False}}

    class Response:
        status_code = 201
        headers = {"Location": "http://jenkins/queue/item/1/"}
        def raise_for_status(self):
            pass

    class JobResponse:
        def raise_for_status(self):
            pass
        def json(self):
            return jenkins

    def post(url, **kwargs):
        calls.append((url, kwargs["data"]))
        jenkins["inQueue"] = True
        return Response()

    def get(url, **kwargs):
        assert url == "http://jenkins/job/ModelGuard/api/json"
        assert kwargs["auth"] == ("user", "token")
        return JobResponse()

    monkeypatch.setattr("app.drift_trigger.httpx.post", post)
    monkeypatch.setattr("app.drift_trigger.httpx.get", get)
    first = run(database, str(baseline_path), "http://jenkins", "user", "token")
    assert first["result"] == "triggered"
    assert first["amount_multiplier"] == 4.0

    # The retrain is queued, then running: later checks do not queue duplicates.
    assert run(database, str(baseline_path), "http://jenkins", "user", "token")["result"] == "pending"
    jenkins.update(inQueue=False, lastBuild={"building": True})
    assert run(database, str(baseline_path), "http://jenkins", "user", "token")["result"] == "pending"
    assert len(calls) == 1

    # As soon as that build has finished, drift that remains retrains again at once.
    jenkins.update(lastBuild={"building": False})
    assert run(database, str(baseline_path), "http://jenkins", "user", "token")["result"] == "triggered"
    assert len(calls) == 2


def test_vault_kubernetes_auth_reads_only_expected_secret(tmp_path, monkeypatch):
    jwt_path = tmp_path / "jwt"
    jwt_path.write_text("service-account-jwt", encoding="utf-8")
    class Response:
        def __init__(self, body): self.body = body
        def raise_for_status(self): pass
        def json(self): return self.body
    def login(url, json, timeout):
        assert url.endswith("/v1/auth/kubernetes/login")
        assert json == {"role": "modelguard-drift", "jwt": "service-account-jwt"}
        return Response({"auth": {"client_token": "vault-token"}})
    def secret(url, headers, timeout):
        assert url.endswith("/v1/secret/data/modelguard/jenkins")
        assert headers == {"X-Vault-Token": "vault-token"}
        return Response({"data": {"data": {"username": "jenkins", "api_token": "api-token"}}})
    monkeypatch.setattr("app.drift_trigger.httpx.post", login)
    monkeypatch.setattr("app.drift_trigger.httpx.get", secret)
    assert vault_credentials("http://vault", "modelguard-drift", str(jwt_path)) == ("jenkins", "api-token")


def test_jenkins_queue_answers_are_accepted():
    import httpx
    import pytest
    queued = httpx.Response(201, headers={"Location": "http://jenkins/queue/item/9/"})
    redirected = httpx.Response(303, headers={"Location": "http://jenkins/queue/item/767/"})
    assert require_queued(queued) == "http://jenkins/queue/item/9/"
    assert require_queued(redirected) == "http://jenkins/queue/item/767/"
    for refused in (httpx.Response(403), httpx.Response(302, headers={"Location": "http://jenkins/login"})):
        with pytest.raises(RuntimeError):
            require_queued(refused)
