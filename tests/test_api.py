from contextlib import asynccontextmanager

import numpy as np
from fastapi.testclient import TestClient

from app import main


class StubModel:
    def predict_proba(self, _frame):
        return np.array([[0.2, 0.8]])


@asynccontextmanager
async def fake_lifespan(app):
    app.state.artifact = {"model": StubModel(), "feature_columns": main.FEATURE_COLUMNS}
    yield


def client():
    main.app.router.lifespan_context = fake_lifespan
    return TestClient(main.app)


PAYLOAD = {
    "tx_amount": 250.0, "tx_type": "CNP", "tx_datetime": "2025-02-01T13:45:00",
    "terminal_id": 3, "merchant_id": 9, "bill_lat": -23.5, "bill_long": -46.6,
    "term_lat": -22.9, "term_long": -43.2, "shipp_lat": -22.9, "shipp_long": -43.2,
}


def test_health_endpoint():
    with client() as test_client:
        assert test_client.get("/health").json() == {"status": "ok"}


def test_prediction_endpoint_returns_probability_and_decision():
    with client() as test_client:
        response = test_client.post("/predict", json=PAYLOAD)
    assert response.status_code == 200
    assert response.json()["fraud_probability"] == 0.8
    assert response.json()["is_fraud"] is True


def test_prediction_rejects_malformed_transaction_type():
    with client() as test_client:
        response = test_client.post("/predict", json={**PAYLOAD, "tx_type": "C$P"})
    assert response.status_code == 422


def test_robust_model_scores_unseen_channels_and_missing_shipping():
    payload = {key: value for key, value in PAYLOAD.items() if not key.startswith("shipp_")}
    with client() as test_client:
        assert test_client.post("/predict", json={**PAYLOAD, "tx_type": "WALLET"}).status_code == 200
        assert test_client.post("/predict", json=payload).status_code == 200


def test_brittle_model_fails_on_unseen_channel(monkeypatch):
    @asynccontextmanager
    async def brittle_lifespan(app):
        app.state.artifact = {"model": StubModel(), "feature_columns": main.FEATURE_COLUMNS, "input_policy": "brittle"}
        yield
    main.app.router.lifespan_context = brittle_lifespan
    with TestClient(main.app) as test_client:
        assert test_client.post("/predict", json=PAYLOAD).status_code == 200
        assert test_client.post("/predict", json={**PAYLOAD, "tx_type": "WALLET"}).status_code == 500
        metrics = test_client.get("/metrics").text
    assert 'modelguard_requests_total{status="500"}' in metrics


def test_failed_live_requests_count_toward_blast_radius(monkeypatch, tmp_path):
    from app.observations import release_stats
    store = str(tmp_path / "traffic.sqlite")
    monkeypatch.setenv("TRAFFIC_DB_PATH", store)
    monkeypatch.setenv("MODEL_VERSION", "brittle")

    @asynccontextmanager
    async def brittle_lifespan(app):
        app.state.artifact = {"model": StubModel(), "feature_columns": main.FEATURE_COLUMNS, "input_policy": "brittle"}
        yield
    main.app.router.lifespan_context = brittle_lifespan
    with TestClient(main.app) as test_client:
        assert test_client.post("/predict", json={**PAYLOAD, "tx_type": "WALLET"}).status_code == 500
    assert release_stats(store, "brittle", since=0)["canary_served"] == 1


def test_prediction_records_prometheus_metrics():
    with client() as test_client:
        test_client.post("/predict", json=PAYLOAD)
        metrics = test_client.get("/metrics")
    assert metrics.status_code == 200
    assert 'modelguard_decisions_total{decision="flag"}' in metrics.text
    assert 'modelguard_requests_total{status="200"}' in metrics.text


def test_shadow_requests_do_not_get_captured(monkeypatch, tmp_path):
    from app.observations import recent
    store = str(tmp_path / "traffic.sqlite")
    monkeypatch.setenv("TRAFFIC_DB_PATH", store)
    with client() as test_client:
        assert test_client.post("/predict", json=PAYLOAD).status_code == 200
        assert test_client.post("/predict", json=PAYLOAD, headers={"X-ModelGuard-Shadow": "1"}).status_code == 200
    assert len(recent(store, since=0)) == 1


def test_captured_requests_record_serving_revision(monkeypatch, tmp_path):
    from app.observations import release_stats
    store = str(tmp_path / "traffic.sqlite")
    monkeypatch.setenv("TRAFFIC_DB_PATH", store)
    monkeypatch.setenv("MODEL_VERSION", "canaryhash")
    with client() as test_client:
        test_client.post("/predict", json=PAYLOAD)
    assert release_stats(store, "canaryhash", since=0)["canary_served"] == 1
