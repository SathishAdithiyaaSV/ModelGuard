"""FastAPI service for online fraud predictions."""

from __future__ import annotations

import os
import json
import logging
import sqlite3
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator

from app.features import FEATURE_COLUMNS, UnsupportedInputError, transaction_to_features
from app.observations import latest_drift_check, record

REQUESTS = Counter("modelguard_requests_total", "Prediction HTTP requests", ["status"])
LATENCY = Histogram("modelguard_request_duration_seconds", "Prediction request latency")
SCORES = Histogram("modelguard_fraud_score", "Fraud probability distribution", buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0))
DECISIONS = Counter("modelguard_decisions_total", "Fraud decisions", ["decision"])
logger = logging.getLogger("uvicorn.error")


def _drift_value(field: str) -> float:
    db_path = os.getenv("TRAFFIC_DB_PATH")
    if not db_path:
        return float("nan")
    try:
        check = latest_drift_check(db_path)
    except (OSError, sqlite3.Error):
        return float("nan")
    if check is None:
        return float("nan")
    return float(check[field])


DRIFT_DETECTED = Gauge("modelguard_drift_detected", "1 when the latest scheduled drift check found drift")
DRIFT_DETECTED.set_function(lambda: _drift_value("drifted"))
DRIFT_CHECKED = Gauge("modelguard_drift_last_check_timestamp_seconds", "Time of the latest scheduled drift check")
DRIFT_CHECKED.set_function(lambda: _drift_value("timestamp"))
DRIFT_STATISTIC = Gauge("modelguard_drift_max_ks_statistic", "Largest KS statistic in the latest drift check")
DRIFT_STATISTIC.set_function(lambda: _drift_value("max_statistic"))


class Transaction(BaseModel):
    tx_amount: float = Field(gt=0, examples=[125.50])
    tx_type: str = Field(min_length=1, max_length=16, examples=["CNP"])
    tx_datetime: str = Field(examples=["2025-02-01T13:45:00"])
    terminal_id: int = Field(ge=0)
    merchant_id: int = Field(ge=0)
    bill_lat: float = Field(ge=-90, le=90)
    bill_long: float = Field(ge=-180, le=180)
    term_lat: float = Field(ge=-90, le=90)
    term_long: float = Field(ge=-180, le=180)
    # Shipping coordinates are absent for some channels (for example, in-store
    # purchases with no delivery address); the model scores them as missing.
    shipp_lat: float | None = Field(default=None, ge=-90, le=90)
    shipp_long: float | None = Field(default=None, ge=-180, le=180)

    @field_validator("tx_type")
    @classmethod
    def valid_transaction_type(cls, value: str) -> str:
        # New payment channels may appear before a model has seen them; known
        # channels are CP and CNP, and any other alphanumeric code is accepted.
        value = value.upper()
        if not value.replace("_", "").isalnum():
            raise ValueError("tx_type must be an alphanumeric channel code such as CP or CNP")
        return value

    @field_validator("tx_datetime")
    @classmethod
    def valid_datetime(cls, value: str) -> str:
        try:
            pd.Timestamp(value)
        except (TypeError, ValueError) as error:
            raise ValueError("tx_datetime must be ISO-8601 compatible") from error
        return value


class Prediction(BaseModel):
    fraud_probability: float
    is_fraud: bool
    threshold: float


def load_artifact(path: str | Path):
    artifact_path = Path(path)
    if not artifact_path.exists():
        raise RuntimeError(f"Model artifact not found: {artifact_path}. Run `python -m app.train` first.")
    return joblib.load(artifact_path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.artifact = load_artifact(os.getenv("MODEL_PATH", "artifacts/fraud_model.joblib"))
    yield


app = FastAPI(title="ModelGuard Fraud API", version="0.1.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
def demo_frontend():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.middleware("http")
async def measure_requests(request: Request, call_next):
    if request.url.path != "/predict" or request.headers.get("X-ModelGuard-Shadow") == "1":
        return await call_next(request)
    started = time.perf_counter()
    status = "500"
    try:
        response = await call_next(request)
        status = str(response.status_code)
        return response
    finally:
        REQUESTS.labels(status=status).inc()
        LATENCY.observe(time.perf_counter() - started)


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(transaction: Transaction, request: Request) -> Prediction:
    artifact = getattr(app.state, "artifact", None)
    if artifact is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    shadow = request.headers.get("X-ModelGuard-Shadow") == "1"
    db_path = os.getenv("TRAFFIC_DB_PATH")
    if not shadow and db_path:
        # Capture before scoring: requests this revision fails on are part of
        # its blast radius and must be replayed by the canary judge.
        try:
            record(db_path, transaction.model_dump(mode="json"), model_version=os.getenv("MODEL_VERSION"))
        except (OSError, ValueError, sqlite3.Error):
            logger.exception("Could not record transaction for release analysis")
    try:
        feature_row = transaction_to_features(transaction.model_dump(), artifact.get("input_policy", "robust"))
    except UnsupportedInputError as error:
        logger.error(json.dumps({"event": "prediction_error", "error": str(error),
                                 "model_version": os.getenv("MODEL_VERSION", "unknown"),
                                 "git_sha": os.getenv("GIT_SHA", "unknown")}))
        raise HTTPException(status_code=500, detail="Model could not score this transaction") from error
    frame = pd.DataFrame([feature_row], columns=artifact.get("feature_columns", FEATURE_COLUMNS))
    probability = float(artifact["model"].predict_proba(frame)[0, 1])
    threshold = float(os.getenv("FRAUD_THRESHOLD", "0.5"))
    if not shadow:
        SCORES.observe(probability)
        DECISIONS.labels(decision="flag" if probability >= threshold else "allow").inc()
        logger.info(json.dumps({"event": "prediction", "fraud_probability": probability,
                            "decision": "flag" if probability >= threshold else "allow",
                            "features": {key: (None if value != value else value) for key, value in feature_row.items()},
                            "model_version": os.getenv("MODEL_VERSION", "unknown"),
                            "git_sha": os.getenv("GIT_SHA", "unknown")}))
    return Prediction(fraud_probability=probability, is_fraud=probability >= threshold, threshold=threshold)
