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
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator

from app.features import FEATURE_COLUMNS, transaction_to_features
from app.observations import record

REQUESTS = Counter("modelguard_requests_total", "Prediction HTTP requests", ["status"])
LATENCY = Histogram("modelguard_request_duration_seconds", "Prediction request latency")
SCORES = Histogram("modelguard_fraud_score", "Fraud probability distribution", buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0))
DECISIONS = Counter("modelguard_decisions_total", "Fraud decisions", ["decision"])
logger = logging.getLogger("uvicorn.error")


class Transaction(BaseModel):
    tx_amount: float = Field(gt=0, examples=[125.50])
    tx_type: str = Field(examples=["CNP"])
    tx_datetime: str = Field(examples=["2025-02-01T13:45:00"])
    terminal_id: int = Field(ge=0)
    merchant_id: int = Field(ge=0)
    bill_lat: float = Field(ge=-90, le=90)
    bill_long: float = Field(ge=-180, le=180)
    term_lat: float = Field(ge=-90, le=90)
    term_long: float = Field(ge=-180, le=180)
    shipp_lat: float = Field(ge=-90, le=90)
    shipp_long: float = Field(ge=-180, le=180)

    @field_validator("tx_type")
    @classmethod
    def valid_transaction_type(cls, value: str) -> str:
        value = value.upper()
        if value not in {"CP", "CNP"}:
            raise ValueError("tx_type must be CP or CNP")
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
    feature_row = transaction_to_features(transaction.model_dump())
    frame = pd.DataFrame([feature_row], columns=artifact.get("feature_columns", FEATURE_COLUMNS))
    probability = float(artifact["model"].predict_proba(frame)[0, 1])
    threshold = float(os.getenv("FRAUD_THRESHOLD", "0.5"))
    shadow = request.headers.get("X-ModelGuard-Shadow") == "1"
    if not shadow:
        SCORES.observe(probability)
        DECISIONS.labels(decision="flag" if probability >= threshold else "allow").inc()
        db_path = os.getenv("TRAFFIC_DB_PATH")
        if db_path:
            try:
                record(db_path, transaction.model_dump(mode="json"))
            except (OSError, ValueError, sqlite3.Error):
                logger.exception("Could not record transaction for release analysis")
        logger.info(json.dumps({"event": "prediction", "fraud_probability": probability,
                            "decision": "flag" if probability >= threshold else "allow",
                            "features": feature_row,
                            "model_version": os.getenv("MODEL_VERSION", "unknown"),
                            "git_sha": os.getenv("GIT_SHA", "unknown")}))
    return Prediction(fraud_probability=probability, is_fraud=probability >= threshold, threshold=threshold)
