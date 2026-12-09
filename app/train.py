"""Generate SynCCFD data and train the fraud-scoring XGBoost model."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.xgboost
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from synccfd import DatasetGenerator
from synccfd.simulator.config import FraudConfig
from xgboost import XGBClassifier

from app.features import FEATURE_COLUMNS, dataframe_to_features


def generate_transactions(n_customers: int = 500, n_terminals: int = 750, days: int = 45, random_state: int = 42):
    """Generate reproducible labeled transactions with all five fraud scenarios."""
    generator = DatasetGenerator(
        n_customers=n_customers,
        n_terminals=n_terminals,
        nb_days=days,
        start_date="2025-01-01",
        random_state=random_state,
        fraud=FraudConfig.realistic(),
    )
    _, _, transactions = generator.generate()
    return transactions


def train_model(transactions, model_path: str | Path, simulation_params: dict | None = None) -> dict[str, float | int]:
    """Train and persist an XGBoost classifier; return held-out quality metadata."""
    model_path = Path(model_path)
    features = dataframe_to_features(transactions)
    target = transactions["TX_FRAUD"].astype(int)
    if target.nunique() < 2:
        raise ValueError("Generated data has one class; increase simulation size or fraud rate.")
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=42, stratify=target
    )
    positives, negatives = int(y_train.sum()), int((y_train == 0).sum())
    model = XGBClassifier(
        n_estimators=120, max_depth=5, learning_rate=0.08, subsample=0.85,
        colsample_bytree=0.9, eval_metric="logloss", random_state=42,
        scale_pos_weight=negatives / max(positives, 1), n_jobs=1,
    )
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    metrics = {
        "rows": int(len(transactions)), "fraud_rows": int(target.sum()),
        "test_fraud_rows": int(y_test.sum()),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "average_precision": float(average_precision_score(y_test, probabilities)),
    }
    gate_model(metrics)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_columns": FEATURE_COLUMNS, "metrics": metrics}, model_path)
    model_path.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    x_train.to_csv(model_path.with_suffix(".baseline.csv"), index=False)
    model_path.with_suffix(".metadata.json").write_text(json.dumps(simulation_params or {}, indent=2), encoding="utf-8")
    mlflow.set_experiment("modelguard-fraud")
    with mlflow.start_run():
        if os.getenv("GIT_COMMIT"):
            mlflow.set_tag("git_commit", os.environ["GIT_COMMIT"])
        mlflow.log_params({**model.get_params(), **(simulation_params or {})})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(model_path), artifact_path="serving")
        mlflow.log_artifact(str(model_path.with_suffix(".metrics.json")), artifact_path="serving")
        mlflow.log_artifact(str(model_path.with_suffix(".baseline.csv")), artifact_path="serving")
        mlflow.log_artifact(str(model_path.with_suffix(".metadata.json")), artifact_path="serving")
        mlflow.xgboost.log_model(model, name="model", registered_model_name="modelguard-fraud")
    return metrics


def gate_model(metrics: dict) -> None:
    """Reject models with insufficient held-out frauds or poor offline scores."""
    min_frauds = int(os.getenv("MIN_TEST_FRAUDS", "5"))
    min_auc = float(os.getenv("MIN_ROC_AUC", "0.80"))
    min_ap = float(os.getenv("MIN_AVERAGE_PRECISION", "0.05"))
    if (not all(math.isfinite(float(metrics[key])) for key in ("test_fraud_rows", "roc_auc", "average_precision"))
            or metrics["test_fraud_rows"] < min_frauds or metrics["roc_auc"] < min_auc
            or metrics["average_precision"] < min_ap):
        raise ValueError(f"Offline model gate failed: {metrics}; required test_fraud_rows >= {min_frauds}, roc_auc >= {min_auc}, average_precision >= {min_ap}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate SynCCFD data and train XGBoost.")
    parser.add_argument("--model-path", default="artifacts/fraud_model.joblib")
    parser.add_argument("--customers", type=int, default=500)
    parser.add_argument("--terminals", type=int, default=750)
    parser.add_argument("--days", type=int, default=45)
    parser.add_argument("--amount-multiplier", type=float, default=1.0)
    arguments = parser.parse_args()
    if not math.isfinite(arguments.amount_multiplier) or arguments.amount_multiplier <= 0:
        parser.error("amount multiplier must be finite and positive")
    transactions = generate_transactions(arguments.customers, arguments.terminals, arguments.days)
    transactions["TX_AMOUNT"] = transactions["TX_AMOUNT"] * arguments.amount_multiplier
    metrics = train_model(transactions, arguments.model_path, {
        "simulation_customers": arguments.customers, "simulation_terminals": arguments.terminals,
        "simulation_days": arguments.days, "simulation_seed": 42,
        "simulation_amount_multiplier": arguments.amount_multiplier,
    })
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
