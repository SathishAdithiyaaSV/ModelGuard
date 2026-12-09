"""Package the existing demo model with a reconstructed training baseline.

This migration is specific to the original 150-customer, 250-terminal,
20-day, seed-42 simulation recorded in the project history. It does not
retrain or modify the model; it evaluates it on an independently seeded run.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import joblib
import mlflow
import mlflow.xgboost
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from app.features import dataframe_to_features
from app.train import gate_model, generate_transactions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stable-model", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.resolve() == Path(args.stable_model).resolve():
        parser.error("output must not overwrite the existing stable model")
    artifact = joblib.load(args.stable_model)
    original = generate_transactions(150, 250, 20, random_state=42)
    features = dataframe_to_features(original)
    baseline, _, _, _ = train_test_split(features, original.TX_FRAUD.astype(int), test_size=0.25, random_state=42, stratify=original.TX_FRAUD.astype(int))
    evaluation = generate_transactions(500, 750, 45, random_state=43)
    labels = evaluation.TX_FRAUD.astype(int)
    scores = artifact["model"].predict_proba(dataframe_to_features(evaluation))[:, 1]
    metrics = {"test_fraud_rows": int(labels.sum()), "roc_auc": float(roc_auc_score(labels, scores)),
               "average_precision": float(average_precision_score(labels, scores))}
    gate_model(metrics)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.stable_model, destination)
    baseline.to_csv(destination.with_suffix(".baseline.csv"), index=False)
    metadata = {"simulation_customers": 150, "simulation_terminals": 250, "simulation_days": 20,
                "simulation_seed": 42, "simulation_amount_multiplier": 1.0, "evaluation_seed": 43,
                "purpose": "instrumentation-only migration of existing stable model"}
    destination.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    destination.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    mlflow.set_experiment("modelguard-fraud")
    with mlflow.start_run():
        mlflow.set_tag("migration", "unchanged-stable-model")
        if os.getenv("GIT_COMMIT"):
            mlflow.set_tag("git_commit", os.environ["GIT_COMMIT"])
        mlflow.log_params(metadata)
        mlflow.log_metrics(metrics)
        for file in (destination, destination.with_suffix(".baseline.csv"), destination.with_suffix(".metadata.json"), destination.with_suffix(".metrics.json")):
            mlflow.log_artifact(str(file), artifact_path="serving")
        mlflow.xgboost.log_model(artifact["model"], name="model", registered_model_name="modelguard-fraud")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
