"""
Utilities to train customer risk classification and fraud detection models.

This script loads the synthetic dataset, performs preprocessing,
trains multiple classifiers, evaluates them, and persists the trained
artifacts for use in the Streamlit dashboard.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_PATH = Path("data/transactions.csv")
MODEL_PATH = Path("models/fraud_model.pkl")
METRICS_PATH = Path("models/model_metrics.json")


@dataclass
class ModelMetrics:
    accuracy: float
    f1_macro: float
    f1_weighted: float
    confusion_matrix: List[List[int]]
    classification_report: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "accuracy": self.accuracy,
            "f1_macro": self.f1_macro,
            "f1_weighted": self.f1_weighted,
            "confusion_matrix": self.confusion_matrix,
            "classification_report": self.classification_report,
        }


def load_data() -> pd.DataFrame:
    """Load the synthetic transactions dataset."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Expected dataset at {DATA_PATH}. Generate it before training."
        )
    return pd.read_csv(DATA_PATH)


def build_preprocessor(feature_cols: List[str]) -> ColumnTransformer:
    """Create a preprocessing pipeline for numeric features."""
    return ColumnTransformer(
        transformers=[("num", StandardScaler(), feature_cols)],
        remainder="drop",
    )


def compute_metrics(y_true, y_pred) -> ModelMetrics:
    """Compute evaluation metrics for classification problems."""
    return ModelMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        f1_macro=float(f1_score(y_true, y_pred, average="macro")),
        f1_weighted=float(f1_score(y_true, y_pred, average="weighted")),
        confusion_matrix=confusion_matrix(y_true, y_pred).tolist(),
        classification_report=classification_report(y_true, y_pred),
    )


def train_models() -> Dict[str, object]:
    """Train risk classification and fraud detection models."""
    df = load_data()

    feature_cols = [
        "age",
        "income",
        "transactions_per_month",
        "avg_transaction_amount",
        "credit_score",
        "late_payments",
    ]

    X = df[feature_cols]
    y = df["risk_level"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    logistic_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(feature_cols)),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    multi_class="auto",
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    tree_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(feature_cols)),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=6,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    logistic_pipeline.fit(X_train, y_train)
    tree_pipeline.fit(X_train, y_train)

    logistic_metrics = compute_metrics(y_test, logistic_pipeline.predict(X_test))
    tree_metrics = compute_metrics(y_test, tree_pipeline.predict(X_test))

    iso_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(feature_cols)),
            (
                "detector",
                IsolationForest(
                    contamination=0.1,
                    random_state=42,
                    n_estimators=300,
                ),
            ),
        ]
    )
    iso_pipeline.fit(X)
    fraud_pred = np.where(iso_pipeline.predict(X) == -1, 1, 0)
    fraud_metrics = compute_metrics(df["fraud_flag"], fraud_pred)

    best_model_name = (
        "logistic_regression"
        if logistic_metrics.f1_macro >= tree_metrics.f1_macro
        else "decision_tree"
    )
    best_risk_model = (
        logistic_pipeline if best_model_name == "logistic_regression" else tree_pipeline
    )

    model_bundle = {
        "best_risk_model_name": best_model_name,
        "risk_models": {
            "logistic_regression": logistic_pipeline,
            "decision_tree": tree_pipeline,
        },
        "isolation_forest": iso_pipeline,
        "feature_columns": feature_cols,
        "class_labels": best_risk_model.classes_.tolist(),
    }

    metrics_payload = {
        "logistic_regression": logistic_metrics.to_dict(),
        "decision_tree": tree_metrics.to_dict(),
        "isolation_forest": fraud_metrics.to_dict(),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2))

    return {
        "bundle": model_bundle,
        "metrics": metrics_payload,
    }


if __name__ == "__main__":
    results = train_models()
    print("Training complete.")
    print(
        json.dumps(
            {
                "best_model": results["bundle"]["best_risk_model_name"],
                "metrics": results["metrics"],
            },
            indent=2,
        )
    )


