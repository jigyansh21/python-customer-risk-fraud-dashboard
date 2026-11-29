"""
Utilities to train credit default classification and anomaly detection models
on the Kaggle Credit Risk Dataset (laotse/credit-risk-dataset).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data_utils import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    clean_credit_data,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "credit_risk_dataset.csv"
MODEL_PATH = BASE_DIR / "models" / "credit_risk_model.pkl"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"


@dataclass
class ModelMetrics:
    accuracy: float
    precision: float
    recall: float
    f1_macro: float
    f1_weighted: float
    roc_auc: float
    confusion_matrix: List[List[int]]
    classification_report: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1_macro": self.f1_macro,
            "f1_weighted": self.f1_weighted,
            "roc_auc": self.roc_auc,
            "confusion_matrix": self.confusion_matrix,
            "classification_report": self.classification_report,
        }


def load_data() -> pd.DataFrame:
    """Load and clean the Kaggle credit risk dataset."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Expected dataset at {DATA_PATH}. Run `python fetch_data.py` first."
        )
    raw = pd.read_csv(DATA_PATH)
    return clean_credit_data(raw)


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing pipeline for numeric and categorical loan features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def compute_metrics(y_true, y_pred, y_score) -> ModelMetrics:
    """Compute binary classification metrics including ROC-AUC."""
    return ModelMetrics(
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1_macro=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        f1_weighted=float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        roc_auc=float(roc_auc_score(y_true, y_score)),
        confusion_matrix=confusion_matrix(y_true, y_pred).tolist(),
        classification_report=classification_report(y_true, y_pred, zero_division=0),
    )


def train_models() -> Dict[str, object]:
    """Train credit default classifiers and Isolation Forest anomaly detector."""
    df = load_data()

    X = df[ALL_FEATURES]
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    logistic_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    tree_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                DecisionTreeClassifier(
                    max_depth=8,
                    min_samples_leaf=15,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    logistic_pipeline.fit(X_train, y_train)
    tree_pipeline.fit(X_train, y_train)

    logistic_metrics = compute_metrics(
        y_test,
        logistic_pipeline.predict(X_test),
        logistic_pipeline.predict_proba(X_test)[:, 1],
    )
    tree_metrics = compute_metrics(
        y_test,
        tree_pipeline.predict(X_test),
        tree_pipeline.predict_proba(X_test)[:, 1],
    )

    iso_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "detector",
                IsolationForest(
                    contamination=0.10,
                    random_state=42,
                    n_estimators=200,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    iso_pipeline.fit(X)
    anomaly_scores = -iso_pipeline.decision_function(X)
    anomaly_pred = np.where(iso_pipeline.predict(X) == -1, 1, 0)
    iso_metrics = compute_metrics(y, anomaly_pred, anomaly_scores)

    best_model_name = (
        "decision_tree"
        if tree_metrics.f1_macro >= logistic_metrics.f1_macro
        else "logistic_regression"
    )
    best_risk_model = (
        tree_pipeline if best_model_name == "decision_tree" else logistic_pipeline
    )

    model_bundle = {
        "best_risk_model_name": best_model_name,
        "risk_models": {
            "logistic_regression": logistic_pipeline,
            "decision_tree": tree_pipeline,
        },
        "isolation_forest": iso_pipeline,
        "feature_columns": ALL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "class_labels": best_risk_model.classes_.tolist(),
    }

    metrics_payload = {
        "logistic_regression": logistic_metrics.to_dict(),
        "decision_tree": tree_metrics.to_dict(),
        "isolation_forest": iso_metrics.to_dict(),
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
                "metrics": {
                    name: {
                        k: v
                        for k, v in m.items()
                        if k
                        in {
                            "accuracy",
                            "precision",
                            "recall",
                            "f1_macro",
                            "f1_weighted",
                            "roc_auc",
                        }
                    }
                    for name, m in results["metrics"].items()
                },
            },
            indent=2,
        )
    )
