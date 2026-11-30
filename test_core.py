"""Self-check for the data, SQL, model and app layers. Run: `python test_core.py` (pinned env)."""
from __future__ import annotations

import io
import warnings

import joblib
import numpy as np
import pandas as pd

from data_utils import ALL_FEATURES, build_data_quality_audit, clean_credit_data, coerce_schema
from model_training import DATA_PATH, MODEL_PATH
from sql_analytics import load_sql_queries, run_analytics_queries

warnings.filterwarnings("ignore")

EXPECTED_QUERIES = {
    "cohort_analysis",
    "grade_progression",
    "top_default_loans",
    "intent_breakdown",
    "intent_exposure_summary",
    "income_bracket_analysis",
    "grade_default_contribution",
    "top_high_exposure_categories",
}


def check_cleaning_and_audit(raw: pd.DataFrame) -> pd.DataFrame:
    cleaned = clean_credit_data(raw)
    assert (len(raw), len(cleaned)) == (32_581, 32_409), (len(raw), len(cleaned))
    audit = build_data_quality_audit(raw).set_index("Audit Stage / Check")["Before Cleaning"]
    assert audit["Impossible Outliers Removed"].startswith("7 (5 age > 100, 2 emp_length > 60)")
    assert audit["Exact Duplicate Records Removed"] == "165"
    return cleaned


def check_coerce_schema() -> None:
    upload = pd.read_csv("sample_upload.csv").astype(object)
    upload.loc[0, "loan_status"] = "Y"
    upload.loc[1, "person_age"] = "abc"
    coerced = coerce_schema(upload)
    assert len(coerced) == 49  # bad target dropped
    assert len(clean_credit_data(coerced)) == 48  # non-numeric age dropped as impossible
    assert coerced["loan_status"].isin([0, 1]).all()


def check_sql(cleaned: pd.DataFrame) -> None:
    assert set(load_sql_queries()) == EXPECTED_QUERIES
    results = run_analytics_queries(cleaned)
    for name, result in results.items():
        assert not result["data"].empty, name
    shares = [
        results["intent_exposure_summary"]["data"]["default_exposure_share_pct"],
        results["grade_default_contribution"]["data"]["share_of_default_principal_pct"],
    ]
    for share in shares:
        assert abs(share.sum() - 100) <= 0.05, share.sum()


def check_model(cleaned: pd.DataFrame) -> None:
    bundle = joblib.load(MODEL_PATH)
    model = bundle["risk_models"][bundle["best_risk_model_name"]]
    proba = model.predict_proba(pd.read_csv("sample_upload.csv")[ALL_FEATURES])
    assert proba.shape == (50, 2) and ((proba >= 0) & (proba <= 1)).all()
    flags = bundle["isolation_forest"].predict(cleaned[ALL_FEATURES].head(100))
    assert set(flags) <= {-1, 1}


def check_app() -> None:
    import app  # main() is behind __main__; st calls are no-ops in bare mode

    impact = app.evaluate_threshold_impact(
        default_probs=np.array([0.9, 0.8, 0.2, 0.6]),
        y_true=np.array([1, 0, 1, 1]),
        loan_amounts=np.array([1000.0, 2000.0, 3000.0, 4000.0]),
        threshold=0.5,
        review_cost=100.0,
        recovery_rate_pct=50.0,
    )
    assert (impact["tp"], impact["fp"], impact["flagged"]) == (2, 1, 3)
    assert impact["prevented_loss"] == 2500.0 and impact["net_savings"] == 2200.0

    bad_upload = io.BytesIO(b"person_age,loan_status\nabc,Y\n")
    df, _ = app.prepare_dataset_with_audit(bad_upload)
    assert len(df) == 32_409  # falls back to the bundled dataset, never empty

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file("app.py", default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    next(b for b in at.button if b.label == "Score Loan Application").click().run()
    assert not at.exception, [e.value for e in at.exception]


if __name__ == "__main__":
    cleaned_df = check_cleaning_and_audit(pd.read_csv(DATA_PATH))
    check_coerce_schema()
    check_sql(cleaned_df)
    check_model(cleaned_df)
    check_app()
    print("ok")
