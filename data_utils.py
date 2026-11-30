"""Shared schema definitions and data hygiene utilities for the Kaggle Credit Risk Dataset."""
from __future__ import annotations

import pandas as pd

NUMERIC_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "loan_status"
REQUIRED_COLUMNS = ALL_FEATURES + [TARGET_COLUMN]

LOAN_GRADE_ORDER = ["A", "B", "C", "D", "E", "F", "G"]


def coerce_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce numeric columns of an untrusted upload and keep only rows with a 0/1 target."""
    coerced = df.copy()
    for col in NUMERIC_FEATURES + [TARGET_COLUMN]:
        coerced[col] = pd.to_numeric(coerced[col], errors="coerce")
    coerced = coerced[coerced[TARGET_COLUMN].isin([0, 1])].copy()
    coerced[TARGET_COLUMN] = coerced[TARGET_COLUMN].astype(int)
    return coerced.reset_index(drop=True)


def _outlier_masks(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Rows with impossible age (> 100 or missing) and employment length (> 60 years)."""
    no_rows = pd.Series(False, index=df.index)
    age_bad = ~(df["person_age"] <= 100) if "person_age" in df.columns else no_rows
    emp_bad = df["person_emp_length"] > 60 if "person_emp_length" in df.columns else no_rows
    return age_bad, emp_bad


def clean_credit_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove impossible age/employment typos and exact duplicate loan records."""
    age_bad, emp_bad = _outlier_masks(df)
    return df[~(age_bad | emp_bad)].drop_duplicates().reset_index(drop=True)


def build_data_quality_audit(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Build a Before vs. After Data Cleaning Audit summary table."""
    raw_count = len(raw_df)
    age_bad, emp_bad = _outlier_masks(raw_df)
    age_outliers = int(age_bad.sum())
    emp_outliers = int(emp_bad.sum())
    outlier_mask = age_bad | emp_bad

    outliers_removed = int(outlier_mask.sum())
    df_no_outliers = raw_df[~outlier_mask]
    duplicates_removed = int(df_no_outliers.duplicated().sum())
    cleaned_df = clean_credit_data(raw_df)

    emp_na_raw = int(raw_df["person_emp_length"].isna().sum()) if "person_emp_length" in raw_df.columns else 0
    emp_na_clean = int(cleaned_df["person_emp_length"].isna().sum()) if "person_emp_length" in cleaned_df.columns else 0
    int_na_raw = int(raw_df["loan_int_rate"].isna().sum()) if "loan_int_rate" in raw_df.columns else 0
    int_na_clean = int(cleaned_df["loan_int_rate"].isna().sum()) if "loan_int_rate" in cleaned_df.columns else 0

    audit_rows = [
        {
            "Audit Stage / Check": "Raw Dataset Records",
            "Before Cleaning": f"{raw_count:,}",
            "After Cleaning": f"{len(cleaned_df):,}",
            "Handling / Notes": "Source Kaggle `laotse/credit-risk-dataset` rows",
        },
        {
            "Audit Stage / Check": "Impossible Outliers Removed",
            "Before Cleaning": f"{outliers_removed:,} ({age_outliers} age > 100, {emp_outliers} emp_length > 60)",
            "After Cleaning": "0",
            "Handling / Notes": "Dropped impossible data-entry typos prior to analysis",
        },
        {
            "Audit Stage / Check": "Exact Duplicate Records Removed",
            "Before Cleaning": f"{duplicates_removed:,}",
            "After Cleaning": "0",
            "Handling / Notes": "Deduplicated identical loan-applicant records",
        },
        {
            "Audit Stage / Check": "Missing `person_emp_length` (Imputed, Not Dropped)",
            "Before Cleaning": f"{emp_na_raw:,}",
            "After Cleaning": f"{emp_na_clean:,} retained as NULL (median-imputed in ML)",
            "Handling / Notes": "Preserved in SQL/EDA; median-imputed inside sklearn ColumnTransformer",
        },
        {
            "Audit Stage / Check": "Missing `loan_int_rate` (Imputed, Not Dropped)",
            "Before Cleaning": f"{int_na_raw:,}",
            "After Cleaning": f"{int_na_clean:,} retained as NULL (median-imputed in ML)",
            "Handling / Notes": "Preserved in SQL/EDA; median-imputed inside sklearn ColumnTransformer",
        },
        {
            "Audit Stage / Check": "Final Cleaned Records",
            "Before Cleaning": f"{raw_count:,}",
            "After Cleaning": f"{len(cleaned_df):,}",
            "Handling / Notes": f"Net {raw_count - len(cleaned_df):,} invalid/duplicate rows removed ({len(cleaned_df) / max(raw_count, 1):.2%} retained)",
        },
    ]
    return pd.DataFrame(audit_rows)
