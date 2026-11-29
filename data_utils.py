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


def clean_credit_data(df: pd.DataFrame) -> pd.DataFrame:
    """Remove impossible age/employment typos and exact duplicate loan records."""
    cleaned = df.copy()
    if "person_age" in cleaned.columns:
        cleaned = cleaned[cleaned["person_age"] <= 100]
    if "person_emp_length" in cleaned.columns:
        cleaned = cleaned[
            cleaned["person_emp_length"].isna() | (cleaned["person_emp_length"] <= 60)
        ]
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned
