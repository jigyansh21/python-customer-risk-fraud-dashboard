from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from data_utils import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    LOAN_GRADE_ORDER,
    NUMERIC_FEATURES,
    REQUIRED_COLUMNS,
    TARGET_COLUMN,
    build_data_quality_audit,
    clean_credit_data,
    coerce_schema,
)
from sql_analytics import run_analytics_queries

try:
    import shap  # type: ignore

    SHAP_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    SHAP_AVAILABLE = False

MODEL_PATH = BASE_DIR / "models" / "credit_risk_model.pkl"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"
DATA_PATH = BASE_DIR / "data" / "credit_risk_dataset.csv"

STATUS_COLORS = {"Performing": "#2980b9", "Default": "#c0392b"}
GRADE_COLORS = {
    "A": "#2ecc71",
    "B": "#27ae60",
    "C": "#f1c40f",
    "D": "#e67e22",
    "E": "#d35400",
    "F": "#e74c3c",
    "G": "#8e44ad",
}
INTENT_COLORS = {
    "DEBTCONSOLIDATION": "#e74c3c",
    "MEDICAL": "#e67e22",
    "HOMEIMPROVEMENT": "#f39c12",
    "PERSONAL": "#3498db",
    "EDUCATION": "#2ecc71",
    "VENTURE": "#9b59b6",
}

st.set_page_config(
    page_title="Credit Risk & Default Decision Analytics Dashboard",
    page_icon="🛡️",
    layout="wide",
)


def format_usd_compact(amount: float) -> str:
    """Format USD amounts in Millions, Thousands, or exact Dollars."""
    abs_amt = abs(amount)
    sign = "-" if amount < 0 else ""
    if abs_amt >= 1e6:
        return f"{sign}${abs_amt / 1e6:,.2f}M"
    if abs_amt >= 1e3:
        return f"{sign}${abs_amt / 1e3:,.1f}K"
    return f"{sign}${abs_amt:,.0f}"


@st.cache_data(show_spinner=False)
def load_raw_sample_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_data(show_spinner=False)
def load_sample_data() -> pd.DataFrame:
    return clean_credit_data(load_raw_sample_data())


@st.cache_resource(show_spinner=False)
def load_model_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def cached_sql(df: pd.DataFrame) -> Dict[str, Dict[str, object]]:
    """Every widget click reruns all tabs; skip re-loading SQLite unless the cohort changed."""
    return run_analytics_queries(df)


@st.cache_data(show_spinner=False)
def score_portfolio(df: pd.DataFrame, _model_bundle) -> tuple[np.ndarray, np.ndarray]:
    """Default probabilities (best model) and 0/1 Isolation Forest anomaly flags for `df`."""
    best_model = _model_bundle["risk_models"][_model_bundle["best_risk_model_name"]]
    default_probs = best_model.predict_proba(df[ALL_FEATURES])[:, 1]
    iso_flags = np.where(_model_bundle["isolation_forest"].predict(df[ALL_FEATURES]) == -1, 1, 0)
    return default_probs, iso_flags


@st.cache_data(show_spinner=False)
def load_metrics() -> Dict[str, Dict[str, object]]:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return {}


def prepare_dataset_with_audit(uploaded_file) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (cleaned, audit) for a valid upload, else the bundled dataset (never empty)."""
    if uploaded_file is None:
        st.sidebar.info("Using Kaggle Credit Risk Dataset (`laotse/credit-risk-dataset`).")
    else:
        try:
            raw_df = pd.read_csv(uploaded_file)
            missing = [col for col in REQUIRED_COLUMNS if col not in raw_df.columns]
            if missing:
                st.warning(
                    "Uploaded file is missing required loan schema columns. "
                    f"Falling back to bundled Kaggle dataset. Missing: {', '.join(missing)}"
                )
            else:
                coerced_df = coerce_schema(raw_df)
                dropped = len(raw_df) - len(coerced_df)
                if dropped:
                    st.warning(
                        f"Dropped {dropped:,} uploaded rows with non-numeric values in numeric "
                        "columns or a `loan_status` other than 0/1."
                    )
                cleaned_df = clean_credit_data(coerced_df)
                if not cleaned_df.empty:
                    return cleaned_df, build_data_quality_audit(coerced_df)
                st.warning(
                    "Uploaded file has no valid loan rows after validation. "
                    "Falling back to bundled Kaggle dataset."
                )
        except Exception as exc:  # pragma: no cover - user input validation
            st.error(f"Unable to read uploaded file: {exc}")
    return load_sample_data(), build_data_quality_audit(load_raw_sample_data())


def apply_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Render sidebar segmentation filters and return filtered DataFrame."""
    st.sidebar.markdown("---")
    st.sidebar.subheader("Portfolio Filters")

    grade_options = [g for g in LOAN_GRADE_ORDER if g in df["loan_grade"].unique()]
    intent_options = sorted(df["loan_intent"].dropna().unique().tolist())
    home_options = sorted(df["person_home_ownership"].dropna().unique().tolist())
    prior_default_options = sorted(df["cb_person_default_on_file"].dropna().unique().tolist())

    selected_grades = st.sidebar.multiselect(
        "Loan Grade", options=grade_options, default=grade_options
    )
    selected_intents = st.sidebar.multiselect(
        "Loan Intent", options=intent_options, default=intent_options
    )
    selected_homes = st.sidebar.multiselect(
        "Home Ownership", options=home_options, default=home_options
    )
    selected_prior_defaults = st.sidebar.multiselect(
        "Prior Default on File", options=prior_default_options, default=prior_default_options
    )

    filtered = df[
        df["loan_grade"].isin(selected_grades)
        & df["loan_intent"].isin(selected_intents)
        & df["person_home_ownership"].isin(selected_homes)
        & df["cb_person_default_on_file"].isin(selected_prior_defaults)
    ]
    st.sidebar.caption(f"Active cohort: **{len(filtered):,}** of **{len(df):,}** loan applications")
    return filtered


def render_overview_tab(df: pd.DataFrame, metrics: Dict[str, Dict[str, object]]):
    st.subheader("Executive Credit Portfolio Snapshot")
    if df.empty:
        st.warning("No records match the current sidebar filters. Adjust filters to view metrics.")
        return

    total_exposure_m = df["loan_amnt"].sum() / 1e6
    default_exposure_m = df.loc[df[TARGET_COLUMN] == 1, "loan_amnt"].sum() / 1e6
    default_count = int(df[TARGET_COLUMN].sum())
    default_rate = df[TARGET_COLUMN].mean() * 100

    cols = st.columns(4)
    cols[0].metric("Total Loan Applications", f"{len(df):,}")
    cols[1].metric("Total Loan Exposure", f"${total_exposure_m:,.2f}M")
    cols[2].metric(
        "Default Exposure Identified",
        f"${default_exposure_m:,.2f}M",
        delta=f"{default_count:,} defaulted loans",
        delta_color="inverse",
    )
    cols[3].metric("Portfolio Default Rate", f"{default_rate:.1f}%")

    # Loan Grade Progression Dual-Axis Chart
    grade_df = (
        df.assign(default_exposure=np.where(df[TARGET_COLUMN] == 1, df["loan_amnt"], 0.0))
        .groupby("loan_grade", as_index=False)
        .agg(
            total_exposure_m=("loan_amnt", lambda s: s.sum() / 1e6),
            default_exposure_m=("default_exposure", lambda s: s.sum() / 1e6),
            default_rate_pct=(TARGET_COLUMN, lambda s: s.mean() * 100),
            avg_int_rate=("loan_int_rate", "mean"),
            loan_count=("loan_amnt", "count"),
        )
    )
    grade_df["loan_grade"] = pd.Categorical(
        grade_df["loan_grade"], categories=LOAN_GRADE_ORDER, ordered=True
    )
    grade_df = grade_df.sort_values("loan_grade")

    grade_fig = make_subplots(specs=[[{"secondary_y": True}]])
    grade_fig.add_trace(
        go.Bar(
            x=grade_df["loan_grade"],
            y=grade_df["total_exposure_m"],
            name="Total Exposure ($M)",
            marker_color="#3498db",
            opacity=0.8,
        ),
        secondary_y=False,
    )
    grade_fig.add_trace(
        go.Scatter(
            x=grade_df["loan_grade"],
            y=grade_df["default_rate_pct"],
            name="Default Rate (%)",
            mode="lines+markers",
            line=dict(color="#e74c3c", width=3),
            marker=dict(size=9),
            customdata=np.stack(
                [grade_df["default_exposure_m"], grade_df["avg_int_rate"], grade_df["loan_count"]],
                axis=-1,
            ),
            hovertemplate=(
                "Grade %{x}<br>"
                "Default Rate: %{y:.2f}%<br>"
                "Default Exposure: $%{customdata[0]:.2f}M<br>"
                "Avg Interest Rate: %{customdata[1]:.2f}%<br>"
                "Loans: %{customdata[2]:,.0f}<extra></extra>"
            ),
        ),
        secondary_y=True,
    )
    grade_fig.update_layout(
        title="Loan Exposure ($M) & Default Rate (%) Across Credit Grades (A–G)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    grade_fig.update_xaxes(title_text="Loan Grade")
    grade_fig.update_yaxes(title_text="Total Loan Exposure ($M)", secondary_y=False)
    grade_fig.update_yaxes(title_text="Default Rate (%)", secondary_y=True)
    st.plotly_chart(grade_fig, use_container_width=True)

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        grade_counts = (
            df["loan_grade"]
            .value_counts()
            .reindex([g for g in LOAN_GRADE_ORDER if g in df["loan_grade"].unique()])
            .fillna(0)
        )
        pie_fig = px.pie(
            values=grade_counts.values,
            names=grade_counts.index,
            color=grade_counts.index,
            color_discrete_map=GRADE_COLORS,
            title="Portfolio Composition by Loan Grade",
            hole=0.4,
        )
        st.plotly_chart(pie_fig, use_container_width=True)

    with chart_col2:
        status_counts = (
            df[TARGET_COLUMN]
            .value_counts()
            .rename(index={0: "Performing", 1: "Default"})
            .reindex(["Performing", "Default"])
            .fillna(0)
        )
        status_fig = px.bar(
            x=status_counts.index,
            y=status_counts.values,
            color=status_counts.index,
            color_discrete_map=STATUS_COLORS,
            title="Performing vs Defaulted Loans",
            labels={"x": "Loan Status", "y": "Applications"},
            text_auto=",",
        )
        st.plotly_chart(status_fig, use_container_width=True)

    st.markdown("### Model Performance Benchmarks")
    if not metrics:
        st.info("Model metrics file not found. Run `python model_training.py` to generate metrics.")
        return

    desired_cols = ["accuracy", "precision", "recall", "f1_macro", "f1_weighted", "roc_auc"]
    metrics_df = pd.DataFrame(metrics).T
    available_cols = [c for c in desired_cols if c in metrics_df.columns]
    display_df = metrics_df[available_cols].astype(float)
    display_df.index = [idx.replace("_", " ").title() for idx in display_df.index]
    st.dataframe(display_df.style.format("{:.3f}"), use_container_width=True)


def render_sql_analytics_tab(df: pd.DataFrame):
    st.subheader("SQL Decision Analytics Layer (In-Memory SQLite)")
    st.caption(
        "Executes analytical SQL queries (CTEs, `LAG`, `DENSE_RANK`) from "
        "`sql/analytics_queries.sql` against the active filtered `loans` cohort."
    )

    if df.empty:
        st.warning("No records match the current sidebar filters. Adjust filters to run SQL analytics.")
        return

    sql_results = cached_sql(df)

    # 1. Income & Home Ownership Risk Cohort Analysis
    st.markdown("### 1. Income & Home Ownership Cohort Risk Analysis")
    cohort_res = sql_results["cohort_analysis"]
    cohort_df = cohort_res["data"]
    st.dataframe(cohort_df, use_container_width=True, hide_index=True)

    cohort_fig = px.bar(
        cohort_df,
        x="income_bracket",
        y="default_rate_pct",
        color="person_home_ownership",
        barmode="group",
        text="default_rate_pct",
        hover_data=[
            "total_loans",
            "avg_interest_rate",
            "total_exposure_millions",
            "historical_default_on_file_pct",
        ],
        title="Default Rate (%) Across Income Brackets & Home Ownership",
        labels={
            "income_bracket": "Annual Income Bracket ($)",
            "default_rate_pct": "Default Rate (%)",
            "person_home_ownership": "Home Ownership",
        },
    )
    cohort_fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    st.plotly_chart(cohort_fig, use_container_width=True)
    if not cohort_df.empty:
        top_cohort = cohort_df.sort_values("default_rate_pct", ascending=False).iloc[0]
        top_exp_cohort = cohort_df.sort_values("total_exposure_millions", ascending=False).iloc[0]
        st.info(
            f"**Business Insight:** `{top_cohort['person_home_ownership']} · {top_cohort['income_bracket']}` "
            f"exhibits the highest default rate at **{top_cohort['default_rate_pct']:.2f}%** (`n={int(top_cohort['total_loans']):,}`), "
            f"while `{top_exp_cohort['person_home_ownership']} · {top_exp_cohort['income_bracket']}` carries the largest exposure "
            f"at **${top_exp_cohort['total_exposure_millions']:.2f}M** (`n={int(top_exp_cohort['total_loans']):,}`, **{top_exp_cohort['default_rate_pct']:.2f}%** default).\n\n"
            "**Recommendation:** Enforce stricter debt-to-income caps and co-signer/income verification for low-income renter segments."
        )
    with st.expander("View SQL Query — Income & Home Ownership Cohort Analysis"):
        st.code(cohort_res["sql"], language="sql")

    # 2. Loan Grade Risk Progression (LAG)
    st.markdown("### 2. Loan Grade Risk Progression (`LAG` Window Function)")
    grade_res = sql_results["grade_progression"]
    grade_df = grade_res["data"]
    st.dataframe(grade_df, use_container_width=True, hide_index=True)

    grade_fig = make_subplots(specs=[[{"secondary_y": True}]])
    grade_fig.add_trace(
        go.Bar(
            x=grade_df["loan_grade"],
            y=grade_df["default_exposure_millions"],
            name="Default Exposure ($M)",
            marker_color="#e67e22",
            opacity=0.85,
        ),
        secondary_y=False,
    )
    grade_fig.add_trace(
        go.Scatter(
            x=grade_df["loan_grade"],
            y=grade_df["grade_step_default_rate_pp"],
            name="Step Default Rate Jump (pp)",
            mode="lines+markers",
            line=dict(color="#c0392b", width=3),
        ),
        secondary_y=True,
    )
    grade_fig.update_layout(
        title="Default Exposure ($M) & Grade-over-Grade Default Rate Step (pp)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    grade_fig.update_yaxes(title_text="Default Exposure ($M)", secondary_y=False)
    grade_fig.update_yaxes(title_text="Default Rate Step (pp)", secondary_y=True)
    st.plotly_chart(grade_fig, use_container_width=True)
    if not grade_df.empty:
        valid_steps = grade_df.dropna(subset=["grade_step_default_rate_pp"])
        if not valid_steps.empty:
            focus = valid_steps.sort_values("grade_step_default_rate_pp", ascending=False).iloc[0]
            cliff_text = (
                f"The steepest risk inflection occurs at **Grade {focus['loan_grade']}** "
                f"(**+{focus['grade_step_default_rate_pp']:.2f} pp** step jump to **{focus['default_rate_pct']:.2f}%** default rate, "
                f"`n={int(focus['total_loans']):,}`)"
            )
        else:
            focus = grade_df.sort_values("default_rate_pct", ascending=False).iloc[0]
            cliff_text = (
                f"**Grade {focus['loan_grade']}** records a **{focus['default_rate_pct']:.2f}%** default rate "
                f"(`n={int(focus['total_loans']):,}`)"
            )
        st.info(
            f"**Business Insight:** {cliff_text}, carrying **${focus['default_exposure_millions']:.2f}M** of defaulted principal.\n\n"
            f"**Recommendation:** Trigger automated underwriting escalation and risk-based repricing starting at Grade {focus['loan_grade']} and above."
        )
    with st.expander("View SQL Query — Loan Grade Risk Progression"):
        st.code(grade_res["sql"], language="sql")

    # 3. Top-ranked defaulted loans per intent (DENSE_RANK), first 15 rows
    st.markdown("### 3. Top-Ranked Defaulted Loans per Intent (`DENSE_RANK`, First 15)")
    st.caption(
        "Loans are ranked by principal within each `loan_intent`; the list shows rank 1 of every "
        "intent first, then rank 2, and so on — not the 15 largest defaults overall."
    )
    top_res = sql_results["top_default_loans"]
    top_df = top_res["data"]
    st.dataframe(top_df, use_container_width=True, hide_index=True)

    if not top_df.empty:
        top_plot_df = top_df.copy()
        top_plot_df["loan_label"] = top_plot_df.apply(
            lambda r: f"Loan #{int(r['loan_id'])} (Rank #{int(r['intent_exposure_rank'])} {r['loan_intent']})",
            axis=1,
        )
        top_fig = px.bar(
            top_plot_df.sort_values("loan_amnt"),
            x="loan_amnt",
            y="loan_label",
            color="loan_intent",
            color_discrete_map=INTENT_COLORS,
            orientation="h",
            hover_data=[
                "loan_grade",
                "person_home_ownership",
                "person_income",
                "loan_int_rate",
                "loan_to_income_pct",
            ],
            title="Top-Ranked Defaulted Loans per Intent (DENSE_RANK, First 15)",
            labels={
                "loan_amnt": "Loan Principal ($)",
                "loan_label": "Loan (Intent Rank)",
            },
        )
        st.plotly_chart(top_fig, use_container_width=True)
        total_def_n = int((df[TARGET_COLUMN] == 1).sum())
        max_amnt = top_df["loan_amnt"].max()
        avg_dti_top = top_df["loan_to_income_pct"].mean()
        st.info(
            f"**Business Insight:** Among all defaulted accounts (`n={total_def_n:,}`, **{df[TARGET_COLUMN].mean() * 100:.2f}%** cohort default rate), "
            f"the top-ranked defaulted loans per intent reach **${max_amnt:,.0f}** principal with an average loan-to-income ratio of **{avg_dti_top:.1f}%**.\n\n"
            "**Recommendation:** Mandate secondary credit-committee sign-off whenever requested principal exceeds **$25,000** and DTI exceeds **30%**."
        )
    else:
        st.info("No defaulted loans found in the current filter selection.")
    with st.expander("View SQL Query — Top-Ranked Defaulted Loans per Intent"):
        st.code(top_res["sql"], language="sql")

    # 4. Loan Intent & Affordability Risk Breakdown
    st.markdown("### 4. Loan Intent & Affordability Risk Breakdown")
    intent_res = sql_results["intent_breakdown"]
    intent_df = intent_res["data"]
    st.dataframe(intent_df, use_container_width=True, hide_index=True)

    intent_fig = make_subplots(specs=[[{"secondary_y": True}]])
    intent_fig.add_trace(
        go.Bar(
            x=intent_df["loan_intent"],
            y=intent_df["default_rate_pct"],
            name="Default Rate (%)",
            marker_color=[INTENT_COLORS.get(i, "#34495e") for i in intent_df["loan_intent"]],
            text=intent_df["default_rate_pct"].map(lambda v: f"{v:.2f}%"),
            textposition="outside",
        ),
        secondary_y=False,
    )
    intent_fig.add_trace(
        go.Scatter(
            x=intent_df["loan_intent"],
            y=intent_df["avg_loan_amnt"],
            name="Avg Loan Amount ($)",
            mode="lines+markers",
            line=dict(color="#2c3e50", width=3),
            marker=dict(size=10),
        ),
        secondary_y=True,
    )
    intent_fig.update_layout(
        title="Loan Intent Default Rate (%) vs Average Loan Amount ($)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    intent_fig.update_yaxes(title_text="Default Rate (%)", secondary_y=False)
    intent_fig.update_yaxes(title_text="Avg Loan Amount ($)", secondary_y=True)
    st.plotly_chart(intent_fig, use_container_width=True)
    if not intent_df.empty:
        hi_int = intent_df.iloc[0]
        lo_int = intent_df.iloc[-1]
        st.info(
            f"**Business Insight:** `{hi_int['loan_intent']}` (`n={int(hi_int['total_loans']):,}`) posts the highest default rate at "
            f"**{hi_int['default_rate_pct']:.2f}%** (`{hi_int['avg_loan_to_income_pct']:.1f}%` avg DTI), vs `{lo_int['loan_intent']}` "
            f"(`n={int(lo_int['total_loans']):,}`) at **{lo_int['default_rate_pct']:.2f}%**.\n\n"
            "**Recommendation:** Differentiate pricing margins and affordability buffers by loan purpose rather than applying flat underwriting cutoffs."
        )
    with st.expander("View SQL Query — Loan Intent Breakdown"):
        st.code(intent_res["sql"], language="sql")

    # 5. Default Rate & Exposure Concentration by Loan Intent
    st.markdown("### 5. Default Rate & Exposure Concentration by Loan Intent")
    intent_exp_res = sql_results["intent_exposure_summary"]
    intent_exp_df = intent_exp_res["data"]
    st.dataframe(intent_exp_df, use_container_width=True, hide_index=True)

    intent_exp_fig = px.bar(
        intent_exp_df,
        x="loan_intent",
        y="default_exposure_millions",
        color="default_rate_pct",
        color_continuous_scale="OrRd",
        text=intent_exp_df["default_exposure_share_pct"].map(lambda v: f"{v:.1f}% share"),
        hover_data=["n_loans", "default_cases", "total_exposure_millions", "avg_default_loan_amnt"],
        title="Defaulted Principal ($M) & Portfolio Loss Share (%) by Loan Intent",
        labels={
            "loan_intent": "Loan Intent",
            "default_exposure_millions": "Defaulted Principal ($M)",
            "default_rate_pct": "Default Rate (%)",
        },
    )
    intent_exp_fig.update_traces(textposition="outside")
    st.plotly_chart(intent_exp_fig, use_container_width=True)
    if not intent_exp_df.empty:
        lead = intent_exp_df.iloc[0]
        st.info(
            f"**Business Insight:** `{lead['loan_intent']}` (`n={int(lead['n_loans']):,}`, **{lead['default_rate_pct']:.2f}%** default rate) "
            f"drives **${lead['default_exposure_millions']:.2f}M** (**{lead['default_exposure_share_pct']:.2f}%** of all defaulted principal).\n\n"
            "**Recommendation:** Prioritize early-warning repayment nudges and hardship restructuring workflows for top loss-share intents."
        )
    with st.expander("View SQL Query — Default Rate & Exposure by Loan Intent"):
        st.code(intent_exp_res["sql"], language="sql")

    # 6. Income Bracket Default Analysis
    st.markdown("### 6. Income Bracket Default Analysis (Sample Size `n` & Default %)")
    inc_res = sql_results["income_bracket_analysis"]
    inc_df = inc_res["data"]
    st.dataframe(inc_df, use_container_width=True, hide_index=True)

    inc_fig = make_subplots(specs=[[{"secondary_y": True}]])
    inc_fig.add_trace(
        go.Bar(
            x=inc_df["income_bracket"],
            y=inc_df["default_rate_pct"],
            name="Default Rate (%)",
            marker_color="#2980b9",
            text=inc_df.apply(lambda r: f"{r['default_rate_pct']:.1f}% (n={int(r['n_loans']):,})", axis=1),
            textposition="outside",
        ),
        secondary_y=False,
    )
    inc_fig.add_trace(
        go.Scatter(
            x=inc_df["income_bracket"],
            y=inc_df["default_exposure_millions"],
            name="Defaulted Principal ($M)",
            mode="lines+markers",
            line=dict(color="#c0392b", width=3),
            marker=dict(size=9),
        ),
        secondary_y=True,
    )
    inc_fig.update_layout(
        title="Default Rate (%) & Defaulted Principal ($M) by Annual Income Bracket",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    inc_fig.update_yaxes(title_text="Default Rate (%)", secondary_y=False)
    inc_fig.update_yaxes(title_text="Defaulted Principal ($M)", secondary_y=True)
    st.plotly_chart(inc_fig, use_container_width=True)
    if not inc_df.empty:
        hi_risk_inc = inc_df.sort_values("default_rate_pct", ascending=False).iloc[0]
        hi_loss_inc = inc_df.sort_values("default_exposure_millions", ascending=False).iloc[0]
        st.info(
            f"**Business Insight:** Applicants in `{hi_risk_inc['income_bracket']}` (`n={int(hi_risk_inc['n_loans']):,}`) carry the highest default rate "
            f"(**{hi_risk_inc['default_rate_pct']:.2f}%**, avg DTI **{hi_risk_inc['avg_dti_pct']:.1f}%**), whereas `{hi_loss_inc['income_bracket']}` "
            f"(`n={int(hi_loss_inc['n_loans']):,}`, **{hi_loss_inc['default_rate_pct']:.2f}%** default) drives **${hi_loss_inc['default_exposure_millions']:.2f}M** in losses.\n\n"
            f"**Recommendation:** Pair strict DTI limits in the `{hi_risk_inc['income_bracket']}` tier with targeted credit-scoring overlays on the high-loss `{hi_loss_inc['income_bracket']}` tier."
        )
    with st.expander("View SQL Query — Income Bracket Default Analysis"):
        st.code(inc_res["sql"], language="sql")

    # 7. Default Contribution % by Loan Grade
    st.markdown("### 7. Default Contribution % by Loan Grade (`SUM()` Window Share)")
    contrib_res = sql_results["grade_default_contribution"]
    contrib_df = contrib_res["data"]
    st.dataframe(contrib_df, use_container_width=True, hide_index=True)

    contrib_fig = px.bar(
        contrib_df,
        x="loan_grade",
        y=["share_of_total_defaults_pct", "share_of_default_principal_pct"],
        barmode="group",
        title="Share of Total Defaults (%) vs Share of Defaulted Principal (%) by Grade",
        labels={
            "loan_grade": "Loan Grade",
            "value": "Share of Portfolio Losses (%)",
            "variable": "Contribution Metric",
        },
    )
    st.plotly_chart(contrib_fig, use_container_width=True)
    if not contrib_df.empty:
        top_c = contrib_df.sort_values("share_of_default_principal_pct", ascending=False).iloc[0]
        st.info(
            f"**Business Insight:** **Grade {top_c['loan_grade']}** (`n={int(top_c['n_loans']):,}`, **{top_c['default_rate_pct']:.2f}%** default rate) "
            f"accounts for **{top_c['share_of_total_defaults_pct']:.2f}%** of all defaults and **{top_c['share_of_default_principal_pct']:.2f}%** "
            f"(**${top_c['default_exposure_millions']:.2f}M**) of defaulted principal.\n\n"
            "**Recommendation:** Focus collection capacity and pre-delinquency outreach on the top principal-contributing grades rather than low-volume tail grades alone."
        )
    with st.expander("View SQL Query — Default Contribution % by Loan Grade"):
        st.code(contrib_res["sql"], language="sql")

    # 8. Top 10 High-Exposure Loan Categories (Intent x Grade)
    st.markdown("### 8. Top 10 High-Exposure Loan Categories (`Intent × Grade`)")
    cat_res = sql_results["top_high_exposure_categories"]
    cat_df = cat_res["data"]
    st.dataframe(cat_df, use_container_width=True, hide_index=True)

    if not cat_df.empty:
        cat_fig = px.bar(
            cat_df.sort_values("default_exposure_millions"),
            x="default_exposure_millions",
            y="loan_category",
            color="loan_grade",
            color_discrete_map=GRADE_COLORS,
            orientation="h",
            text=cat_df.sort_values("default_exposure_millions").apply(
                lambda r: f"${r['default_exposure_millions']:.2f}M ({r['default_rate_pct']:.1f}%, n={int(r['n_loans']):,})",
                axis=1,
            ),
            hover_data=["default_cases", "total_exposure_millions", "exposure_rank"],
            title="Top 10 Intent × Grade Segments by Defaulted Principal ($M)",
            labels={
                "default_exposure_millions": "Defaulted Principal ($M)",
                "loan_category": "Loan Category (Intent · Grade)",
            },
        )
        cat_fig.update_traces(textposition="outside")
        st.plotly_chart(cat_fig, use_container_width=True)
        top_cat = cat_df.iloc[0]
        st.info(
            f"**Business Insight:** `{top_cat['loan_category']}` (`n={int(top_cat['n_loans']):,}`) ranks #1 in defaulted principal at "
            f"**${top_cat['default_exposure_millions']:.2f}M** with an **{top_cat['default_rate_pct']:.2f}%** default rate.\n\n"
            f"**Recommendation:** Apply tighter underwriting caps on `{top_cat['loan_category']}` and audit pricing adequacy on the other top-ranked segments above."
        )
    with st.expander("View SQL Query — Top 10 High-Exposure Loan Categories"):
        st.code(cat_res["sql"], language="sql")


def render_eda_tab(df: pd.DataFrame, audit_df: pd.DataFrame | None = None):
    st.subheader("Exploratory Data Analysis")
    if audit_df is not None and not audit_df.empty:
        st.markdown("### Before vs. After Data Cleaning Audit")
        st.dataframe(audit_df, use_container_width=True, hide_index=True)
        st.markdown("---")

    if df.empty:
        st.warning("No records match the current sidebar filters. Adjust filters to inspect EDA.")
        return

    eda_df = df.assign(
        status_label=df[TARGET_COLUMN].map({0: "Performing", 1: "Default"})
    )

    selected_feature = st.selectbox("Select numeric feature for distribution", NUMERIC_FEATURES)
    dist_fig = px.histogram(
        eda_df,
        x=selected_feature,
        nbins=45,
        color="status_label",
        color_discrete_map=STATUS_COLORS,
        marginal="box",
        title=f"{selected_feature} Distribution by Loan Status",
    )
    st.plotly_chart(dist_fig, use_container_width=True)

    selected_cat = st.selectbox("Select categorical feature for default rate", CATEGORICAL_FEATURES)
    cat_summary = (
        df.groupby(selected_cat, as_index=False)
        .agg(
            applications=(TARGET_COLUMN, "count"),
            default_rate_pct=(TARGET_COLUMN, lambda s: s.mean() * 100),
        )
        .sort_values("default_rate_pct", ascending=False)
    )
    cat_fig = px.bar(
        cat_summary,
        x=selected_cat,
        y="default_rate_pct",
        text=cat_summary["default_rate_pct"].map(lambda v: f"{v:.1f}%"),
        color="default_rate_pct",
        color_continuous_scale="YlOrRd",
        hover_data=["applications"],
        title=f"Default Rate (%) by {selected_cat}",
        labels={"default_rate_pct": "Default Rate (%)"},
    )
    cat_fig.update_traces(textposition="outside")
    st.plotly_chart(cat_fig, use_container_width=True)

    st.markdown("#### Correlation Heatmap")
    corr = df[NUMERIC_FEATURES + [TARGET_COLUMN]].corr()
    heatmap_fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        title="Numeric Feature Correlation Matrix",
    )
    st.plotly_chart(heatmap_fig, use_container_width=True)

    st.markdown("#### Scatter Analysis")
    x_feature = st.selectbox("X-axis", NUMERIC_FEATURES, index=4)
    y_feature = st.selectbox("Y-axis", NUMERIC_FEATURES, index=5)
    scatter_fig = px.scatter(
        eda_df,
        x=x_feature,
        y=y_feature,
        color="status_label",
        color_discrete_map=STATUS_COLORS,
        hover_data=["loan_grade", "loan_intent", "person_home_ownership", "person_income", "loan_amnt"],
        title="Default Risk Clusters",
        render_mode="webgl",
        opacity=0.6,
    )
    st.plotly_chart(scatter_fig, use_container_width=True)


def make_prediction(model, features: Dict[str, object]) -> Dict[str, object]:
    input_df = pd.DataFrame([features])
    proba = model.predict_proba(input_df)[0]
    probabilities = {
        "Performing (0)": float(proba[0]),
        "Default Risk (1)": float(proba[1]),
    }
    prediction = int(model.predict(input_df)[0])
    default_prob = float(proba[1])
    if default_prob >= 0.70:
        risk_band = "High"
    elif default_prob >= 0.30:
        risk_band = "Medium"
    else:
        risk_band = "Low"
    return {
        "prediction": prediction,
        "default_prob": default_prob,
        "risk_band": risk_band,
        "probabilities": probabilities,
    }


def render_prediction_tab(df: pd.DataFrame, model_bundle):
    st.subheader("Loan Underwriting & Credit Risk Prediction")
    best_model_name = model_bundle["best_risk_model_name"]
    best_model = model_bundle["risk_models"][best_model_name]
    st.write(f"Using **{best_model_name.replace('_', ' ').title()}** model for default scoring.")

    home_options = sorted(df["person_home_ownership"].dropna().unique().tolist())
    intent_options = sorted(df["loan_intent"].dropna().unique().tolist())
    grade_options = [g for g in LOAN_GRADE_ORDER if g in df["loan_grade"].unique()]
    prior_options = sorted(df["cb_person_default_on_file"].dropna().unique().tolist())

    def default_for(col: str, lo: float, hi: float) -> float:
        """Median of `col` clamped into the widget range (uploads can have odd medians)."""
        median = df[col].median()
        return lo if pd.isna(median) else min(max(float(median), lo), hi)

    with st.form("credit_risk_prediction_form"):
        col1, col2, col3, col4 = st.columns(4)
        person_age = col1.number_input(
            "Applicant Age", min_value=18, max_value=95, value=int(default_for("person_age", 18, 95))
        )
        person_income = col2.number_input(
            "Annual Income ($)",
            min_value=4000.0,
            max_value=1_000_000.0,
            value=default_for("person_income", 4000.0, 1_000_000.0),
            step=1000.0,
        )
        person_emp_length = col3.number_input(
            "Employment Length (Years)",
            min_value=0.0,
            max_value=50.0,
            value=default_for("person_emp_length", 0.0, 50.0),
            step=1.0,
        )
        cb_person_cred_hist_length = col4.number_input(
            "Credit History Length (Years)",
            min_value=1,
            max_value=40,
            value=int(default_for("cb_person_cred_hist_length", 1, 40)),
        )

        col5, col6, col7 = st.columns(3)
        loan_amnt = col5.number_input(
            "Loan Principal ($)",
            min_value=500,
            max_value=35_000,  # training data maximum
            value=int(default_for("loan_amnt", 500, 35_000)),
            step=500,
        )
        loan_int_rate = col6.number_input(
            "Interest Rate (%)",
            min_value=4.0,
            max_value=24.0,  # training data maximum is 23.22%
            value=round(default_for("loan_int_rate", 4.0, 24.0), 2),
            step=0.25,
        )
        loan_grade = col7.selectbox("Loan Grade", options=grade_options, index=1 if len(grade_options) > 1 else 0)

        col8, col9, col10 = st.columns(3)
        person_home_ownership = col8.selectbox("Home Ownership", options=home_options)
        loan_intent = col9.selectbox("Loan Intent", options=intent_options)
        cb_person_default_on_file = col10.selectbox("Prior Default on File", options=prior_options)

        submitted = st.form_submit_button("Score Loan Application")

    if submitted:
        loan_percent_income = round(float(loan_amnt) / max(float(person_income), 1.0), 4)
        features = {
            "person_age": int(person_age),
            "person_income": float(person_income),
            "person_emp_length": float(person_emp_length),
            "loan_amnt": int(loan_amnt),
            "loan_int_rate": float(loan_int_rate),
            "loan_percent_income": loan_percent_income,
            "cb_person_cred_hist_length": int(cb_person_cred_hist_length),
            "person_home_ownership": person_home_ownership,
            "loan_intent": loan_intent,
            "loan_grade": loan_grade,
            "cb_person_default_on_file": cb_person_default_on_file,
        }
        result = make_prediction(best_model, features)
        default_prob = result["default_prob"]
        risk_band = result["risk_band"]

        st.caption(f"Computed Debt-to-Income Ratio (`loan_percent_income`): **{loan_percent_income:.1%}**")
        if risk_band == "High":
            st.error(f"🚨 High Default Risk! Predicted default probability is {default_prob:.2%}.")
        elif risk_band == "Medium":
            st.warning(f"⚠️ Medium Default Risk — predicted default probability is {default_prob:.2%}.")
        else:
            st.success(f"🟩 Low Default Risk — predicted default probability is {default_prob:.2%}.")

        probabilities = result["probabilities"]
        prob_fig = go.Figure(
            data=[
                go.Bar(
                    x=list(probabilities.keys()),
                    y=list(probabilities.values()),
                    marker_color=["#2980b9", "#c0392b"],
                )
            ]
        )
        prob_fig.update_layout(yaxis=dict(tickformat=".0%"), title="Predicted Outcome Probabilities")
        st.plotly_chart(prob_fig, use_container_width=True)

        if SHAP_AVAILABLE:
            try:
                with st.spinner("Computing SHAP feature attribution..."):
                    preprocessor = best_model.named_steps["preprocessor"]
                    classifier = best_model.named_steps["classifier"]
                    background_raw = df[ALL_FEATURES].sample(min(120, len(df)), random_state=42)
                    background_matrix = preprocessor.transform(background_raw)
                    row_matrix = preprocessor.transform(pd.DataFrame([features]))
                    feature_names = [
                        name.replace("num__", "").replace("cat__", "")
                        for name in preprocessor.get_feature_names_out()
                    ]

                    if hasattr(classifier, "tree_"):
                        # Exact and ~6 ms; the generic permutation explainer takes ~20 s here.
                        explainer = shap.TreeExplainer(classifier, background_matrix)
                    else:
                        explainer = shap.Explainer(classifier.predict_proba, background_matrix)
                    shap_values = explainer(row_matrix)
                    default_shap = shap_values.values[0, :, 1]
                    contributions = (
                        pd.DataFrame({"feature": feature_names, "shap_value": default_shap})
                        .sort_values("shap_value", key=abs, ascending=False)
                        .head(12)
                    )
                    shap_fig = px.bar(
                        contributions.sort_values("shap_value"),
                        x="shap_value",
                        y="feature",
                        orientation="h",
                        title="Top Feature Drivers of Default Probability (SHAP values)",
                        color="shap_value",
                        color_continuous_scale="RdBu_r",
                    )
                    st.plotly_chart(shap_fig, use_container_width=True)
            except Exception as exc:  # pragma: no cover - shap fallback
                st.warning(f"Unable to generate SHAP explanation: {exc}")
        else:
            st.caption("Install `shap` to view feature attribution plots.")

        download_df = pd.DataFrame([features])
        download_df.insert(0, "predicted_risk_band", risk_band)
        download_df.insert(1, "prob_default", round(default_prob, 4))
        csv_buffer = download_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Underwriting Report (CSV)",
            data=csv_buffer,
            file_name="loan_underwriting_prediction.csv",
            mime="text/csv",
        )


def evaluate_threshold_impact(
    default_probs: np.ndarray,
    y_true: np.ndarray,
    loan_amounts: np.ndarray,
    threshold: float,
    review_cost: float,
    recovery_rate_pct: float,
) -> Dict[str, float]:
    """Compute confusion counts and financial impact metrics at a given threshold."""
    flagged = default_probs >= threshold
    tp_mask = flagged & (y_true == 1)
    fp_mask = flagged & (y_true == 0)

    tp = int(tp_mask.sum())
    fp = int(fp_mask.sum())
    prevented_loss = float(loan_amounts[tp_mask].sum() * (recovery_rate_pct / 100.0))
    total_review_cost = float((tp + fp) * review_cost)
    net_savings = prevented_loss - total_review_cost

    return {
        "threshold": threshold,
        "tp": tp,
        "fp": fp,
        "flagged": tp + fp,
        "prevented_loss": prevented_loss,
        "total_review_cost": total_review_cost,
        "net_savings": net_savings,
    }


def render_impact_simulator_tab(df: pd.DataFrame, model_bundle, metrics):
    st.subheader("Default Risk & Underwriting Impact Simulator")

    default_probs, iso_preds = score_portfolio(df, model_bundle)
    df_with_preds = df.assign(
        anomaly_flag=iso_preds,
        predicted_default_prob=np.round(default_probs, 4),
    )

    st.markdown("### Business Impact & Threshold Simulator (Illustrative Scenario-Based Savings)")
    st.info(
        "**Illustrative Scenario-Based Savings Disclaimer:** Dollar figures below represent "
        "illustrative scenario-based projections—not actual realized P&L. They assume (1) linear "
        "loss recovery (`TP Loan Principal × Recovery Rate`), (2) a fixed manual review cost per "
        "flagged loan, and (3) a static historical applicant distribution without macroeconomic drift. "
        "Loans are scored on the full dataset, including the rows the model was trained on, so "
        "TP/FP counts and savings are optimistic upper bounds."
    )

    sim_col1, sim_col2, sim_col3 = st.columns([2, 1, 1])
    threshold = sim_col1.slider(
        "Default Probability Threshold",
        min_value=0.30,
        max_value=0.95,
        value=0.75,
        step=0.01,
    )
    review_cost = sim_col2.number_input(
        "Avg. Manual Review Cost per Flagged Loan ($)",
        min_value=0.0,
        max_value=25_000.0,
        value=500.0,
        step=50.0,
    )
    recovery_rate = sim_col3.number_input(
        "Loss Recovery / Prevention Rate (%)",
        min_value=0.0,
        max_value=100.0,
        value=70.0,
        step=5.0,
    )

    y_true = df[TARGET_COLUMN].to_numpy()
    loan_amounts = df["loan_amnt"].to_numpy()
    current_impact = evaluate_threshold_impact(
        default_probs, y_true, loan_amounts, threshold, review_cost, recovery_rate
    )

    kpi_cols = st.columns(5)
    kpi_cols[0].metric(
        "Defaults Caught (TP)",
        f"{current_impact['tp']:,}",
        delta=f"of {int(y_true.sum()):,} actual",
    )
    kpi_cols[1].metric(
        "False Alarms (FP)",
        f"{current_impact['fp']:,}",
        delta=f"{current_impact['flagged']:,} total flagged",
        delta_color="off",
    )
    kpi_cols[2].metric(
        "Illustrative Loss Prevented",
        format_usd_compact(current_impact["prevented_loss"]),
    )
    kpi_cols[3].metric(
        "Manual Review Cost",
        format_usd_compact(current_impact["total_review_cost"]),
    )
    kpi_cols[4].metric(
        "Illustrative Scenario-Based Savings",
        format_usd_compact(current_impact["net_savings"]),
    )

    threshold_grid = np.round(np.arange(0.30, 0.951, 0.025), 3)
    curve_rows = [
        evaluate_threshold_impact(
            default_probs, y_true, loan_amounts, float(t), review_cost, recovery_rate
        )
        for t in threshold_grid
    ]
    curve_df = pd.DataFrame(curve_rows)
    opt_row = curve_df.loc[curve_df["net_savings"].idxmax()]

    savings_fig = go.Figure()
    savings_fig.add_trace(
        go.Scatter(
            x=curve_df["threshold"],
            y=curve_df["net_savings"],
            mode="lines+markers",
            name="Illustrative Scenario-Based Savings ($)",
            line=dict(color="#27ae60", width=3),
            customdata=np.stack(
                [
                    curve_df["tp"],
                    curve_df["fp"],
                    curve_df["prevented_loss"],
                    curve_df["total_review_cost"],
                ],
                axis=-1,
            ),
            hovertemplate=(
                "Threshold: %{x:.2f}<br>"
                "Illustrative Scenario-Based Savings: $%{y:,.0f}<br>"
                "Defaults Caught (TP): %{customdata[0]:,}<br>"
                "False Alarms (FP): %{customdata[1]:,}<br>"
                "Illustrative Loss Prevented: $%{customdata[2]:,.0f}<br>"
                "Review Cost: $%{customdata[3]:,.0f}<extra></extra>"
            ),
        )
    )
    savings_fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="#2980b9",
        annotation_text=f"Selected: {threshold:.2f}",
        annotation_position="top right",
    )
    savings_fig.add_vline(
        x=float(opt_row["threshold"]),
        line_dash="dot",
        line_color="#e67e22",
        annotation_text=f"Optimal: {opt_row['threshold']:.2f} ({format_usd_compact(opt_row['net_savings'])})",
        annotation_position="bottom right",
    )
    savings_fig.update_layout(
        title="Illustrative Scenario-Based Savings ($) Across Operating Thresholds",
        xaxis_title="Default Probability Threshold",
        yaxis_title="Illustrative Scenario-Based Savings ($)",
        hovermode="x unified",
    )
    st.plotly_chart(savings_fig, use_container_width=True)

    st.markdown("#### Isolation Forest Anomaly Benchmarks")
    if metrics and "isolation_forest" in metrics:
        iso_m = metrics["isolation_forest"]
        m_cols = st.columns(5)
        m_cols[0].metric("Accuracy", f"{iso_m.get('accuracy', 0):.3f}")
        m_cols[1].metric("Precision", f"{iso_m.get('precision', 0):.3f}")
        m_cols[2].metric("Recall", f"{iso_m.get('recall', 0):.3f}")
        m_cols[3].metric("F1 Macro", f"{iso_m.get('f1_macro', 0):.3f}")
        m_cols[4].metric("ROC-AUC", f"{iso_m.get('roc_auc', 0):.3f}")
        with st.expander("View Detailed Isolation Forest Classification Report"):
            st.code(str(iso_m.get("classification_report", "")))

    heatmap = px.density_heatmap(
        df_with_preds,
        x="loan_amnt",
        y="loan_int_rate",
        z="anomaly_flag",
        nbinsx=25,
        nbinsy=25,
        color_continuous_scale="Viridis",
        title="Anomaly Density (Loan Amount vs Interest Rate)",
    )
    st.plotly_chart(heatmap, use_container_width=True)

    st.markdown(f"#### Flagged High-Risk Loans (Probability ≥ {threshold:.2f})")
    flagged_loans = df_with_preds[
        df_with_preds["predicted_default_prob"] >= threshold
    ].sort_values("predicted_default_prob", ascending=False)
    st.dataframe(flagged_loans.head(50), use_container_width=True, hide_index=True)

    csv_buffer = flagged_loans.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Flagged Loans (CSV)",
        data=csv_buffer,
        file_name="flagged_high_risk_loans.csv",
        mime="text/csv",
        disabled=flagged_loans.empty,
    )


def render_simulation_tab(df: pd.DataFrame, model_bundle):
    st.subheader("Interactive Risk Simulation")
    st.caption(
        "Samples and perturbs borrower profiles from the static Kaggle dataset to stress-test "
        "model default probability scoring interactively."
    )
    best_model_name = model_bundle["best_risk_model_name"]
    best_model = model_bundle["risk_models"][best_model_name]

    if "simulation_log" not in st.session_state:
        st.session_state.simulation_log = []

    if st.button("Simulate Next Loan Application"):
        sampled = df[ALL_FEATURES].sample(1).iloc[0].to_dict()
        # Apply minor realistic jitter to numeric fields so every simulated applicant is unique
        sampled["person_income"] = float(
            np.round(np.clip(sampled["person_income"] * np.random.uniform(0.9, 1.1), 5000, 500_000), 0)
        )
        sampled["loan_amnt"] = int(
            np.clip(sampled["loan_amnt"] * np.random.uniform(0.85, 1.15), 500, 35_000)
        )
        sampled["loan_percent_income"] = round(
            sampled["loan_amnt"] / max(sampled["person_income"], 1.0), 2
        )
        result = make_prediction(best_model, sampled)
        st.session_state.simulation_log.insert(
            0,
            {
                **sampled,
                "predicted_risk_band": result["risk_band"],
                "prob_default": result["default_prob"],
            },
        )

    if st.session_state.simulation_log:
        st.markdown("#### Simulated Loan Applications Log")
        sim_df = pd.DataFrame(st.session_state.simulation_log)
        st.dataframe(sim_df.head(20), use_container_width=True, hide_index=True)

        fig = px.line(
            sim_df.head(20),
            y="prob_default",
            markers=True,
            title="Default Probability Across Recent Simulated Applications",
        )
        fig.update_layout(yaxis=dict(tickformat=".0%"), xaxis_title="Simulation #")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Click the button to generate simulated loan applications.")


def main():
    st.title("🛡️ Credit Risk & Default Decision Analytics Dashboard")
    st.caption(
        "Consulting-grade Credit Analytics powered by the Kaggle Credit Risk Dataset "
        "(`laotse/credit-risk-dataset`), In-Memory SQLite cohort analytics, ML default scoring "
        "(Logistic Regression, Decision Tree, Isolation Forest), SHAP explainability, "
        "and financial impact simulation."
    )

    uploaded_file = st.sidebar.file_uploader("Upload loan applications CSV", type=["csv"])
    df, audit_df = prepare_dataset_with_audit(uploaded_file)
    filtered_df = apply_sidebar_filters(df)

    try:
        model_bundle = load_model_bundle()
    except Exception as exc:  # missing pickle or scikit-learn version mismatch
        model_bundle = None
        st.error(
            f"Could not load the model bundle ({type(exc).__name__}: {exc}). Data tabs still work. "
            "Install the pinned `requirements.txt` (scikit-learn 1.7.2) or run `python model_training.py`."
        )
    metrics = load_metrics()

    tabs = st.tabs(
        [
            "Overview",
            "SQL Analytics",
            "EDA Dashboard",
            "Risk Prediction",
            "Default & Impact Simulator",
            "Interactive Risk Simulation",
        ]
    )
    with tabs[0]:
        render_overview_tab(filtered_df, metrics)
    with tabs[1]:
        render_sql_analytics_tab(filtered_df)
    with tabs[2]:
        render_eda_tab(filtered_df, audit_df)
    model_tabs = [
        lambda: render_prediction_tab(df, model_bundle),
        lambda: render_impact_simulator_tab(df, model_bundle, metrics),
        lambda: render_simulation_tab(df, model_bundle),
    ]
    for tab, render in zip(tabs[3:], model_tabs):
        with tab:
            if model_bundle is None:
                st.info("Model bundle unavailable. See the error above.")
            else:
                render()

    st.sidebar.markdown("---")
    st.sidebar.subheader("Download Portfolio Snapshot")
    csv_buffer = filtered_df.to_csv(index=False).encode("utf-8")
    st.sidebar.download_button(
        "Download Filtered Loans (CSV)",
        data=csv_buffer,
        file_name="credit_risk_portfolio_snapshot.csv",
        mime="text/csv",
        disabled=filtered_df.empty,
    )


if __name__ == "__main__":
    main()
