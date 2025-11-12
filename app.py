from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    import shap  # type: ignore

    SHAP_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    SHAP_AVAILABLE = False

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fraud_model.pkl"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"
DATA_PATH = BASE_DIR / "data" / "transactions.csv"

RISK_COLORS = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}
FEATURE_COLUMNS = [
    "age",
    "income",
    "transactions_per_month",
    "avg_transaction_amount",
    "credit_score",
    "late_payments",
]


st.set_page_config(
    page_title="Customer Risk Score & Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_sample_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@st.cache_resource(show_spinner=False)
def load_model_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_metrics() -> Dict[str, Dict[str, float]]:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text())
    return {}


def prepare_dataset(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        st.info("Using bundled sample dataset. Upload your own CSV to override.")
        return load_sample_data()
    try:
        df = pd.read_csv(uploaded_file)
        missing = [col for col in FEATURE_COLUMNS + ["risk_level", "fraud_flag"] if col not in df.columns]
        if missing:
            st.warning(
                "Uploaded file is missing expected columns. "
                f"Falling back to sample dataset. Missing: {', '.join(missing)}"
            )
            return load_sample_data()
        return df
    except Exception as exc:  # pragma: no cover - user input validation
        st.error(f"Unable to read uploaded file: {exc}")
        return load_sample_data()


@st.cache_data(show_spinner=False)
def compute_summary(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    risk_counts = df["risk_level"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
    fraud_counts = df["fraud_flag"].value_counts().rename(index={0: "Normal", 1: "Fraudulent"})
    summary_stats = df[FEATURE_COLUMNS].describe().T
    return {
        "risk_counts": risk_counts,
        "fraud_counts": fraud_counts,
        "summary_stats": summary_stats,
    }


def render_overview_tab(df: pd.DataFrame, metrics: Dict[str, Dict[str, float]]):
    st.subheader("Portfolio Snapshot")
    summary = compute_summary(df)

    cols = st.columns(3)
    cols[0].metric("Total Customers", f"{len(df):,}")
    cols[1].metric("Fraud Cases", f"{int(df['fraud_flag'].sum()):,}")
    cols[2].metric(
        "High-Risk Share",
        f"{summary['risk_counts'].get('High', 0) / len(df) * 100:.1f}%",
    )

    pie_fig = px.pie(
        values=summary["risk_counts"],
        names=summary["risk_counts"].index,
        color=summary["risk_counts"].index,
        color_discrete_map=RISK_COLORS,
        title="Risk Level Composition",
        hole=0.35,
    )
    fraud_fig = px.bar(
        x=summary["fraud_counts"].index,
        y=summary["fraud_counts"].values,
        color=summary["fraud_counts"].index,
        color_discrete_sequence=["#2980b9", "#c0392b"],
        title="Fraud vs Normal Transactions",
    )

    st.plotly_chart(pie_fig, use_container_width=True)
    st.plotly_chart(fraud_fig, use_container_width=True)

    st.markdown("### Model Performance")
    if not metrics:
        st.info("Model metrics file not found. Run the training notebook to generate metrics.")
        return

    metrics_df = pd.DataFrame(metrics).T[["accuracy", "f1_macro", "f1_weighted"]]
    st.dataframe(metrics_df.style.format("{:.3f}"), use_container_width=True)


def render_eda_tab(df: pd.DataFrame):
    st.subheader("Exploratory Data Analysis")

    selected_feature = st.selectbox("Select feature for distribution", FEATURE_COLUMNS)
    dist_fig = px.histogram(
        df,
        x=selected_feature,
        nbins=40,
        color="risk_level",
        color_discrete_map=RISK_COLORS,
        marginal="box",
        title=f"{selected_feature} distribution by risk level",
    )
    st.plotly_chart(dist_fig, use_container_width=True)

    st.markdown("#### Correlation Heatmap")
    corr = df[FEATURE_COLUMNS + ["fraud_flag"]].corr()
    heatmap_fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        title="Feature Correlation Matrix",
    )
    st.plotly_chart(heatmap_fig, use_container_width=True)

    st.markdown("#### Scatter Analysis")
    x_feature = st.selectbox("X-axis", FEATURE_COLUMNS, index=2)
    y_feature = st.selectbox("Y-axis", FEATURE_COLUMNS, index=3)
    scatter_fig = px.scatter(
        df,
        x=x_feature,
        y=y_feature,
        color="risk_level",
        color_discrete_map=RISK_COLORS,
        size="transactions_per_month",
        hover_data=["customer_id", "credit_score", "late_payments"],
        title="Risk Clusters",
    )
    st.plotly_chart(scatter_fig, use_container_width=True)


def make_prediction(model, features: Dict[str, float]) -> Dict[str, float]:
    input_df = pd.DataFrame([features])
    probabilities = {}
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(input_df)[0]
        for label, score in zip(model.classes_, proba):
            probabilities[label] = float(score)
    prediction = model.predict(input_df)[0]
    return {"prediction": prediction, "probabilities": probabilities}


def render_prediction_tab(df: pd.DataFrame, model_bundle):
    st.subheader("Customer Risk Prediction")
    best_model_name = model_bundle["best_risk_model_name"]
    best_model = model_bundle["risk_models"][best_model_name]
    st.write(f"Using **{best_model_name.replace('_', ' ').title()}** model for predictions.")

    with st.form("risk_prediction_form"):
        col1, col2, col3 = st.columns(3)
        age = col1.number_input("Age", min_value=18, max_value=90, value=int(df["age"].median()))
        income = col2.number_input(
            "Monthly Income (₹)",
            min_value=5000.0,
            max_value=300000.0,
            value=float(df["income"].median()),
            step=1000.0,
        )
        credit_score = col3.number_input(
            "Credit Score",
            min_value=300,
            max_value=850,
            value=int(df["credit_score"].median()),
            step=5,
        )

        col4, col5, col6 = st.columns(3)
        transactions_per_month = col4.number_input(
            "Transactions per Month",
            min_value=1,
            max_value=200,
            value=int(df["transactions_per_month"].median()),
        )
        avg_transaction_amount = col5.number_input(
            "Average Transaction Amount (₹)",
            min_value=100.0,
            max_value=50000.0,
            value=float(df["avg_transaction_amount"].median()),
            step=100.0,
        )
        late_payments = col6.number_input(
            "Late Payments per Year",
            min_value=0,
            max_value=20,
            value=int(df["late_payments"].median()),
        )

        submitted = st.form_submit_button("Predict Risk")

    if submitted:
        features = {
            "age": age,
            "income": income,
            "transactions_per_month": transactions_per_month,
            "avg_transaction_amount": avg_transaction_amount,
            "credit_score": credit_score,
            "late_payments": late_payments,
        }
        result = make_prediction(best_model, features)
        prediction = result["prediction"]
        probabilities = result["probabilities"]

        proba_value = probabilities.get("High", 0.0)
        if proba_value >= 0.8:
            st.error(f"🚨 High risk alert! Probability of High risk is {proba_value:.2%}.")
        elif prediction == "High":
            st.warning("⚠️ Customer predicted as High Risk.")
        elif prediction == "Medium":
            st.info("🟧 Customer predicted as Medium Risk.")
        else:
            st.success("🟩 Customer predicted as Low Risk.")

        if probabilities:
            st.markdown("#### Prediction Probabilities")
            prob_fig = go.Figure(
                data=[
                    go.Bar(
                        x=list(probabilities.keys()),
                        y=list(probabilities.values()),
                        marker_color=[RISK_COLORS.get(k, "#34495e") for k in probabilities.keys()],
                    )
                ]
            )
            prob_fig.update_layout(yaxis=dict(tickformat=".0%"), title="Risk Probability Distribution")
            st.plotly_chart(prob_fig, use_container_width=True)

        if SHAP_AVAILABLE:
            try:
                with st.spinner("Computing SHAP explanation..."):
                    background = df[FEATURE_COLUMNS].sample(min(200, len(df)), random_state=42)
                    explainer = shap.Explainer(best_model, background)
                    shap_values = explainer(pd.DataFrame([features]))
                    contributions = pd.DataFrame(
                        {
                            "feature": FEATURE_COLUMNS,
                            "shap_value": shap_values.values[0],
                        }
                    ).sort_values("shap_value", key=abs, ascending=False)
                    shap_fig = px.bar(
                        contributions,
                        x="shap_value",
                        y="feature",
                        orientation="h",
                        title="Feature impact on risk prediction (SHAP values)",
                        color="shap_value",
                        color_continuous_scale="RdBu",
                    )
                    st.plotly_chart(shap_fig, use_container_width=True)
            except Exception as exc:  # pragma: no cover - shap fallback
                st.warning(f"Unable to generate SHAP explanation: {exc}")
        else:
            st.caption("Install shap to view explainability plots.")

        download_df = pd.DataFrame([features])
        download_df.insert(0, "predicted_risk_level", prediction)
        if probabilities:
            for label, score in probabilities.items():
                download_df[f"prob_{label.lower()}"] = score
        csv_buffer = download_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Prediction Report (CSV)",
            data=csv_buffer,
            file_name="customer_risk_prediction.csv",
            mime="text/csv",
        )


def render_fraud_tab(df: pd.DataFrame, model_bundle, metrics):
    st.subheader("Fraud Detection Insights")
    iso_model = model_bundle["isolation_forest"]

    iso_preds = np.where(iso_model.predict(df[FEATURE_COLUMNS]) == -1, 1, 0)
    df_with_preds = df.assign(anomaly_flag=iso_preds)

    st.markdown("#### Fraud Detection Performance")
    if metrics and "isolation_forest" in metrics:
        st.json(metrics["isolation_forest"])

    heatmap = px.density_heatmap(
        df_with_preds,
        x="transactions_per_month",
        y="avg_transaction_amount",
        z="anomaly_flag",
        nbinsx=25,
        nbinsy=25,
        color_continuous_scale="Viridis",
        title="Anomaly Density",
    )
    st.plotly_chart(heatmap, use_container_width=True)

    st.markdown("#### Fraudulent Customers")
    fraud_cases = df_with_preds[df_with_preds["anomaly_flag"] == 1]
    st.dataframe(fraud_cases.head(20), use_container_width=True)

    csv_buffer = fraud_cases.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Fraud Cases (CSV)",
        data=csv_buffer,
        file_name="suspected_fraud_cases.csv",
        mime="text/csv",
        disabled=fraud_cases.empty,
    )


def render_simulation_tab(model_bundle):
    st.subheader("Real-Time Risk Simulation")
    best_model_name = model_bundle["best_risk_model_name"]
    best_model = model_bundle["risk_models"][best_model_name]

    if "simulation_log" not in st.session_state:
        st.session_state.simulation_log = []

    if st.button("Generate Next Transaction"):
        simulated = {
            "age": int(np.random.randint(21, 70)),
            "income": float(np.clip(np.random.normal(45000, 12000), 12000, 200000)),
            "transactions_per_month": int(max(1, np.random.poisson(18))),
            "avg_transaction_amount": float(np.clip(np.random.normal(2500, 800), 100, 50000)),
            "credit_score": int(np.clip(np.random.normal(680, 70), 300, 850)),
            "late_payments": int(np.clip(np.random.poisson(2), 0, 20)),
        }
        result = make_prediction(best_model, simulated)
        st.session_state.simulation_log.insert(
            0,
            {
                **simulated,
                "predicted_risk": result["prediction"],
                "prob_high": result["probabilities"].get("High", 0.0),
            },
        )

    if st.session_state.simulation_log:
        st.markdown("#### Live Stream of Simulated Customers")
        sim_df = pd.DataFrame(st.session_state.simulation_log)
        st.dataframe(sim_df.head(20), use_container_width=True)

        fig = px.line(
            sim_df.head(20),
            y="prob_high",
            markers=True,
            title="High-Risk Probability over Recent Simulations",
        )
        fig.update_layout(yaxis=dict(tickformat=".0%"), xaxis_title="Simulation #")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Click the button to start streaming simulated customers.")


def main():
    st.title("🛡️ Customer Risk Score & Fraud Detection Dashboard")
    st.caption("Monitor credit risk tiers and detect fraud using machine learning models (Logistic Regression, Decision Tree, Isolation Forest).")

    uploaded_file = st.sidebar.file_uploader("Upload customer transactions CSV", type=["csv"])
    df = prepare_dataset(uploaded_file)
    model_bundle = load_model_bundle()
    metrics = load_metrics()

    tabs = st.tabs(["Overview", "EDA Dashboard", "Risk Prediction", "Fraud Detection", "Simulation"])
    with tabs[0]:
        render_overview_tab(df, metrics)
    with tabs[1]:
        render_eda_tab(df)
    with tabs[2]:
        render_prediction_tab(df, model_bundle)
    with tabs[3]:
        render_fraud_tab(df, model_bundle, metrics)
    with tabs[4]:
        render_simulation_tab(model_bundle)

    st.sidebar.markdown("---")
    st.sidebar.subheader("Download Combined Risk Report")
    report_df = df[["customer_id", "risk_level", "fraud_flag"] + FEATURE_COLUMNS]
    csv_buffer = report_df.to_csv(index=False).encode("utf-8")
    st.sidebar.download_button(
        "Download Portfolio Snapshot (CSV)",
        data=csv_buffer,
        file_name="portfolio_risk_report.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
