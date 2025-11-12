# Customer Risk Score & Fraud Detection Dashboard

Monitor customer credit risk segments and highlight potential fraud with an interactive Streamlit dashboard powered by machine learning models.

## 🎯 Objective

- Classify customers into **Low**, **Medium**, and **High** risk tiers using transactional and behavioral data.
- Detect anomalous behaviour with an Isolation Forest fraud detector.
- Provide rich EDA visuals, explainable predictions, and a live simulation feed for business users.

## 📁 Project Structure

```
customer-risk-fraud-dashboard/
├── app.py                         # Streamlit web application
├── data/
│   └── transactions.csv           # Synthetic customer dataset (~800 rows)
├── models/
│   ├── fraud_model.pkl            # Persisted pipelines (risk + fraud)
│   └── model_metrics.json         # Evaluation metrics for all models
├── notebooks/
│   └── risk_model_training.ipynb  # EDA and model development notebook
├── model_training.py              # Utility script to retrain models
├── requirements.txt               # Python dependencies
└── README.md
```

## 🧾 Dataset Overview

Synthetic observations representing customer behaviour:

| Column | Description |
| ------ | ----------- |
| `customer_id` | Unique identifier |
| `age` | Customer age |
| `income` | Monthly income (₹) |
| `transactions_per_month` | Count of monthly transactions |
| `avg_transaction_amount` | Mean spend per transaction (₹) |
| `credit_score` | Bureau score (300–850) |
| `late_payments` | Delinquency count per year |
| `fraud_flag` | 1 if labelled fraudulent transaction |
| `risk_level` | Target label: Low / Medium / High |

Feel free to replace `data/transactions.csv` with your institution’s extract (headers must match).

## 🤖 Models

- **Risk Scoring**: Logistic Regression and Decision Tree (best selected automatically).
- **Fraud Detection**: Isolation Forest (unsupervised anomaly detector).
- **Explainability**: Optional SHAP-based feature impact visualisation.

Evaluation reports are stored in `models/model_metrics.json` and surfaced in the dashboard.

## 📊 Dashboard Features

- **Overview**: Portfolio KPIs, risk mix pie chart, fraud bar chart, model metrics table.
- **EDA Dashboard**: Interactive histograms, scatter plots, correlation heatmap.
- **Risk Prediction**: Customer input form with probability distribution, alert if high-risk probability ≥ 0.8, downloadable report.
- **Fraud Detection**: Anomaly density map, suspected fraud cases table + export.
- **Simulation**: Real-time synthetic transaction stream to stress-test the model.

References for write-up: KreditBee / Paytm (India) and Stripe (global) customer risk and fraud modelling use-cases.

## 🚀 Getting Started

1. **Create and activate** a Python 3.10+ environment.
2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
3. **(Optional) Retrain models**
   ```bash
   python model_training.py
   ```
4. **Launch the dashboard**
   ```bash
   streamlit run app.py
   ```
5. Navigate to [http://localhost:8501](http://localhost:8501) in your browser.

## 📓 Notebook

Run `notebooks/risk_model_training.ipynb` for a detailed walk-through covering:

- Data quality checks and descriptive statistics.
- Seaborn/matplotlib visualisations (distribution, boxplots, correlation).
- Pipeline creation, training, and evaluation for all models.
- Model persistence for the Streamlit app.

## 🛡️ Notes

- The project defaults to the synthetic dataset but supports CSV uploads with identical schema.
- SHAP plots are optional; install the package to enable feature attribution charts.
- Extend the simulation tab or integrate with streaming data sources for real-time deployments.

Happy modelling!


