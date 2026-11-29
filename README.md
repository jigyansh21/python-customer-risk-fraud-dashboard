# Credit Risk & Default Decision Analytics Platform

A consulting-grade **Decision Analytics** portfolio project built natively on the **Kaggle Credit Risk Dataset (`laotse/credit-risk-dataset`)** to quantify loan portfolio exposure, isolate high-risk borrower cohorts via SQL analytics, score default probabilities with explainable machine learning, and optimize manual underwriting thresholds using a **Net Financial Savings** framework.

---

## 1. Business Problem

Consumer and personal lending portfolios face two coupled profitability risks:

1. **Concentrated Credit Default Exposure:** High debt-to-income ratios (`loan_percent_income`), renter liquidity constraints, and sub-prime credit grades (`D–G`) create sharp non-linear default cliffs that erode net interest margin.
2. **Underwriting Review Cost vs. Loss Prevention Trade-off:** Flagging too many marginal applications inflates manual underwriting expenses, while overly conservative cutoffs let high-principal defaults slip onto the balance sheet.

This platform translates **32,409** cleaned loan applications (**$310.88M** total principal exposure) into **executive portfolio KPIs**, **SQL-driven cohort diagnostics**, **SHAP-explainable underwriting scores**, and **cost-aware threshold simulation**.

---

## 2. System Architecture (`kagglehub` + Python + SQLite + ML + Streamlit)

```
┌───────────────────────────┐      ┌──────────────────────────────────┐
│   fetch_data.py           │      │   sql/analytics_queries.sql      │
│   Downloads Kaggle        ├─────►│   CTEs, LAG(), DENSE_RANK()      │
│   laotse/credit-risk      │      └────────────────┬─────────────────┘
└─────────────┬─────────────┘                       │
              ▼                                     ▼
┌───────────────────────────┐      ┌──────────────────────────────────┐
│   data_utils.py           │      │   sql_analytics.py               │
│   Schema & hygiene rules  ├─────►│   In-memory SQLite (`loans`)     │
└─────────────┬─────────────┘      └────────────────┬─────────────────┘
              │                                     │
              ▼                                     ▼
┌───────────────────────────┐      ┌──────────────────────────────────┐
│   model_training.py       │      │   app.py (6-Tab Streamlit UI)    │
│   • Logistic Regression   │      │   1. Overview (Executive KPIs)   │
│   • Decision Tree         ├─────►│   2. SQL Analytics               │
│   • Isolation Forest      │      │   3. EDA Dashboard               │
│   → credit_risk_model.pkl │      │   4. Risk Prediction + SHAP      │
│   → model_metrics.json    │      │   5. Default & Impact Simulator  │
└───────────────────────────┘      │   6. Real-Time Simulation        │
                                   └──────────────────────────────────┘
```

### Repository Structure

```text
python-customer-risk-fraud-dashboard-main/
├── app.py                        # 6-tab Streamlit Decision Analytics dashboard
├── fetch_data.py                 # Downloads laotse/credit-risk-dataset via kagglehub
├── data_utils.py                 # Native schema definitions & outlier cleaning
├── model_training.py             # ColumnTransformer + ML training & evaluation pipeline
├── sql_analytics.py              # In-memory SQLite query runner (`loans` table)
├── sql/
│   └── analytics_queries.sql     # Analytical SQL queries (CTEs, LAG, DENSE_RANK)
├── data/
│   └── credit_risk_dataset.csv   # Kaggle Credit Risk Dataset (32,581 raw / 32,409 clean)
├── models/
│   ├── credit_risk_model.pkl     # Persisted sklearn pipelines (LR, DT, Isolation Forest)
│   └── model_metrics.json        # Accuracy, Precision, Recall, F1, ROC-AUC benchmarks
├── notebooks/
│   └── risk_model_training.ipynb # Exploratory model development notebook
├── sample_upload.csv             # 50-row native schema CSV for upload testing
├── requirements.txt              # Pinned Python dependencies + kagglehub
└── README.md
```

---

## 3. Dataset & Model Benchmarks

### Native Loan-Application Schema (`laotse/credit-risk-dataset`)
- **Borrower Profile:** `person_age`, `person_income` ($), `person_home_ownership` (`RENT`, `MORTGAGE`, `OWN`, `OTHER`), `person_emp_length` (years), `cb_person_default_on_file` (`Y`/`N`), `cb_person_cred_hist_length` (years)
- **Loan Terms & Structure:** `loan_intent` (`EDUCATION`, `MEDICAL`, `VENTURE`, `PERSONAL`, `DEBTCONSOLIDATION`, `HOMEIMPROVEMENT`), `loan_grade` (`A`–`G`), `loan_amnt` ($), `loan_int_rate` (%), `loan_percent_income`
- **Target:** `loan_status` (`0` = Performing, `1` = Default — **21.9%** default rate, **$76.93M** defaulted principal across **32,409** cleaned records after removing impossible age > 100 / employment > 60 entries and exact duplicates)

### Model Performance (`models/model_metrics.json`)

| Model | Task | Accuracy | Precision | Recall | F1-Macro | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** (Selected Best) | Default Classification | **0.916** | **0.861** | **0.737** | **0.871** | **0.908** |
| **Logistic Regression** | Default Classification | 0.806 | 0.539 | 0.782 | 0.753 | 0.872 |
| **Isolation Forest** | Anomaly Detection | 0.760 | 0.393 | 0.180 | 0.552 | 0.662 |

---

## 4. Key SQL Insights (`sql/analytics_queries.sql`)

All SQL queries run live against an in-memory `sqlite3` `loans` table reflecting active sidebar filters (`loan_grade`, `loan_intent`, `person_home_ownership`, `cb_person_default_on_file`):

1. **Income & Home Ownership Cohort Vulnerability (CTEs + Aggregations):**
   - **RENT + `<35k` Income** experiences a **53.06% default rate** across **4,363** loans (**$25.57M** exposure), versus **1.46%** for **OWN + `35k–75k`** and **8.65%** for **MORTGAGE + `>75k`** (**$72.19M** exposure).
   - **RENT + `35k–75k`** carries the single largest exposure concentration at **$84.05M** (**9,237** loans, **26.40%** default rate).
2. **Grade-over-Grade Risk Cliff (`LAG` Window Function):**
   - Portfolio default risk exhibits a sharp structural cliff at **Grade D**, jumping **+38.29 percentage points** from Grade C (**20.76%**) to Grade D (**59.05%**, **$22.74M** defaulted principal — the largest dollar default loss of any grade).
   - **Grade G** reaches a **98.44% default rate** (63 of 64 loans defaulted, **20.25%** average interest rate).
3. **Loan Intent & Affordability Breakdown:**
   - **DEBTCONSOLIDATION** leads default incidence (**28.68%**, 1,488 defaults, **$49.84M** exposure), followed by **MEDICAL** (**26.76%**) and **HOMEIMPROVEMENT** (**26.15%**).
   - **VENTURE** carries the lowest default rate (**14.86%**), while **EDUCATION** holds the largest total principal (**$60.75M**, **17.26%** default rate).
4. **Top 15 Highest-Exposure Defaulted Loans (`DENSE_RANK` Partitioned by Intent):**
   - Surfaces the **$35,000** maximum-principal defaults within each `loan_intent` for post-mortem underwriting audit.

---

## 5. Financial Impact & Threshold Optimization Framework

In the **Default & Impact Simulator** tab, stakeholders tune three operating parameters:

- **Default Probability Threshold ($t \in [0.30, 0.95]$)**
- **Avg. Manual Review Cost per Flagged Loan ($C_{\text{review}}$, default $500)**
- **Loss Recovery / Prevention Rate ($r$, default 70%)**

$$\text{Credit Loss Prevented} = \sum_{i \in \text{TP}(t)} \text{Loan Principal}_i \times r$$

$$\text{Total Manual Review Cost} = \bigl(\text{TP}(t) + \text{FP}(t)\bigr) \times C_{\text{review}}$$

$$\text{Net Financial Savings} = \text{Credit Loss Prevented} - \text{Total Manual Review Cost}$$

At baseline assumptions ($500 review cost, 70% loss recovery):
- A conservative threshold (`0.75`) achieves high underwriting precision (**4,894 TP**, **255 FP**), generating **$37.20M** in Net Financial Savings.
- Sweeping the threshold curve identifies the profit-maximizing cutoff near **0.35** (**5,860 TP**, **3,851 FP**), lifting Net Financial Savings to **$41.49M**.

---

## 6. Setup & Execution

1. **Create and activate a Python 3.10+ environment**, then install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. **(Optional) Re-download the Kaggle dataset and retrain models:**
   ```bash
   python fetch_data.py
   python model_training.py
   ```
3. **Launch the Streamlit application:**
   ```bash
   streamlit run app.py
   ```
4. Open [http://localhost:8501](http://localhost:8501) in your browser.
