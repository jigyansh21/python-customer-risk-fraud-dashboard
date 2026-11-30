# Credit Risk & Default Decision Analytics Platform

**Live Dashboard:** https://python-customer-risk-fraud-dashboard.streamlit.app/

A consulting-grade **Decision Analytics** portfolio project built natively on the **Kaggle Credit Risk Dataset (`laotse/credit-risk-dataset`)** to quantify loan portfolio exposure, isolate high-risk borrower cohorts via SQL analytics, score default probabilities with explainable machine learning, and optimize manual underwriting thresholds using an **Illustrative Scenario-Based Savings** framework.

## Demo Walkthrough

https://github.com/user-attachments/assets/246b2a0a-3a3a-4b16-ae4a-c0862f33e33e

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
│   Downloads Kaggle        ├─────►│   8 Queries: CTEs, LAG, SUM,     │
│   laotse/credit-risk      │      │   DENSE_RANK()                   │
└─────────────┬─────────────┘      └────────────────┬─────────────────┘
              ▼                                     ▼
┌───────────────────────────┐      ┌──────────────────────────────────┐
│   data_utils.py           │      │   sql_analytics.py               │
│   Schema & Quality Audit  ├─────►│   In-memory SQLite (`loans`)     │
└─────────────┬─────────────┘      └────────────────┬─────────────────┘
              │                                     │
              ▼                                     ▼
┌───────────────────────────┐      ┌──────────────────────────────────┐
│   model_training.py       │      │   app.py (6-Tab Streamlit UI)    │
│   • Logistic Regression   │      │   1. Overview (Executive KPIs)   │
│   • Decision Tree         ├─────►│   2. SQL Analytics (8 Queries)   │
│   • Isolation Forest      │      │   3. EDA Dashboard + Data Audit  │
│   → credit_risk_model.pkl │      │   4. Risk Prediction + SHAP      │
│   → model_metrics.json    │      │   5. Default & Impact Simulator  │
└───────────────────────────┘      │   6. Interactive Risk Simulation │
                                   └──────────────────────────────────┘
```

### Repository Structure

```text
python-customer-risk-fraud-dashboard-main/
├── app.py                        # 6-tab Streamlit Decision Analytics dashboard
├── fetch_data.py                 # Downloads laotse/credit-risk-dataset via kagglehub
├── data_utils.py                 # Native schema, outlier cleaning & Data Quality Audit
├── model_training.py             # ColumnTransformer + ML training & evaluation pipeline
├── sql_analytics.py              # In-memory SQLite query runner (`loans` table)
├── sql/
│   └── analytics_queries.sql     # 8 analytical SQL queries (CTEs, LAG, SUM, DENSE_RANK)
├── data/
│   └── credit_risk_dataset.csv   # Kaggle Credit Risk Dataset (32,581 raw / 32,409 clean)
├── models/
│   ├── credit_risk_model.pkl     # Persisted sklearn pipelines (LR, DT, Isolation Forest)
│   └── model_metrics.json        # Accuracy, Precision, Recall, F1, ROC-AUC benchmarks
├── notebooks/
│   └── risk_model_training.ipynb # Audit, EDA & holdout evaluation (imports project modules)
├── sample_upload.csv             # 50-row native schema CSV for upload testing
├── test_core.py                  # Self-check: `python test_core.py` (data, SQL, model, app)
├── requirements.txt              # Pinned Python dependencies + kagglehub
└── README.md
```

---

## 3. Data Quality Audit & Dataset Schema

### Before vs. After Data Cleaning Audit

| Audit Stage / Check | Before Cleaning | After Cleaning | Handling / Notes |
| :--- | :---: | :---: | :--- |
| **Raw Dataset Records** | `32,581` | `32,409` | Source Kaggle `laotse/credit-risk-dataset` rows |
| **Impossible Outliers Removed** | `7` (`5` age > 100, `2` emp_length > 60) | `0` | Dropped impossible data-entry typos prior to analysis |
| **Exact Duplicate Records Removed** | `165` | `0` | Deduplicated identical loan-applicant records |
| **Missing `person_emp_length` (Imputed, Not Dropped)** | `895` | `887` retained as `NULL` | Preserved in SQL/EDA; median-imputed inside sklearn `ColumnTransformer` |
| **Missing `loan_int_rate` (Imputed, Not Dropped)** | `3,116` | `3,094` retained as `NULL` | Preserved in SQL/EDA; median-imputed inside sklearn `ColumnTransformer` |
| **Final Cleaned Records** | `32,581` | **`32,409`** | **99.47%** retained (`172` invalid/duplicate rows removed) |

### Native Loan-Application Schema
- **Borrower Profile:** `person_age`, `person_income` ($), `person_home_ownership` (`RENT`, `MORTGAGE`, `OWN`, `OTHER`), `person_emp_length` (years), `cb_person_default_on_file` (`Y`/`N`), `cb_person_cred_hist_length` (years)
- **Loan Terms & Structure:** `loan_intent` (`EDUCATION`, `MEDICAL`, `VENTURE`, `PERSONAL`, `DEBTCONSOLIDATION`, `HOMEIMPROVEMENT`), `loan_grade` (`A`–`G`), `loan_amnt` ($), `loan_int_rate` (%), `loan_percent_income`
- **Target:** `loan_status` (`0` = Performing, `1` = Default — **21.9%** default rate, **$76.93M** defaulted principal across **32,409** cleaned records)

---

## 4. Model Performance Benchmarks (`models/model_metrics.json`)

| Model | Task | Accuracy | Precision | Recall | F1-Macro | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Decision Tree** *(Selected Best)* | Default Classification | **0.916** | **0.861** | **0.737** | **0.871** | **0.908** |
| **Logistic Regression** | Default Classification | 0.806 | 0.539 | 0.782 | 0.753 | 0.872 |
| **Isolation Forest** | Anomaly Detection | 0.760 | 0.393 | 0.180 | 0.552 | 0.662 |

---

## 5. SQL Analytics Layer — 8 Queries Overview (`sql/analytics_queries.sql`)

All 8 SQL queries execute live against an in-memory `sqlite3` `loans` table reflecting active sidebar filters (`loan_grade`, `loan_intent`, `person_home_ownership`, `cb_person_default_on_file`):

1. **Income & Home Ownership Cohort Risk Analysis (`cohort_analysis`, CTEs + Aggregations):** Tracks total loans, average interest rate, total exposure, `historical_default_on_file_pct`, and default rate. `RENT · <35k` (`n=4,363`) records a **53.06%** default rate vs **1.46%** for `OWN · 35k–75k` (`n=1,304`).
2. **Loan Grade Risk Progression (`grade_progression`, `LAG` Window Function):** Surfaces the **+38.29 pp** default step jump at **Grade D** (`59.05%`, `n=3,619`, **$22.74M** defaulted principal) and **98.44%** default rate in **Grade G** (`n=64`).
3. **Top-Ranked Defaulted Loans per Intent (`top_default_loans`, `DENSE_RANK`, first 15 rows):** Ranks **$35,000** maximum-principal defaults partitioned by `loan_intent` for post-mortem underwriting audit (rank 1 of every intent first, then rank 2 — not the 15 largest overall).
4. **Loan Intent & Affordability Risk Breakdown (`intent_breakdown`):** Compares default rates, ticket sizes, interest rates, and DTI across intents (`DEBTCONSOLIDATION` leads at **28.68%**, `n=5,189`, vs `VENTURE` at **14.86%**, `n=5,679`).
5. **Default Rate & Exposure Concentration by Loan Intent (`intent_exposure_summary`, CTE + Window `SUM`):** Quantifies defaulted principal dollar share; **MEDICAL** (`n=6,042`, **26.76%**) and **DEBTCONSOLIDATION** (`n=5,189`, **28.68%**) drive **$18.12M** (**23.56%**) and **$16.55M** (**21.51%**) of total defaulted principal.
6. **Income Bracket Default Analysis (`income_bracket_analysis`, `CASE WHEN` Tiers):** Reports sample count `n` alongside default rate and DTI; `<35k` (`n=6,184`) defaults at **45.10%** while `35k–75k` (`n=17,399`, **19.47%**) holds **$42.41M** in defaulted principal.
7. **Default Contribution % by Loan Grade (`grade_default_contribution`, Window `SUM()`):** Computes each grade's share of total defaults and defaulted principal; **Grade D** (`n=3,619`) drives **30.15%** of defaults and **29.56%** (**$22.74M**) of dollar default losses.
8. **Top 10 High-Exposure Loan Categories (`top_high_exposure_categories`, `Intent × Grade` + `DENSE_RANK`):** Ranks granular segments by defaulted principal, led by `MEDICAL · Grade D` (**$6.25M**, **87.94%**, `n=655`) and `DEBTCONSOLIDATION · Grade D` (**$6.06M**, **92.81%**, `n=598`).

---

## 6. Illustrative Scenario-Based Savings Framework

In the **Default & Impact Simulator** tab, stakeholders tune three scenario parameters:

- **Default Probability Threshold ($t \in [0.30, 0.95]$)**
- **Avg. Manual Review Cost per Flagged Loan ($C_{\text{review}}$, default $500)**
- **Loss Recovery / Prevention Rate ($r$, default 70%)**

$$\text{Illustrative Loss Prevented} = \sum_{i \in \text{TP}(t)} \text{Loan Principal}_i \times r$$

$$\text{Total Manual Review Cost} = \bigl(\text{TP}(t) + \text{FP}(t)\bigr) \times C_{\text{review}}$$

$$\text{Illustrative Scenario-Based Savings} = \text{Illustrative Loss Prevented} - \text{Total Manual Review Cost}$$

> **Disclaimer & Assumptions:** All dollar figures shown in the simulator are **Illustrative Scenario-Based Savings**, not actual realized P&L. Projections assume (1) linear loss recovery on flagged true-positive principal, (2) a constant manual underwriting cost per flagged loan, and (3) a static historical applicant distribution without macroeconomic or behavioral drift. Loans are scored on the full dataset, **including the rows the model was trained on**, so the TP/FP counts and savings below are optimistic upper bounds rather than out-of-sample estimates.

At baseline scenario assumptions ($500 review cost, 70% loss recovery):
- A conservative threshold (`0.75`) achieves high underwriting precision (**4,894 TP**, **255 FP**), yielding **$37.20M** in Illustrative Scenario-Based Savings.
- Sweeping the threshold curve identifies an illustrative scenario optimum near **0.35** (**5,860 TP**, **3,851 FP**), lifting Illustrative Scenario-Based Savings to **$41.49M**.

---

## 7. Setup & Execution

1. **Create and activate a Python 3.11–3.13 environment** (3.12 recommended), then install dependencies. Python 3.14 is not supported by the pinned `pandas`/`numpy`, and the committed model pickle requires the pinned `scikit-learn==1.7.2`:
   ```bash
   py -3.12 -m venv .venv            # macOS/Linux: python3.12 -m venv .venv
   .venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **(Optional) Re-download the Kaggle dataset and retrain models:**
   ```bash
   python fetch_data.py
   python model_training.py
   ```
3. **(Optional) Run the self-check** (data audit, SQL, model loading, headless app run):
   ```bash
   python test_core.py
   ```
4. **Launch the Streamlit application:**
   ```bash
   streamlit run app.py
   ```
5. Open [http://localhost:8501](http://localhost:8501) in your browser.
