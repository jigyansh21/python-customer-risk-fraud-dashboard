-- =============================================================================
-- Credit Risk Decision Analytics - SQLite Analytical Queries
-- Table: loans (Kaggle laotse/credit-risk-dataset schema)
-- =============================================================================

-- name: cohort_analysis
-- 1. Income & Home Ownership Risk Cohort Analysis (CTEs + Aggregations)
WITH income_cohorts AS (
    SELECT
        person_home_ownership,
        loan_amnt,
        loan_int_rate,
        loan_status,
        cb_person_default_on_file,
        CASE
            WHEN person_income < 35000 THEN '<35k'
            WHEN person_income <= 75000 THEN '35k-75k'
            ELSE '>75k'
        END AS income_bracket,
        CASE
            WHEN person_income < 35000 THEN 1
            WHEN person_income <= 75000 THEN 2
            ELSE 3
        END AS bracket_order
    FROM loans
)
SELECT
    income_bracket,
    person_home_ownership,
    COUNT(*) AS total_loans,
    ROUND(AVG(loan_int_rate), 2) AS avg_interest_rate,
    ROUND(SUM(loan_amnt) / 1000000.0, 2) AS total_exposure_millions,
    ROUND(
        SUM(CASE WHEN cb_person_default_on_file = 'Y' THEN 1 ELSE 0 END) * 100.0 / NULLIF(COUNT(*), 0),
        2
    ) AS historical_default_on_file_pct,
    ROUND(SUM(loan_status) * 100.0 / NULLIF(COUNT(*), 0), 2) AS default_rate_pct
FROM income_cohorts
GROUP BY income_bracket, bracket_order, person_home_ownership
ORDER BY person_home_ownership ASC, bracket_order ASC;

-- name: grade_progression
-- 2. Loan Grade Risk Progression (Window Functions - LAG)
WITH grade_metrics AS (
    SELECT
        loan_grade,
        COUNT(*) AS total_loans,
        ROUND(SUM(loan_amnt) / 1000000.0, 2) AS total_exposure_millions,
        SUM(loan_status) AS default_count,
        ROUND(SUM(loan_status) * 100.0 / NULLIF(COUNT(*), 0), 2) AS default_rate_pct,
        ROUND(AVG(loan_int_rate), 2) AS avg_interest_rate,
        ROUND(
            SUM(CASE WHEN loan_status = 1 THEN loan_amnt ELSE 0 END) / 1000000.0,
            2
        ) AS default_exposure_millions
    FROM loans
    GROUP BY loan_grade
),
grade_with_lag AS (
    SELECT
        loan_grade,
        total_loans,
        total_exposure_millions,
        default_count,
        default_rate_pct,
        avg_interest_rate,
        default_exposure_millions,
        LAG(default_rate_pct) OVER (ORDER BY loan_grade) AS prev_grade_default_rate_pct
    FROM grade_metrics
)
SELECT
    loan_grade,
    total_loans,
    total_exposure_millions,
    default_count,
    default_rate_pct,
    avg_interest_rate,
    default_exposure_millions,
    ROUND(default_rate_pct - prev_grade_default_rate_pct, 2) AS grade_step_default_rate_pp
FROM grade_with_lag
ORDER BY loan_grade ASC;

-- name: top_default_loans
-- 3. Top 15 Highest-Exposure Defaulted Loans by Intent (Window Functions - DENSE_RANK)
WITH ranked_defaults AS (
    SELECT
        loan_id,
        loan_intent,
        loan_grade,
        person_home_ownership,
        ROUND(person_income, 0) AS person_income,
        loan_amnt,
        ROUND(loan_int_rate, 2) AS loan_int_rate,
        ROUND(loan_percent_income * 100.0, 1) AS loan_to_income_pct,
        cb_person_default_on_file,
        DENSE_RANK() OVER (
            PARTITION BY loan_intent
            ORDER BY loan_amnt DESC, loan_int_rate DESC
        ) AS intent_exposure_rank
    FROM loans
    WHERE loan_status = 1
)
SELECT
    loan_id,
    loan_intent,
    loan_grade,
    person_home_ownership,
    person_income,
    loan_amnt,
    loan_int_rate,
    loan_to_income_pct,
    cb_person_default_on_file,
    intent_exposure_rank
FROM ranked_defaults
ORDER BY intent_exposure_rank ASC, loan_amnt DESC
LIMIT 15;

-- name: intent_breakdown
-- 4. Loan Intent & Affordability Risk Breakdown
SELECT
    loan_intent,
    COUNT(*) AS total_loans,
    SUM(loan_status) AS default_cases,
    ROUND(SUM(loan_status) * 100.0 / NULLIF(COUNT(*), 0), 2) AS default_rate_pct,
    ROUND(AVG(loan_amnt), 0) AS avg_loan_amnt,
    ROUND(AVG(loan_int_rate), 2) AS avg_interest_rate,
    ROUND(AVG(loan_percent_income) * 100.0, 2) AS avg_loan_to_income_pct,
    ROUND(SUM(loan_amnt) / 1000000.0, 2) AS total_exposure_millions
FROM loans
GROUP BY loan_intent
ORDER BY default_rate_pct DESC;

-- name: intent_exposure_summary
-- 5. Default Rate & Exposure Concentration by Loan Intent (CTE + Window Share)
WITH intent_exposure AS (
    SELECT
        loan_intent,
        COUNT(*) AS n_loans,
        SUM(loan_status) AS default_cases,
        ROUND(SUM(loan_status) * 100.0 / NULLIF(COUNT(*), 0), 2) AS default_rate_pct,
        ROUND(SUM(loan_amnt) / 1000000.0, 2) AS total_exposure_millions,
        ROUND(
            SUM(CASE WHEN loan_status = 1 THEN loan_amnt ELSE 0 END) / 1000000.0,
            2
        ) AS default_exposure_millions,
        ROUND(AVG(CASE WHEN loan_status = 1 THEN loan_amnt END), 0) AS avg_default_loan_amnt,
        SUM(CASE WHEN loan_status = 1 THEN loan_amnt ELSE 0 END) AS default_exposure_raw
    FROM loans
    GROUP BY loan_intent
)
SELECT
    loan_intent,
    n_loans,
    default_cases,
    default_rate_pct,
    total_exposure_millions,
    default_exposure_millions,
    ROUND(
        default_exposure_raw * 100.0 / NULLIF(SUM(default_exposure_raw) OVER (), 0),
        2
    ) AS default_exposure_share_pct,
    avg_default_loan_amnt
FROM intent_exposure
ORDER BY default_exposure_millions DESC;

-- name: income_bracket_analysis
-- 6. Income Bracket Default Analysis (Sample Count n & Default Exposure)
WITH income_tiers AS (
    SELECT
        loan_amnt,
        loan_int_rate,
        loan_percent_income,
        loan_status,
        CASE
            WHEN person_income < 35000 THEN '<35k'
            WHEN person_income <= 75000 THEN '35k-75k'
            WHEN person_income <= 125000 THEN '75k-125k'
            ELSE '>125k'
        END AS income_bracket,
        CASE
            WHEN person_income < 35000 THEN 1
            WHEN person_income <= 75000 THEN 2
            WHEN person_income <= 125000 THEN 3
            ELSE 4
        END AS bracket_order
    FROM loans
)
SELECT
    income_bracket,
    COUNT(*) AS n_loans,
    SUM(loan_status) AS default_cases,
    ROUND(SUM(loan_status) * 100.0 / NULLIF(COUNT(*), 0), 2) AS default_rate_pct,
    ROUND(AVG(loan_int_rate), 2) AS avg_interest_rate,
    ROUND(AVG(loan_percent_income) * 100.0, 2) AS avg_dti_pct,
    ROUND(SUM(loan_amnt) / 1000000.0, 2) AS total_exposure_millions,
    ROUND(
        SUM(CASE WHEN loan_status = 1 THEN loan_amnt ELSE 0 END) / 1000000.0,
        2
    ) AS default_exposure_millions
FROM income_tiers
GROUP BY income_bracket, bracket_order
ORDER BY bracket_order ASC;

-- name: grade_default_contribution
-- 7. Default Contribution % by Loan Grade (Window SUM Share)
WITH grade_summary AS (
    SELECT
        loan_grade,
        COUNT(*) AS n_loans,
        SUM(loan_status) AS default_cases,
        ROUND(SUM(loan_status) * 100.0 / NULLIF(COUNT(*), 0), 2) AS default_rate_pct,
        ROUND(
            SUM(CASE WHEN loan_status = 1 THEN loan_amnt ELSE 0 END) / 1000000.0,
            2
        ) AS default_exposure_millions,
        SUM(CASE WHEN loan_status = 1 THEN loan_amnt ELSE 0 END) AS default_exposure_raw
    FROM loans
    GROUP BY loan_grade
)
SELECT
    loan_grade,
    n_loans,
    default_cases,
    default_rate_pct,
    ROUND(
        default_cases * 100.0 / NULLIF(SUM(default_cases) OVER (), 0),
        2
    ) AS share_of_total_defaults_pct,
    default_exposure_millions,
    ROUND(
        default_exposure_raw * 100.0 / NULLIF(SUM(default_exposure_raw) OVER (), 0),
        2
    ) AS share_of_default_principal_pct
FROM grade_summary
ORDER BY loan_grade ASC;

-- name: top_high_exposure_categories
-- 8. Top 10 High-Exposure Loan Categories (Intent x Grade Ordered by Defaulted Principal)
WITH category_metrics AS (
    SELECT
        loan_intent || ' · Grade ' || loan_grade AS loan_category,
        loan_intent,
        loan_grade,
        COUNT(*) AS n_loans,
        SUM(loan_status) AS default_cases,
        ROUND(SUM(loan_status) * 100.0 / NULLIF(COUNT(*), 0), 2) AS default_rate_pct,
        ROUND(SUM(loan_amnt) / 1000000.0, 2) AS total_exposure_millions,
        ROUND(
            SUM(CASE WHEN loan_status = 1 THEN loan_amnt ELSE 0 END) / 1000000.0,
            2
        ) AS default_exposure_millions
    FROM loans
    GROUP BY loan_intent, loan_grade
)
SELECT
    DENSE_RANK() OVER (ORDER BY default_exposure_millions DESC, default_rate_pct DESC) AS exposure_rank,
    loan_category,
    loan_intent,
    loan_grade,
    n_loans,
    default_cases,
    default_rate_pct,
    total_exposure_millions,
    default_exposure_millions
FROM category_metrics
ORDER BY default_exposure_millions DESC, default_rate_pct DESC
LIMIT 10;
