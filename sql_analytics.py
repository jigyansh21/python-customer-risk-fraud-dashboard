"""In-memory SQLite analytics layer for Credit Risk Decision Analytics.

Loads the active loan-application DataFrame into an in-memory SQLite database
and executes named analytical SQL queries defined in sql/analytics_queries.sql.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Dict

import pandas as pd

SQL_PATH = Path(__file__).resolve().parent / "sql" / "analytics_queries.sql"


def load_sql_queries(sql_path: Path = SQL_PATH) -> Dict[str, str]:
    """Parse named SQL statements marked with `-- name: <query_key>`."""
    if not sql_path.exists():
        raise FileNotFoundError(f"SQL file not found at {sql_path}")

    queries: Dict[str, str] = {}
    current_name: str | None = None
    buffer: list[str] = []

    for line in sql_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("-- name:"):
            if current_name and buffer:
                queries[current_name] = "\n".join(buffer).strip()
            current_name = stripped.split(":", 1)[1].strip()
            buffer = []
        elif current_name is not None:
            buffer.append(line)

    if current_name and buffer:
        queries[current_name] = "\n".join(buffer).strip()

    return queries


def run_analytics_queries(
    df: pd.DataFrame, sql_path: Path = SQL_PATH
) -> Dict[str, Dict[str, object]]:
    """Load DataFrame into in-memory SQLite (`loans`) and run all analytics queries."""
    queries = load_sql_queries(sql_path)
    results: Dict[str, Dict[str, object]] = {}

    sql_df = df.copy()
    if "loan_id" not in sql_df.columns:
        sql_df.insert(0, "loan_id", range(100_001, 100_001 + len(sql_df)))

    with sqlite3.connect(":memory:") as conn:
        sql_df.to_sql("loans", conn, if_exists="replace", index=False)
        for name, sql in queries.items():
            result_df = pd.read_sql_query(sql, conn)
            results[name] = {
                "sql": sql,
                "data": result_df,
            }

    return results
