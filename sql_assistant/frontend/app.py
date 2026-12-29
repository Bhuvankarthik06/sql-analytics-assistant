"""Streamlit frontend for sql_assistant."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

import pandas as pd
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
_TIME_COL_HINTS = ("date", "time", "month", "year", "day", "quarter", "week")


def call_ask_api(
    question: str,
    use_full_schema: bool = False,
    api_base_url: str = API_BASE_URL,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Send a question to POST /ask and return the parsed JSON response."""
    payload = json.dumps(
        {"question": question, "use_full_schema": use_full_schema}
    ).encode("utf-8")
    req = urllib.request.Request(
        url=f"{api_base_url.rstrip('/')}/ask",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw_body = exc.read().decode("utf-8", errors="replace")
        try:
            detail = json.loads(raw_body).get("detail") or raw_body
        except json.JSONDecodeError:
            detail = raw_body or exc.reason
        raise RuntimeError(f"API error ({exc.code}): {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach API at {api_base_url}: {exc.reason}") from exc


def _is_id_column(col_name: str) -> bool:
    lowered = col_name.lower()
    return lowered == "id" or lowered.endswith("_id")


def _looks_like_datetime(series: pd.Series, col_name: str) -> bool:
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    lowered = col_name.lower()
    if any(hint in lowered for hint in _TIME_COL_HINTS):
        if pd.api.types.is_numeric_dtype(series):
            return lowered in {"year", "month"}
        parsed = pd.to_datetime(series.dropna(), format="mixed", errors="coerce")
        return bool(len(parsed) > 0 and parsed.notna().all())
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        non_null = series.dropna()
        if non_null.empty:
            return False
        sample = non_null.astype(str).str.strip()
        # Require ISO-like date/timestamp strings so plain names/numbers aren't coerced.
        if not sample.str.match(r"^\d{4}-\d{2}(?:-\d{2})?(?:[T ]\d{2}:\d{2}.*)?$").all():
            return False
        return pd.to_datetime(sample, format="mixed", errors="coerce").notna().all()
    return False


def choose_chart(df: pd.DataFrame) -> tuple[str, str, list[str]] | None:
    """Return ('line' | 'bar', x_col, y_cols) when columns suit a chart, else None."""
    if len(df) < 2 or len(df.columns) < 2:
        return None

    numeric_cols = [
        col
        for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col])
        and not pd.api.types.is_bool_dtype(df[col])
        and not _is_id_column(col)
    ]
    if not numeric_cols:
        return None

    # Prefer line chart when a date/time dimension column is present.
    for col in df.columns:
        if _looks_like_datetime(df[col], col):
            y_cols = [c for c in numeric_cols if c != col][:3]
            if y_cols and len(df) <= 200:
                return ("line", col, y_cols)

    # Otherwise use a bar chart for a single categorical dimension and 1-3 metrics.
    cat_cols = [
        col
        for col in df.columns
        if not pd.api.types.is_numeric_dtype(df[col]) and not _is_id_column(col)
    ]
    if len(cat_cols) == 1 and 1 <= len(numeric_cols) <= 3 and len(df) <= 50:
        x_col = cat_cols[0]
        if df[x_col].nunique(dropna=True) == len(df):
            return ("bar", x_col, numeric_cols)

    return None


def main() -> None:
    st.set_page_config(page_title="SQL Assistant", layout="wide")
    st.title("SQL Assistant")
    st.caption("Ask a natural-language question about the Chinook database.")

    with st.form("ask_form"):
        question = st.text_input(
            "Question",
            placeholder="e.g., Top 10 genres by revenue",
        )
        use_full_schema = st.checkbox("Send full database schema", value=False)
        submitted = st.form_submit_button("Ask")

    if not submitted:
        return

    if not question.strip():
        st.warning("Please enter a question.")
        return

    with st.spinner("Generating and running SQL..."):
        try:
            data = call_ask_api(question.strip(), use_full_schema=use_full_schema)
        except RuntimeError as exc:
            st.error(str(exc))
            return

    st.subheader("Generated SQL")
    st.code(data.get("sql", ""), language="sql")

    if data.get("truncated"):
        st.warning(
            f"Results were truncated to {data.get('row_count', 200)} rows."
        )

    columns = data.get("columns", [])
    rows = data.get("rows", [])
    df = pd.DataFrame(rows, columns=columns)

    st.subheader("Results")
    if df.empty:
        st.info("Query returned 0 rows.")
        return

    st.dataframe(df, width="stretch", hide_index=True)

    chart_spec = choose_chart(df)
    if chart_spec is not None:
        chart_type, x_col, y_cols = chart_spec
        chart_df = df.set_index(x_col)[y_cols]
        st.subheader("Chart")
        if chart_type == "line":
            st.line_chart(chart_df)
        else:
            st.bar_chart(chart_df)


if __name__ == "__main__":
    main()
