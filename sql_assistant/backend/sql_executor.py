"""Read-only SQL execution against PostgreSQL with bounded row fetching."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal
from typing import Any

import psycopg

from sql_assistant.backend.config import get_database_url, sanitize_error_message
from sql_assistant.backend.sql_validator import validate_readonly_sql

MAX_RESULT_ROWS = 200


class SQLExecutionError(RuntimeError):
    """Raised when a validated read-only SQL query fails during database execution."""


@dataclass(frozen=True)
class QueryResult:
    """Bounded tabular result returned by read-only query execution."""

    sql: str
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool


def _serialize_value(value: Any) -> Any:
    """Convert PostgreSQL Python values into JSON-friendly primitives."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    return value


def execute_readonly_sql(
    sql: str,
    database_url: str | None = None,
    max_rows: int = MAX_RESULT_ROWS,
) -> QueryResult:
    """Validate and execute a single read-only query, fetching at most max_rows."""
    validated_sql = validate_readonly_sql(sql)
    conn_url = get_database_url(database_url)

    try:
        with psycopg.connect(conn_url) as conn:
            with conn.cursor() as cur:
                cur.execute(validated_sql)
                columns = [desc.name for desc in cur.description] if cur.description else []
                fetched = cur.fetchmany(max_rows + 1) if columns else []
    except psycopg.Error as exc:
        primary = exc.diag.message_primary or str(exc)
        raise SQLExecutionError(sanitize_error_message(primary, extra_secrets=(conn_url,))) from exc

    truncated = len(fetched) > max_rows
    bounded_rows = fetched[:max_rows]
    serialized_rows = [[_serialize_value(cell) for cell in row] for row in bounded_rows]

    return QueryResult(
        sql=validated_sql,
        columns=columns,
        rows=serialized_rows,
        row_count=len(serialized_rows),
        truncated=truncated,
    )
