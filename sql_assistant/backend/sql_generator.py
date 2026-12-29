"""Gemini-powered SQL generation and single-retry ask pipeline."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

from google import genai
from google.genai import types

from sql_assistant.backend.config import get_llm_settings, sanitize_error_message
from sql_assistant.backend.schema import DatabaseSchema, format_schema, load_schema, select_relevant_tables
from sql_assistant.backend.sql_executor import MAX_RESULT_ROWS, QueryResult, SQLExecutionError, execute_readonly_sql
from sql_assistant.backend.sql_validator import validate_readonly_sql

_FENCE_RE = re.compile(r"^```(?:sql)?\s*(.*?)\s*```$", re.IGNORECASE | re.DOTALL)

SYSTEM_PROMPT = """You are a PostgreSQL data analyst assistant.
Given a database schema and a natural language question, output ONLY a single valid PostgreSQL read-only SELECT query (CTEs and UNION are allowed).
Rules:
- Use only tables and columns present in the provided schema.
- Never write INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, TRUNCATE, SELECT INTO, or FOR UPDATE/SHARE.
- Never call administrative or sleep functions such as pg_sleep or set_config.
- Do not include explanations, comments, or markdown formatting; return raw SQL only."""


class LLMGenerationError(RuntimeError):
    """Raised when the LLM call fails or returns unusable output."""


class SQLGeneratorClient(Protocol):
    """Minimal protocol for generating SQL text from prompts (easy to mock in tests)."""

    def generate_sql(self, prompt: str) -> str:
        """Return generated SQL for the given prompt."""


@dataclass(frozen=True)
class AskResult:
    """Complete result from answering a natural language SQL question."""

    question: str
    sql: str
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool
    tables_used: list[str]
    retried: bool


class GeminiSQLClient:
    """Google AI Studio (Gemini) SQL generator using google-genai."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        resolved_key, resolved_model = get_llm_settings(api_key=api_key, model=model)
        self._api_key = resolved_key
        self._model = resolved_model
        self._client = genai.Client(api_key=resolved_key)

    def generate_sql(self, prompt: str) -> str:
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0,
                ),
            )
        except Exception as exc:
            raise LLMGenerationError(
                f"LLM generation failed: {sanitize_error_message(str(exc), extra_secrets=(self._api_key,))}"
            ) from exc

        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise LLMGenerationError("LLM returned an empty SQL response.")
        return text


def strip_sql_fences(raw_text: str) -> str:
    """Remove surrounding markdown SQL code fences if present."""
    cleaned = (raw_text or "").strip()
    match = _FENCE_RE.match(cleaned)
    if match:
        return match.group(1).strip()
    return cleaned


def _build_prompt(question: str, schema_text: str) -> str:
    return (
        f"Schema:\n{schema_text}\n\n"
        f"Question: {question}\n\n"
        "SQL:"
    )


def _build_retry_prompt(
    question: str,
    schema_text: str,
    failed_sql: str,
    db_error: str,
) -> str:
    return (
        f"Schema:\n{schema_text}\n\n"
        f"Question: {question}\n\n"
        f"Previous SQL:\n{failed_sql}\n\n"
        f"PostgreSQL error:\n{db_error}\n\n"
        "Fix the SQL query using only the schema above. Return only raw SQL:"
    )


def ask_question(
    question: str,
    *,
    use_full_schema: bool = False,
    schema: DatabaseSchema | None = None,
    database_url: str | None = None,
    llm_client: SQLGeneratorClient | None = None,
    max_rows: int = MAX_RESULT_ROWS,
) -> AskResult:
    """Generate, validate, and execute SQL for a natural language question.

    Retries at most once if PostgreSQL raises a database execution error.
    Never retries when SQL fails AST safety validation.
    """
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise ValueError("Question must not be empty.")

    resolved_schema = schema if schema is not None else load_schema(database_url=database_url)
    if use_full_schema:
        tables_used = sorted(resolved_schema.tables)
    else:
        tables_used = select_relevant_tables(cleaned_question, resolved_schema)
    schema_text = format_schema(resolved_schema, tables_used)

    client = llm_client if llm_client is not None else GeminiSQLClient()

    candidate_sql = strip_sql_fences(client.generate_sql(_build_prompt(cleaned_question, schema_text)))
    # Validation failure raises SQLValidationError immediately with NO retry.
    validated_sql = validate_readonly_sql(candidate_sql)

    retried = False
    try:
        query_result: QueryResult = execute_readonly_sql(
            validated_sql,
            database_url=database_url,
            max_rows=max_rows,
        )
    except SQLExecutionError as db_exc:
        retried = True
        retry_prompt = _build_retry_prompt(
            cleaned_question,
            schema_text,
            validated_sql,
            str(db_exc),
        )
        retry_sql = strip_sql_fences(client.generate_sql(retry_prompt))
        # Retried SQL must pass the exact same AST validation before execution.
        validated_retry_sql = validate_readonly_sql(retry_sql)
        query_result = execute_readonly_sql(
            validated_retry_sql,
            database_url=database_url,
            max_rows=max_rows,
        )

    return AskResult(
        question=cleaned_question,
        sql=query_result.sql,
        columns=query_result.columns,
        rows=query_result.rows,
        row_count=query_result.row_count,
        truncated=query_result.truncated,
        tables_used=tables_used,
        retried=retried,
    )
