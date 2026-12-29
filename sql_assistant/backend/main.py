"""FastAPI application for sql_assistant."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from sql_assistant.backend.config import sanitize_error_message
from sql_assistant.backend.sql_executor import SQLExecutionError
from sql_assistant.backend.sql_generator import LLMGenerationError, ask_question
from sql_assistant.backend.sql_validator import SQLValidationError

app = FastAPI(title="SQL Assistant API", version="0.1.0")


class AskRequest(BaseModel):
    """Request payload for natural-language SQL queries."""

    question: str = Field(..., min_length=1, description="Natural language question about the database.")
    use_full_schema: bool = Field(
        default=False,
        description="Send the full database schema instead of only retrieved relevant tables.",
    )


class AskResponse(BaseModel):
    """Response payload containing generated SQL and bounded tabular results."""

    question: str
    sql: str
    columns: list[str]
    rows: list[list[Any]]
    row_count: int
    truncated: bool
    tables_used: list[str]
    retried: bool


@app.get("/health")
def health() -> dict[str, str]:
    """Basic liveness check."""
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    """Translate a natural language question into validated read-only SQL and execute it."""
    try:
        result = ask_question(
            payload.question,
            use_full_schema=payload.use_full_schema,
        )
    except ValueError as exc:
        # Covers empty question and SQLValidationError (subclass of ValueError).
        raise HTTPException(status_code=400, detail=sanitize_error_message(str(exc))) from exc
    except SQLExecutionError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Database query failed: {sanitize_error_message(str(exc))}",
        ) from exc
    except LLMGenerationError as exc:
        raise HTTPException(status_code=502, detail=sanitize_error_message(str(exc))) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=sanitize_error_message(str(exc))) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected server error: {sanitize_error_message(type(exc).__name__)}",
        ) from exc

    return AskResponse(
        question=result.question,
        sql=result.sql,
        columns=result.columns,
        rows=result.rows,
        row_count=result.row_count,
        truncated=result.truncated,
        tables_used=result.tables_used,
        retried=result.retried,
    )
