"""Tests for AST SQL validation, bounded read-only execution, LLM retry, and FastAPI /ask."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from sql_assistant.backend.main import app
from sql_assistant.backend.sql_executor import SQLExecutionError, execute_readonly_sql
from sql_assistant.backend.sql_generator import LLMGenerationError, ask_question, strip_sql_fences
from sql_assistant.backend.sql_validator import SQLValidationError, validate_readonly_sql


class StubLLMClient:
    """Deterministic fake LLM returning queued SQL responses and recording prompts."""

    def __init__(self, responses: list[str] | Exception) -> None:
        self._responses = responses
        self.prompts: list[str] = []
        self._index = 0

    def generate_sql(self, prompt: str) -> str:
        self.prompts.append(prompt)
        if isinstance(self._responses, Exception):
            raise self._responses
        reply = self._responses[self._index]
        self._index += 1
        return reply


@pytest.mark.parametrize(
    "valid_sql",
    [
        "SELECT artist_id, name FROM artist ORDER BY artist_id LIMIT 5",
        "WITH top_albums AS (SELECT album_id, title FROM album LIMIT 10) SELECT * FROM top_albums",
        "SELECT name FROM artist UNION SELECT title FROM album",
        "WITH a AS (SELECT artist_id FROM artist) SELECT artist_id FROM a UNION ALL SELECT artist_id FROM album",
        "SELECT genre_id, COUNT(DISTINCT track_id), SUM(unit_price), ROUND(AVG(milliseconds), 2) FROM track GROUP BY genre_id",
        "SELECT LOWER(name), DATE_TRUNC('month', invoice_date), EXTRACT(YEAR FROM invoice_date), COALESCE(billing_state, 'N/A') FROM customer JOIN invoice USING (customer_id)",
        "SELECT track_id, ROW_NUMBER() OVER (ORDER BY milliseconds DESC) AS rn FROM track",
        "SELECT DATE_PART('year', invoice_date) FROM invoice;",
        "SELECT customer_id, country FROM customer WHERE country = 'Brazil' AND city = 'São Paulo'",
        "SELECT customer_id FROM customer WHERE (country = 'USA' OR country = 'Canada') AND NOT email LIKE '%test%'",
        "SELECT track_id, name FROM track WHERE genre_id IN (1, 2, 3) AND milliseconds BETWEEN 100000 AND 300000",
        "SELECT name, CASE WHEN unit_price > 1.0 THEN 'high' ELSE 'standard' END AS tier FROM track WHERE name LIKE '%Rock%'",
        "SELECT ar.name FROM artist ar WHERE EXISTS (SELECT 1 FROM album al WHERE al.artist_id = ar.artist_id AND al.title LIKE '%Live%')",
    ],
)
def test_validator_allows_safe_readonly_queries(valid_sql: str) -> None:
    assert validate_readonly_sql(valid_sql) == valid_sql.strip()


@pytest.mark.parametrize(
    "unsafe_sql",
    [
        "",
        "   ",
        "INSERT INTO genre (genre_id, name) VALUES (999, 'Test')",
        "UPDATE artist SET name = 'Hacked' WHERE artist_id = 1",
        "DELETE FROM artist WHERE artist_id = 1",
        "DROP TABLE artist",
        "ALTER TABLE artist ADD COLUMN extra TEXT",
        "CREATE TABLE evil (id INT)",
        "TRUNCATE TABLE artist",
        "SET statement_timeout = 0",
        "COPY artist TO STDOUT",
        "CALL some_proc()",
        "DO $$ BEGIN PERFORM 1; END $$",
        "SELECT 1; DROP TABLE artist",
        "SELECT 1; SELECT 2",
        "WITH del AS (DELETE FROM artist WHERE artist_id = 1 RETURNING *) SELECT * FROM del",
        "WITH ins AS (INSERT INTO genre VALUES (999, 'X') RETURNING *) SELECT * FROM ins",
        "WITH upd AS (UPDATE artist SET name = 'X' RETURNING *) SELECT * FROM upd",
        "SELECT * INTO new_artist FROM artist",
        "SELECT * INTO TEMP TABLE tmp_artist FROM artist",
        "SELECT * FROM artist FOR UPDATE",
        "SELECT * FROM artist FOR SHARE",
        "SELECT pg_sleep(5)",
        "SELECT * FROM artist WHERE artist_id = 1 AND pg_sleep(5) IS NULL",
        "SELECT * FROM artist WHERE artist_id = 1 OR pg_sleep(1) IS NOT NULL",
        "SELECT set_config('default_transaction_read_only', 'off', false)",
        "SELECT * FROM customer WHERE country = 'USA' AND set_config('statement_timeout', '0', false) = '0'",
        "SELECT * FROM customer WHERE country = 'USA' OR set_config('default_transaction_read_only', 'off', false) IS NOT NULL",
        "SELECT pg_catalog.set_config('statement_timeout', '0', false)",
        "SELECT pg_catalog.lower(name) FROM artist",
        "SELECT pg_read_file('/etc/passwd')",
        "SELECT unknown_custom_func(1)",
    ],
)
def test_validator_rejects_unsafe_or_disallowed_queries(unsafe_sql: str) -> None:
    with pytest.raises(SQLValidationError):
        validate_readonly_sql(unsafe_sql)


def test_strip_sql_fences() -> None:
    fenced = "```sql\nSELECT COUNT(*) FROM artist;\n```"
    assert strip_sql_fences(fenced) == "SELECT COUNT(*) FROM artist;"
    assert strip_sql_fences("SELECT 1") == "SELECT 1"


def test_execute_readonly_sql_bounded_and_truncation_flag() -> None:
    # Chinook track table has 3503 rows (> 200), so fetching unbounded must cut off at 200.
    res_truncated = execute_readonly_sql("SELECT track_id, name FROM track ORDER BY track_id")
    assert res_truncated.columns == ["track_id", "name"]
    assert res_truncated.row_count == 200
    assert len(res_truncated.rows) == 200
    assert res_truncated.truncated is True

    # Exactly 200 rows must NOT be marked truncated.
    res_exact_200 = execute_readonly_sql("SELECT track_id FROM track ORDER BY track_id LIMIT 200")
    assert res_exact_200.row_count == 200
    assert res_exact_200.truncated is False

    # Small query with Decimal serialization check.
    res_small = execute_readonly_sql("SELECT SUM(total) AS revenue FROM invoice")
    assert res_small.columns == ["revenue"]
    assert res_small.row_count == 1
    assert isinstance(res_small.rows[0][0], float)
    assert res_small.truncated is False


def test_ask_question_happy_path_and_full_schema_option() -> None:
    stub = StubLLMClient(["```sql\nSELECT COUNT(*) AS artist_count FROM artist\n```"])
    result = ask_question("How many artists are there?", llm_client=stub)

    assert result.sql == "SELECT COUNT(*) AS artist_count FROM artist"
    assert result.columns == ["artist_count"]
    assert result.rows == [[275]]
    assert result.row_count == 1
    assert result.truncated is False
    assert result.retried is False
    assert result.tables_used == ["artist"]
    assert len(stub.prompts) == 1
    assert "invoice(" not in stub.prompts[0]

    full_stub = StubLLMClient(["SELECT COUNT(*) AS artist_count FROM artist"])
    full_result = ask_question(
        "How many artists are there?",
        use_full_schema=True,
        llm_client=full_stub,
    )
    assert len(full_result.tables_used) == 11
    assert "invoice(" in full_stub.prompts[0]
    assert "track(" in full_stub.prompts[0]


def test_ask_question_retries_once_on_database_error() -> None:
    stub = StubLLMClient(
        [
            "SELECT nonexistent_col FROM artist",
            "SELECT COUNT(*) AS total_artists FROM artist",
        ]
    )
    result = ask_question("How many artists?", llm_client=stub)
    assert result.retried is True
    assert result.sql == "SELECT COUNT(*) AS total_artists FROM artist"
    assert result.rows == [[275]]
    assert len(stub.prompts) == 2
    assert "PostgreSQL error:" in stub.prompts[1]


def test_ask_question_stops_after_single_retry_on_repeated_db_error() -> None:
    stub = StubLLMClient(
        [
            "SELECT bad_col_1 FROM artist",
            "SELECT bad_col_2 FROM artist",
            "SELECT COUNT(*) FROM artist",
        ]
    )
    with pytest.raises(SQLExecutionError):
        ask_question("How many artists?", llm_client=stub)
    assert len(stub.prompts) == 2


def test_ask_question_never_retries_on_unsafe_sql() -> None:
    for unsafe_reply in (
        "DELETE FROM artist WHERE artist_id = 1",
        "SELECT pg_sleep(5)",
        "WITH d AS (DELETE FROM artist RETURNING *) SELECT * FROM d",
    ):
        stub = StubLLMClient([unsafe_reply, "SELECT COUNT(*) FROM artist"])
        with pytest.raises(SQLValidationError):
            ask_question("Delete an artist", llm_client=stub)
        assert len(stub.prompts) == 1


def test_ask_question_validates_retried_sql_before_execution() -> None:
    stub = StubLLMClient(
        [
            "SELECT bad_col FROM artist",
            "SELECT set_config('default_transaction_read_only', 'off', false)",
        ]
    )
    with pytest.raises(SQLValidationError):
        ask_question("How many artists?", llm_client=stub)
    assert len(stub.prompts) == 2


def test_fastapi_ask_endpoint_success_and_validation_error(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(app)

    stub = StubLLMClient(["SELECT artist_id, name FROM artist ORDER BY artist_id LIMIT 2"])
    monkeypatch.setattr("sql_assistant.backend.sql_generator.GeminiSQLClient", lambda: stub)

    resp = client.post("/ask", json={"question": "Show 2 artists", "use_full_schema": False})
    assert resp.status_code == 200
    body = resp.json()
    assert body["sql"] == "SELECT artist_id, name FROM artist ORDER BY artist_id LIMIT 2"
    assert body["columns"] == ["artist_id", "name"]
    assert len(body["rows"]) == 2
    assert body["truncated"] is False

    unsafe_stub = StubLLMClient(["SELECT pg_sleep(3)"])
    monkeypatch.setattr("sql_assistant.backend.sql_generator.GeminiSQLClient", lambda: unsafe_stub)
    unsafe_resp = client.post("/ask", json={"question": "Sleep for 3 seconds"})
    assert unsafe_resp.status_code == 400
    assert "allowlist" in unsafe_resp.json()["detail"].lower()


def test_fastapi_ask_endpoint_redacts_secrets_in_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_API_KEY", "SUPER_SECRET_KEY_12345")
    client = TestClient(app)

    failing_stub = StubLLMClient(
        LLMGenerationError(
            "Upstream failure with key SUPER_SECRET_KEY_12345 and url postgresql://user:db_pw_999@127.0.0.1:5432/chinook"
        )
    )
    monkeypatch.setattr("sql_assistant.backend.sql_generator.GeminiSQLClient", lambda: failing_stub)

    resp = client.post("/ask", json={"question": "How many artists?"})
    assert resp.status_code == 502
    detail = resp.json()["detail"]
    assert "SUPER_SECRET_KEY_12345" not in detail
    assert "db_pw_999" not in detail
    assert "[REDACTED]" in detail
