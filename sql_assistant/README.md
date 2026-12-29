# SQL Assistant

Natural-language-to-SQL assistant for the Chinook sample database using Python, FastAPI, Streamlit, PostgreSQL 16, `sqlglot`, and Google AI Studio (`google-genai`).

## What It Does

- Accepts natural-language questions from a Streamlit UI or `POST /ask`.
- Introspects the PostgreSQL `public` schema via `pg_catalog` using a read-only database user (`DATABASE_URL`).
- Selects relevant tables and foreign-key join paths via deterministic keyword/synonym matching (or uses the full 11-table schema when requested).
- Generates a PostgreSQL `SELECT` query with Gemini, validates the parsed AST with `sqlglot`, executes it read-only with a 200-row cap, and displays the SQL, results table, truncation notice, and an optional bar/line chart.

## Architecture

```text
Streamlit UI (sql_assistant/frontend/app.py)
   │  POST /ask {question, use_full_schema}
   ▼
FastAPI Backend (sql_assistant/backend/main.py)
   ├─► Schema Retrieval (sql_assistant/backend/schema.py)
   │     └─ Queries pg_catalog (tables, columns, types, PKs, FKs via unnest WITH ORDINALITY)
   │        and connects seed tables via deterministic BFS over the FK graph
   ├─► SQL Generation & Retry (sql_assistant/backend/sql_generator.py)
   │     └─ Calls Gemini (google-genai) with compact schema text; retries once on DB error only
   ├─► AST Validator (sql_assistant/backend/sql_validator.py)
   │     └─ Parses PostgreSQL SQL with sqlglot; enforces single read-only query & function allowlist
   └─► Read-Only Executor (sql_assistant/backend/sql_executor.py)
         └─ Runs validated SQL via DATABASE_URL (chinook_readonly) with fetchmany(200 + 1)
```

Key supporting files:
- [`sql_assistant/docker-compose.yml`](docker-compose.yml) — PostgreSQL 16 (`postgres:16-alpine`) bound to `127.0.0.1:${POSTGRES_PORT:-5432}`.
- [`sql_assistant/db/Chinook_PostgreSql.sql`](db/Chinook_PostgreSql.sql) — bundled Chinook schema/data (11 tables) with `DROP DATABASE`, `CREATE DATABASE`, and `\c chinook;` commented out so `psycopg` loads into `POSTGRES_DB`.
- [`sql_assistant/scripts/load_chinook.py`](scripts/load_chinook.py) — loads Chinook and provisions the `chinook_readonly` role.
- [`sql_assistant/backend/config.py`](backend/config.py) — `.env` resolution and secret redaction (`sanitize_error_message`).
- [`sql_assistant/eval/`](eval/) — 30-question benchmark (`questions.json`), resumable runner (`run_eval.py`), and saved results (`results.json`).

## Setup and Run Commands

Run commands from the workspace root (`sql assistant/`):

1. **Create `.venv` and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r sql_assistant\requirements.txt
   ```

2. **Configure environment variables:**
   Copy `sql_assistant/.env.example` to `sql_assistant/.env` and set your passwords, `LLM_API_KEY`, and `LLM_MODEL` (for example `gemini-3.5-flash-lite`). Keep `DATABASE_URL` pointing to the read-only user (`READONLY_DB_USER`).

3. **Start PostgreSQL 16 and load Chinook:**
   ```powershell
   docker compose -f sql_assistant\docker-compose.yml up -d --wait
   .\.venv\Scripts\python.exe sql_assistant\scripts\load_chinook.py
   ```
   (Use `--reset` on `load_chinook.py` to drop and reload the Chinook tables.)

4. **Run the FastAPI backend (Terminal 1):**
   ```powershell
   .\.venv\Scripts\uvicorn.exe sql_assistant.backend.main:app --host 127.0.0.1 --port 8000
   ```

5. **Run the Streamlit frontend (Terminal 2):**
   ```powershell
   .\.venv\Scripts\streamlit.exe run sql_assistant\frontend\app.py
   ```

6. **Run tests and evaluation:**
   ```powershell
   # Unit & mocked pipeline tests (skip live Gemini by default)
   .\.venv\Scripts\pytest.exe sql_assistant\tests\test_schema.py sql_assistant\tests\test_sql_pipeline.py sql_assistant\tests\test_frontend.py sql_assistant\tests\test_eval.py -v

   # Held-out schema retrieval check
   .\.venv\Scripts\pytest.exe sql_assistant\tests\test_heldout.py -v

   # Opt-in live Gemini smoke test
   $env:RUN_LIVE_GEMINI_TESTS = "1"
   .\.venv\Scripts\pytest.exe sql_assistant\tests\test_live_gemini.py -v
   Remove-Item Env:RUN_LIVE_GEMINI_TESTS

   # 30-question accuracy evaluation (retrieved vs full schema, 5s delay, saves progress to results.json)
   .\.venv\Scripts\python.exe sql_assistant\eval\run_eval.py --fresh --delay 5
   ```

## Safety Measures

- **Database isolation & grant-enforced read-only access:**
  - PostgreSQL binds only to `127.0.0.1` in `docker-compose.yml`.
  - Application code connects exclusively via `DATABASE_URL` as `chinook_readonly` (`NOSUPERUSER NOCREATEDB NOCREATEROLE`).
  - `REVOKE ALL` and `REVOKE TEMPORARY` on the database from `PUBLIC`, `REVOKE CREATE ON SCHEMA public FROM PUBLIC`, `GRANT CONNECT` on the database, `GRANT USAGE` on `public`, and `GRANT SELECT` on tables (current and default privileges; sequence grants are skipped). Read-only behavior does not rely on `default_transaction_read_only`, so `SET default_transaction_read_only = off` cannot bypass it.
  - `statement_timeout` is set to `5s` on `chinook_readonly`.
- **AST-based SQL validation (`sqlglot` Postgres dialect):**
  - Permits exactly one statement whose root is `Select`, `Union`, `Intersect`, `Except`, or `Subquery`.
  - Rejects mutating or administrative AST nodes anywhere in the tree (including `INSERT`/`UPDATE`/`DELETE` inside CTEs), `SELECT INTO`, row locking (`FOR UPDATE`/`FOR SHARE`), and schema-qualified function calls.
  - Enforces an explicit allowlist of safe SQL functions (`ALLOWED_FUNC_TYPES` and `ALLOWED_ANONYMOUS_FUNCTIONS`), excluding logical/predicate operators (`Connector`, `Predicate`) so `AND`/`OR`/`EXISTS` work while `pg_sleep`, `set_config`, `pg_read_file`, and unknown functions are rejected.
- **Bounded execution & safe error handling:**
  - `execute_readonly_sql` re-validates SQL, fetches at most `200` rows (`fetchmany(201)`), and flags `truncated=True` when additional rows exist.
  - `ask_question` retries at most once on a `SQLExecutionError` (re-validating the retried SQL), and never retries when `SQLValidationError` is raised.
  - `sanitize_error_message` redacts `LLM_API_KEY`, `DATABASE_URL`, database passwords, and credential substrings from error messages returned by `/ask`.

## Evaluation Results

Evaluated against the 30 Chinook benchmark queries in `sql_assistant/eval/questions.json` (`10 easy`, `10 medium`, `10 multi_join`) using model **`gemini-3.5-flash-lite`** (`sql_assistant/eval/results.json`), comparing cell values (ignoring column names, and ignoring row order unless `ordered=true`):

| Schema Mode | Passed | Accuracy | Easy | Medium | Multi-Join |
| --- | --- | --- | --- | --- | --- |
| `retrieved` | 28 / 30 | **93.3%** | 10 / 10 | 8 / 10 | 10 / 10 |
| `full` | 29 / 30 | **96.7%** | 10 / 10 | 9 / 10 | 10 / 10 |

- **Head-to-head (`results.json`):** `both_passed=28`, `retrieved_only=0`, `full_only=1`, `both_failed=1`, `retried=0` in both modes.
- **Recorded failures:**
  - **`q16` (`medium`, failed in both `retrieved` and `full`):** *"How many customers does each support rep assist? Return employee first_name, last_name, and customer count."* Both modes generated a `LEFT JOIN customer` across all 8 `employee` rows (returning 8 rows including employees with `0` customers such as `Michael Mitchell` and `Nancy Edwards`), whereas the reference query uses an `INNER JOIN` and returns only the 3 support reps (`Margaret Park`, `Jane Peacock`, `Steve Johnson`).
  - **`q19` (`medium`, failed in `retrieved` only):** *"List all album titles by the artist 'AC/DC'."* Failed with a transient API error (`LLM generation failed: 503 UNAVAILABLE` — model experiencing high demand); `full` mode passed (`2` rows).

## Limitations

- **Keyword/synonym table retrieval cannot infer tables from row values:** In the untuned 5-question held-out set (`sql_assistant/tests/test_heldout.py`), 4/5 passed and `"Which playlists include Jazz music?"` failed because `"Jazz"` is a value in `genre.name` rather than a table/column keyword or synonym, so `select_relevant_tables` returned `['playlist', 'playlist_track', 'track']` without `'genre'`. Users can check **"Send full database schema"** (`use_full_schema=True`) as a fallback.
- **Single-turn & bounded results:** `POST /ask` handles standalone questions (no multi-turn conversation memory), truncates output at `200` rows, and cancels queries exceeding `5s`.
- **Chart heuristic:** `choose_chart` only plots a line chart (time column + 1–3 non-ID numeric columns, 2–200 rows) or bar chart (1 unique categorical column + 1–3 non-ID numeric columns, 2–50 rows); other shapes render as a table only.
- **Domain synonyms:** `TABLE_SYNONYMS` in `sql_assistant/backend/schema.py` is tailored to the Chinook schema; connecting a different database relies on table/column names or `use_full_schema=True`.
