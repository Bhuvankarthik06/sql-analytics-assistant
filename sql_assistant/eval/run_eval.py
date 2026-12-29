"""Accuracy evaluation runner comparing retrieved vs full schema via ask_question."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sql_assistant.backend.config import get_database_url, sanitize_error_message
from sql_assistant.backend.schema import DatabaseSchema, load_schema
from sql_assistant.backend.sql_generator import (
    GeminiSQLClient,
    LLMGenerationError,
    SQLGeneratorClient,
    ask_question,
)

DEFAULT_QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"
DEFAULT_RESULTS_PATH = Path(__file__).resolve().parent / "results.json"
MODES: tuple[tuple[str, bool], ...] = (("retrieved", False), ("full", True))
RATE_LIMIT_MARKERS = ("429", "resource_exhausted", "rate limit", "quota")


def _serialize_cell(value: Any) -> Any:
    """Normalize PostgreSQL cell values to match ask_question output serialization."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).hex()
    return value


def _cells_equal(expected: Any, actual: Any) -> bool:
    """Compare two cell values with numeric tolerance and strict bool handling."""
    if expected is None or actual is None:
        return expected is None and actual is None
    if isinstance(expected, bool) or isinstance(actual, bool):
        return isinstance(expected, bool) and isinstance(actual, bool) and expected is actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(float(expected), float(actual), rel_tol=1e-4, abs_tol=1e-2)
    return expected == actual


def _sort_key_cell(value: Any) -> tuple[int, str]:
    """Produce a deterministic sort key across heterogeneous SQL cell values."""
    if value is None:
        return (0, "")
    if isinstance(value, bool):
        return (1, "1" if value else "0")
    if isinstance(value, (int, float)):
        return (2, f"{round(float(value), 2):020.2f}")
    return (3, str(value))


def _rows_equal(row_a: list[Any], row_b: list[Any]) -> bool:
    return len(row_a) == len(row_b) and all(_cells_equal(a, b) for a, b in zip(row_a, row_b))


def results_match(
    expected_rows: list[list[Any]],
    actual_rows: list[list[Any]],
    *,
    ordered: bool,
) -> bool:
    """Compare query result rows ignoring column names, and row order unless ordered=True."""
    if len(expected_rows) != len(actual_rows):
        return False
    if not expected_rows:
        return True

    if ordered:
        return all(_rows_equal(exp_r, act_r) for exp_r, act_r in zip(expected_rows, actual_rows))

    sorted_expected = sorted(expected_rows, key=lambda r: tuple(_sort_key_cell(c) for c in r))
    sorted_actual = sorted(actual_rows, key=lambda r: tuple(_sort_key_cell(c) for c in r))
    return all(_rows_equal(exp_r, act_r) for exp_r, act_r in zip(sorted_expected, sorted_actual))


def fetch_reference_rows(reference_sql: str, database_url: str | None = None) -> list[list[Any]]:
    """Execute reference SQL directly against the read-only database connection."""
    conn_url = get_database_url(database_url)
    with psycopg.connect(conn_url) as conn:
        with conn.cursor() as cur:
            cur.execute(reference_sql)
            rows = cur.fetchall()
    return [[_serialize_cell(cell) for cell in row] for row in rows]


def _load_progress(results_path: Path, fresh: bool) -> dict[str, Any]:
    if not fresh and results_path.exists():
        data = json.loads(results_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("questions"), dict):
            return data
    return {"questions": {}}


def _save_progress(results_path: Path, data: dict[str, Any]) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = results_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp_path.replace(results_path)


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return any(marker in msg for marker in RATE_LIMIT_MARKERS)


def run_evaluation(
    *,
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    results_path: Path = DEFAULT_RESULTS_PATH,
    delay_seconds: float = 4.0,
    fresh: bool = False,
    limit: int | None = None,
    database_url: str | None = None,
    schema: DatabaseSchema | None = None,
    llm_client: SQLGeneratorClient | None = None,
) -> dict[str, Any]:
    """Run eval questions through ask_question in retrieved & full schema modes with resume."""
    questions: list[dict[str, Any]] = json.loads(questions_path.read_text(encoding="utf-8"))
    if limit is not None:
        questions = questions[:limit]

    resolved_schema = schema if schema is not None else load_schema(database_url=database_url)
    resolved_client = llm_client if llm_client is not None else GeminiSQLClient()
    progress = _load_progress(results_path, fresh=fresh)
    q_store: dict[str, dict[str, Any]] = progress["questions"]

    calls_made = 0
    for item in questions:
        q_id = item["id"]
        entry = q_store.setdefault(
            q_id,
            {
                "id": q_id,
                "difficulty": item["difficulty"],
                "question": item["question"],
                "ordered": item["ordered"],
                "modes": {},
            },
        )
        modes_store: dict[str, Any] = entry.setdefault("modes", {})

        ref_rows: list[list[Any]] | None = None
        for mode_name, use_full_schema in MODES:
            existing = modes_store.get(mode_name)
            if isinstance(existing, dict) and existing.get("status") in ("passed", "failed"):
                continue

            if calls_made > 0 and delay_seconds > 0:
                time.sleep(delay_seconds)

            if ref_rows is None:
                ref_rows = fetch_reference_rows(item["reference_sql"], database_url=database_url)

            calls_made += 1
            try:
                res = ask_question(
                    item["question"],
                    use_full_schema=use_full_schema,
                    schema=resolved_schema,
                    database_url=database_url,
                    llm_client=resolved_client,
                )
                matched = results_match(ref_rows, res.rows, ordered=bool(item["ordered"]))
                modes_store[mode_name] = {
                    "status": "passed" if matched else "failed",
                    "sql": res.sql,
                    "tables_used": res.tables_used,
                    "retried": res.retried,
                    "truncated": res.truncated,
                    "expected_row_count": len(ref_rows),
                    "actual_row_count": res.row_count,
                    "error": None if matched else "Result values did not match reference SQL output.",
                    "expected_sample": None if matched else ref_rows[:3],
                    "actual_sample": None if matched else res.rows[:3],
                }
            except LLMGenerationError as exc:
                if _is_rate_limit_error(exc):
                    _save_progress(results_path, progress)
                    raise RuntimeError(
                        f"Rate limit hit on {q_id} ({mode_name}). Progress saved to {results_path}; re-run to resume."
                    ) from exc
                modes_store[mode_name] = {
                    "status": "failed",
                    "sql": None,
                    "error": sanitize_error_message(str(exc)),
                }
            except Exception as exc:
                modes_store[mode_name] = {
                    "status": "failed",
                    "sql": None,
                    "error": sanitize_error_message(f"{type(exc).__name__}: {exc}"),
                }

            _save_progress(results_path, progress)

    _save_progress(results_path, progress)
    return progress


def format_report(
    questions: list[dict[str, Any]],
    progress: dict[str, Any],
) -> str:
    """Build a human-readable accuracy and failure comparison report."""
    q_store = progress.get("questions", {})
    lines: list[str] = ["=== SQL Assistant Evaluation Report ==="]

    for mode_name, _ in MODES:
        passed = 0
        completed = 0
        for q in questions:
            rec = q_store.get(q["id"], {}).get("modes", {}).get(mode_name)
            if isinstance(rec, dict) and rec.get("status") in ("passed", "failed"):
                completed += 1
                if rec["status"] == "passed":
                    passed += 1
        pct = (100.0 * passed / completed) if completed else 0.0
        lines.append(f"{mode_name:10s}: {passed}/{completed} ({pct:.1f}%)")

    lines.append("")
    lines.append("By difficulty:")
    for diff in ("easy", "medium", "multi_join"):
        subset = [q for q in questions if q["difficulty"] == diff]
        parts = []
        for mode_name, _ in MODES:
            p = sum(
                1
                for q in subset
                if q_store.get(q["id"], {}).get("modes", {}).get(mode_name, {}).get("status") == "passed"
            )
            c = sum(
                1
                for q in subset
                if q_store.get(q["id"], {}).get("modes", {}).get(mode_name, {}).get("status") in ("passed", "failed")
            )
            parts.append(f"{mode_name}={p}/{c}")
        lines.append(f"  {diff:10s}: {', '.join(parts)}")

    both_pass = retrieved_only = full_only = both_fail = 0
    failures: list[str] = []
    for q in questions:
        modes = q_store.get(q["id"], {}).get("modes", {})
        r_rec = modes.get("retrieved", {})
        f_rec = modes.get("full", {})
        r_ok = r_rec.get("status") == "passed"
        f_ok = f_rec.get("status") == "passed"
        if r_rec.get("status") and f_rec.get("status"):
            if r_ok and f_ok:
                both_pass += 1
            elif r_ok:
                retrieved_only += 1
            elif f_ok:
                full_only += 1
            else:
                both_fail += 1

        for mode_name, rec in (("retrieved", r_rec), ("full", f_rec)):
            if rec.get("status") == "failed":
                err = rec.get("error") or "Mismatch"
                failures.append(
                    f"- [{q['id']} | {q['difficulty']} | {mode_name}] {q['question']}\n"
                    f"    reason: {err}\n"
                    f"    sql: {rec.get('sql')}\n"
                    f"    expected_sample: {rec.get('expected_sample')}\n"
                    f"    actual_sample: {rec.get('actual_sample')}"
                )

    lines.append("")
    lines.append(
        f"Comparison: both_passed={both_pass}, retrieved_only={retrieved_only}, "
        f"full_only={full_only}, both_failed={both_fail}"
    )

    if failures:
        lines.append("")
        lines.append("Failures:")
        lines.extend(failures)
    else:
        lines.append("")
        lines.append("No failures recorded.")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run accuracy eval for sql_assistant.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--delay", type=float, default=4.0, help="Seconds to wait between LLM calls.")
    parser.add_argument("--fresh", action="store_true", help="Ignore saved progress and restart.")
    parser.add_argument("--report-only", action="store_true", help="Print report from saved results.")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N questions.")
    args = parser.parse_args()

    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    if args.limit is not None:
        questions = questions[: args.limit]

    if args.report_only:
        progress = _load_progress(args.output, fresh=False)
    else:
        progress = run_evaluation(
            questions_path=args.questions,
            results_path=args.output,
            delay_seconds=args.delay,
            fresh=args.fresh,
            limit=args.limit,
        )

    print(format_report(questions, progress))


if __name__ == "__main__":
    main()
