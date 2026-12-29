"""Unit tests for the Step 5 evaluation dataset, comparison, resume, and reporting."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from sql_assistant.backend.sql_generator import LLMGenerationError
from sql_assistant.eval.run_eval import (
    DEFAULT_QUESTIONS_PATH,
    fetch_reference_rows,
    format_report,
    results_match,
    run_evaluation,
)


def test_eval_dataset_has_30_valid_questions_and_executable_reference_sql() -> None:
    questions = json.loads(DEFAULT_QUESTIONS_PATH.read_text(encoding="utf-8"))
    assert len(questions) == 30
    assert len({q["id"] for q in questions}) == 30

    diff_counts = Counter(q["difficulty"] for q in questions)
    assert diff_counts == {"easy": 10, "medium": 10, "multi_join": 10}

    for q in questions:
        rows = fetch_reference_rows(q["reference_sql"])
        assert 1 <= len(rows) <= 200, f"{q['id']} returned {len(rows)} rows"


def test_results_match_ignores_column_names_and_handles_order_flag() -> None:
    expected = [["Rock", 826.65], ["Latin", 382.14]]
    reordered = [["Latin", 382.1401], ["Rock", 826.65]]

    # Unordered ignores row order and handles small numeric tolerance.
    assert results_match(expected, reordered, ordered=False) is True
    # Ordered rejects reordered rows.
    assert results_match(expected, reordered, ordered=True) is False
    # Exact order passes.
    assert results_match(expected, [["Rock", 826.65], ["Latin", 382.14]], ordered=True) is True
    # Bool vs int must not match loosely.
    assert results_match([[1]], [[True]], ordered=False) is False


def test_run_evaluation_compares_modes_sleeps_and_resumes_after_rate_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    questions_file = tmp_path / "questions.json"
    results_file = tmp_path / "results.json"
    sample_questions = [
        {
            "id": "q01",
            "difficulty": "easy",
            "question": "How many artists are in the database? Return the count.",
            "reference_sql": "SELECT COUNT(*) FROM artist",
            "ordered": False,
        },
        {
            "id": "q02",
            "difficulty": "easy",
            "question": "List all media type names.",
            "reference_sql": "SELECT name FROM media_type",
            "ordered": False,
        },
    ]
    questions_file.write_text(json.dumps(sample_questions), encoding="utf-8")

    sleeps: list[float] = []
    monkeypatch.setattr("sql_assistant.eval.run_eval.time.sleep", lambda s: sleeps.append(s))

    class ScriptedLLM:
        def __init__(self, fail_on_call: int | None = None) -> None:
            self.calls = 0
            self.fail_on_call = fail_on_call

        def generate_sql(self, prompt: str) -> str:
            self.calls += 1
            if self.fail_on_call is not None and self.calls == self.fail_on_call:
                raise LLMGenerationError("429 RESOURCE_EXHAUSTED")
            if "How many artists" in prompt:
                return "SELECT COUNT(*) AS cnt FROM artist"
            # Make retrieved mode return wrong answer and full mode return right answer.
            if "album(" in prompt:
                return "SELECT name FROM media_type"
            return "SELECT name FROM genre"

    # First run hits 429 on the 3rd LLM call (q02 retrieved) after completing q01 (both modes).
    first_llm = ScriptedLLM(fail_on_call=3)
    with pytest.raises(RuntimeError, match="Rate limit hit on q02"):
        run_evaluation(
            questions_path=questions_file,
            results_path=results_file,
            delay_seconds=1.5,
            llm_client=first_llm,
        )
    assert first_llm.calls == 3
    assert sleeps == [1.5, 1.5]

    # Resume run only executes the remaining 2 calls (q02 retrieved + q02 full).
    sleeps.clear()
    resume_llm = ScriptedLLM()
    progress = run_evaluation(
        questions_path=questions_file,
        results_path=results_file,
        delay_seconds=1.5,
        llm_client=resume_llm,
    )
    assert resume_llm.calls == 2
    assert sleeps == [1.5]

    report = format_report(sample_questions, progress)
    assert "retrieved : 1/2 (50.0%)" in report
    assert "full      : 2/2 (100.0%)" in report
    assert "both_passed=1, retrieved_only=0, full_only=1, both_failed=0" in report
    assert "[q02 | easy | retrieved]" in report
