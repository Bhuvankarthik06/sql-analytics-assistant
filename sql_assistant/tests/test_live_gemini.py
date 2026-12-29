"""Opt-in live Gemini integration test (runs ONLY when RUN_LIVE_GEMINI_TESTS=1)."""

from __future__ import annotations

import os

import pytest

from sql_assistant.backend.sql_generator import ask_question


@pytest.mark.skipif(
    os.getenv("RUN_LIVE_GEMINI_TESTS") != "1",
    reason="Live Gemini test disabled; set RUN_LIVE_GEMINI_TESTS=1 to run.",
)
def test_live_gemini_ask_question() -> None:
    result = ask_question("How many artists are in the database?")
    assert result.sql
    assert result.columns
    assert result.rows == [[275]]
