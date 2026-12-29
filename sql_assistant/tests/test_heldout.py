"""Held-out evaluation questions kept strictly separate from synonym tuning."""

from __future__ import annotations

import pytest

from sql_assistant.backend.schema import DatabaseSchema, load_schema, select_relevant_tables

HELD_OUT_QUESTIONS: list[tuple[str, set[str]]] = [
    ("Which musicians have never sold a song?", {"artist", "album", "track", "invoice_line"}),
    ("How much did buyers spend in Brazil?", {"customer", "invoice"}),
    ("What is the average song duration for each format?", {"track", "media_type"}),
    ("Which playlists include Jazz music?", {"playlist", "playlist_track", "track", "genre"}),
    ("Which staff members manage the most clients?", {"employee", "customer"}),
]


@pytest.fixture(scope="module")
def chinook_schema() -> DatabaseSchema:
    return load_schema()


@pytest.mark.parametrize(("question", "expected_tables"), HELD_OUT_QUESTIONS)
def test_heldout_questions(
    chinook_schema: DatabaseSchema,
    question: str,
    expected_tables: set[str],
) -> None:
    selected = select_relevant_tables(question, chinook_schema)
    assert set(selected) == expected_tables
