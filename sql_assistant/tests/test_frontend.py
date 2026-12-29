"""Tests for Streamlit frontend API client and chart selection heuristic."""

from __future__ import annotations

import io
import json
import urllib.error

import pandas as pd
import pytest

from sql_assistant.frontend.app import call_ask_api, choose_chart


def test_choose_chart_bar_for_categorical_metrics() -> None:
    df = pd.DataFrame(
        {
            "billing_country": ["USA", "Canada", "Brazil"],
            "revenue": [523.06, 303.96, 190.10],
        }
    )
    assert choose_chart(df) == ("bar", "billing_country", ["revenue"])


def test_choose_chart_line_for_time_series() -> None:
    df = pd.DataFrame(
        {
            "month": ["2024-01-01", "2024-02-01", "2024-03-01"],
            "revenue": [100.0, 145.5, 130.2],
        }
    )
    assert choose_chart(df) == ("line", "month", ["revenue"])

    df_year = pd.DataFrame({"year": [2022, 2023, 2024], "sales": [400.0, 450.0, 510.0]})
    assert choose_chart(df_year) == ("line", "year", ["sales"])


def test_choose_chart_returns_none_when_table_only_is_better() -> None:
    # Single scalar row
    assert choose_chart(pd.DataFrame({"artist_count": [275]})) is None

    # ID-only numeric column
    assert choose_chart(pd.DataFrame({"artist_id": [1, 2], "name": ["AC/DC", "Accept"]})) is None

    # Text-only table
    assert choose_chart(pd.DataFrame({"first_name": ["Ana", "Bob"], "country": ["BR", "US"]})) is None

    # Too many categories for a bar chart
    many = pd.DataFrame({"item": [f"item_{i}" for i in range(60)], "qty": list(range(60))})
    assert choose_chart(many) is None


def test_call_ask_api_success_and_error_handling(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResponse:
        def __init__(self, payload: dict[str, object]) -> None:
            self._bytes = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._bytes

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(req: object, timeout: float = 0) -> FakeResponse:
        return FakeResponse({"sql": "SELECT 1", "columns": ["x"], "rows": [[1]], "truncated": False})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    data = call_ask_api("Test question", use_full_schema=True, api_base_url="http://127.0.0.1:8000")
    assert data["sql"] == "SELECT 1"

    def fake_http_error(req: object, timeout: float = 0) -> None:
        raise urllib.error.HTTPError(
            url="http://127.0.0.1:8000/ask",
            code=400,
            msg="Bad Request",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(json.dumps({"detail": "Unsafe SQL rejected"}).encode("utf-8")),
        )

    monkeypatch.setattr("urllib.request.urlopen", fake_http_error)
    with pytest.raises(RuntimeError, match=r"API error \(400\): Unsafe SQL rejected"):
        call_ask_api("Bad question")

    def fake_url_error(req: object, timeout: float = 0) -> None:
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr("urllib.request.urlopen", fake_url_error)
    with pytest.raises(RuntimeError, match="Could not reach API"):
        call_ask_api("Any question")
