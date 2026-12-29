"""Tests for pg_catalog schema introspection, table selection, and prompt formatting."""

from __future__ import annotations

import pytest

from sql_assistant.backend.schema import (
    ColumnInfo,
    DatabaseSchema,
    ForeignKeyInfo,
    TableInfo,
    format_schema,
    load_schema,
    retrieve_schema,
    select_relevant_tables,
)

EXPECTED_CHINOOK_TABLES = {
    "album",
    "artist",
    "customer",
    "employee",
    "genre",
    "invoice",
    "invoice_line",
    "media_type",
    "playlist",
    "playlist_track",
    "track",
}


@pytest.fixture(scope="module")
def chinook_schema() -> DatabaseSchema:
    """Load the Chinook schema from PostgreSQL using the read-only DATABASE_URL."""
    return load_schema()


def test_load_schema_tables_and_composite_keys(chinook_schema: DatabaseSchema) -> None:
    assert set(chinook_schema.tables) == EXPECTED_CHINOOK_TABLES

    playlist_track = chinook_schema.tables["playlist_track"]
    assert playlist_track.primary_key == ("playlist_id", "track_id")

    album = chinook_schema.tables["album"]
    assert album.primary_key == ("album_id",)
    assert any(
        fk.columns == ("artist_id",) and fk.ref_table == "artist" and fk.ref_columns == ("artist_id",)
        for fk in album.foreign_keys
    )

    employee = chinook_schema.tables["employee"]
    assert any(
        fk.columns == ("reports_to",) and fk.ref_table == "employee" and fk.ref_columns == ("employee_id",)
        for fk in employee.foreign_keys
    )


def test_generic_column_names_and_id_columns_do_not_match(chinook_schema: DatabaseSchema) -> None:
    # Generic column names ("name", "title", "country") and "*_id" columns must not trigger
    # specific table matches on their own; when nothing matches, fallback returns all tables.
    for question in (
        "Show all names",
        "List every title",
        "Group by country",
        "Show artist_id and track_id",
    ):
        assert set(select_relevant_tables(question, chinook_schema)) == EXPECTED_CHINOOK_TABLES


def test_revenue_by_country_uses_invoice_only(chinook_schema: DatabaseSchema) -> None:
    selected = select_relevant_tables("revenue by country", chinook_schema)
    assert set(selected) == {"invoice"}


def test_top_products_by_revenue_uses_track_and_invoice_line(chinook_schema: DatabaseSchema) -> None:
    selected = select_relevant_tables("top products by revenue", chinook_schema)
    assert set(selected) == {"track", "invoice_line"}


@pytest.mark.parametrize(
    ("question", "expected_tables"),
    [
        ("List all artists", {"artist"}),
        ("Show all albums and their artists", {"album", "artist"}),
        ("List all products", {"track"}),
        ("Revenue by country", {"invoice"}),
        ("Top products by revenue", {"track", "invoice_line"}),
        ("How many tracks are in each genre?", {"genre", "track"}),
        (
            "Which artists have tracks in the Rock genre?",
            {"album", "artist", "genre", "track"},
        ),
        ("Show customers and their support reps", {"customer", "employee"}),
        ("Total sales per customer", {"customer", "invoice"}),
        (
            "Which playlists contain which tracks?",
            {"playlist", "playlist_track", "track"},
        ),
        ("Who reports to whom among employees?", {"employee"}),
        ("Compare sales by media type", {"invoice_line", "media_type", "track"}),
    ],
)
def test_select_relevant_tables_exact_sets(
    chinook_schema: DatabaseSchema,
    question: str,
    expected_tables: set[str],
) -> None:
    selected = select_relevant_tables(question, chinook_schema)
    assert set(selected) == expected_tables


def test_three_table_join_connects_to_already_selected_set_deterministically() -> None:
    # Build a synthetic schema where connecting the 3rd seed ("leaf_c") to the already-selected
    # set {seed_a, bridge_1, seed_b} takes 1 hop via bridge_1 rather than traversing back to seed_a.
    def make_table(name: str, refs: list[tuple[str, str]]) -> TableInfo:
        cols = [ColumnInfo(name="id", data_type="integer", nullable=False, is_pk=True)]
        fks = []
        for col_name, ref_table in refs:
            cols.append(
                ColumnInfo(
                    name=col_name,
                    data_type="integer",
                    nullable=False,
                    fk_target=f"{ref_table}.id",
                )
            )
            fks.append(
                ForeignKeyInfo(
                    name=f"{name}_{col_name}_fkey",
                    columns=(col_name,),
                    ref_table=ref_table,
                    ref_columns=("id",),
                )
            )
        return TableInfo(name=name, columns=tuple(cols), primary_key=("id",), foreign_keys=tuple(fks))

    schema = DatabaseSchema(
        schema_name="public",
        tables={
            "alpha_seed": make_table("alpha_seed", []),
            "bridge_one": make_table("bridge_one", [("alpha_id", "alpha_seed")]),
            "beta_seed": make_table("beta_seed", [("bridge_id", "bridge_one")]),
            "gamma_seed": make_table("gamma_seed", [("bridge_id", "bridge_one")]),
        },
    )

    first_run = select_relevant_tables("alpha_seed beta_seed gamma_seed", schema)
    second_run = select_relevant_tables("gamma_seed beta_seed alpha_seed", schema)
    assert first_run == ["alpha_seed", "beta_seed", "bridge_one", "gamma_seed"]
    assert first_run == second_run


def test_format_schema_and_retrieve_schema(chinook_schema: DatabaseSchema) -> None:
    tables, prompt_text = retrieve_schema("Show all albums and their artists", schema=chinook_schema)
    assert tables == ["album", "artist"]
    lines = prompt_text.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("album(album_id integer PK, title character varying(160), artist_id integer FK->artist.artist_id)")
    assert lines[1].startswith("artist(artist_id integer PK, name character varying(120))")

    full_text = format_schema(chinook_schema)
    assert len(full_text.splitlines()) == len(EXPECTED_CHINOOK_TABLES)
