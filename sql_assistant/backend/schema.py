"""Schema introspection via pg_catalog and keyword-based table selection."""

from __future__ import annotations

import os
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import psycopg
from dotenv import load_dotenv

DEFAULT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

# Generic or key-like columns shared across many tables; never select a table on these alone.
GENERIC_COLUMNS: frozenset[str] = frozenset(
    {
        "id",
        "name",
        "title",
        "country",
        "city",
        "state",
        "address",
        "postal_code",
        "phone",
        "fax",
        "email",
        "first_name",
        "last_name",
        "total",
        "unit_price",
    }
)

# Domain synonyms mapped to canonical table names.
TABLE_SYNONYMS: dict[str, frozenset[str]] = {
    "track": frozenset(
        {"track", "tracks", "song", "songs", "music", "product", "products", "audio", "composer"}
    ),
    "album": frozenset({"album", "albums", "record", "records", "lp"}),
    "artist": frozenset(
        {"artist", "artists", "band", "bands", "musician", "musicians", "singer", "singers"}
    ),
    "genre": frozenset({"genre", "genres", "category", "categories", "style", "styles"}),
    "media_type": frozenset(
        {"media_type", "media type", "media types", "format", "formats", "codec"}
    ),
    "playlist": frozenset({"playlist", "playlists"}),
    "playlist_track": frozenset({"playlist_track", "playlist track", "playlist tracks"}),
    "customer": frozenset(
        {"customer", "customers", "client", "clients", "buyer", "buyers", "account", "accounts"}
    ),
    "employee": frozenset(
        {
            "employee",
            "employees",
            "staff",
            "rep",
            "reps",
            "representative",
            "representatives",
            "agent",
            "agents",
            "manager",
            "managers",
            "reports to",
        }
    ),
    "invoice": frozenset(
        {"invoice", "invoices", "order", "orders", "bill", "bills", "billing", "purchase", "purchases"}
    ),
    "invoice_line": frozenset(
        {"invoice_line", "invoice line", "invoice lines", "line item", "line items"}
    ),
}

# Revenue/sales terms resolve to line-item detail when paired with catalog/item tables,
# otherwise to the invoice header table (which holds total, invoice_date, billing_country).
REVENUE_TERMS: frozenset[str] = frozenset(
    {"revenue", "sales", "sale", "earnings", "income", "spending", "spend", "spent", "sold", "selling"}
)
ITEM_GRAIN_TABLES: frozenset[str] = frozenset(
    {"track", "album", "artist", "genre", "media_type", "playlist"}
)


@dataclass(frozen=True)
class ForeignKeyInfo:
    """Single-column or composite foreign key reference."""

    name: str
    columns: tuple[str, ...]
    ref_table: str
    ref_columns: tuple[str, ...]


@dataclass(frozen=True)
class ColumnInfo:
    """Column metadata retrieved from pg_catalog."""

    name: str
    data_type: str
    nullable: bool
    is_pk: bool = False
    fk_target: str | None = None


@dataclass(frozen=True)
class TableInfo:
    """Table metadata including ordered primary keys and foreign keys."""

    name: str
    columns: tuple[ColumnInfo, ...]
    primary_key: tuple[str, ...] = ()
    foreign_keys: tuple[ForeignKeyInfo, ...] = ()


@dataclass(frozen=True)
class DatabaseSchema:
    """Introspected database schema."""

    schema_name: str
    tables: dict[str, TableInfo] = field(default_factory=dict)


def _resolve_database_url(database_url: str | None = None) -> str:
    """Return DATABASE_URL from argument, environment, or sql_assistant/.env."""
    if database_url:
        return database_url
    env_url = os.getenv("DATABASE_URL", "").strip()
    if env_url:
        return env_url
    if DEFAULT_ENV_PATH.exists():
        load_dotenv(DEFAULT_ENV_PATH)
        env_url = os.getenv("DATABASE_URL", "").strip()
        if env_url:
            return env_url
    raise RuntimeError("DATABASE_URL is not configured.")


def load_schema(
    database_url: str | None = None,
    schema_name: str = "public",
) -> DatabaseSchema:
    """Load tables, columns, types, PKs, and FKs via pg_catalog using DATABASE_URL."""
    conn_url = _resolve_database_url(database_url)

    tables_sql = """
        SELECT c.relname
        FROM pg_catalog.pg_class c
        JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = %s
          AND c.relkind IN ('r', 'p')
        ORDER BY c.relname;
    """

    columns_sql = """
        SELECT
            c.relname AS table_name,
            a.attname AS column_name,
            pg_catalog.format_type(a.atttypid, a.atttypmod) AS data_type,
            NOT a.attnotnull AS is_nullable
        FROM pg_catalog.pg_attribute a
        JOIN pg_catalog.pg_class c ON c.oid = a.attrelid
        JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname = %s
          AND c.relkind IN ('r', 'p')
          AND a.attnum > 0
          AND NOT a.attisdropped
        ORDER BY c.relname, a.attnum;
    """

    pks_sql = """
        SELECT
            cls.relname AS table_name,
            att.attname AS column_name
        FROM pg_catalog.pg_constraint con
        JOIN pg_catalog.pg_class cls ON cls.oid = con.conrelid
        JOIN pg_catalog.pg_namespace nsp ON nsp.oid = cls.relnamespace
        CROSS JOIN LATERAL unnest(con.conkey) WITH ORDINALITY AS k(attnum, ord)
        JOIN pg_catalog.pg_attribute att
          ON att.attrelid = con.conrelid AND att.attnum = k.attnum
        WHERE nsp.nspname = %s
          AND con.contype = 'p'
        ORDER BY cls.relname, k.ord;
    """

    fks_sql = """
        SELECT
            cls.relname AS table_name,
            con.conname AS constraint_name,
            att.attname AS column_name,
            ref_cls.relname AS ref_table,
            ref_att.attname AS ref_column
        FROM pg_catalog.pg_constraint con
        JOIN pg_catalog.pg_class cls ON cls.oid = con.conrelid
        JOIN pg_catalog.pg_namespace nsp ON nsp.oid = cls.relnamespace
        JOIN pg_catalog.pg_class ref_cls ON ref_cls.oid = con.confrelid
        CROSS JOIN LATERAL unnest(con.conkey, con.confkey) WITH ORDINALITY AS k(attnum, ref_attnum, ord)
        JOIN pg_catalog.pg_attribute att
          ON att.attrelid = con.conrelid AND att.attnum = k.attnum
        JOIN pg_catalog.pg_attribute ref_att
          ON ref_att.attrelid = con.confrelid AND ref_att.attnum = k.ref_attnum
        WHERE nsp.nspname = %s
          AND con.contype = 'f'
        ORDER BY cls.relname, con.conname, k.ord;
    """

    with psycopg.connect(conn_url) as conn:
        with conn.cursor() as cur:
            cur.execute(tables_sql, (schema_name,))
            table_names = [row[0] for row in cur.fetchall()]

            cur.execute(columns_sql, (schema_name,))
            raw_columns: dict[str, list[tuple[str, str, bool]]] = {t: [] for t in table_names}
            for table_name, col_name, data_type, is_nullable in cur.fetchall():
                raw_columns.setdefault(table_name, []).append(
                    (col_name, data_type, bool(is_nullable))
                )

            cur.execute(pks_sql, (schema_name,))
            pk_map: dict[str, list[str]] = {t: [] for t in table_names}
            for table_name, col_name in cur.fetchall():
                pk_map.setdefault(table_name, []).append(col_name)

            cur.execute(fks_sql, (schema_name,))
            fk_groups: dict[tuple[str, str], dict[str, object]] = {}
            for table_name, con_name, col_name, ref_table, ref_col in cur.fetchall():
                key = (table_name, con_name)
                if key not in fk_groups:
                    fk_groups[key] = {
                        "table": table_name,
                        "name": con_name,
                        "columns": [],
                        "ref_table": ref_table,
                        "ref_columns": [],
                    }
                fk_groups[key]["columns"].append(col_name)
                fk_groups[key]["ref_columns"].append(ref_col)

    fk_by_table: dict[str, list[ForeignKeyInfo]] = {t: [] for t in table_names}
    for key in sorted(fk_groups):
        entry = fk_groups[key]
        fk_by_table[entry["table"]].append(  # type: ignore[index]
            ForeignKeyInfo(
                name=str(entry["name"]),
                columns=tuple(entry["columns"]),  # type: ignore[arg-type]
                ref_table=str(entry["ref_table"]),
                ref_columns=tuple(entry["ref_columns"]),  # type: ignore[arg-type]
            )
        )

    tables: dict[str, TableInfo] = {}
    for table_name in table_names:
        pk_cols = tuple(pk_map.get(table_name, ()))
        pk_set = set(pk_cols)
        fks = tuple(fk_by_table.get(table_name, ()))
        fk_col_target: dict[str, str] = {}
        for fk in fks:
            for col, ref_col in zip(fk.columns, fk.ref_columns):
                fk_col_target[col] = f"{fk.ref_table}.{ref_col}"

        columns = tuple(
            ColumnInfo(
                name=col_name,
                data_type=data_type,
                nullable=is_nullable,
                is_pk=col_name in pk_set,
                fk_target=fk_col_target.get(col_name),
            )
            for col_name, data_type, is_nullable in raw_columns.get(table_name, ())
        )
        tables[table_name] = TableInfo(
            name=table_name,
            columns=columns,
            primary_key=pk_cols,
            foreign_keys=fks,
        )

    return DatabaseSchema(schema_name=schema_name, tables=tables)


def _singularize(token: str) -> str:
    """Apply conservative English singularization for keyword matching."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us")):
        return token[:-1]
    return token


def _extract_terms(question: str) -> set[str]:
    """Extract normalized word tokens, singular forms, and 2-word phrases."""
    tokens = re.findall(r"[a-z0-9_]+", question.lower())
    terms: set[str] = set()
    for tok in tokens:
        terms.add(tok)
        terms.add(_singularize(tok))
    for i in range(len(tokens) - 1):
        t1, t2 = tokens[i], tokens[i + 1]
        s1, s2 = _singularize(t1), _singularize(t2)
        terms.add(f"{t1} {t2}")
        terms.add(f"{t1}_{t2}")
        terms.add(f"{s1} {s2}")
        terms.add(f"{s1}_{s2}")
    return terms


def _is_generic_column(column_name: str) -> bool:
    """Return True if column name is too generic or an *_id key to imply a table."""
    col = column_name.lower()
    return col in GENERIC_COLUMNS or col.endswith("_id")


def _build_join_graph(schema: DatabaseSchema) -> dict[str, list[str]]:
    """Build deterministic undirected foreign-key adjacency lists."""
    adj: dict[str, set[str]] = {name: set() for name in schema.tables}
    for table_name, table in schema.tables.items():
        for fk in table.foreign_keys:
            if fk.ref_table in schema.tables and fk.ref_table != table_name:
                adj[table_name].add(fk.ref_table)
                adj[fk.ref_table].add(table_name)
    return {name: sorted(neighbors) for name, neighbors in adj.items()}


def _shortest_path_to_set(
    start: str,
    targets: set[str],
    adj: dict[str, list[str]],
) -> list[str] | None:
    """Find deterministic BFS shortest path from start to any table in targets."""
    if start in targets:
        return [start]

    queue: deque[str] = deque([start])
    parent: dict[str, str | None] = {start: None}

    while queue:
        node = queue.popleft()
        for neighbor in adj.get(node, ()):
            if neighbor in parent:
                continue
            parent[neighbor] = node
            if neighbor in targets:
                path = [neighbor]
                cur = node
                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return path
            queue.append(neighbor)

    return None


def _connect_tables(seed_tables: set[str], adj: dict[str, list[str]]) -> list[str]:
    """Connect 2+ seed tables incrementally to the already-selected set."""
    ordered_seeds = sorted(seed_tables)
    if len(ordered_seeds) <= 1:
        return ordered_seeds

    selected: set[str] = {ordered_seeds[0]}
    remaining: set[str] = set(ordered_seeds[1:])

    while remaining:
        best_path: list[str] | None = None
        best_key: tuple[int, str] | None = None

        for candidate in sorted(remaining):
            path = _shortest_path_to_set(candidate, selected, adj)
            if path is None:
                continue
            key = (len(path), candidate)
            if best_key is None or key < best_key:
                best_key = key
                best_path = path

        if best_path is None:
            # Disconnected component: add remaining seeds deterministically.
            selected.update(remaining)
            break

        selected.update(best_path)
        remaining -= selected

    return sorted(selected)


def select_relevant_tables(question: str, schema: DatabaseSchema) -> list[str]:
    """Return deterministic relevant tables plus bridge tables needed to join them."""
    if not schema.tables:
        return []

    terms = _extract_terms(question)
    matched: set[str] = set()

    for table_name, table in schema.tables.items():
        table_lower = table_name.lower()
        table_words = table_lower.replace("_", " ")
        if table_lower in terms or _singularize(table_lower) in terms or table_words in terms:
            matched.add(table_name)
            continue

        synonyms = TABLE_SYNONYMS.get(table_name, frozenset())
        if any(syn in terms for syn in synonyms):
            matched.add(table_name)
            continue

        for col in table.columns:
            if _is_generic_column(col.name):
                continue
            col_lower = col.name.lower()
            col_words = col_lower.replace("_", " ")
            if col_lower in terms or _singularize(col_lower) in terms or col_words in terms:
                matched.add(table_name)
                break

    if terms & REVENUE_TERMS:
        if (matched & ITEM_GRAIN_TABLES) and "invoice_line" in schema.tables:
            matched.add("invoice_line")
        elif "invoice" in schema.tables:
            matched.add("invoice")

    if not matched:
        return sorted(schema.tables)

    adj = _build_join_graph(schema)
    return _connect_tables(matched, adj)


def format_schema(schema: DatabaseSchema, table_names: list[str] | None = None) -> str:
    """Format selected tables into compact schema text for an LLM prompt."""
    names = sorted(schema.tables) if table_names is None else [n for n in table_names if n in schema.tables]
    lines: list[str] = []
    for name in names:
        table = schema.tables[name]
        col_parts: list[str] = []
        for col in table.columns:
            tags: list[str] = []
            if col.is_pk:
                tags.append("PK")
            if col.fk_target:
                tags.append(f"FK->{col.fk_target}")
            suffix = f" {' '.join(tags)}" if tags else ""
            col_parts.append(f"{col.name} {col.data_type}{suffix}")
        lines.append(f"{table.name}({', '.join(col_parts)})")
    return "\n".join(lines)


def retrieve_schema(
    question: str,
    schema: DatabaseSchema | None = None,
    database_url: str | None = None,
) -> tuple[list[str], str]:
    """Select relevant tables for question and return (table_names, compact_schema_text)."""
    resolved_schema = schema if schema is not None else load_schema(database_url=database_url)
    selected_tables = select_relevant_tables(question, resolved_schema)
    return selected_tables, format_schema(resolved_schema, selected_tables)
