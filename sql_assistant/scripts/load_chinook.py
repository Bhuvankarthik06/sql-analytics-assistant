"""Load the bundled Chinook PostgreSQL database and configure the read-only user."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg import sql

PROJECT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_DIR / ".env"
CHINOOK_SQL_PATH = PROJECT_DIR / "db" / "Chinook_PostgreSql.sql"

CHINOOK_TABLES = (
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
)

UNSAFE_DDL_PATTERN = re.compile(
    r"^\s*(?:DROP\s+DATABASE\b|CREATE\s+DATABASE\b|\\c\b)",
    re.IGNORECASE,
)


def _require_env(name: str) -> str:
    """Return a required non-empty environment variable."""
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _sanitize_sql(raw_sql: str) -> str:
    """Comment out DROP/CREATE DATABASE and psql \\c commands so psycopg executes safely."""
    cleaned_lines = []
    for line in raw_sql.splitlines():
        if UNSAFE_DDL_PATTERN.match(line):
            cleaned_lines.append(f"-- [disabled by loader] {line}")
        else:
            cleaned_lines.append(line)
    return "\n".join(cleaned_lines)


def _load_chinook_schema(conn: psycopg.Connection, reset: bool) -> bool:
    """Load Chinook tables and data if absent (or when reset is True).

    Returns True if the SQL script was executed, False if already populated.
    """
    with conn.cursor() as cur:
        cur.execute("SELECT to_regclass('public.album') IS NOT NULL;")
        already_loaded = bool(cur.fetchone()[0])

    if already_loaded and not reset:
        return False

    if not CHINOOK_SQL_PATH.exists():
        raise FileNotFoundError(f"Bundled Chinook SQL not found at {CHINOOK_SQL_PATH}")

    raw_sql = CHINOOK_SQL_PATH.read_text(encoding="utf-8-sig")
    chinook_sql = _sanitize_sql(raw_sql)

    with conn.transaction():
        if reset:
            drop_stmt = sql.SQL("DROP TABLE IF EXISTS {} CASCADE;").format(
                sql.SQL(", ").join(sql.Identifier(table) for table in CHINOOK_TABLES)
            )
            conn.execute(drop_stmt)
        conn.execute(chinook_sql)

    return True


def _configure_readonly_user(
    conn: psycopg.Connection,
    db_name: str,
    ro_user: str,
    ro_password: str,
) -> None:
    """Create/update the read-only role and enforce read-only access strictly via grants."""
    ro_ident = sql.Identifier(ro_user)
    db_ident = sql.Identifier(db_name)

    with conn.transaction():
        with conn.cursor() as cur:
            cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s;", (ro_user,))
            role_exists = cur.fetchone() is not None

        if role_exists:
            conn.execute(
                sql.SQL(
                    "ALTER ROLE {} WITH LOGIN PASSWORD {} NOSUPERUSER NOCREATEDB NOCREATEROLE;"
                ).format(ro_ident, sql.Literal(ro_password))
            )
        else:
            conn.execute(
                sql.SQL(
                    "CREATE ROLE {} WITH LOGIN PASSWORD {} NOSUPERUSER NOCREATEDB NOCREATEROLE;"
                ).format(ro_ident, sql.Literal(ro_password))
            )

        # Enforce a 5-second query timeout; read-only is enforced via grants below,
        # not default_transaction_read_only (which a session can override).
        conn.execute(sql.SQL("ALTER ROLE {} SET statement_timeout = '5s';").format(ro_ident))

        # Database grants: revoke PUBLIC privileges including TEMPORARY; grant CONNECT only.
        conn.execute(sql.SQL("REVOKE ALL ON DATABASE {} FROM PUBLIC;").format(db_ident))
        conn.execute(sql.SQL("REVOKE TEMPORARY ON DATABASE {} FROM PUBLIC;").format(db_ident))
        conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {};").format(db_ident, ro_ident))

        # Schema grants: allow USAGE on public, prevent object creation.
        conn.execute(sql.SQL("REVOKE CREATE ON SCHEMA public FROM PUBLIC;"))
        conn.execute(sql.SQL("REVOKE ALL ON SCHEMA public FROM {};").format(ro_ident))
        conn.execute(sql.SQL("GRANT USAGE ON SCHEMA public TO {};").format(ro_ident))

        # Table grants only (sequence grants intentionally skipped).
        conn.execute(sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC;"))
        conn.execute(sql.SQL("REVOKE ALL ON ALL TABLES IN SCHEMA public FROM {};").format(ro_ident))
        conn.execute(sql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA public TO {};").format(ro_ident))
        conn.execute(
            sql.SQL("ALTER DEFAULT PRIVILEGES IN SCHEMA public REVOKE ALL ON TABLES FROM {};").format(
                ro_ident
            )
        )
        conn.execute(
            sql.SQL(
                "ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO {};"
            ).format(ro_ident)
        )


def _verify_readonly_summary(database_url: str) -> None:
    """Connect as the read-only user via DATABASE_URL and print table counts and timeout."""
    with psycopg.connect(database_url) as ro_conn:
        with ro_conn.cursor() as cur:
            cur.execute("SHOW statement_timeout;")
            timeout = cur.fetchone()[0]
            print(f"Connected via DATABASE_URL (statement_timeout={timeout}).")
            for table in CHINOOK_TABLES:
                cur.execute(sql.SQL("SELECT COUNT(*) FROM {};").format(sql.Identifier(table)))
                count = cur.fetchone()[0]
                print(f"  {table}: {count} rows")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Load Chinook database into PostgreSQL and configure read-only user."
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop existing Chinook tables before reloading.",
    )
    args = parser.parse_args()

    if not ENV_PATH.exists():
        raise FileNotFoundError(f"Environment file not found at {ENV_PATH}")

    load_dotenv(ENV_PATH)

    host = _require_env("POSTGRES_HOST")
    port = int(_require_env("POSTGRES_PORT"))
    db_name = _require_env("POSTGRES_DB")
    admin_user = _require_env("POSTGRES_USER")
    admin_password = _require_env("POSTGRES_PASSWORD")
    ro_user = _require_env("READONLY_DB_USER")
    ro_password = _require_env("READONLY_DB_PASSWORD")
    database_url = _require_env("DATABASE_URL")

    with psycopg.connect(
        host=host,
        port=port,
        dbname=db_name,
        user=admin_user,
        password=admin_password,
    ) as admin_conn:
        loaded = _load_chinook_schema(admin_conn, reset=args.reset)
        if loaded:
            print(f"Loaded Chinook schema and data into database '{db_name}'.")
        else:
            print(f"Chinook tables already present in '{db_name}' (use --reset to reload).")

        _configure_readonly_user(admin_conn, db_name, ro_user, ro_password)
        print(f"Configured read-only role '{ro_user}' with grant-enforced read-only access.")

    _verify_readonly_summary(database_url)


if __name__ == "__main__":
    main()

