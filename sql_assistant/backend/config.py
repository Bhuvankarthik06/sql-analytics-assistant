"""Configuration loading and secret redaction helpers for sql_assistant."""

from __future__ import annotations

import os
import re
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
_URL_CREDENTIALS_RE = re.compile(r"(postgres(?:ql)?://[^:/\s]+:)[^@\s]+(@)", re.IGNORECASE)
_BEARER_OR_KEY_RE = re.compile(r"(AIza[0-9A-Za-z\-_]{20,})")

_SECRET_ENV_KEYS = (
    "LLM_API_KEY",
    "DATABASE_URL",
    "POSTGRES_PASSWORD",
    "READONLY_DB_PASSWORD",
)


def load_project_env() -> None:
    """Load sql_assistant/.env without overriding already-set environment variables."""
    if DEFAULT_ENV_PATH.exists():
        load_dotenv(DEFAULT_ENV_PATH, override=False)


def get_database_url(database_url: str | None = None) -> str:
    """Resolve DATABASE_URL from argument or environment."""
    if database_url and database_url.strip():
        return database_url.strip()
    load_project_env()
    value = os.getenv("DATABASE_URL", "").strip()
    if not value:
        raise RuntimeError("DATABASE_URL is not configured.")
    return value


def get_llm_settings(
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[str, str]:
    """Resolve (LLM_API_KEY, LLM_MODEL) from arguments or environment."""
    load_project_env()
    resolved_key = (api_key if api_key is not None else os.getenv("LLM_API_KEY", "")).strip()
    resolved_model = (model if model is not None else os.getenv("LLM_MODEL", "")).strip()
    if not resolved_key:
        raise RuntimeError("LLM_API_KEY is not configured.")
    if not resolved_model:
        raise RuntimeError("LLM_MODEL is not configured.")
    return resolved_key, resolved_model


def sanitize_error_message(message: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Redact credentials, API keys, and connection-string passwords from error text."""
    load_project_env()
    sanitized = str(message or "")
    for env_key in _SECRET_ENV_KEYS:
        secret = os.getenv(env_key, "").strip()
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    for secret in extra_secrets:
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    sanitized = _URL_CREDENTIALS_RE.sub(r"\1[REDACTED]\2", sanitized)
    sanitized = _BEARER_OR_KEY_RE.sub("[REDACTED]", sanitized)
    return sanitized
