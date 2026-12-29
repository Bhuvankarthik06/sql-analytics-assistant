"""AST-based read-only PostgreSQL SQL validator using sqlglot."""

from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError


class SQLValidationError(ValueError):
    """Raised when generated or supplied SQL is not a safe single read-only query."""


ALLOWED_ROOT_TYPES: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
    exp.Subquery,
)

FORBIDDEN_NODE_TYPES: tuple[type[exp.Expression], ...] = tuple(
    cls
    for cls in (
        getattr(exp, "Alter", None),
        getattr(exp, "Analyze", None),
        getattr(exp, "Cache", None),
        getattr(exp, "Command", None),
        getattr(exp, "Commit", None),
        getattr(exp, "Copy", None),
        getattr(exp, "Create", None),
        getattr(exp, "Delete", None),
        getattr(exp, "Drop", None),
        getattr(exp, "Execute", None),
        getattr(exp, "Grant", None),
        getattr(exp, "Insert", None),
        getattr(exp, "Into", None),
        getattr(exp, "LoadData", None),
        getattr(exp, "Lock", None),
        getattr(exp, "Merge", None),
        getattr(exp, "Pragma", None),
        getattr(exp, "Put", None),
        getattr(exp, "Refresh", None),
        getattr(exp, "Revoke", None),
        getattr(exp, "Rollback", None),
        getattr(exp, "Set", None),
        getattr(exp, "Transaction", None),
        getattr(exp, "TruncateTable", None),
        getattr(exp, "Uncache", None),
        getattr(exp, "Update", None),
        getattr(exp, "Use", None),
    )
    if cls is not None
)

# Explicit allowlist of built-in sqlglot function AST nodes permitted in read-only queries.
ALLOWED_FUNC_TYPES: tuple[type[exp.Func], ...] = tuple(
    cls
    for cls in (
        getattr(exp, "Abs", None),
        getattr(exp, "ArrayAgg", None),
        getattr(exp, "Avg", None),
        getattr(exp, "Case", None),
        getattr(exp, "Cast", None),
        getattr(exp, "Ceil", None),
        getattr(exp, "Coalesce", None),
        getattr(exp, "Concat", None),
        getattr(exp, "ConcatWs", None),
        getattr(exp, "Count", None),
        getattr(exp, "CumeDist", None),
        getattr(exp, "CurrentDate", None),
        getattr(exp, "CurrentTime", None),
        getattr(exp, "CurrentTimestamp", None),
        getattr(exp, "DateAdd", None),
        getattr(exp, "DateDiff", None),
        getattr(exp, "DateSub", None),
        getattr(exp, "DateTrunc", None),
        getattr(exp, "DenseRank", None),
        getattr(exp, "Exp", None),
        getattr(exp, "Extract", None),
        getattr(exp, "FirstValue", None),
        getattr(exp, "Floor", None),
        getattr(exp, "Greatest", None),
        getattr(exp, "GroupConcat", None),
        getattr(exp, "If", None),
        getattr(exp, "Initcap", None),
        getattr(exp, "Lag", None),
        getattr(exp, "LastValue", None),
        getattr(exp, "Lead", None),
        getattr(exp, "Least", None),
        getattr(exp, "Left", None),
        getattr(exp, "Length", None),
        getattr(exp, "Ln", None),
        getattr(exp, "Log", None),
        getattr(exp, "LogicalAnd", None),
        getattr(exp, "LogicalOr", None),
        getattr(exp, "Lower", None),
        getattr(exp, "Max", None),
        getattr(exp, "Min", None),
        getattr(exp, "NthValue", None),
        getattr(exp, "Ntile", None),
        getattr(exp, "Nullif", None),
        getattr(exp, "PercentRank", None),
        getattr(exp, "Pow", None),
        getattr(exp, "Rank", None),
        getattr(exp, "Replace", None),
        getattr(exp, "Right", None),
        getattr(exp, "Round", None),
        getattr(exp, "RowNumber", None),
        getattr(exp, "Sign", None),
        getattr(exp, "SplitPart", None),
        getattr(exp, "Sqrt", None),
        getattr(exp, "Stddev", None),
        getattr(exp, "StddevPop", None),
        getattr(exp, "StddevSamp", None),
        getattr(exp, "StrPosition", None),
        getattr(exp, "StrToDate", None),
        getattr(exp, "StrToTime", None),
        getattr(exp, "Substring", None),
        getattr(exp, "Sum", None),
        getattr(exp, "TimeToStr", None),
        getattr(exp, "TimestampTrunc", None),
        getattr(exp, "Trim", None),
        getattr(exp, "Trunc", None),
        getattr(exp, "TryCast", None),
        getattr(exp, "Upper", None),
        getattr(exp, "Variance", None),
        getattr(exp, "VariancePop", None),
    )
    if cls is not None
)

# Explicit allowlist for PostgreSQL functions parsed by sqlglot as exp.Anonymous.
ALLOWED_ANONYMOUS_FUNCTIONS: frozenset[str] = frozenset(
    {
        "age",
        "btrim",
        "date_part",
        "json_agg",
        "jsonb_agg",
        "ltrim",
        "rtrim",
        "strpos",
        "to_date",
        "to_number",
        "to_timestamp",
    }
)


# sqlglot models logical connectors (AND/OR/XOR) and operator predicates (e.g., EXISTS)
# as subclasses of exp.Func; exclude them so only real SQL functions hit the allowlist.
NON_FUNCTION_OPERATORS: tuple[type[exp.Expression], ...] = tuple(
    cls
    for cls in (
        getattr(exp, "Connector", None),
        getattr(exp, "Predicate", None),
    )
    if cls is not None
)


def _anonymous_func_name(node: exp.Anonymous) -> str:
    """Return the normalized lowercase name of an exp.Anonymous function node."""
    target = node.this
    if isinstance(target, exp.Identifier):
        return target.name.lower()
    return (node.name or str(target or "")).strip().lower()


def validate_readonly_sql(sql: str) -> str:
    """Parse SQL as PostgreSQL and validate it is a single safe read-only query.

    Allows SELECT, CTEs (WITH / WITH RECURSIVE), UNION/INTERSECT/EXCEPT.
    Rejects multiple statements, writes anywhere (including CTEs), SELECT INTO,
    locking clauses (FOR UPDATE/SHARE), schema-qualified functions, and any
    function not in the explicit allowlist.
    """
    cleaned = (sql or "").strip()
    if not cleaned:
        raise SQLValidationError("SQL query is empty.")

    try:
        parsed = sqlglot.parse(cleaned, read="postgres")
    except ParseError as exc:
        raise SQLValidationError(f"Invalid PostgreSQL SQL syntax: {exc}") from exc

    statements = [stmt for stmt in parsed if stmt is not None]
    if len(statements) != 1:
        raise SQLValidationError("Only a single SQL statement is permitted.")

    root = statements[0]
    if not isinstance(root, ALLOWED_ROOT_TYPES):
        raise SQLValidationError(
            f"Unsupported top-level SQL statement '{type(root).__name__}'; only read-only SELECT queries are allowed."
        )

    for node in root.walk():
        if isinstance(node, FORBIDDEN_NODE_TYPES):
            raise SQLValidationError(
                f"Disallowed SQL construct '{type(node).__name__}' detected in query."
            )

        if isinstance(node, exp.Select):
            if node.args.get("into") is not None:
                raise SQLValidationError("SELECT INTO is not permitted.")
            if node.args.get("locks"):
                raise SQLValidationError("Row-level locking clauses (FOR UPDATE/SHARE) are not permitted.")

        if isinstance(node, exp.Dot) and isinstance(node.expression, exp.Func):
            raise SQLValidationError("Schema-qualified function calls are not permitted.")

        if isinstance(node, exp.Func) and not isinstance(node, NON_FUNCTION_OPERATORS):
            if isinstance(node, exp.Anonymous):
                func_name = _anonymous_func_name(node)
                if func_name not in ALLOWED_ANONYMOUS_FUNCTIONS:
                    raise SQLValidationError(f"Function '{func_name}' is not in the safe function allowlist.")
            elif not isinstance(node, ALLOWED_FUNC_TYPES):
                raise SQLValidationError(
                    f"Function '{node.sql_name()}' ({type(node).__name__}) is not in the safe function allowlist."
                )

    return cleaned
