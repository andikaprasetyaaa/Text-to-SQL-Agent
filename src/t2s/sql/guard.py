"""Read-only SQLite guard blocking multi-statements, PRAGMA, ATTACH, and DDL/DML (PRD §5.4)."""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

ALLOWED_ROOT_NODES: tuple[type[exp.Expression], ...] = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
)

_FORBIDDEN_AST_NODE_NAMES: tuple[str, ...] = (
    "Command",
    "Pragma",
    "Attach",
    "Detach",
    "Insert",
    "Update",
    "Delete",
    "Merge",
    "Create",
    "Alter",
    "Drop",
    "TruncateTable",
    "Transaction",
    "Commit",
    "Rollback",
    "Set",
)

FORBIDDEN_AST_NODES: tuple[type[exp.Expression], ...] = tuple(
    cls
    for name in _FORBIDDEN_AST_NODE_NAMES
    if isinstance((cls := getattr(exp, name, None)), type) and issubclass(cls, exp.Expression)
)

# Forbidden SQLite keywords/functions outside string literals & comments
_FORBIDDEN_CALL_RE = re.compile(r"\bload_extension\s*\(", re.IGNORECASE)
_FORBIDDEN_LEADING_RE = re.compile(
    r"^\s*(?:PRAGMA|ATTACH|DETACH|VACUUM|REINDEX|INSERT|UPDATE|DELETE|REPLACE|"
    r"CREATE|ALTER|DROP|BEGIN|COMMIT|ROLLBACK|SAVEPOINT|RELEASE|EXPLAIN)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GuardResult:
    """Structured result of SQL safety guard validation."""

    allowed: bool
    reason: str | None = None
    normalized_sql: str | None = None


def _strip_comments_and_literals(sql: str) -> str:
    """Mask single-quoted string literals and SQL comments for keyword defense-in-depth."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        # Single-line comment -- ...
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            while i < n and sql[i] != "\n":
                i += 1
            out.append(" ")
            continue
        # Block comment /* ... */
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2
            out.append(" ")
            continue
        # Single-quoted SQL string literal
        if ch == "'":
            i += 1
            while i < n:
                if sql[i] == "'" and i + 1 < n and sql[i + 1] == "'":
                    i += 2
                    continue
                if sql[i] == "'":
                    i += 1
                    break
                i += 1
            out.append("''")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def validate_sql(sql: str) -> GuardResult:
    """Validate that `sql` is strictly one read-only SQLite SELECT or WITH statement."""
    if not sql or not sql.strip():
        return GuardResult(allowed=False, reason="Empty SQL query")

    stripped = sql.strip()
    masked = _strip_comments_and_literals(stripped).strip()
    if not masked:
        return GuardResult(allowed=False, reason="SQL contains only comments/whitespace")

    # Reject forbidden leading keywords immediately
    if _FORBIDDEN_LEADING_RE.match(masked):
        return GuardResult(allowed=False, reason="Forbidden non-SELECT statement keyword")

    # Reject dangerous SQLite extension loading calls anywhere
    if _FORBIDDEN_CALL_RE.search(masked):
        return GuardResult(allowed=False, reason="Forbidden function call: load_extension")

    # Reject multi-statement semicolons (allow at most one trailing semicolon)
    masked_no_trailing = masked.rstrip(";").strip()
    if ";" in masked_no_trailing:
        return GuardResult(allowed=False, reason="Multiple SQL statements are forbidden")

    # Parse with sqlglot sqlite dialect to enforce AST read-only structure
    try:
        statements = [stmt for stmt in sqlglot.parse(stripped, read="sqlite") if stmt is not None]
    except sqlglot.errors.ParseError as exc:
        return GuardResult(allowed=False, reason=f"SQL parse error: {exc}")

    if len(statements) != 1:
        return GuardResult(
            allowed=False,
            reason=f"Expected exactly 1 SQL statement, found {len(statements)}",
        )

    root = statements[0]
    if not isinstance(root, ALLOWED_ROOT_NODES):
        return GuardResult(
            allowed=False,
            reason=f"Disallowed root statement type: {type(root).__name__}",
        )

    # Walk entire AST to ensure no nested DML/DDL/PRAGMA/ATTACH commands exist (e.g., inside CTE)
    for node in root.walk():
        if isinstance(node, FORBIDDEN_AST_NODES):
            return GuardResult(
                allowed=False,
                reason=f"Forbidden SQL AST node: {type(node).__name__}",
            )
        if isinstance(node, exp.Anonymous) and node.name.lower() == "load_extension":
            return GuardResult(allowed=False, reason="Forbidden function call: load_extension")

    # Preserve original validated query (trimming outer whitespace) so SQLite-specific syntax
    # stays faithful to gold queries while guaranteeing safety
    return GuardResult(allowed=True, reason=None, normalized_sql=stripped)
