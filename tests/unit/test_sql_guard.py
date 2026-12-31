"""Mandatory unit tests for read-only SQLite SQL guard (PRD §5.4, §10)."""

from __future__ import annotations

import pytest

from t2s.sql.guard import validate_sql


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1",
        "SELECT count(*) FROM singer;",
        "SELECT T1.name FROM singer AS T1 JOIN concert AS T2 ON T1.id = T2.singer_id",
        "WITH top_singers AS (SELECT id, name FROM singer WHERE age > 20) "
        "SELECT name FROM top_singers ORDER BY name",
        "SELECT name FROM a UNION SELECT name FROM b",
        "SELECT name FROM a INTERSECT SELECT name FROM b",
        "SELECT name FROM a EXCEPT SELECT name FROM b",
        "SELECT REPLACE(name, 'a', 'b') FROM singer WHERE country = 'DROP TABLE singer'",
        "-- leading comment\nSELECT * FROM singer /* inline comment */",
    ],
)
def test_guard_allows_safe_readonly_queries(sql: str) -> None:
    """Single SELECT/WITH/set-op queries (even with string literals containing DDL words) pass."""
    res = validate_sql(sql)
    assert res.allowed is True, f"Unexpectedly rejected safe SQL: {sql} ({res.reason})"
    assert res.normalized_sql is not None


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "   ",
        "-- only a comment",
        "SELECT 1; SELECT 2",
        "SELECT 1; DROP TABLE singer",
        "PRAGMA table_info(singer)",
        "PRAGMA query_only = OFF",
        "ATTACH DATABASE '/tmp/x.db' AS hacked",
        "DETACH DATABASE main",
        "VACUUM",
        "INSERT INTO singer VALUES (1, 'x')",
        "UPDATE singer SET name = 'x'",
        "DELETE FROM singer",
        "REPLACE INTO singer VALUES (1, 'x')",
        "CREATE TABLE evil (id INT)",
        "ALTER TABLE singer ADD COLUMN x INT",
        "DROP TABLE singer",
        "BEGIN TRANSACTION",
        "SELECT load_extension('evil.so')",
        "WITH x AS (SELECT 1) DELETE FROM singer",
    ],
)
def test_guard_rejects_forbidden_or_multi_statement_queries(sql: str) -> None:
    """PRD §5.4: reject multi-statements, PRAGMA, ATTACH, load_extension, and all DDL/DML."""
    res = validate_sql(sql)
    assert res.allowed is False, f"Guard failed to block dangerous SQL: {sql}"
    assert res.reason is not None
