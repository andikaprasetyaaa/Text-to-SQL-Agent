"""Mandatory unit tests for canonical result comparison and gold caching (PRD §5.3, §10)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from t2s.sql.compare import (
    GoldExecutionCache,
    compare_execution_results,
    has_top_level_order_by,
)
from t2s.sql.executor import ExecutionResult


def _res(rows: list[tuple[object, ...]], ok: bool = True) -> ExecutionResult:
    return ExecutionResult(ok=ok, rows=tuple(rows))


def test_multiset_comparison_ignores_order_but_preserves_multiplicity() -> None:
    """Without ORDER BY, row order is ignored while duplicate multiplicity matters."""
    gold_sql = "SELECT name FROM singer"
    assert has_top_level_order_by(gold_sql) is False

    assert compare_execution_results(
        _res([("a",), ("b",), ("a",)]), _res([("b",), ("a",), ("a",)]), gold_sql
    )
    assert not compare_execution_results(
        _res([("a",), ("b",), ("b",)]), _res([("b",), ("a",), ("a",)]), gold_sql
    )


def test_order_by_comparison_enforces_exact_row_order() -> None:
    """Top-level ORDER BY requires matching order; subquery ORDER BY does not."""
    ordered_sql = "SELECT name FROM singer ORDER BY age DESC"
    assert has_top_level_order_by(ordered_sql) is True
    assert compare_execution_results(_res([("b",), ("a",)]), _res([("b",), ("a",)]), ordered_sql)
    assert not compare_execution_results(
        _res([("a",), ("b",)]), _res([("b",), ("a",)]), ordered_sql
    )

    subquery_order_sql = "SELECT name FROM (SELECT name, age FROM singer ORDER BY age DESC)"
    assert has_top_level_order_by(subquery_order_sql) is False
    assert compare_execution_results(
        _res([("a",), ("b",)]), _res([("b",), ("a",)]), subquery_order_sql
    )


def test_float_tolerance_and_explicit_null_handling() -> None:
    """Float tolerance 1e-6 (even across rounding boundaries) and explicit NULL vs empty/zero."""
    sql = "SELECT val, note FROM t"
    # Across 0.5e-6 boundary: diff is 2e-7 <= 1e-6 -> must match
    assert compare_execution_results(
        _res([(1.0000004, None), (2, "ok")]),
        _res([(2.0, "ok"), (1.0000006, None)]),
        sql,
        float_tol=1e-6,
    )
    # Diff 5e-6 > 1e-6 -> must NOT match
    assert not compare_execution_results(
        _res([(1.000005, None)]),
        _res([(1.0, None)]),
        sql,
        float_tol=1e-6,
    )
    # NULL must NEVER equal empty string, "None", or 0
    assert not compare_execution_results(_res([(None,)]), _res([("",)]), sql)
    assert not compare_execution_results(_res([(None,)]), _res([("None",)]), sql)
    assert not compare_execution_results(_res([(None,)]), _res([(0,)]), sql)
    assert compare_execution_results(_res([(None,)]), _res([(None,)]), sql)


def test_gold_execution_cache_and_json_roundtrip(tmp_path: Path) -> None:
    """Gold cache stores execution results and reloads cleanly from JSON."""
    db_path = tmp_path / "cache_test.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE t (id INT, val REAL, label TEXT)")
    conn.execute("INSERT INTO t VALUES (1, 3.14, NULL)")
    conn.commit()
    conn.close()

    cache = GoldExecutionCache()
    r1 = cache.get_or_execute("cache_test", db_path, "SELECT id, val, label FROM t")
    assert r1.ok is True
    assert r1.rows == ((1, 3.14, None),)
    assert len(cache) == 1

    cache_file = tmp_path / "gold_cache.json"
    cache.save_json(cache_file)

    cache2 = GoldExecutionCache()
    loaded = cache2.load_json(cache_file)
    assert loaded == 1
    r2 = cache2.get_or_execute("cache_test", db_path, "SELECT id, val, label FROM t")
    assert r2.rows == r1.rows
