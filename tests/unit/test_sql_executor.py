"""Mandatory unit tests for sandboxed read-only SQLite executor (PRD §5.4, §10)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from t2s.sql.executor import execute_batch, execute_sql


def _create_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "exec_test.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, price REAL)")
    conn.executemany(
        "INSERT INTO items VALUES (?, ?, ?)",
        [(i, f"item_{i}", i * 1.5) for i in range(1, 51)],
    )
    conn.commit()
    conn.close()
    return db_path


def test_executor_runs_valid_select_and_enforces_row_limit(tmp_path: Path) -> None:
    """Executor returns columns/rows cleanly and truncates at max_rows."""
    db_path = _create_db(tmp_path)
    res = execute_sql(db_path, "SELECT id, name, price FROM items ORDER BY id", max_rows=10)
    assert res.ok is True
    assert res.columns == ("id", "name", "price")
    assert len(res.rows) == 10
    assert res.truncated is True
    assert res.rows[0] == (1, "item_1", 1.5)


def test_executor_blocks_forbidden_sql_and_readonly_writes(tmp_path: Path) -> None:
    """Forbidden SQL must fail cleanly with guard_rejected=True."""
    db_path = _create_db(tmp_path)
    res = execute_sql(db_path, "DELETE FROM items")
    assert res.ok is False
    assert res.guard_rejected is True

    # Verify DB untouched
    verify = execute_sql(db_path, "SELECT count(*) FROM items")
    assert verify.ok is True
    assert verify.rows == ((50,),)


def test_executor_enforces_progress_handler_timeout(tmp_path: Path) -> None:
    """Runaway recursive CTE must be aborted promptly by the SQLite progress handler."""
    db_path = _create_db(tmp_path)
    heavy_cte = (
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 50000000) "
        "SELECT sum(x) FROM cnt"
    )
    res = execute_sql(db_path, heavy_cte, timeout_seconds=0.25)
    assert res.ok is False
    assert res.timed_out is True
    assert res.latency_ms < 2500.0


def test_executor_parallel_isolated_batch(tmp_path: Path) -> None:
    """Batch execution isolates failing queries without affecting valid sibling queries."""
    db_path = _create_db(tmp_path)
    tasks = [
        (db_path, "SELECT count(*) FROM items"),
        (db_path, "SELECT * FROM nonexistent_table"),
        (db_path, "DROP TABLE items"),
        (db_path, "SELECT max(price) FROM items"),
    ]
    results = execute_batch(tasks, timeout_seconds=2.0, max_rows=100, max_workers=2)
    assert len(results) == 4
    assert results[0].ok is True and results[0].rows == ((50,),)
    assert results[1].ok is False and results[1].guard_rejected is False
    assert results[2].ok is False and results[2].guard_rejected is True
    assert results[3].ok is True and results[3].rows == ((75.0,),)
