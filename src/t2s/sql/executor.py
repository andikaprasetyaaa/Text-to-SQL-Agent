"""Sandboxed read-only SQLite executor with timeout, row cap, and process isolation (PRD §5.4)."""

from __future__ import annotations

import sqlite3
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from t2s.sql.guard import validate_sql

_ALLOWED_SQLITE_ACTIONS: frozenset[int] = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        getattr(sqlite3, "SQLITE_RECURSIVE", 33),
    }
)


@dataclass(frozen=True)
class ExecutionResult:
    """Structured result of executing a guarded SQLite query."""

    ok: bool
    columns: tuple[str, ...] = ()
    rows: tuple[tuple[Any, ...], ...] = ()
    truncated: bool = False
    timed_out: bool = False
    guard_rejected: bool = False
    error: str | None = None
    latency_ms: float = 0.0


def _readonly_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    trigger_name: str | None,
) -> int:
    """Kernel-level SQLite authorizer allowing strictly read-only SELECT operations."""
    del arg1, db_name, trigger_name
    if action == sqlite3.SQLITE_FUNCTION and arg2 and arg2.lower() == "load_extension":
        return sqlite3.SQLITE_DENY
    if action in _ALLOWED_SQLITE_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def execute_sql(
    db_path: Path | str,
    sql: str,
    timeout_seconds: float = 5.0,
    max_rows: int = 1000,
) -> ExecutionResult:
    """Execute one guarded read-only SQL query against a SQLite file with hard limits."""
    start = time.perf_counter()

    # Layer 1: AST + lexical SQL guard
    guard_res = validate_sql(sql)
    if not guard_res.allowed or guard_res.normalized_sql is None:
        return ExecutionResult(
            ok=False,
            guard_rejected=True,
            error=f"SQL guard rejected query: {guard_res.reason}",
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )

    resolved_db = Path(db_path).resolve()
    if not resolved_db.is_file():
        return ExecutionResult(
            ok=False,
            error=f"SQLite database file not found: {resolved_db}",
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )

    # Layer 2: Read-only URI connection
    uri = f"file:{resolved_db.as_posix()}?mode=ro"
    conn: sqlite3.Connection | None = None
    deadline = time.monotonic() + timeout_seconds
    timed_out = False

    def _progress_handler() -> int:
        nonlocal timed_out
        if time.monotonic() > deadline:
            timed_out = True
            return 1
        return 0

    try:
        conn = sqlite3.connect(uri, uri=True)
        # Layer 3: Kernel-level read-only SQLite authorizer
        conn.set_authorizer(_readonly_authorizer)
        conn.set_progress_handler(_progress_handler, 10_000)

        cursor = conn.cursor()
        cursor.execute(guard_res.normalized_sql)
        columns = tuple(str(col[0]) for col in (cursor.description or ()))

        # Fetch max_rows + 1 to detect row-cap truncation accurately
        fetched = cursor.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        if truncated:
            fetched = fetched[:max_rows]

        rows = tuple(tuple(row) for row in fetched)
        return ExecutionResult(
            ok=True,
            columns=columns,
            rows=rows,
            truncated=truncated,
            timed_out=False,
            guard_rejected=False,
            error=None,
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )
    except sqlite3.OperationalError as exc:
        if timed_out or "interrupted" in str(exc).lower():
            return ExecutionResult(
                ok=False,
                timed_out=True,
                error=f"Query timed out after {timeout_seconds:.2f}s",
                latency_ms=(time.perf_counter() - start) * 1000.0,
            )
        return ExecutionResult(
            ok=False,
            error=f"SQLite execution error: {exc}",
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )
    except sqlite3.DatabaseError as exc:
        return ExecutionResult(
            ok=False,
            guard_rejected="not authorized" in str(exc).lower(),
            error=f"SQLite database error: {exc}",
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )
    except sqlite3.Error as exc:
        return ExecutionResult(
            ok=False,
            error=f"SQLite error: {exc}",
            latency_ms=(time.perf_counter() - start) * 1000.0,
        )
    finally:
        if conn is not None:
            conn.set_progress_handler(None, 0)
            conn.set_authorizer(None)
            conn.close()


def _worker_execute(task: tuple[str, str, float, int]) -> ExecutionResult:
    """Top-level picklable worker function for ProcessPoolExecutor isolation."""
    db_path_str, sql, timeout_seconds, max_rows = task
    return execute_sql(
        db_path=db_path_str,
        sql=sql,
        timeout_seconds=timeout_seconds,
        max_rows=max_rows,
    )


def execute_batch(
    tasks: list[tuple[Path, str]],
    timeout_seconds: float = 5.0,
    max_rows: int = 1000,
    max_workers: int = 4,
) -> list[ExecutionResult]:
    """Execute a batch of (db_path, sql) queries in isolated parallel worker processes."""
    if not tasks:
        return []
    if max_workers <= 1 or len(tasks) == 1:
        return [
            execute_sql(db_path, sql, timeout_seconds=timeout_seconds, max_rows=max_rows)
            for db_path, sql in tasks
        ]

    payloads = [(str(db_path), sql, timeout_seconds, max_rows) for db_path, sql in tasks]
    hard_timeout = timeout_seconds + 3.0
    results: list[ExecutionResult] = []

    with ProcessPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
        futures = [pool.submit(_worker_execute, payload) for payload in payloads]
        for fut in futures:
            try:
                results.append(fut.result(timeout=hard_timeout))
            except FuturesTimeoutError:
                fut.cancel()
                results.append(
                    ExecutionResult(
                        ok=False,
                        timed_out=True,
                        error=f"Isolated worker hard timeout after {hard_timeout:.2f}s",
                        latency_ms=hard_timeout * 1000.0,
                    )
                )
            except Exception as exc:
                results.append(
                    ExecutionResult(
                        ok=False,
                        error=f"Isolated worker failure: {exc}",
                    )
                )
    return results
