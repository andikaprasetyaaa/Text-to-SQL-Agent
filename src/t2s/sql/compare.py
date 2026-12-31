"""Canonical SQL execution result comparator and gold result cache (PRD §5.3, §9.2)."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import sqlglot

from t2s.sql.executor import ExecutionResult, execute_sql


def has_top_level_order_by(gold_sql: str) -> bool:
    """Return True iff the gold SQL statement has a top-level ORDER BY clause."""
    try:
        parsed = sqlglot.parse_one(gold_sql, read="sqlite")
    except sqlglot.errors.ParseError:
        return "order by" in gold_sql.lower()
    return parsed.args.get("order") is not None


def _is_number(value: Any) -> bool:
    """Return True for numeric SQLite cells (excluding bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _cells_equal(a: Any, b: Any, float_tol: float) -> bool:
    """Compare two SQLite cell values with explicit NULL and float tolerance 1e-6."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _is_number(a) and _is_number(b):
        fa = float(a)
        fb = float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        if math.isinf(fa) or math.isinf(fb):
            return fa == fb
        return abs(fa - fb) <= float_tol
    if isinstance(a, bytes) or isinstance(b, bytes):
        return isinstance(a, bytes) and isinstance(b, bytes) and a == b
    return str(a) == str(b)


def _rows_equal(row_a: tuple[Any, ...], row_b: tuple[Any, ...], float_tol: float) -> bool:
    """Return True if two rows have identical arity and cell-wise equality."""
    if len(row_a) != len(row_b):
        return False
    return all(_cells_equal(ca, cb, float_tol) for ca, cb in zip(row_a, row_b, strict=True))


def _non_numeric_signature(row: tuple[Any, ...]) -> tuple[Any, ...]:
    """Build an exact hashable signature for grouping rows before float-tolerant matching."""
    sig: list[Any] = []
    for cell in row:
        if cell is None:
            sig.append(("NULL",))
        elif isinstance(cell, bool):
            sig.append(("BOOL", cell))
        elif _is_number(cell):
            fval = float(cell)
            if math.isnan(fval) or math.isinf(fval):
                sig.append(("NUM_SPECIAL", str(fval)))
            else:
                # Coarse tag only so exact float tolerance matching avoids quantization edges
                sig.append(("NUM",))
        elif isinstance(cell, bytes):
            sig.append(("BYTES", cell))
        else:
            sig.append(("STR", str(cell)))
    return tuple(sig)


def _numeric_sort_key(row: tuple[Any, ...]) -> tuple[float, ...]:
    """Deterministic sort key over numeric positions for fast exact/tolerant bag matching."""
    nums: list[float] = []
    for cell in row:
        if _is_number(cell):
            fval = float(cell)
            nums.append(float("-inf") if math.isnan(fval) else fval)
    return tuple(nums)


def _multiset_rows_equal(
    rows_a: tuple[tuple[Any, ...], ...],
    rows_b: tuple[tuple[Any, ...], ...],
    float_tol: float,
) -> bool:
    """Compare two sequences of rows as multisets (bags) with exact 1e-6 float tolerance."""
    if len(rows_a) != len(rows_b):
        return False

    buckets_a: dict[tuple[Any, ...], list[tuple[Any, ...]]] = defaultdict(list)
    buckets_b: dict[tuple[Any, ...], list[tuple[Any, ...]]] = defaultdict(list)

    for row in rows_a:
        buckets_a[_non_numeric_signature(row)].append(row)
    for row in rows_b:
        buckets_b[_non_numeric_signature(row)].append(row)

    if buckets_a.keys() != buckets_b.keys():
        return False

    for sig, group_a in buckets_a.items():
        group_b = buckets_b[sig]
        if len(group_a) != len(group_b):
            return False

        # Fast path: no numeric columns -> exact match guaranteed by signature & bucket size
        if ("NUM",) not in sig:
            continue

        # Sort both buckets by numeric values; if sorted pairs match within float_tol, accept fast
        sorted_a = sorted(group_a, key=_numeric_sort_key)
        sorted_b = sorted(group_b, key=_numeric_sort_key)
        if all(_rows_equal(ra, rb, float_tol) for ra, rb in zip(sorted_a, sorted_b, strict=True)):
            continue

        # General fallback for ties across multiple float columns: greedy / bipartite matching
        used = [False] * len(sorted_b)
        for ra in sorted_a:
            matched = False
            for j, rb in enumerate(sorted_b):
                if not used[j] and _rows_equal(ra, rb, float_tol):
                    used[j] = True
                    matched = True
                    break
            if not matched:
                return False

    return True


def compare_execution_results(
    pred: ExecutionResult,
    gold: ExecutionResult,
    gold_sql: str,
    float_tol: float = 1e-6,
) -> bool:
    """Canonical result comparator shared by GRPO reward and evaluation metrics (PRD §5.3, §9.2).

    Rules:
    - Both executions must succeed (`ok=True`).
    - Row order matters iff `gold_sql` has a top-level `ORDER BY`; otherwise multiset comparison.
    - Float tolerance is `float_tol` (default `1e-6`).
    - `NULL` (`None`) is handled explicitly and never equals `""` or `0`.
    """
    if not pred.ok or not gold.ok:
        return False
    if len(pred.rows) != len(gold.rows):
        return False
    if len(pred.rows) == 0:
        return True

    if has_top_level_order_by(gold_sql):
        return all(
            _rows_equal(ra, rb, float_tol) for ra, rb in zip(pred.rows, gold.rows, strict=True)
        )
    return _multiset_rows_equal(pred.rows, gold.rows, float_tol)


class GoldExecutionCache:
    """In-memory (and optional disk-backed) cache for gold SQL execution results (PRD §5.3)."""

    def __init__(
        self,
        timeout_seconds: float = 5.0,
        max_rows: int = 1000,
    ) -> None:
        self._timeout_seconds = timeout_seconds
        self._max_rows = max_rows
        self._cache: dict[tuple[str, str], ExecutionResult] = {}

    def __len__(self) -> int:
        return len(self._cache)

    def get_or_execute(self, db_id: str, db_path: Path, gold_sql: str) -> ExecutionResult:
        """Return cached gold ExecutionResult or execute once and store."""
        key = (db_id, gold_sql.strip())
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        result = execute_sql(
            db_path=db_path,
            sql=gold_sql,
            timeout_seconds=self._timeout_seconds,
            max_rows=self._max_rows,
        )
        self._cache[key] = result
        return result

    def save_json(self, path: Path) -> None:
        """Persist cache to JSON for reuse across training/evaluation runs."""
        path.parent.mkdir(parents=True, exist_ok=True)
        serialized: list[dict[str, Any]] = []
        for (db_id, sql), res in self._cache.items():
            serialized.append(
                {
                    "db_id": db_id,
                    "gold_sql": sql,
                    "ok": res.ok,
                    "columns": list(res.columns),
                    "rows": [
                        [
                            {"__bytes__": cell.hex()} if isinstance(cell, bytes) else cell
                            for cell in row
                        ]
                        for row in res.rows
                    ],
                    "truncated": res.truncated,
                    "timed_out": res.timed_out,
                    "guard_rejected": res.guard_rejected,
                    "error": res.error,
                }
            )
        path.write_text(json.dumps(serialized, ensure_ascii=False), encoding="utf-8")

    def load_json(self, path: Path) -> int:
        """Load cached gold results from JSON and return count loaded."""
        if not path.is_file():
            return 0
        raw = json.loads(path.read_text(encoding="utf-8"))
        count = 0
        for item in raw:
            rows = tuple(
                tuple(
                    bytes.fromhex(cell["__bytes__"])
                    if isinstance(cell, dict) and "__bytes__" in cell
                    else cell
                    for cell in row
                )
                for row in item["rows"]
            )
            res = ExecutionResult(
                ok=bool(item["ok"]),
                columns=tuple(item["columns"]),
                rows=rows,
                truncated=bool(item["truncated"]),
                timed_out=bool(item["timed_out"]),
                guard_rejected=bool(item["guard_rejected"]),
                error=item["error"],
            )
            self._cache[(str(item["db_id"]), str(item["gold_sql"]))] = res
            count += 1
        return count
