"""Evaluation metrics, SQL operation taxonomy, and bootstrap confidence intervals (PRD §8)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sqlglot
from sqlglot import exp

from t2s.agent.prompts import parse_model_output
from t2s.data.validate import classify_sql_difficulty
from t2s.sql.compare import GoldExecutionCache, compare_execution_results
from t2s.sql.executor import ExecutionResult, execute_sql


@dataclass(frozen=True)
class ExampleEvalRecord:
    """Per-example evaluation outcome."""

    row_id: str
    db_id: str
    difficulty: str
    sql_ops: tuple[str, ...]
    gold_sql: str
    pred_sql: str | None
    valid_format: bool
    valid_sql: bool
    execution_match: bool
    exact_set_match: bool
    latency_ms: float
    completion_tokens: int
    error: str | None = None


def detect_sql_operations(sql: str) -> tuple[str, ...]:
    """Identify SQL operation families (join, aggregation, nested, group_by, order_by, set_op)."""
    ops: list[str] = []
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.ParseError:
        return ("parse_error",)

    if tree.find(exp.Join) is not None:
        ops.append("join")
    if tree.find(exp.AggFunc) is not None:
        ops.append("aggregation")
    if tree.find(exp.Subquery) is not None:
        ops.append("nested")
    if tree.find(exp.Group) is not None:
        ops.append("group_by")
    if tree.find(exp.Order) is not None:
        ops.append("order_by")
    if (
        tree.find(exp.Union) is not None
        or tree.find(exp.Intersect) is not None
        or tree.find(exp.Except) is not None
    ):
        ops.append("set_op")
    if not ops:
        ops.append("simple_select")
    return tuple(ops)


def canonicalize_sql_ast(sql: str) -> str | None:
    """Normalize SQL into canonical lowercase SQLite form for exact-set-match approximation."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
        return tree.sql(dialect="sqlite").strip().lower()
    except sqlglot.errors.ParseError:
        return None


def evaluate_predictions(
    rows: list[dict[str, Any]],
    completions: list[str],
    sqlite_dir: Path,
    latencies_ms: list[float] | None = None,
    completion_tokens: list[int] | None = None,
    gold_cache: GoldExecutionCache | None = None,
    timeout_seconds: float = 5.0,
    max_rows: int = 1000,
    float_tol: float = 1e-6,
) -> list[ExampleEvalRecord]:
    """Evaluate model completions using the EXACT same comparator as GRPO reward (PRD §9.2)."""
    n = len(rows)
    if len(completions) != n:
        raise ValueError(f"rows ({n}) and completions ({len(completions)}) lengths must match")

    cache = gold_cache or GoldExecutionCache(timeout_seconds=timeout_seconds, max_rows=max_rows)
    lats = latencies_ms if latencies_ms is not None else [0.0] * n
    toks = (
        completion_tokens
        if completion_tokens is not None
        else [len(c.split()) for c in completions]
    )

    records: list[ExampleEvalRecord] = []
    for idx in range(n):
        row = rows[idx]
        db_id = str(row["db_id"])
        gold_sql = str(row["query"])
        db_path = sqlite_dir / db_id / f"{db_id}.sqlite"
        difficulty = str(row.get("difficulty") or classify_sql_difficulty(gold_sql))
        sql_ops = detect_sql_operations(gold_sql)

        parsed = parse_model_output(completions[idx])
        if not parsed.is_valid_format or parsed.sql is None:
            records.append(
                ExampleEvalRecord(
                    row_id=str(row.get("row_id", f"row_{idx}")),
                    db_id=db_id,
                    difficulty=difficulty,
                    sql_ops=sql_ops,
                    gold_sql=gold_sql,
                    pred_sql=None,
                    valid_format=False,
                    valid_sql=False,
                    execution_match=False,
                    exact_set_match=False,
                    latency_ms=float(lats[idx]),
                    completion_tokens=int(toks[idx]),
                    error=parsed.error,
                )
            )
            continue

        pred_res: ExecutionResult = execute_sql(
            db_path=db_path,
            sql=parsed.sql,
            timeout_seconds=timeout_seconds,
            max_rows=max_rows,
        )
        gold_res = cache.get_or_execute(db_id=db_id, db_path=db_path, gold_sql=gold_sql)
        ex_match = compare_execution_results(
            pred_res, gold_res, gold_sql=gold_sql, float_tol=float_tol
        )

        pred_canon = canonicalize_sql_ast(parsed.sql)
        gold_canon = canonicalize_sql_ast(gold_sql)
        exact_match = pred_canon is not None and gold_canon is not None and pred_canon == gold_canon

        records.append(
            ExampleEvalRecord(
                row_id=str(row.get("row_id", f"row_{idx}")),
                db_id=db_id,
                difficulty=difficulty,
                sql_ops=sql_ops,
                gold_sql=gold_sql,
                pred_sql=parsed.sql,
                valid_format=True,
                valid_sql=pred_res.ok,
                execution_match=ex_match,
                exact_set_match=exact_match,
                latency_ms=float(lats[idx]) + pred_res.latency_ms,
                completion_tokens=int(toks[idx]),
                error=pred_res.error,
            )
        )
    return records


def bootstrap_ci(
    indicators: list[float],
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute mean and percentile bootstrap confidence interval."""
    if not indicators:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    arr = np.asarray(indicators, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = arr[indices].mean(axis=1)
    alpha = (1.0 - confidence_level) / 2.0
    low, high = np.percentile(means, [alpha * 100.0, (1.0 - alpha) * 100.0])
    return {
        "mean": float(arr.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
    }


def paired_bootstrap_significance(
    scores_a: list[float],
    scores_b: list[float],
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap test for delta = mean(B) - mean(A) (PRD §8)."""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValueError("scores_a and scores_b must be non-empty with identical lengths")
    diffs = np.asarray(scores_b, dtype=np.float64) - np.asarray(scores_a, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
    boot_deltas = diffs[indices].mean(axis=1)
    alpha = (1.0 - confidence_level) / 2.0
    low, high = np.percentile(boot_deltas, [alpha * 100.0, (1.0 - alpha) * 100.0])
    # Two-sided p-value: fraction crossing zero
    p_pos = float(np.mean(boot_deltas <= 0.0))
    p_neg = float(np.mean(boot_deltas >= 0.0))
    p_value = min(1.0, 2.0 * min(p_pos, p_neg))
    significant = bool(low > 0.0 or high < 0.0)
    return {
        "delta_mean": float(diffs.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "p_value": p_value,
        "is_significant": significant,
    }


def summarize_evaluation(
    records: list[ExampleEvalRecord],
    n_resamples: int = 2000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute aggregate metrics, 95% bootstrap CI, and breakdowns by difficulty, db, and SQL op."""
    n = len(records)
    if n == 0:
        return {"count": 0, "ex": 0.0, "exact_set_match": 0.0, "valid_sql_rate": 0.0}

    ex_vals = [1.0 if r.execution_match else 0.0 for r in records]
    em_vals = [1.0 if r.exact_set_match else 0.0 for r in records]
    valid_vals = [1.0 if r.valid_sql else 0.0 for r in records]
    fmt_vals = [1.0 if r.valid_format else 0.0 for r in records]
    lats = np.asarray([r.latency_ms for r in records], dtype=np.float64)
    toks = np.asarray([r.completion_tokens for r in records], dtype=np.float64)

    by_difficulty: dict[str, list[ExampleEvalRecord]] = defaultdict(list)
    by_db: dict[str, list[ExampleEvalRecord]] = defaultdict(list)
    by_op: dict[str, list[ExampleEvalRecord]] = defaultdict(list)
    for rec in records:
        by_difficulty[rec.difficulty].append(rec)
        by_db[rec.db_id].append(rec)
        for op in rec.sql_ops:
            by_op[op].append(rec)

    def _bucket_stats(grouped: dict[str, list[ExampleEvalRecord]]) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for key in sorted(grouped):
            items = grouped[key]
            out[key] = {
                "count": float(len(items)),
                "ex": sum(1.0 for x in items if x.execution_match) / len(items),
                "valid_sql_rate": sum(1.0 for x in items if x.valid_sql) / len(items),
            }
        return out

    return {
        "count": n,
        "ex": bootstrap_ci(
            ex_vals, n_resamples=n_resamples, confidence_level=confidence_level, seed=seed
        ),
        "exact_set_match": bootstrap_ci(
            em_vals, n_resamples=n_resamples, confidence_level=confidence_level, seed=seed
        ),
        "valid_sql_rate": float(np.mean(valid_vals)),
        "valid_format_rate": float(np.mean(fmt_vals)),
        "latency_ms": {
            "mean": float(np.mean(lats)),
            "p50": float(np.percentile(lats, 50)),
            "p95": float(np.percentile(lats, 95)),
        },
        "tokens_per_answer": {
            "mean": float(np.mean(toks)),
            "p50": float(np.percentile(toks, 50)),
            "p95": float(np.percentile(toks, 95)),
        },
        "by_difficulty": _bucket_stats(by_difficulty),
        "by_database": _bucket_stats(by_db),
        "by_operation": _bucket_stats(by_op),
    }
