"""Execution-based GRPO reward computation (PRD §5.3, §9.2)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from t2s.agent.prompts import parse_model_output
from t2s.sql.compare import GoldExecutionCache, compare_execution_results
from t2s.sql.executor import ExecutionResult, execute_batch, execute_sql


@dataclass(frozen=True)
class RewardResult:
    """Detailed execution reward output for a single completion."""

    reward: float
    reason: str
    extracted_sql: str | None = None
    exec_result: ExecutionResult | None = None


def _extract_completion_text(completion: Any) -> str:
    """Extract raw assistant completion text from TRL string or chat-message list."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict) and "content" in last:
            return str(last["content"])
    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"])
    return str(completion)


def score_completion(
    completion: Any,
    db_id: str,
    db_path: Path,
    gold_sql: str,
    gold_cache: GoldExecutionCache | None = None,
    timeout_seconds: float = 5.0,
    max_rows: int = 1000,
    float_tol: float = 1e-6,
    reward_exact: float = 1.0,
    reward_executable_wrong: float = 0.1,
    reward_error: float = 0.0,
) -> RewardResult:
    """Compute strictly PRD §5.3 execution reward (1.0 / 0.1 / 0.0) for one completion."""
    text = _extract_completion_text(completion)
    parsed = parse_model_output(text)
    if not parsed.is_valid_format or parsed.sql is None:
        return RewardResult(reward=reward_error, reason=f"invalid_format: {parsed.error}")

    pred_res = execute_sql(
        db_path=db_path,
        sql=parsed.sql,
        timeout_seconds=timeout_seconds,
        max_rows=max_rows,
    )
    if not pred_res.ok:
        if pred_res.guard_rejected:
            reason = f"forbidden_sql: {pred_res.error}"
        elif pred_res.timed_out:
            reason = f"timeout: {pred_res.error}"
        else:
            reason = f"exec_error: {pred_res.error}"
        return RewardResult(
            reward=reward_error,
            reason=reason,
            extracted_sql=parsed.sql,
            exec_result=pred_res,
        )

    if gold_cache is not None:
        gold_res = gold_cache.get_or_execute(db_id=db_id, db_path=db_path, gold_sql=gold_sql)
    else:
        gold_res = execute_sql(
            db_path=db_path,
            sql=gold_sql,
            timeout_seconds=timeout_seconds,
            max_rows=max_rows,
        )

    if compare_execution_results(pred_res, gold_res, gold_sql=gold_sql, float_tol=float_tol):
        return RewardResult(
            reward=reward_exact,
            reason="exact_exec_match",
            extracted_sql=parsed.sql,
            exec_result=pred_res,
        )

    return RewardResult(
        reward=reward_executable_wrong,
        reason="executable_wrong_result",
        extracted_sql=parsed.sql,
        exec_result=pred_res,
    )


def score_completions_batch(
    completions: list[Any],
    db_ids: list[str],
    gold_sqls: list[str],
    sqlite_dir: Path,
    gold_cache: GoldExecutionCache | None = None,
    timeout_seconds: float = 5.0,
    max_rows: int = 1000,
    float_tol: float = 1e-6,
    max_workers: int = 4,
    reward_exact: float = 1.0,
    reward_executable_wrong: float = 0.1,
    reward_error: float = 0.0,
) -> list[RewardResult]:
    """Batch-score completions using isolated parallel SQL execution and gold caching."""
    n = len(completions)
    if len(db_ids) != n or len(gold_sqls) != n:
        raise ValueError("completions, db_ids, and gold_sqls must have identical lengths")

    cache = gold_cache or GoldExecutionCache(timeout_seconds=timeout_seconds, max_rows=max_rows)
    results: list[RewardResult | None] = [None] * n
    exec_indices: list[int] = []
    exec_tasks: list[tuple[Path, str]] = []
    extracted_sqls: list[str | None] = [None] * n

    for idx in range(n):
        text = _extract_completion_text(completions[idx])
        parsed = parse_model_output(text)
        if not parsed.is_valid_format or parsed.sql is None:
            results[idx] = RewardResult(
                reward=reward_error,
                reason=f"invalid_format: {parsed.error}",
            )
            continue
        db_path = sqlite_dir / db_ids[idx] / f"{db_ids[idx]}.sqlite"
        extracted_sqls[idx] = parsed.sql
        exec_indices.append(idx)
        exec_tasks.append((db_path, parsed.sql))

    if exec_tasks:
        pred_results = execute_batch(
            exec_tasks,
            timeout_seconds=timeout_seconds,
            max_rows=max_rows,
            max_workers=max_workers,
        )
        for idx, pred_res in zip(exec_indices, pred_results, strict=True):
            sql = extracted_sqls[idx]
            if not pred_res.ok:
                if pred_res.guard_rejected:
                    reason = f"forbidden_sql: {pred_res.error}"
                elif pred_res.timed_out:
                    reason = f"timeout: {pred_res.error}"
                else:
                    reason = f"exec_error: {pred_res.error}"
                results[idx] = RewardResult(
                    reward=reward_error,
                    reason=reason,
                    extracted_sql=sql,
                    exec_result=pred_res,
                )
                continue

            db_id = db_ids[idx]
            db_path = sqlite_dir / db_id / f"{db_id}.sqlite"
            gold_sql = gold_sqls[idx]
            gold_res = cache.get_or_execute(db_id=db_id, db_path=db_path, gold_sql=gold_sql)

            if compare_execution_results(
                pred_res, gold_res, gold_sql=gold_sql, float_tol=float_tol
            ):
                results[idx] = RewardResult(
                    reward=reward_exact,
                    reason="exact_exec_match",
                    extracted_sql=sql,
                    exec_result=pred_res,
                )
            else:
                results[idx] = RewardResult(
                    reward=reward_executable_wrong,
                    reason="executable_wrong_result",
                    extracted_sql=sql,
                    exec_result=pred_res,
                )

    return [r for r in results if r is not None]


def make_grpo_reward_func(
    sqlite_dir: Path,
    gold_cache: GoldExecutionCache | None = None,
    timeout_seconds: float = 5.0,
    max_rows: int = 1000,
    float_tol: float = 1e-6,
    max_workers: int = 4,
    reward_exact: float = 1.0,
    reward_executable_wrong: float = 0.1,
    reward_error: float = 0.0,
) -> Callable[..., list[float]]:
    """Build a TRL GRPOTrainer-compatible execution reward function (PRD §5.3)."""
    cache = gold_cache or GoldExecutionCache(timeout_seconds=timeout_seconds, max_rows=max_rows)

    def execution_reward_func(
        completions: list[Any],
        db_id: list[str],
        query: list[str],
        **kwargs: Any,
    ) -> list[float]:
        del kwargs
        scored = score_completions_batch(
            completions=completions,
            db_ids=db_id,
            gold_sqls=query,
            sqlite_dir=sqlite_dir,
            gold_cache=cache,
            timeout_seconds=timeout_seconds,
            max_rows=max_rows,
            float_tol=float_tol,
            max_workers=max_workers,
            reward_exact=reward_exact,
            reward_executable_wrong=reward_executable_wrong,
            reward_error=reward_error,
        )
        return [item.reward for item in scored]

    return execution_reward_func
