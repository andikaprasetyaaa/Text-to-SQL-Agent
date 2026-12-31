"""Quality Gate Fase 3: verify gold vs gold reward == 1.0 for 100% of GRPO-eligible rows."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from t2s.agent.prompts import format_sft_target
from t2s.config import load_data_config, load_eval_config
from t2s.rewards.execution_reward import score_completion
from t2s.sql.compare import GoldExecutionCache


@pytest.mark.skipif(
    not Path("data/processed/v1/train_val_full.parquet").is_file(),
    reason="Processed Parquet dataset is gitignored and not present in CI",
)
def test_fase3_gold_vs_gold_reward_is_one_for_all_grpo_rows() -> None:
    """PRD §11 Quality Gate Fase 3: Gold vs gold must score 1.0 for EVERY GRPO-eligible row."""
    data_cfg = load_data_config(Path("configs/data.yaml"))
    eval_cfg = load_eval_config(Path("configs/eval.yaml"))

    parquet_path = (
        data_cfg.paths.processed_dir / data_cfg.dataset_version / "train_val_full.parquet"
    )
    table = pq.read_table(parquet_path)
    records = table.to_pylist()
    grpo_rows = [r for r in records if r["is_grpo_eligible"]]
    assert len(grpo_rows) > 0

    cache = GoldExecutionCache(
        timeout_seconds=eval_cfg.executor.timeout_seconds,
        max_rows=eval_cfg.executor.max_rows,
    )
    failures: list[tuple[str, str, float, str]] = []

    for row in grpo_rows:
        db_id = str(row["db_id"])
        gold_sql = str(row["query"])
        db_path = data_cfg.paths.sqlite_dir / db_id / f"{db_id}.sqlite"
        completion = format_sft_target(gold_sql)
        res = score_completion(
            completion=completion,
            db_id=db_id,
            db_path=db_path,
            gold_sql=gold_sql,
            gold_cache=cache,
            timeout_seconds=eval_cfg.executor.timeout_seconds,
            max_rows=eval_cfg.executor.max_rows,
            float_tol=eval_cfg.comparison.float_tolerance,
        )
        if res.reward != 1.0:
            failures.append((str(row["row_id"]), db_id, res.reward, res.reason))

    assert not failures, (
        f"Gold vs gold failed on {len(failures)}/{len(grpo_rows)} GRPO rows! "
        f"First 10 failures: {failures[:10]}"
    )
