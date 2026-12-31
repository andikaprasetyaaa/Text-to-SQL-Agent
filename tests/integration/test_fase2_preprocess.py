"""Integration tests for Fase 2 preprocessed versioned Parquet and zero db_id leakage."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from t2s.agent.prompts import parse_model_output
from t2s.config import load_data_config


@pytest.mark.skipif(
    not Path("data/processed/v1/metadata.json").is_file(),
    reason="Processed Parquet dataset is gitignored and not present in CI",
)
def test_fase2_parquet_zero_leakage_and_no_truncated_sql() -> None:
    """Quality Gate Fase 2: zero db_id leakage across train-val-test and intact gold SQL."""
    cfg = load_data_config(Path("configs/data.yaml"))
    out_dir = cfg.paths.processed_dir / cfg.dataset_version
    meta = json.loads((out_dir / "metadata.json").read_text(encoding="utf-8"))

    assert meta["zero_db_leakage_verified"] is True
    train_dbs = set(meta["train_db_ids"])
    val_dbs = set(meta["val_db_ids"])
    test_dbs = set(meta["test_db_ids"])
    assert not (train_dbs & val_dbs)
    assert not (train_dbs & test_dbs)
    assert not (val_dbs & test_dbs)

    # Verify directly from Parquet files
    train_tbl = pq.read_table(out_dir / "train.parquet")
    val_tbl = pq.read_table(out_dir / "val.parquet")
    full_tbl = pq.read_table(out_dir / "train_val_full.parquet")
    test_tbl = pq.read_table(out_dir / "test.parquet")

    assert set(train_tbl["db_id"].to_pylist()) == train_dbs
    assert set(val_tbl["db_id"].to_pylist()) == val_dbs
    assert set(test_tbl["db_id"].to_pylist()) == test_dbs
    assert len(full_tbl) == len(train_tbl) + len(val_tbl)

    # Verify every SFT target parses cleanly and preserves exact gold SQL verbatim
    for query, sft_target in zip(
        full_tbl["query"].to_pylist()[:200],
        full_tbl["sft_target"].to_pylist()[:200],
        strict=True,
    ):
        parsed = parse_model_output(sft_target)
        assert parsed.is_valid_format is True
        assert parsed.think == ""
        assert parsed.sql == query
