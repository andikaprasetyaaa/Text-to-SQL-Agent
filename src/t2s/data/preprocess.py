"""Preprocessing pipeline: safe normalization, DDL serialization, prompt formatting, Parquet."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from t2s.agent.prompts import (
    PROMPT_TEMPLATE_VERSION,
    SYSTEM_PROMPT,
    build_chat_messages,
    build_user_prompt,
    format_sft_target,
)
from t2s.config import DataConfig
from t2s.data.eda import load_audited_rows
from t2s.data.ingest import sha256_file
from t2s.data.split import assert_no_db_leakage, split_by_db_id
from t2s.data.validate import AuditedRow, classify_sql_difficulty
from t2s.logging import get_git_commit, get_logger
from t2s.schema.retriever import approx_token_len, retrieve_and_fit_schema
from t2s.schema.serializer import DatabaseSchema, introspect_sqlite_schema

logger = get_logger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_question_text(question: str) -> str:
    """Normalize Indonesian question text safely without ever touching SQL literals (PRD §3.3)."""
    nfc = unicodedata.normalize("NFC", question)
    collapsed = _WHITESPACE_RE.sub(" ", nfc).strip()
    return collapsed


def _build_processed_record(
    row: AuditedRow,
    assigned_split: str,
    schema: DatabaseSchema,
    max_seq_length: int,
    sample_values_per_column: int,
) -> dict[str, Any]:
    """Build one preprocessed training/eval row while NEVER truncating target SQL."""
    norm_question = normalize_question_text(row.question)
    # Target SQL is kept strictly untouched (only outer whitespace trimmed for target block)
    target_sql = row.query_final.strip()
    sft_target = format_sft_target(target_sql)

    # Reserve exact budget for system prompt, question, template scaffolding, and FULL target SQL
    fixed_overhead = (
        approx_token_len(SYSTEM_PROMPT)
        + approx_token_len(norm_question)
        + approx_token_len(sft_target)
        + 96
    )
    max_schema_tokens = max(128, max_seq_length - fixed_overhead)

    # Protect gold SQL identifiers during training preprocessing only (never during test!)
    protected_sql = target_sql if assigned_split != "test" else None
    schema_res = retrieve_and_fit_schema(
        schema=schema,
        question=norm_question,
        max_schema_tokens=max_schema_tokens,
        initial_samples_per_column=sample_values_per_column,
        protected_sql=protected_sql,
    )

    user_prompt = build_user_prompt(norm_question, schema_res.ddl, row.db_id)
    messages = build_chat_messages(norm_question, schema_res.ddl, row.db_id)

    # Hard invariant: target SQL MUST appear verbatim inside sft_target (never truncated!)
    if target_sql not in sft_target:
        raise AssertionError(f"Target SQL was unexpectedly modified for {row.row_id}")

    est_total_tokens = (
        approx_token_len(SYSTEM_PROMPT)
        + approx_token_len(user_prompt)
        + approx_token_len(sft_target)
    )

    return {
        "row_id": row.row_id,
        "source_split": row.source_split,
        "split": assigned_split,
        "raw_index": row.raw_index,
        "db_id": row.db_id,
        "question": norm_question,
        "question_raw": row.question,
        "query": target_sql,
        "status": row.status,
        "training_eligibility": row.training_eligibility,
        "is_grpo_eligible": row.training_eligibility == "sft+grpo",
        "was_repaired": row.status == "repaired",
        "difficulty": classify_sql_difficulty(target_sql),
        "schema_ddl": schema_res.ddl,
        "truncation_stage": schema_res.truncation_stage,
        "sample_values_used": schema_res.sample_values_used,
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": user_prompt,
        "messages_json": json.dumps(messages, ensure_ascii=False),
        "sft_target": sft_target,
        "est_total_tokens": est_total_tokens,
    }


def _write_parquet(records: list[dict[str, Any]], output_path: Path) -> str:
    """Write list of dicts to Parquet and return its SHA-256 digest."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(records)
    pq.write_table(table, output_path, compression="snappy")
    return sha256_file(output_path)


def run_preprocessing(data_cfg: DataConfig) -> dict[str, Any]:
    """Execute full Fase 2 preprocessing: DDL serialization, grouped split, versioned Parquet."""
    rows = load_audited_rows(data_cfg.paths.validated_dir)
    split_res = split_by_db_id(
        rows,
        val_ratio=data_cfg.split.val_ratio,
        seed=data_cfg.seed,
    )
    assert_no_db_leakage(split_res.train_db_ids, split_res.val_db_ids, split_res.test_db_ids)

    # Introspect every SQLite schema once and cache in memory
    unique_db_ids = sorted({r.db_id for r in rows})
    schema_cache: dict[str, DatabaseSchema] = {}
    for db_id in unique_db_ids:
        db_path = data_cfg.paths.sqlite_dir / db_id / f"{db_id}.sqlite"
        schema_cache[db_id] = introspect_sqlite_schema(
            db_path=db_path,
            db_id=db_id,
            sample_values_per_column=data_cfg.preprocessing.sample_values_per_column,
        )

    max_seq_len = data_cfg.preprocessing.max_seq_length
    samples_per_col = data_cfg.preprocessing.sample_values_per_column

    train_records = [
        _build_processed_record(r, "train", schema_cache[r.db_id], max_seq_len, samples_per_col)
        for r in split_res.train
    ]
    val_records = [
        _build_processed_record(r, "val", schema_cache[r.db_id], max_seq_len, samples_per_col)
        for r in split_res.val
    ]
    train_val_full_records = train_records + val_records
    test_records = [
        _build_processed_record(r, "test", schema_cache[r.db_id], max_seq_len, samples_per_col)
        for r in split_res.test
    ]
    quarantined_records = [
        _build_processed_record(
            r, "quarantined", schema_cache[r.db_id], max_seq_len, samples_per_col
        )
        for r in split_res.quarantined
    ]
    all_records = train_records + val_records + test_records + quarantined_records

    if len(all_records) != len(rows):
        raise AssertionError(
            f"Preprocessed row count {len(all_records)} != raw audited row count {len(rows)}"
        )

    out_dir = data_cfg.paths.processed_dir / data_cfg.dataset_version
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_checksums = {
        "train.parquet": _write_parquet(train_records, out_dir / "train.parquet"),
        "val.parquet": _write_parquet(val_records, out_dir / "val.parquet"),
        "train_val_full.parquet": _write_parquet(
            train_val_full_records, out_dir / "train_val_full.parquet"
        ),
        "test.parquet": _write_parquet(test_records, out_dir / "test.parquet"),
        "all_accounted.parquet": _write_parquet(all_records, out_dir / "all_accounted.parquet"),
    }

    truncation_counts = dict(Counter(r["truncation_stage"] for r in all_records))
    val_actual_ratio = len(val_records) / len(train_val_full_records)

    metadata: dict[str, Any] = {
        "dataset_version": data_cfg.dataset_version,
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": get_git_commit(),
        "seed": data_cfg.seed,
        "max_seq_length": max_seq_len,
        "sample_values_per_column": samples_per_col,
        "counts": {
            "total_accounted": len(all_records),
            "train": len(train_records),
            "val": len(val_records),
            "train_val_full": len(train_val_full_records),
            "test": len(test_records),
            "quarantined": len(quarantined_records),
            "train_grpo_eligible": sum(1 for r in train_records if r["is_grpo_eligible"]),
            "val_grpo_eligible": sum(1 for r in val_records if r["is_grpo_eligible"]),
            "train_val_full_grpo_eligible": sum(
                1 for r in train_val_full_records if r["is_grpo_eligible"]
            ),
        },
        "val_ratio_target": data_cfg.split.val_ratio,
        "val_ratio_actual": round(val_actual_ratio, 4),
        "db_counts": {
            "train": len(split_res.train_db_ids),
            "val": len(split_res.val_db_ids),
            "test": len(split_res.test_db_ids),
        },
        "zero_db_leakage_verified": True,
        "train_db_ids": sorted(split_res.train_db_ids),
        "val_db_ids": sorted(split_res.val_db_ids),
        "test_db_ids": sorted(split_res.test_db_ids),
        "truncation_stage_counts": truncation_counts,
        "parquet_sha256": parquet_checksums,
    }

    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "preprocessing_completed",
        output_dir=str(out_dir),
        counts=metadata["counts"],
        val_ratio_actual=metadata["val_ratio_actual"],
        truncation_stage_counts=truncation_counts,
    )
    return metadata
