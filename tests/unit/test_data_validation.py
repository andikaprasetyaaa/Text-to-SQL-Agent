"""Unit tests for Fase 1 data validation, translation audit, repair, and 100% row accounting."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError

from t2s.config import (
    AgentConfig,
    ComparisonConfig,
    DataConfig,
    DataPathsConfig,
    DriveConfig,
    EvalConfig,
    EvaluationConfig,
    ExecutorConfig,
    IDSpiderConfig,
    PreprocessingConfig,
    SpiderConfig,
    SplitConfig,
)
from t2s.data.ingest import sha256_file
from t2s.data.validate import (
    RawExample,
    audit_and_validate_dataset,
    classify_sql_difficulty,
    results_equivalent,
)


def _create_sample_db(sqlite_dir: Path, db_id: str) -> Path:
    """Create a tiny SQLite database for testing execution & repair audits."""
    db_path = sqlite_dir / db_id / f"{db_id}.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, hire_date TEXT)")
    conn.executemany(
        "INSERT INTO employees (id, name, hire_date) VALUES (?, ?, ?)",
        [
            (1, "Budi", "2010-10-23"),
            (2, "Siti", "2012-05-01"),
        ],
    )
    conn.commit()
    conn.close()
    return db_path


def _make_configs(tmp_path: Path) -> tuple[DataConfig, EvalConfig]:
    data_cfg = DataConfig(
        seed=42,
        dataset_version="v1-test",
        paths=DataPathsConfig(
            raw_dir=tmp_path / "raw",
            validated_dir=tmp_path / "validated",
            processed_dir=tmp_path / "processed",
            manifest_path=tmp_path / "manifest.json",
            sqlite_dir=tmp_path / "raw" / "spider" / "database",
            reports_dir=tmp_path / "reports",
        ),
        idspider=IDSpiderConfig(
            dataverse_base_url="https://example.invalid",
            doi="doi:10.0000/test",
            fallback_idspider_zip_url="https://example.invalid/id.zip",
            fallback_spider_questions_zip_url="https://example.invalid/en.zip",
        ),
        spider=SpiderConfig(
            hf_databases_repo="test/repo",
            official_github_repo="test/repo",
            spider_zip_urls=["https://example.invalid/spider.zip"],
        ),
        split=SplitConfig(val_ratio=0.1, group_by="db_id"),
        preprocessing=PreprocessingConfig(
            max_seq_length=4096,
            sample_values_per_column=3,
            manual_audit_sample_size=10,
        ),
        drive=DriveConfig(root_dir="/tmp/drive"),
    )
    eval_cfg = EvalConfig(
        seed=42,
        executor=ExecutorConfig(timeout_seconds=2.0, max_rows=100, max_workers=1),
        comparison=ComparisonConfig(float_tolerance=1e-6),
        evaluation=EvaluationConfig(
            bootstrap_resamples=100,
            confidence_level=0.95,
            error_analysis_min_failures=5,
            reload_verification_samples=5,
            ood_eval_questions=5,
        ),
        agent=AgentConfig(max_repair_attempts=2),
    )
    return data_cfg, eval_cfg


def test_raw_example_rejects_blank_fields() -> None:
    """Pydantic row schema must reject empty or whitespace-only question/query/db_id."""
    with pytest.raises(ValidationError):
        RawExample(question="   ", query="SELECT 1", db_id="db1")
    with pytest.raises(ValidationError):
        RawExample(question="Berapa?", query="", db_id="db1")


def test_audit_and_100pct_accounting_with_repair_and_quarantine(tmp_path: Path) -> None:
    """All statuses (sft+grpo, sft_only, repaired, quarantined, eval) must sum to 100% raw rows."""
    data_cfg, eval_cfg = _make_configs(tmp_path)
    _create_sample_db(data_cfg.paths.sqlite_dir, "hr_test")

    id_dir = data_cfg.paths.raw_dir / "idspider"
    en_dir = data_cfg.paths.raw_dir / "spider_en"
    id_dir.mkdir(parents=True, exist_ok=True)
    en_dir.mkdir(parents=True, exist_ok=True)

    train_id = [
        # 1. Valid non-empty -> sft+grpo
        {
            "db_id": "hr_test",
            "question": "Siapa semua karyawan?",
            "query": "SELECT name FROM employees",
        },
        # 2. Valid empty result -> sft_only
        {
            "db_id": "hr_test",
            "question": "Siapa yang bernama TidakAda?",
            "query": "SELECT name FROM employees WHERE name = 'TidakAda'",
        },
        # 3. Corrupted DD-MM-YYYY date literal -> repaired back to Spider ISO date
        {
            "db_id": "hr_test",
            "question": "Siapa masuk 23 Oktober 2010?",
            "query": "SELECT name FROM employees WHERE hire_date = '23-10-2010'",
        },
        # 4. Unrepairable broken SQL -> quarantined
        {
            "db_id": "hr_test",
            "question": "Query rusak",
            "query": "SELECT nonexistent_col FROM nonexistent_table",
        },
    ]
    train_en = [
        {
            "db_id": "hr_test",
            "question": "Who are all employees?",
            "query": "SELECT name FROM employees",
        },
        {
            "db_id": "hr_test",
            "question": "Who is named Nobody?",
            "query": "SELECT name FROM employees WHERE name = 'TidakAda'",
        },
        {
            "db_id": "hr_test",
            "question": "Who joined on 2010-10-23?",
            "query": "SELECT name FROM employees WHERE hire_date = '2010-10-23'",
        },
        {
            "db_id": "hr_test",
            "question": "Broken query",
            "query": "SELECT nonexistent_col FROM nonexistent_table",
        },
    ]
    dev_id = [
        {
            "db_id": "hr_test",
            "question": "Berapa jumlah karyawan?",
            "query": "SELECT COUNT(*) FROM employees",
        }
    ]

    (id_dir / "train.json").write_text(json.dumps(train_id), encoding="utf-8")
    (en_dir / "train.json").write_text(json.dumps(train_en), encoding="utf-8")
    (id_dir / "validation.json").write_text(json.dumps(dev_id), encoding="utf-8")
    (en_dir / "validation.json").write_text(json.dumps(dev_id), encoding="utf-8")

    audited, summary = audit_and_validate_dataset(data_cfg, eval_cfg)

    assert len(audited) == 5
    assert summary["accounting_100pct_ok"] is True
    assert summary["status_counts"] == {
        "sft+grpo": 1,
        "sft_only": 1,
        "repaired": 1,
        "quarantined": 1,
        "eval": 1,
    }
    repaired_row = audited[2]
    assert repaired_row.status == "repaired"
    assert repaired_row.translation_literal_corrupted is True
    assert repaired_row.query_final == "SELECT name FROM employees WHERE hire_date = '2010-10-23'"
    assert repaired_row.training_eligibility == "sft+grpo"
    assert audited[3].quarantine_reason is not None


def test_results_equivalent_and_difficulty_and_sha256(tmp_path: Path) -> None:
    """Verify helper equivalence, SQL difficulty classifier, and SHA-256 digest."""
    assert results_equivalent(
        [(1, 1.0000001), (2, None)], [(2, None), (1, 1.0)], "SELECT a, b FROM t"
    )
    assert not results_equivalent([(1,), (2,)], [(2,), (1,)], "SELECT a FROM t ORDER BY a")
    assert classify_sql_difficulty("SELECT count(*) FROM singer") == "easy"
    assert (
        classify_sql_difficulty(
            "SELECT T1.name FROM a AS T1 JOIN b AS T2 ON T1.id = T2.id "
            "WHERE T1.x IN (SELECT y FROM c) GROUP BY T1.name HAVING count(*) > 1 ORDER BY T1.name"
        )
        == "extra"
    )

    f = tmp_path / "sample.txt"
    f.write_text("hello", encoding="utf-8")
    assert sha256_file(f) == "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
