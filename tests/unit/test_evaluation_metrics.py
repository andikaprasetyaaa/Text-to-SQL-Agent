"""Unit tests for evaluation metrics, SQL operation taxonomy, and bootstrap significance."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from t2s.agent.prompts import format_sft_target
from t2s.evaluation.metrics import (
    bootstrap_ci,
    detect_sql_operations,
    evaluate_predictions,
    paired_bootstrap_significance,
    summarize_evaluation,
)


def _make_eval_db(tmp_path: Path) -> Path:
    sqlite_dir = tmp_path / "dbs"
    db_path = sqlite_dir / "shop" / "shop.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE products (id INT, name TEXT, price REAL)")
    conn.executemany(
        "INSERT INTO products VALUES (?, ?, ?)",
        [(1, "Buku", 50.0), (2, "Pena", 10.0), (3, "Tas", 120.0)],
    )
    conn.commit()
    conn.close()
    return sqlite_dir


def test_evaluate_predictions_and_summary_breakdowns(tmp_path: Path) -> None:
    """Evaluation must reuse canonical SQL comparator and report EX, valid SQL, and breakdowns."""
    sqlite_dir = _make_eval_db(tmp_path)
    rows = [
        {
            "row_id": "e1",
            "db_id": "shop",
            "query": "SELECT count(*) FROM products",
            "difficulty": "easy",
        },
        {
            "row_id": "e2",
            "db_id": "shop",
            "query": "SELECT name FROM products ORDER BY price DESC LIMIT 1",
            "difficulty": "medium",
        },
        {
            "row_id": "e3",
            "db_id": "shop",
            "query": "SELECT max(price) FROM products",
            "difficulty": "easy",
        },
    ]
    completions = [
        format_sft_target("SELECT count(*) FROM products"),  # exact + EX match
        format_sft_target("SELECT name FROM products ORDER BY price ASC LIMIT 1"),  # valid, wrong
        "invalid format without think block",  # format error
    ]
    records = evaluate_predictions(rows, completions, sqlite_dir)
    summary = summarize_evaluation(records, n_resamples=300, seed=42)

    assert summary["count"] == 3
    assert summary["ex"]["mean"] == pytest.approx(1 / 3)
    assert summary["valid_sql_rate"] == pytest.approx(2 / 3)
    assert summary["valid_format_rate"] == pytest.approx(2 / 3)
    assert "easy" in summary["by_difficulty"]
    assert "aggregation" in summary["by_operation"]


def test_bootstrap_ci_and_paired_significance() -> None:
    """Bootstrap CI and paired significance test must distinguish clear vs null improvements."""
    ci = bootstrap_ci([1.0, 1.0, 1.0, 0.0, 0.0], n_resamples=500, seed=42)
    assert 0.0 <= ci["ci_low"] <= ci["mean"] <= ci["ci_high"] <= 1.0

    # Clear improvement: 0% -> 100% over 30 items
    sig = paired_bootstrap_significance([0.0] * 30, [1.0] * 30, n_resamples=500, seed=42)
    assert sig["is_significant"] is True
    assert sig["delta_mean"] == pytest.approx(1.0)

    # Identical scores -> not significant
    no_sig = paired_bootstrap_significance(
        [1.0, 0.0] * 15, [1.0, 0.0] * 15, n_resamples=500, seed=42
    )
    assert no_sig["is_significant"] is False


def test_detect_sql_operations() -> None:
    """SQL operation detector must classify JOIN, aggregation, nested, and simple queries."""
    assert "simple_select" in detect_sql_operations("SELECT name FROM t")
    ops = detect_sql_operations(
        "SELECT T1.name, count(*) FROM a AS T1 JOIN b AS T2 ON T1.id = T2.id "
        "WHERE T1.x IN (SELECT y FROM c) GROUP BY T1.name ORDER BY count(*) DESC"
    )
    assert {"join", "aggregation", "nested", "group_by", "order_by"}.issubset(set(ops))


def test_render_model_selection_report_formats_winner_and_estimates() -> None:
    """Bake-off Markdown renderer must emit winner table and Fase 6/7 compute estimates."""
    from t2s.training.bakeoff import render_model_selection_report

    payload = {
        "dataset_version": "v1",
        "git_commit": "abc123",
        "gpu_name": "Tesla T4",
        "gpu_total_vram_gb": 15.0,
        "val_rows_evaluated": 100,
        "short_sft_steps": 30,
        "short_sft_train_samples": 480,
        "candidates": [
            {
                "name": "qwen3.5-4b",
                "hf_repo": "Qwen/Qwen3.5-4B",
                "role": "Primary",
                "license": "apache-2.0",
                "skipped": False,
                "zero_shot": {
                    "ex_mean": 0.42,
                    "valid_sql_rate": 0.85,
                    "peak_vram_gb": 4.2,
                },
                "short_sft": {
                    "ex_mean": 0.68,
                    "valid_sql_rate": 0.94,
                    "peak_vram_gb": 6.8,
                    "steps_per_minute": 8.0,
                },
            },
            {
                "name": "qwen3.5-9b",
                "hf_repo": "Qwen/Qwen3.5-9B",
                "role": "Optional",
                "license": "apache-2.0",
                "skipped": True,
                "skip_reason": "VRAM < 30 GiB",
            },
        ],
    }
    md = render_model_selection_report(payload)
    assert "Qwen/Qwen3.5-4B" in md
    assert "68.00%" in md
    assert "Fase 6 — SFT Penuh" in md
    assert "Fase 7 — GRPO Penuh" in md
