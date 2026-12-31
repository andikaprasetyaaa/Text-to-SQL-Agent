"""Unit tests for the 50-question OOD Indonesian benchmark and evaluation report generator."""

from __future__ import annotations

from pathlib import Path

from t2s.agent.prompts import format_sft_target
from t2s.evaluation.metrics import ExampleEvalRecord, summarize_evaluation
from t2s.evaluation.ood_benchmark import OOD_DB_ID, OOD_QUESTIONS_50, build_ood_benchmark
from t2s.evaluation.report import (
    build_error_analysis,
    classify_failure_category,
    render_final_evaluation_report,
    write_error_analysis_csv,
)
from t2s.rewards.execution_reward import score_completion
from t2s.sql.executor import execute_sql


def test_ood_benchmark_has_50_valid_questions_with_100pct_gold_reward(tmp_path: Path) -> None:
    """PRD §12: all 50 hand-crafted Indonesian OOD questions must execute and score 1.0 vs gold."""
    assert len(OOD_QUESTIONS_50) == 50
    sqlite_root, rows = build_ood_benchmark(tmp_path / "ood")
    assert len(rows) == 50
    assert (tmp_path / "ood" / "ood_50.parquet").is_file()

    db_path = sqlite_root / OOD_DB_ID / f"{OOD_DB_ID}.sqlite"
    assert db_path.is_file()

    for row in rows:
        gold_sql = str(row["query"])
        exec_res = execute_sql(db_path=db_path, sql=gold_sql)
        assert exec_res.ok, f"OOD gold SQL failed for {row['row_id']}: {exec_res.error}"
        assert len(exec_res.rows) > 0, f"OOD gold SQL returned empty for {row['row_id']}"

        scored = score_completion(
            completion=format_sft_target(gold_sql),
            db_id=OOD_DB_ID,
            db_path=db_path,
            gold_sql=gold_sql,
        )
        assert scored.reward == 1.0, f"OOD gold reward != 1.0 for {row['row_id']}: {scored.reason}"


def test_failure_classification_and_report_rendering(tmp_path: Path) -> None:
    """Error taxonomy must classify PRD §8 categories and render evaluation.md + CSV cleanly."""
    recs = [
        ExampleEvalRecord(
            row_id="r1",
            db_id="db1",
            difficulty="easy",
            sql_ops=("simple_select",),
            gold_sql="SELECT name FROM singer WHERE country = 'France'",
            pred_sql="SELECT name FROM singer WHERE country = 'Perancis'",
            valid_format=True,
            valid_sql=True,
            execution_match=False,
            exact_set_match=False,
            latency_ms=10.0,
            completion_tokens=20,
        ),
        ExampleEvalRecord(
            row_id="r2",
            db_id="db1",
            difficulty="medium",
            sql_ops=("join",),
            gold_sql="SELECT a.name FROM a JOIN b ON a.id = b.a_id",
            pred_sql="SELECT name FROM a",
            valid_format=True,
            valid_sql=True,
            execution_match=False,
            exact_set_match=False,
            latency_ms=12.0,
            completion_tokens=15,
        ),
        ExampleEvalRecord(
            row_id="r3",
            db_id="db1",
            difficulty="hard",
            sql_ops=("aggregation", "group_by"),
            gold_sql="SELECT city, COUNT(*) FROM a GROUP BY city",
            pred_sql="SELECT city FROM a",
            valid_format=True,
            valid_sql=True,
            execution_match=False,
            exact_set_match=False,
            latency_ms=11.0,
            completion_tokens=18,
        ),
        ExampleEvalRecord(
            row_id="r4",
            db_id="db1",
            difficulty="easy",
            sql_ops=("simple_select",),
            gold_sql="SELECT name FROM a",
            pred_sql="SELECT nama FROM a",
            valid_format=True,
            valid_sql=False,
            execution_match=False,
            exact_set_match=False,
            latency_ms=8.0,
            completion_tokens=14,
            error="no such column: nama",
        ),
        ExampleEvalRecord(
            row_id="r5",
            db_id="db1",
            difficulty="easy",
            sql_ops=("simple_select",),
            gold_sql="SELECT name FROM a",
            pred_sql=None,
            valid_format=False,
            valid_sql=False,
            execution_match=False,
            exact_set_match=False,
            latency_ms=5.0,
            completion_tokens=10,
            error="Missing <think>",
        ),
    ]
    rows = [
        {"row_id": "r1", "question": "Siapa penyanyi dari Perancis?"},
        {"row_id": "r2", "question": "Tampilkan nama dari a dan b"},
        {"row_id": "r3", "question": "Hitung per kota"},
        {"row_id": "r4", "question": "Tampilkan nama"},
        {"row_id": "r5", "question": "Tampilkan nama"},
    ]

    assert classify_failure_category(recs[0], rows[0]["question"])[0] == "defective_translation"
    assert classify_failure_category(recs[1], rows[1]["question"])[0] == "join"
    assert classify_failure_category(recs[2], rows[2]["question"])[0] == "aggregation"
    assert classify_failure_category(recs[3], rows[3]["question"])[0] == "schema_linking"
    assert classify_failure_category(recs[4], rows[4]["question"])[0] == "format_error"

    failures = build_error_analysis(recs, rows)
    assert len(failures) == 5
    csv_out = tmp_path / "error_analysis.csv"
    write_error_analysis_csv(failures, csv_out)
    assert csv_out.is_file()
    assert "defective_translation" in csv_out.read_text(encoding="utf-8")

    summary = summarize_evaluation(recs, n_resamples=200, seed=42)
    md = render_final_evaluation_report(
        model_summaries={"base": summary, "sft": summary, "sft_grpo": summary},
        model_ex_indicators={
            "base": [0.0, 0.0, 0.0, 0.0, 0.0],
            "sft": [1.0, 0.0, 0.0, 0.0, 0.0],
            "sft_grpo": [1.0, 1.0, 0.0, 0.0, 0.0],
        },
        failures=failures,
        ood_summaries={"base": summary, "sft": summary, "sft_grpo": summary},
        repair_comparison={"no_repair": summary, "with_repair": summary, "mean_repairs_used": 0.4},
        metadata={"base_model": "Qwen/Qwen2.5-Coder-7B-Instruct", "dataset_version": "v1"},
        n_resamples=200,
    )
    assert "tidak boleh dibandingkan langsung" in md
    assert "toko_buku_nusantara" in md
    assert "Tanpa Repair" in md and "Dengan Repair" in md
