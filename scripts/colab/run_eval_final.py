"""Colab entrypoint for Fase 8 final test evaluation, error analysis, OOD 50, and repair eval."""

import gc
import json
import os
import sys
from pathlib import Path

WORKSPACE_DIR = Path("/content/text2sql-id")
if str(WORKSPACE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR / "src"))

import pyarrow.parquet as pq  # noqa: E402

from t2s.agent.pipeline import HuggingFaceSqlBackend, Text2SqlAgent  # noqa: E402
from t2s.config import load_project_config  # noqa: E402
from t2s.evaluation.metrics import (  # noqa: E402
    ExampleEvalRecord,
    evaluate_predictions,
    summarize_evaluation,
)
from t2s.evaluation.ood_benchmark import build_ood_benchmark  # noqa: E402
from t2s.evaluation.report import (  # noqa: E402
    build_error_analysis,
    render_final_evaluation_report,
    write_error_analysis_csv,
)
from t2s.logging import configure_logging, get_git_commit  # noqa: E402
from t2s.registry.drive_sync import (  # noqa: E402
    DriveLayout,
    flush_filesystem,
    resolve_storage_root,
)
from t2s.sql.compare import GoldExecutionCache  # noqa: E402
from t2s.training.sft import evaluate_loaded_model_detailed  # noqa: E402


def _eval_model_on_splits(
    model_path: str,
    test_rows: list[dict[str, object]],
    ood_rows: list[dict[str, object]],
    sqlite_dir: Path,
    ood_sqlite_dir: Path,
    eval_cfg: object,
    max_seq_length: int,
    load_in_4bit: bool,
    eval_batch_size: int,
    gold_cache: GoldExecutionCache,
    ood_cache: GoldExecutionCache,
    run_repair_eval: bool = False,
) -> dict[str, object]:
    """Load one candidate model, evaluate once on test + OOD 50, optionally measure repair loop."""
    import torch
    import unsloth  # noqa: F401 - must precede transformers
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
    )
    try:
        test_summary, test_records, test_completions = evaluate_loaded_model_detailed(
            model=model,
            tokenizer=tokenizer,
            rows=test_rows,
            sqlite_dir=sqlite_dir,
            eval_cfg=eval_cfg,  # type: ignore[arg-type]
            batch_size=eval_batch_size,
            gold_cache=gold_cache,
            for_training_after=False,
        )
        ood_summary, _, _ = evaluate_loaded_model_detailed(
            model=model,
            tokenizer=tokenizer,
            rows=ood_rows,
            sqlite_dir=ood_sqlite_dir,
            eval_cfg=eval_cfg,  # type: ignore[arg-type]
            batch_size=eval_batch_size,
            gold_cache=ood_cache,
            for_training_after=False,
        )

        repair_comparison: dict[str, object] | None = None
        if run_repair_eval:
            FastLanguageModel.for_inference(model)
            backend = HuggingFaceSqlBackend(model=model, tokenizer=tokenizer)
            agent = Text2SqlAgent(
                backend=backend,
                sqlite_dir=sqlite_dir,
                eval_cfg=eval_cfg,  # type: ignore[arg-type]
            )
            repaired_completions = list(test_completions)
            repaired_lats = [r.latency_ms for r in test_records]
            repaired_toks = [r.completion_tokens for r in test_records]
            repairs_used_list: list[int] = [0] * len(test_records)

            # Only invoke self-repair loop on queries that failed format/guard/execution
            for idx, rec in enumerate(test_records):
                if rec.valid_sql:
                    continue
                row = test_rows[idx]
                resp = agent.query(
                    question=str(row["question"]),
                    db_id=str(row["db_id"]),
                    max_repair_attempts=2,
                )
                repairs_used_list[idx] = resp.repair_attempts_used
                if resp.attempts:
                    repaired_completions[idx] = resp.attempts[-1].raw_completion
                repaired_lats[idx] = resp.total_latency_ms
                repaired_toks[idx] = resp.total_completion_tokens

            with_repair_records = evaluate_predictions(
                rows=test_rows,
                completions=repaired_completions,
                sqlite_dir=sqlite_dir,
                latencies_ms=repaired_lats,
                completion_tokens=repaired_toks,
                gold_cache=gold_cache,
            )
            with_repair_summary = summarize_evaluation(with_repair_records)
            repair_comparison = {
                "no_repair": test_summary,
                "with_repair": with_repair_summary,
                "mean_repairs_used": sum(repairs_used_list) / max(1, len(repairs_used_list)),
            }

        return {
            "test_summary": test_summary,
            "test_records": test_records,
            "ood_summary": ood_summary,
            "repair_comparison": repair_comparison,
        }
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    """Run final evaluation across base, SFT, and SFT+GRPO on official test + 50 OOD questions."""
    import torch

    configure_logging()
    os.chdir(WORKSPACE_DIR)

    cfg = load_project_config(WORKSPACE_DIR / "configs")
    base_model = os.environ.get("T2S_BASE_MODEL", cfg.sft.model_name)
    sft_model = os.environ.get("T2S_SFT_MODEL", "")
    grpo_model = os.environ.get("T2S_GRPO_MODEL", "")
    load_in_4bit = os.environ.get("T2S_LOAD_IN_4BIT", "1") == "1"
    eval_batch_size = int(os.environ.get("T2S_EVAL_BATCH_SIZE", "8"))
    test_limit = int(os.environ.get("T2S_TEST_LIMIT", "0"))

    dataset_dir = Path(
        os.environ.get("T2S_DATASET_DIR", f"/content/t2s_data/processed/{cfg.data.dataset_version}")
    )
    sqlite_dir = Path(os.environ.get("T2S_SQLITE_DIR", "/content/t2s_data/database"))
    drive_root = Path(os.environ.get("T2S_DRIVE_ROOT", cfg.data.drive.root_dir))
    resolved_root, _ = resolve_storage_root(drive_root)
    layout = DriveLayout(resolved_root)
    layout.ensure_dirs()

    test_rows: list[dict[str, object]] = pq.read_table(dataset_dir / "test.parquet").to_pylist()
    if test_limit > 0:
        test_rows = test_rows[:test_limit]

    ood_dir = Path("/content/t2s_ood")
    ood_sqlite_dir, ood_rows = build_ood_benchmark(ood_dir)

    gold_cache = GoldExecutionCache(
        timeout_seconds=cfg.eval.executor.timeout_seconds,
        max_rows=cfg.eval.executor.max_rows,
    )
    ood_cache = GoldExecutionCache(
        timeout_seconds=cfg.eval.executor.timeout_seconds,
        max_rows=cfg.eval.executor.max_rows,
    )

    candidates: list[tuple[str, str, bool]] = [("base", base_model, False)]
    if sft_model:
        candidates.append(("sft", sft_model, not bool(grpo_model)))
    if grpo_model:
        candidates.append(("sft_grpo", grpo_model, True))

    model_summaries: dict[str, dict[str, object]] = {}
    model_ex_indicators: dict[str, list[float]] = {}
    ood_summaries: dict[str, dict[str, object]] = {}
    primary_records: list[ExampleEvalRecord] = []
    repair_comparison: dict[str, object] | None = None

    for label, model_path, do_repair in candidates:
        print(
            f">>> Evaluating {label}: {model_path} (test={len(test_rows)}, ood={len(ood_rows)})..."
        )
        res = _eval_model_on_splits(
            model_path=model_path,
            test_rows=test_rows,
            ood_rows=ood_rows,
            sqlite_dir=sqlite_dir,
            ood_sqlite_dir=ood_sqlite_dir,
            eval_cfg=cfg.eval,
            max_seq_length=cfg.sft.max_seq_length,
            load_in_4bit=load_in_4bit,
            eval_batch_size=eval_batch_size,
            gold_cache=gold_cache,
            ood_cache=ood_cache,
            run_repair_eval=do_repair,
        )
        recs: list[ExampleEvalRecord] = res["test_records"]  # type: ignore[assignment]
        model_summaries[label] = res["test_summary"]  # type: ignore[assignment]
        model_ex_indicators[label] = [1.0 if r.execution_match else 0.0 for r in recs]
        ood_summaries[label] = res["ood_summary"]  # type: ignore[assignment]
        primary_records = recs
        if res["repair_comparison"] is not None:
            repair_comparison = res["repair_comparison"]  # type: ignore[assignment]

    failures = build_error_analysis(primary_records, test_rows)
    csv_path = layout.reports_dir / "error_analysis.csv"
    write_error_analysis_csv(failures, csv_path)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    report_md = render_final_evaluation_report(
        model_summaries=model_summaries,  # type: ignore[arg-type]
        model_ex_indicators=model_ex_indicators,
        failures=failures,
        ood_summaries=ood_summaries,  # type: ignore[arg-type]
        repair_comparison=repair_comparison,
        metadata={
            "dataset_version": cfg.data.dataset_version,
            "base_model": base_model,
            "git_commit": get_git_commit(),
            "gpu_name": gpu_name,
        },
        n_resamples=cfg.eval.evaluation.bootstrap_resamples,
        seed=cfg.eval.seed,
    )
    eval_md_path = layout.reports_dir / "evaluation.md"
    eval_md_path.write_text(report_md, encoding="utf-8")

    summary_payload = {
        "base_model": base_model,
        "sft_model": sft_model,
        "grpo_model": grpo_model,
        "gpu_name": gpu_name,
        "git_commit": get_git_commit(),
        "test_count": len(test_rows),
        "ood_count": len(ood_rows),
        "failure_count": len(failures),
        "test_summaries": model_summaries,
        "ood_summaries": ood_summaries,
        "repair_comparison": repair_comparison,
    }
    (layout.reports_dir / "evaluation_summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    flush_filesystem()
    print("=== FINAL EVALUATION COMPLETE ===")
    print(f"Report: {eval_md_path} | Failures analyzed: {len(failures)}")


if __name__ == "__main__":
    main()
