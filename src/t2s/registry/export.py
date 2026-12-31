"""Model bundle export, model card generation, and Drive reload verification (PRD §7)."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml

from t2s.agent.prompts import render_generation_prompt
from t2s.config import DataConfig, EvalConfig
from t2s.evaluation.metrics import evaluate_predictions, summarize_evaluation
from t2s.logging import get_git_commit, get_logger
from t2s.registry.drive_sync import (
    DriveLayout,
    atomic_publish_directory,
    flush_filesystem,
    verify_checksums,
)
from t2s.sql.compare import GoldExecutionCache

logger = get_logger(__name__)


def generate_model_card(
    run_id: str,
    base_model: str,
    base_license: str,
    dataset_version: str,
    seed: int,
    git_commit: str,
    metrics: dict[str, Any],
    notes: str = "",
) -> str:
    """Render a standardized Markdown model card (PRD §7)."""
    created = datetime.now(UTC).isoformat()
    metrics_json = json.dumps(metrics, indent=2, ensure_ascii=False)
    extra = f"\n## Notes\n\n{notes}\n" if notes else ""
    return (
        f"# Model Card — Text-to-SQL Bahasa Indonesia (`{run_id}`)\n\n"
        f"- **Generated (UTC)**: `{created}`\n"
        f"- **Base Model**: `{base_model}` (License: `{base_license}`)\n"
        f"- **Dataset**: IDSpider + Spider SQLite (`version={dataset_version}`)\n"
        f"- **Seed**: `{seed}`\n"
        f"- **Git Commit**: `{git_commit}`\n\n"
        "## Intended Use & Scope\n\n"
        "Model ini menerima pertanyaan Bahasa Indonesia beserta schema DDL SQLite (+ contoh nilai) "
        "dan menghasilkan blok `<think>...</think>` diikuti tepat satu query SQLite read-only "
        "(`SELECT` atau `WITH`). Tidak dirancang untuk query mutasi data (DDL/DML) atau database "
        "produksi tanpa SQL guard dan eksekutor sandbox.\n\n"
        "## Metrics\n\n"
        f"```json\n{metrics_json}\n```\n\n"
        "## Limitations\n\n"
        "- Dilatih pada benchmark IDSpider (terjemahan Spider); skor tidak boleh dibandingkan "
        "langsung dengan angka paper Arctic-Text2SQL-R1 (bahasa dan dataset berbeda).\n"
        "- Beberapa nilai kolom di database SQLite berbahasa Inggris sementara pertanyaan "
        "berbahasa Indonesia; kualitas inferensi bergantung pada contoh nilai di DDL.\n"
        f"{extra}"
    )


def publish_model_bundle(
    run_id: str,
    adapter_dir: Path,
    tokenizer_dir: Path,
    drive_layout: DriveLayout,
    resolved_config: dict[str, Any],
    metrics: dict[str, Any],
    base_model: str,
    base_license: str,
    dataset_version: str,
    seed: int,
    merged_dir: Path | None = None,
    notes: str = "",
    overwrite: bool = True,
) -> Path:
    """Assemble full PRD §7 bundle and publish atomically to Drive with verified checksums."""
    drive_layout.ensure_dirs()
    git_commit = get_git_commit()
    final_dir = drive_layout.run_model_dir(run_id)

    with tempfile.TemporaryDirectory(prefix=f"t2s_export_{run_id}_") as tmp_str:
        staging = Path(tmp_str) / run_id
        staging.mkdir(parents=True, exist_ok=True)

        shutil.copytree(adapter_dir, staging / "adapter")
        shutil.copytree(tokenizer_dir, staging / "tokenizer")

        if merged_dir is not None and merged_dir.is_dir():
            shutil.copytree(merged_dir, staging / "merged")
        else:
            (staging / "merged").mkdir(parents=True, exist_ok=True)
            (staging / "merged" / "README.txt").write_text(
                "Merged 16-bit weights omitted for lightweight smoke export; "
                "load base model + adapter/ directly.\n",
                encoding="utf-8",
            )

        (staging / "config.yaml").write_text(
            yaml.safe_dump(resolved_config, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        (staging / "metrics.json").write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        card = generate_model_card(
            run_id=run_id,
            base_model=base_model,
            base_license=base_license,
            dataset_version=dataset_version,
            seed=seed,
            git_commit=git_commit,
            metrics=metrics,
            notes=notes,
        )
        (staging / "model_card.md").write_text(card, encoding="utf-8")

        atomic_publish_directory(staging, final_dir, overwrite=overwrite)
        flush_filesystem()

    logger.info("model_bundle_published", run_id=run_id, final_dir=str(final_dir))
    return final_dir


def verify_reload_from_drive(
    model_bundle_dir: Path,
    eval_parquet_path: Path,
    sqlite_dir: Path,
    data_cfg: DataConfig,
    eval_cfg: EvalConfig,
    num_samples: int | None = None,
    max_seq_length: int = 4096,
    load_in_4bit: bool = True,
) -> dict[str, Any]:
    """Reload model from Drive and execute N samples (default 20) to verify end-to-end usability."""
    ok, errors = verify_checksums(model_bundle_dir)
    if not ok:
        raise RuntimeError(f"Drive bundle checksum verification failed: {errors}")

    n_samples = (
        num_samples if num_samples is not None else eval_cfg.evaluation.reload_verification_samples
    )
    all_rows = pq.read_table(eval_parquet_path).to_pylist()
    sample_rows = all_rows[:n_samples]
    if not sample_rows:
        raise ValueError(f"No rows found in {eval_parquet_path} for reload verification")

    adapter_dir = model_bundle_dir / "adapter"
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adapter directory missing in Drive bundle: {adapter_dir}")

    # Lazy GPU imports so local CPU unit tests & CI never require torch/unsloth
    import gc

    import torch
    import unsloth  # noqa: F401 - must precede transformers/peft
    from unsloth import FastLanguageModel

    logger.info(
        "reloading_model_from_drive",
        bundle=str(model_bundle_dir),
        num_samples=len(sample_rows),
    )
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter_dir),
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
    )
    FastLanguageModel.for_inference(model)

    completions: list[str] = []
    latencies_ms: list[float] = []
    tok_counts: list[int] = []
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    pad_token_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    try:
        batch_size = 4
        for start in range(0, len(sample_rows), batch_size):
            batch_rows = sample_rows[start : start + batch_size]
            prompts = [
                render_generation_prompt(tokenizer, json.loads(str(row["messages_json"])))
                for row in batch_rows
            ]
            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(model.device)
            input_width = int(inputs["input_ids"].shape[1])
            t0 = time.perf_counter()
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=512,
                    do_sample=False,
                    pad_token_id=pad_token_id,
                    use_cache=True,
                )
            per_item_lat_ms = (time.perf_counter() - t0) * 1000.0 / max(1, len(batch_rows))
            for idx in range(len(batch_rows)):
                gen_ids = output_ids[idx][input_width:]
                non_pad = (
                    int((gen_ids != pad_token_id).sum().item())
                    if pad_token_id is not None
                    else int(gen_ids.shape[0])
                )
                completions.append(str(tokenizer.decode(gen_ids, skip_special_tokens=True)))
                latencies_ms.append(per_item_lat_ms)
                tok_counts.append(non_pad)
    finally:
        tokenizer.padding_side = orig_padding_side
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    gold_cache = GoldExecutionCache(
        timeout_seconds=eval_cfg.executor.timeout_seconds,
        max_rows=eval_cfg.executor.max_rows,
    )
    eval_records = evaluate_predictions(
        rows=sample_rows,
        completions=completions,
        sqlite_dir=sqlite_dir,
        latencies_ms=latencies_ms,
        completion_tokens=tok_counts,
        gold_cache=gold_cache,
        timeout_seconds=eval_cfg.executor.timeout_seconds,
        max_rows=eval_cfg.executor.max_rows,
        float_tol=eval_cfg.comparison.float_tolerance,
    )
    summary = summarize_evaluation(
        eval_records,
        n_resamples=min(500, eval_cfg.evaluation.bootstrap_resamples),
        confidence_level=eval_cfg.evaluation.confidence_level,
        seed=data_cfg.seed,
    )
    reload_report = {
        "reload_verified": True,
        "checksums_verified": True,
        "bundle_dir": str(model_bundle_dir),
        "samples_tested": len(sample_rows),
        "summary": summary,
    }
    logger.info(
        "drive_reload_verification_passed",
        samples_tested=len(sample_rows),
        valid_sql_rate=summary["valid_sql_rate"],
        ex_mean=summary["ex"]["mean"],
    )
    return reload_report
