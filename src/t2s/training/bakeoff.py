"""Model bake-off runner and model_selection.md report generator (PRD §4)."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from t2s.config import DataConfig, EvalConfig, SftConfig
from t2s.logging import get_git_commit, get_logger
from t2s.registry.drive_sync import DriveLayout, flush_filesystem, resolve_storage_root
from t2s.sql.compare import GoldExecutionCache
from t2s.training.sft import evaluate_loaded_model, run_sft_training

logger = get_logger(__name__)


@dataclass(frozen=True)
class BakeoffCandidate:
    """Candidate model specification verified on Hugging Face (PRD §4)."""

    name: str
    hf_repo: str
    role: str
    license_id: str
    load_in_4bit: bool = True
    optional_a100_only: bool = False


DEFAULT_BAKEOFF_CANDIDATES: tuple[BakeoffCandidate, ...] = (
    BakeoffCandidate(
        name="qwen3.5-4b",
        hf_repo="Qwen/Qwen3.5-4B",
        role="Kandidat utama GPU kecil-menengah",
        license_id="apache-2.0",
        load_in_4bit=True,
    ),
    BakeoffCandidate(
        name="qwen2.5-coder-7b",
        hf_repo="Qwen/Qwen2.5-Coder-7B-Instruct",
        role="Base keluarga yang dipakai Arctic (kuat untuk kode)",
        license_id="apache-2.0",
        load_in_4bit=True,
    ),
    BakeoffCandidate(
        name="arctic-text2sql-r1-7b",
        hf_repo="Snowflake/Arctic-Text2SQL-R1-7B",
        role="Checkpoint RL SQL Inggris (Apache 2.0)",
        license_id="apache-2.0",
        load_in_4bit=True,
    ),
    BakeoffCandidate(
        name="qwen3.5-9b",
        hf_repo="Qwen/Qwen3.5-9B",
        role="Opsional jika A100/VRAM >= 32GB tersedia",
        license_id="apache-2.0",
        load_in_4bit=True,
        optional_a100_only=True,
    ),
)


def evaluate_zero_shot_candidate(
    candidate: BakeoffCandidate,
    val_rows: list[dict[str, Any]],
    sqlite_dir: Path,
    sft_cfg: SftConfig,
    eval_cfg: EvalConfig,
    gold_cache: GoldExecutionCache,
) -> dict[str, Any]:
    """Run zero-shot evaluation on `val` for a single candidate model."""
    import torch
    import unsloth  # noqa: F401 - must precede torch/transformers
    from unsloth import FastLanguageModel

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=candidate.hf_repo,
        max_seq_length=sft_cfg.max_seq_length,
        load_in_4bit=candidate.load_in_4bit,
    )
    val_summary = evaluate_loaded_model(
        model=model,
        tokenizer=tokenizer,
        rows=val_rows,
        sqlite_dir=sqlite_dir,
        eval_cfg=eval_cfg,
        gold_cache=gold_cache,
        for_training_after=False,
    )
    elapsed_s = time.perf_counter() - t0
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated()) / (1024**3) if torch.cuda.is_available() else 0.0
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    qps = len(val_rows) / elapsed_s if elapsed_s > 0 else 0.0
    return {
        "ex_mean": float(val_summary["ex"]["mean"]),
        "ex_ci_low": float(val_summary["ex"]["ci_low"]),
        "ex_ci_high": float(val_summary["ex"]["ci_high"]),
        "exact_set_match": float(val_summary["exact_set_match"]["mean"]),
        "valid_sql_rate": float(val_summary["valid_sql_rate"]),
        "valid_format_rate": float(val_summary["valid_format_rate"]),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "elapsed_seconds": round(elapsed_s, 2),
        "queries_per_sec": round(qps, 3),
        "mean_tokens_per_answer": round(float(val_summary["tokens_per_answer"]["mean"]), 1),
    }


def run_bakeoff_suite(
    data_cfg: DataConfig,
    sft_cfg: SftConfig,
    eval_cfg: EvalConfig,
    dataset_dir: Path,
    sqlite_dir: Path,
    drive_root: Path,
    candidates: tuple[BakeoffCandidate, ...] = DEFAULT_BAKEOFF_CANDIDATES,
    val_sample_limit: int | None = None,
    short_sft_steps: int = 30,
    short_sft_train_samples: int = 480,
) -> dict[str, Any]:
    """Run zero-shot + identical short-SFT bake-off across candidates with Drive resume cache."""
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    total_vram_gb = (
        float(torch.cuda.get_device_properties(0).total_memory) / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )

    resolved_root, is_drive_mounted = resolve_storage_root(drive_root)
    drive_layout = DriveLayout(resolved_root)
    drive_layout.ensure_dirs()
    bakeoff_dir = drive_layout.reports_dir / "bakeoff"
    bakeoff_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "bakeoff_storage_resolved",
        storage_root=str(resolved_root),
        drive_mounted=is_drive_mounted,
    )

    val_rows = pq.read_table(dataset_dir / "val.parquet").to_pylist()
    if val_sample_limit is not None and val_sample_limit > 0:
        val_rows = val_rows[:val_sample_limit]

    gold_cache = GoldExecutionCache(
        timeout_seconds=eval_cfg.executor.timeout_seconds,
        max_rows=eval_cfg.executor.max_rows,
    )
    cache_path = dataset_dir / "gold_exec_cache.json"
    if cache_path.is_file():
        gold_cache.load_json(cache_path)

    results: list[dict[str, Any]] = []
    for cand in candidates:
        if cand.optional_a100_only and total_vram_gb < 30.0:
            logger.info(
                "skipping_optional_9b_candidate",
                candidate=cand.hf_repo,
                total_vram_gb=round(total_vram_gb, 1),
            )
            results.append(
                {
                    "name": cand.name,
                    "hf_repo": cand.hf_repo,
                    "role": cand.role,
                    "license": cand.license_id,
                    "skipped": True,
                    "skip_reason": f"GPU VRAM {total_vram_gb:.1f} GiB < 30 GiB (A100 optional)",
                }
            )
            continue

        cached_file = bakeoff_dir / f"bakeoff_{cand.name}.json"
        if cached_file.is_file():
            logger.info("loading_cached_bakeoff_result", candidate=cand.name, path=str(cached_file))
            results.append(json.loads(cached_file.read_text(encoding="utf-8")))
            continue

        logger.info("bakeoff_zero_shot_start", candidate=cand.hf_repo, val_rows=len(val_rows))
        zs = evaluate_zero_shot_candidate(
            candidate=cand,
            val_rows=val_rows,
            sqlite_dir=sqlite_dir,
            sft_cfg=sft_cfg,
            eval_cfg=eval_cfg,
            gold_cache=gold_cache,
        )

        logger.info(
            "bakeoff_short_sft_start",
            candidate=cand.hf_repo,
            steps=short_sft_steps,
            train_samples=short_sft_train_samples,
        )
        sft_res = run_sft_training(
            data_cfg=data_cfg,
            sft_cfg=sft_cfg,
            eval_cfg=eval_cfg,
            run_id=f"bakeoff-sft-{cand.name}",
            dataset_dir=dataset_dir,
            sqlite_dir=sqlite_dir,
            drive_root=drive_root,
            split_name="train",
            model_name_override=cand.hf_repo,
            max_steps=short_sft_steps,
            max_train_samples=short_sft_train_samples,
            max_val_samples=len(val_rows),
            load_in_4bit_override=cand.load_in_4bit,
            resume=True,
            save_steps_override=short_sft_steps,
            eval_steps_override=0,
        )

        sft_val = sft_res["val_eval"]
        entry: dict[str, Any] = {
            "name": cand.name,
            "hf_repo": cand.hf_repo,
            "role": cand.role,
            "license": cand.license_id,
            "skipped": False,
            "zero_shot": zs,
            "short_sft": {
                "steps": sft_res["global_step"],
                "training_loss": sft_res["training_loss"],
                "ex_mean": float(sft_val["ex"]["mean"]),
                "ex_ci_low": float(sft_val["ex"]["ci_low"]),
                "ex_ci_high": float(sft_val["ex"]["ci_high"]),
                "exact_set_match": float(sft_val["exact_set_match"]["mean"]),
                "valid_sql_rate": float(sft_val["valid_sql_rate"]),
                "valid_format_rate": float(sft_val["valid_format_rate"]),
                "peak_vram_gb": sft_res["peak_vram_gb"],
                "elapsed_seconds": sft_res["elapsed_seconds"],
                "steps_per_minute": sft_res["steps_per_minute"],
            },
        }
        cached_file.write_text(
            json.dumps(entry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        flush_filesystem()
        results.append(entry)

    payload: dict[str, Any] = {
        "dataset_version": data_cfg.dataset_version,
        "git_commit": get_git_commit(),
        "gpu_name": gpu_name,
        "gpu_total_vram_gb": round(total_vram_gb, 2),
        "val_rows_evaluated": len(val_rows),
        "short_sft_steps": short_sft_steps,
        "short_sft_train_samples": short_sft_train_samples,
        "candidates": results,
    }
    summary_path = bakeoff_dir / "bakeoff_summary.json"
    summary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    report_md = render_model_selection_report(payload)
    (drive_layout.reports_dir / "model_selection.md").write_text(report_md, encoding="utf-8")
    flush_filesystem()
    return payload


def render_model_selection_report(
    payload: dict[str, Any],
    cu_per_hour: float = 1.32,
    full_train_rows: int = 7790,
    full_grpo_rows: int = 6186,
    sft_epochs: int = 3,
    effective_batch_size: int = 16,
) -> str:
    """Render reports/model_selection.md with zero-shot vs short-SFT scores and Fase 6/7 estimates."""
    rows_md: list[str] = []
    evaluated = [c for c in payload["candidates"] if not c.get("skipped")]

    for cand in payload["candidates"]:
        if cand.get("skipped"):
            rows_md.append(
                f"| `{cand['hf_repo']}` | `{cand['license']}` | *Skipped* ({cand.get('skip_reason')}) "
                "| - | - | - | - | - |"
            )
            continue
        zs = cand["zero_shot"]
        sf = cand["short_sft"]
        rows_md.append(
            f"| `{cand['hf_repo']}` | `{cand['license']}` | "
            f"{zs['ex_mean'] * 100:.2f}% | {zs['valid_sql_rate'] * 100:.2f}% | "
            f"**{sf['ex_mean'] * 100:.2f}%** | {sf['valid_sql_rate'] * 100:.2f}% | "
            f"{max(zs['peak_vram_gb'], sf['peak_vram_gb']):.2f} GB | {sf['steps_per_minute']:.2f} step/m |"
        )

    winner_section = "Belum ada kandidat terevaluasi."
    estimate_section = "Menunggu hasil evaluasi kandidat."
    if evaluated:
        winner = max(
            evaluated,
            key=lambda c: (c["short_sft"]["ex_mean"], c["short_sft"]["valid_sql_rate"]),
        )
        w_sf = winner["short_sft"]
        w_zs = winner["zero_shot"]
        spm = max(float(w_sf["steps_per_minute"]), 0.1)
        full_sft_steps = max(1, round((full_train_rows / effective_batch_size) * sft_epochs))
        est_sft_min = full_sft_steps / spm
        est_sft_cu = (est_sft_min / 60.0) * cu_per_hour

        # Conservative GRPO estimate (~5x slower per step than SFT due to online rollout generation)
        grpo_steps_1ep = max(1, round(full_grpo_rows / 8))
        est_grpo_min = (grpo_steps_1ep / spm) * 5.0
        est_grpo_cu = (est_grpo_min / 60.0) * cu_per_hour

        winner_section = (
            f"**Rekomendasi Pemenang**: `{winner['hf_repo']}` (`{winner['license']}`)\n\n"
            f"- **Zero-shot EX (`val`)**: `{w_zs['ex_mean'] * 100:.2f}%` "
            f"(valid SQL: `{w_zs['valid_sql_rate'] * 100:.2f}%`)\n"
            f"- **Short-SFT EX (`val`)**: **`{w_sf['ex_mean'] * 100:.2f}%`** "
            f"(valid SQL: `{w_sf['valid_sql_rate'] * 100:.2f}%`, "
            f"delta: `{(w_sf['ex_mean'] - w_zs['ex_mean']) * 100:+.2f} pp`)\n"
            f"- **Peak VRAM**: `{max(w_zs['peak_vram_gb'], w_sf['peak_vram_gb']):.2f} GB` "
            f"pada `{payload['gpu_name']}` (`{payload['gpu_total_vram_gb']} GB`)\n"
            f"- **Throughput SFT terukur**: `{spm:.2f}` steps/menit"
        )
        estimate_section = (
            f"Estimasi berbasis throughput terukur model pemenang pada `{payload['gpu_name']}` "
            f"(tarif terukur `{cu_per_hour:.2f} CU/jam`):\n\n"
            "| Fase | Workload | Estimasi Durasi | Estimasi Compute Unit |\n"
            "| --- | --- | ---: | ---: |\n"
            f"| **Fase 6 — SFT Penuh** | {full_train_rows} baris x {sft_epochs} epoch (~{full_sft_steps} step, batch efektif {effective_batch_size}) | ~{est_sft_min:.0f} menit ({est_sft_min / 60:.1f} jam) | ~{est_sft_cu:.2f} CU |\n"
            f"| **Fase 7 — GRPO Penuh** | {full_grpo_rows} baris GRPO-eligible (~{grpo_steps_1ep} step, estimasi 5x SFT/step) | ~{est_grpo_min:.0f} menit ({est_grpo_min / 60:.1f} jam) | ~{est_grpo_cu:.2f} CU |\n"
        )

    table_body = "\n".join(rows_md)
    return (
        f"# Laporan Pemilihan Model (Fase 5 Bake-off)\n\n"
        f"- **Dataset**: IDSpider `{payload['dataset_version']}` (`val`: {payload['val_rows_evaluated']} baris)\n"
        f"- **Budget Short-SFT Identik**: `{payload['short_sft_train_samples']}` baris train, "
        f"`{payload['short_sft_steps']}` step, prompt template identik\n"
        f"- **Hardware**: `{payload['gpu_name']}` (`{payload['gpu_total_vram_gb']} GB` VRAM)\n"
        f"- **Git Commit**: `{payload['git_commit']}`\n\n"
        "## Perbandingan Kandidat (Zero-Shot vs Short-SFT pada `val`)\n\n"
        "| Kandidat Model | Lisensi | Zero-Shot EX | Zero-Shot Valid SQL | Short-SFT EX | Short-SFT Valid SQL | Peak VRAM | Throughput SFT |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        f"{table_body}\n\n"
        "## Rekomendasi Pemenang\n\n"
        f"{winner_section}\n\n"
        "## Estimasi Durasi & Compute Unit untuk Fase 6 & 7 (PRD §11)\n\n"
        f"{estimate_section}\n"
        "> Menunggu persetujuan manusia atas pemenang bake-off dan estimasi compute unit sebelum memulai Fase 6.\n"
    )
