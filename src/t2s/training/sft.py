"""Unsloth + TRL SFT training loop with checkpoint resume, val EX eval, and MLflow logging."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import mlflow
import pyarrow.parquet as pq

from t2s.agent.prompts import render_generation_prompt, render_sft_example
from t2s.config import DataConfig, EvalConfig, SftConfig
from t2s.evaluation.metrics import (
    ExampleEvalRecord,
    evaluate_predictions,
    summarize_evaluation,
)
from t2s.logging import get_git_commit, get_logger
from t2s.registry.drive_sync import (
    DriveLayout,
    find_latest_checkpoint,
    flush_filesystem,
    resolve_storage_root,
)
from t2s.sql.compare import GoldExecutionCache
from t2s.training.callbacks import ValExEarlyStoppingMonitor, build_val_ex_callback

logger = get_logger(__name__)


def _format_sft_example(row: dict[str, Any], tokenizer: Any) -> str:
    """Apply unified chat prompt + empty-think SFT target + EOS (PRD §3.3)."""
    messages = json.loads(str(row["messages_json"]))
    return render_sft_example(tokenizer, messages, str(row["sft_target"]))


def evaluate_loaded_model_detailed(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    sqlite_dir: Path,
    eval_cfg: EvalConfig,
    max_new_tokens: int = 512,
    batch_size: int = 8,
    gold_cache: GoldExecutionCache | None = None,
    for_training_after: bool = True,
) -> tuple[dict[str, Any], list[ExampleEvalRecord], list[str]]:
    """Run deterministic batched greedy inference on `rows` with canonical SQL comparator."""
    import torch
    from unsloth import FastLanguageModel

    FastLanguageModel.for_inference(model)
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    pad_token_id = (
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    completions: list[str] = []
    latencies_ms: list[float] = []
    tok_counts: list[int] = []
    effective_bs = max(1, batch_size)

    try:
        for start in range(0, len(rows), effective_bs):
            batch_rows = rows[start : start + effective_bs]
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
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_token_id,
                    use_cache=True,
                )
            batch_lat_ms = (time.perf_counter() - t0) * 1000.0
            per_item_lat_ms = batch_lat_ms / max(1, len(batch_rows))

            for idx in range(len(batch_rows)):
                gen_ids = output_ids[idx][input_width:]
                if pad_token_id is not None:
                    non_pad = int((gen_ids != pad_token_id).sum().item())
                else:
                    non_pad = int(gen_ids.shape[0])
                completions.append(str(tokenizer.decode(gen_ids, skip_special_tokens=True)))
                latencies_ms.append(per_item_lat_ms)
                tok_counts.append(non_pad)
    finally:
        tokenizer.padding_side = orig_padding_side
        if for_training_after:
            FastLanguageModel.for_training(model)

    records = evaluate_predictions(
        rows=rows,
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
        records,
        n_resamples=min(1000, eval_cfg.evaluation.bootstrap_resamples),
        confidence_level=eval_cfg.evaluation.confidence_level,
        seed=eval_cfg.seed,
    )
    return summary, records, completions


def evaluate_loaded_model(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    sqlite_dir: Path,
    eval_cfg: EvalConfig,
    max_new_tokens: int = 512,
    batch_size: int = 8,
    gold_cache: GoldExecutionCache | None = None,
    for_training_after: bool = True,
) -> dict[str, Any]:
    """Run deterministic batched greedy inference on `rows` and return evaluation summary."""
    summary, _, _ = evaluate_loaded_model_detailed(
        model=model,
        tokenizer=tokenizer,
        rows=rows,
        sqlite_dir=sqlite_dir,
        eval_cfg=eval_cfg,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        gold_cache=gold_cache,
        for_training_after=for_training_after,
    )
    return summary


def run_sft_training(
    data_cfg: DataConfig,
    sft_cfg: SftConfig,
    eval_cfg: EvalConfig,
    run_id: str,
    dataset_dir: Path,
    sqlite_dir: Path,
    drive_root: Path,
    split_name: str = "train",
    model_name_override: str | None = None,
    max_steps: int | None = None,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    load_in_4bit_override: bool | None = None,
    resume: bool = True,
    save_steps_override: int | None = None,
    eval_steps_override: int | None = None,
    eval_batch_size: int = 8,
    eval_val_limit: int = 128,
    per_device_batch_size_override: int | None = None,
    grad_accum_override: int | None = None,
    num_train_epochs_override: float | None = None,
    learning_rate_override: float | None = None,
) -> dict[str, Any]:
    """Run SFT with Unsloth + TRL SFTTrainer, Drive checkpointing, periodic val EX, and MLflow."""
    import torch
    import unsloth  # noqa: F401 - must precede trl/transformers/peft
    from datasets import Dataset
    from trl import SFTConfig as TrlSftConfig
    from trl import SFTTrainer
    from unsloth import FastLanguageModel

    resolved_root, is_drive_mounted = resolve_storage_root(drive_root)
    drive_layout = DriveLayout(resolved_root)
    drive_layout.ensure_dirs()
    checkpoint_dir = drive_layout.run_checkpoint_dir(run_id)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    adapter_out_dir = checkpoint_dir / "final_adapter"
    tokenizer_out_dir = checkpoint_dir / "final_tokenizer"

    model_name = model_name_override or sft_cfg.model_name
    load_in_4bit = (
        load_in_4bit_override if load_in_4bit_override is not None else sft_cfg.load_in_4bit
    )
    save_steps = save_steps_override or sft_cfg.training.save_steps
    eval_steps = (
        eval_steps_override if eval_steps_override is not None else sft_cfg.training.eval_steps
    )
    per_device_bs = per_device_batch_size_override or sft_cfg.training.per_device_train_batch_size
    grad_accum = grad_accum_override or sft_cfg.training.gradient_accumulation_steps
    num_epochs = (
        float(num_train_epochs_override)
        if num_train_epochs_override is not None
        else float(sft_cfg.training.num_train_epochs)
    )
    learning_rate = (
        float(learning_rate_override)
        if learning_rate_override is not None
        else sft_cfg.training.learning_rate
    )

    train_parquet = dataset_dir / f"{split_name}.parquet"
    val_parquet = dataset_dir / "val.parquet"
    train_rows = pq.read_table(train_parquet).to_pylist()
    val_rows = pq.read_table(val_parquet).to_pylist() if val_parquet.is_file() else []

    if max_train_samples is not None:
        train_rows = train_rows[:max_train_samples]
    if max_val_samples is not None:
        val_rows = val_rows[:max_val_samples]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=sft_cfg.max_seq_length,
        load_in_4bit=load_in_4bit,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=sft_cfg.lora.r,
        lora_alpha=sft_cfg.lora.alpha,
        lora_dropout=sft_cfg.lora.dropout,
        target_modules=list(sft_cfg.lora.target_modules),
        use_gradient_checkpointing=sft_cfg.lora.use_gradient_checkpointing,
        random_state=sft_cfg.seed,
    )

    formatted_texts = [_format_sft_example(row, tokenizer) for row in train_rows]
    hf_train = Dataset.from_dict({"text": formatted_texts})

    latest_ckpt = find_latest_checkpoint(checkpoint_dir) if resume else None
    resumed_from = str(latest_ckpt) if latest_ckpt is not None else None
    logger.info(
        "sft_starting",
        run_id=run_id,
        model_name=model_name,
        train_rows=len(train_rows),
        val_rows=len(val_rows),
        storage_root=str(resolved_root),
        drive_mounted=is_drive_mounted,
        resumed_from=resumed_from,
    )

    gold_cache = GoldExecutionCache(
        timeout_seconds=eval_cfg.executor.timeout_seconds,
        max_rows=eval_cfg.executor.max_rows,
    )
    cache_path = dataset_dir / "gold_exec_cache.json"
    if cache_path.is_file():
        gold_cache.load_json(cache_path)

    monitor = ValExEarlyStoppingMonitor(
        max_consecutive_drops=sft_cfg.training.early_stopping_patience
    )
    callbacks: list[Any] = []
    if val_rows and eval_steps > 0 and (max_steps is None or max_steps >= eval_steps):
        periodic_val_rows = val_rows[:eval_val_limit] if eval_val_limit > 0 else val_rows
        callbacks.append(
            build_val_ex_callback(
                monitor=monitor,
                eval_fn=lambda m, tok: evaluate_loaded_model(
                    model=m,
                    tokenizer=tok,
                    rows=periodic_val_rows,
                    sqlite_dir=sqlite_dir,
                    eval_cfg=eval_cfg,
                    batch_size=eval_batch_size,
                    gold_cache=gold_cache,
                    for_training_after=True,
                ),
                eval_steps=eval_steps,
                checkpoint_dir=checkpoint_dir,
                tokenizer=tokenizer,
            )
        )

    use_bf16 = bool(sft_cfg.bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    trl_args = TrlSftConfig(
        output_dir=str(checkpoint_dir),
        dataset_text_field="text",
        max_length=sft_cfg.max_seq_length,
        per_device_train_batch_size=per_device_bs,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        num_train_epochs=num_epochs,
        max_steps=max_steps if max_steps is not None else -1,
        warmup_steps=sft_cfg.training.warmup_ratio,
        lr_scheduler_type=sft_cfg.training.lr_scheduler_type,
        optim=sft_cfg.training.optim,
        weight_decay=sft_cfg.training.weight_decay,
        logging_steps=min(sft_cfg.training.logging_steps, max_steps or 10),
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=3,
        seed=sft_cfg.seed,
        bf16=use_bf16,
        fp16=not use_bf16,
        report_to="none",
        packing=False,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=hf_train,
        args=trl_args,
        callbacks=callbacks,
    )

    train_output = trainer.train(resume_from_checkpoint=resumed_from)
    elapsed_s = time.perf_counter() - t_start

    adapter_out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_out_dir))
    tokenizer.save_pretrained(str(tokenizer_out_dir))
    flush_filesystem()

    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated()) / (1024**3) if torch.cuda.is_available() else 0.0
    )

    val_eval = (
        evaluate_loaded_model(
            model=model,
            tokenizer=tokenizer,
            rows=val_rows,
            sqlite_dir=sqlite_dir,
            eval_cfg=eval_cfg,
            batch_size=eval_batch_size,
            gold_cache=gold_cache,
            for_training_after=False,
        )
        if val_rows
        else {}
    )

    best_adapter_dir = checkpoint_dir / "best_adapter"
    final_val_ex = float(val_eval.get("ex", {}).get("mean", 0.0))
    if best_adapter_dir.is_dir() and monitor.best_val_ex > final_val_ex:
        selected_adapter_dir = best_adapter_dir
    else:
        selected_adapter_dir = adapter_out_dir

    global_step = int(train_output.global_step)
    train_loss = float(train_output.training_loss)
    steps_per_min = (global_step / (elapsed_s / 60.0)) if elapsed_s > 0 else 0.0

    summary: dict[str, Any] = {
        "stage": "sft",
        "run_id": run_id,
        "model_name": model_name,
        "split_name": split_name,
        "seed": sft_cfg.seed,
        "dataset_version": data_cfg.dataset_version,
        "git_commit": get_git_commit(),
        "storage_root": str(resolved_root),
        "drive_mounted": is_drive_mounted,
        "train_rows": len(train_rows),
        "val_rows_evaluated": len(val_rows),
        "resumed_from_checkpoint": resumed_from,
        "global_step": global_step,
        "training_loss": train_loss,
        "elapsed_seconds": round(elapsed_s, 2),
        "steps_per_minute": round(steps_per_min, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "adapter_dir": str(adapter_out_dir),
        "best_adapter_dir": str(selected_adapter_dir),
        "tokenizer_dir": str(tokenizer_out_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "val_ex_history": monitor.history,
        "val_eval": val_eval,
    }

    tracking_dir = drive_layout.reports_dir / "mlruns"
    tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_dir.as_uri())
    mlflow.set_experiment(sft_cfg.tracking.experiment_name)
    with mlflow.start_run(run_name=run_id):
        mlflow.log_params(
            {
                "stage": "sft",
                "model_name": model_name,
                "split_name": split_name,
                "seed": sft_cfg.seed,
                "dataset_version": data_cfg.dataset_version,
                "git_commit": summary["git_commit"],
                "lora_r": sft_cfg.lora.r,
                "lr": learning_rate,
                "load_in_4bit": load_in_4bit,
                "resumed_from": str(resumed_from),
            }
        )
        mlflow.log_metrics(
            {
                "global_step": float(global_step),
                "training_loss": train_loss,
                "elapsed_seconds": elapsed_s,
                "steps_per_minute": steps_per_min,
                "peak_vram_gb": peak_vram_gb,
                "val_ex": final_val_ex,
                "val_valid_sql_rate": float(val_eval.get("valid_sql_rate", 0.0)),
            }
        )

    (checkpoint_dir / "sft_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    flush_filesystem()

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary
