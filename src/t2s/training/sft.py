"""Unsloth + TRL SFT training loop with checkpoint resume, val EX eval, and MLflow logging."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import mlflow
import pyarrow.parquet as pq

from t2s.config import DataConfig, EvalConfig, SftConfig
from t2s.evaluation.metrics import evaluate_predictions, summarize_evaluation
from t2s.logging import get_git_commit, get_logger
from t2s.registry.drive_sync import DriveLayout, find_latest_checkpoint, flush_filesystem
from t2s.sql.compare import GoldExecutionCache

logger = get_logger(__name__)


def _format_sft_example(row: dict[str, Any], tokenizer: Any) -> str:
    """Apply tokenizer chat template to unified messages + empty-think SFT target."""
    messages = json.loads(str(row["messages_json"]))
    messages.append({"role": "assistant", "content": str(row["sft_target"])})
    return str(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))


def evaluate_loaded_model(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    sqlite_dir: Path,
    eval_cfg: EvalConfig,
    max_new_tokens: int = 512,
    gold_cache: GoldExecutionCache | None = None,
) -> dict[str, Any]:
    """Run deterministic greedy inference on `rows` and score with canonical SQL comparator."""
    import torch
    from unsloth import FastLanguageModel

    FastLanguageModel.for_inference(model)
    completions: list[str] = []
    latencies_ms: list[float] = []
    tok_counts: list[int] = []

    for row in rows:
        messages = json.loads(str(row["messages_json"]))
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        completions.append(str(tokenizer.decode(gen_ids, skip_special_tokens=True)))
        latencies_ms.append(lat_ms)
        tok_counts.append(int(gen_ids.shape[0]))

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
    return summarize_evaluation(
        records,
        n_resamples=min(1000, eval_cfg.evaluation.bootstrap_resamples),
        confidence_level=eval_cfg.evaluation.confidence_level,
        seed=eval_cfg.seed,
    )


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
) -> dict[str, Any]:
    """Run SFT with Unsloth + TRL SFTTrainer, Drive checkpointing, and MLflow logging."""
    import torch
    import unsloth  # noqa: F401 - must precede trl/transformers/peft
    from datasets import Dataset
    from trl import SFTConfig as TrlSftConfig
    from trl import SFTTrainer
    from unsloth import FastLanguageModel

    drive_layout = DriveLayout(drive_root)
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

    train_parquet = dataset_dir / f"{split_name}.parquet"
    val_parquet = dataset_dir / "val.parquet"
    train_rows = pq.read_table(train_parquet).to_pylist()
    val_rows = pq.read_table(val_parquet).to_pylist()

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
        resumed_from=resumed_from,
    )

    use_bf16 = bool(sft_cfg.bf16 and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    trl_args = TrlSftConfig(
        output_dir=str(checkpoint_dir),
        dataset_text_field="text",
        max_length=sft_cfg.max_seq_length,
        per_device_train_batch_size=sft_cfg.training.per_device_train_batch_size,
        gradient_accumulation_steps=sft_cfg.training.gradient_accumulation_steps,
        learning_rate=sft_cfg.training.learning_rate,
        num_train_epochs=float(sft_cfg.training.num_train_epochs),
        max_steps=max_steps if max_steps is not None else -1,
        warmup_ratio=sft_cfg.training.warmup_ratio,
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

    gold_cache = GoldExecutionCache(
        timeout_seconds=eval_cfg.executor.timeout_seconds,
        max_rows=eval_cfg.executor.max_rows,
    )
    val_eval = (
        evaluate_loaded_model(
            model=model,
            tokenizer=tokenizer,
            rows=val_rows,
            sqlite_dir=sqlite_dir,
            eval_cfg=eval_cfg,
            gold_cache=gold_cache,
        )
        if val_rows
        else {}
    )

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
        "train_rows": len(train_rows),
        "val_rows_evaluated": len(val_rows),
        "resumed_from_checkpoint": resumed_from,
        "global_step": global_step,
        "training_loss": train_loss,
        "elapsed_seconds": round(elapsed_s, 2),
        "steps_per_minute": round(steps_per_min, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "adapter_dir": str(adapter_out_dir),
        "tokenizer_dir": str(tokenizer_out_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "val_eval": val_eval,
    }

    # Log to MLflow (PRD §10)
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
                "lr": sft_cfg.training.learning_rate,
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
                "val_ex": float(val_eval.get("ex", {}).get("mean", 0.0)),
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
