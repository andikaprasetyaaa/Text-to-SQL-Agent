"""Online GRPO training loop continuing from best SFT adapter with execution reward (PRD §5.2)."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import mlflow
import pyarrow.parquet as pq

from t2s.agent.prompts import render_generation_prompt
from t2s.config import DataConfig, EvalConfig, GrpoConfig
from t2s.logging import get_git_commit, get_logger
from t2s.registry.drive_sync import (
    DriveLayout,
    find_latest_checkpoint,
    flush_filesystem,
    resolve_storage_root,
)
from t2s.rewards.execution_reward import make_grpo_reward_func
from t2s.sql.compare import GoldExecutionCache
from t2s.training.callbacks import (
    ValExEarlyStoppingMonitor,
    build_val_ex_callback,
    compute_grpo_batch_metrics,
)
from t2s.training.sft import evaluate_loaded_model

logger = get_logger(__name__)


def _ensure_lora_trainable(model: Any) -> int:
    """Guarantee PEFT LoRA weights require gradients when continuing from an SFT adapter."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if trainable > 0:
        return trainable
    for name, param in model.named_parameters():
        if "lora_" in name:
            param.requires_grad = True
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_grpo_training(
    data_cfg: DataConfig,
    grpo_cfg: GrpoConfig,
    eval_cfg: EvalConfig,
    run_id: str,
    sft_adapter_dir: Path,
    dataset_dir: Path,
    sqlite_dir: Path,
    drive_root: Path,
    split_name: str = "train",
    max_steps: int | None = None,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    num_generations_override: int | None = None,
    load_in_4bit: bool = True,
    use_vllm_override: bool | None = None,
    resume: bool = True,
    save_steps_override: int | None = None,
    eval_steps_override: int | None = None,
    eval_batch_size: int = 8,
    eval_val_limit: int = 128,
    learning_rate_override: float | None = None,
    per_device_batch_size_override: int | None = None,
    grad_accum_override: int | None = None,
    max_completion_length_override: int | None = None,
) -> dict[str, Any]:
    """Continue online GRPO from SFT adapter using TRL GRPOTrainer and execution reward."""
    import torch
    import unsloth  # noqa: F401 - must precede trl/transformers/peft
    from datasets import Dataset
    from trl import GRPOConfig as TrlGrpoConfig
    from trl import GRPOTrainer
    from unsloth import FastLanguageModel

    resolved_root, is_drive_mounted = resolve_storage_root(drive_root)
    drive_layout = DriveLayout(resolved_root)
    drive_layout.ensure_dirs()
    checkpoint_dir = drive_layout.run_checkpoint_dir(run_id)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    adapter_out_dir = checkpoint_dir / "final_adapter"
    tokenizer_out_dir = checkpoint_dir / "final_tokenizer"

    # Strictly filter to GRPO-eligible rows (non-empty gold execution results per PRD §2)
    train_parquet = dataset_dir / f"{split_name}.parquet"
    val_parquet = dataset_dir / "val.parquet"
    all_train = pq.read_table(train_parquet).to_pylist()
    grpo_rows = [r for r in all_train if r["is_grpo_eligible"]]
    val_rows = pq.read_table(val_parquet).to_pylist() if val_parquet.is_file() else []

    if max_train_samples is not None:
        grpo_rows = grpo_rows[:max_train_samples]
    if max_val_samples is not None:
        val_rows = val_rows[:max_val_samples]

    if not grpo_rows:
        raise ValueError(f"No GRPO-eligible rows found in {train_parquet}")

    num_generations = num_generations_override or grpo_cfg.training.num_generations
    use_vllm = use_vllm_override if use_vllm_override is not None else grpo_cfg.use_vllm
    save_steps = save_steps_override or grpo_cfg.training.save_steps
    eval_steps = (
        eval_steps_override if eval_steps_override is not None else grpo_cfg.training.eval_steps
    )
    learning_rate = (
        float(learning_rate_override)
        if learning_rate_override is not None
        else grpo_cfg.training.learning_rate
    )
    per_device_bs = per_device_batch_size_override or grpo_cfg.training.per_device_train_batch_size
    grad_accum = grad_accum_override or grpo_cfg.training.gradient_accumulation_steps
    max_comp_len = max_completion_length_override or grpo_cfg.max_completion_length

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    max_seq_len = grpo_cfg.max_prompt_length + max_comp_len
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(sft_adapter_dir),
        max_seq_length=max_seq_len,
        load_in_4bit=load_in_4bit,
        fast_inference=use_vllm,
    )
    FastLanguageModel.for_training(model)
    trainable_params = _ensure_lora_trainable(model)
    if trainable_params <= 0:
        raise RuntimeError(f"Loaded SFT adapter from {sft_adapter_dir} has 0 trainable parameters")

    # Pre-render prompts identically to SFT/eval/inference (PRD §3.3)
    rendered_prompts = [
        render_generation_prompt(tokenizer, json.loads(str(r["messages_json"]))) for r in grpo_rows
    ]
    hf_dataset = Dataset.from_dict(
        {
            "prompt": rendered_prompts,
            "db_id": [str(r["db_id"]) for r in grpo_rows],
            "query": [str(r["query"]) for r in grpo_rows],
        }
    )

    gold_cache = GoldExecutionCache(
        timeout_seconds=eval_cfg.executor.timeout_seconds,
        max_rows=eval_cfg.executor.max_rows,
    )
    cache_path = dataset_dir / "gold_exec_cache.json"
    if cache_path.is_file():
        gold_cache.load_json(cache_path)

    base_reward_fn = make_grpo_reward_func(
        sqlite_dir=sqlite_dir,
        gold_cache=gold_cache,
        timeout_seconds=eval_cfg.executor.timeout_seconds,
        max_rows=eval_cfg.executor.max_rows,
        float_tol=eval_cfg.comparison.float_tolerance,
        max_workers=eval_cfg.executor.max_workers,
        reward_exact=grpo_cfg.rewards.exact_match,
        reward_executable_wrong=grpo_cfg.rewards.executable_wrong,
        reward_error=grpo_cfg.rewards.invalid_or_error,
    )

    step_reward_history: list[dict[str, float]] = []
    reward_hist_path = checkpoint_dir / "reward_history.json"

    def monitored_reward_func(
        completions: list[Any],
        db_id: list[str],
        query: list[str],
        **kwargs: Any,
    ) -> list[float]:
        scores = base_reward_fn(completions=completions, db_id=db_id, query=query, **kwargs)
        comp_strs = [
            c[-1]["content"] if isinstance(c, list) and c and isinstance(c[-1], dict) else str(c)
            for c in completions
        ]
        batch_m = compute_grpo_batch_metrics(scores, comp_strs, num_generations=num_generations)
        entry = {
            "batch_idx": float(len(step_reward_history) + 1),
            "mean_reward": batch_m.mean_reward,
            "frac_exact_1_0": batch_m.frac_exact_1_0,
            "frac_wrong_0_1": batch_m.frac_wrong_0_1,
            "frac_error_0_0": batch_m.frac_error_0_0,
            "zero_gradient_prompt_pct": batch_m.zero_gradient_prompt_pct,
            "mean_completion_chars": batch_m.mean_completion_chars,
            "p95_completion_chars": batch_m.p95_completion_chars,
        }
        step_reward_history.append(entry)
        reward_hist_path.write_text(
            json.dumps(step_reward_history, indent=2) + "\n", encoding="utf-8"
        )
        logger.info("grpo_reward_batch", **entry)
        return scores

    monitor = ValExEarlyStoppingMonitor(
        max_consecutive_drops=grpo_cfg.training.early_stopping_val_drops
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

    latest_ckpt = find_latest_checkpoint(checkpoint_dir) if resume else None
    resumed_from = str(latest_ckpt) if latest_ckpt is not None else None
    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())

    logger.info(
        "grpo_starting",
        run_id=run_id,
        sft_adapter_dir=str(sft_adapter_dir),
        grpo_rows=len(grpo_rows),
        num_generations=num_generations,
        trainable_params=trainable_params,
        storage_root=str(resolved_root),
        drive_mounted=is_drive_mounted,
        resumed_from=resumed_from,
    )

    trl_args = TrlGrpoConfig(
        output_dir=str(checkpoint_dir),
        use_vllm=use_vllm,
        learning_rate=learning_rate,
        temperature=grpo_cfg.training.temperature,
        num_generations=num_generations,
        generation_batch_size=max(num_generations, per_device_bs),
        per_device_train_batch_size=per_device_bs,
        gradient_accumulation_steps=grad_accum,
        max_completion_length=max_comp_len,
        num_train_epochs=float(grpo_cfg.training.num_train_epochs),
        max_steps=max_steps if max_steps is not None else -1,
        warmup_steps=grpo_cfg.training.warmup_ratio,
        lr_scheduler_type=grpo_cfg.training.lr_scheduler_type,
        optim=grpo_cfg.training.optim,
        weight_decay=grpo_cfg.training.weight_decay,
        logging_steps=min(grpo_cfg.training.logging_steps, max_steps or 5),
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=3,
        seed=grpo_cfg.seed,
        bf16=use_bf16,
        fp16=not use_bf16,
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[monitored_reward_func],
        args=trl_args,
        train_dataset=hf_dataset,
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
    final_val_ex = float(val_eval.get("ex", {}).get("mean", 0.0))
    if val_eval:
        monitor.record(int(train_output.global_step), final_val_ex)

    best_adapter_dir = checkpoint_dir / "best_adapter"
    if best_adapter_dir.is_dir() and monitor.best_val_ex > final_val_ex:
        selected_adapter_dir = best_adapter_dir
    else:
        selected_adapter_dir = adapter_out_dir

    global_step = int(train_output.global_step)
    steps_per_min = (global_step / (elapsed_s / 60.0)) if elapsed_s > 0 else 0.0
    avg_reward = (
        sum(h["mean_reward"] for h in step_reward_history) / len(step_reward_history)
        if step_reward_history
        else 0.0
    )
    avg_zero_grad = (
        sum(h["zero_gradient_prompt_pct"] for h in step_reward_history) / len(step_reward_history)
        if step_reward_history
        else 0.0
    )

    summary: dict[str, Any] = {
        "stage": "grpo",
        "run_id": run_id,
        "sft_adapter_dir": str(sft_adapter_dir),
        "split_name": split_name,
        "seed": grpo_cfg.seed,
        "dataset_version": data_cfg.dataset_version,
        "git_commit": get_git_commit(),
        "storage_root": str(resolved_root),
        "drive_mounted": is_drive_mounted,
        "grpo_rows": len(grpo_rows),
        "val_rows_evaluated": len(val_rows),
        "num_generations": num_generations,
        "resumed_from_checkpoint": resumed_from,
        "global_step": global_step,
        "elapsed_seconds": round(elapsed_s, 2),
        "steps_per_minute": round(steps_per_min, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "mean_reward": round(avg_reward, 4),
        "mean_zero_gradient_prompt_pct": round(avg_zero_grad, 2),
        "reward_history": step_reward_history,
        "val_ex_history": monitor.history,
        "adapter_dir": str(adapter_out_dir),
        "best_adapter_dir": str(selected_adapter_dir),
        "tokenizer_dir": str(tokenizer_out_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "val_eval": val_eval,
    }

    tracking_dir = drive_layout.reports_dir / "mlruns"
    tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_dir.as_uri())
    mlflow.set_experiment(grpo_cfg.tracking.experiment_name)
    with mlflow.start_run(run_name=run_id):
        mlflow.log_params(
            {
                "stage": "grpo",
                "sft_adapter_dir": str(sft_adapter_dir),
                "split_name": split_name,
                "seed": grpo_cfg.seed,
                "dataset_version": data_cfg.dataset_version,
                "git_commit": summary["git_commit"],
                "num_generations": num_generations,
                "lr": learning_rate,
                "temperature": grpo_cfg.training.temperature,
                "use_vllm": use_vllm,
                "resumed_from": str(resumed_from),
            }
        )
        mlflow.log_metrics(
            {
                "global_step": float(global_step),
                "elapsed_seconds": elapsed_s,
                "steps_per_minute": steps_per_min,
                "peak_vram_gb": peak_vram_gb,
                "mean_reward": avg_reward,
                "zero_gradient_prompt_pct": avg_zero_grad,
                "val_ex": final_val_ex,
                "val_valid_sql_rate": float(val_eval.get("valid_sql_rate", 0.0)),
            }
        )

    (checkpoint_dir / "grpo_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    flush_filesystem()

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return summary
