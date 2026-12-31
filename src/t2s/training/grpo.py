"""Online GRPO training loop continuing from best SFT adapter with execution reward (PRD §5.2)."""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any

import mlflow
import pyarrow.parquet as pq

from t2s.config import DataConfig, EvalConfig, GrpoConfig
from t2s.logging import get_git_commit, get_logger
from t2s.registry.drive_sync import DriveLayout, find_latest_checkpoint, flush_filesystem
from t2s.rewards.execution_reward import make_grpo_reward_func
from t2s.sql.compare import GoldExecutionCache
from t2s.training.callbacks import ValExEarlyStoppingMonitor, compute_grpo_batch_metrics
from t2s.training.sft import evaluate_loaded_model

logger = get_logger(__name__)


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
) -> dict[str, Any]:
    """Continue online GRPO from SFT adapter using TRL GRPOTrainer and execution reward."""
    import torch
    import unsloth  # noqa: F401 - must precede trl/transformers/peft
    from datasets import Dataset
    from trl import GRPOConfig as TrlGrpoConfig
    from trl import GRPOTrainer
    from unsloth import FastLanguageModel

    drive_layout = DriveLayout(drive_root)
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
    val_rows = pq.read_table(val_parquet).to_pylist()

    if max_train_samples is not None:
        grpo_rows = grpo_rows[:max_train_samples]
    if max_val_samples is not None:
        val_rows = val_rows[:max_val_samples]

    if not grpo_rows:
        raise ValueError(f"No GRPO-eligible rows found in {train_parquet}")

    num_generations = num_generations_override or grpo_cfg.training.num_generations
    use_vllm = use_vllm_override if use_vllm_override is not None else grpo_cfg.use_vllm
    save_steps = save_steps_override or grpo_cfg.training.save_steps

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    max_seq_len = grpo_cfg.max_prompt_length + grpo_cfg.max_completion_length
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(sft_adapter_dir),
        max_seq_length=max_seq_len,
        load_in_4bit=load_in_4bit,
        fast_inference=use_vllm,
    )

    hf_dataset = Dataset.from_dict(
        {
            "prompt": [json.loads(str(r["messages_json"])) for r in grpo_rows],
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
        step_reward_history.append(
            {
                "mean_reward": batch_m.mean_reward,
                "frac_exact_1_0": batch_m.frac_exact_1_0,
                "frac_wrong_0_1": batch_m.frac_wrong_0_1,
                "frac_error_0_0": batch_m.frac_error_0_0,
                "zero_gradient_prompt_pct": batch_m.zero_gradient_prompt_pct,
                "mean_completion_chars": batch_m.mean_completion_chars,
                "p95_completion_chars": batch_m.p95_completion_chars,
            }
        )
        logger.info("grpo_reward_batch", **step_reward_history[-1])
        return scores

    latest_ckpt = find_latest_checkpoint(checkpoint_dir) if resume else None
    resumed_from = str(latest_ckpt) if latest_ckpt is not None else None
    use_bf16 = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())

    trl_args = TrlGrpoConfig(
        output_dir=str(checkpoint_dir),
        use_vllm=use_vllm,
        learning_rate=grpo_cfg.training.learning_rate,
        temperature=grpo_cfg.training.temperature,
        num_generations=num_generations,
        per_device_train_batch_size=grpo_cfg.training.per_device_train_batch_size,
        gradient_accumulation_steps=grpo_cfg.training.gradient_accumulation_steps,
        max_prompt_length=grpo_cfg.max_prompt_length,
        max_completion_length=grpo_cfg.max_completion_length,
        num_train_epochs=float(grpo_cfg.training.num_train_epochs),
        max_steps=max_steps if max_steps is not None else -1,
        warmup_ratio=grpo_cfg.training.warmup_ratio,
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

    monitor = ValExEarlyStoppingMonitor(
        max_consecutive_drops=grpo_cfg.training.early_stopping_val_drops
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
    if val_eval:
        monitor.record(int(train_output.global_step), float(val_eval["ex"]["mean"]))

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
        "adapter_dir": str(adapter_out_dir),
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
                "lr": grpo_cfg.training.learning_rate,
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
                "val_ex": float(val_eval.get("ex", {}).get("mean", 0.0)),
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
