"""Colab entrypoint for online GRPO training continuing from best SFT adapter."""

import json
import os
import sys
from pathlib import Path

WORKSPACE_DIR = Path("/content/text2sql-id")
if str(WORKSPACE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR / "src"))

from t2s.config import load_data_config, load_eval_config, load_grpo_config  # noqa: E402
from t2s.logging import configure_logging  # noqa: E402
from t2s.registry.drive_sync import DriveLayout, resolve_storage_root  # noqa: E402
from t2s.training.grpo import run_grpo_training  # noqa: E402


def main() -> None:
    """Run GRPO training using YAML configs plus optional runtime env overrides."""
    configure_logging()
    os.chdir(WORKSPACE_DIR)

    data_cfg = load_data_config(WORKSPACE_DIR / "configs" / "data.yaml")
    grpo_cfg = load_grpo_config(WORKSPACE_DIR / "configs" / "grpo.yaml")
    eval_cfg = load_eval_config(WORKSPACE_DIR / "configs" / "eval.yaml")

    is_smoke = os.environ.get("T2S_SMOKE", "0") == "1"
    run_id = os.environ.get("T2S_RUN_ID", "smoke-grpo-2b" if is_smoke else grpo_cfg.run_name)
    sft_run_id = os.environ.get("T2S_SFT_RUN_ID", "smoke-sft-2b" if is_smoke else "sft-v1")
    split_name = os.environ.get("T2S_SPLIT", "train")
    max_steps_env = os.environ.get("T2S_MAX_STEPS")
    max_steps = int(max_steps_env) if max_steps_env else (2 if is_smoke else None)
    max_train_samples = int(os.environ.get("T2S_MAX_TRAIN_SAMPLES", "16" if is_smoke else "0"))
    max_val_samples = int(os.environ.get("T2S_MAX_VAL_SAMPLES", "20" if is_smoke else "0"))
    num_gen_env = os.environ.get("T2S_NUM_GEN")
    num_gen = int(num_gen_env) if num_gen_env else (2 if is_smoke else None)
    save_steps_env = os.environ.get("T2S_SAVE_STEPS")
    save_steps_override = int(save_steps_env) if save_steps_env else (2 if is_smoke else None)
    eval_steps_env = os.environ.get("T2S_EVAL_STEPS")
    eval_steps_override = int(eval_steps_env) if eval_steps_env else (0 if is_smoke else None)
    eval_batch_size = int(os.environ.get("T2S_EVAL_BATCH_SIZE", "8"))
    eval_val_limit = int(os.environ.get("T2S_EVAL_VAL_LIMIT", "128"))
    lr_env = os.environ.get("T2S_LR")
    per_device_bs_env = os.environ.get("T2S_BATCH_SIZE")
    grad_accum_env = os.environ.get("T2S_GRAD_ACCUM")
    max_comp_env = os.environ.get("T2S_MAX_COMPLETION_LEN")
    use_vllm = os.environ.get("T2S_USE_VLLM", "0") == "1"
    load_in_4bit = os.environ.get("T2S_LOAD_IN_4BIT", "1") == "1"
    resume = os.environ.get("T2S_RESUME", "1") == "1"

    dataset_dir = Path(
        os.environ.get("T2S_DATASET_DIR", f"/content/t2s_data/processed/{data_cfg.dataset_version}")
    )
    sqlite_dir = Path(os.environ.get("T2S_SQLITE_DIR", "/content/t2s_data/database"))
    drive_root = Path(os.environ.get("T2S_DRIVE_ROOT", data_cfg.drive.root_dir))
    resolved_root, _ = resolve_storage_root(drive_root)
    layout = DriveLayout(resolved_root)

    sft_ckpt_dir = layout.run_checkpoint_dir(sft_run_id)
    default_adapter = (
        sft_ckpt_dir / "best_adapter"
        if (sft_ckpt_dir / "best_adapter").is_dir()
        else sft_ckpt_dir / "final_adapter"
    )
    sft_adapter_dir = Path(os.environ.get("T2S_SFT_ADAPTER_DIR", str(default_adapter)))

    summary = run_grpo_training(
        data_cfg=data_cfg,
        grpo_cfg=grpo_cfg,
        eval_cfg=eval_cfg,
        run_id=run_id,
        sft_adapter_dir=sft_adapter_dir,
        dataset_dir=dataset_dir,
        sqlite_dir=sqlite_dir,
        drive_root=resolved_root,
        split_name=split_name,
        max_steps=max_steps,
        max_train_samples=max_train_samples if max_train_samples > 0 else None,
        max_val_samples=max_val_samples if max_val_samples > 0 else None,
        num_generations_override=num_gen,
        load_in_4bit=load_in_4bit,
        use_vllm_override=use_vllm,
        resume=resume,
        save_steps_override=save_steps_override,
        eval_steps_override=eval_steps_override,
        eval_batch_size=eval_batch_size,
        eval_val_limit=eval_val_limit,
        learning_rate_override=float(lr_env) if lr_env else None,
        per_device_batch_size_override=int(per_device_bs_env) if per_device_bs_env else None,
        grad_accum_override=int(grad_accum_env) if grad_accum_env else None,
        max_completion_length_override=int(max_comp_env) if max_comp_env else None,
    )
    print("=== GRPO SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
