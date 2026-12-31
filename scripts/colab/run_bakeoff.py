"""Colab entrypoint for Fase 5 model bake-off (zero-shot + identical short-SFT on val)."""

import json
import os
import sys
from pathlib import Path

WORKSPACE_DIR = Path("/content/text2sql-id")
if str(WORKSPACE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR / "src"))

from t2s.config import load_data_config, load_eval_config, load_sft_config  # noqa: E402
from t2s.logging import configure_logging  # noqa: E402
from t2s.training.bakeoff import run_bakeoff_suite  # noqa: E402


def main() -> None:
    """Run Fase 5 bake-off across verified Hugging Face candidates."""
    configure_logging()
    os.chdir(WORKSPACE_DIR)

    data_cfg = load_data_config(WORKSPACE_DIR / "configs" / "data.yaml")
    sft_cfg = load_sft_config(WORKSPACE_DIR / "configs" / "sft.yaml")
    eval_cfg = load_eval_config(WORKSPACE_DIR / "configs" / "eval.yaml")

    val_limit = int(os.environ.get("T2S_BAKEOFF_VAL_LIMIT", "100"))
    short_steps = int(os.environ.get("T2S_BAKEOFF_SFT_STEPS", "30"))
    short_samples = int(os.environ.get("T2S_BAKEOFF_TRAIN_SAMPLES", "480"))

    dataset_dir = Path(
        os.environ.get("T2S_DATASET_DIR", f"/content/t2s_data/processed/{data_cfg.dataset_version}")
    )
    sqlite_dir = Path(os.environ.get("T2S_SQLITE_DIR", "/content/t2s_data/database"))
    drive_root = Path(os.environ.get("T2S_DRIVE_ROOT", data_cfg.drive.root_dir))

    payload = run_bakeoff_suite(
        data_cfg=data_cfg,
        sft_cfg=sft_cfg,
        eval_cfg=eval_cfg,
        dataset_dir=dataset_dir,
        sqlite_dir=sqlite_dir,
        drive_root=drive_root,
        val_sample_limit=val_limit if val_limit > 0 else None,
        short_sft_steps=short_steps,
        short_sft_train_samples=short_samples,
    )
    print("=== BAKE-OFF SUMMARY ===")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
