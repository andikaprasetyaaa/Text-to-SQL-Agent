"""Colab entrypoint for atomic Drive model publishing and 20-sample reload verification (PRD §7)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

WORKSPACE_DIR = Path("/content/text2sql-id")
if str(WORKSPACE_DIR / "src") not in sys.path:
    sys.path.insert(0, str(WORKSPACE_DIR / "src"))

from t2s.config import load_project_config  # noqa: E402
from t2s.logging import configure_logging  # noqa: E402
from t2s.registry.drive_sync import DriveLayout  # noqa: E402
from t2s.registry.export import publish_model_bundle, verify_reload_from_drive  # noqa: E402


def main() -> None:
    """Publish trained adapter/tokenizer/metrics/card to Drive and verify reload on 20 rows."""
    configure_logging()
    os.chdir(WORKSPACE_DIR)

    cfg = load_project_config(WORKSPACE_DIR / "configs")
    is_smoke = os.environ.get("T2S_SMOKE", "0") == "1"
    run_id = os.environ.get("T2S_RUN_ID", "smoke-grpo-2b" if is_smoke else cfg.grpo.run_name)
    base_model = os.environ.get(
        "T2S_MODEL_NAME",
        cfg.sft.smoke_model_name if is_smoke else cfg.sft.model_name,
    )
    base_license = os.environ.get("T2S_MODEL_LICENSE", "apache-2.0")
    load_in_4bit = os.environ.get("T2S_LOAD_IN_4BIT", "1") == "1"
    num_reload_samples = int(
        os.environ.get("T2S_RELOAD_SAMPLES", str(cfg.eval.evaluation.reload_verification_samples))
    )

    drive_root = Path(os.environ.get("T2S_DRIVE_ROOT", cfg.data.drive.root_dir))
    layout = DriveLayout(drive_root)
    ckpt_dir = layout.run_checkpoint_dir(run_id)
    adapter_dir = ckpt_dir / "final_adapter"
    tokenizer_dir = ckpt_dir / "final_tokenizer"

    metrics_path = ckpt_dir / "grpo_summary.json"
    if not metrics_path.is_file():
        metrics_path = ckpt_dir / "sft_summary.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {}

    bundle_dir = publish_model_bundle(
        run_id=run_id,
        adapter_dir=adapter_dir,
        tokenizer_dir=tokenizer_dir,
        drive_layout=layout,
        resolved_config=cfg.model_dump(mode="json"),
        metrics=metrics,
        base_model=base_model,
        base_license=base_license,
        dataset_version=cfg.data.dataset_version,
        seed=cfg.grpo.seed,
        notes="Fase 4 smoke test export" if is_smoke else "Production model export",
    )

    dataset_dir = Path(
        os.environ.get("T2S_DATASET_DIR", f"/content/t2s_data/processed/{cfg.data.dataset_version}")
    )
    sqlite_dir = Path(os.environ.get("T2S_SQLITE_DIR", "/content/t2s_data/database"))
    reload_report = verify_reload_from_drive(
        model_bundle_dir=bundle_dir,
        eval_parquet_path=dataset_dir / "val.parquet",
        sqlite_dir=sqlite_dir,
        data_cfg=cfg.data,
        eval_cfg=cfg.eval,
        num_samples=num_reload_samples,
        max_seq_length=cfg.sft.max_seq_length,
        load_in_4bit=load_in_4bit,
    )

    report_out = layout.reports_dir / f"reload_verify_{run_id}.json"
    report_out.write_text(
        json.dumps(reload_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("=== EXPORT & DRIVE RELOAD VERIFICATION ===")
    print(json.dumps(reload_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
