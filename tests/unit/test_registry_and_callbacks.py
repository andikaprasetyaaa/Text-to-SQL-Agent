"""Unit tests for Drive atomic publishing, checksum verification, resume, and callbacks."""

from __future__ import annotations

from pathlib import Path

import pytest

from t2s.registry.drive_sync import (
    DriveLayout,
    atomic_publish_directory,
    find_latest_checkpoint,
    resolve_storage_root,
    verify_checksums,
)
from t2s.registry.export import generate_model_card, publish_model_bundle
from t2s.training.callbacks import ValExEarlyStoppingMonitor, compute_grpo_batch_metrics


def test_atomic_publish_and_checksum_tamper_detection(tmp_path: Path) -> None:
    """Atomic publish writes checksums, renames cleanly, and detects file tampering."""
    staging = tmp_path / "staging"
    (staging / "adapter").mkdir(parents=True)
    (staging / "adapter" / "weights.bin").write_bytes(b"fake-weights-12345")
    (staging / "config.yaml").write_text("seed: 42\n", encoding="utf-8")

    dest = tmp_path / "drive" / "models" / "run-01"
    checksums = atomic_publish_directory(staging, dest)

    assert len(checksums) == 2
    assert (dest / "checksums.sha256").is_file()
    ok, errors = verify_checksums(dest)
    assert ok is True
    assert errors == []

    # Tamper with a published file -> verify_checksums MUST catch it
    (dest / "config.yaml").write_text("seed: 999\n", encoding="utf-8")
    ok_after, errors_after = verify_checksums(dest)
    assert ok_after is False
    assert any("Checksum mismatch" in e for e in errors_after)


def test_find_latest_checkpoint_orders_numerically(tmp_path: Path) -> None:
    """find_latest_checkpoint must pick checkpoint-100 over checkpoint-25 (numeric, not lexical)."""
    ckpt_root = tmp_path / "checkpoints" / "run-01"
    for name in ("checkpoint-5", "checkpoint-25", "checkpoint-100", "other_dir"):
        (ckpt_root / name).mkdir(parents=True)
    latest = find_latest_checkpoint(ckpt_root)
    assert latest is not None
    assert latest.name == "checkpoint-100"


def test_publish_model_bundle_layout_and_model_card(tmp_path: Path) -> None:
    """Published bundle must follow exact PRD §7 layout with valid checksums and model card."""
    adapter = tmp_path / "src_adapter"
    tokenizer = tmp_path / "src_tok"
    adapter.mkdir()
    tokenizer.mkdir()
    (adapter / "adapter_config.json").write_text('{"r": 32}\n', encoding="utf-8")
    (tokenizer / "tokenizer.json").write_text("{}\n", encoding="utf-8")

    layout = DriveLayout(tmp_path / "MyDrive" / "text2sql-id")
    final_dir = publish_model_bundle(
        run_id="smoke-01",
        adapter_dir=adapter,
        tokenizer_dir=tokenizer,
        drive_layout=layout,
        resolved_config={"seed": 42},
        metrics={"ex": 0.5},
        base_model="Qwen/Qwen3.5-2B",
        base_license="apache-2.0",
        dataset_version="v1",
        seed=42,
    )

    for required in (
        "adapter/adapter_config.json",
        "tokenizer/tokenizer.json",
        "merged/README.txt",
        "config.yaml",
        "metrics.json",
        "model_card.md",
        "checksums.sha256",
    ):
        assert (final_dir / required).is_file(), f"Missing bundle artifact: {required}"

    ok, errors = verify_checksums(final_dir)
    assert ok is True and not errors
    card = generate_model_card("smoke-01", "Qwen/Qwen3.5-2B", "apache-2.0", "v1", 42, "abc", {})
    assert "Arctic-Text2SQL-R1" in card


def test_grpo_batch_metrics_zero_gradient_prompt_ratio() -> None:
    """Track reward tiers and percentage of prompt groups with zero reward variance."""
    # Group 1 (4 gens): all 1.0 -> zero gradient
    # Group 2 (4 gens): [1.0, 0.1, 0.0, 0.0] -> has gradient
    rewards = [1.0, 1.0, 1.0, 1.0, 1.0, 0.1, 0.0, 0.0]
    completions = ["SELECT 1"] * 8
    metrics = compute_grpo_batch_metrics(rewards, completions, num_generations=4)
    assert metrics.zero_gradient_prompt_pct == pytest.approx(50.0)
    assert metrics.frac_exact_1_0 == pytest.approx(5 / 8)
    assert metrics.frac_wrong_0_1 == pytest.approx(1 / 8)
    assert metrics.frac_error_0_0 == pytest.approx(2 / 8)


def test_val_ex_early_stopping_triggers_on_3_consecutive_drops() -> None:
    """PRD §5.3: halt if EX val drops 3 consecutive evaluations; reset counter on recovery."""
    mon = ValExEarlyStoppingMonitor(max_consecutive_drops=3)
    assert mon.record(step=50, val_ex=0.60) is False
    assert mon.record(step=100, val_ex=0.58) is False  # drop 1
    assert mon.record(step=150, val_ex=0.55) is False  # drop 2
    assert mon.record(step=200, val_ex=0.57) is False  # recovered -> reset
    assert mon.consecutive_drops == 0
    assert mon.record(step=250, val_ex=0.56) is False  # drop 1
    assert mon.record(step=300, val_ex=0.54) is False  # drop 2
    assert mon.record(step=350, val_ex=0.50) is True  # drop 3 -> STOP!
    assert mon.best_val_ex == pytest.approx(0.60)
    assert mon.best_step == 50


def test_resolve_storage_root_falls_back_when_drive_unmounted(tmp_path: Path) -> None:
    """Unmounted /content/drive paths must fall back cleanly instead of creating fake Drive dirs."""
    fallback = tmp_path / "fallback_store"
    resolved, is_mounted = resolve_storage_root(
        Path("/content/drive/MyDrive/text2sql-id"),
        fallback_root=fallback,
    )
    assert is_mounted is False
    assert resolved == fallback

    local_custom = tmp_path / "custom"
    resolved2, is_mounted2 = resolve_storage_root(local_custom, fallback_root=fallback)
    assert is_mounted2 is False
    assert resolved2 == local_custom
