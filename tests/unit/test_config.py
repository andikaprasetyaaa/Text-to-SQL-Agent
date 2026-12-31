"""Unit tests for Pydantic YAML configuration validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from t2s.config import (
    ColabGpuConfig,
    RewardsConfig,
    SplitConfig,
    load_project_config,
)


def test_load_default_project_configs() -> None:
    """All four repository YAML configs must load and validate cleanly."""
    cfg = load_project_config(Path("configs"))
    assert cfg.data.dataset_version == "v1"
    assert cfg.data.split.val_ratio == pytest.approx(0.10)
    assert cfg.data.preprocessing.sample_values_per_column == 3
    assert cfg.sft.lora.r == 32
    assert cfg.sft.colab.primary_gpu == "A100"
    assert cfg.grpo.training.num_generations == 8
    assert cfg.grpo.rewards.exact_match == pytest.approx(1.0)
    assert cfg.grpo.rewards.executable_wrong == pytest.approx(0.1)
    assert cfg.grpo.rewards.invalid_or_error == pytest.approx(0.0)
    assert cfg.eval.executor.timeout_seconds == pytest.approx(5.0)
    assert cfg.eval.comparison.float_tolerance == pytest.approx(1e-6)
    assert cfg.eval.agent.max_repair_attempts == 2


def test_extra_keys_are_rejected() -> None:
    """Unknown keys in config models must raise ValidationError."""
    with pytest.raises(ValidationError):
        SplitConfig.model_validate({"val_ratio": 0.1, "group_by": "db_id", "unknown_key": 123})


def test_reward_ordering_validation() -> None:
    """Rewards must strictly satisfy exact_match > executable_wrong > invalid_or_error >= 0."""
    with pytest.raises(ValidationError):
        RewardsConfig(exact_match=0.5, executable_wrong=0.5, invalid_or_error=0.0)
    with pytest.raises(ValidationError):
        RewardsConfig(exact_match=1.0, executable_wrong=0.1, invalid_or_error=-0.1)


def test_invalid_gpu_type_rejected() -> None:
    """Unsupported Colab GPU strings must fail validation."""
    with pytest.raises(ValidationError):
        ColabGpuConfig.model_validate({"primary_gpu": "RTX9999", "fallback_gpu": "T4"})
