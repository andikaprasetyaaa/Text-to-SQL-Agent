"""Pydantic-validated YAML configuration schemas for Text-to-SQL ID."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ColabGpuType = Literal["T4", "L4", "G4", "H100", "A100"]
TrackingBackend = Literal["mlflow", "wandb", "none"]


class StrictBaseModel(BaseModel):
    """Base configuration model rejecting unknown keys."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class DataPathsConfig(StrictBaseModel):
    """Filesystem paths for raw data, validated outputs, processed outputs, and reports."""

    raw_dir: Path
    validated_dir: Path
    processed_dir: Path
    manifest_path: Path
    sqlite_dir: Path
    reports_dir: Path


class IDSpiderConfig(StrictBaseModel):
    """Harvard Dataverse and official author release settings for IDSpider."""

    dataverse_base_url: str
    doi: str
    fallback_idspider_zip_url: str
    fallback_spider_questions_zip_url: str


class SpiderConfig(StrictBaseModel):
    """Reference Spider dataset sources for SQLite DBs and audit."""

    hf_databases_repo: str
    official_github_repo: str
    spider_zip_urls: list[str] = Field(min_length=1)


class SplitConfig(StrictBaseModel):
    """Grouped train/val split settings."""

    val_ratio: float = Field(gt=0.0, lt=0.5)
    group_by: str = "db_id"


class PreprocessingConfig(StrictBaseModel):
    """Schema serialization and sequence length limits."""

    max_seq_length: int = Field(ge=512)
    sample_values_per_column: int = Field(ge=0, le=10)
    manual_audit_sample_size: int = Field(ge=1)


class DriveConfig(StrictBaseModel):
    """Google Drive root path for artifacts and checkpoints."""

    root_dir: str


class DataConfig(StrictBaseModel):
    """Top-level configuration loaded from configs/data.yaml."""

    seed: int = Field(ge=0)
    dataset_version: str = Field(min_length=1)
    paths: DataPathsConfig
    idspider: IDSpiderConfig
    spider: SpiderConfig
    split: SplitConfig
    preprocessing: PreprocessingConfig
    drive: DriveConfig


class LoraConfig(StrictBaseModel):
    """LoRA adapter configuration."""

    r: int = Field(ge=1)
    alpha: int = Field(ge=1)
    dropout: float = Field(ge=0.0, lt=1.0)
    target_modules: list[str] = Field(min_length=1)
    use_gradient_checkpointing: str | bool


class SftTrainingConfig(StrictBaseModel):
    """Hyperparameters for SFT stage."""

    learning_rate: float = Field(gt=0.0)
    num_train_epochs: int = Field(ge=1)
    per_device_train_batch_size: int = Field(ge=1)
    gradient_accumulation_steps: int = Field(ge=1)
    warmup_ratio: float = Field(ge=0.0, le=0.5)
    lr_scheduler_type: str
    optim: str
    weight_decay: float = Field(ge=0.0)
    save_steps: int = Field(ge=1)
    eval_steps: int = Field(ge=1)
    logging_steps: int = Field(ge=1)
    early_stopping_patience: int = Field(ge=1)


class ColabGpuConfig(StrictBaseModel):
    """Colab GPU selection preferences."""

    primary_gpu: ColabGpuType
    fallback_gpu: ColabGpuType


class TrackingConfig(StrictBaseModel):
    """Experiment tracking configuration."""

    backend: TrackingBackend
    tracking_uri: str
    experiment_name: str = Field(min_length=1)


class SftConfig(StrictBaseModel):
    """Top-level configuration loaded from configs/sft.yaml."""

    seed: int = Field(ge=0)
    run_name: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    smoke_model_name: str = Field(min_length=1)
    max_seq_length: int = Field(ge=512)
    load_in_4bit: bool
    bf16: bool
    lora: LoraConfig
    training: SftTrainingConfig
    colab: ColabGpuConfig
    tracking: TrackingConfig


class GrpoTrainingConfig(StrictBaseModel):
    """Hyperparameters for online GRPO stage."""

    num_generations: int = Field(ge=2)
    learning_rate: float = Field(gt=0.0)
    temperature: float = Field(gt=0.0)
    per_device_train_batch_size: int = Field(ge=1)
    gradient_accumulation_steps: int = Field(ge=1)
    num_train_epochs: int = Field(ge=1)
    weight_decay: float = Field(ge=0.0)
    warmup_ratio: float = Field(ge=0.0, le=0.5)
    lr_scheduler_type: str
    optim: str
    save_steps: int = Field(ge=1)
    eval_steps: int = Field(ge=1)
    logging_steps: int = Field(ge=1)
    early_stopping_val_drops: int = Field(ge=1)


class RewardsConfig(StrictBaseModel):
    """Execution-based reward values (PRD §5.3)."""

    exact_match: float
    executable_wrong: float
    invalid_or_error: float

    @model_validator(mode="after")
    def validate_reward_ordering(self) -> RewardsConfig:
        """Ensure reward ordering strictly reflects execution quality."""
        if not (self.exact_match > self.executable_wrong > self.invalid_or_error >= 0.0):
            raise ValueError(
                "Reward ordering must satisfy "
                "exact_match > executable_wrong > invalid_or_error >= 0"
            )
        return self


class GrpoConfig(StrictBaseModel):
    """Top-level configuration loaded from configs/grpo.yaml."""

    seed: int = Field(ge=0)
    run_name: str = Field(min_length=1)
    max_prompt_length: int = Field(ge=256)
    max_completion_length: int = Field(ge=64)
    use_vllm: bool
    training: GrpoTrainingConfig
    rewards: RewardsConfig
    colab: ColabGpuConfig
    tracking: TrackingConfig


class ExecutorConfig(StrictBaseModel):
    """Sandboxed SQLite executor limits (PRD §5.4)."""

    timeout_seconds: float = Field(gt=0.0)
    max_rows: int = Field(ge=1)
    max_workers: int = Field(ge=1)


class ComparisonConfig(StrictBaseModel):
    """Result comparison tolerances (PRD §5.3)."""

    float_tolerance: float = Field(gt=0.0)


class EvaluationConfig(StrictBaseModel):
    """Statistical evaluation and audit parameters (PRD §8)."""

    bootstrap_resamples: int = Field(ge=100)
    confidence_level: float = Field(gt=0.5, lt=1.0)
    error_analysis_min_failures: int = Field(ge=1)
    reload_verification_samples: int = Field(ge=1)
    ood_eval_questions: int = Field(ge=1)


class AgentConfig(StrictBaseModel):
    """Inference agent loop parameters (PRD §9.1)."""

    max_repair_attempts: int = Field(ge=0, le=5)


class EvalConfig(StrictBaseModel):
    """Top-level configuration loaded from configs/eval.yaml."""

    seed: int = Field(ge=0)
    executor: ExecutorConfig
    comparison: ComparisonConfig
    evaluation: EvaluationConfig
    agent: AgentConfig


class ProjectConfig(StrictBaseModel):
    """Aggregated validated configuration across all YAML files."""

    data: DataConfig
    sft: SftConfig
    grpo: GrpoConfig
    eval: EvalConfig


def _load_yaml_dict(path: Path) -> dict[str, object]:
    """Read a YAML file and ensure the root object is a mapping."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Configuration root in {path} must be a YAML mapping")
    return {str(key): value for key, value in raw.items()}


def load_data_config(path: Path = Path("configs/data.yaml")) -> DataConfig:
    """Load and validate data configuration."""
    return DataConfig.model_validate(_load_yaml_dict(path))


def load_sft_config(path: Path = Path("configs/sft.yaml")) -> SftConfig:
    """Load and validate SFT configuration."""
    return SftConfig.model_validate(_load_yaml_dict(path))


def load_grpo_config(path: Path = Path("configs/grpo.yaml")) -> GrpoConfig:
    """Load and validate GRPO configuration."""
    return GrpoConfig.model_validate(_load_yaml_dict(path))


def load_eval_config(path: Path = Path("configs/eval.yaml")) -> EvalConfig:
    """Load and validate evaluation configuration."""
    return EvalConfig.model_validate(_load_yaml_dict(path))


def load_project_config(config_dir: Path = Path("configs")) -> ProjectConfig:
    """Load and validate all project YAML configurations."""
    return ProjectConfig(
        data=load_data_config(config_dir / "data.yaml"),
        sft=load_sft_config(config_dir / "sft.yaml"),
        grpo=load_grpo_config(config_dir / "grpo.yaml"),
        eval=load_eval_config(config_dir / "eval.yaml"),
    )
