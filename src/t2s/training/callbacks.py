"""Training monitoring, GRPO zero-gradient tracking, early stopping, and MLflow logging."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from t2s.logging import get_logger
from t2s.registry.drive_sync import flush_filesystem

logger = get_logger(__name__)


@dataclass
class GrpoBatchMetrics:
    """Per-step GRPO rollout health metrics required by PRD §5.3."""

    mean_reward: float
    frac_exact_1_0: float
    frac_wrong_0_1: float
    frac_error_0_0: float
    zero_gradient_prompt_pct: float
    mean_completion_chars: float
    p95_completion_chars: float


def compute_grpo_batch_metrics(
    rewards: list[float],
    completions: list[str],
    num_generations: int,
) -> GrpoBatchMetrics:
    """Compute reward distribution, zero-variance prompt ratio, and output lengths (PRD §5.3)."""
    if not rewards:
        return GrpoBatchMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    n = len(rewards)
    arr = np.asarray(rewards, dtype=np.float64)
    frac_exact = float(np.mean(arr >= 0.99))
    frac_wrong = float(np.mean((arr > 0.05) & (arr < 0.99)))
    frac_error = float(np.mean(arr <= 0.05))

    # Measure fraction of prompt groups where all K completions received the exact same reward
    zero_grad_groups = 0
    total_groups = 0
    if num_generations >= 2 and n >= num_generations:
        for start in range(0, n - num_generations + 1, num_generations):
            group = arr[start : start + num_generations]
            total_groups += 1
            if float(np.max(group) - np.min(group)) < 1e-9:
                zero_grad_groups += 1

    zero_grad_pct = (zero_grad_groups / total_groups * 100.0) if total_groups > 0 else 0.0
    lengths = np.asarray([len(c) for c in completions], dtype=np.float64)

    return GrpoBatchMetrics(
        mean_reward=float(arr.mean()),
        frac_exact_1_0=frac_exact,
        frac_wrong_0_1=frac_wrong,
        frac_error_0_0=frac_error,
        zero_gradient_prompt_pct=zero_grad_pct,
        mean_completion_chars=float(lengths.mean()) if len(lengths) else 0.0,
        p95_completion_chars=float(np.percentile(lengths, 95)) if len(lengths) else 0.0,
    )


@dataclass
class ValExEarlyStoppingMonitor:
    """Early stopping state machine: halts if EX val drops 3 consecutive evaluations (PRD §5.3)."""

    max_consecutive_drops: int = 3
    best_val_ex: float = -1.0
    best_step: int = -1
    last_val_ex: float | None = None
    consecutive_drops: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def record(self, step: int, val_ex: float) -> bool:
        """Record a new EX val measurement; return True if training should stop early."""
        is_best = val_ex > self.best_val_ex
        if is_best:
            self.best_val_ex = val_ex
            self.best_step = step

        if self.last_val_ex is not None and val_ex < self.last_val_ex:
            self.consecutive_drops += 1
        else:
            self.consecutive_drops = 0

        self.last_val_ex = val_ex
        should_stop = self.consecutive_drops >= self.max_consecutive_drops
        self.history.append(
            {
                "step": step,
                "val_ex": val_ex,
                "best_val_ex": self.best_val_ex,
                "consecutive_drops": self.consecutive_drops,
                "should_stop": should_stop,
            }
        )
        logger.info(
            "val_ex_evaluated",
            step=step,
            val_ex=round(val_ex, 4),
            best_val_ex=round(self.best_val_ex, 4),
            consecutive_drops=self.consecutive_drops,
            should_stop=should_stop,
        )
        return should_stop


def build_val_ex_callback(
    monitor: ValExEarlyStoppingMonitor,
    eval_fn: Callable[[Any, Any], dict[str, Any]],
    eval_steps: int,
    checkpoint_dir: Path,
    tokenizer: Any,
) -> Any:
    """Build a HuggingFace TrainerCallback for periodic EX val evaluation and early stopping.

    Lazy-imports `transformers.TrainerCallback` so CPU-only tests never require transformers.
    """
    from transformers import TrainerCallback

    best_adapter_dir = checkpoint_dir / "best_adapter"
    best_tokenizer_dir = checkpoint_dir / "best_tokenizer"
    history_path = checkpoint_dir / "val_ex_history.json"

    class _ValExTrainerCallback(TrainerCallback):  # type: ignore[misc]
        def __init__(self) -> None:
            self._last_evaluated_step = -1

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            del args
            step = int(state.global_step)
            if eval_steps <= 0 or step <= 0 or step == self._last_evaluated_step:
                return control
            if step % eval_steps != 0:
                return control

            model = kwargs.get("model")
            if model is None:
                return control

            self._last_evaluated_step = step
            prev_best = monitor.best_val_ex
            val_summary = eval_fn(model, tokenizer)
            val_ex = float(val_summary.get("ex", {}).get("mean", 0.0))
            should_stop = monitor.record(step=step, val_ex=val_ex)

            if val_ex > prev_best:
                best_adapter_dir.mkdir(parents=True, exist_ok=True)
                best_tokenizer_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(best_adapter_dir))
                tokenizer.save_pretrained(str(best_tokenizer_dir))
                logger.info(
                    "saved_new_best_adapter",
                    step=step,
                    val_ex=round(val_ex, 4),
                    path=str(best_adapter_dir),
                )

            history_path.write_text(
                json.dumps(monitor.history, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            flush_filesystem()

            if should_stop:
                logger.warning(
                    "val_ex_early_stopping_triggered",
                    step=step,
                    best_val_ex=round(monitor.best_val_ex, 4),
                    best_step=monitor.best_step,
                    consecutive_drops=monitor.consecutive_drops,
                )
                control.should_training_stop = True
            return control

    return _ValExTrainerCallback()
