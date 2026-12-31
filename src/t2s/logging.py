"""Structured logging and reproducibility metadata utilities."""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass
from typing import Any, cast

import structlog


@dataclass(frozen=True)
class RunMetadata:
    """Standard metadata logged with every pipeline run (PRD §10)."""

    run_id: str
    seed: int
    dataset_version: str
    git_commit: str


def get_git_commit() -> str:
    """Return current HEAD commit hash, or 'uncommitted' if unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        commit = result.stdout.strip()
        return commit if commit else "uncommitted"
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "uncommitted"


def configure_logging(level: str = "INFO") -> None:
    """Configure structured JSON logging via structlog."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(level=numeric_level, format="%(message)s")
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str, **context: Any) -> structlog.typing.FilteringBoundLogger:
    """Return a structured logger bound with module name and optional context."""
    logger = cast(structlog.typing.FilteringBoundLogger, structlog.get_logger(name))
    if context:
        return logger.bind(**context)
    return logger
