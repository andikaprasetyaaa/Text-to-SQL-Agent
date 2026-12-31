"""Unit tests for structured logging and baseline CLI commands."""

from __future__ import annotations

from typer.testing import CliRunner

from t2s.api.cli import app
from t2s.logging import configure_logging, get_git_commit, get_logger

runner = CliRunner()


def test_cli_version() -> None:
    """CLI version command must exit 0 and print package name."""
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "text2sql-id" in result.stdout


def test_cli_validate_config() -> None:
    """CLI validate-config command must pass on repository configs."""
    result = runner.invoke(app, ["validate-config", "--config-dir", "configs"])
    assert result.exit_code == 0
    assert "OK" in result.stdout


def test_logging_and_git_commit() -> None:
    """Structured logger and git commit helper must work without errors."""
    configure_logging("INFO")
    logger = get_logger("test", run_id="test-run")
    logger.info("structured_log_test", value=1)
    commit = get_git_commit()
    assert isinstance(commit, str)
    assert len(commit) > 0
