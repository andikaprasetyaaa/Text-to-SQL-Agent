"""Command-line interface for Text-to-SQL ID."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from t2s import __version__
from t2s.config import load_project_config
from t2s.logging import configure_logging, get_git_commit

app = typer.Typer(
    name="t2s",
    help="Text-to-SQL Agent Bahasa Indonesia (SFT + GRPO).",
    no_args_is_help=True,
)
console = Console()


@app.command()
def version() -> None:
    """Print package version and current git commit."""
    console.print(f"text2sql-id {__version__} (commit: {get_git_commit()})")


@app.command("validate-config")
def validate_config(
    config_dir: Annotated[
        Path,
        typer.Option(
            "--config-dir",
            help="Directory containing data.yaml, sft.yaml, grpo.yaml, and eval.yaml.",
        ),
    ] = Path("configs"),
) -> None:
    """Validate all YAML configuration files against Pydantic schemas."""
    configure_logging()
    cfg = load_project_config(config_dir)
    console.print(
        f"[green]OK[/green] Validated configs in '{config_dir}' "
        f"(dataset_version={cfg.data.dataset_version}, "
        f"model={cfg.sft.model_name}, "
        f"gpu={cfg.sft.colab.primary_gpu})."
    )


if __name__ == "__main__":
    app()
