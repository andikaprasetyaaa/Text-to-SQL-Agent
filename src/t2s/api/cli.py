"""Command-line interface for Text-to-SQL ID."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from t2s import __version__
from t2s.agent.prompts import format_sft_target
from t2s.config import load_data_config, load_eval_config, load_project_config
from t2s.data.eda import run_eda
from t2s.data.ingest import ingest_datasets
from t2s.data.preprocess import run_preprocessing
from t2s.data.validate import audit_and_validate_dataset
from t2s.logging import configure_logging, get_git_commit
from t2s.rewards.execution_reward import score_completion
from t2s.sql.compare import GoldExecutionCache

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


@app.command()
def ingest(
    config_path: Annotated[
        Path,
        typer.Option("--config", help="Path to configs/data.yaml."),
    ] = Path("configs/data.yaml"),
    force: Annotated[
        bool,
        typer.Option("--force", help="Force re-download and re-extraction of archives."),
    ] = False,
) -> None:
    """Download IDSpider & Spider SQLite datasets and write data/manifest.json."""
    configure_logging()
    cfg = load_data_config(config_path)
    manifest = ingest_datasets(cfg, force=force)
    console.print(
        f"[green]OK[/green] Ingested {len(manifest['artifacts'])} artifacts, "
        f"{manifest['sqlite_database_count']} SQLite DBs -> {cfg.paths.manifest_path}"
    )


@app.command()
def validate(
    data_config: Annotated[
        Path,
        typer.Option("--data-config", help="Path to configs/data.yaml."),
    ] = Path("configs/data.yaml"),
    eval_config: Annotated[
        Path,
        typer.Option("--eval-config", help="Path to configs/eval.yaml."),
    ] = Path("configs/eval.yaml"),
) -> None:
    """Validate schemas, execute gold SQL & translation audits, and assert 100% row accounting."""
    configure_logging()
    d_cfg = load_data_config(data_config)
    e_cfg = load_eval_config(eval_config)
    _, summary = audit_and_validate_dataset(d_cfg, e_cfg)
    console.print(
        f"[green]OK[/green] Accounted {summary['total_accounted_rows']}/"
        f"{summary['total_raw_rows']} rows | statuses={summary['status_counts']}"
    )


@app.command()
def eda(
    data_config: Annotated[
        Path,
        typer.Option("--data-config", help="Path to configs/data.yaml."),
    ] = Path("configs/data.yaml"),
    manual_audit: Annotated[
        Path | None,
        typer.Option(
            "--manual-audit",
            help="Optional JSON file with manual 100-sample Indonesian quality audit findings.",
        ),
    ] = None,
) -> None:
    """Generate reports/eda.md, PNG charts, and 100-sample audit file."""
    configure_logging()
    d_cfg = load_data_config(data_config)
    default_audit = d_cfg.paths.reports_dir / "id_quality_audit_100.json"
    audit_path = manual_audit if manual_audit is not None else default_audit
    stats = run_eda(d_cfg, manual_audit_findings_path=audit_path)
    console.print(
        f"[green]OK[/green] EDA complete: {stats['total_rows']} rows, "
        f"{len(stats['charts'])} charts -> {d_cfg.paths.reports_dir / 'eda.md'}"
    )


@app.command()
def preprocess(
    data_config: Annotated[
        Path,
        typer.Option("--data-config", help="Path to configs/data.yaml."),
    ] = Path("configs/data.yaml"),
) -> None:
    """Run Fase 2 preprocessing: DDL serialization, grouped db_id split, versioned Parquet."""
    configure_logging()
    d_cfg = load_data_config(data_config)
    meta = run_preprocessing(d_cfg)
    counts = meta["counts"]
    console.print(
        f"[green]OK[/green] Preprocessed v={meta['dataset_version']} | "
        f"train={counts['train']}, val={counts['val']} ({meta['val_ratio_actual']:.1%}), "
        f"train_val_full={counts['train_val_full']}, test={counts['test']}, "
        f"zero_db_leakage={meta['zero_db_leakage_verified']}"
    )


@app.command("verify-gold-reward")
def verify_gold_reward(
    data_config: Annotated[
        Path,
        typer.Option("--data-config", help="Path to configs/data.yaml."),
    ] = Path("configs/data.yaml"),
    eval_config: Annotated[
        Path,
        typer.Option("--eval-config", help="Path to configs/eval.yaml."),
    ] = Path("configs/eval.yaml"),
) -> None:
    """Verify Quality Gate Fase 3: gold vs gold == 1.0 on 100% of GRPO-eligible rows."""
    import pyarrow.parquet as pq

    configure_logging()
    d_cfg = load_data_config(data_config)
    e_cfg = load_eval_config(eval_config)
    parquet_path = d_cfg.paths.processed_dir / d_cfg.dataset_version / "train_val_full.parquet"
    rows = [r for r in pq.read_table(parquet_path).to_pylist() if r["is_grpo_eligible"]]

    cache = GoldExecutionCache(
        timeout_seconds=e_cfg.executor.timeout_seconds,
        max_rows=e_cfg.executor.max_rows,
    )
    passed = 0
    failures: list[tuple[str, str, float, str]] = []
    for row in rows:
        db_id = str(row["db_id"])
        gold_sql = str(row["query"])
        db_path = d_cfg.paths.sqlite_dir / db_id / f"{db_id}.sqlite"
        res = score_completion(
            completion=format_sft_target(gold_sql),
            db_id=db_id,
            db_path=db_path,
            gold_sql=gold_sql,
            gold_cache=cache,
            timeout_seconds=e_cfg.executor.timeout_seconds,
            max_rows=e_cfg.executor.max_rows,
            float_tol=e_cfg.comparison.float_tolerance,
        )
        if res.reward == 1.0:
            passed += 1
        else:
            failures.append((str(row["row_id"]), db_id, res.reward, res.reason))

    cache_out = d_cfg.paths.processed_dir / d_cfg.dataset_version / "gold_exec_cache.json"
    cache.save_json(cache_out)

    if failures:
        console.print(
            f"[red]FAIL[/red] Gold vs gold = 1.0 on {passed}/{len(rows)} rows "
            f"({len(failures)} failures). First 5: {failures[:5]}"
        )
        raise typer.Exit(code=1)

    console.print(
        f"[green]OK[/green] Gold vs gold = 1.0 on {passed}/{len(rows)} (100.00%) GRPO rows | "
        f"cached {len(cache)} unique gold queries -> {cache_out}"
    )


if __name__ == "__main__":
    app()
