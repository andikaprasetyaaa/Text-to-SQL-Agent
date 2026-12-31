"""Command-line interface for Text-to-SQL ID."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from t2s import __version__
from t2s.agent.pipeline import HuggingFaceSqlBackend, Text2SqlAgent
from t2s.agent.prompts import format_sft_target
from t2s.config import load_data_config, load_eval_config, load_project_config
from t2s.data.eda import run_eda
from t2s.data.ingest import ingest_datasets
from t2s.data.preprocess import run_preprocessing
from t2s.data.validate import audit_and_validate_dataset
from t2s.evaluation.ood_benchmark import build_ood_benchmark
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


@app.command("build-ood-benchmark")
def build_ood_cmd(
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", help="Output directory for OOD SQLite DB and 50-row Parquet."),
    ] = Path("data/ood"),
) -> None:
    """Build the 50-question non-Spider Indonesian SQLite benchmark (PRD §12)."""
    configure_logging()
    sqlite_root, rows = build_ood_benchmark(output_dir)
    console.print(
        f"[green]OK[/green] Built OOD benchmark ({len(rows)} questions) -> "
        f"{output_dir / 'ood_50.parquet'} | SQLite: {sqlite_root}"
    )


@app.command()
def query(
    db_id: Annotated[str, typer.Option("--db-id", help="Registered SQLite database identifier.")],
    question: Annotated[str, typer.Option("--question", "-q", help="Pertanyaan Bahasa Indonesia.")],
    model_dir: Annotated[
        str,
        typer.Option("--model-dir", help="Local adapter/merged directory or HuggingFace repo ID."),
    ],
    sqlite_dir: Annotated[
        Path,
        typer.Option("--sqlite-dir", help="Root directory containing <db_id>/<db_id>.sqlite."),
    ] = Path("data/raw/spider/database"),
    max_repairs: Annotated[
        int,
        typer.Option("--max-repairs", help="Maximum self-repair retries on SQL error (PRD §9.1)."),
    ] = 2,
    load_in_4bit: Annotated[
        bool,
        typer.Option("--4bit/--no-4bit", help="Load model in 4-bit quantization when supported."),
    ] = True,
) -> None:
    """Run one end-to-end Text-to-SQL agent query from the command line (PRD §9.1)."""
    from rich.table import Table

    configure_logging()
    eval_cfg = load_eval_config()
    backend = HuggingFaceSqlBackend.from_pretrained(model_dir, load_in_4bit=load_in_4bit)
    agent = Text2SqlAgent(backend=backend, sqlite_dir=sqlite_dir, eval_cfg=eval_cfg)
    resp = agent.query(question=question, db_id=db_id, max_repair_attempts=max_repairs)

    console.print(f"[bold]SQL[/bold]: {resp.sql or '(none)'}")
    if resp.ok and resp.columns:
        tbl = Table(title=f"Hasil ({len(resp.rows)} baris)")
        for col in resp.columns:
            tbl.add_column(col)
        for row in resp.rows[:20]:
            tbl.add_row(*[("NULL" if v is None else str(v)) for v in row])
        console.print(tbl)
    console.print(f"[bold]Ringkasan[/bold]: {resp.summary_id}")
    console.print(
        f"[dim]status={'ok' if resp.ok else 'error'} | "
        f"repairs={resp.repair_attempts_used} | latency={resp.total_latency_ms:.1f} ms[/dim]"
    )
    if not resp.ok:
        raise typer.Exit(code=1)


@app.command()
def serve(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8000,
    model_dir: Annotated[
        str | None,
        typer.Option("--model-dir", help="Optional adapter/merged path (sets T2S_MODEL_DIR)."),
    ] = None,
    sqlite_dir: Annotated[
        Path | None,
        typer.Option("--sqlite-dir", help="Optional SQLite root (sets T2S_SQLITE_DIR)."),
    ] = None,
) -> None:
    """Start the FastAPI inference server exposing GET /health and POST /query (PRD §9.1)."""
    import os

    import uvicorn

    if model_dir:
        os.environ["T2S_MODEL_DIR"] = model_dir
    if sqlite_dir:
        os.environ["T2S_SQLITE_DIR"] = str(sqlite_dir)
    uvicorn.run("t2s.api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
