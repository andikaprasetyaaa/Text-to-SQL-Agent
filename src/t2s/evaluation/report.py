"""Final evaluation report generator and >=100-failure error analysis taxonomy (PRD §8, §9.1)."""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

from t2s.evaluation.metrics import ExampleEvalRecord, paired_bootstrap_significance

ERROR_CATEGORIES: tuple[str, ...] = (
    "schema_linking",
    "join",
    "literal",
    "aggregation",
    "syntax",
    "defective_translation",
    "format_error",
    "other",
)

_LITERAL_RE = re.compile(r"'([^']*)'")


def _extract_tables_and_cols(sql: str) -> tuple[set[str], set[str]]:
    """Extract lowercase table and column identifiers from a SQLite query AST."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.ParseError:
        return set(), set()
    tables = {t.name.lower() for t in tree.find_all(exp.Table) if t.name}
    cols = {c.name.lower() for c in tree.find_all(exp.Column) if c.name}
    return tables, cols


def _extract_literals(sql: str) -> set[str]:
    """Extract single-quoted string literals (case-insensitive) from SQL."""
    return {m.strip().lower() for m in _LITERAL_RE.findall(sql) if m.strip()}


def classify_failure_category(
    record: ExampleEvalRecord,
    question: str,
) -> tuple[str, str]:
    """Classify an execution failure into PRD §8 error taxonomy with a concise diagnostic note."""
    if not record.valid_format or record.pred_sql is None:
        return "format_error", record.error or "Invalid <think>/```sql format"

    err_lower = (record.error or "").lower()
    if not record.valid_sql:
        if (
            "no such table" in err_lower
            or "no such column" in err_lower
            or "ambiguous column" in err_lower
        ):
            return "schema_linking", record.error or "Missing/ambiguous table or column"
        return "syntax", record.error or "SQLite syntax, guard, or timeout error"

    # Both executed, but results disagreed — inspect AST differences
    try:
        pred_tree = sqlglot.parse_one(record.pred_sql, read="sqlite")
        gold_tree = sqlglot.parse_one(record.gold_sql, read="sqlite")
    except sqlglot.errors.ParseError as exc:
        return "syntax", f"AST parse failed: {exc}"

    gold_lits = _extract_literals(record.gold_sql)
    pred_lits = _extract_literals(record.pred_sql)
    q_lower = question.lower()

    if gold_lits != pred_lits:
        # Check if gold literal is an English value absent from the Indonesian question
        # (classic translation-mismatch failure identified in Fase 1 EDA)
        missing_in_q = [lit for lit in gold_lits if lit not in q_lower and len(lit) >= 3]
        if missing_in_q:
            return (
                "defective_translation",
                f"Gold literal {sorted(gold_lits)} differs from pred {sorted(pred_lits)} "
                f"and absent from Indonesian question",
            )
        return (
            "literal",
            f"Literal mismatch: gold={sorted(gold_lits)} vs pred={sorted(pred_lits)}",
        )

    gold_joins = len(list(gold_tree.find_all(exp.Join)))
    pred_joins = len(list(pred_tree.find_all(exp.Join)))
    if gold_joins != pred_joins:
        return "join", f"JOIN count mismatch: gold={gold_joins} vs pred={pred_joins}"

    gold_aggs = sorted(type(n).__name__ for n in gold_tree.find_all(exp.AggFunc))
    pred_aggs = sorted(type(n).__name__ for n in pred_tree.find_all(exp.AggFunc))
    gold_has_grp = gold_tree.find(exp.Group) is not None
    pred_has_grp = pred_tree.find(exp.Group) is not None
    if gold_aggs != pred_aggs or gold_has_grp != pred_has_grp:
        return (
            "aggregation",
            f"Aggregation/GROUP BY mismatch: gold={gold_aggs}/grp={gold_has_grp} "
            f"vs pred={pred_aggs}/grp={pred_has_grp}",
        )

    gold_tables, gold_cols = _extract_tables_and_cols(record.gold_sql)
    pred_tables, pred_cols = _extract_tables_and_cols(record.pred_sql)
    if gold_tables != pred_tables or gold_cols != pred_cols:
        return (
            "schema_linking",
            f"Tables/columns mismatch: gold_t={sorted(gold_tables)} pred_t={sorted(pred_tables)}",
        )

    return "other", "Executable SQL with logic/predicate/ordering discrepancy"


def build_error_analysis(
    records: list[ExampleEvalRecord],
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Collect and classify all failed examples (target >= 100 failures per PRD §8)."""
    failures: list[dict[str, Any]] = []
    for rec, row in zip(records, rows, strict=True):
        if rec.execution_match:
            continue
        question = str(row.get("question", ""))
        category, note = classify_failure_category(rec, question)
        failures.append(
            {
                "row_id": rec.row_id,
                "db_id": rec.db_id,
                "difficulty": rec.difficulty,
                "category": category,
                "note": note,
                "question": question,
                "gold_sql": rec.gold_sql,
                "pred_sql": rec.pred_sql or "",
                "error": rec.error or "",
            }
        )
    return failures


def write_error_analysis_csv(failures: list[dict[str, Any]], out_path: Path) -> None:
    """Persist structured error analysis table as CSV."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "row_id",
        "db_id",
        "difficulty",
        "category",
        "note",
        "question",
        "gold_sql",
        "pred_sql",
        "error",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(failures)


def _fmt_ci(metric_dict: dict[str, float]) -> str:
    """Format mean + 95% CI in percentage points."""
    return (
        f"{metric_dict['mean'] * 100:.2f}% "
        f"[{metric_dict['ci_low'] * 100:.2f}%, {metric_dict['ci_high'] * 100:.2f}%]"
    )


def render_final_evaluation_report(
    model_summaries: dict[str, dict[str, Any]],
    model_ex_indicators: dict[str, list[float]],
    failures: list[dict[str, Any]],
    ood_summaries: dict[str, dict[str, Any]] | None = None,
    repair_comparison: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    n_resamples: int = 2000,
    seed: int = 42,
) -> str:
    """Render comprehensive PRD §8 + §9.1 `reports/evaluation.md`."""
    meta = metadata or {}
    lines: list[str] = [
        "# Laporan Evaluasi Akhir — Text-to-SQL Agent Bahasa Indonesia (PRD §8)",
        "",
        f"- **Dataset**: IDSpider `{meta.get('dataset_version', 'v1')}` (Test set resmi = official Spider/IDSpider `dev`, dievaluasi 1x per model kandidat final)",
        f"- **Base Model**: `{meta.get('base_model', 'unknown')}`",
        f"- **Git Commit**: `{meta.get('git_commit', 'unknown')}`",
        f"- **GPU**: `{meta.get('gpu_name', 'unknown')}`",
        "",
        "> **Catatan Metodologi (PRD §8)**: Skor Execution Accuracy (EX) pada laporan ini "
        "**tidak boleh dibandingkan langsung** dengan angka pada paper Snowflake Arctic-Text2SQL-R1 "
        "karena dataset (IDSpider), bahasa (Bahasa Indonesia vs Inggris), dan kondisi inferensi berbeda.",
        "",
        "## 1. Perbandingan Wajib pada Test Set (`dev`, n=1.034)",
        "",
        "| Model | EX (95% Bootstrap CI) | Exact Set Match (95% CI) | Valid SQL Rate | Latency p50 / p95 (ms) | Mean Tokens/Jawaban |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for label in ("base", "sft", "sft_grpo"):
        if label not in model_summaries:
            continue
        s = model_summaries[label]
        lat = s["latency_ms"]
        tok = s["tokens_per_answer"]
        lines.append(
            f"| `{label}` | {_fmt_ci(s['ex'])} | {_fmt_ci(s['exact_set_match'])} | "
            f"{s['valid_sql_rate'] * 100:.2f}% | {lat['p50']:.1f} / {lat['p95']:.1f} | "
            f"{tok['mean']:.1f} |"
        )

    lines.extend(["", "## 2. Uji Signifikansi Paired Bootstrap (95% CI)", ""])
    lines.append("| Perbandingan | Delta EX (pp) | 95% CI (pp) | p-value | Signifikan? |")
    lines.append("| --- | ---: | ---: | ---: | --- |")
    for name_a, name_b in (("base", "sft"), ("sft", "sft_grpo"), ("base", "sft_grpo")):
        if name_a in model_ex_indicators and name_b in model_ex_indicators:
            sig = paired_bootstrap_significance(
                model_ex_indicators[name_a],
                model_ex_indicators[name_b],
                n_resamples=n_resamples,
                seed=seed,
            )
            verdict = (
                "Ya (p < 0.05)" if sig["is_significant"] else "Tidak signifikan (CI mencakup 0)"
            )
            lines.append(
                f"| `{name_b}` vs `{name_a}` | {sig['delta_mean'] * 100:+.2f} | "
                f"[{sig['ci_low'] * 100:+.2f}, {sig['ci_high'] * 100:+.2f}] | "
                f"{sig['p_value']:.4f} | {verdict} |"
            )

    primary_key = "sft_grpo" if "sft_grpo" in model_summaries else next(iter(model_summaries))
    primary = model_summaries[primary_key]

    lines.extend(["", f"## 3. Rincian per Tingkat Kesulitan (`{primary_key}`)", ""])
    lines.append("| Tingkat Kesulitan | Jumlah | EX | Valid SQL Rate |")
    lines.append("| --- | ---: | ---: | ---: |")
    for diff, stats in primary.get("by_difficulty", {}).items():
        lines.append(
            f"| `{diff}` | {int(stats['count'])} | {stats['ex'] * 100:.2f}% | "
            f"{stats['valid_sql_rate'] * 100:.2f}% |"
        )

    lines.extend(["", f"## 4. Rincian per Jenis Operasi SQL (`{primary_key}`)", ""])
    lines.append("| Operasi SQL | Jumlah | EX | Valid SQL Rate |")
    lines.append("| --- | ---: | ---: | ---: |")
    for op_name, stats in primary.get("by_operation", {}).items():
        lines.append(
            f"| `{op_name}` | {int(stats['count'])} | {stats['ex'] * 100:.2f}% | "
            f"{stats['valid_sql_rate'] * 100:.2f}% |"
        )

    lines.extend(["", f"## 5. Rincian per Database (`{primary_key}`)", ""])
    lines.append("| Database (`db_id`) | Jumlah | EX | Valid SQL Rate |")
    lines.append("| --- | ---: | ---: | ---: |")
    for db_name, stats in primary.get("by_database", {}).items():
        lines.append(
            f"| `{db_name}` | {int(stats['count'])} | {stats['ex'] * 100:.2f}% | "
            f"{stats['valid_sql_rate'] * 100:.2f}% |"
        )

    if repair_comparison:
        lines.extend(
            [
                "",
                "## 6. Evaluasi Agent Inference: Tanpa vs Dengan Loop Perbaikan (PRD §9.1)",
                "",
                "| Mode Inference | EX | Valid SQL Rate | Rata-rata Percobaan Repair |",
                "| --- | ---: | ---: | ---: |",
                f"| Tanpa Repair (`max_repair_attempts=0`) | "
                f"{repair_comparison['no_repair']['ex']['mean'] * 100:.2f}% | "
                f"{repair_comparison['no_repair']['valid_sql_rate'] * 100:.2f}% | 0.00 |",
                f"| Dengan Repair (`max_repair_attempts=2`) | "
                f"{repair_comparison['with_repair']['ex']['mean'] * 100:.2f}% | "
                f"{repair_comparison['with_repair']['valid_sql_rate'] * 100:.2f}% | "
                f"{repair_comparison.get('mean_repairs_used', 0.0):.2f} |",
            ]
        )

    counts = Counter(f["category"] for f in failures)
    total_fail = len(failures)
    lines.extend(
        [
            "",
            f"## 7. Error Analysis Kegagalan (`{primary_key}`, total={total_fail} kegagalan)",
            "",
            "| Kategori Kegagalan | Jumlah | Persentase |",
            "| --- | ---: | ---: |",
        ]
    )
    for cat, cnt in counts.most_common():
        pct = (cnt / total_fail * 100.0) if total_fail else 0.0
        lines.append(f"| `{cat}` | {cnt} | {pct:.1f}% |")

    if failures:
        lines.extend(["", "### Contoh Kegagalan Representatif (10 Sampel Pertama)", ""])
        lines.append("| Row ID | DB | Kategori | Pertanyaan | Diagnosa |")
        lines.append("| --- | --- | --- | --- | --- |")
        for item in failures[:10]:
            q_short = str(item["question"]).replace("|", "\\|")[:80]
            note_short = str(item["note"]).replace("|", "\\|")[:90]
            lines.append(
                f"| `{item['row_id']}` | `{item['db_id']}` | `{item['category']}` | "
                f"{q_short} | {note_short} |"
            )

    if ood_summaries:
        lines.extend(
            [
                "",
                "## 8. Uji Generalisasi Out-of-Distribution (50 Pertanyaan Bahasa Indonesia, DB Baru `toko_buku_nusantara`, PRD §12)",
                "",
                "| Model | OOD EX (95% CI) | Valid SQL Rate | Exact Set Match |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for label in ("base", "sft", "sft_grpo"):
            if label not in ood_summaries:
                continue
            s = ood_summaries[label]
            lines.append(
                f"| `{label}` | {_fmt_ci(s['ex'])} | {s['valid_sql_rate'] * 100:.2f}% | "
                f"{_fmt_ci(s['exact_set_match'])} |"
            )

    return "\n".join(lines) + "\n"
