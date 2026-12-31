"""Exploratory Data Analysis, charts, leakage checks, and 100-sample manual audit export."""

from __future__ import annotations

import json
import random
import re
import sqlite3
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

from t2s.config import DataConfig
from t2s.data.validate import AuditedRow, classify_sql_difficulty
from t2s.logging import get_logger

matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def _approx_token_count(text: str) -> int:
    """Fast deterministic token approximation for EDA distributions."""
    return len(_TOKEN_RE.findall(text))


def _estimate_schema_tokens(sqlite_dir: Path, db_ids: set[str]) -> dict[str, int]:
    """Estimate serialized DDL token lengths per database directly from SQLite metadata."""
    lengths: dict[str, int] = {}
    for db_id in sorted(db_ids):
        db_path = sqlite_dir / db_id / f"{db_id}.sqlite"
        uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            cur = conn.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL"
            )
            ddl = "\n".join(str(row[0]) for row in cur.fetchall())
            # Add approximate budget for 3 sample values per column
            table_names = [
                str(r[0])
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            ]
            col_count = 0
            for tbl in table_names:
                col_count += len(conn.execute(f'PRAGMA table_info("{tbl}")').fetchall())
            lengths[db_id] = _approx_token_count(ddl) + col_count * 6
        finally:
            conn.close()
    return lengths


def _percentiles(values: list[int]) -> dict[str, float]:
    """Compute summary stats (min, p50, p90, p95, max, mean) for a list of ints."""
    if not values:
        return {"min": 0.0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(arr)),
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def load_audited_rows(validated_dir: Path) -> list[AuditedRow]:
    """Load audited rows JSONL produced by Phase 1 validation."""
    audited_path = validated_dir / "audited_rows.jsonl"
    if not audited_path.is_file():
        raise FileNotFoundError(f"Audited rows file not found: {audited_path}")
    rows: list[AuditedRow] = []
    with audited_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(AuditedRow.model_validate_json(line))
    return rows


def export_manual_audit_sample(
    rows: list[AuditedRow],
    sample_size: int,
    seed: int,
    output_path: Path,
) -> list[dict[str, Any]]:
    """Sample deterministic random Indonesian examples for manual quality audit (PRD §3.2)."""
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(rows)), k=min(sample_size, len(rows))))
    samples: list[dict[str, Any]] = []
    for idx in indices:
        row = rows[idx]
        samples.append(
            {
                "row_id": row.row_id,
                "source_split": row.source_split,
                "db_id": row.db_id,
                "question_id": row.question,
                "question_en": row.question_en,
                "query_final": row.query_final,
                "status": row.status,
            }
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(samples, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return samples


def _plot_charts(
    rows: list[AuditedRow],
    difficulties: Sequence[str],
    q_lens: list[int],
    schema_lens: list[int],
    sql_lens: list[int],
    figures_dir: Path,
) -> list[str]:
    """Generate EDA charts as PNG files and return relative filenames."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    created: list[str] = []

    # 1. Status & split breakdown
    status_order = ["sft+grpo", "sft_only", "repaired", "quarantined", "eval"]
    status_counts: Counter[str] = Counter(r.status for r in rows)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    vals = [status_counts.get(s, 0) for s in status_order]
    bars = ax.bar(status_order, vals, color=["#2b8a3e", "#1971c2", "#f08c00", "#c92a2a", "#5f3dc4"])
    ax.set_title("100% Row Accounting by Pipeline Status (IDSpider)")
    ax.set_ylabel("Row Count")
    for bar, val in zip(bars, vals, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(vals) * 0.01,
            str(val),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    fig.tight_layout()
    f1 = "split_and_status.png"
    fig.savefig(figures_dir / f1, dpi=150)
    plt.close(fig)
    created.append(f1)

    # 2. Difficulty distribution by split
    diff_order = ["easy", "medium", "hard", "extra"]
    train_diffs = Counter(
        d for r, d in zip(rows, difficulties, strict=True) if r.source_split == "train"
    )
    dev_diffs = Counter(
        d for r, d in zip(rows, difficulties, strict=True) if r.source_split == "dev"
    )
    x = np.arange(len(diff_order))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(
        x - width / 2,
        [train_diffs.get(d, 0) for d in diff_order],
        width,
        label="train",
        color="#1971c2",
    )
    ax.bar(
        x + width / 2,
        [dev_diffs.get(d, 0) for d in diff_order],
        width,
        label="dev (test)",
        color="#f08c00",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(diff_order)
    ax.set_title("SQL Difficulty Distribution by Split")
    ax.set_ylabel("Row Count")
    ax.legend()
    fig.tight_layout()
    f2 = "difficulty_distribution.png"
    fig.savefig(figures_dir / f2, dpi=150)
    plt.close(fig)
    created.append(f2)

    # 3. Token length histograms (question, schema DDL estimate, SQL)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax_i, data, title, color in [
        (axes[0], q_lens, "Question Tokens (ID)", "#1971c2"),
        (axes[1], schema_lens, "Estimated Schema DDL Tokens", "#2b8a3e"),
        (axes[2], sql_lens, "Gold SQL Tokens", "#7048e8"),
    ]:
        ax_i.hist(data, bins=40, color=color, alpha=0.85, edgecolor="white")
        ax_i.set_title(title)
        ax_i.set_xlabel("Approx Tokens")
        ax_i.set_ylabel("Rows")
    fig.tight_layout()
    f3 = "token_lengths.png"
    fig.savefig(figures_dir / f3, dpi=150)
    plt.close(fig)
    created.append(f3)

    # 4. Top 20 databases by row count
    db_counts = Counter(r.db_id for r in rows).most_common(20)
    fig, ax = plt.subplots(figsize=(9, 6))
    names = [k for k, _ in reversed(db_counts)]
    counts = [v for _, v in reversed(db_counts)]
    ax.barh(names, counts, color="#0c8599")
    ax.set_title("Top 20 Databases by Row Count")
    ax.set_xlabel("Rows")
    fig.tight_layout()
    f4 = "top_databases.png"
    fig.savefig(figures_dir / f4, dpi=150)
    plt.close(fig)
    created.append(f4)

    return created


def run_eda(
    data_cfg: DataConfig,
    manual_audit_findings_path: Path | None = None,
) -> dict[str, Any]:
    """Generate full EDA statistics, PNG charts, 100-sample audit file, and reports/eda.md."""
    rows = load_audited_rows(data_cfg.paths.validated_dir)
    manifest = json.loads(data_cfg.paths.manifest_path.read_text(encoding="utf-8"))
    val_summary = json.loads(
        (data_cfg.paths.validated_dir / "validation_summary.json").read_text(encoding="utf-8")
    )

    train_rows = [r for r in rows if r.source_split == "train"]
    dev_rows = [r for r in rows if r.source_split == "dev"]

    difficulties = [classify_sql_difficulty(r.query_final) for r in rows]
    diff_by_split = {
        "train": dict(
            Counter(d for r, d in zip(rows, difficulties, strict=True) if r.source_split == "train")
        ),
        "dev": dict(
            Counter(d for r, d in zip(rows, difficulties, strict=True) if r.source_split == "dev")
        ),
    }

    db_schema_tokens = _estimate_schema_tokens(
        data_cfg.paths.sqlite_dir,
        {r.db_id for r in rows},
    )
    q_lens = [_approx_token_count(r.question) for r in rows]
    schema_lens = [db_schema_tokens[r.db_id] for r in rows]
    sql_lens = [_approx_token_count(r.query_final) for r in rows]
    total_lens = [q + s + sql for q, s, sql in zip(q_lens, schema_lens, sql_lens, strict=True)]

    # Duplicate & cross-split leakage checks
    train_db_ids = {r.db_id for r in train_rows}
    dev_db_ids = {r.db_id for r in dev_rows}
    db_overlap = sorted(train_db_ids & dev_db_ids)

    train_q_norm = {r.question.strip().lower() for r in train_rows}
    dev_q_norm = {r.question.strip().lower() for r in dev_rows}
    q_overlap = sorted(train_q_norm & dev_q_norm)

    train_sql_norm = {r.query_final.strip().lower() for r in train_rows}
    dev_sql_norm = {r.query_final.strip().lower() for r in dev_rows}
    sql_overlap = sorted(train_sql_norm & dev_sql_norm)

    dup_q_all = len(rows) - len({(r.db_id, r.question.strip().lower()) for r in rows})
    dup_sql_all = len(rows) - len({(r.db_id, r.query_final.strip().lower()) for r in rows})

    reports_dir = data_cfg.paths.reports_dir
    figures_dir = reports_dir / "figures"
    chart_files = _plot_charts(rows, difficulties, q_lens, schema_lens, sql_lens, figures_dir)

    sample_path = reports_dir / "id_quality_sample_100.json"
    export_manual_audit_sample(
        rows,
        sample_size=data_cfg.preprocessing.manual_audit_sample_size,
        seed=data_cfg.seed,
        output_path=sample_path,
    )

    manual_audit_section = (
        f"Sampel acak 100 baris telah diekspor ke `{sample_path.as_posix()}` "
        "(menunggu anotasi audit manual)."
    )
    if manual_audit_findings_path and manual_audit_findings_path.is_file():
        audit_data = json.loads(manual_audit_findings_path.read_text(encoding="utf-8"))
        cat_counts = audit_data.get("category_counts", {})
        cat_lines = "\n".join(
            f"| `{cat}` | {cnt} | {cnt / audit_data['total_audited'] * 100:.1f}% |"
            for cat, cnt in cat_counts.items()
        )
        examples_lines = "\n".join(
            f"- **`{ex['row_id']}`** (`{ex['db_id']}`, kategori `{ex['category']}`): "
            f'"{ex["question_id"]}" *(EN: "{ex["question_en"]}")* — {ex["note"]}'
            for ex in audit_data.get("notable_examples", [])
        )
        manual_audit_section = (
            f"Audit manual terhadap **{audit_data['total_audited']} sampel acak** "
            f"(`seed={data_cfg.seed}`, berkas `{sample_path.as_posix()}` & "
            f"`{manual_audit_findings_path.as_posix()}`):\n\n"
            "| Kategori Mutu Bahasa Indonesia | Jumlah | Persentase |\n"
            "| --- | ---: | ---: |\n"
            f"{cat_lines}\n\n"
            f"**Ringkasan temuan:** {audit_data.get('summary', '')}\n\n"
            "**Contoh temuan representatif:**\n"
            f"{examples_lines}"
        )

    db_row_counts = Counter(r.db_id for r in rows)
    db_counts_vals = list(db_row_counts.values())

    ta = val_summary["translation_audit"]
    mismatch_md = "\n".join(
        f"- `{m['row_id']}` (`{m['db_id']}`): raw=`{m['raw_exec_outcome']}` vs "
        f"spider_en=`{m['spider_en_exec_outcome']}`, repair=`{m['repair_reason']}`\n"
        f"  - IDSpider SQL: `{m['query_raw']}`\n"
        f"  - Spider EN SQL: `{m['query_spider_en']}`"
        for m in ta["sample_mismatches"][:10]
    )
    if not mismatch_md:
        mismatch_md = "- Tidak ditemukan mismatch eksekusi."

    quarantine_md = "\n".join(
        f"- `{q['row_id']}` (`{q['db_id']}`): `{q['quarantine_reason']}` — SQL: `{q['query_raw']}`"
        for q in ta["sample_quarantined"][:10]
    )
    if not quarantine_md:
        quarantine_md = "- Tidak ada baris yang dikarantina (0 baris)."

    over_max_seq = sum(1 for t in total_lens if t > data_cfg.preprocessing.max_seq_length)

    eda_stats: dict[str, Any] = {
        "total_rows": len(rows),
        "split_counts": val_summary["split_counts"],
        "status_counts": val_summary["status_counts"],
        "training_eligibility_counts": val_summary["training_eligibility_counts"],
        "difficulty_by_split": diff_by_split,
        "token_stats": {
            "question": _percentiles(q_lens),
            "schema_ddl_est": _percentiles(schema_lens),
            "sql": _percentiles(sql_lens),
            "total_est": _percentiles(total_lens),
            "rows_exceeding_max_seq_length_est": over_max_seq,
        },
        "duplicates": {
            "duplicate_db_question_pairs": dup_q_all,
            "duplicate_db_sql_pairs": dup_sql_all,
        },
        "cross_split_leakage": {
            "db_id_overlap_count": len(db_overlap),
            "db_id_overlap": db_overlap,
            "exact_question_overlap_count": len(q_overlap),
            "exact_sql_overlap_count": len(sql_overlap),
        },
        "charts": chart_files,
    }

    dv_probe = manifest["dataverse_probe"]
    q_s = eda_stats["token_stats"]["question"]
    sc_s = eda_stats["token_stats"]["schema_ddl_est"]
    sq_s = eda_stats["token_stats"]["sql"]
    tot_s = eda_stats["token_stats"]["total_est"]

    report_md = f"""# Exploratory Data Analysis (EDA) — IDSpider Text-to-SQL

Dokumen ini dihasilkan otomatis oleh `src/t2s/data/eda.py` pada dataset versi `{data_cfg.dataset_version}` (`git commit: {manifest["git_commit"]}`).

## 1. Sumber Data, Lisensi & Provenance (`data/manifest.json`)

- **DOI Target (PRD §2)**: `{manifest["idspider_doi"]}` (Harvard Dataverse)
  - Status probe Dataverse API: `{dv_probe["status"]}` (`http_status={dv_probe["http_status"]}`, `{dv_probe["reason"]}`)
  - Fallback resmi yang dipakai: {dv_probe["fallback_provenance"]}
- **SQLite Databases**: `{manifest["sqlite_database_count"]}` file `.sqlite` terverifikasi di `{manifest["sqlite_dir"]}` (100% `db_id` di dataset memiliki file SQLite yang bisa dibuka read-only).
- **Lisensi**:
  - IDSpider mewarisi lisensi Spider asli (**CC BY-SA 4.0**); repositori konversi `airlab-unsri/Spider-Dataset-Conversion-Indonesian` berlisensi **MIT**.
  - Seluruh checksum SHA-256 artefak mentah tercatat di `data/manifest.json`.

## 2. Akuntansi 100% Data & Struktur Split

- **Total baris mentah**: **{val_summary["total_raw_rows"]}** (`train`: {val_summary["split_counts"].get("train", 0)}, `dev` resmi sebagai `test`: {val_summary["split_counts"].get("dev", 0)})
- **Total baris tercatat status**: **{val_summary["total_accounted_rows"]}** (`accounting_100pct_ok={val_summary["accounting_100pct_ok"]}`)

| Status (Saling Lepas) | Jumlah Baris | Persentase | Keterangan |
| --- | ---: | ---: | --- |
| `sft+grpo` | {val_summary["status_counts"]["sft+grpo"]} | {val_summary["status_counts"]["sft+grpo"] / len(rows) * 100:.2f}% | Train valid, gold SQL non-kosong |
| `sft_only` | {val_summary["status_counts"]["sft_only"]} | {val_summary["status_counts"]["sft_only"] / len(rows) * 100:.2f}% | Train valid, gold SQL menghasilkan 0 baris (tidak masuk GRPO) |
| `repaired` | {val_summary["status_counts"]["repaired"]} | {val_summary["status_counts"]["repaired"] / len(rows) * 100:.2f}% | Train berhasil diperbaiki secara deterministik |
| `quarantined` | {val_summary["status_counts"]["quarantined"]} | {val_summary["status_counts"]["quarantined"] / len(rows) * 100:.2f}% | Train tetap gagal dieksekusi setelah perbaikan |
| `eval` | {val_summary["status_counts"]["eval"]} | {val_summary["status_counts"]["eval"] / len(rows) * 100:.2f}% | Split `dev` resmi (test set, tidak pernah dilatih) |
| **TOTAL** | **{len(rows)}** | **100.00%** | **Nol sampling / nol baris hilang** |

**Eligibilitas Training Efektif (termasuk baris `repaired`)**:
- Masuk **SFT + GRPO**: **{val_summary["training_eligibility_counts"]["sft+grpo"]}** baris
- Masuk **SFT-only** (hasil kosong): **{val_summary["training_eligibility_counts"]["sft_only"]}** baris
- Tidak dilatih (`eval` + `quarantined`): **{val_summary["training_eligibility_counts"]["none"]}** baris

![Status & Split](figures/split_and_status.png)

## 3. Distribusi Database & Tingkat Kesulitan SQL

- **Database unik**: {val_summary["unique_databases_total"]} total (`train`: {val_summary["unique_databases_by_split"]["train"]}, `dev`: {val_summary["unique_databases_by_split"]["dev"]}).
- **Baris per database**: min={min(db_counts_vals)}, median={np.median(db_counts_vals):.1f}, max={max(db_counts_vals)}.

| Tingkat Kesulitan | Train | Dev (Test) |
| --- | ---: | ---: |
| `easy` | {diff_by_split["train"].get("easy", 0)} | {diff_by_split["dev"].get("easy", 0)} |
| `medium` | {diff_by_split["train"].get("medium", 0)} | {diff_by_split["dev"].get("medium", 0)} |
| `hard` | {diff_by_split["train"].get("hard", 0)} | {diff_by_split["dev"].get("hard", 0)} |
| `extra` | {diff_by_split["train"].get("extra", 0)} | {diff_by_split["dev"].get("extra", 0)} |

![Difficulty Distribution](figures/difficulty_distribution.png)

![Top Databases](figures/top_databases.png)

## 4. Distribusi Panjang Token (Estimasi)

| Komponen | Min | Mean | P50 | P90 | P95 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pertanyaan (ID) | {q_s["min"]:.0f} | {q_s["mean"]:.1f} | {q_s["p50"]:.0f} | {q_s["p90"]:.0f} | {q_s["p95"]:.0f} | {q_s["max"]:.0f} |
| Schema DDL (+3 sampel/kolom) | {sc_s["min"]:.0f} | {sc_s["mean"]:.1f} | {sc_s["p50"]:.0f} | {sc_s["p90"]:.0f} | {sc_s["p95"]:.0f} | {sc_s["max"]:.0f} |
| Gold SQL | {sq_s["min"]:.0f} | {sq_s["mean"]:.1f} | {sq_s["p50"]:.0f} | {sq_s["p90"]:.0f} | {sq_s["p95"]:.0f} | {sq_s["max"]:.0f} |
| **Total Estimasi** | {tot_s["min"]:.0f} | {tot_s["mean"]:.1f} | {tot_s["p50"]:.0f} | {tot_s["p90"]:.0f} | {tot_s["p95"]:.0f} | {tot_s["max"]:.0f} |

- Baris yang estimasi panjangnya melampaui `max_seq_length={data_cfg.preprocessing.max_seq_length}`: **{over_max_seq}** baris (akan ditangani pada Fase 2 dengan pemangkasan bertahap contoh nilai -> kolom tidak relevan tanpa pernah memotong SQL target).

![Token Lengths](figures/token_lengths.png)

## 5. Duplikat & Kebocoran Antar Split (`train` vs `dev`)

- **Kebocoran `db_id` (`train ∩ dev`)**: **{len(db_overlap)}** database (`{db_overlap}`)
- **Irisan pertanyaan persis (`train ∩ dev`)**: **{len(q_overlap)}** (umumnya pertanyaan generik lintas-domain seperti *"Berapa banyak ...?"* pada database berbeda)
- **Irisan SQL persis (`train ∩ dev`)**: **{len(sql_overlap)}**
- **Duplikat `(db_id, question)` dalam seluruh dataset**: **{dup_q_all}** pasangan (parafrase/pengulangan bawaan Spider)
- **Duplikat `(db_id, query)` dalam seluruh dataset**: **{dup_sql_all}** pasangan (beberapa pertanyaan berbeda memetakan ke gold SQL yang sama, karakteristik normal Spider)

## 6. Audit Eksekusi Gold SQL & Audit Terjemahan (IDSpider vs Spider Asli)

### Hasil Eksekusi Mentah (Sebelum Perbaikan)
- **Train**: `{val_summary["raw_exec_by_split"]["train"]}`
- **Dev (Test)**: `{val_summary["raw_exec_by_split"]["dev"]}`

### Audit Terjemahan (Eksekusi IDSpider Gold vs Spider Asli pada SQLite Sama)
- Baris dengan string SQL berbeda antara IDSpider & Spider asli: **{ta["sql_string_diff_count"]}**
- Baris dengan hasil eksekusi berbeda (`translation_audit_match == False`): **{ta["execution_mismatch_count"]}**
- Baris terdeteksi korup literal akibat lokalisasi/terjemahan: **{ta["literal_corrupted_count"]}**
- Baris train berhasil diperbaiki (`repaired`): **{ta["repaired_count"]}**
- Baris train dikarantina (`quarantined`): **{ta["quarantined_count"]}**

**Temuan Mismatch & Perbaikan (maks. 10 contoh):**
{mismatch_md}

**Baris Dikarantina (maks. 10 contoh):**
{quarantine_md}

## 7. Audit Manual 100 Sampel Acak Mutu Bahasa Indonesia

{manual_audit_section}
"""

    report_path = reports_dir / "eda.md"
    report_path.write_text(report_md, encoding="utf-8")

    eda_stats_path = data_cfg.paths.validated_dir / "eda_stats.json"
    eda_stats_path.write_text(
        json.dumps(eda_stats, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info("eda_report_generated", report=str(report_path), charts=chart_files)
    return eda_stats
