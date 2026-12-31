"""Schema validation, SQLite execution audit, translation audit, and 100% row accounting."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import sqlglot
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlglot import exp

from t2s.config import DataConfig, EvalConfig
from t2s.logging import get_logger

logger = get_logger(__name__)

SourceSplit = Literal["train", "dev"]
RowStatus = Literal["sft+grpo", "sft_only", "repaired", "quarantined", "eval"]
TrainingEligibility = Literal["sft+grpo", "sft_only", "none"]
ExecOutcome = Literal["ok_nonempty", "ok_empty", "error", "timeout"]

_NULL_SENTINEL = ("__NULL__",)


class RawExample(BaseModel):
    """Pydantic schema for each raw IDSpider / Spider JSON entry (PRD §3.1)."""

    model_config = ConfigDict(extra="ignore")

    question: str = Field(min_length=1)
    query: str = Field(min_length=1)
    db_id: str = Field(min_length=1)

    @field_validator("question", "query", "db_id")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        """Reject whitespace-only fields."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be empty or whitespace-only")
        return stripped


class AuditedRow(BaseModel):
    """Complete per-row validation, execution, and translation audit record."""

    model_config = ConfigDict(extra="forbid")

    row_id: str
    source_split: SourceSplit
    raw_index: int
    db_id: str
    question: str
    question_en: str | None = None
    query_raw: str
    query_spider_en: str | None = None
    query_final: str
    status: RowStatus
    training_eligibility: TrainingEligibility
    raw_exec_outcome: ExecOutcome
    final_exec_outcome: ExecOutcome
    raw_exec_error: str | None = None
    spider_en_exec_outcome: Literal["ok_nonempty", "ok_empty", "error", "timeout", "missing"]
    translation_audit_match: bool | None = None
    translation_literal_corrupted: bool = False
    repair_reason: str | None = None
    quarantine_reason: str | None = None
    row_count: int | None = None


@dataclass(frozen=True)
class SimpleExecResult:
    """Lightweight execution outcome for Phase 1 read-only auditing."""

    outcome: ExecOutcome
    rows: list[tuple[Any, ...]]
    error: str | None = None


def _open_readonly_sqlite(db_path: Path) -> sqlite3.Connection:
    """Open an existing SQLite database in strict read-only URI mode."""
    resolved = db_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"SQLite file missing: {resolved}")
    uri = f"file:{resolved.as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def execute_readonly_audit(
    db_path: Path,
    sql: str,
    timeout_seconds: float = 5.0,
    max_rows: int = 1000,
) -> SimpleExecResult:
    """Execute a SQL query on a read-only SQLite connection with wall-clock timeout."""
    conn = _open_readonly_sqlite(db_path)
    deadline = time.monotonic() + timeout_seconds
    timed_out = False

    def _progress_handler() -> int:
        nonlocal timed_out
        if time.monotonic() > deadline:
            timed_out = True
            return 1
        return 0

    try:
        conn.set_progress_handler(_progress_handler, 10_000)
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = cursor.fetchmany(max_rows)
        outcome: ExecOutcome = "ok_nonempty" if len(rows) > 0 else "ok_empty"
        return SimpleExecResult(outcome=outcome, rows=rows)
    except sqlite3.OperationalError as exc:
        if timed_out or "interrupted" in str(exc).lower():
            return SimpleExecResult(
                outcome="timeout", rows=[], error=f"Timeout ({timeout_seconds}s)"
            )
        return SimpleExecResult(outcome="error", rows=[], error=str(exc))
    except sqlite3.Error as exc:
        return SimpleExecResult(outcome="error", rows=[], error=str(exc))
    finally:
        conn.set_progress_handler(None, 0)
        conn.close()


def _has_top_level_order_by(sql: str) -> bool:
    """Return True if SQL AST contains a top-level ORDER BY clause."""
    try:
        parsed = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.ParseError:
        return "order by" in sql.lower()
    return parsed.args.get("order") is not None


def _normalize_cell(value: Any, float_tol: float) -> Any:
    """Normalize SQLite cell values with explicit NULL and float tolerance."""
    if value is None:
        return _NULL_SENTINEL
    if isinstance(value, bool):
        return ("bool", int(value))
    if isinstance(value, (int, float)):
        fval = float(value)
        if math.isnan(fval) or math.isinf(fval):
            return ("float_special", str(fval))
        return ("num", round(fval / float_tol))
    if isinstance(value, bytes):
        return ("bytes", value.hex())
    return ("str", str(value))


def _canonical_rows(rows: list[tuple[Any, ...]], float_tol: float) -> list[tuple[Any, ...]]:
    """Canonicalize each row tuple for order-aware or multiset comparison."""
    return [tuple(_normalize_cell(cell, float_tol) for cell in row) for row in rows]


def results_equivalent(
    rows_a: list[tuple[Any, ...]],
    rows_b: list[tuple[Any, ...]],
    gold_sql: str,
    float_tol: float = 1e-6,
) -> bool:
    """Compare two execution results using multiset or ORDER BY semantics."""
    if len(rows_a) != len(rows_b):
        return False
    norm_a = _canonical_rows(rows_a, float_tol)
    norm_b = _canonical_rows(rows_b, float_tol)
    if _has_top_level_order_by(gold_sql):
        return norm_a == norm_b
    return Counter(norm_a) == Counter(norm_b)


def _try_deterministic_sql_repair(sql: str) -> list[tuple[str, str]]:
    """Generate conservative, deterministic SQL repair candidates for syntax errors."""
    candidates: list[tuple[str, str]] = []
    cleaned = sql.strip()
    if cleaned.endswith(";;"):
        candidates.append((cleaned.rstrip(";") + ";", "strip_duplicate_semicolon"))
    # Try sqlglot round-trip normalization if double-quoted literals cause DQS issues
    try:
        parsed = sqlglot.parse_one(cleaned, read="sqlite")
        # Convert double-quoted string literals inside comparisons to single quotes if needed
        rebuilt = parsed.sql(dialect="sqlite")
        if rebuilt != cleaned:
            candidates.append((rebuilt, "sqlglot_sqlite_canonicalize"))
    except sqlglot.errors.ParseError:
        pass
    # Replace double quotes around values only as a conservative fallback when SQLite fails
    if '"' in cleaned:
        single_quoted = cleaned.replace('"', "'")
        candidates.append((single_quoted, "replace_double_quotes_with_single"))
    return candidates


def verify_sqlite_databases(
    rows: list[tuple[SourceSplit, int, RawExample]], sqlite_dir: Path
) -> dict[str, Path]:
    """Ensure every referenced db_id has a readable SQLite file (PRD §3.1)."""
    db_ids = sorted({row.db_id for _, _, row in rows})
    resolved: dict[str, Path] = {}
    missing: list[str] = []
    for db_id in db_ids:
        candidate = sqlite_dir / db_id / f"{db_id}.sqlite"
        if candidate.is_file():
            resolved[db_id] = candidate
        else:
            missing.append(db_id)
    if missing:
        raise FileNotFoundError(
            f"Missing SQLite database files for {len(missing)} db_id(s): {missing[:10]}"
        )
    return resolved


def _load_json_list(path: Path) -> list[dict[str, Any]]:
    """Load a JSON file expecting a top-level list of dicts."""
    if not path.is_file():
        raise FileNotFoundError(f"Expected dataset split file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON list in {path}, got {type(raw).__name__}")
    return raw


def audit_and_validate_dataset(
    data_cfg: DataConfig,
    eval_cfg: EvalConfig,
) -> tuple[list[AuditedRow], dict[str, Any]]:
    """Validate all raw rows, run execution & translation audits, and assert 100% accounting."""
    idspider_dir = data_cfg.paths.raw_dir / "idspider"
    spider_en_dir = data_cfg.paths.raw_dir / "spider_en"

    split_files: list[tuple[SourceSplit, str]] = [
        ("train", "train.json"),
        ("dev", "validation.json"),
    ]

    raw_records: list[tuple[SourceSplit, int, RawExample, dict[str, Any] | None]] = []
    schema_errors: list[dict[str, Any]] = []

    for split_name, filename in split_files:
        id_entries = _load_json_list(idspider_dir / filename)
        en_path = spider_en_dir / filename
        en_entries: list[dict[str, Any]] = _load_json_list(en_path) if en_path.is_file() else []

        for idx, entry in enumerate(id_entries):
            try:
                validated = RawExample.model_validate(entry)
            except Exception as exc:
                schema_errors.append({"split": split_name, "index": idx, "error": str(exc)})
                continue
            en_match: dict[str, Any] | None = None
            if idx < len(en_entries) and en_entries[idx].get("db_id") == validated.db_id:
                en_match = en_entries[idx]
            raw_records.append((split_name, idx, validated, en_match))

    if schema_errors:
        raise ValueError(
            f"Pydantic schema validation failed for {len(schema_errors)} row(s): "
            f"{schema_errors[:5]}"
        )

    db_map = verify_sqlite_databases(
        [(s, i, r) for s, i, r, _ in raw_records],
        data_cfg.paths.sqlite_dir,
    )
    logger.info(
        "schema_and_sqlite_verified",
        total_raw_rows=len(raw_records),
        unique_databases=len(db_map),
    )

    timeout_s = eval_cfg.executor.timeout_seconds
    max_rows = eval_cfg.executor.max_rows
    float_tol = eval_cfg.comparison.float_tolerance

    # Cache execution results by (db_id, query) to speed up repeated queries
    exec_cache: dict[tuple[str, str], SimpleExecResult] = {}

    def _run_cached(db_id: str, sql: str) -> SimpleExecResult:
        key = (db_id, sql)
        if key not in exec_cache:
            exec_cache[key] = execute_readonly_audit(
                db_map[db_id], sql, timeout_seconds=timeout_s, max_rows=max_rows
            )
        return exec_cache[key]

    audited_rows: list[AuditedRow] = []

    for split_name, idx, row, en_match in raw_records:
        row_id = f"{split_name}_{idx:05d}"
        raw_res = _run_cached(row.db_id, row.query)

        spider_en_query: str | None = None
        question_en: str | None = None
        spider_en_outcome: Literal["ok_nonempty", "ok_empty", "error", "timeout", "missing"] = (
            "missing"
        )
        translation_match: bool | None = None
        literal_corrupted = False
        en_res: SimpleExecResult | None = None

        if en_match is not None:
            spider_en_query = str(en_match.get("query", "")).strip() or None
            question_en = str(en_match.get("question", "")).strip() or None
            if spider_en_query is not None:
                en_res = _run_cached(row.db_id, spider_en_query)
                spider_en_outcome = en_res.outcome
                if raw_res.outcome in ("ok_nonempty", "ok_empty") and en_res.outcome in (
                    "ok_nonempty",
                    "ok_empty",
                ):
                    translation_match = results_equivalent(
                        raw_res.rows, en_res.rows, spider_en_query, float_tol=float_tol
                    )
                else:
                    translation_match = raw_res.outcome == en_res.outcome

                if row.query != spider_en_query and translation_match is False:
                    literal_corrupted = True

        # Assign status strictly following PRD §2
        query_final = row.query
        final_res = raw_res
        repair_reason: str | None = None
        quarantine_reason: str | None = None
        status: RowStatus
        eligibility: TrainingEligibility

        if split_name == "dev":
            status = "eval"
            eligibility = "none"
        else:
            # Attempt deterministic repair when SQL fails OR translation corrupted literals
            needs_repair = raw_res.outcome in ("error", "timeout") or literal_corrupted
            if needs_repair:
                repaired = False
                if (
                    literal_corrupted
                    and spider_en_query is not None
                    and en_res is not None
                    and en_res.outcome in ("ok_nonempty", "ok_empty")
                ):
                    query_final = spider_en_query
                    final_res = en_res
                    repair_reason = "restored_corrupted_literal_from_spider_en"
                    repaired = True
                elif (
                    raw_res.outcome in ("error", "timeout")
                    and spider_en_query is not None
                    and spider_en_query != row.query
                    and en_res is not None
                    and en_res.outcome in ("ok_nonempty", "ok_empty")
                ):
                    query_final = spider_en_query
                    final_res = en_res
                    repair_reason = "restored_broken_query_from_spider_en"
                    repaired = True
                else:
                    for cand_sql, reason in _try_deterministic_sql_repair(row.query):
                        cand_res = _run_cached(row.db_id, cand_sql)
                        if cand_res.outcome in ("ok_nonempty", "ok_empty"):
                            query_final = cand_sql
                            final_res = cand_res
                            repair_reason = reason
                            repaired = True
                            break

                if repaired:
                    status = "repaired"
                    eligibility = "sft+grpo" if final_res.outcome == "ok_nonempty" else "sft_only"
                else:
                    status = "quarantined"
                    eligibility = "none"
                    quarantine_reason = raw_res.error or raw_res.outcome
            elif raw_res.outcome == "ok_nonempty":
                status = "sft+grpo"
                eligibility = "sft+grpo"
            else:
                status = "sft_only"
                eligibility = "sft_only"

        audited_rows.append(
            AuditedRow(
                row_id=row_id,
                source_split=split_name,
                raw_index=idx,
                db_id=row.db_id,
                question=row.question,
                question_en=question_en,
                query_raw=row.query,
                query_spider_en=spider_en_query,
                query_final=query_final,
                status=status,
                training_eligibility=eligibility,
                raw_exec_outcome=raw_res.outcome,
                final_exec_outcome=final_res.outcome,
                raw_exec_error=raw_res.error,
                spider_en_exec_outcome=spider_en_outcome,
                translation_audit_match=translation_match,
                translation_literal_corrupted=literal_corrupted,
                repair_reason=repair_reason,
                quarantine_reason=quarantine_reason,
                row_count=len(final_res.rows)
                if final_res.outcome in ("ok_nonempty", "ok_empty")
                else None,
            )
        )

    # Hard 100% accounting invariant (PRD §2)
    status_counts = Counter(r.status for r in audited_rows)
    total_accounted = sum(status_counts.values())
    if total_accounted != len(raw_records):
        raise AssertionError(
            f"100% row accounting violated: accounted={total_accounted} != raw={len(raw_records)}"
        )

    eligibility_counts = Counter(r.training_eligibility for r in audited_rows)
    raw_exec_by_split: dict[str, dict[str, int]] = {
        "train": dict(
            Counter(r.raw_exec_outcome for r in audited_rows if r.source_split == "train")
        ),
        "dev": dict(Counter(r.raw_exec_outcome for r in audited_rows if r.source_split == "dev")),
    }
    translation_diff_rows = [
        r
        for r in audited_rows
        if r.query_spider_en is not None and r.query_raw != r.query_spider_en
    ]
    translation_mismatch_rows = [r for r in audited_rows if r.translation_audit_match is False]

    summary: dict[str, Any] = {
        "dataset_version": data_cfg.dataset_version,
        "total_raw_rows": len(raw_records),
        "total_accounted_rows": total_accounted,
        "accounting_100pct_ok": total_accounted == len(raw_records),
        "split_counts": dict(Counter(r.source_split for r in audited_rows)),
        "unique_databases_total": len(db_map),
        "unique_databases_by_split": {
            "train": len({r.db_id for r in audited_rows if r.source_split == "train"}),
            "dev": len({r.db_id for r in audited_rows if r.source_split == "dev"}),
        },
        "status_counts": {
            "sft+grpo": status_counts.get("sft+grpo", 0),
            "sft_only": status_counts.get("sft_only", 0),
            "repaired": status_counts.get("repaired", 0),
            "quarantined": status_counts.get("quarantined", 0),
            "eval": status_counts.get("eval", 0),
        },
        "training_eligibility_counts": {
            "sft+grpo": eligibility_counts.get("sft+grpo", 0),
            "sft_only": eligibility_counts.get("sft_only", 0),
            "none": eligibility_counts.get("none", 0),
        },
        "raw_exec_by_split": raw_exec_by_split,
        "translation_audit": {
            "sql_string_diff_count": len(translation_diff_rows),
            "execution_mismatch_count": len(translation_mismatch_rows),
            "literal_corrupted_count": sum(
                1 for r in audited_rows if r.translation_literal_corrupted
            ),
            "repaired_count": status_counts.get("repaired", 0),
            "quarantined_count": status_counts.get("quarantined", 0),
            "sample_mismatches": [
                {
                    "row_id": r.row_id,
                    "db_id": r.db_id,
                    "question": r.question,
                    "query_raw": r.query_raw,
                    "query_spider_en": r.query_spider_en,
                    "raw_exec_outcome": r.raw_exec_outcome,
                    "spider_en_exec_outcome": r.spider_en_exec_outcome,
                    "repair_reason": r.repair_reason,
                }
                for r in translation_mismatch_rows[:15]
            ],
            "sample_quarantined": [
                {
                    "row_id": r.row_id,
                    "db_id": r.db_id,
                    "question": r.question,
                    "query_raw": r.query_raw,
                    "quarantine_reason": r.quarantine_reason,
                }
                for r in audited_rows
                if r.status == "quarantined"
            ][:15],
        },
    }

    # Persist validated outputs
    out_dir = data_cfg.paths.validated_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    audited_path = out_dir / "audited_rows.jsonl"
    with audited_path.open("w", encoding="utf-8") as handle:
        for item in audited_rows:
            handle.write(item.model_dump_json() + "\n")

    summary_path = out_dir / "validation_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "validation_completed",
        total_raw_rows=len(raw_records),
        status_counts=summary["status_counts"],
        translation_mismatches=len(translation_mismatch_rows),
    )
    return audited_rows, summary


def classify_sql_difficulty(sql: str) -> Literal["easy", "medium", "hard", "extra"]:
    """Classify SQL difficulty into Spider-style buckets (easy, medium, hard, extra)."""
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.ParseError:
        return "hard"

    joins = len(list(tree.find_all(exp.Join)))
    subqueries = len(list(tree.find_all(exp.Subquery)))
    unions = len(list(tree.find_all(exp.Union)))
    intersects = len(list(tree.find_all(exp.Intersect)))
    excepts = len(list(tree.find_all(exp.Except)))
    set_ops = unions + intersects + excepts
    has_group = tree.find(exp.Group) is not None
    has_having = tree.find(exp.Having) is not None
    has_order = tree.find(exp.Order) is not None
    has_limit = tree.find(exp.Limit) is not None
    where_node = tree.find(exp.Where)
    where_conds = (
        len(list(where_node.find_all(exp.And))) + len(list(where_node.find_all(exp.Or))) + 1
        if where_node is not None
        else 0
    )
    aggs = len(list(tree.find_all(exp.AggFunc)))

    score = 0
    score += joins * 2
    score += subqueries * 3
    score += set_ops * 3
    score += 1 if has_group else 0
    score += 1 if has_having else 0
    score += 1 if has_order else 0
    score += 1 if has_limit else 0
    score += 1 if where_conds >= 2 else 0
    score += 1 if aggs >= 2 else 0

    if score <= 1:
        return "easy"
    if score <= 3:
        return "medium"
    if score <= 5:
        return "hard"
    return "extra"
