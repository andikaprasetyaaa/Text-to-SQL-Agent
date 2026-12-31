"""Unit tests for DDL serialization, budget-aware pruning, and safe text normalization."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from t2s.data.preprocess import normalize_question_text
from t2s.schema.retriever import retrieve_and_fit_schema
from t2s.schema.serializer import introspect_sqlite_schema, render_ddl


def _build_test_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "demo.sqlite"
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(
        """
        CREATE TABLE country (
            code TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            region TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE singer (
            singer_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            country_code TEXT,
            notes_col_a TEXT,
            notes_col_b TEXT,
            notes_col_c TEXT,
            FOREIGN KEY (country_code) REFERENCES country(code)
        )
        """
    )
    conn.executemany(
        "INSERT INTO country (code, name, region) VALUES (?, ?, ?)",
        [
            ("FR", "France", "Europe"),
            ("US", "USA", "North America"),
            ("ID", "Indonesia", "Asia"),
            ("JP", "Japan", "Asia"),
        ],
    )
    conn.executemany(
        "INSERT INTO singer VALUES (?, ?, ?, ?, ?, ?)",
        [
            (1, "Adele", "FR", "long_unused_value_one", "extra_b_1", "extra_c_1"),
            (2, "Raisa", "ID", "long_unused_value_two", "extra_b_2", "extra_c_2"),
            (3, "Tulus", "ID", None, "extra_b_3", "extra_c_3"),
        ],
    )
    conn.commit()
    conn.close()
    return db_path


def test_ddl_serializer_includes_pk_fk_and_up_to_3_samples(tmp_path: Path) -> None:
    """DDL output must include PK, FK, and at most 3 distinct non-null sample values."""
    db_path = _build_test_db(tmp_path)
    schema = introspect_sqlite_schema(db_path, db_id="demo", sample_values_per_column=3)
    ddl = render_ddl(schema, max_samples_per_column=3)

    assert "CREATE TABLE country" in ddl
    assert "PRIMARY KEY (code)" in ddl
    assert "FOREIGN KEY (country_code) REFERENCES country(code)" in ddl
    # Country table has 4 rows, serializer must cap at 3 distinct sample values
    country_table = schema.tables[0]
    code_col = country_table.columns[0]
    assert len(code_col.sample_values) == 3
    assert set(code_col.sample_values).issubset({"'FR'", "'US'", "'ID'", "'JP'"})
    assert "'France'" in ddl


def test_schema_truncation_hierarchy_reduces_samples_before_pruning_columns(tmp_path: Path) -> None:
    """PRD §3.3: prune sample values first, then irrelevant columns, keeping protected SQL cols."""
    db_path = _build_test_db(tmp_path)
    schema = introspect_sqlite_schema(db_path, db_id="demo", sample_values_per_column=3)
    gold_sql = "SELECT T1.name FROM singer AS T1 JOIN country AS T2 ON T1.country_code = T2.code"

    full_res = retrieve_and_fit_schema(
        schema, question="Siapa nama penyanyi?", max_schema_tokens=5000, protected_sql=gold_sql
    )
    assert full_res.truncation_stage == "none"
    assert full_res.sample_values_used == 3

    # Tighten budget slightly -> should reduce samples first before dropping columns
    tight_samples_budget = full_res.approx_tokens - 15
    mid_res = retrieve_and_fit_schema(
        schema,
        question="Siapa nama penyanyi?",
        max_schema_tokens=tight_samples_budget,
        protected_sql=gold_sql,
    )
    assert mid_res.truncation_stage.startswith("reduced_samples_")
    assert mid_res.sample_values_used < 3
    assert "notes_col_a" in mid_res.ddl

    # Tighten budget below sample-free DDL (81 tokens) -> must prune irrelevant non-key columns
    tight_cols_budget = 65
    pruned_res = retrieve_and_fit_schema(
        schema,
        question="Siapa nama penyanyi?",
        max_schema_tokens=tight_cols_budget,
        protected_sql=gold_sql,
    )
    assert pruned_res.truncation_stage in ("pruned_columns", "pruned_tables")
    assert pruned_res.sample_values_used == 0
    assert "singer_id" in pruned_res.ddl
    assert "country_code" in pruned_res.ddl
    assert "notes_col_a" not in pruned_res.ddl or "notes_col_b" not in pruned_res.ddl


def test_normalize_question_text_preserves_meaning_and_quotes() -> None:
    """Safe normalization collapses extra whitespace/tabs without altering quoted terms."""
    raw = "  Berapa   penyanyi\tdari  'France' ?  "
    assert normalize_question_text(raw) == "Berapa penyanyi dari 'France' ?"
