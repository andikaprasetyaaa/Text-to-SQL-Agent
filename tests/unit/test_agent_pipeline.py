"""Unit tests for Text2SqlAgent inference pipeline, SQL guard, and max-2x repair loop."""

from __future__ import annotations

from pathlib import Path

import pytest

from t2s.agent.pipeline import GenerationOutput, Text2SqlAgent, summarize_result_id
from t2s.agent.prompts import format_sft_target
from t2s.evaluation.ood_benchmark import OOD_DB_ID, create_ood_sqlite_database


class _ScriptedBackend:
    """Deterministic mock LLM backend replaying a sequence of scripted responses."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[dict[str, str]]] = []

    def generate(self, messages: list[dict[str, str]]) -> GenerationOutput:
        self.calls.append(messages)
        idx = min(len(self.calls) - 1, len(self._responses) - 1)
        text = self._responses[idx]
        return GenerationOutput(text=text, latency_ms=12.5, completion_tokens=len(text.split()))


def test_agent_direct_success_without_repair(tmp_path: Path) -> None:
    """Valid read-only SQL succeeds on attempt 0 with grounded Indonesian summary."""
    sqlite_root = tmp_path / "dbs"
    create_ood_sqlite_database(sqlite_root)

    backend = _ScriptedBackend([format_sft_target("SELECT COUNT(*) AS total FROM pelanggan")])
    agent = Text2SqlAgent(backend=backend, sqlite_dir=sqlite_root)
    resp = agent.query("Berapa total pelanggan?", db_id=OOD_DB_ID)

    assert resp.ok is True
    assert resp.repair_attempts_used == 0
    assert resp.columns == ("total",)
    assert resp.rows == ((8,),)
    assert "8" in resp.summary_id
    assert len(backend.calls) == 1


def test_agent_self_repairs_sql_error_within_2_retries(tmp_path: Path) -> None:
    """SQLite error triggers repair prompt with exact error and recovers cleanly."""
    sqlite_root = tmp_path / "dbs"
    create_ood_sqlite_database(sqlite_root)

    backend = _ScriptedBackend(
        [
            format_sft_target("SELECT COUNT(*) FROM tabel_salah"),  # attempt 0: no such table
            format_sft_target("SELECT nama_salah FROM pelanggan"),  # attempt 1: no such column
            format_sft_target("SELECT nama FROM pelanggan WHERE kota = 'Jakarta'"),  # attempt 2: OK
        ]
    )
    agent = Text2SqlAgent(backend=backend, sqlite_dir=sqlite_root)
    resp = agent.query("Siapa pelanggan dari Jakarta?", db_id=OOD_DB_ID, max_repair_attempts=2)

    assert resp.ok is True
    assert resp.repair_attempts_used == 2
    assert len(resp.attempts) == 3
    assert resp.attempts[0].ok is False
    assert resp.attempts[1].ok is False
    assert resp.attempts[2].ok is True
    assert {r[0] for r in resp.rows} == {"Budi Santoso", "Dewi Lestari"}
    # Verify repair prompt actually carried the SQLite error message
    assert "tabel_salah" in backend.calls[1][-1]["content"]


def test_agent_blocks_forbidden_sql_and_repairs(tmp_path: Path) -> None:
    """Forbidden DML/DDL must be rejected by SQL guard before execution and can repair."""
    sqlite_root = tmp_path / "dbs"
    create_ood_sqlite_database(sqlite_root)

    backend = _ScriptedBackend(
        [
            format_sft_target("DELETE FROM pelanggan"),
            format_sft_target("SELECT COUNT(*) FROM pelanggan"),
        ]
    )
    agent = Text2SqlAgent(backend=backend, sqlite_dir=sqlite_root)
    resp = agent.query("Berapa pelanggan?", db_id=OOD_DB_ID)

    assert resp.ok is True
    assert resp.repair_attempts_used == 1
    assert resp.attempts[0].ok is False
    assert "SQL guard" in (resp.attempts[0].error or "")
    assert resp.rows == ((8,),)


def test_agent_fails_cleanly_after_max_repairs_exhausted(tmp_path: Path) -> None:
    """When all repair retries fail, agent returns ok=False without swallowing error."""
    sqlite_root = tmp_path / "dbs"
    create_ood_sqlite_database(sqlite_root)

    backend = _ScriptedBackend(
        [
            "not valid format",
            format_sft_target("SELECT * FROM nope"),
            format_sft_target("SELECT * FROM still_nope"),
        ]
    )
    agent = Text2SqlAgent(backend=backend, sqlite_dir=sqlite_root)
    resp = agent.query("Tes gagal", db_id=OOD_DB_ID, max_repair_attempts=2)

    assert resp.ok is False
    assert resp.repair_attempts_used == 2
    assert len(resp.attempts) == 3
    assert resp.error is not None
    assert "Gagal" in resp.summary_id


def test_agent_rejects_path_traversal_db_id(tmp_path: Path) -> None:
    """db_id containing path traversal segments must raise ValueError immediately."""
    sqlite_root = tmp_path / "dbs"
    create_ood_sqlite_database(sqlite_root)
    agent = Text2SqlAgent(backend=_ScriptedBackend([]), sqlite_dir=sqlite_root)

    with pytest.raises(ValueError, match="Invalid db_id"):
        agent.query("Halo", db_id="../secret")
    with pytest.raises(FileNotFoundError):
        agent.query("Halo", db_id="nonexistent_db")


def test_summarize_result_id_edge_cases() -> None:
    """Summary helper handles empty, single-cell, single-row, and multi-row results."""
    assert "tidak ditemukan" in summarize_result_id("q", ("a",), ()).lower()
    assert "42" in summarize_result_id("q", ("cnt",), ((42,),))
    assert "Budi" in summarize_result_id("q", ("nama", "kota"), (("Budi", "Jakarta"),))
    multi = summarize_result_id("q", ("x",), ((1,), (2,), (3,), (4,)), truncated=True)
    assert "4 baris" in multi and "dibatasi" in multi
