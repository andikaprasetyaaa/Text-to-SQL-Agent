"""Integration tests for FastAPI POST /query + GET /health and CLI commands (PRD §9.1)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from t2s.agent.pipeline import GenerationOutput, Text2SqlAgent
from t2s.agent.prompts import format_sft_target
from t2s.api.app import create_app
from t2s.api.cli import app as cli_app
from t2s.evaluation.ood_benchmark import OOD_DB_ID, create_ood_sqlite_database


class _ApiMockBackend:
    """Deterministic backend for FastAPI TestClient end-to-end tests."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self._idx = 0

    def generate(self, messages: list[dict[str, str]]) -> GenerationOutput:
        del messages
        text = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return GenerationOutput(text=text, latency_ms=9.0, completion_tokens=16)


def test_fastapi_health_and_query_end_to_end(tmp_path: Path) -> None:
    """FastAPI GET /health and POST /query execute SQL safely and return Indonesian summary."""
    sqlite_root = tmp_path / "dbs"
    create_ood_sqlite_database(sqlite_root)

    backend = _ApiMockBackend(
        [
            format_sft_target("SELECT judul, harga FROM buku ORDER BY harga DESC LIMIT 2"),
        ]
    )
    agent = Text2SqlAgent(backend=backend, sqlite_dir=sqlite_root)
    api = create_app(agent=agent, sqlite_dir=sqlite_root)
    client = TestClient(api)

    health = client.get("/health")
    assert health.status_code == 200
    health_data = health.json()
    assert health_data["status"] == "ok"
    assert health_data["model_loaded"] is True
    assert OOD_DB_ID in health_data["available_databases"]

    res = client.post(
        "/query",
        json={
            "db_id": OOD_DB_ID,
            "question": "Tampilkan 2 buku termahal.",
            "max_repair_attempts": 2,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert body["columns"] == ["judul", "harga"]
    assert len(body["rows"]) == 2
    assert body["rows"][0][0] == "Arsitektur Machine Learning"
    assert body["repair_attempts_used"] == 0
    assert "Ditemukan 2 baris" in body["summary_id"]

    # Path traversal and unknown db_id must return 400 / 404
    bad_traversal = client.post("/query", json={"db_id": "../evil", "question": "Halo"})
    assert bad_traversal.status_code == 400
    missing_db = client.post("/query", json={"db_id": "unknown_db", "question": "Halo"})
    assert missing_db.status_code == 404


def test_cli_build_ood_benchmark_and_version(tmp_path: Path) -> None:
    """CLI `t2s version` and `t2s build-ood-benchmark` run cleanly end-to-end."""
    runner = CliRunner()
    ver = runner.invoke(cli_app, ["version"])
    assert ver.exit_code == 0
    assert "text2sql-id" in ver.output

    ood_out = tmp_path / "ood_cli"
    built = runner.invoke(cli_app, ["build-ood-benchmark", "--output-dir", str(ood_out)])
    assert built.exit_code == 0
    assert "50 questions" in built.output
    assert (ood_out / "ood_50.parquet").is_file()
