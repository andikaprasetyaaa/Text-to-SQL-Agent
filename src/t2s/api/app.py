"""FastAPI REST endpoint for Text-to-SQL Agent Bahasa Indonesia (PRD §9.1)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from t2s.agent.pipeline import HuggingFaceSqlBackend, Text2SqlAgent
from t2s.config import load_data_config, load_eval_config


class QueryRequest(BaseModel):
    """Request payload for POST /query."""

    question: str = Field(min_length=1, description="Pertanyaan dalam Bahasa Indonesia.")
    db_id: str = Field(min_length=1, description="Identifier database SQLite terdaftar.")
    max_repair_attempts: int | None = Field(
        default=None,
        ge=0,
        le=5,
        description="Override maksimum percobaan self-repair (default dari eval.yaml: 2).",
    )


class QueryResponse(BaseModel):
    """Structured response payload for POST /query (PRD §9.1)."""

    ok: bool
    db_id: str
    question: str
    sql: str | None
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool
    summary_id: str
    repair_attempts_used: int
    total_latency_ms: float
    total_completion_tokens: int
    error: str | None = None


def create_app(
    agent: Text2SqlAgent | None = None,
    sqlite_dir: Path | None = None,
) -> FastAPI:
    """Create a configured FastAPI application with GET /health and POST /query."""
    api = FastAPI(
        title="Text-to-SQL Agent Bahasa Indonesia",
        version="0.1.0",
        description="Read-only Indonesian Text-to-SQL inference API with SQL guard & self-repair.",
    )
    resolved_sqlite_dir = sqlite_dir or Path(
        os.environ.get("T2S_SQLITE_DIR", str(load_data_config().paths.sqlite_dir))
    )

    state: dict[str, Any] = {"agent": agent, "sqlite_dir": resolved_sqlite_dir}

    def _get_or_init_agent() -> Text2SqlAgent:
        if state["agent"] is not None:
            loaded: Text2SqlAgent = state["agent"]
            return loaded
        model_dir = os.environ.get("T2S_MODEL_DIR")
        if not model_dir:
            raise HTTPException(
                status_code=503,
                detail="Model belum dikonfigurasi. Setel environment variable T2S_MODEL_DIR.",
            )
        eval_cfg = load_eval_config()
        backend = HuggingFaceSqlBackend.from_pretrained(model_dir)
        created = Text2SqlAgent(
            backend=backend,
            sqlite_dir=resolved_sqlite_dir,
            eval_cfg=eval_cfg,
        )
        state["agent"] = created
        return created

    @api.get("/health")
    def health() -> dict[str, Any]:
        """Health check reporting model readiness and registered SQLite databases."""
        ag: Text2SqlAgent | None = state["agent"]
        if ag is not None:
            dbs = ag.list_available_databases()
        elif resolved_sqlite_dir.is_dir():
            dbs = sorted(
                d.name
                for d in resolved_sqlite_dir.iterdir()
                if d.is_dir() and (d / f"{d.name}.sqlite").is_file()
            )
        else:
            dbs = []
        return {
            "status": "ok",
            "model_loaded": ag is not None,
            "database_count": len(dbs),
            "available_databases": dbs[:20],
        }

    @api.post("/query", response_model=QueryResponse)
    def query_endpoint(payload: QueryRequest) -> QueryResponse:
        """Translate Indonesian question to read-only SQLite SQL, execute safely, and summarize."""
        ag = _get_or_init_agent()
        try:
            resp = ag.query(
                question=payload.question,
                db_id=payload.db_id,
                max_repair_attempts=payload.max_repair_attempts,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        return QueryResponse(
            ok=resp.ok,
            db_id=resp.db_id,
            question=resp.question,
            sql=resp.sql,
            columns=list(resp.columns),
            rows=[list(r) for r in resp.rows],
            truncated=resp.truncated,
            summary_id=resp.summary_id,
            repair_attempts_used=resp.repair_attempts_used,
            total_latency_ms=round(resp.total_latency_ms, 2),
            total_completion_tokens=resp.total_completion_tokens,
            error=resp.error,
        )

    return api


app = create_app()
