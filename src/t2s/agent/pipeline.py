"""End-to-end Text-to-SQL inference agent with read-only sandbox and self-repair loop (PRD §9.1)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from t2s.agent.prompts import (
    build_chat_messages,
    build_repair_messages,
    parse_model_output,
    render_generation_prompt,
)
from t2s.config import EvalConfig
from t2s.logging import get_logger
from t2s.schema.retriever import retrieve_and_fit_schema
from t2s.schema.serializer import DatabaseSchema, introspect_sqlite_schema
from t2s.sql.executor import ExecutionResult, execute_sql
from t2s.sql.guard import validate_sql

logger = get_logger(__name__)


@dataclass(frozen=True)
class GenerationOutput:
    """Raw completion returned by a language model backend."""

    text: str
    latency_ms: float
    completion_tokens: int


class SqlGeneratorBackend(Protocol):
    """Protocol for pluggable LLM inference backends (Unsloth/HF GPU, CPU, or mock)."""

    def generate(self, messages: list[dict[str, str]]) -> GenerationOutput:
        """Generate a raw `<think>...</think>\\n```sql...```` completion from chat messages."""
        ...


@dataclass(frozen=True)
class RepairAttempt:
    """Audit trace of a single generation + guard + execution attempt."""

    attempt: int
    raw_completion: str
    sql: str | None
    ok: bool
    error: str | None
    latency_ms: float
    completion_tokens: int


@dataclass(frozen=True)
class AgentResponse:
    """Structured inference response returned by CLI and FastAPI POST /query (PRD §9.1)."""

    ok: bool
    db_id: str
    question: str
    sql: str | None
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    truncated: bool
    summary_id: str
    repair_attempts_used: int
    attempts: tuple[RepairAttempt, ...]
    total_latency_ms: float
    total_completion_tokens: int
    error: str | None = None


class HuggingFaceSqlBackend:
    """Inference backend wrapping a loaded HuggingFace/Unsloth/PEFT causal LM + tokenizer."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        max_new_tokens: int = 512,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._max_new_tokens = max_new_tokens

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        max_seq_length: int = 4096,
        load_in_4bit: bool = True,
        max_new_tokens: int = 512,
    ) -> HuggingFaceSqlBackend:
        """Load adapter or merged checkpoint using Unsloth (GPU) or Transformers fallback."""
        model_str = str(model_path)
        try:
            import unsloth  # noqa: F401
            from unsloth import FastLanguageModel

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_str,
                max_seq_length=max_seq_length,
                load_in_4bit=load_in_4bit,
            )
            FastLanguageModel.for_inference(model)
            return cls(model=model, tokenizer=tokenizer, max_new_tokens=max_new_tokens)
        except ImportError:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_str)
            model = AutoModelForCausalLM.from_pretrained(
                model_str,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            model.eval()
            return cls(model=model, tokenizer=tokenizer, max_new_tokens=max_new_tokens)

    def generate(self, messages: list[dict[str, str]]) -> GenerationOutput:
        """Generate one deterministic greedy SQL completion using the unified prompt boundary."""
        import torch

        prompt = render_generation_prompt(self._tokenizer, messages)
        pad_id = (
            self._tokenizer.pad_token_id
            if self._tokenizer.pad_token_id is not None
            else self._tokenizer.eos_token_id
        )
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                use_cache=True,
            )
        lat_ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        text = str(self._tokenizer.decode(gen_ids, skip_special_tokens=True))
        return GenerationOutput(
            text=text,
            latency_ms=lat_ms,
            completion_tokens=int(gen_ids.shape[0]),
        )


def summarize_result_id(
    question: str,
    columns: tuple[str, ...],
    rows: tuple[tuple[Any, ...], ...],
    truncated: bool = False,
) -> str:
    """Produce a concise, strictly grounded Indonesian summary of SQLite query results."""
    del question
    n_rows = len(rows)
    if n_rows == 0:
        return "Query berhasil dijalankan, tetapi tidak ditemukan baris data yang cocok."

    if n_rows == 1 and len(columns) == 1:
        val = rows[0][0]
        val_str = "NULL" if val is None else str(val)
        return f"Hasil query ({columns[0]}): {val_str}."

    if n_rows == 1:
        pairs = ", ".join(
            f"{col}={'NULL' if val is None else val}"
            for col, val in zip(columns, rows[0], strict=True)
        )
        return f"Ditemukan 1 baris: {pairs}."

    preview_items: list[str] = []
    for row in rows[:3]:
        formatted = ", ".join(
            f"{col}={'NULL' if val is None else val}" for col, val in zip(columns, row, strict=True)
        )
        preview_items.append(f"({formatted})")
    trunc_note = " (hasil dibatasi batas maksimum baris)" if truncated else ""
    suffix = " ..." if n_rows > 3 else ""
    return (
        f"Ditemukan {n_rows} baris{trunc_note} pada kolom {', '.join(columns)}. "
        f"Contoh hasil: {'; '.join(preview_items)}{suffix}."
    )


class Text2SqlAgent:
    """Production Text-to-SQL inference pipeline (PRD §9.1).

    Flow: question -> schema retriever -> prompt builder -> model -> SQL guard
          -> sandboxed executor -> (error? repair, max 2x) -> grounded Indonesian response.
    """

    def __init__(
        self,
        backend: SqlGeneratorBackend,
        sqlite_dir: Path,
        eval_cfg: EvalConfig | None = None,
        max_schema_tokens: int = 3200,
        sample_values_per_column: int = 3,
    ) -> None:
        self._backend = backend
        self._sqlite_dir = sqlite_dir.resolve()
        self._timeout_seconds = eval_cfg.executor.timeout_seconds if eval_cfg else 5.0
        self._max_rows = eval_cfg.executor.max_rows if eval_cfg else 1000
        self._default_max_repairs = eval_cfg.agent.max_repair_attempts if eval_cfg else 2
        self._max_schema_tokens = max_schema_tokens
        self._sample_values_per_column = sample_values_per_column
        self._schema_cache: dict[str, DatabaseSchema] = {}

    def list_available_databases(self) -> list[str]:
        """Return sorted valid `db_id` names present under `sqlite_dir`."""
        if not self._sqlite_dir.is_dir():
            return []
        dbs: list[str] = []
        for child in sorted(self._sqlite_dir.iterdir()):
            if child.is_dir() and (child / f"{child.name}.sqlite").is_file():
                dbs.append(child.name)
        return dbs

    def _resolve_db_path(self, db_id: str) -> Path:
        """Safely resolve `<sqlite_dir>/<db_id>/<db_id>.sqlite`, blocking path traversal."""
        if not db_id or "/" in db_id or "\\" in db_id or ".." in db_id:
            raise ValueError(f"Invalid db_id: {db_id!r}")
        candidate = (self._sqlite_dir / db_id / f"{db_id}.sqlite").resolve()
        if not candidate.is_relative_to(self._sqlite_dir) or not candidate.is_file():
            raise FileNotFoundError(f"Database '{db_id}' not found in {self._sqlite_dir}")
        return candidate

    def _get_schema(self, db_id: str, db_path: Path) -> DatabaseSchema:
        """Introspect and cache DatabaseSchema per `db_id`."""
        if db_id not in self._schema_cache:
            self._schema_cache[db_id] = introspect_sqlite_schema(
                db_path=db_path,
                db_id=db_id,
                sample_values_per_column=self._sample_values_per_column,
            )
        return self._schema_cache[db_id]

    def query(
        self,
        question: str,
        db_id: str,
        max_repair_attempts: int | None = None,
    ) -> AgentResponse:
        """Answer an Indonesian question against `db_id` with bounded self-repair retries."""
        db_path = self._resolve_db_path(db_id)
        schema = self._get_schema(db_id, db_path)
        retrieval = retrieve_and_fit_schema(
            schema=schema,
            question=question,
            max_schema_tokens=self._max_schema_tokens,
            initial_samples_per_column=self._sample_values_per_column,
        )

        max_repairs = (
            self._default_max_repairs
            if max_repair_attempts is None
            else max(0, max_repair_attempts)
        )
        messages = build_chat_messages(question=question, schema_ddl=retrieval.ddl, db_id=db_id)

        attempts: list[RepairAttempt] = []
        total_lat_ms = 0.0
        total_tokens = 0
        last_sql: str | None = None
        last_error: str | None = None

        for attempt_idx in range(max_repairs + 1):
            gen = self._backend.generate(messages)
            total_lat_ms += gen.latency_ms
            total_tokens += gen.completion_tokens

            parsed = parse_model_output(gen.text)
            if not parsed.is_valid_format or parsed.sql is None:
                last_error = f"Format keluaran tidak valid: {parsed.error}"
                attempts.append(
                    RepairAttempt(
                        attempt=attempt_idx,
                        raw_completion=gen.text,
                        sql=None,
                        ok=False,
                        error=last_error,
                        latency_ms=gen.latency_ms,
                        completion_tokens=gen.completion_tokens,
                    )
                )
                if attempt_idx < max_repairs:
                    messages = build_repair_messages(
                        question=question,
                        schema_ddl=retrieval.ddl,
                        db_id=db_id,
                        previous_sql=last_sql or "SELECT 1",
                        error_message=last_error,
                    )
                continue

            sql = parsed.sql
            last_sql = sql
            guard = validate_sql(sql)
            if not guard.allowed:
                last_error = f"Query ditolak SQL guard: {guard.reason}"
                attempts.append(
                    RepairAttempt(
                        attempt=attempt_idx,
                        raw_completion=gen.text,
                        sql=sql,
                        ok=False,
                        error=last_error,
                        latency_ms=gen.latency_ms,
                        completion_tokens=gen.completion_tokens,
                    )
                )
                if attempt_idx < max_repairs:
                    messages = build_repair_messages(
                        question=question,
                        schema_ddl=retrieval.ddl,
                        db_id=db_id,
                        previous_sql=sql,
                        error_message=last_error,
                    )
                continue

            exec_res: ExecutionResult = execute_sql(
                db_path=db_path,
                sql=sql,
                timeout_seconds=self._timeout_seconds,
                max_rows=self._max_rows,
            )
            total_lat_ms += exec_res.latency_ms

            if exec_res.ok:
                attempts.append(
                    RepairAttempt(
                        attempt=attempt_idx,
                        raw_completion=gen.text,
                        sql=sql,
                        ok=True,
                        error=None,
                        latency_ms=gen.latency_ms + exec_res.latency_ms,
                        completion_tokens=gen.completion_tokens,
                    )
                )
                summary = summarize_result_id(
                    question=question,
                    columns=exec_res.columns,
                    rows=exec_res.rows,
                    truncated=exec_res.truncated,
                )
                logger.info(
                    "agent_query_succeeded",
                    db_id=db_id,
                    repair_attempts_used=attempt_idx,
                    rows_returned=len(exec_res.rows),
                    latency_ms=round(total_lat_ms, 2),
                )
                return AgentResponse(
                    ok=True,
                    db_id=db_id,
                    question=question,
                    sql=sql,
                    columns=exec_res.columns,
                    rows=exec_res.rows,
                    truncated=exec_res.truncated,
                    summary_id=summary,
                    repair_attempts_used=attempt_idx,
                    attempts=tuple(attempts),
                    total_latency_ms=total_lat_ms,
                    total_completion_tokens=total_tokens,
                    error=None,
                )

            last_error = exec_res.error or "Eksekusi SQL gagal"
            attempts.append(
                RepairAttempt(
                    attempt=attempt_idx,
                    raw_completion=gen.text,
                    sql=sql,
                    ok=False,
                    error=last_error,
                    latency_ms=gen.latency_ms + exec_res.latency_ms,
                    completion_tokens=gen.completion_tokens,
                )
            )
            if attempt_idx < max_repairs:
                messages = build_repair_messages(
                    question=question,
                    schema_ddl=retrieval.ddl,
                    db_id=db_id,
                    previous_sql=sql,
                    error_message=last_error,
                )

        logger.warning(
            "agent_query_failed_after_repairs",
            db_id=db_id,
            max_repairs=max_repairs,
            error=last_error,
        )
        return AgentResponse(
            ok=False,
            db_id=db_id,
            question=question,
            sql=last_sql,
            columns=(),
            rows=(),
            truncated=False,
            summary_id=(
                f"Gagal menghasilkan query SQL yang valid setelah "
                f"{max_repairs} percobaan perbaikan: {last_error}."
            ),
            repair_attempts_used=max_repairs,
            attempts=tuple(attempts),
            total_latency_ms=total_lat_ms,
            total_completion_tokens=total_tokens,
            error=last_error,
        )
