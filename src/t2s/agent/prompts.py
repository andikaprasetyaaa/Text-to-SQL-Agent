"""Single unified prompt template and strict output parser (PRD §3.3, §9.1)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

PROMPT_TEMPLATE_VERSION = "v1"

SYSTEM_PROMPT = (
    "Kamu adalah asisten ahli Text-to-SQL untuk database SQLite. "
    "Tugasmu adalah menerjemahkan pertanyaan Bahasa Indonesia menjadi tepat satu query SQLite "
    "read-only (SELECT atau WITH) yang akurat berdasarkan schema DDL dan contoh nilai.\n"
    "Aturan wajib:\n"
    "1. Gunakan hanya tabel dan kolom yang ada pada schema DDL.\n"
    "2. Perhatikan contoh nilai kolom agar format dan bahasa literal string/tanggal "
    "sesuai isi database.\n"
    "3. Hanya boleh menghasilkan satu statement SELECT atau WITH; "
    "dilarang menghasilkan DDL/DML, PRAGMA, atau ATTACH.\n"
    "4. Format keluaran WAJIB berupa blok <think>...</think> "
    "diikuti tepat satu blok kode ```sql ... ```."
)

_OUTPUT_PATTERN = re.compile(
    r"^\s*<think>(?P<think>.*?)</think>\s*```sql\s*\n(?P<sql>.*?)\n```\s*$",
    re.DOTALL | re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedModelOutput:
    """Structured parse result for model completion format validation."""

    is_valid_format: bool
    think: str | None
    sql: str | None
    error: str | None = None


def build_user_prompt(question: str, schema_ddl: str, db_id: str) -> str:
    """Build the unified user prompt identical across training, evaluation, and inference."""
    return (
        f"Database: {db_id}\n\n"
        f"Schema DDL:\n```sql\n{schema_ddl.strip()}\n```\n\n"
        f"Pertanyaan: {question.strip()}\n\n"
        "Jawab dengan format:\n"
        "<think>\n"
        "</think>\n"
        "```sql\n"
        "SELECT ...\n"
        "```"
    )


def build_chat_messages(question: str, schema_ddl: str, db_id: str) -> list[dict[str, str]]:
    """Build chat messages list for SFT, GRPO, evaluation, and inference."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, schema_ddl, db_id)},
    ]


def build_repair_messages(
    question: str,
    schema_ddl: str,
    db_id: str,
    previous_sql: str,
    error_message: str,
) -> list[dict[str, str]]:
    """Build follow-up messages for the inference agent self-repair loop (max 2 retries)."""
    base = build_chat_messages(question, schema_ddl, db_id)
    base.append({"role": "assistant", "content": format_sft_target(previous_sql)})
    base.append(
        {
            "role": "user",
            "content": (
                f"Query SQL sebelumnya gagal dieksekusi atau ditolak dengan pesan error:\n"
                f"{error_message.strip()}\n\n"
                "Perbaiki query SQL tersebut agar valid dan sesuai schema DDL di atas. "
                "Tetap gunakan format <think>...</think> diikuti tepat satu blok ```sql ... ```."
            ),
        }
    )
    return base


def format_sft_target(gold_sql: str) -> str:
    """Format SFT assistant target with an empty <think> block and SQL only (PRD §3.3)."""
    cleaned_sql = gold_sql.strip()
    return f"<think>\n</think>\n```sql\n{cleaned_sql}\n```"


_THINK_PREFILL_SUFFIXES: tuple[str, ...] = (
    "<think>\n\n</think>\n\n",
    "<think>\n</think>\n\n",
    "<think>\n</think>\n",
    "<think>\n",
    "<think>",
)


def render_generation_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    """Render unified chat prompt ending cleanly at the assistant turn across all model families.

    Strips auto-prefilled `<think>` suffixes (e.g. Qwen3/Qwen3.5 templates) so SFT, GRPO,
    evaluation, and inference share the exact same prompt boundary and every model emits the
    canonical `<think>...</think>\\n```sql\\n...\\n``` ` output contract (PRD §3.3).
    """
    prompt = str(
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    )
    for suffix in _THINK_PREFILL_SUFFIXES:
        if prompt.endswith(suffix):
            prompt = prompt[: -len(suffix)]
            break
    return prompt


def render_sft_example(
    tokenizer: Any,
    messages: list[dict[str, str]],
    sft_target: str,
) -> str:
    """Render full SFT training text using the exact generation prompt + target + EOS."""
    prompt = render_generation_prompt(tokenizer, messages)
    eos = str(getattr(tokenizer, "eos_token", None) or "")
    return f"{prompt}{sft_target}{eos}"


def parse_model_output(completion: str) -> ParsedModelOutput:
    """Strictly parse `<think>...</think>` followed by exactly one ```sql ... ``` block."""
    if not completion or not completion.strip():
        return ParsedModelOutput(
            is_valid_format=False, think=None, sql=None, error="Empty completion"
        )

    # Reject multiple <think> tags or multiple fenced code blocks explicitly
    lower = completion.lower()
    if lower.count("<think>") != 1 or lower.count("</think>") != 1:
        return ParsedModelOutput(
            is_valid_format=False,
            think=None,
            sql=None,
            error="Completion must contain exactly one <think>...</think> block",
        )
    if completion.count("```") != 2:
        return ParsedModelOutput(
            is_valid_format=False,
            think=None,
            sql=None,
            error="Completion must contain exactly one fenced ```sql ... ``` block",
        )

    match = _OUTPUT_PATTERN.match(completion)
    if match is None:
        return ParsedModelOutput(
            is_valid_format=False,
            think=None,
            sql=None,
            error="Completion does not match required `<think>...</think>```sql...```` layout",
        )

    sql = match.group("sql").strip()
    if not sql:
        return ParsedModelOutput(
            is_valid_format=False,
            think=match.group("think").strip(),
            sql=None,
            error="SQL block is empty",
        )

    return ParsedModelOutput(
        is_valid_format=True,
        think=match.group("think").strip(),
        sql=sql,
        error=None,
    )
