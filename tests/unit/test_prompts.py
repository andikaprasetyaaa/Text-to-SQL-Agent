"""Mandatory unit tests for unified prompt template and strict output parser (PRD §3.3, §10)."""

from __future__ import annotations

from t2s.agent.prompts import (
    SYSTEM_PROMPT,
    build_chat_messages,
    build_repair_messages,
    build_user_prompt,
    format_sft_target,
    parse_model_output,
    render_generation_prompt,
    render_sft_example,
)


def test_unified_prompt_structure() -> None:
    """Prompt builder must include db_id, DDL schema, question, and output format hint."""
    ddl = "CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT);"
    user_msg = build_user_prompt("Berapa jumlah penyanyi?", ddl, "concert_singer")
    assert "Database: concert_singer" in user_msg
    assert "CREATE TABLE singer" in user_msg
    assert "Berapa jumlah penyanyi?" in user_msg
    assert "<think>" in user_msg and "```sql" in user_msg

    messages = build_chat_messages("Berapa jumlah penyanyi?", ddl, "concert_singer")
    assert len(messages) == 2
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert messages[1] == {"role": "user", "content": user_msg}


def test_sft_target_has_empty_think_block_and_roundtrips() -> None:
    """PRD §3.3: SFT target must contain SQL only with an empty <think> block."""
    gold = "SELECT count(*) FROM singer WHERE country = 'France'"
    target = format_sft_target(gold)
    assert target == f"<think>\n</think>\n```sql\n{gold}\n```"

    parsed = parse_model_output(target)
    assert parsed.is_valid_format is True
    assert parsed.think == ""
    assert parsed.sql == gold


def test_parser_accepts_nonempty_reasoning_for_grpo_and_inference() -> None:
    """GRPO/inference outputs with non-empty reasoning inside <think> must parse cleanly."""
    completion = (
        "<think>\nTabel singer memiliki kolom country; filter country = 'France'.\n</think>\n"
        "```sql\nSELECT count(*) FROM singer WHERE country = 'France'\n```"
    )
    parsed = parse_model_output(completion)
    assert parsed.is_valid_format is True
    assert parsed.think is not None and "country = 'France'" in parsed.think
    assert parsed.sql == "SELECT count(*) FROM singer WHERE country = 'France'"


def test_parser_rejects_malformed_outputs() -> None:
    """Invalid formats must fail format validation so GRPO assigns 0.0 reward."""
    bad_cases = [
        "",
        "SELECT * FROM singer",
        "```sql\nSELECT * FROM singer\n```",  # missing <think>
        "<think>ok</think>\nSELECT * FROM singer",  # missing ```sql fence
        "<think>a</think><think>b</think>\n```sql\nSELECT 1\n```",  # duplicate think
        "<think></think>\n```sql\nSELECT 1\n```\n```sql\nSELECT 2\n```",  # duplicate SQL blocks
        "<think></think>\n```sql\n   \n```",  # empty SQL
        "<think></think>\n```sql\nSELECT 1\n```\ntrailing explanation text",  # trailing prose
    ]
    for bad in bad_cases:
        parsed = parse_model_output(bad)
        assert parsed.is_valid_format is False, f"Should have rejected: {bad!r}"


def test_repair_messages_include_previous_sql_and_error() -> None:
    """Repair prompt must include prior SQL attempt and exact executor error message."""
    msgs = build_repair_messages(
        question="Berapa penyanyi?",
        schema_ddl="CREATE TABLE singer (id INT);",
        db_id="concert_singer",
        previous_sql="SELECT count(*) FROM singers",
        error_message="no such table: singers",
    )
    assert len(msgs) == 4
    assert msgs[2]["role"] == "assistant"
    assert "singers" in msgs[2]["content"]
    assert msgs[3]["role"] == "user"
    assert "no such table: singers" in msgs[3]["content"]


class _FakeQwen35Tokenizer:
    eos_token = "<|im_end|>"

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        del tokenize
        body = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return body + ("<|im_start|>assistant\n<think>\n" if add_generation_prompt else "")


def test_render_generation_prompt_strips_auto_think_prefill_and_matches_sft() -> None:
    """SFT, GRPO, eval, and inference must share the exact same assistant boundary."""
    tok = _FakeQwen35Tokenizer()
    msgs = build_chat_messages("Berapa?", "CREATE TABLE t (id INT);", "db1")
    prompt = render_generation_prompt(tok, msgs)
    assert prompt.endswith("<|im_start|>assistant\n")
    assert not prompt.endswith("<think>\n")

    target = format_sft_target("SELECT count(*) FROM t")
    full_sft = render_sft_example(tok, msgs, target)
    assert full_sft == f"{prompt}{target}<|im_end|>"
