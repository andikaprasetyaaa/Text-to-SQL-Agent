"""Mandatory unit tests for execution-based GRPO rewards (PRD §5.3, §10)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from t2s.agent.prompts import format_sft_target
from t2s.rewards.execution_reward import (
    make_grpo_reward_func,
    score_completion,
    score_completions_batch,
)
from t2s.sql.compare import GoldExecutionCache


def _create_sqlite_dir(tmp_path: Path) -> Path:
    sqlite_dir = tmp_path / "dbs"
    db_path = sqlite_dir / "music" / "music.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT, country TEXT)")
    conn.executemany(
        "INSERT INTO singer VALUES (?, ?, ?)",
        [(1, "Adele", "UK"), (2, "Edith", "France"), (3, "Raisa", "Indonesia")],
    )
    conn.commit()
    conn.close()
    return sqlite_dir


def test_execution_reward_exact_wrong_and_error_tiers(tmp_path: Path) -> None:
    """Reward tiers must return 1.0 (match), 0.1 (executable wrong), and 0.0 (error/bad)."""
    sqlite_dir = _create_sqlite_dir(tmp_path)
    db_path = sqlite_dir / "music" / "music.sqlite"
    gold_sql = "SELECT name FROM singer WHERE country = 'France'"
    cache = GoldExecutionCache()

    # 1. Exact execution match -> 1.0
    r_exact = score_completion(
        format_sft_target("SELECT name FROM singer WHERE country = 'France'"),
        db_id="music",
        db_path=db_path,
        gold_sql=gold_sql,
        gold_cache=cache,
    )
    assert r_exact.reward == pytest.approx(1.0)
    assert r_exact.reason == "exact_exec_match"

    # 2. Valid executable SQL, wrong result -> 0.1
    r_wrong = score_completion(
        "<think>cek semua penyanyi</think>\n```sql\nSELECT name FROM singer\n```",
        db_id="music",
        db_path=db_path,
        gold_sql=gold_sql,
        gold_cache=cache,
    )
    assert r_wrong.reward == pytest.approx(0.1)
    assert r_wrong.reason == "executable_wrong_result"

    # 3. Invalid format (missing <think>) -> 0.0
    r_fmt = score_completion(
        "```sql\nSELECT name FROM singer WHERE country = 'France'\n```",
        db_id="music",
        db_path=db_path,
        gold_sql=gold_sql,
        gold_cache=cache,
    )
    assert r_fmt.reward == pytest.approx(0.0)
    assert r_fmt.reason.startswith("invalid_format")

    # 4. Forbidden SQL (DDL/DML) -> 0.0
    r_forbidden = score_completion(
        format_sft_target("DROP TABLE singer"),
        db_id="music",
        db_path=db_path,
        gold_sql=gold_sql,
        gold_cache=cache,
    )
    assert r_forbidden.reward == pytest.approx(0.0)
    assert r_forbidden.reason.startswith("forbidden_sql")

    # 5. Execution error -> 0.0
    r_err = score_completion(
        format_sft_target("SELECT nonexistent FROM singer"),
        db_id="music",
        db_path=db_path,
        gold_sql=gold_sql,
        gold_cache=cache,
    )
    assert r_err.reward == pytest.approx(0.0)
    assert r_err.reason.startswith("exec_error")


def test_grpo_reward_func_accepts_trl_chat_completions(tmp_path: Path) -> None:
    """TRL GRPOTrainer wrapper must score chat-formatted completions in batch cleanly."""
    sqlite_dir = _create_sqlite_dir(tmp_path)
    gold_sql = "SELECT count(*) FROM singer"
    reward_fn = make_grpo_reward_func(sqlite_dir=sqlite_dir, max_workers=2)

    completions = [
        [{"role": "assistant", "content": format_sft_target("SELECT count(*) FROM singer")}],
        [{"role": "assistant", "content": format_sft_target("SELECT name FROM singer")}],
        [{"role": "assistant", "content": "not valid format"}],
    ]
    rewards = reward_fn(
        completions=completions,
        db_id=["music", "music", "music"],
        query=[gold_sql, gold_sql, gold_sql],
    )
    assert rewards == [pytest.approx(1.0), pytest.approx(0.1), pytest.approx(0.0)]

    # Verify direct batch scoring matches
    detailed = score_completions_batch(
        completions=completions,
        db_ids=["music", "music", "music"],
        gold_sqls=[gold_sql, gold_sql, gold_sql],
        sqlite_dir=sqlite_dir,
        max_workers=2,
    )
    assert [d.reward for d in detailed] == rewards
