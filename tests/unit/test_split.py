"""Mandatory unit tests for leak-free grouped db_id splitting (PRD §2, §10)."""

from __future__ import annotations

import pytest

from t2s.data.split import assert_no_db_leakage, split_by_db_id
from t2s.data.validate import AuditedRow


def _make_row(
    idx: int,
    db_id: str,
    split: str = "train",
    status: str = "sft+grpo",
    eligibility: str = "sft+grpo",
) -> AuditedRow:
    return AuditedRow(
        row_id=f"{split}_{idx:05d}",
        source_split="train" if split == "train" else "dev",
        raw_index=idx,
        db_id=db_id,
        question=f"Pertanyaan {idx}?",
        query_raw="SELECT 1",
        query_final="SELECT 1",
        status=status,  # type: ignore[arg-type]
        training_eligibility=eligibility,  # type: ignore[arg-type]
        raw_exec_outcome="ok_nonempty",
        final_exec_outcome="ok_nonempty",
        spider_en_exec_outcome="ok_nonempty",
    )


def test_split_by_db_id_zero_leakage_and_reproducible() -> None:
    """Train, val, and test splits must have strictly disjoint db_id sets."""
    rows: list[AuditedRow] = []
    idx = 0
    for db_num in range(20):
        for _ in range(10):
            rows.append(_make_row(idx, f"train_db_{db_num:02d}", split="train"))
            idx += 1
    # Add 1 quarantined row and 20 dev rows on distinct test DBs
    rows.append(
        _make_row(idx, "train_db_00", split="train", status="quarantined", eligibility="none")
    )
    idx += 1
    for db_num in range(4):
        for _ in range(5):
            rows.append(
                _make_row(
                    idx, f"dev_db_{db_num:02d}", split="dev", status="eval", eligibility="none"
                )
            )
            idx += 1

    res1 = split_by_db_id(rows, val_ratio=0.10, seed=42)
    res2 = split_by_db_id(rows, val_ratio=0.10, seed=42)

    assert res1.train_db_ids == res2.train_db_ids
    assert res1.val_db_ids == res2.val_db_ids
    assert res1.test_db_ids == res2.test_db_ids

    assert len(res1.train_db_ids & res1.val_db_ids) == 0
    assert len(res1.train_db_ids & res1.test_db_ids) == 0
    assert len(res1.val_db_ids & res1.test_db_ids) == 0

    assert len(res1.train) + len(res1.val) == 200
    assert len(res1.train_val_full) == 200
    assert len(res1.val) == 20  # exact 10% (2 of 20 equal DBs)
    assert len(res1.test) == 20
    assert len(res1.quarantined) == 1


def test_assert_no_db_leakage_raises_on_overlap() -> None:
    """Explicit leakage guard must raise AssertionError on any overlap."""
    with pytest.raises(AssertionError, match="Database leakage"):
        assert_no_db_leakage(
            frozenset({"db_a", "db_b"}),
            frozenset({"db_b", "db_c"}),
            frozenset({"db_d"}),
        )
