"""Leak-free grouped train/val/test splitting by db_id (PRD §2, §10)."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass

from t2s.data.validate import AuditedRow


@dataclass(frozen=True)
class GroupedSplitResult:
    """Leak-free dataset splits partitioned strictly by db_id."""

    train: list[AuditedRow]
    val: list[AuditedRow]
    train_val_full: list[AuditedRow]
    test: list[AuditedRow]
    quarantined: list[AuditedRow]
    train_db_ids: frozenset[str]
    val_db_ids: frozenset[str]
    test_db_ids: frozenset[str]


def split_by_db_id(
    rows: list[AuditedRow],
    val_ratio: float = 0.10,
    seed: int = 42,
) -> GroupedSplitResult:
    """Split valid training rows into train (~90%) and val (~10%) grouped strictly by db_id.

    Official dev rows (`status == "eval"`) are always isolated into `test`.
    Quarantined rows are excluded from training splits and tracked explicitly.
    """
    if not (0.0 < val_ratio < 0.5):
        raise ValueError(f"val_ratio must be in (0, 0.5), got {val_ratio}")

    valid_train_pool = [
        r for r in rows if r.source_split == "train" and r.training_eligibility != "none"
    ]
    quarantined = [r for r in rows if r.status == "quarantined"]
    test_rows = [r for r in rows if r.status == "eval"]

    if not valid_train_pool:
        raise ValueError("No valid training rows available for splitting")

    db_counts = Counter(r.db_id for r in valid_train_pool)
    unique_train_dbs = sorted(db_counts.keys())
    if len(unique_train_dbs) < 2:
        raise ValueError("Need at least 2 distinct db_id values in train pool for grouped split")

    target_val_rows = max(1, round(len(valid_train_pool) * val_ratio))

    # Deterministic shuffled greedy selection targeting closest total row count to val_ratio
    rng = random.Random(seed)
    shuffled_dbs = list(unique_train_dbs)
    rng.shuffle(shuffled_dbs)

    # Evaluate multiple deterministic greedy passes from the seeded RNG to pick best ratio match
    best_val_dbs: set[str] = set()
    best_gap = float("inf")

    for _ in range(32):
        candidate: set[str] = set()
        running = 0
        for db_id in shuffled_dbs:
            cnt = db_counts[db_id]
            # Keep at least 1 database in train
            if len(candidate) + 1 >= len(unique_train_dbs):
                break
            gap_without = abs(target_val_rows - running)
            gap_with = abs(target_val_rows - (running + cnt))
            if running == 0 or gap_with < gap_without:
                candidate.add(db_id)
                running += cnt
        gap = abs(target_val_rows - running)
        if gap < best_gap and candidate:
            best_gap = gap
            best_val_dbs = candidate
        rng.shuffle(shuffled_dbs)

    train_rows = [r for r in valid_train_pool if r.db_id not in best_val_dbs]
    val_rows = [r for r in valid_train_pool if r.db_id in best_val_dbs]

    train_db_ids = frozenset(r.db_id for r in train_rows)
    val_db_ids = frozenset(r.db_id for r in val_rows)
    test_db_ids = frozenset(r.db_id for r in test_rows)

    # Hard zero-leakage invariants (PRD §2 & Quality Gate Fase 2)
    assert_no_db_leakage(train_db_ids, val_db_ids, test_db_ids)

    # Hard completeness check: every valid train row is in train XOR val
    if len(train_rows) + len(val_rows) != len(valid_train_pool):
        raise AssertionError("Grouped split lost or duplicated training rows")

    # Accounting invariant across all raw rows
    total_out = len(train_rows) + len(val_rows) + len(test_rows) + len(quarantined)
    if total_out != len(rows):
        raise AssertionError(f"Split row count mismatch: out={total_out} != input={len(rows)}")

    return GroupedSplitResult(
        train=train_rows,
        val=val_rows,
        train_val_full=list(valid_train_pool),
        test=test_rows,
        quarantined=quarantined,
        train_db_ids=train_db_ids,
        val_db_ids=val_db_ids,
        test_db_ids=test_db_ids,
    )


def assert_no_db_leakage(
    train_db_ids: frozenset[str],
    val_db_ids: frozenset[str],
    test_db_ids: frozenset[str],
) -> None:
    """Assert pairwise disjoint db_id sets across train, val, and test splits."""
    tv = train_db_ids & val_db_ids
    tt = train_db_ids & test_db_ids
    vt = val_db_ids & test_db_ids
    if tv or tt or vt:
        raise AssertionError(
            f"Database leakage detected! train∩val={sorted(tv)}, "
            f"train∩test={sorted(tt)}, val∩test={sorted(vt)}"
        )
