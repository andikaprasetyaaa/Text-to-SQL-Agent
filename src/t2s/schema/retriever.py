"""Schema retriever and graceful budget-aware schema pruning (PRD §3.3, §9.1)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from t2s.schema.serializer import DatabaseSchema, render_ddl

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+", re.UNICODE)
_APPROX_TOK_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class SchemaRetrievalResult:
    """Serialized DDL schema together with truncation audit metadata."""

    ddl: str
    truncation_stage: str
    sample_values_used: int
    approx_tokens: int


def approx_token_len(text: str) -> int:
    """Deterministic tokenizer-free upper-bound token count approximation."""
    # Multiply word/punct count slightly (1.25x) to leave safe headroom for BPE subwords
    return int(len(_APPROX_TOK_RE.findall(text)) * 1.25) + 1


def _tokenize_ident(text: str) -> set[str]:
    """Split camelCase and snake_case identifiers into lowercase search tokens."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text).replace("_", " ")
    return {tok.lower() for tok in _TOKEN_RE.findall(spaced) if len(tok) >= 2}


def _score_column(
    question_tokens: set[str],
    table_name: str,
    col_name: str,
    sample_values: tuple[str, ...],
    is_key: bool,
) -> float:
    """Compute lexical relevance score for a column against question tokens."""
    score = 2.0 if is_key else 0.0
    col_tokens = _tokenize_ident(col_name)
    tbl_tokens = _tokenize_ident(table_name)
    score += 3.0 * len(question_tokens & col_tokens)
    score += 1.5 * len(question_tokens & tbl_tokens)

    # Check sample value overlap to bridge Indonesian/English entities
    sample_tokens: set[str] = set()
    for val in sample_values:
        sample_tokens |= _tokenize_ident(val)
    score += 2.5 * len(question_tokens & sample_tokens)
    return score


def _extract_sql_identifiers(sql: str | None) -> set[str]:
    """Extract lowercase identifier tokens from gold SQL so training pruning never drops them."""
    if not sql:
        return set()
    return {tok.lower() for tok in _TOKEN_RE.findall(sql)}


def retrieve_and_fit_schema(
    schema: DatabaseSchema,
    question: str,
    max_schema_tokens: int,
    initial_samples_per_column: int = 3,
    protected_sql: str | None = None,
) -> SchemaRetrievalResult:
    """Serialize DDL schema within `max_schema_tokens` without ever truncating target SQL.

    Truncation hierarchy (PRD §3.3):
    1. Full DDL with `initial_samples_per_column` (default 3) sample values per column.
    2. Reduce sample values per column (e.g. 3 -> 1 -> 0).
    3. Prune lowest-relevance non-key columns (preserving PKs, FKs, and any protected SQL cols).
    """
    # Stage 0: try full schema with initial sample count
    ddl_full = render_ddl(schema, max_samples_per_column=initial_samples_per_column)
    toks_full = approx_token_len(ddl_full)
    if toks_full <= max_schema_tokens:
        return SchemaRetrievalResult(
            ddl=ddl_full,
            truncation_stage="none",
            sample_values_used=initial_samples_per_column,
            approx_tokens=toks_full,
        )

    # Stage 1: reduce sample values first (e.g., 2 -> 1 -> 0)
    for n_samples in range(initial_samples_per_column - 1, -1, -1):
        ddl_reduced = render_ddl(schema, max_samples_per_column=n_samples)
        toks_reduced = approx_token_len(ddl_reduced)
        if toks_reduced <= max_schema_tokens:
            return SchemaRetrievalResult(
                ddl=ddl_reduced,
                truncation_stage=f"reduced_samples_{n_samples}",
                sample_values_used=n_samples,
                approx_tokens=toks_reduced,
            )

    # Stage 2: prune irrelevant non-key columns while keeping PK/FK and protected identifiers
    q_tokens = _tokenize_ident(question)
    protected_tokens = _extract_sql_identifiers(protected_sql)

    included: dict[str, set[str]] = {}
    prunable: list[tuple[float, str, str]] = []

    for table in schema.tables:
        fk_cols = {fk.from_column.lower() for fk in table.foreign_keys}
        pk_cols = {pk.lower() for pk in table.primary_keys}
        col_set: set[str] = set()
        for col in table.columns:
            col_lower = col.name.lower()
            col_set.add(col.name)
            is_key = col.is_pk or col_lower in pk_cols or col_lower in fk_cols
            is_protected = col_lower in protected_tokens
            if not is_key and not is_protected:
                score = _score_column(
                    q_tokens, table.name, col.name, col.sample_values, is_key=False
                )
                prunable.append((score, table.name, col.name))
        included[table.name] = col_set

    # Sort ascending by relevance so least relevant columns are pruned first
    prunable.sort(key=lambda item: (item[0], item[1], item[2]))

    for _, table_name, col_name in prunable:
        if len(included[table_name]) > 1:
            included[table_name].discard(col_name)
        ddl_pruned = render_ddl(
            schema,
            max_samples_per_column=0,
            included_columns_by_table=included,
        )
        toks_pruned = approx_token_len(ddl_pruned)
        if toks_pruned <= max_schema_tokens:
            return SchemaRetrievalResult(
                ddl=ddl_pruned,
                truncation_stage="pruned_columns",
                sample_values_used=0,
                approx_tokens=toks_pruned,
            )

    # Fallback: if even minimal key-only schema slightly exceeds budget, drop unrelated tables
    # without touching protected tables
    table_scores: list[tuple[float, str]] = []
    for table in schema.tables:
        if table.name.lower() in protected_tokens:
            continue
        t_score = sum(
            _score_column(q_tokens, table.name, c.name, c.sample_values, c.is_pk)
            for c in table.columns
        )
        table_scores.append((t_score, table.name))
    table_scores.sort(key=lambda item: (item[0], item[1]))

    for _, table_name in table_scores:
        if len(included) <= 1:
            break
        included.pop(table_name, None)
        ddl_pruned_t = render_ddl(
            schema,
            max_samples_per_column=0,
            included_columns_by_table=included,
        )
        toks_pruned_t = approx_token_len(ddl_pruned_t)
        if toks_pruned_t <= max_schema_tokens:
            return SchemaRetrievalResult(
                ddl=ddl_pruned_t,
                truncation_stage="pruned_tables",
                sample_values_used=0,
                approx_tokens=toks_pruned_t,
            )

    final_ddl = render_ddl(schema, max_samples_per_column=0, included_columns_by_table=included)
    return SchemaRetrievalResult(
        ddl=final_ddl,
        truncation_stage="pruned_tables",
        sample_values_used=0,
        approx_tokens=approx_token_len(final_ddl),
    )
