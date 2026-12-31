"""SQLite DDL schema serializer with PK, FK, and up to 3 sample values per column (PRD §3.3)."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ColumnSchema:
    """Metadata and sample values for a single SQLite column."""

    name: str
    col_type: str
    not_null: bool
    is_pk: bool
    sample_values: tuple[str, ...]


@dataclass(frozen=True)
class ForeignKeySchema:
    """Foreign key relationship on a SQLite table."""

    from_column: str
    to_table: str
    to_column: str


@dataclass(frozen=True)
class TableSchema:
    """Structured metadata for a single SQLite table."""

    name: str
    columns: tuple[ColumnSchema, ...]
    primary_keys: tuple[str, ...]
    foreign_keys: tuple[ForeignKeySchema, ...]


@dataclass(frozen=True)
class DatabaseSchema:
    """Complete structured schema for a SQLite database."""

    db_id: str
    tables: tuple[TableSchema, ...]


def _quote_ident(name: str) -> str:
    """Safely double-quote a SQLite identifier if needed."""
    escaped = name.replace('"', '""')
    return f'"{escaped}"'


def _format_sample_value(value: object, max_chars: int = 48) -> str:
    """Format a SQLite cell value concisely for inline DDL comments."""
    if isinstance(value, bytes):
        return f"<bytes:{len(value)}>"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value).replace("\n", " ").replace("\r", " ").strip()
    if len(text) > max_chars:
        text = text[: max_chars - 3] + "..."
    escaped = text.replace("'", "''")
    return f"'{escaped}'"


def _fetch_sample_values(
    conn: sqlite3.Connection,
    table_name: str,
    column_name: str,
    limit: int,
) -> tuple[str, ...]:
    """Read up to `limit` distinct non-null sample values from a SQLite column."""
    if limit <= 0:
        return ()
    query = (
        f"SELECT DISTINCT {_quote_ident(column_name)} "
        f"FROM {_quote_ident(table_name)} "
        f"WHERE {_quote_ident(column_name)} IS NOT NULL "
        f"LIMIT ?"
    )
    try:
        rows = conn.execute(query, (limit,)).fetchall()
    except sqlite3.Error:
        return ()
    return tuple(_format_sample_value(row[0]) for row in rows)


def introspect_sqlite_schema(
    db_path: Path,
    db_id: str,
    sample_values_per_column: int = 3,
) -> DatabaseSchema:
    """Introspect a SQLite database in strict read-only URI mode."""
    resolved = db_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"SQLite file not found: {resolved}")

    uri = f"file:{resolved.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        table_rows = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY rowid"
        ).fetchall()

        tables: list[TableSchema] = []
        for (table_name,) in table_rows:
            tname = str(table_name)
            col_rows = conn.execute(f"PRAGMA table_info({_quote_ident(tname)})").fetchall()
            # PRAGMA table_info columns: (cid, name, type, notnull, dflt_value, pk)
            pk_pairs: list[tuple[int, str]] = []
            columns: list[ColumnSchema] = []
            for row in col_rows:
                cname = str(row[1])
                ctype = str(row[2] or "TEXT").strip() or "TEXT"
                not_null = bool(row[3])
                pk_order = int(row[5])
                if pk_order > 0:
                    pk_pairs.append((pk_order, cname))
                samples = _fetch_sample_values(conn, tname, cname, sample_values_per_column)
                columns.append(
                    ColumnSchema(
                        name=cname,
                        col_type=ctype,
                        not_null=not_null,
                        is_pk=pk_order > 0,
                        sample_values=samples,
                    )
                )

            pk_pairs.sort(key=lambda item: item[0])
            primary_keys = tuple(name for _, name in pk_pairs)

            fk_rows = conn.execute(f"PRAGMA foreign_key_list({_quote_ident(tname)})").fetchall()
            # PRAGMA foreign_key_list: (id, seq, table, from, to, on_update, on_delete, match)
            foreign_keys: list[ForeignKeySchema] = []
            for fk in fk_rows:
                to_table = str(fk[2])
                from_col = str(fk[3])
                to_col = str(fk[4]) if fk[4] is not None else ""
                if from_col and to_table:
                    foreign_keys.append(
                        ForeignKeySchema(
                            from_column=from_col,
                            to_table=to_table,
                            to_column=to_col or from_col,
                        )
                    )

            tables.append(
                TableSchema(
                    name=tname,
                    columns=tuple(columns),
                    primary_keys=primary_keys,
                    foreign_keys=tuple(foreign_keys),
                )
            )
    finally:
        conn.close()

    return DatabaseSchema(db_id=db_id, tables=tuple(tables))


def render_ddl(
    schema: DatabaseSchema,
    max_samples_per_column: int = 3,
    included_columns_by_table: dict[str, set[str]] | None = None,
) -> str:
    """Serialize a DatabaseSchema into clean SQLite DDL with PK, FK, and sample value comments."""
    blocks: list[str] = []
    included_tables = (
        {t.lower() for t in included_columns_by_table}
        if included_columns_by_table is not None
        else None
    )

    for table in schema.tables:
        t_lower = table.name.lower()
        if included_tables is not None and t_lower not in included_tables:
            continue

        allowed_cols: set[str] | None = None
        if included_columns_by_table is not None:
            for k, v in included_columns_by_table.items():
                if k.lower() == t_lower:
                    allowed_cols = {c.lower() for c in v}
                    break

        kept_columns = [
            col for col in table.columns if allowed_cols is None or col.name.lower() in allowed_cols
        ]
        if not kept_columns:
            continue

        kept_col_names_lower = {c.name.lower() for c in kept_columns}
        lines: list[str] = []

        for col in kept_columns:
            parts = [f"  {col.name} {col.col_type}"]
            if col.not_null:
                parts.append("NOT NULL")
            col_def = " ".join(parts)
            samples = col.sample_values[:max_samples_per_column]
            if samples:
                comment = ", ".join(samples)
                lines.append(f"{col_def}, -- contoh: {comment}")
            else:
                lines.append(f"{col_def},")

        kept_pks = [pk for pk in table.primary_keys if pk.lower() in kept_col_names_lower]
        if kept_pks:
            lines.append(f"  PRIMARY KEY ({', '.join(kept_pks)}),")

        for fk in table.foreign_keys:
            if fk.from_column.lower() not in kept_col_names_lower:
                continue
            if included_tables is not None and fk.to_table.lower() not in included_tables:
                continue
            lines.append(
                f"  FOREIGN KEY ({fk.from_column}) REFERENCES {fk.to_table}({fk.to_column}),"
            )

        # Strip trailing comma from the last DDL body line (preserving inline comment if present)
        last = lines[-1]
        if ", -- " in last:
            lines[-1] = last.replace(", -- ", " -- ", 1)
        elif last.endswith(","):
            lines[-1] = last[:-1]

        block = f"CREATE TABLE {table.name} (\n" + "\n".join(lines) + "\n);"
        blocks.append(block)

    return "\n\n".join(blocks)


def serialize_sqlite_ddl(
    db_path: Path,
    db_id: str,
    sample_values_per_column: int = 3,
) -> str:
    """Convenience entrypoint: introspect SQLite DB and serialize to DDL."""
    schema = introspect_sqlite_schema(
        db_path, db_id=db_id, sample_values_per_column=sample_values_per_column
    )
    return render_ddl(schema, max_samples_per_column=sample_values_per_column)
