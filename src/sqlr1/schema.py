"""Turn a SQLite database into prompt text: CREATE TABLE statements + sample rows.

The output is deterministic for a given database, so every question on that database
shares a byte-identical prefix. That's what makes prefix caching / RadixAttention pay off
in the serving benchmark.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from sqlr1.execute import connect_readonly

N_SAMPLE_ROWS = 3
MAX_CELL_CHARS = 40


def _quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _fmt_cell(value) -> str:
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    text = str(value).replace("\n", " ")
    return text if len(text) <= MAX_CELL_CHARS else text[: MAX_CELL_CHARS - 3] + "..."


@lru_cache(maxsize=256)
def schema_text(db_path: str | Path, n_rows: int = N_SAMPLE_ROWS) -> str:
    """CREATE TABLE text for every user table, each followed by n_rows sample rows."""
    conn = connect_readonly(db_path)
    try:
        tables = conn.execute(
            "SELECT name, sql FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        blocks = []
        for name, ddl in tables:
            block = [ddl.strip().rstrip(";") + ";"]
            if n_rows > 0:
                cur = conn.execute(f"SELECT * FROM {_quote_ident(name)} LIMIT {int(n_rows)}")
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
                if rows:
                    block.append(f"/* {len(rows)} sample rows from {name}:")
                    block.append(" | ".join(cols))
                    block.extend(" | ".join(_fmt_cell(v) for v in row) for row in rows)
                    block.append("*/")
            blocks.append("\n".join(block))
        return "\n\n".join(blocks)
    finally:
        conn.close()
