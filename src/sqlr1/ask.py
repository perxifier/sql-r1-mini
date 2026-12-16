"""Answer a question about a SQLite database with the trained model: the logic behind the MCP tool.

No MCP and no network code lives here. The model is any function `generate(messages) -> str`,
so tests use a fake and the server (mcp_server/server.py) plugs in an OpenAI-compatible client
for vLLM. The prompt is built exactly as in training (data.build_messages + schema.schema_text):
the adapter only learned this format.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

from sqlr1.data import build_messages, extract_sql
from sqlr1.execute import DEFAULT_TIMEOUT_S, connect_readonly, execute_sql
from sqlr1.schema import schema_text

MAX_ROWS = 50  # rows returned to the caller; an agent rarely needs more, and context is costly
Generate = Callable[[list[dict]], str]


def find_databases(db_dir: str | Path) -> dict[str, Path]:
    """Map db_id -> .sqlite path. Accepts BIRD's layout (<dir>/<db_id>/<db_id>.sqlite)
    and a flat folder of <db_id>.sqlite files."""
    root = Path(db_dir)
    found = {p.stem: p for p in root.glob("*.sqlite")}
    for sub in root.iterdir() if root.is_dir() else ():
        candidate = sub / f"{sub.name}.sqlite"
        if sub.is_dir() and candidate.exists():
            found[sub.name] = candidate
    return dict(sorted(found.items()))


def table_names(db_path: Path) -> list[str]:
    conn = connect_readonly(db_path)
    try:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table' "
                            "AND name NOT LIKE 'sqlite_%' ORDER BY name").fetchall()
        return [r[0] for r in rows]
    finally:
        conn.close()


@lru_cache(maxsize=64)
def cached_schema(db_path: Path) -> str:
    """Schema text reads sample rows from every table: do it once per database."""
    return schema_text(db_path)


def json_cell(value):
    """SQLite cells are int, float, str, None or bytes; JSON has no bytes."""
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    return value


def reasoning_part(text: str) -> str:
    """The model's reasoning: everything before its last ```sql block."""
    cut = text.rfind("```sql")
    return (text[:cut] if cut >= 0 else text).strip()


def ask(question: str, db_id: str, databases: dict[str, Path], generate: Generate,
        evidence: str = "", max_rows: int = MAX_ROWS,
        timeout_s: float = DEFAULT_TIMEOUT_S) -> dict:
    """Question -> SQL (from the model) -> rows (read-only, time-limited). Never raises:
    every failure comes back as `error`, so an agent can read it and try again."""
    if db_id not in databases:
        return {"db_id": db_id, "error": f"unknown database {db_id!r}",
                "available": list(databases)}
    db_path = databases[db_id]

    # KNOW THIS LINE: the same prompt builder as training. A different format (other wording,
    # no sample rows) would silently lose much of what GRPO taught the adapter.
    messages = build_messages(cached_schema(db_path), question, evidence)
    t0 = time.perf_counter()
    try:
        text = generate(messages)
    except Exception as e:  # model server down, timeout, bad model name: still answer as data
        return {"db_id": db_id, "question": question, "sql": None,
                "error": f"model call failed: {type(e).__name__}: {e}"}
    gen_ms = round(1000 * (time.perf_counter() - t0), 1)

    sql = extract_sql(text)
    out = {"db_id": db_id, "question": question, "sql": sql,
           "reasoning": reasoning_part(text), "latency_ms": {"generate": gen_ms}}
    if sql is None:
        return {**out, "error": "the model did not produce a ```sql block"}

    res = execute_sql(db_path, sql, timeout_s=timeout_s, max_rows=max_rows)
    out["latency_ms"]["execute"] = round(1000 * res.elapsed_s, 1)
    if not res.ok:
        return {**out, "error": res.error}
    return {**out, "error": None, "columns": list(res.columns or ()),
            "rows": [[json_cell(v) for v in row] for row in res.rows],
            "row_count": len(res.rows), "truncated": res.truncated}
