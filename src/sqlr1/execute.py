"""Read-only, time-limited SQL execution against BIRD's SQLite databases.

Every reward and every eval goes through `execute_sql`, so it must never write to a
database and never hang. Three guards:
  1. open with a `mode=ro` URI (SQLite itself refuses writes),
  2. `PRAGMA query_only` + an authorizer that blocks ATTACH/DETACH,
  3. a progress handler that aborts the query once the deadline passes.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

DEFAULT_TIMEOUT_S = 5.0
_PROGRESS_EVERY_N_OPS = 10_000  # how often (in SQLite VM instructions) we check the clock


@dataclass(frozen=True)
class ExecResult:
    rows: tuple[tuple, ...] | None  # None when the query failed
    error: str | None  # None when the query succeeded
    elapsed_s: float
    columns: tuple[str, ...] | None = None  # result column names (None on failure)
    truncated: bool = False  # True when max_rows cut the result short

    @property
    def ok(self) -> bool:
        return self.error is None


def _deny_attach(action, *_args):
    if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite file read-only. Raises sqlite3.OperationalError if it doesn't exist."""
    # as_uri() percent-encodes spaces and handles Windows drive letters.
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    # BIRD has some non-UTF-8 text; don't crash on it.
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    conn.execute("PRAGMA query_only = ON")
    conn.set_authorizer(_deny_attach)
    return conn


def execute_sql(
    db_path: str | Path, sql: str, timeout_s: float = DEFAULT_TIMEOUT_S,
    max_rows: int | None = None,
) -> ExecResult:
    """Run one SQL statement read-only. Returns rows or an error string; never raises.

    max_rows=None (rewards, eval) fetches everything: set equality needs every row.
    An interactive caller sets it so a huge SELECT can't fill memory; `truncated` says
    whether more rows existed.
    """
    start = time.monotonic()
    deadline = start + timeout_s
    try:
        conn = connect_readonly(db_path)
    except sqlite3.Error as e:
        return ExecResult(None, f"connect: {e}", time.monotonic() - start)

    # KNOW THIS LINE: returning non-zero from the handler makes SQLite abort the
    # running statement with "interrupted". It also fires during fetchall().
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), _PROGRESS_EVERY_N_OPS)
    try:
        cursor = conn.execute(sql)
        columns = tuple(d[0] for d in cursor.description or ())
        if max_rows is None:
            fetched, truncated = cursor.fetchall(), False
        else:
            fetched = cursor.fetchmany(max_rows + 1)  # one extra row tells us if there's more
            truncated = len(fetched) > max_rows
            fetched = fetched[:max_rows]
        rows = tuple(tuple(r) for r in fetched)
        return ExecResult(rows, None, time.monotonic() - start, columns, truncated)
    except Exception as e:  # sqlite3.Error, plus Warning for multi-statement input
        elapsed = time.monotonic() - start
        msg = "timeout" if time.monotonic() > deadline else f"{type(e).__name__}: {e}"
        return ExecResult(None, msg, elapsed)
    finally:
        conn.close()


# One entry per distinct gold query (~9k for BIRD train), so it is left unbounded.
_gold_cache: dict[tuple[str, str, float], ExecResult] = {}


def execute_sql_cached(
    db_path: str, sql: str, timeout_s: float = DEFAULT_TIMEOUT_S
) -> ExecResult:
    """Same as execute_sql but memoized. Use for GOLD queries only: during GRPO the same
    gold SQL is compared against 8 completions per prompt, every epoch."""
    key = (str(db_path), sql, timeout_s)
    if key in _gold_cache:
        return _gold_cache[key]
    res = execute_sql(db_path, sql, timeout_s)
    # KNOW THIS LINE: never cache a timeout. Under load a fast gold query can time out once;
    # caching that would score the prompt as "gold failed" for the rest of training.
    if res.error != "timeout":
        _gold_cache[key] = res
    return res
