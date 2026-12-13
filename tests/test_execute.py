import sqlite3

from conftest import row_count

from sqlr1 import execute
from sqlr1.execute import ExecResult, execute_sql, execute_sql_cached


def test_select_returns_rows(db_path):
    res = execute_sql(db_path, "SELECT name FROM schools WHERE city = 'Fresno' ORDER BY id")
    assert res.ok
    assert res.rows == (("Lincoln",), ("Kennedy",))


def test_bad_sql_returns_error(db_path):
    res = execute_sql(db_path, "SELECT no_such_column FROM schools")
    assert not res.ok
    assert res.rows is None
    assert "no_such_column" in res.error


def test_missing_db_returns_error(tmp_path):
    res = execute_sql(tmp_path / "nope.sqlite", "SELECT 1")
    assert not res.ok
    assert res.error.startswith("connect")


def test_write_attempts_are_rejected(db_path):
    before = row_count(db_path)
    for sql in (
        "INSERT INTO schools VALUES (99, 'Hack', 'X', 1)",
        "DELETE FROM schools",
        "DROP TABLE schools",
        "UPDATE schools SET sat_math = 0",
        "CREATE TABLE pwned (x)",
    ):
        res = execute_sql(db_path, sql)
        assert not res.ok, sql
    assert row_count(db_path) == before


def test_multiple_statements_rejected(db_path):
    res = execute_sql(db_path, "SELECT 1; DROP TABLE schools")
    assert not res.ok
    assert row_count(db_path) > 0


def test_attach_is_denied(db_path, tmp_path):
    res = execute_sql(db_path, f"ATTACH DATABASE '{tmp_path / 'other.db'}' AS other")
    assert not res.ok
    assert not (tmp_path / "other.db").exists()


def test_timeout_aborts_runaway_query(db_path):
    runaway = (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
        "SELECT COUNT(*) FROM c"
    )
    res = execute_sql(db_path, runaway, timeout_s=0.5)
    assert res.error == "timeout"
    assert res.elapsed_s < 3


def test_cached_matches_uncached(db_path):
    sql = "SELECT COUNT(*) FROM schools"
    assert execute_sql_cached(db_path, sql) is execute_sql_cached(db_path, sql)
    assert execute_sql_cached(db_path, sql).rows == execute_sql(db_path, sql).rows


def test_file_is_untouched_by_readonly_connection(db_path):
    # sanity: a normal read-write connection still works, i.e. we didn't corrupt the file
    conn = sqlite3.connect(db_path)
    assert conn.execute("SELECT COUNT(*) FROM schools").fetchone()[0] == 4
    conn.close()


def test_cached_does_not_keep_timeouts(db_path, monkeypatch):
    """A gold query that timed out once (busy machine) is re-run next time, not cached."""
    outcomes = iter([ExecResult(None, "timeout", 5.0), ExecResult(((1,),), None, 0.01)])
    monkeypatch.setattr(execute, "execute_sql", lambda *args, **kwargs: next(outcomes))
    sql = "SELECT 'not cached after a timeout'"
    assert execute_sql_cached(db_path, sql).error == "timeout"
    assert execute_sql_cached(db_path, sql).rows == ((1,),)
    assert execute_sql_cached(db_path, sql).rows == ((1,),)  # cached now: no third run
