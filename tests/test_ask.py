"""Spec for src/sqlr1/ask.py, the logic behind the MCP tool. A fake model stands in for vLLM."""

from pathlib import Path

from conftest import row_count

from sqlr1.ask import ask, find_databases, json_cell, reasoning_part
from sqlr1.data import build_messages
from sqlr1.execute import execute_sql
from sqlr1.schema import schema_text


def fake_model(answer: str, seen: list | None = None):
    def generate(messages):
        if seen is not None:
            seen.append(messages)
        return answer
    return generate


def answer(sql: str) -> str:
    return f"Fresno schools are rows with city = 'Fresno'.\n```sql\n{sql}\n```"


def dbs(db_path: str) -> dict[str, Path]:
    return find_databases(Path(db_path).parent)


def test_find_databases_reads_a_flat_folder(db_path):
    assert dbs(db_path) == {"schools": Path(db_path)}


def test_prompt_is_exactly_the_training_prompt(db_path):
    seen = []
    ask("Which schools are in Fresno?", "schools", dbs(db_path),
        fake_model(answer("SELECT 1"), seen), evidence="Fresno is a city.")
    assert seen == [build_messages(schema_text(db_path), "Which schools are in Fresno?",
                                   "Fresno is a city.")]


def test_success_returns_sql_reasoning_columns_and_rows(db_path):
    sql = "SELECT name FROM schools WHERE city = 'Fresno' ORDER BY id"
    out = ask("Which schools are in Fresno?", "schools", dbs(db_path), fake_model(answer(sql)))
    assert out["error"] is None
    assert out["sql"] == sql
    assert out["reasoning"] == "Fresno schools are rows with city = 'Fresno'."
    assert out["columns"] == ["name"]
    assert out["rows"] == [["Lincoln"], ["Kennedy"]]
    assert out["row_count"] == 2 and out["truncated"] is False
    assert set(out["latency_ms"]) == {"generate", "execute"}


def test_rows_are_capped_and_flagged(db_path):
    out = ask("All schools", "schools", dbs(db_path), fake_model(answer("SELECT * FROM schools")),
              max_rows=2)
    assert out["row_count"] == 2 and out["truncated"] is True


def test_no_sql_block_is_an_error_not_an_exception(db_path):
    out = ask("q", "schools", dbs(db_path), fake_model("I am not sure."))
    assert out["sql"] is None and "did not produce" in out["error"]


def test_bad_sql_returns_the_sqlite_error(db_path):
    out = ask("q", "schools", dbs(db_path), fake_model(answer("SELECT nope FROM schools")))
    assert out["error"].startswith("OperationalError")
    assert "rows" not in out


def test_writes_are_refused_and_the_database_is_unchanged(db_path):
    before = row_count(db_path)
    out = ask("q", "schools", dbs(db_path), fake_model(answer("DELETE FROM schools")))
    assert out["error"] is not None
    assert row_count(db_path) == before


def test_unknown_database_lists_the_available_ones(db_path):
    out = ask("q", "nope", dbs(db_path), fake_model(answer("SELECT 1")))
    assert out["available"] == ["schools"] and "unknown database" in out["error"]


def test_helpers():
    assert json_cell(b"\x00\x01") == "<2 bytes>" and json_cell(3) == 3
    assert reasoning_part("think\n```sql\nSELECT 1\n```") == "think"


def test_execute_returns_columns_and_honours_max_rows(db_path):
    res = execute_sql(db_path, "SELECT id, name FROM schools ORDER BY id", max_rows=3)
    assert res.columns == ("id", "name") and len(res.rows) == 3 and res.truncated
    full = execute_sql(db_path, "SELECT id FROM schools")  # reward path: everything, no cap
    assert len(full.rows) == 4 and not full.truncated


def test_model_server_failure_is_an_error_not_an_exception(db_path):
    def down(messages):
        raise ConnectionError("vLLM is not running")
    out = ask("q", "schools", dbs(db_path), down)
    assert out["error"] == "model call failed: ConnectionError: vLLM is not running"
