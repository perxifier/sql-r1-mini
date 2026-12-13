from collections import Counter

import pytest
from conftest import LONG_TEXT

from sqlr1 import data
from sqlr1.data import build_messages, extract_sql, filter_train, split_holdout
from sqlr1.execute import ExecResult
from sqlr1.schema import MAX_CELL_CHARS, schema_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("```sql\nSELECT 1\n```", "SELECT 1"),
        ("thinking...\n```SQL\nSELECT 2;\n```", "SELECT 2;"),
        ("```sqlite\nSELECT 3\n```", "SELECT 3"),
        ("```sql\nSELECT 1\n```\nbetter:\n```sql\nSELECT 4\n```", "SELECT 4"),
        ("```sql SELECT 5```", "SELECT 5"),
        ("no block at all", None),
        ("```\nSELECT 6\n```", None),  # untagged block: we asked for ```sql
        ("```sql\n   \n```", None),
        ("```sql\nSELECT 7", None),  # truncated
        ("", None),
        (None, None),
    ],
)
def test_extract_sql(text, expected):
    assert extract_sql(text) == expected


def test_schema_text_has_ddl_and_samples(db_path):
    text = schema_text(db_path)
    assert "CREATE TABLE schools" in text
    assert "sample rows from schools" in text
    assert "Lincoln" in text
    assert "NULL" in text  # Kennedy's sat_math
    assert "sample rows from empty_table" not in text  # no rows, no sample block


def test_schema_text_truncates_long_cells(db_path):
    text = schema_text(db_path)
    assert LONG_TEXT not in text
    assert "x" * (MAX_CELL_CHARS - 3) + "..." in text


def test_schema_text_is_deterministic(db_path):
    schema_text.cache_clear()
    first = schema_text(db_path)
    schema_text.cache_clear()
    assert schema_text(db_path) == first


def test_build_messages_puts_schema_before_question():
    msgs = build_messages("CREATE TABLE t (a);", "How many?", "a is a count")
    assert [m["role"] for m in msgs] == ["system", "user"]
    user = msgs[1]["content"]
    assert user.index("CREATE TABLE") < user.index("External knowledge") < user.index("How many?")
    assert "```sql" in user


def test_build_messages_skips_empty_evidence():
    assert "External knowledge" not in build_messages("S", "Q", "  ")[1]["content"]


def _rec(db_path, sql):
    return {"db_path": db_path, "gold_sql": sql, "prompt": []}


def test_filter_train_drops_bad_gold(db_path):
    records = [
        _rec(db_path, "SELECT name FROM schools"),
        _rec(db_path, "SELECT * FROM empty_table"),
        _rec(db_path, "SELECT broken FROM nowhere"),
    ]
    kept, report = filter_train(records)
    assert kept == records[:1]
    assert report["dropped_gold_empty"] == 1
    assert report["dropped_gold_error"] == 1
    assert report["kept"] == 1


def test_split_holdout_is_disjoint_and_deterministic():
    records = [{"id": i} for i in range(100)]
    train, hold = split_holdout(records, size=10, seed=0)
    assert len(hold) == 10 and len(train) == 90
    assert not {r["id"] for r in train} & {r["id"] for r in hold}
    assert split_holdout(records, size=10, seed=0)[1] == hold


def test_filter_train_retries_timeouts_alone(db_path, monkeypatch):
    """A gold query that times out under parallel load gets one solo retry before it's dropped."""
    flaky, slow = "SELECT 1 AS flaky", "SELECT 1 AS slow"
    real = data.execute_sql
    calls = Counter()

    def busy_machine(path, sql, timeout_s):
        calls[sql] += 1
        if sql == flaky and calls[sql] == 1:  # first try loses out to the other workers
            return ExecResult(None, "timeout", timeout_s)
        if sql == slow:  # genuinely too slow, every time
            return ExecResult(None, "timeout", timeout_s)
        return real(path, sql, timeout_s=timeout_s)

    monkeypatch.setattr(data, "execute_sql", busy_machine)
    records = [_rec(db_path, flaky), _rec(db_path, slow)]
    kept, report = filter_train(records)
    assert kept == records[:1]
    assert report["dropped_gold_timeout"] == 1
    assert report["kept_after_timeout_retry"] == 1
