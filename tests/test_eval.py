"""Spec for src/sqlr1/eval.py (CPU only: generation is faked, scoring uses the synthetic DB)."""

import pytest

from sqlr1.eval import score_records, summarize

GOLD = "SELECT name FROM schools WHERE city = 'Fresno'"


def rec(i, difficulty, db_path):
    return {"id": f"t-{i}", "db_id": "schools", "db_path": db_path, "gold_sql": GOLD,
            "difficulty": difficulty}


def test_score_records_labels_each_outcome(db_path):
    records = [rec(i, "simple", db_path) for i in range(4)]
    completions = [
        f"```sql\n{GOLD}\n```",                          # correct
        "```sql\nSELECT name FROM schools\n```",         # runs, wrong rows
        "```sql\nSELECT nope FROM schools\n```",         # errors
        "I don't know.",                                 # no sql block
    ]
    rows = score_records(records, completions)
    assert [r["score"] for r in rows] == [1.0, 0.1, 0.0, 0.0]
    assert [r["correct"] for r in rows] == [True, False, False, False]
    assert [r["executes"] for r in rows] == [True, True, False, False]
    assert [r["has_sql"] for r in rows] == [True, True, True, False]
    assert rows[0]["id"] == "t-0" and rows[0]["difficulty"] == "simple"


def row(difficulty, correct, executes=True, has_sql=True):
    return {"difficulty": difficulty, "correct": correct, "executes": executes,
            "has_sql": has_sql}


def test_summarize_overall_and_by_difficulty():
    rows = [
        row("simple", True), row("simple", False),
        row("moderate", True), row("moderate", True), row("moderate", False, executes=False),
        row("challenging", False, executes=False, has_sql=False),
    ]
    m = summarize(rows)
    assert m["overall"]["n"] == 6
    assert m["overall"]["accuracy"] == pytest.approx(3 / 6)
    assert m["overall"]["executes"] == pytest.approx(4 / 6)
    assert m["overall"]["no_sql"] == pytest.approx(1 / 6)
    assert m["by_difficulty"]["simple"] == {"n": 2, "accuracy": pytest.approx(0.5)}
    assert m["by_difficulty"]["moderate"] == {"n": 3, "accuracy": pytest.approx(2 / 3)}
    assert m["by_difficulty"]["challenging"] == {"n": 1, "accuracy": pytest.approx(0.0)}


def test_empty_difficulty_bucket_is_none_not_zero():
    # 0.0 would read as "the model got every challenging question wrong"; None says "no data".
    m = summarize([row("simple", True)])
    assert m["by_difficulty"]["challenging"] == {"n": 0, "accuracy": None}


def test_unknown_difficulty_counts_only_in_overall():
    m = summarize([row("simple", True), row("unknown", False)])
    assert m["overall"]["n"] == 2
    assert sum(b["n"] for b in m["by_difficulty"].values()) == 1


def test_zero_rows_does_not_crash():
    m = summarize([])
    assert m["overall"] == {"n": 0, "accuracy": None, "executes": None, "no_sql": None}
