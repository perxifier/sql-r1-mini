"""Spec for src/sqlr1/reward.py (which you write). Red until it's implemented."""

import pytest
from conftest import row_count

from sqlr1.reward import score_completion, sql_reward

GOLD = "SELECT name FROM schools WHERE city = 'Fresno'"


def wrap(sql: str, thinking: str = "The question asks for Fresno schools.") -> str:
    return f"{thinking}\n```sql\n{sql}\n```"


@pytest.mark.parametrize(
    "pred",
    [
        GOLD,
        "SELECT name FROM schools WHERE city = 'Fresno' ORDER BY name DESC",  # order ignored
        "SELECT name FROM schools WHERE id IN (1, 3)",  # different SQL, same rows
    ],
)
def test_matching_result_scores_1(db_path, pred):
    assert score_completion(wrap(pred), db_path, GOLD) == 1.0


def test_duplicates_ignored_like_bird(db_path):
    gold = "SELECT city FROM schools"  # Fresno, Oakland, Fresno, Oakland
    pred = "SELECT DISTINCT city FROM schools"
    assert score_completion(wrap(pred), db_path, gold) == 1.0


def test_runs_but_wrong_scores_0_1(db_path):
    pred = "SELECT name FROM schools WHERE city = 'Oakland'"
    assert score_completion(wrap(pred), db_path, GOLD) == 0.1


def test_column_order_matters(db_path):
    gold = "SELECT name, city FROM schools"
    pred = "SELECT city, name FROM schools"
    assert score_completion(wrap(pred), db_path, gold) == 0.1


def test_sql_error_scores_0(db_path):
    assert score_completion(wrap("SELECT nope FROM schools"), db_path, GOLD) == 0.0


@pytest.mark.parametrize(
    "text",
    [
        "SELECT name FROM schools WHERE city = 'Fresno'",  # no code block
        "```sql\n```",  # empty block
        "```sql\nSELECT name FROM schools WHERE city = 'Fresno'",  # cut off by max_tokens
        "",
    ],
)
def test_no_usable_sql_block_scores_0(db_path, text):
    assert score_completion(text, db_path, GOLD) == 0.0


def test_write_attempt_scores_0_and_db_unchanged(db_path):
    before = row_count(db_path)
    assert score_completion(wrap("DELETE FROM schools"), db_path, GOLD) == 0.0
    assert row_count(db_path) == before


def test_last_sql_block_wins(db_path):
    text = (
        "First try:\n```sql\nSELECT name FROM schools\n```\n"
        "Wait, only Fresno:\n```sql\n" + GOLD + "\n```"
    )
    assert score_completion(text, db_path, GOLD) == 1.0


def test_trl_conversational_batch(db_path):
    """The exact shape GRPOTrainer passes: conversational completions + dataset columns."""
    texts = [
        wrap(GOLD),
        wrap("SELECT name FROM schools"),
        wrap("SELEC broken"),
        "no sql here",
    ]
    completions = [[{"role": "assistant", "content": t}] for t in texts]
    n = len(completions)
    rewards = sql_reward(
        completions,
        db_path=[db_path] * n,
        gold_sql=[GOLD] * n,
        prompts=[[{"role": "user", "content": "q"}]] * n,  # extra columns must be ignored
        question=["q"] * n,
    )
    assert rewards == [1.0, 0.1, 0.0, 0.0]
    assert all(isinstance(r, float) for r in rewards)


def test_trl_plain_text_batch(db_path):
    rewards = sql_reward([wrap(GOLD), "nothing"], db_path=[db_path] * 2, gold_sql=[GOLD] * 2)
    assert rewards == [1.0, 0.0]
