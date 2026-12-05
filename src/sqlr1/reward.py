"""Execution-based reward (same scheme as Arctic-Text2SQL-R1).

    1.0  the predicted SQL's result set equals the gold result set
    0.1  the predicted SQL runs but returns a different result
    0.0  no ```sql block, or the SQL errors / times out

>>> YOU WRITE THIS FILE. Make `pytest tests/test_reward.py -q` go green. <<<

Pieces you'll need (already written):
    from sqlr1.data import extract_sql              # text -> SQL string or None
    from sqlr1.execute import execute_sql           # run model SQL: ExecResult(rows, error, ...)
    from sqlr1.execute import execute_sql_cached    # run GOLD SQL (memoized; args must be str)

"Equals" means set equality over row tuples, like BIRD's official evaluator:
row order and duplicates don't matter, column order does.

Things to decide and be able to defend in an interview:
  - What should the reward be if the GOLD query itself fails? (It can't after the train
    filter, but dev is unfiltered.)
  - Why 0.1 for "runs but wrong" instead of 0? Think about a GRPO group where all 8
    answers are wrong: what are the advantages then?
"""

from __future__ import annotations

CORRECT = 1.0
EXECUTES = 0.1
FAILS = 0.0


def score_completion(text: str, db_path: str, gold_sql: str) -> float:
    """Score one model completion (plain text) against the gold SQL. Returns 1.0 / 0.1 / 0.0."""
    raise NotImplementedError("implement me: see the module docstring")


def sql_reward(completions, db_path, gold_sql, **kwargs) -> list[float]:
    """TRL GRPOTrainer reward function.

    TRL calls this with one entry per sampled completion, and passes every extra dataset
    column as a keyword argument of the same length. So `db_path[i]` and `gold_sql[i]` belong
    to `completions[i]`. Unused columns (prompt, question, ...) land in **kwargs.

    `completions[i]` is a plain string for text datasets, or a list of messages like
    [{"role": "assistant", "content": "..."}] for conversational ones (ours). Handle both.

    Returns a list of floats, one per completion.
    """
    raise NotImplementedError("implement me: see the module docstring")
