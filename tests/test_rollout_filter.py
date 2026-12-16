"""Spec for the CPU parts of src/sqlr1/rollout_filter.py (the GPU rollout runs on the pod)."""

import json

import pytest

from sqlr1 import rollout_filter
from sqlr1.data import write_jsonl
from sqlr1.rollout_filter import GROUP, filter_train, histogram


def _rollout(qid: str, n_correct: int) -> dict:
    rewards = [1.0] * n_correct + [0.1] * (GROUP - n_correct)
    return {"id": qid, "db_id": "db_" + qid, "rewards": rewards, "n_correct": n_correct,
            "n_truncated": 0}


def test_settings_match_the_grpo_config():
    from pathlib import Path

    from sqlr1.train_grpo import load_config
    t = load_config(Path(__file__).resolve().parents[1] / "configs" / "grpo.yaml")["train"]
    assert GROUP == t["num_generations"]
    assert rollout_filter.TEMPERATURE == t["temperature"]
    assert rollout_filter.MAX_TOKENS == t["max_completion_length"]


def test_histogram_counts_every_bucket_including_empty_ones():
    h = histogram([_rollout("a", 0), _rollout("b", 8), _rollout("c", 8)])
    assert h == {0: 1, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 2}


def test_filter_writes_kept_questions_and_a_report(tmp_path, monkeypatch):
    # Stand-in rule so this test checks the plumbing, not the user's keep_prompt.
    monkeypatch.setattr(rollout_filter, "keep_prompt",
                        lambda r: 0 < sum(x == 1.0 for x in r) < GROUP)
    train = [{"id": q, "db_id": "db_" + q, "prompt": [], "db_path": "p", "gold_sql": "s"}
             for q in ("easy", "mixed", "hard")]
    write_jsonl(tmp_path / "train.jsonl", train)
    write_jsonl(tmp_path / "rollouts.jsonl",
                [_rollout("easy", 8), _rollout("mixed", 3), _rollout("hard", 0)])

    report = filter_train(tmp_path / "train.jsonl", tmp_path / "rollouts.jsonl",
                          tmp_path / "out.jsonl", tmp_path / "report.json")
    kept = [json.loads(line) for line in (tmp_path / "out.jsonl").read_text().splitlines()]
    assert [r["id"] for r in kept] == ["mixed"]
    assert kept[0] == train[1]                      # full record kept, unchanged
    assert report["n_questions"] == 3 and report["n_kept"] == 1
    assert report["sample_accuracy"] == pytest.approx(11 / 24, abs=1e-4)
    assert json.loads((tmp_path / "report.json").read_text())["n_kept"] == 1
