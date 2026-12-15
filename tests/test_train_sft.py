"""Spec for the CPU-testable parts of src/sqlr1/train_sft.py (config + data shaping)."""

from pathlib import Path

from sqlr1.train_sft import load_config, merge, to_prompt_completion

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "sft.yaml"


def test_merge_is_recursive_and_does_not_mutate():
    base = {"a": 1, "train": {"lr": 1, "steps": 10}}
    out = merge(base, {"train": {"steps": 20}})
    assert out == {"a": 1, "train": {"lr": 1, "steps": 20}}
    assert base["train"]["steps"] == 10


def test_full_config_has_the_decided_settings():
    cfg = load_config(CONFIG)
    assert cfg["lora"]["r"] == 32 and cfg["lora"]["alpha"] == 64
    assert cfg["train"]["max_length"] >= 4096 + 256  # prompts up to 4096 tokens + the SQL
    assert cfg["limit"] is None


def test_smoke_config_is_small_and_writes_elsewhere():
    full, smoke = load_config(CONFIG), load_config(CONFIG, smoke=True)
    assert smoke["train"]["max_steps"] == 20
    assert smoke["limit"] == 80
    assert smoke["output_dir"] != full["output_dir"]  # never overwrite a real run's checkpoints
    assert smoke["train"]["learning_rate"] == full["train"]["learning_rate"]


def test_to_prompt_completion_keeps_only_the_two_columns():
    rec = {"id": "x", "db_path": "/p", "prompt": [{"role": "user", "content": "q"}],
           "completion": [{"role": "assistant", "content": "```sql\nSELECT 1\n```"}]}
    assert to_prompt_completion([rec]) == [{"prompt": rec["prompt"],
                                            "completion": rec["completion"]}]
