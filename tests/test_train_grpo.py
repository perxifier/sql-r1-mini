"""Spec for the CPU-testable parts of src/sqlr1/train_grpo.py (config + data shaping)."""

from pathlib import Path

from sqlr1.train_grpo import load_config, to_grpo_rows

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "grpo.yaml"


def test_config_has_the_decided_settings():
    cfg = load_config(CONFIG)
    t = cfg["train"]
    assert t["beta"] == 0.001                  # TRL's default is 0.0 (no KL)
    assert t["use_vllm"] is True and t["vllm_mode"] == "colocate"
    # TRL requires the completions per optimizer step to split into whole groups.
    per_step = t["per_device_train_batch_size"] * t["gradient_accumulation_steps"]
    assert per_step % t["num_generations"] == 0
    assert t["vllm_max_model_length"] >= 4096 + t["max_completion_length"]


def test_smoke_keeps_the_real_batch_shape_and_writes_elsewhere():
    full, smoke = load_config(CONFIG), load_config(CONFIG, smoke=True)
    for key in ("num_generations", "per_device_train_batch_size",
                "gradient_accumulation_steps", "max_completion_length"):
        assert smoke["train"][key] == full["train"][key]
    assert smoke["train"]["max_steps"] == 20
    assert smoke["output_dir"] != full["output_dir"]


def test_rows_carry_reward_inputs_but_not_the_gold_answer_text():
    rec = {"id": "x", "prompt": [{"role": "user", "content": "q"}], "db_path": "/p.sqlite",
           "gold_sql": "SELECT 1",
           "completion": [{"role": "assistant", "content": "```sql\nSELECT 1\n```"}]}
    (row,) = to_grpo_rows([rec])
    assert set(row) == {"prompt", "db_path", "gold_sql"}
