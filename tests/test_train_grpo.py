"""Spec for the CPU-testable parts of src/sqlr1/train_grpo.py (config + data shaping)."""

from pathlib import Path

from sqlr1.reward import sql_reward
from sqlr1.train_grpo import load_config, make_parallel_reward, reward_pool, to_grpo_rows

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "grpo.yaml"


def _answer(text: str) -> list[dict]:
    return [{"role": "assistant", "content": text}]


def test_parallel_reward_equals_sequential_reward(db_path):
    gold = "SELECT name FROM schools WHERE city = 'Fresno'"
    completions = [
        _answer("```sql\nSELECT name FROM schools WHERE city = 'Fresno'\n```"),  # right
        _answer("```sql\nSELECT name FROM schools\n```"),                          # runs, wrong
        _answer("```sql\nSELEC nonsense\n```"),                                    # error
        _answer("no sql block here"),                                              # no sql
    ]
    n = len(completions)
    sequential = sql_reward(completions, [db_path] * n, [gold] * n)
    with reward_pool(2) as pool:
        parallel = make_parallel_reward(pool)(completions, [db_path] * n, [gold] * n)
    assert parallel == sequential          # same order, same values
    assert sequential == [1.0, 0.1, 0.0, 0.0]


def test_config_uses_a_bounded_reward_pool():
    workers = load_config(CONFIG)["reward_workers"]
    assert 0 < workers <= 24               # H100 pod has 34 vCPUs: leave headroom for vLLM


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
