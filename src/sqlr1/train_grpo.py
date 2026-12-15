"""GRPO on BIRD train with the execution reward, from the base model with a fresh LoRA adapter.

    python -m sqlr1.train_grpo --config configs/grpo.yaml           # full run (H100)
    python -m sqlr1.train_grpo --config configs/grpo.yaml --smoke   # 20 steps, real batch size

Every save_steps it writes <output_dir>/checkpoint-N (an adapter). Pick the best one on the
holdout with: python -m sqlr1.eval --name grpo_ckN_holdout --lora <output_dir>/checkpoint-N \
    --data /workspace/data/processed/train_holdout.jsonl
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import Executor, ProcessPoolExecutor
from pathlib import Path

from sqlr1.data import read_jsonl
from sqlr1.eval import git_commit
from sqlr1.reward import sql_reward
from sqlr1.train_sft import TRACKIO_PROJECT, merge

# The smoke test keeps the REAL batch shape, so it measures what the full run will cost:
# seconds per step, peak GPU memory, and whether the reward moves at all.
SMOKE = {"limit": 400, "train": {"max_steps": 20, "save_steps": 20, "warmup_steps": 2}}


def _score_one(job: tuple) -> float:
    """Score ONE completion with the hand-written sql_reward (runs in a worker process)."""
    completion, db_path, gold_sql = job
    return sql_reward([completion], [db_path], [gold_sql])[0]


def make_parallel_reward(pool: Executor):
    """Wrap sql_reward so the 64 completions of a step are scored in parallel.

    Sequential scoring left the H100 idle ~75% of each step (SQLite on one CPU core).
    Processes, not threads: execute.py's timeout callback needs the GIL, so threads would
    queue on it. Each worker calls the unchanged sql_reward, so rewards are identical to
    sequential ones as long as no query is pushed past its 5 s timeout by CPU contention:
    keep the worker count well under the pod's vCPUs.
    """
    def sql_reward_parallel(completions, db_path, gold_sql, **kwargs) -> list[float]:
        jobs = list(zip(completions, db_path, gold_sql, strict=True))
        return list(pool.map(_score_one, jobs))

    return sql_reward_parallel


def reward_pool(workers: int) -> ProcessPoolExecutor:
    # "spawn": a fresh interpreter per worker. Forking a process that holds CUDA and vLLM
    # threads can deadlock; the workers only need sqlite3 and this package.
    return ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))


def load_config(path: str | Path, smoke: bool = False) -> dict:
    import yaml

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if smoke:
        cfg = merge(cfg, SMOKE)
        cfg["output_dir"] = cfg["output_dir"].rstrip("/") + "-smoke"
        cfg["run_name"] += "-smoke"
    return cfg


def to_grpo_rows(records: list[dict]) -> list[dict]:
    """Columns GRPOTrainer needs: the prompt, plus what the reward needs per question.

    TRL passes every extra column to the reward function as a keyword argument, so db_path
    and gold_sql arrive in sql_reward(completions, db_path, gold_sql, ...) lined up with each
    completion. The SFT target ("completion") is dropped: RL never sees the gold SQL text.
    """
    return [{"prompt": r["prompt"], "db_path": r["db_path"], "gold_sql": r["gold_sql"]}
            for r in records]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/grpo.yaml")
    ap.add_argument("--smoke", action="store_true", help="20 steps at the real batch size")
    args = ap.parse_args()
    cfg = load_config(args.config, smoke=args.smoke)
    workers = cfg.get("reward_workers", 0)
    pool = reward_pool(workers) if workers > 0 else None
    try:
        train_and_save(cfg, make_parallel_reward(pool) if pool else sql_reward)
    finally:
        if pool:
            pool.shutdown()


def train_and_save(cfg: dict, reward_fn) -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    train = Dataset.from_list(to_grpo_rows(read_jsonl(cfg["train_data"], cfg["limit"])))

    lora = cfg["lora"]
    peft_config = LoraConfig(
        r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"], task_type="CAUSAL_LM",
    )
    grpo_args = GRPOConfig(
        output_dir=cfg["output_dir"],
        run_name=cfg["run_name"],
        report_to="trackio",
        project=TRACKIO_PROJECT,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        save_strategy="steps",
        **cfg["train"],
    )
    # KNOW THIS LINE: the reward is the ONLY training signal. For each question, GRPO samples
    # num_generations answers, scores them with sql_reward (1.0 / 0.1 / 0.0), and pushes up the
    # answers that beat their group's mean: advantage = (r - mean(group)) / std(group).
    trainer = GRPOTrainer(
        model=model, reward_funcs=reward_fn, args=grpo_args, train_dataset=train,
        processing_class=tokenizer, peft_config=peft_config,
    )
    trainer.model.print_trainable_parameters()
    trainer.train()

    final = Path(cfg["output_dir"]) / "final"
    trainer.save_model(str(final))
    tokenizer.save_pretrained(str(final))
    info = {"commit": git_commit(), "config": cfg, "n_train": len(train),
            "final_log": trainer.state.log_history[-1] if trainer.state.log_history else None}
    (final / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"saved adapter to {final}")


if __name__ == "__main__":
    main()
