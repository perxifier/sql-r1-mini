"""Drop GRPO prompts that teach nothing: ones the base model always or never solves.

GRPO's advantage is (r - mean(group)) / std(group). If all 8 answers to a question get the
same reward, every advantage is 0 and that question adds no gradient: in the first smoke run
63-88% of groups were like that. So, before training, sample 8 answers per train question
with the SAME settings GRPO uses, score them, and keep only questions with mixed results.

    python -m sqlr1.rollout_filter rollout     # GPU, ~40 min: writes rollouts_base.jsonl
    python -m sqlr1.rollout_filter filter      # CPU, seconds: writes train_grpo.jsonl + report

Uses only BIRD train (never dev). The holdout is untouched: it is not in train.jsonl.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from sqlr1.data import read_jsonl, write_jsonl
from sqlr1.eval import MAX_MODEL_LEN, git_commit
from sqlr1.reward import CORRECT
from sqlr1.train_grpo import _score_one, reward_pool

PROCESSED = Path("/workspace/data/processed")
GROUP = 8              # = num_generations in configs/grpo.yaml
TEMPERATURE = 1.0      # = temperature in configs/grpo.yaml
MAX_TOKENS = 1024      # = max_completion_length in configs/grpo.yaml


def keep_prompt(rewards: list[float]) -> bool:
    """Decide whether one train question goes into the GRPO set, from its 8 sampled rewards.

    rewards: the base model's 8 rewards for this question, each 1.0 (right rows),
    0.1 (runs but wrong) or 0.0 (no SQL / error / timeout).
    Return True to keep the question for GRPO training.
    """
    # TODO(user): the keep/drop rule. See the questions in the chat message.
    raise NotImplementedError


def rollout(train_path: Path, out_path: Path, model: str, workers: int,
            limit: int | None, gpu_mem: float) -> None:
    from vllm import LLM, SamplingParams

    records = read_jsonl(train_path, limit=limit)
    llm = LLM(model=model, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=gpu_mem,
              enable_prefix_caching=True, seed=0)
    # KNOW THIS LINE: n=GROUP samples per question at the training temperature, so the
    # filter sees the same spread of answers GRPO would see, not the greedy answer.
    params = SamplingParams(n=GROUP, temperature=TEMPERATURE, max_tokens=MAX_TOKENS, seed=0)
    t0 = time.time()
    outputs = llm.chat([r["prompt"] for r in records], params)
    t1 = time.time()

    jobs = [(o.text, r["db_path"], r["gold_sql"])
            for r, out in zip(records, outputs, strict=True) for o in out.outputs]
    with reward_pool(workers) as pool:
        # chunksize=GROUP sends one question's 8 answers to the same worker, so its gold
        # query runs once there and the other 7 hit that worker's gold cache.
        flat = list(pool.map(_score_one, jobs, chunksize=GROUP))
    t2 = time.time()

    rows = []
    for i, (r, out) in enumerate(zip(records, outputs, strict=True)):
        rewards = flat[i * GROUP:(i + 1) * GROUP]
        rows.append({"id": r["id"], "db_id": r["db_id"], "rewards": rewards,
                     "n_correct": sum(x == CORRECT for x in rewards),
                     "n_truncated": sum(o.finish_reason == "length" for o in out.outputs)})
    write_jsonl(out_path, rows)
    print(f"{len(rows)} questions x {GROUP}: generate {t1 - t0:.0f} s, score {t2 - t1:.0f} s")
    print(f"wrote {out_path}")


def histogram(rollouts: list[dict]) -> dict[int, int]:
    """How many questions had 0, 1, ..., GROUP correct answers out of GROUP."""
    counts = Counter(r["n_correct"] for r in rollouts)
    return {k: counts.get(k, 0) for k in range(GROUP + 1)}


def filter_train(train_path: Path, rollouts_path: Path, out_path: Path,
                 report_path: Path) -> dict:
    rollouts = {r["id"]: r for r in read_jsonl(rollouts_path)}
    train = [r for r in read_jsonl(train_path) if r["id"] in rollouts]
    kept = [r for r in train if keep_prompt(rollouts[r["id"]]["rewards"])]
    write_jsonl(out_path, kept)

    rows = list(rollouts.values())
    total = sum(len(r["rewards"]) for r in rows)
    report = {
        "commit": git_commit(),
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": {"group": GROUP, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
                   "train": str(train_path), "rollouts": str(rollouts_path)},
        "n_questions": len(train),
        "n_kept": len(kept),
        "kept_share": round(len(kept) / len(train), 4) if train else None,
        "sample_accuracy": round(sum(r["n_correct"] for r in rows) / total, 4) if total else None,
        "truncated_share": round(sum(r["n_truncated"] for r in rows) / total, 4) if total else None,
        "n_correct_histogram": histogram(rows),
        "kept_db_count": len({r["db_id"] for r in kept}),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["rollout", "filter"])
    ap.add_argument("--train", default=str(PROCESSED / "train.jsonl"))
    ap.add_argument("--rollouts", default=str(PROCESSED / "rollouts_base.jsonl"))
    ap.add_argument("--out", default=str(PROCESSED / "train_grpo.jsonl"))
    ap.add_argument("--report", default="bench/results/grpo_filter.json")
    ap.add_argument("--model", default="/workspace/models/qwen3-4b")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="first N questions (smoke test)")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    args = ap.parse_args()

    if args.stage == "rollout":
        rollout(Path(args.train), Path(args.rollouts), args.model, args.workers,
                args.limit, args.gpu_mem)
    else:
        report = filter_train(Path(args.train), Path(args.rollouts), Path(args.out),
                              Path(args.report))
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
