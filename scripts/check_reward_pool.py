"""Check that the GRPO reward pool matches sequential scoring, and how much faster it is.

Re-scores saved eval completions (e.g. the base model's 300 holdout answers, real train-DB SQL)
twice: one at a time, then through reward_pool(workers). Any mismatch means CPU contention pushed
a query past the 5 s timeout, so the worker count is too high for this machine.

    python scripts/check_reward_pool.py --preds /workspace/eval/base_holdout_preds.jsonl \
        --data /workspace/data/processed/train_holdout.jsonl --workers 16
"""

import argparse
import json
import time

from sqlr1.reward import sql_reward
from sqlr1.train_grpo import make_parallel_reward, reward_pool


def read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    by_id = {r["id"]: r for r in read_jsonl(args.data)}
    preds = read_jsonl(args.preds)
    completions = [p["completion"] for p in preds]
    db_paths = [by_id[p["id"]]["db_path"] for p in preds]
    golds = [by_id[p["id"]]["gold_sql"] for p in preds]

    t0 = time.perf_counter()
    seq = sql_reward(completions, db_paths, golds)
    t_seq = time.perf_counter() - t0

    with reward_pool(args.workers) as pool:
        reward = make_parallel_reward(pool)
        reward(completions[:args.workers], db_paths[:args.workers], golds[:args.workers])  # warm up
        t0 = time.perf_counter()
        par = reward(completions, db_paths, golds)
        t_par = time.perf_counter() - t0

    diffs = [(p["id"], s, q) for p, s, q in zip(preds, seq, par, strict=True) if s != q]
    print(json.dumps({
        "n": len(preds), "workers": args.workers,
        "seconds_sequential": round(t_seq, 1), "seconds_pool": round(t_par, 1),
        "speedup": round(t_seq / t_par, 1), "mean_reward": round(sum(seq) / len(seq), 4),
        "mismatches": len(diffs), "mismatch_examples": diffs[:10],
    }, indent=2))


if __name__ == "__main__":
    main()
