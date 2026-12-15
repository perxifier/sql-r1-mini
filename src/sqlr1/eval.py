"""Evaluate a model on BIRD dev or the train holdout: execution accuracy, overall and by difficulty.

    python -m sqlr1.eval --name base_dev                       # base model on dev
    python -m sqlr1.eval --name sft_holdout --lora /workspace/ckpt/sft/final \
        --data /workspace/data/processed/train_holdout.jsonl   # base + adapter on the holdout

Writes bench/results/eval_<name>.json (metrics + git commit + config; committed) and
/workspace/eval/<name>_preds.jsonl (every completion; for debugging, not committed).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

from sqlr1.data import extract_sql, read_jsonl, write_jsonl
from sqlr1.reward import CORRECT, EXECUTES, score_completion

MAX_MODEL_LEN = 8192  # same as training/serving (CLAUDE.md decision)
MAX_NEW_TOKENS = 768
LORA_RANK = 32
DIFFICULTIES = ("simple", "moderate", "challenging")


def generate(records: list[dict], model: str, lora: str | None = None,
             max_tokens: int = MAX_NEW_TOKENS, gpu_mem: float = 0.85) -> list[str]:
    """One greedy completion per record, from vLLM offline. Imported lazily: CPU CI has no vLLM."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    llm = LLM(
        model=model,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=gpu_mem,
        enable_prefix_caching=True,  # questions on one DB share the long schema prefix
        enable_lora=lora is not None,
        max_lora_rank=LORA_RANK,
        seed=0,
    )
    # KNOW THIS LINE: temperature 0 = greedy decoding, so the same model always gives the
    # same answers and a score difference between two runs comes from the weights, not luck.
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    lora_req = LoRARequest("adapter", 1, lora) if lora else None
    outputs = llm.chat([r["prompt"] for r in records], params, lora_request=lora_req)
    return [o.outputs[0].text for o in outputs]


def score_records(records: list[dict], completions: list[str]) -> list[dict]:
    """Score every completion with the training reward, so eval and RL agree on 'correct'.

    Runs one query at a time on purpose: the SQL timeout is wall-clock, and parallel queries
    would slow each other into false timeouts (the same lesson as filter_train).
    """
    rows = []
    for rec, text in zip(records, completions, strict=True):
        score = score_completion(text, rec["db_path"], rec["gold_sql"])
        rows.append({
            "id": rec["id"],
            "db_id": rec["db_id"],
            "difficulty": rec.get("difficulty", "unknown"),
            "score": score,
            "correct": score == CORRECT,
            "executes": score >= EXECUTES,
            "has_sql": extract_sql(text) is not None,
            "completion": text,
        })
    return rows

def summarize(rows: list[dict]) -> dict:
    """Aggregate per-example rows into the metrics that go in the results JSON.

    Must return:
        {
          "overall": {"n": int, "accuracy": float, "executes": float, "no_sql": float},
          "by_difficulty": {"simple": {"n": int, "accuracy": float}, "moderate": {...},
                            "challenging": {...}},
        }
    accuracy = share of rows with correct=True; executes = share with executes=True;
    no_sql = share with has_sql=False. All shares are in [0, 1].
    """
    overall = {"n": len(rows), "accuracy": None, "executes": None, "no_sql": None}
    by_difficulty = {d: {"n": 0, "accuracy": None} for d in DIFFICULTIES}
    if overall["n"] > 0:
        overall["accuracy"] = share(rows, "correct")
        overall["executes"] = share(rows, "executes")
        overall["no_sql"] = 1 - share(rows, "has_sql")  # share WITHOUT a ```sql block
    for d in DIFFICULTIES:
        bucket = [r for r in rows if r.get("difficulty") == d]
        by_difficulty[d]["n"] = len(bucket)
        if bucket:
            by_difficulty[d]["accuracy"] = share(bucket, "correct")
    return {"overall": overall, "by_difficulty": by_difficulty}

def share(rows: list[dict], key: str) -> float | None:
    """Return the share of rows with row[key] True, or None if no rows."""
    n = len(rows)
    return sum(r[key] for r in rows) / n if n > 0 else None
    
def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD"]).returncode != 0
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--name", required=True, help="run name, e.g. base_dev or sft_holdout")
    ap.add_argument("--model", default="/workspace/models/qwen3-4b")
    ap.add_argument("--lora", default=None, help="LoRA adapter dir; omit for the base model")
    ap.add_argument("--data", default="/workspace/data/processed/dev.jsonl")
    ap.add_argument("--limit", type=int, default=None, help="first N examples (smoke test)")
    ap.add_argument("--max-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--out-dir", default="bench/results")
    ap.add_argument("--preds-dir", default="/workspace/eval")
    args = ap.parse_args()

    records = read_jsonl(args.data, limit=args.limit)
    t0 = time.time()
    completions = generate(records, args.model, args.lora, args.max_tokens, args.gpu_mem)
    t1 = time.time()
    rows = score_records(records, completions)
    t2 = time.time()
    metrics = summarize(rows)

    result = {
        "name": args.name,
        "commit": git_commit(),
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": {
            "model": args.model, "lora": args.lora, "data": args.data, "limit": args.limit,
            "n": len(records), "temperature": 0.0, "max_tokens": args.max_tokens,
            "max_model_len": MAX_MODEL_LEN,
        },
        "metrics": metrics,
        "seconds": {"generate": round(t1 - t0, 1), "score": round(t2 - t1, 1)},
    }
    out = Path(args.out_dir) / f"eval_{args.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    preds = Path(args.preds_dir) / f"{args.name}_preds.jsonl"
    preds.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(preds, rows)
    print(json.dumps(result["metrics"], indent=2))
    print(f"wrote {out} and {preds}")


if __name__ == "__main__":
    main()
