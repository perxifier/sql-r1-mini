"""Does the GRPO gain survive a 4-bit base? Base vs GRPO adapter on BIRD dev, small-GPU setup.

    python scripts/eval_bird_4bit.py --limit 20       # smoke test
    python scripts/eval_bird_4bit.py                  # 300-question sample

The headline result (62.7% vs 60.6% on BIRD dev) was measured with bf16 weights on an H100.
The 6 GB setup serves the same adapter on a 4-bit GPTQ base, and the Gretel check tied there.
This asks the same question on BIRD itself: if GRPO still beats base here, 4-bit keeps the
gain; if it ties, quantization (not the dataset) explains the Gretel tie.

Questions whose prompt + 1024 answer tokens exceed the server's 4096-token context are left out
(token counts come from the server's /tokenize), so card_games, european_football_2 and most of
california_schools are not in the sample. Dev is evaluation only: nothing here feeds training.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

from openai import OpenAI

from sqlr1.ask import cached_schema, find_databases
from sqlr1.data import build_messages
from sqlr1.reward import CORRECT, score_completion

sys.path.insert(0, str(Path(__file__).parent))
from compare_preds import sign_test  # noqa: E402

DIFFICULTIES = ("simple", "moderate", "challenging")


def prompt_tokens(server: str, model: str, messages: list[dict]) -> int:
    req = urllib.request.Request(
        f"{server}/tokenize", method="POST", headers={"Content-Type": "application/json"},
        data=json.dumps({"model": model, "messages": messages,
                         "add_generation_prompt": True}).encode())
    with urllib.request.urlopen(req) as resp:
        return json.load(resp)["count"]


def generate(client: OpenAI, model: str, messages: list[dict], max_tokens: int) -> str:
    try:
        resp = client.chat.completions.create(model=model, messages=messages, temperature=0.0,
                                              max_tokens=max_tokens)
        return resp.choices[0].message.content or ""
    except Exception as e:  # a failed call counts as wrong; keep going
        return f"<<request failed: {type(e).__name__}: {e}>>"


def accuracy(rows: list[dict], key: str) -> dict:
    out = {"overall": round(sum(r[key] for r in rows) / len(rows), 4)}
    for d in DIFFICULTIES:
        sub = [r for r in rows if r["difficulty"] == d]
        if sub:
            out[d] = {"n": len(sub), "accuracy": round(sum(r[key] for r in sub) / len(sub), 4)}
    return out


def flips(rows: list[dict]) -> dict:
    gained = sum(r["grpo"] and not r["base"] for r in rows)
    lost = sum(r["base"] and not r["grpo"] for r in rows)
    return {"gained": gained, "lost": lost, "p": round(sign_test(gained, lost), 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dev-json", default="data/bird/dev_20240627/dev.json")
    ap.add_argument("--db-dir", default="data/bird/dev_20240627/dev_databases")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="first N of the sample (smoke test)")
    ap.add_argument("--server", default="http://localhost:8000")
    ap.add_argument("--base-model", default="/models/qwen3-4b-instruct-2507-gptq-int4")
    ap.add_argument("--grpo-model", default="sql-r1-mini")
    ap.add_argument("--context", type=int, default=4096, help="server max-model-len")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--setup", default="4-bit GPTQ base (vllm/Qwen3-4B-Instruct-2507-GPTQ-Int4) "
                                       "+ LoRA, vLLM 0.35, RTX 2060 6 GB")
    ap.add_argument("--out", default="bench/results/eval_bird_4bit_dev.json")
    ap.add_argument("--preds", default="data/bird/preds_4bit.jsonl")
    args = ap.parse_args()

    dbs = find_databases(args.db_dir)
    dev = json.load(open(args.dev_json, encoding="utf-8"))
    for q in dev:
        q["messages"] = build_messages(cached_schema(dbs[q["db_id"]]), q["question"], q["evidence"])
    with ThreadPoolExecutor(8) as pool:
        counts = list(pool.map(lambda q: prompt_tokens(args.server, args.grpo_model,
                                                       q["messages"]), dev))
    fits = [q for q, n in zip(dev, counts, strict=True) if n + args.max_tokens <= args.context]
    excluded = Counter(q["db_id"] for q, n in zip(dev, counts, strict=True)
                       if n + args.max_tokens > args.context)
    sample = random.Random(args.seed).sample(fits, min(args.n, len(fits)))[: args.limit]
    print(f"{len(fits)}/{len(dev)} dev questions fit; excluded by DB: {dict(excluded)}")
    print(f"scoring {len(sample)}: {dict(Counter(q['difficulty'] for q in sample))}", flush=True)

    client = OpenAI(base_url=f"{args.server}/v1", api_key="none")
    for key, model in (("base", args.base_model), ("grpo", args.grpo_model)):
        with ThreadPoolExecutor(args.workers) as pool:
            texts = list(pool.map(
                lambda q, m=model: generate(client, m, q["messages"], args.max_tokens), sample))
        for q, text in zip(sample, texts, strict=True):
            q[key] = score_completion(text, str(dbs[q["db_id"]]), q["SQL"]) == CORRECT
            q[f"{key}_text"] = text
        print(f"{key}: {sum(q[key] for q in sample)}/{len(sample)} correct", flush=True)

    result = {
        "name": "bird_dev_4bit",
        "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                 text=True).stdout.strip(),
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": {k: v for k, v in vars(args).items() if k not in ("out", "preds")}
        | {"fitting_questions": len(fits), "excluded_by_db": dict(excluded)},
        "n": len(sample),
        "base": accuracy(sample, "base"),
        "grpo": accuracy(sample, "grpo"),
        "flips": flips(sample),
        "flips_by_difficulty": {d: flips([q for q in sample if q["difficulty"] == d])
                                for d in DIFFICULTIES},
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with Path(args.preds).open("w", encoding="utf-8") as f:
        for q in sample:
            keep = ("question_id", "db_id", "difficulty", "base", "grpo", "base_text", "grpo_text")
            f.write(json.dumps({k: q[k] for k in keep}) + "\n")
    print(json.dumps({k: result[k] for k in ("n", "base", "grpo", "flips")}, indent=1))
    print(f"wrote {args.out} and {args.preds}")


if __name__ == "__main__":
    main()
