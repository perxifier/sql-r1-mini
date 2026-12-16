"""Load-test an OpenAI-compatible server (vLLM or SGLang) with BIRD dev prompts.

    python bench/serve_bench.py --engine vllm --url http://localhost:8000 \
        --concurrency 1 8 32 64 --n 256

For each concurrency level it sends the same --n prompts with at most that many in flight and
records: time to first token (TTFT), time per output token after the first (TPOT), end-to-end
latency, requests/s and output tokens/s. Greedy decoding and max_tokens 1024, as in eval, and
the answers are scored with the reward so both engines are checked for quality, not just speed.
Writes bench/results/serve_<engine>.json. Dev is used only as a source of realistic prompts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

from sqlr1.data import read_jsonl
from sqlr1.eval import git_commit
from sqlr1.reward import CORRECT, score_completion

MAX_TOKENS = 1024


def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile (p in 0-100); None for an empty list."""
    if not values:
        return None
    ordered = sorted(values)
    k = max(0, min(len(ordered) - 1, math.ceil(p / 100 * len(ordered)) - 1))
    return ordered[k]


def summarize_level(results: list[dict], wall: float) -> dict:
    ok = [r for r in results if r["error"] is None]
    ttft = [r["ttft"] for r in ok if r["ttft"] is not None]
    latency = [r["latency"] for r in ok]
    tpot = [(r["latency"] - r["ttft"]) / (r["tokens"] - 1)
            for r in ok if r["ttft"] is not None and r["tokens"] > 1]
    tokens = sum(r["tokens"] for r in ok)

    def ms(x: float | None) -> float | None:
        return None if x is None else round(1000 * x, 1)

    return {
        "n": len(results), "errors": len(results) - len(ok), "wall_s": round(wall, 2),
        "requests_per_s": round(len(ok) / wall, 2), "output_tokens_per_s": round(tokens / wall, 1),
        "mean_output_tokens": round(tokens / len(ok), 1) if ok else None,
        "ttft_ms": {"p50": ms(percentile(ttft, 50)), "p95": ms(percentile(ttft, 95))},
        "tpot_ms": {"p50": ms(percentile(tpot, 50)), "p95": ms(percentile(tpot, 95))},
        "latency_ms": {"p50": ms(percentile(latency, 50)), "p95": ms(percentile(latency, 95)),
                       "mean": ms(statistics.fmean(latency)) if latency else None},
    }


async def one_request(client, model: str, messages: list[dict]) -> dict:
    t0 = time.perf_counter()
    ttft, text, tokens = None, [], None
    try:
        stream = await client.chat.completions.create(
            model=model, messages=messages, temperature=0.0, max_tokens=MAX_TOKENS,
            stream=True, stream_options={"include_usage": True})
        async for chunk in stream:
            if chunk.usage is not None:
                tokens = chunk.usage.completion_tokens
            if chunk.choices and chunk.choices[0].delta.content:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                text.append(chunk.choices[0].delta.content)
    except Exception as e:  # a failed request is counted, not fatal
        return {"error": repr(e), "latency": time.perf_counter() - t0, "ttft": ttft,
                "tokens": 0, "text": ""}
    return {"error": None, "latency": time.perf_counter() - t0, "ttft": ttft,
            "tokens": tokens if tokens is not None else len(text), "text": "".join(text)}


async def run_level(client, model: str, prompts: list[list[dict]], concurrency: int):
    # KNOW THIS LINE: the semaphore caps requests in flight. Low concurrency measures latency
    # (one user); high concurrency measures throughput (the batch the engine can keep busy).
    gate = asyncio.Semaphore(concurrency)

    async def guarded(messages):
        async with gate:
            return await one_request(client, model, messages)

    t0 = time.perf_counter()
    results = await asyncio.gather(*(guarded(m) for m in prompts))
    return results, time.perf_counter() - t0


async def main_async(args) -> dict:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=f"{args.url}/v1", api_key="none", timeout=600)
    model = (await client.models.list()).data[0].id
    records = read_jsonl(args.data, limit=args.n)
    prompts = [r["prompt"] for r in records]

    await run_level(client, model, prompts[:8], 8)  # warm-up: compile paths, fill caches
    levels, quality = {}, None
    for c in args.concurrency:
        results, wall = await run_level(client, model, prompts, c)
        levels[str(c)] = summarize_level(results, wall)
        print(f"{args.engine} c={c}: {json.dumps(levels[str(c)])}", flush=True)
        if c == max(args.concurrency):  # score the answers once, from the busiest level
            scores = [score_completion(r["text"], rec["db_path"], rec["gold_sql"])
                      for r, rec in zip(results, records, strict=True)]
            quality = {"n": len(scores),
                       "accuracy": round(sum(s == CORRECT for s in scores) / len(scores), 4)}
    return {"model": model, "levels": levels, "quality_at_max_concurrency": quality}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", required=True, help="label for the results file: vllm or sglang")
    ap.add_argument("--url", required=True)
    ap.add_argument("--data", default="/workspace/data/processed/dev.jsonl")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32, 64])
    ap.add_argument("--out-dir", default="bench/results")
    ap.add_argument("--engine-version", default=None)
    args = ap.parse_args()

    result = asyncio.run(main_async(args))
    result = {"engine": args.engine, "engine_version": args.engine_version,
              "commit": git_commit(), "time": datetime.now(UTC).isoformat(timespec="seconds"),
              "config": {"n": args.n, "concurrency": args.concurrency, "max_tokens": MAX_TOKENS,
                         "temperature": 0.0, "data": args.data}, **result}
    out = Path(args.out_dir) / f"serve_{args.engine}.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
