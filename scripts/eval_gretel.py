"""Out-of-distribution check: base vs GRPO adapter on gretelai/synthetic_text_to_sql (test split).

    python scripts/eval_gretel.py --limit 20                  # smoke test
    python scripts/eval_gretel.py                             # 400-question sample

Each Gretel row carries its own tiny database (CREATE TABLE + INSERT statements in
`sql_context`), so it can be scored by execution exactly like BIRD: score_completion from
reward.py, set equality of rows. Rows that are not SELECT-style, whose context or gold SQL
fails in SQLite (Gretel is MySQL-flavoured), or whose gold result is empty/all-NULL are dropped.

Both models are asked through one running vLLM server (the compose stack): the base model by
its served name, the GRPO model as the `sql-r1-mini` LoRA. Same weights, same settings; the
only difference is the adapter. On the 6 GB setup the base is 4-bit GPTQ: the JSON says so.

Needs: pip install -e ".[serve,ood]"; data/gretel/test.parquet from
https://huggingface.co/datasets/gretelai/synthetic_text_to_sql
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq
from openai import OpenAI

from sqlr1.data import build_messages
from sqlr1.reward import CORRECT, score_completion
from sqlr1.schema import schema_text

sys.path.insert(0, str(Path(__file__).parent))
from compare_preds import sign_test  # noqa: E402

READ_TASKS = ("analytics and reporting", "data retrieval")
FLOOR = 25  # minimum rows per sql_complexity group in the sample


def usable(row: dict) -> bool:
    """True if the row builds in SQLite and its gold SQL returns at least one non-NULL value."""
    if row["sql_task_type"] not in READ_TASKS:
        return False
    db = sqlite3.connect(":memory:")
    try:
        db.executescript(row["sql_context"])
        rows = db.execute(row["sql"]).fetchall()
    except sqlite3.Error:
        return False
    finally:
        db.close()
    return any(v is not None for r in rows for v in r)


def stratified_sample(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Pick n rows, stratified by row["sql_complexity"], reproducibly (fixed seed).

    Hybrid allocation: every group gets at least FLOOR rows (or all it has), the rest of n is
    split in proportion to group size. Overall accuracy stays close to Gretel's mix, and rare
    groups (26 set operations, 55 multiple joins) still get enough rows to read on their own.
    """
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = {}
    for r in sorted(rows, key=lambda r: r["id"]):  # fixed order: independent of file order
        groups.setdefault(r["sql_complexity"], []).append(r)
    quota = {g: min(FLOOR, len(rs)) for g, rs in groups.items()}
    left, total = n - sum(quota.values()), len(rows)
    for g, rs in groups.items():  # proportional share of what is left, capped by availability
        quota[g] = min(len(rs), quota[g] + round(left * len(rs) / total))
    picked = [r for g, rs in groups.items() for r in rng.sample(rs, quota[g])]
    rng.shuffle(picked)  # so --limit 20 sees a mix of groups
    return picked


def build_db(row: dict, out_dir: Path) -> Path:
    """Write the row's context to <out_dir>/<id>.sqlite (rebuilt each run, so always fresh)."""
    path = out_dir / f"{row['id']}.sqlite"
    path.unlink(missing_ok=True)
    db = sqlite3.connect(path)
    db.executescript(row["sql_context"])
    db.commit()
    db.close()
    return path


def ask(client: OpenAI, model: str, row: dict, max_tokens: int) -> str:
    messages = build_messages(schema_text(row["db_path"]), row["sql_prompt"], "")
    try:
        resp = client.chat.completions.create(model=model, messages=messages, temperature=0.0,
                                              max_tokens=max_tokens)
        return resp.choices[0].message.content or ""
    except Exception as e:  # count a failed call as a wrong answer, but keep going
        return f"<<request failed: {type(e).__name__}: {e}>>"


def accuracy(rows: list[dict], key: str) -> dict:
    out = {"overall": round(sum(r[key] for r in rows) / len(rows), 4)}
    for cx in sorted({r["sql_complexity"] for r in rows}):
        sub = [r for r in rows if r["sql_complexity"] == cx]
        out[cx] = {"n": len(sub), "accuracy": round(sum(r[key] for r in sub) / len(sub), 4)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default="data/gretel/test.parquet")
    ap.add_argument("--db-dir", default="data/gretel/dbs")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--limit", type=int, default=None, help="first N of the sample (smoke test)")
    ap.add_argument("--url", default="http://localhost:8000/v1")
    ap.add_argument("--base-model", default="/models/qwen3-4b-instruct-2507-gptq-int4")
    ap.add_argument("--grpo-model", default="sql-r1-mini")
    ap.add_argument("--setup", default="4-bit GPTQ base (vllm/Qwen3-4B-Instruct-2507-GPTQ-Int4) "
                                       "+ LoRA, vLLM 0.35, RTX 2060 6 GB")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="bench/results/eval_gretel_ood.json")
    args = ap.parse_args()

    rows = [r for r in pq.read_table(args.data).to_pylist() if usable(r)]
    sample = stratified_sample(rows, args.n)[: args.limit]
    out_dir = Path(args.db_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in sample:
        r["db_path"] = str(build_db(r, out_dir))
    print(f"{len(rows)} usable rows, scoring {len(sample)}: "
          f"{dict(Counter(r['sql_complexity'] for r in sample))}", flush=True)

    client = OpenAI(base_url=args.url, api_key="none")
    for key, model in (("base", args.base_model), ("grpo", args.grpo_model)):
        with ThreadPoolExecutor(args.workers) as pool:
            texts = list(pool.map(lambda r, m=model: ask(client, m, r, args.max_tokens), sample))
        for r, text in zip(sample, texts, strict=True):
            r[key] = score_completion(text, r["db_path"], r["sql"]) == CORRECT
            r[f"{key}_text"] = text
        print(f"{key}: {sum(r[key] for r in sample)}/{len(sample)} correct", flush=True)

    gained = sum(r["grpo"] and not r["base"] for r in sample)
    lost = sum(r["base"] and not r["grpo"] for r in sample)
    result = {
        "name": "gretel_ood",
        "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                 text=True).stdout.strip(),
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": {k: v for k, v in vars(args).items() if k != "out"} | {"usable_rows": len(rows),
                   "sampling": f"stratified by sql_complexity: floor {FLOOR} per group, rest "
                               "proportional to group size (not a plain proportional sample)"},
        "n": len(sample),
        "base": accuracy(sample, "base"),
        "grpo": accuracy(sample, "grpo"),
        "flips": {"gained": gained, "lost": lost, "p": round(sign_test(gained, lost), 4)},
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    preds = Path(args.db_dir).parent / "preds.jsonl"
    with preds.open("w", encoding="utf-8") as f:
        for r in sample:
            keep = ("id", "sql_complexity", "sql_prompt", "sql", "base", "grpo",
                    "base_text", "grpo_text")
            f.write(json.dumps({k: r[k] for k in keep}) + "\n")
    print(json.dumps({k: result[k] for k in ("n", "base", "grpo", "flips")}, indent=1))
    print(f"wrote {args.out} and {preds}")


if __name__ == "__main__":
    main()
