"""Load BIRD, build chat prompts, filter train, split off a holdout.

Run on the pod:  python -m sqlr1.data --bird-dir /workspace/data/bird \
                     --out-dir /workspace/data/processed --tokenizer /workspace/models/qwen3-4b
Writes train.jsonl, train_holdout.jsonl, dev.jsonl and data_report.json.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sqlr1.execute import execute_sql
from sqlr1.schema import schema_text

SYSTEM_PROMPT = (
    "You are an expert data analyst who writes correct SQLite queries. "
    "Use only the tables and columns in the given schema."
)
INSTRUCTION = (
    "Think briefly step by step, then give exactly one SQLite query that answers the "
    "question, in a ```sql code block."
)
HOLDOUT_SIZE = 300
MAX_PROMPT_TOKENS = 4096
GOLD_TIMEOUT_S = 5.0
# Inside a container os.cpu_count() reports the host's cores, not the pod's share. Too many
# threads slow every query down and turn fast gold queries into false timeouts.
FILTER_WORKERS = min(16, os.cpu_count() or 4)

# KNOW THIS LINE: we take the LAST ```sql block, so a model may draft and then revise.
# No block (or an unterminated one, e.g. cut off by max_tokens) means no answer.
_SQL_BLOCK = re.compile(r"```(?:sqlite|sql)\b[ \t]*\n?(.*?)```", re.IGNORECASE | re.DOTALL)


def extract_sql(text: str) -> str | None:
    """Return the SQL inside the last ```sql block, or None if there isn't one."""
    blocks = _SQL_BLOCK.findall(text or "")
    if not blocks:
        return None
    sql = blocks[-1].strip()
    return sql or None


def build_messages(schema: str, question: str, evidence: str) -> list[dict]:
    # Schema first, question last: questions on the same DB then share a long prefix.
    user = f"Database schema:\n{schema}\n\n"
    if evidence and evidence.strip():
        user += f"External knowledge: {evidence.strip()}\n\n"
    user += f"Question: {question.strip()}\n\n{INSTRUCTION}"
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def find_split(bird_dir: Path, split: str) -> tuple[Path, Path]:
    """Locate <split>.json and <split>_databases/ anywhere under bird_dir."""
    matches = sorted(bird_dir.rglob(f"{split}.json"))
    if not matches:
        raise FileNotFoundError(f"no {split}.json under {bird_dir}")
    json_path = matches[0]
    db_root = json_path.parent / f"{split}_databases"
    if not db_root.is_dir():
        raise FileNotFoundError(
            f"{db_root} missing. BIRD ships it as a nested zip: "
            f"cd {json_path.parent} && unzip {split}_databases.zip"
        )
    return json_path, db_root


def load_split(bird_dir: Path, split: str) -> list[dict]:
    json_path, db_root = find_split(bird_dir, split)
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    records = []
    for i, ex in enumerate(raw):
        db_path = db_root / ex["db_id"] / f"{ex['db_id']}.sqlite"
        gold = ex["SQL"].strip()
        rec = {
            "id": f"{split}-{ex.get('question_id', i)}",
            "db_id": ex["db_id"],
            "db_path": str(db_path),
            "question": ex["question"],
            "evidence": ex.get("evidence", ""),
            "gold_sql": gold,
            "difficulty": ex.get("difficulty", "unknown"),
            "prompt": build_messages(schema_text(str(db_path)), ex["question"],
                                     ex.get("evidence", "")),
        }
        if split == "train":  # SFT target: the gold SQL only, same format we ask for
            rec["completion"] = [{"role": "assistant", "content": f"```sql\n{gold}\n```"}]
        records.append(rec)
    return records


def _gold_status(rec: dict) -> str:
    res = execute_sql(rec["db_path"], rec["gold_sql"], timeout_s=GOLD_TIMEOUT_S)
    if res.error == "timeout":
        return "timeout"
    if not res.ok:
        return "error"
    return "empty" if not res.rows else "ok"


def filter_train(records: list[dict], tokenizer=None) -> tuple[list[dict], dict]:
    """Drop examples whose gold SQL fails, times out or returns nothing, and (if a
    tokenizer is given) examples whose prompt exceeds MAX_PROMPT_TOKENS."""
    with ThreadPoolExecutor(max_workers=FILTER_WORKERS) as pool:
        statuses = list(pool.map(_gold_status, records))

    # KNOW THIS LINE: the timeout is wall-clock time, so in the parallel pass a query can time
    # out only because the other workers were busy with the CPU or disk. Re-run those alone
    # before dropping them, so "timeout" means the query itself is slow.
    retry = [i for i, s in enumerate(statuses) if s == "timeout"]
    if retry:
        print(f"re-checking {len(retry)} gold timeouts one at a time", flush=True)
    for i in retry:
        statuses[i] = _gold_status(records[i])

    counts = {"total": len(records)}
    for s in ("error", "timeout", "empty"):
        counts[f"dropped_gold_{s}"] = statuses.count(s)
    counts["kept_after_timeout_retry"] = sum(statuses[i] == "ok" for i in retry)
    kept = [r for r, s in zip(records, statuses, strict=True) if s == "ok"]

    if tokenizer is not None:
        def n_tokens(r):
            text = tokenizer.apply_chat_template(
                r["prompt"], add_generation_prompt=True, tokenize=False
            )
            return len(tokenizer.encode(text, add_special_tokens=False))
        before = len(kept)
        kept = [r for r in kept if n_tokens(r) <= MAX_PROMPT_TOKENS]
        counts["dropped_too_long"] = before - len(kept)
    counts["kept"] = len(kept)
    return kept, counts


def split_holdout(records: list[dict], size: int = HOLDOUT_SIZE, seed: int = 0):
    idx = list(range(len(records)))
    random.Random(seed).shuffle(idx)
    held = set(idx[:size])
    train = [r for i, r in enumerate(records) if i not in held]
    holdout = [r for i, r in enumerate(records) if i in held]
    return train, holdout


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path, limit: int | None = None) -> list[dict]:
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
            if limit is not None and len(out) >= limit:
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bird-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tokenizer", help="HF tokenizer path; enables the prompt-length filter")
    ap.add_argument("--limit", type=int, help="only the first N train examples (smoke test)")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer  # GPU env only; CI never gets here
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)

    train_all = load_split(args.bird_dir, "train")
    if args.limit:
        train_all = train_all[: args.limit]
    kept, report = filter_train(train_all, tokenizer)
    # smoke runs (--limit) hold out 10% so the split still exercises; full runs hold out 300
    holdout_size = max(1, len(kept) // 10) if args.limit else HOLDOUT_SIZE
    train, holdout = split_holdout(kept, size=holdout_size)
    dev = load_split(args.bird_dir, "dev")  # prompts only; dev gold is never executed here

    write_jsonl(args.out_dir / "train.jsonl", train)
    write_jsonl(args.out_dir / "train_holdout.jsonl", holdout)
    write_jsonl(args.out_dir / "dev.jsonl", dev)
    report.update(train=len(train), holdout=len(holdout), dev=len(dev))
    (args.out_dir / "data_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
