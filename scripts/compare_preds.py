"""Compare models question by question against a baseline, with an exact sign test.

    python scripts/compare_preds.py /workspace/eval/base_holdout_preds.jsonl \
        /workspace/eval/grpo_ck50_holdout_preds.jsonl /workspace/eval/grpo_ck100_holdout_preds.jsonl

For each model: accuracy, execution rate, how many questions flipped wrong->right ("gained")
and right->wrong ("lost") vs the baseline, and the two-sided sign-test p-value on those flips.
Paired flips are far more sensitive than comparing two accuracies: questions both models get
right (or both wrong) carry no information about which model is better.
"""

import argparse
import json
from math import comb
from pathlib import Path


def read_preds(path: str) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in map(json.loads, f) if r}


def sign_test(gained: int, lost: int) -> float:
    """Two-sided exact binomial test that gained and lost are equally likely (p = 0.5)."""
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def compare(base: dict[str, dict], other: dict[str, dict]) -> dict:
    ids = sorted(base.keys() & other.keys())
    gained = sum(not base[i]["correct"] and other[i]["correct"] for i in ids)
    lost = sum(base[i]["correct"] and not other[i]["correct"] for i in ids)
    return {
        "n": len(ids),
        "accuracy": sum(other[i]["correct"] for i in ids) / len(ids),
        "executes": sum(other[i]["executes"] for i in ids) / len(ids),
        "gained": gained,
        "lost": lost,
        "sign_test_p": round(sign_test(gained, lost), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("baseline")
    ap.add_argument("others", nargs="+")
    args = ap.parse_args()

    base = read_preds(args.baseline)
    n = len(base)
    print(f"{'model':32s} {'acc':>6s} {'exec':>6s} {'gained':>7s} {'lost':>5s} {'p':>7s}")
    print(f"{Path(args.baseline).stem:32s} {sum(r['correct'] for r in base.values()) / n:6.1%} "
          f"{sum(r['executes'] for r in base.values()) / n:6.1%}")
    for path in args.others:
        c = compare(base, read_preds(path))
        print(f"{Path(path).stem:32s} {c['accuracy']:6.1%} {c['executes']:6.1%} "
              f"{c['gained']:7d} {c['lost']:5d} {c['sign_test_p']:7.4f}")


if __name__ == "__main__":
    main()
