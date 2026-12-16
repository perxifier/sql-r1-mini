"""Merge a LoRA adapter into the base weights, so a server loads one plain model.

    python -m sqlr1.merge --lora /workspace/ckpt/grpo/checkpoint-250 \
        --out /workspace/models/sql-r1-mini-merged

Serving the merged model needs no LoRA support in the engine and costs nothing extra per token
(the adapter's B @ A product is added into each weight matrix once, here, instead of on every
forward pass). The adapter stays the artifact we publish; the merged copy is for serving.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sqlr1.eval import git_commit


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="/workspace/models/qwen3-4b")
    ap.add_argument("--lora", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16)
    # KNOW THIS LINE: W_merged = W + (alpha / r) * B @ A for every adapted matrix; afterwards
    # the model is an ordinary Qwen3 checkpoint with the same shapes as the base.
    merged = PeftModel.from_pretrained(base, args.lora).merge_and_unload()
    merged.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.base).save_pretrained(args.out)

    info = {"base": args.base, "lora": args.lora, "commit": git_commit()}
    (Path(args.out) / "merge_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"merged {args.lora} into {args.base} -> {args.out}")


if __name__ == "__main__":
    main()
