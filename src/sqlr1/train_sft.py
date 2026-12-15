"""LoRA SFT of Qwen3-4B-Instruct on BIRD train: prompt -> ```sql gold```, loss on the answer only.

    python -m sqlr1.train_sft --config configs/sft.yaml           # full run (H100)
    python -m sqlr1.train_sft --config configs/sft.yaml --smoke   # 20 steps, 80 examples (L4 ok)

Saves the adapter to <output_dir>/final (adapter weights + tokenizer + run_info.json).
Trackio logs: /workspace/.cache/huggingface/trackio (view: trackio show --project sql-r1-mini)
Score it with: python -m sqlr1.eval --name sft_holdout --lora <output_dir>/final \
    --data /workspace/data/processed/train_holdout.jsonl
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from sqlr1.data import read_jsonl
from sqlr1.eval import git_commit

TRACKIO_PROJECT = "sql-r1-mini"

# Small enough to finish in minutes on a 24 GB L4: batch 1 keeps the 4.6k-token activations
# and the 151k-vocab logits in memory.
SMOKE = {
    "limit": 80,
    "eval_limit": 16,
    "train": {"max_steps": 20, "per_device_train_batch_size": 1,
              "gradient_accumulation_steps": 1, "logging_steps": 5, "eval_steps": 10,
              "save_steps": 20, "warmup_steps": 2},
}


def merge(base: dict, override: dict) -> dict:
    """Return base updated with override, recursing into nested dicts."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path, smoke: bool = False) -> dict:
    import yaml

    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if smoke:
        cfg = merge(cfg, SMOKE)
        cfg["output_dir"] = cfg["output_dir"].rstrip("/") + "-smoke"
        cfg["run_name"] += "-smoke"
    return cfg


def to_prompt_completion(records: list[dict]) -> list[dict]:
    """Keep only the two columns TRL's prompt-completion format needs.

    Both are chat messages: prompt = [system, user], completion = [assistant: ```sql gold```].
    """
    return [{"prompt": r["prompt"], "completion": r["completion"]} for r in records]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/sft.yaml")
    ap.add_argument("--smoke", action="store_true", help="20 steps on 80 examples")
    args = ap.parse_args()
    cfg = load_config(args.config, smoke=args.smoke)

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model"], dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    train = Dataset.from_list(to_prompt_completion(read_jsonl(cfg["train_data"], cfg["limit"])))
    held = Dataset.from_list(to_prompt_completion(read_jsonl(cfg["eval_data"], cfg["eval_limit"])))

    lora = cfg["lora"]
    peft_config = LoraConfig(
        r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules=lora["target_modules"], task_type="CAUSAL_LM",
    )
    sft_args = SFTConfig(
        output_dir=cfg["output_dir"],
        run_name=cfg["run_name"],
        report_to="trackio",
        project=TRACKIO_PROJECT,
        bf16=True,
        # Recompute activations in the backward pass instead of storing them: ~30% slower,
        # but a 4.6k-token batch would not fit otherwise. Non-reentrant is the mode PEFT needs.
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # KNOW THIS LINE: loss only on the completion (the ```sql answer). The ~3k-token schema
        # prompt is context; training on it would spend the gradient on predicting DDL.
        completion_only_loss=True,
        eval_strategy="steps",
        save_strategy="steps",
        save_total_limit=3,
        **cfg["train"],
    )
    trainer = SFTTrainer(
        model=model, args=sft_args, train_dataset=train, eval_dataset=held,
        processing_class=tokenizer, peft_config=peft_config,
    )
    trainer.model.print_trainable_parameters()
    trainer.train()

    final = Path(cfg["output_dir"]) / "final"
    trainer.save_model(str(final))  # PeftModel: only the adapter (66M fp32 params, ~265 MB)
    tokenizer.save_pretrained(str(final))
    info = {
        "commit": git_commit(),
        "config": cfg,
        "n_train": len(train),
        "n_eval": len(held),
        "final_log": trainer.state.log_history[-1] if trainer.state.log_history else None,
    }
    (final / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(f"saved adapter to {final}")


if __name__ == "__main__":
    main()
