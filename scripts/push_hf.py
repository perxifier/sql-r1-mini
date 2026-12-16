"""Upload the chosen LoRA adapter to the Hugging Face Hub with its model card.

    python scripts/push_hf.py --ckpt /workspace/ckpt/grpo/checkpoint-250 \
        --repo Lelouch404/sql-r1-mini-qwen3-4b

Copies only what inference needs (adapter weights + config, tokenizer, chat template) into a
staging folder, points adapter_config.json at the Hub base model instead of the pod's local
path, adds docs/model_card.md as README.md, and uploads. Optimizer and RNG state stay behind.
Uses the token from the HF login on the pod.
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

KEEP = ["adapter_model.safetensors", "adapter_config.json", "tokenizer.json",
        "tokenizer_config.json", "chat_template.jinja"]
BASE_ON_HUB = "Qwen/Qwen3-4B-Instruct-2507"
REPO_ROOT = Path(__file__).resolve().parents[1]


def stage(ckpt: Path, out: Path) -> None:
    for name in KEEP:
        shutil.copy2(ckpt / name, out / name)
    cfg_path = out / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["base_model_name_or_path"] = BASE_ON_HUB  # the pod path would not resolve elsewhere
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(REPO_ROOT / "docs" / "model_card.md", out / "README.md")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--repo", required=True)
    args = ap.parse_args()

    from huggingface_hub import HfApi

    api = HfApi()
    with tempfile.TemporaryDirectory() as tmp:
        stage(Path(args.ckpt), Path(tmp))
        print("uploading:", sorted(p.name for p in Path(tmp).iterdir()))
        api.create_repo(args.repo, repo_type="model", private=False, exist_ok=True)
        commit = api.upload_folder(folder_path=tmp, repo_id=args.repo, repo_type="model",
                                   commit_message=f"GRPO adapter from {Path(args.ckpt).name}")
    print(f"pushed to https://huggingface.co/{args.repo} ({commit.oid[:8]})")


if __name__ == "__main__":
    main()
