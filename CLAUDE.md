# CLAUDE.md

## Project
Text-to-SQL with RL. Post-train Qwen3-4B-Instruct-2507 with LoRA SFT, then GRPO
with an execution-based reward on BIRD. Serve with vLLM, benchmark vs SGLang,
expose as an MCP tool. Deadline: Mon Dec 7. Scope is fixed; propose cuts, not additions.

## Environment
- GPU pod: 1x H100 80GB. Persistent files live under /workspace only.
- Training/vLLM env: source /workspace/.venv-train/bin/activate
- SGLang env: source /workspace/.venv-sglang/bin/activate (never mix the two)
- Model: /workspace/models/qwen3-4b   Data: /workspace/data/bird/
- Processed data: /workspace/data/processed/ (train.jsonl, train_holdout.jsonl, dev.jsonl)
- Outputs: /workspace/ckpt/<run>/   Logs: /workspace/logs/   Results: bench/results/
- Hugging Face namespace: Lelouch404 (adapter repo: Lelouch404/sql-r1-mini-qwen3-4b).
  GitHub is perxifier/sql-r1-mini.

## Decisions already made (don't relitigate)
- A 300-example holdout is split from BIRD *train* in data.py (seed 0) and never trained on.
  Use it for every selection decision: base-vs-SFT GRPO init, best GRPO checkpoint.
- Result match = set equality of rows (same as BIRD's official eval).
- SFT target = only the gold SQL in a ```sql block (no reasoning text).
- GRPO continues training the SFT LoRA adapter (PeftModel, is_trainable=True), so the final
  artifact is one adapter on stock Qwen3-4B. If SFT loses to base on the holdout, GRPO starts
  from base with a fresh adapter.
- Sample-row cells are truncated to 40 chars; train examples with prompts > 4096 tokens are
  dropped; vLLM max_model_len=8192.
- src/sqlr1/reward.py is written by hand by the user. Do not write its body; review it.

## Rules
- Long jobs (> 2 min) run in tmux or with nohup, logging to /workspace/logs/<name>.log.
  Tell me the command to watch them. Never block the session on training.
- Check nvidia-smi before starting anything on the GPU.
- SQL execution is always read-only (sqlite URI mode=ro + PRAGMA query_only) with a timeout.
- Never touch BIRD dev during training or prompt design. Dev is eval only.
- Every metric goes into bench/results/ as JSON with the git commit and config.
- Smoke-test every script on 20 examples before a full run.
- Commit after each working step with a clear message.

## Teaching (important)
I need to explain this project in ML interviews.
- Before writing a component, explain in 3-5 sentences what it does and why.
- After a run, explain what the numbers mean and what would change them.
- Flag the 1-2 lines in each file I should understand cold.
- Prefer simple, readable code over clever code.

## Commands
make data | make eval MODEL=... | make sft | make grpo | make bench | make mcp | pytest -q
