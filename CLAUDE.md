# CLAUDE.md

## Project
Text-to-SQL with RL. Post-train Qwen3-4B-Instruct-2507 with LoRA SFT, then GRPO
with an execution-based reward on BIRD. Serve with vLLM, benchmark vs SGLang,
expose as an MCP tool. No hard deadline (as of Dec 12): get as far as possible each session.
Scope is fixed; propose cuts, not additions.

## Progress (keep this section current; it is how the laptop, desktop and pod stay in sync)
Last updated: 2026-12-14

Done
- [x] Foundation: execute.py, schema.py, data.py, tests, CPU CI (commit 4963136)
- [x] reward.py hand-written by the user; all reward tests pass (commit 9e0c835)
- [x] scripts/setup_pod.sh + pod_env.sh written on the laptop (NOT yet run on a pod)
- [x] filter_train: capped threads + solo retry of gold timeouts; gold cache never keeps a
      timeout (both: a busy machine must not turn a fast query into a dropped/failed one)
- [x] docs/SYSTEM.md: study guide (compute, envs, Qwen, data, code, training, serving, MCP,
      design decisions). Update it as later stages land.
- [~] Pod created (185.226.157.224:25030, alias `runpod` in ~/.ssh/config); setup_pod.sh
      running as of 2026-12-14: envs + Qwen done, BIRD train downloading

Not started / unconfirmed (update when true)
- [ ] RunPod H100 + 150 GB volume at /workspace, SSH key added, VS Code Remote-SSH working
- [ ] Pod envs (.venv-train, .venv-sglang), HF + W&B logins, Qwen weights downloaded
- [ ] BIRD train + dev downloaded and unzipped (zip inside zip) under /workspace/data/bird
- [ ] `make data` smoke test (--limit 20), then full run; record filter counts + holdout size here
- [ ] eval.py + base-model dev baseline
- [ ] LoRA SFT, then holdout eval base vs SFT to pick the GRPO start
- [ ] train_grpo.py, 20-step smoke test, full overnight run
- [ ] Final dev eval table, merge LoRA, serving benchmark, charts, HF push
- [ ] MCP server, Dockerfile + compose, README results, demo

Next up: create the pod (manual steps at the top of scripts/setup_pod.sh), run that script
in tmux, record the BIRD counts it prints, then the `make data` smoke test. Then eval.py
(written on the pod, where vLLM can be smoke-tested).

Results so far (fill in from bench/results/*.json; link W&B runs here)
- none yet

### Sync routine
Git is the only channel between machines. Data, model weights and checkpoints live on the
pod's /workspace and are NOT in git, so anything another machine needs to know goes in this
section or in bench/results/ (small JSON and charts are committed).
- Start of every session: `git pull`, then read this Progress section before doing anything.
- End of every session, and after each finished step: update the checkboxes, "Last updated",
  "Next up" and "Results so far" above, then commit and push. Claude does this without being
  asked; include any pod-side facts (paths, run names, W&B links, counts) that the other
  machine can't see.
- Code written on a laptop/desktop (no GPU) is limited to what runs on CPU: data, schema,
  execute, reward, tests, docs, CI. Anything touching the GPU is run on the pod, then
  committed from there.
- If `git pull` reports conflicts in this section, keep both sides' completed items.

## Environment
- GPU pod: 1x H100 80GB. Persistent files live under /workspace only. After every pod
  restart, re-run scripts/setup_pod.sh (fast; restores ~/.bashrc, uv, tmux).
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
