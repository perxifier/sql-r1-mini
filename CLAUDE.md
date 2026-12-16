# CLAUDE.md

## Project
Text-to-SQL with RL. Post-train Qwen3-4B-Instruct-2507 with LoRA SFT, then GRPO
with an execution-based reward on BIRD. Serve with vLLM, benchmark vs SGLang,
expose as an MCP tool. No hard deadline (as of Dec 12): get as far as possible each session.
Scope is fixed; propose cuts, not additions.

## Progress (keep this section current; it is how the laptop, desktop and pod stay in sync)
Last updated: 2026-12-16

Done
- [x] Foundation: execute.py, schema.py, data.py, tests, CPU CI (commit 4963136)
- [x] reward.py hand-written by the user; all reward tests pass (commit 9e0c835)
- [x] scripts/setup_pod.sh + pod_env.sh written on the laptop (NOT yet run on a pod)
- [x] filter_train: capped threads + solo retry of gold timeouts; gold cache never keeps a
      timeout (both: a busy machine must not turn a fast query into a dropped/failed one)
- [x] docs/SYSTEM.md: study guide (compute, envs, Qwen, data, code, training, serving, MCP,
      design decisions). Update it as later stages land.
- [x] Pod + 150 GB volume at /workspace; SSH alias `runpod` in ~/.ssh/config (IP/port
      change with every new pod: update that file)
- [x] setup_pod.sh completed 2026-12-14 (verify step passed). Versions: torch 2.14.0+cu130,
      vllm 0.35.0, trl 1.20.0, peft 0.22.0, transformers 5.25.1 (env/train-lock.txt)
- [x] HF login: write token `runpod-sql-r1`, stored at /workspace/.cache/huggingface/token
- [x] Switched experiment tracking from W&B to Trackio (see Decisions)
- [x] Runpod plugin for Claude Code installed + signed in (OAuth): Claude can list/create pods
      and run commands on them (exec-pod), no SSH needed. Volume `h03krd6xdf` lives in EUR-IS-1,
      so every pod must be in EUR-IS-1. Old H100 pod `b30d9mi13h20te` is EXITED and could not
      restart (its host GPU was taken). Current pod: L4 `0tlziw93ybv7a3` ($0.69/hr) for data +
      smoke tests; H100 only for SFT/GRPO.
- [x] setup_pod.sh re-run on the L4 (2026-12-14): trackio 0.47.0 installed, HF logged in
- [x] BIRD counts: train 9428 questions / 69 DBs (31 GB), dev 1534 / 11 DBs. SGLang env OK.
- [x] False gold timeouts fixed (commit 1df562f). Cause: cold page reads from the network
      volume pushed 2-4 s gold queries past the 5 s timeout (smoke test: 11/20 dropped).
      setup_pod.sh now rsyncs BIRD to /root/bird on the container disk (32 GB, ~90 s) and
      verifies it; Makefile reads from there. Pods need a container disk >= 50 GB.
      Smoke test after the fix: 19/20 kept, 0 timeouts, 1 empty gold.
- [x] Full `make data` (2026-12-14, /workspace/data/processed/data_report.json): 9428 train
      questions -> 7413 kept = 7113 train + 300 holdout; dev 1534. Dropped: gold error 350,
      gold timeout 156 (96 more recovered by the solo retry), gold empty 282, prompt > 4096
      tokens 1227 (13%: wide schemas; revisit only if a DB is badly under-represented).
- [x] eval.py + tests (commit 5342e18); summarize() written by the user
- [x] eval.py smoke test on the L4 (20 dev, base model): runs end to end, 14/20 correct,
      19/20 execute. vLLM startup ~6.5 min on a fresh pod (imports from the network volume,
      torch.compile, FlashInfer JIT build into /root/.cache); generation itself ~10 s.
      KV cache on the L4 at 0.85 mem: 67,584 tokens (~147 KB/token, as predicted).

- [x] train_sft.py + configs/sft.yaml (commit 4a1a37e). Smoke on the L4 (20 steps, batch 1,
      80 examples): loss 1.08 -> 0.13, eval loss 0.23, ~2 s/step, 15 GB GPU. Trainable params
      66,060,288 / 4.09B = 1.62%. Adapter 264 MB (fp32) at /workspace/ckpt/sft-smoke/final.
      vLLM loads it via eval.py --lora (answers become bare ```sql blocks, median 170 chars
      vs 660 for base). Trackio logs: /workspace/.cache/huggingface/trackio.
      TRL 1.20 gotchas: max_length defaults to 1024 (we set 4608); no warmup_ratio.
- [x] Base-model baseline (dev + holdout), see Results
- [x] Full LoRA SFT on the H100 (2026-12-15): 445 steps in 38.5 min (5.2 s/step, 20 GB GPU;
      batch 4 x accum 4 left room, try batch 8 x accum 2 next time). Train loss 1.41 -> ~0.12;
      holdout eval loss 0.143 / 0.126 / 0.118 / 0.112 / 0.112 (steps 100-445: no overfitting).
      Adapter /workspace/ckpt/sft/final (+ checkpoint-300/400/445). Trackio run sft-r32-lr1e-4.
- [x] GRPO START DECIDED: base model with a fresh LoRA adapter, not the SFT adapter (see
      Results: SFT lost on the holdout, 69.0% vs 71.0%, and on dev). Per the Decisions rule.

Not started / unconfirmed (update when true)
- [x] train_grpo.py (commit 9568977) + 20-step smoke on the H100 (2026-12-15): runs end to
      end, adapter saved to /workspace/ckpt/grpo-smoke/final. ~60 s/step, 48 GB GPU, reward
      0.29-0.80 per step, KL 0 -> 0.002, completions 100-220 tokens, 0 clipped.
      frac_reward_zero_std 0.63-0.88: most groups of 8 all score the same (no gradient).
      Bottleneck: sequential SQL reward kept the GPU at 0% for ~37 s of each ~50 s step.
- [x] Reward process pool (commit f1a2429, reward_workers: 16; container CPU quota 28.9).
      scripts/check_reward_pool.py on the 300 base holdout completions: 0 mismatches vs
      sequential, 56.9 s -> 9.1 s (6.2x). Log: /workspace/logs/reward_pool_check.log
- [x] GRPO smoke WITH the pool (2026-12-16, H100 nzitmlz7dsmmf9): 20/20 steps, 36 s/step
      (was ~60 s). Full 500 steps ~5 h (~$22).
- [x] Full GRPO run 2026-12-16 03:23-07:08 UTC on H100 nzitmlz7dsmmf9 (commit c549fbb):
      290 steps = 2 epochs of the 1156 filtered questions, 3 h 45 min, EXIT=0.
      Log /workspace/logs/grpo.log, ckpts /workspace/ckpt/grpo/checkpoint-{50,100,...,290} + final,
      Trackio run grpo-r32-g8-lr1e-5. Reward epoch 1 0.650 -> epoch 2 0.699 (same questions);
      zero-std groups 31% -> 42%; mean length 242 -> ~290 tokens; KL ~0.01 early, 0.12-0.16
      avg in steps 146-250 (single-step spikes to 0.99 at 147, 0.47 at 153), 0.085 at the end.
- [x] Holdout eval of every checkpoint at 768 tokens (bench/results/eval_grpo_ck*_holdout.json):
      ck50 74.0% (15 gained/6 lost, p=0.078), ck100 72.3%, ck150 72.0%, ck200 72.3%,
      ck250 74.0% (17/8, p=0.11), ck290 73.3% (13/6) vs base 71.0%. Every no-SQL answer was
      cut off at exactly 768 tokens (GRPO answers are longer: median 740-830 chars vs 425),
      so the 768 cap penalised checkpoints unevenly (ck150: 7 cut off; base: 1).
- [x] DECIDED 2026-12-16: eval at max_tokens 1024 (= GRPO max_completion_length) from now on.
      Holdout at 1024: base 70.3%; ck50 73.3, ck100 72.3, ck150 72.7, ck200 73.3, ck250 74.7
      (21 gained/8 lost, p=0.024), ck290 73.3. Base moved 71.0 -> 70.3 between runs (2/4 flips):
      vLLM greedy is not bit-exact, so ~1 point is run-to-run noise.
- [x] FINAL PICK: checkpoint-250 (/workspace/ckpt/grpo/checkpoint-250), by the pre-set rule.
      Dev measured once, at 1024: 62.7% vs base 60.6% (see Results).
- [x] Prompt filter (DECIDED 2026-12-16, instead of num_generations 16): rollout_filter.py
      samples 8 base answers per train question (temp 1.0, 1024 tokens), keeps questions with
      mixed results -> /workspace/data/processed/train_grpo.jsonl; grpo.yaml then trains on it.
      keep_prompt() written by the user: keep iff 1-7 of 8 answers are CORRECT (questions with
      0 correct but mixed 0.1/0.0 are dropped on purpose: with scale_rewards="group" (TRL
      default) a 0.1-vs-0.0 group gets the same +-1 advantages as a correctness group).
      Smoke (20 questions): 6 had 0/8, 10 had 8/8, only 4 kept; 0 truncated.
      Rollouts: /workspace/data/processed/rollouts_base.jsonl, log /workspace/logs/rollout_filter.log
- [x] Merge: checkpoint-250 -> /workspace/models/sql-r1-mini-merged (8.0 GB bf16, src/sqlr1/merge.py)
- [x] Serving benchmark (2026-12-16, commit 0decf95, H100, bench/run_bench.sh): merged model,
      256 dev prompts, greedy, 1024 max tokens, 0.85 GPU mem, both engines 0 errors.
      vLLM 0.35.0 vs SGLang 1.0.0 (output tok/s | p50 latency):
        c=1  229 | 1.17 s   vs 236 | 1.11 s    (TPOT 4.4 vs 4.2 ms: SGLang slightly faster)
        c=8  1574 | 1.31 s  vs 1483 | 1.40 s
        c=32 4487 | 1.73 s  vs 3382 | 2.19 s   (vLLM +33%)
        c=64 5729 | 2.27 s  vs 5358 | 2.75 s   (vLLM +7%)
      Quality at c=64: 52.7% vs 53.9% on those 256 (3 questions apart: noise).
      bench/results/serve_vllm.json, serve_sglang.json. Logs /workspace/logs/serve_*.log
- [x] HF push (2026-12-16): checkpoint-250 adapter + model card (docs/model_card.md) ->
      https://huggingface.co/Lelouch404/sql-r1-mini-qwen3-4b (public, commit 0113b87d).
      Verified by read-back: adapter 264,308,896 bytes, base_model_name_or_path rewritten to
      Qwen/Qwen3-4B-Instruct-2507 (scripts/push_hf.py). Optimizer state not uploaded.
- [x] Charts (bench/make_charts.py -> bench/charts/*.png, `pip install -e .[charts]`):
      dev_accuracy, dev_flips, holdout_checkpoints, prompt_filter, grpo_training, serving.
      Inputs all in bench/results (incl. grpo_train_summary.json, flips_vs_base.json).
- [x] MCP server (2026-12-16): mcp_server/server.py (FastMCP 4, stdio or --http) exposes
      list_databases + ask_database; logic in src/sqlr1/ask.py (training prompt, last ```sql
      block, read-only executor, max 50 rows, errors returned as data). execute_sql gained
      columns + max_rows (defaults unchanged for reward/eval). Env: SQLR1_DB_DIR,
      SQLR1_LLM_URL (default http://localhost:8000/v1), SQLR1_MODEL. Tests: test_ask.py,
      test_mcp_server.py (in-memory MCP client, fake model); CI installs .[dev,serve].
      NOT yet run against a live vLLM server (needs a GPU pod or Docker).
- [x] Dockerfile (MCP server: python:3.12-slim, fastmcp 4.2.10 + openai 3.71.0 pinned,
      non-root, :8100) + compose.yaml (2026-12-16): vllm/vllm-openai:v0.35.0 serves
      Qwen/Qwen3-4B-Instruct-2507 + the HF adapter as `sql-r1-mini` (LoRA; merged model is a
      commented alternative); mcp service waits for vLLM health. DBs mounted read-only from
      $SQLR1_DB_DIR; ports bound to 127.0.0.1. `make up` / `make down`.
      MCP image built (499 MB), container checked: runs as uid 10001, DB mount read-only.
- [x] Full stack RUN on the desktop RTX 2060 (6 GB, Turing) via compose.small-gpu.yaml
      (`make up-small`), 2026-12-16. MCP client -> MCP server -> vLLM (our LoRA) -> read-only
      SQLite: 3/3 answerable demo questions correct, ~6-14 s each (eager mode, int4, Turing).
      Small-GPU lessons: vLLM 0.35 dropped bitsandbytes and its on-load FP8/FP4 quant needs Ada+,
      so the base is the pre-quantized vllm/Qwen3-4B-Instruct-2507-GPTQ-Int4 (3.4 GB, compressed-
      tensors W4A16) + our adapter (accuracy vs bf16 NOT measured: demo only). Weights fetched
      on the host by scripts/fetch_small_gpu_models.sh into ./models (Docker's network dropped
      long HF downloads mid-file; curl -C - resumes; sha256 checked = fb3688e3...). vLLM's auto
      KV sizing found 0 blocks under Docker Desktop/WSL, so the KV cache is fixed at 0.75 GiB
      (5,440 tokens, max-model-len 4096); --gpu-memory-utilization 0.80 only passes the startup
      check (Windows keeps ~1 GiB). Close GPU-heavy apps (games) first.
- [x] README results + "Run it yourself" (commits e727efb, 640132d)
- [x] Demo SET UP (2026-12-16), not yet recorded: BIRD dev databases on the desktop at
      data/bird/dev_20240627/dev_databases (1.4 GB); mcp recreated with SQLR1_DB_DIR there.
      Prompt tokens per DB (4096 context on the 2060): 9/11 fit; card_games 3,788 and
      european_football_2 5,191 too big, california_schools 3,163 tight. 10 moderate dev
      questions through MCP (4-bit): 4/10 match gold (n too small to judge 4-bit accuracy),
      13-24 s each. Script with checked questions: docs/DEMO.md.
- [ ] Record the demo (follow docs/DEMO.md)
- [x] Gretel OOD check (2026-12-16, scripts/eval_gretel.py, commit 12c8878, RTX 2060 4-bit setup):
      gretelai/synthetic_text_to_sql test, 3,184 usable in SQLite, 399-row sample (floor 25 per
      sql_complexity, rest proportional). Base 231/399 = GRPO 231/399 (57.9%), flips 20/20,
      p = 1.0; no group differs (all p >= 0.73). bench/results/eval_gretel_ood.json; preds
      data/gretel/preds.jsonl. READ WITH CAUTION: (1) 4-bit base, and the BIRD gain was never
      measured on 4-bit, so "does not transfer" and "4-bit erases it" are confounded;
      (2) Gretel gold is often ambiguous about columns (strict set match undercounts both).
- [ ] DEFERRED until the user says go (2026-12-16): does the GRPO gain survive 4-bit?
      scripts/eval_bird_4bit.py (commit aa35b02), base vs sql-r1-mini on BIRD dev through the
      2060 stack. Smoke (20): base 12/20, GRPO 11/20; 1,123/1,534 dev questions fit 4096 tokens.
      Run ALL that fit (--n 2000), not 300: bf16 flips were 11.6% of questions, so 300 gives
      ~35 flips (p ~0.3 even if the gain survives) vs ~130 for 1,123 (p ~0.04). ~9-10 h, KV-bound
      (2-3 BIRD prompts fit at once in 5,440 tokens). Command (stack up with the BIRD DB dir):
        nohup .venv/Scripts/python.exe -u scripts/eval_bird_4bit.py --n 2000 > data/bird/eval_bird_4bit.log 2>&1 &

Next up: record the demo (docs/DEMO.md; stack runs locally with `make up-small`). Gretel OOD check
done (tie); open question: does the GRPO gain survive 4-bit (deferred full run, see above). C: drive on the desktop is nearly full (3.6 GB free).
Pods: none on the account. H100 `nzitmlz7dsmmf9` TERMINATED 2026-12-16 after all GPU work.
All state on volume `h03krd6xdf` (EUR-IS-1, 150 GB): ckpts /workspace/ckpt/grpo/,
merged model /workspace/models/sql-r1-mini-merged, eval preds /workspace/eval/, logs.
A new pod (EUR-IS-1, container disk >= 50 GB) + scripts/setup_pod.sh restores everything.

Results so far (fill in from bench/results/*.json; link Trackio dashboards here)
- Base Qwen3-4B-Instruct-2507, greedy, 768 max tokens (commit c428edd, L4, 2026-12-15):
  - BIRD dev: 60.3% (925/1534); simple 67.5%, moderate 49.8%, challenging 48.3%;
    executes 95.3%; no sql 0.8% (all 12 = cut off at 768 tokens while reasoning).
    Per DB: california_schools 0.48 (lowest) ... superhero 0.82 (highest).
    bench/results/eval_base_dev.json
  - Train holdout (300): 71.0%; executes 98.0%. No difficulty labels in BIRD train.
    Higher than dev because train is filtered (bad/empty gold and long prompts removed) and
    uses different DBs: compare holdout numbers only with other holdout numbers.
    bench/results/eval_base_holdout.json
- SFT adapter (answer-only targets, 1 epoch, commit af49575, H100, 2026-12-15):
  - Train holdout: 69.0% vs base 71.0%; executes 94.3% (base 98.0%); errors 17 vs 6.
    Per question: 20 wrong->right, 26 right->wrong (sign test p=0.46: a tie at best).
    bench/results/eval_sft_holdout.json
  - BIRD dev: 56.6% vs base 60.3%; simple 65.4%, moderate 44.6%, challenging 38.6%.
    Per question: 125 wrong->right, 182 right->wrong (clearly worse). Losses are largest on
    harder questions (-5 moderate, -10 challenging): answer-only targets removed the model's
    reasoning, which the hard questions need. Answers 166 chars median vs 425 for base.
    bench/results/eval_sft_dev.json
- GRPO checkpoint-250 (base + fresh LoRA, 250 steps on 1156 filtered questions, 2026-12-16),
  greedy, 1024 max tokens, H100. HEADLINE RESULT:
  - BIRD dev: 62.7% vs base 60.6% at the same settings (+2.1); per question 105 wrong->right,
    73 right->wrong, sign test p=0.020 (one pre-registered comparison: pick was made on the
    holdout). vs base at 768 (60.3%): +2.4. Executes 97.1% vs 95.4%; SQL errors 44 vs 71.
    simple 69.5 vs 67.9 (54/39), moderate 53.2 vs 50.0 (42/27), challenging 49.7 vs 48.3 (9/7).
    9 of 11 DBs up or flat: financial +7.5, superhero +5.4, formula_1 +4.0; toxicology -1.4,
    california_schools -1.1. No SQL 13 vs 3 (longer reasoning; median 805 vs 564 chars).
    bench/results/eval_grpo_ck250_dev_t1024.json, eval_base_dev_t1024.json
  - Holdout: 74.7% vs base 70.3% (21/8, p=0.024 before correcting for 6 checkpoints).

### Sync routine
Git is the only channel between machines. Data, model weights and checkpoints live on the
pod's /workspace and are NOT in git, so anything another machine needs to know goes in this
section or in bench/results/ (small JSON and charts are committed).
- Start of every session: `git pull`, then read this Progress section before doing anything.
- End of every session, and after each finished step: update the checkboxes, "Last updated",
  "Next up" and "Results so far" above, then commit and push. Claude does this without being
  asked; include any pod-side facts (paths, run names, Trackio links, counts) that the other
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
- Model: /workspace/models/qwen3-4b   Data: /workspace/data/bird/ (master copy)
- SQL always runs on the local copy /root/bird (made by setup_pod.sh; wiped with the pod).
  Never point execution at the network volume: its cold reads turn fast queries into timeouts.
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
- Experiment tracking is Trackio, not W&B (W&B account disabled after the CoreWeave move,
  2026-12-14). Trainers use report_to="trackio", project "sql-r1-mini". It uses the HF login,
  so no extra key. Wherever the playbook says W&B, read Trackio.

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
