# How sql-r1-mini works: a study guide

Read this top to bottom once, then use the "Check yourself" questions at the end of each
section as interview drills. Numbers marked *(verify)* come from memory or docs; confirm them
on the pod with the command given before you quote them.

---

## 0. Why this project exists

**The problem.** Most company data sits in SQL databases, and most people who need answers
from it can't write SQL. "Which California schools have the highest SAT math scores?" turns
into a ticket for an analyst. Text-to-SQL means a model writes the query from the question.

**Why it's hard.** The model has to read a schema it has never seen, guess which columns mean
what (`sat_math` vs `AvgScrMath`), know the value formats (`'F'` or `'female'`?), and write
SQL that runs. BIRD, the benchmark we use, is built from messy real databases for exactly
this reason. Frontier models still miss a meaningful share of BIRD questions.

**Why a small model.** A 4B model can run on one GPU inside a company, so the data never
leaves. It's cheap enough to serve at high volume, and it can be specialised for one job.

**Why RL, and why it matters beyond SQL.** Supervised fine-tuning (SFT) teaches the model to
copy one reference query. But many different queries give the right answer. Reinforcement
learning with a *verifiable reward* (run the SQL and check the rows) rewards any correct
query, and lets the model learn from its own attempts. This is the same recipe behind
reasoning models like DeepSeek-R1 (RL with rewards a program can check, such as math answers
and unit tests). This project is a small, complete version of it. Snowflake's
Arctic-Text2SQL-R1 showed that this simple reward is enough for strong BIRD results.

**Why the serving and MCP parts.** A trained model that can't be served is a notebook result.
The benchmark shows you understand what makes inference fast and expensive, and the MCP
server shows the model plugged into an AI agent, which is how this would actually be used.

> **Your 30-second pitch:** "I post-trained a 4B open model for text-to-SQL with LoRA SFT
> and then GRPO, using a reward that runs the generated SQL against the real database. I
> measured it on BIRD dev, benchmarked serving with vLLM against SGLang, including prefix
> caching, and exposed it as an MCP tool so agents like Claude Code can query databases with it."

---

## 1. The whole system on one page

```
 YOUR LAPTOP / DESKTOP                         RUNPOD (rented, in a data center)
 ─────────────────────                         ───────────────────────────────────────────────
 VS Code ──── Remote-SSH (port 25030) ───────▶  Pod = Linux container + 1× H100 80GB
 git push/pull ◀──── GitHub ────▶ git            │
 CPU-only work: tests, data code,                │  /workspace  (network volume, survives restarts)
 reward, docs                                    │   ├─ sql-r1-mini/        this repo
                                                 │   ├─ models/qwen3-4b/    base weights (~8 GB)
                                                 │   ├─ data/bird/          BIRD train + dev
                                                 │   ├─ data/processed/     our JSONL
                                                 │   ├─ ckpt/               LoRA adapters
                                                 │   ├─ .venv-train/        torch+vLLM+TRL+PEFT
                                                 │   └─ .venv-sglang/       torch+SGLang
                                                 │
 PIPELINE (all on the pod)
 BIRD ─▶ data.py ─▶ train.jsonl ─▶ SFT (TRL+PEFT) ─▶ SFT adapter
                    holdout.jsonl                      │
                    dev.jsonl                          ▼
                                     GRPO (TRL) ◀─▶ vLLM samples 8 answers per question
                                        ▲                     │
                                        └── reward.py ◀── execute.py runs each one (read-only)
                                        │
                                        ▼
                               best adapter ─▶ eval on dev (once) ─▶ results table
                                        │
                                        ▼
                    vLLM server (OpenAI API) ─▶ benchmark vs SGLang
                                        │
                                        ▼
                    MCP server (ask_database) ─▶ Claude Code / any MCP client
```

The training loop in the middle is the core. Everything above it gets data in, and
everything below it gets the result out.

---

## 2. Compute: the pod, the GPU, and why we rent

### What a pod is
A pod is a **container** (an isolated Linux environment, like a lightweight virtual
machine) on a RunPod server that has a GPU attached. You rent it by the hour (about $2–3.50
for an H100). You reach it over **SSH**: your key pair proves who you are, and the pod's
IP and port say where it is. VS Code Remote-SSH runs its editor backend *on the pod*, so files,
terminals and Claude Code all run where the GPU is.

### Why the network volume
The container's own disk is wiped when the pod stops or is replaced. The **network volume**
is a separate disk, mounted at `/workspace`, that outlives any pod. So everything that matters
lives there: weights, data, venvs, checkpoints, caches and secrets. `scripts/pod_env.sh`
points the HF cache, uv and the Python interpreter at `/workspace` for this reason.
Anything outside it (`~/.bashrc`, apt packages) is rebuilt by re-running `setup_pod.sh`.

### The H100, and the one fact that explains most of LLM performance
- 80 GB of HBM3 memory, about 3.35 TB/s memory bandwidth, and about 990 TFLOPS of dense
  BF16 compute *(verify: these are SXM figures; a PCIe H100 is lower. Run `nvidia-smi` and
  look up your variant)*.
- **Generating text is memory-bound, not compute-bound.** For each new token, the GPU has to
  read *every weight* from memory: about 8 GB for our model. At 3.35 TB/s that takes at least
  ~2.4 ms, so one sequence on its own can't go much faster than ~400 tokens/s, however much
  compute is idle.
- **Batching is the escape.** Generating for 64 sequences at once still reads the weights
  once per step, so you get ~64× the tokens for almost the same memory traffic. Nearly every
  serving trick (continuous batching, PagedAttention) exists to make batches bigger.
- **Prefill vs decode.** Reading the prompt ("prefill") processes all its tokens in parallel
  and *is* compute-bound. Producing the answer ("decode") goes one token at a time and is
  memory-bound. Our prompts are long (the whole schema) and our answers are short, so prefill
  matters a lot here. That's why prefix caching is a big deal for this workload (section 9).

### Why one H100 and not something smaller or bigger
Training needs the 8 GB of model weights, the vLLM KV cache for 8 samples × many prompts,
activations for backprop, and the LoRA optimizer state, all on the *same GPU at the same
time* (see colocate mode, section 7). 80 GB fits that with room to spare. A 24 GB card would
force tiny batches or 4-bit quantization. Several GPUs would cost more and add distributed
training complexity this project doesn't need.

**Check yourself**
1. Why does generating one sequence leave most of the H100's compute idle?
2. What survives if you terminate the pod, and why?
3. Our prompts are long and answers short. Which phase, prefill or decode, does that stress?

---

## 3. The two Python environments and every tool in them

### Why two environments
vLLM and SGLang each require a specific PyTorch build, and they often disagree. Putting both
in one environment risks one of them breaking at import time or, worse, misbehaving quietly.
So: `.venv-train` for everything we build, and `.venv-sglang` only for the benchmark
comparison. CLAUDE.md says never mix them.

### `.venv-train`

| Tool | Its job here | Analogy |
|---|---|---|
| **PyTorch + CUDA** | Tensor math on the GPU; everything else is built on it | The engine |
| **transformers** (Hugging Face) | Loads Qwen's architecture and weights, tokenizer, chat template | The model's blueprint and parts |
| **vLLM** | Fast inference: batch-generates text using PagedAttention and continuous batching | A high-throughput factory line |
| **TRL** | Training loops: `SFTTrainer` and `GRPOTrainer` | The coach running drills |
| **PEFT** | LoRA: freezes the base model and trains small adapter matrices | Clip-on lenses instead of a new camera |
| **datasets** | Loads our JSONL into the format trainers expect | — |
| **accelerate** | Device placement, mixed precision (bf16), used inside TRL | — |
| **trackio** (Hugging Face) | Logs reward, loss, KL and completion length to a dashboard; can be published as an HF Space next to the model. Replaced W&B (account disabled) | Flight recorder |
| **fastmcp** | Builds the MCP server (Day 3) | — |
| **pytest / ruff** | Tests and lint, same as CI | — |
| **sqlr1** (this repo, `pip install -e`) | Our data, execute and reward code, importable everywhere | — |

`trl[vllm]` installs a vLLM version that TRL's GRPO has been tested against. That matters
because GRPO reaches into vLLM's internals to push updated weights into it.

### `.venv-sglang`
**SGLang** is vLLM's main open-source competitor. Same job (serve an LLM behind an
OpenAI-compatible API), different engineering. Its signature feature is **RadixAttention**,
a radix tree of cached prompt prefixes. We only use it to answer "which engine serves this
workload better, and why?"

### The tooling around them

| Tool | Job | Why |
|---|---|---|
| **uv** | Creates venvs and installs packages | 10–100× faster than pip, which matters when you pay by the hour |
| **tmux** | Keeps terminal sessions alive on the pod | Training runs for hours, and your connection will drop |
| **wget / unzip** | Download and unpack BIRD | `wget -c` resumes; BIRD is a zip inside a zip |
| **hf** (Hugging Face CLI) | Downloads Qwen, later uploads your adapter | Token stored under `/workspace` |
| **git / GitHub** | The only sync channel between laptop, desktop and pod | Weights and data are too big for git, so they stay on the volume |
| **GitHub Actions** | Runs ruff and pytest on every push, on a CPU | Proves the safety-critical code (execute, reward) works without a GPU |

**Check yourself**
1. Why does the project have two venvs instead of one?
2. What would break if TRL and vLLM versions drifted apart?
3. What is PEFT's job, in one sentence?

---

## 4. The model: Qwen3-4B-Instruct-2507

### What it is
A ~4-billion-parameter decoder-only transformer from Alibaba's Qwen team. "Instruct" means
it's already tuned to follow chat instructions. "2507" is the July 2025 refresh, which runs
only in **non-thinking mode**: it answers directly instead of writing long hidden reasoning.

### Its shape *(verify: `cat /workspace/models/qwen3-4b/config.json`)*
- 36 transformer layers, hidden size 2560, MLP size 9728
- 32 query heads but only 8 key/value heads: **grouped-query attention (GQA)**
- head dim 128, vocabulary ~152k tokens, bf16 weights (2 bytes per parameter, so ~8 GB on
  disk, which matches the 7.6 GB you saw)

### What each part does, briefly
- **Tokenizer:** text → integer token ids. A SQL keyword or a column name may be several tokens.
- **Embedding:** each token id → a 2560-number vector.
- **Each layer = attention + MLP.** Attention lets every token look back at earlier tokens
  (this is how the question's "SAT math" connects to the schema's `AvgScrMath`). The MLP
  transforms each token's vector on its own; most of the model's "knowledge" lives there.
- **Output head:** the final vector → a probability for every vocabulary token. Sampling
  picks one, appends it, and repeats.
- **Chat template:** special tokens that mark system, user and assistant turns.
  `apply_chat_template` builds them. Prompts must use the same template at train, eval and
  serve time, or the model sees text in a format it wasn't trained on.

### The KV cache, worked out for this model
When generating, each layer stores the **keys and values** of every previous token, so they
aren't recomputed at every step. Per token:

```
2 (K and V) × 36 layers × 8 KV heads × 128 dims × 2 bytes ≈ 147 KB per token
```

A 4,000-token schema prompt takes **~590 MB of KV cache**. 64 of those at once is ~38 GB.
That's why GQA (8 KV heads instead of 32 cuts the cache by 4×), PagedAttention and prefix
caching matter so much here.

### Why this model (a decision to defend)
- **Cost:** GRPO's cost scales with *group size × completion length*. Non-thinking means short
  answers, so many more training steps per GPU-hour.
- **Reliability:** a standard dense transformer, supported by TRL, vLLM, SGLang and PEFT
  without custom kernels.
- **Rejected alternative:** Qwen3.5-4B is stronger, but its hybrid architecture needed newer
  library versions and slow-compiling kernels. Saying "I chose the model the toolchain
  handles well over the newest one, because the experiment mattered more than the leaderboard"
  shows judgment.

**Check yourself**
1. Why does a "thinking" model make GRPO more expensive?
2. Compute the KV cache for a 2,000-token prompt. *(≈ 295 MB)*
3. What does grouped-query attention save, and what does it cost?

---

## 5. The data: BIRD and how we prepare it

### BIRD
- **Train:** about 9.4k question / SQL pairs over 69 databases. **Dev:** 1,534 questions over
  11 *different* databases, labelled simple / moderate / challenging.
- Each example has a question, an "evidence" hint (domain knowledge such as "eligible free
  rate = Free Meal Count / Enrollment"), the gold SQL, and a database id.
- Dev databases never appear in train, so a dev score measures generalisation to *unseen
  schemas*, which is the hard part.

### What `data.py` does, in order
1. **Finds the files** (`find_split`). BIRD's folder layout varies, and the databases come as
   a zip inside the zip.
2. **Builds each prompt** (`build_messages`): system message, then schema, then evidence,
   then question, then the instruction to answer in a ```sql block. *Schema first* is
   deliberate: every question on the same database then starts with an identical prefix
   (section 9).
3. **Filters train** (`filter_train`): runs every gold query and drops ones that **error**,
   **time out** (>5 s), or return **no rows**. An empty gold result is a bad training signal:
   many wrong queries also return nothing and would "match". Gold timeouts are re-run alone,
   because under parallel load a fast query can miss the deadline only because other workers
   were busy. That's your laptop-side fix. It then drops prompts over 4,096 tokens.
4. **Splits a 300-example holdout** from train (seed 0) and never trains on it.
5. **Writes** `train.jsonl`, `train_holdout.jsonl`, `dev.jsonl`, `data_report.json`.

### Why the holdout is the most important integrity decision
You'll make choices during the project: whether to start GRPO from the base model or from
SFT, and which checkpoint is best. If you make them by looking at dev scores, the dev number
you report is no longer an honest estimate, because you picked whatever happened to do well
on dev. The holdout is a private test set for *decisions*. Dev is touched once, at the end,
for *reporting*.

**Check yourself**
1. Why drop train examples whose gold SQL returns no rows?
2. Why does the schema go before the question in the prompt?
3. Why is choosing a checkpoint on dev a form of cheating, even if you never train on dev?

---

## 6. The codebase, file by file

| File | Job | Line(s) to know cold |
|---|---|---|
| `src/sqlr1/execute.py` | Runs SQL safely: read-only, one statement, no ATTACH, 5 s limit | The progress handler: returning non-zero aborts the query. Also: **never cache a gold timeout** |
| `src/sqlr1/schema.py` | Database → `CREATE TABLE` text + 3 sample rows (cells cut to 40 chars) | Output is deterministic and cached, so prefixes are byte-identical |
| `src/sqlr1/data.py` | BIRD → prompts → filtered train, holdout, dev | `_SQL_BLOCK` regex (the *last* block wins); the timeout retry |
| `src/sqlr1/reward.py` | **You wrote it.** 1.0 / 0.1 / 0.0 | `set(pred.rows) == set(gold.rows)` |
| `tests/` | Synthetic SQLite DB; specs for all of the above | `test_write_attempts_are_rejected`, `test_trl_conversational_batch` |
| `scripts/setup_pod.sh` | Builds the pod: tools, venvs, model, BIRD, verification, lockfiles | Idempotent: safe to re-run after every restart |
| `scripts/pod_env.sh` | Points every cache and secret at `/workspace` | `HF_HOME=/workspace/...` |
| `Makefile` | One command per stage: `make data / eval / sft / grpo / bench / mcp` | — |
| `CLAUDE.md` | Rules, decisions and progress, read by every Claude session | The Progress section is the cross-machine handoff |
| `.github/workflows/ci.yml` | ruff + pytest on every push | — |

Still to come: `eval.py`, `train_sft.py`, `train_grpo.py`, `bench/`, `mcp_server/`, `docker/`.

### The safety story for execute.py (interviewers like this)
The model's output is **untrusted code** that we run millions of times during training. Four
layers of defence:
1. `mode=ro` URI: SQLite opens the file read-only at the OS level.
2. `PRAGMA query_only`: SQLite also refuses writes at the SQL level.
3. An authorizer denies `ATTACH`, so a query can't open or create other files.
4. A progress handler enforces a wall-clock deadline, so a runaway recursive query can't stall
   training.

Python's `execute()` also refuses multiple statements, so `SELECT 1; DROP TABLE x` fails.
The tests prove each of these.

---

## 7. Training: SFT, LoRA, GRPO

### Stage 1: LoRA SFT (supervised fine-tuning)
Show the model (prompt → gold SQL) pairs and minimise cross-entropy on the **completion
tokens only** (the prompt isn't graded). That teaches the output format and BIRD's SQL style.
Our SFT target is just the SQL block, with no reasoning text.

**LoRA.** Instead of updating a weight matrix W (millions of numbers), freeze it and learn a
low-rank update: W' = W + (α/r)·B·A, where A is r × d_in and B is d_out × r. With r = 32 on
every linear layer that's roughly **66M trainable parameters, about 1.6% of the model**
*(verify: the trainer prints `trainable params` at startup)*. That matters because:
- **Memory:** Adam keeps two extra numbers per *trainable* parameter. Full fine-tuning a
  4B model needs ~16 bytes/param, about 64 GB before activations. LoRA's optimizer state is
  well under 1 GB.
- **Artifact:** the adapter is ~130 MB instead of 8 GB, so it's easy to publish, and one
  server can hold many adapters on one base model.
- **Rank r** sets capacity. **Alpha α** sets how strongly the update is scaled (α/r = 2 here).

### Stage 2: GRPO (Group Relative Policy Optimization)
For each question:
1. **Sample a group** of 8 answers from the current model (temperature 0.8, so they differ).
2. **Score each** with `reward.py`: run it, compare rows → 1.0 / 0.1 / 0.0.
3. **Advantage** = (reward − group mean) / group std. Above-average answers get positive
   advantage, below-average get negative.
4. **Update**: raise the probability of tokens in positive-advantage answers, lower it for
   negative ones, with a clipped ratio so one step can't move the model too far.
5. **KL penalty** (β = 0.001): a small pull back toward the starting model, so it doesn't
   drift into odd text while chasing reward.

**Why GRPO instead of PPO.** PPO trains a second network (a value model, about the same size
as the policy) to estimate "how good is this state". GRPO replaces that with the group
average. That halves the memory, and it works well when rewards are cheap to compute and
checkable, as ours are.

**Why the 0.1 partial credit matters.** If all 8 answers get the same reward, std = 0, so
every advantage is 0 and that question teaches nothing. Early on, most hard questions would
be all-wrong. 0.1 for "runs but wrong" gives those groups a signal (valid syntax, real column
names), and it's small enough that correct answers always win.

**Colocate mode.** On one GPU, vLLM (generating samples) and the trainer (computing
gradients) share the same 80 GB. Between steps, the updated weights are pushed into vLLM.
The alternative, *server mode*, gives vLLM its own GPU(s). That's faster, but needs at least
two GPUs.

**Why continue the SFT adapter rather than merge and start fresh.** The end result is one
adapter on the stock public Qwen model, which anyone can load. Serving with
`--lora-modules`, the Hugging Face upload and the Dockerfile all stay simple.

### What to watch in Trackio during GRPO
| Signal | Healthy | Trouble |
|---|---|---|
| reward mean | rises, then flattens | flat at ~0 (no signal) or jumps to 1.0 instantly (bug or leak) |
| reward std within groups | stays above 0 | collapses to 0: nothing to learn |
| completion length | stable or slowly shrinking | climbing to the limit: rambling, answers cut off |
| KL | small, slow growth | spikes: the policy is drifting, so lower the learning rate |

**Check yourself**
1. Write the GRPO advantage formula and explain each term.
2. Why does GRPO need no value model?
3. What do LoRA rank and alpha each control?
4. Why can't we use TRL's server mode on this pod?

---

## 8. Evaluation: what the numbers mean

- **Execution accuracy (EX):** the share of dev questions where the predicted SQL returns the
  same rows as the gold SQL. That's the same set comparison as the reward, so "accuracy" and
  "reward == 1.0" mean the same thing.
- Reported **overall and by difficulty**. Gains on "challenging" are the interesting ones.
- **Greedy decoding** (temperature 0) at eval time, so the score is repeatable.
- The final table has three rows: **base → SFT → GRPO**. If SFT doesn't beat base, report
  that. It's a finding, not a failure.
- **Limitations to state yourself:** one random seed, one model size, one benchmark, BIRD's own
  label noise (some gold queries are wrong).
- **Read the errors.** Open the predictions file and read 10 right and 10 wrong answers.
  "What mistakes does it make?" is the most common follow-up question, and the honest answer
  ("wrong column on wide tables", "date format mismatch") is very convincing.

---

## 9. Serving: vLLM, SGLang, and the benchmark

### The concepts
- **Continuous batching:** a new request joins the running batch at the next decode step,
  instead of waiting for the whole batch to finish. The GPU stays busy.
- **PagedAttention (vLLM):** the KV cache is stored in fixed-size blocks, like OS memory
  pages, instead of one contiguous block per request sized for the worst case. Almost no
  memory is wasted, so batches can be bigger, and section 2 showed bigger batches mean more
  throughput.
- **Prefix caching (vLLM) / RadixAttention (SGLang):** if two requests start with the same
  tokens, reuse the KV cache already computed for that prefix instead of prefilling it again.
  Our prompts are ~90% schema, and every question on a database shares that schema. So most
  of the prefill is skipped, which cuts **time to first token (TTFT)**.
- **Metrics:** TTFT (how long until the first token), TPOT (time per output token after that),
  throughput (tokens/s or requests/s across all users), and p99 latency (the slowest 1%).
  Raising concurrency raises throughput but also tail latency. That trade-off is the core of
  capacity planning.

### The benchmark design
Five configurations: vLLM with prefix caching on/off, vLLM with base + LoRA adapter vs
merged, and SGLang with radix cache on/off. Each runs at 1, 8, 32 and 64 concurrent users,
on 500 real dev prompts. The server is **restarted between configs**, so a warm cache from
one run can't inflate the next.

### What the LoRA vs merged row tells you
Merged weights are faster: one matrix multiply instead of base + adapter. Keeping adapters
separate costs some speed but lets one server host many fine-tunes, for example one per
customer. Your number says how much that flexibility costs.

**Check yourself**
1. Why does this workload benefit from prefix caching more than a chatbot would?
2. Explain PagedAttention with the OS-pages analogy.
3. Why restart the server between benchmark configs?

---

## 10. MCP: plugging the model into agents

**MCP (Model Context Protocol)** is an open standard for exposing tools to AI clients. You
write a server once, and Claude Code, IDEs and other agents can all call it, with no custom
integration for each client.

Our server will expose `list_databases()` and `ask_database(question, db_id)`. The second
builds the prompt with the schema, calls our vLLM server, runs the SQL through `execute.py`
(read-only, time-limited), and returns the SQL, columns, up to 50 rows and the latency.

**Why it matters:** this is the production shape. A big general model (Claude) does the
conversation and reasoning, and calls a small, cheap, specialised model for one job it's
been trained to do well. The read-only executor is the safety layer between an AI and a
real database.

---

## 11. Design decisions to defend

| Decision | Why | Rejected alternative |
|---|---|---|
| Qwen3-4B-Instruct-2507 | Short non-thinking outputs keep GRPO cheap; mature tooling | Qwen3.5-4B: stronger, but fragile tooling |
| LoRA, not full fine-tuning | ~1.6% of parameters, fits with vLLM on one GPU, small artifact | Full FT: ~64 GB optimizer state, 8 GB artifact |
| GRPO, not PPO | No value model, about half the memory, suits a verifiable reward | PPO: a second 4B network to train |
| Execution reward, not a learned judge | Can't be talked into a high score; cheap; exact | LLM-as-judge: expensive, gameable |
| 1.0 / 0.1 / 0.0 | Partial credit keeps all-wrong groups learning | Binary: zero advantage on hard questions |
| Set equality | Same as BIRD's official evaluator, so results are comparable | Ordered comparison: penalises harmless ORDER BY differences |
| Holdout from train for all decisions | Keeps the dev number honest | Picking on dev: an inflated, unreproducible score |
| Filter empty/failing gold | Removes noisy labels that reward wrong queries | Keep everything: noisier signal |
| Schema before question | Identical prefixes, so prefix caching works | Question first: no shared prefix |
| Colocate vLLM in the trainer | Only option on one GPU | Server mode: needs a second GPU |
| One adapter on stock Qwen | Easy to publish, serve and containerise | Merge SFT then new LoRA: adapter tied to private weights |
| Separate SGLang venv | Conflicting torch pins | One env: breakage at import time |
| Network volume + idempotent setup | Pods are disposable; setup is one re-runnable command | Manual setup each time: slow, error-prone |
| Read-only, time-limited execution | Model output is untrusted code | Trusting the model: one `DROP TABLE` ruins training data |

---

## 12. How to study this

1. **Explain it back.** Pick a section, close the file, and explain it out loud or to Claude
   ("grade my explanation of section 7"). Where you stall is where to reread.
2. **Verify the numbers yourself** on the pod. Read `config.json`, check the trainer's
   trainable-parameter count, and watch `nvidia-smi` during GRPO. Quoting a number you
   measured beats quoting one you read.
3. **Keep NOTES.md.** After every stage: what was built, the key choice, the numbers, and one
   thing that went wrong. That becomes your interview script.
4. **Whiteboard drill:** draw section 1's diagram from memory, then write `reward.py` and the
   GRPO advantage formula next to it.
