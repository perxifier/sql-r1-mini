# sql-r1-mini

**Text-to-SQL with reinforcement learning.** A small open model (Qwen3-4B) is post-trained to turn natural-language questions into SQL. It is trained with GRPO on a LoRA adapter, with a reward that comes from actually running the generated SQL against real databases. The trained model is then served with vLLM, benchmarked against SGLang, and exposed as an MCP tool that AI agents can call.

> **Status (Dec 2026):** trained, evaluated, benchmarked and served. See [Results](#results).

## Why

Most text-to-SQL fine-tuning teaches a model to copy one reference query. This project rewards the model for any query that **returns the right rows**, and teaches it to learn from its own mistakes. The approach follows [Arctic-Text2SQL-R1](https://arxiv.org/abs/2505.20315), which showed that a simple execution-based reward is enough for strong results on the BIRD benchmark.

## How it works

```mermaid
flowchart LR
    A[BIRD train<br/>filtered] --> B[Prompt filter<br/>keep 1-7 of 8 correct]
    B --> C[GRPO trainer<br/>TRL, LoRA]
    C --> D[vLLM rollouts<br/>8 answers per prompt]
    D --> E[SQLite executor<br/>read-only, timeout]
    E --> F[Reward<br/>1.0 / 0.1 / 0]
    F --> C
    C --> G[Best checkpoint]
    G --> H[BIRD-dev eval]
    G --> I[vLLM server<br/>prefix caching, LoRA]
    I --> J[MCP server<br/>ask_database]
    J --> K[Claude Code / any MCP client]
```

- **Reward:** 1.0 if the query's result set matches the gold result, 0.1 if it runs but is wrong, and 0 if it fails.
- **Training:** GRPO (group-relative advantages, small KL penalty) on a LoRA adapter, using Hugging Face TRL, with vLLM generating rollouts. LoRA SFT was tried first and lost to the base model, so GRPO starts from base (see Results).
- **Evaluation:** execution accuracy on BIRD dev, overall and by difficulty. Dev is never used for training or checkpoint selection.
- **Serving:** vLLM with LoRA adapters and prefix caching. Database schemas repeat across requests, so this workload is a natural fit for prefix caching.
- **Benchmark:** vLLM vs SGLang at 1 / 8 / 32 / 64 concurrent requests (throughput, time to first token, time per output token, p50/p95 latency).
- **Agent interface:** an MCP server with an `ask_database` tool. It generates the SQL, runs it read-only, and returns the rows.

## Results

**GRPO lifts Qwen3-4B-Instruct-2507 from 60.6% to 62.7% execution accuracy on BIRD dev (+2.1 points, p = 0.020).** It does this with one LoRA adapter, trained for 3 h 45 min on one H100. The adapter is on Hugging Face: [Lelouch404/sql-r1-mini-qwen3-4b](https://huggingface.co/Lelouch404/sql-r1-mini-qwen3-4b).

Every number below uses greedy decoding with up to 1,024 new tokens. A prediction is correct when it returns the same set of rows as the gold query, the rule BIRD's official evaluation uses. The raw results, with the git commit and config for each run, are in [bench/results/](bench/results/).

### BIRD dev (1,534 questions)

| Model | Overall | Simple (925) | Moderate (464) | Challenging (145) | SQL runs |
| --- | --- | --- | --- | --- | --- |
| Qwen3-4B-Instruct-2507 (base) | 60.6% | 67.9% | 50.0% | 48.3% | 95.4% |
| + LoRA SFT on gold SQL ¹ | 56.6% | 65.4% | 44.6% | 38.6% | 93.2% |
| **+ GRPO (this model)** | **62.7%** | **69.5%** | **53.2%** | **49.7%** | **97.1%** |

¹ SFT was evaluated with a 768-token limit; base scores 60.3% at that setting. GRPO started from the base model, not from SFT (see below).

![BIRD dev accuracy by difficulty](bench/charts/dev_accuracy.png)

**Is +2.1 real?** Compared question by question with the base model, GRPO fixes 105 answers and breaks 73. A two-sided exact sign test gives p = 0.020. Two numbers show the noise floor:

- The base model run at 768 and at 1,024 tokens flips 25 answers one way and 20 the other (p = 0.55).
- The gain is clearest on moderate questions (42 fixed / 27 broken). On the 145 challenging questions it is within noise (9 / 7).

Dev was evaluated once, after the checkpoint had been picked on a separate holdout, so there is one comparison and no multiple-testing correction is needed.

![Answers fixed and broken vs base](bench/charts/dev_flips.png)

### What mattered

- **SFT on gold SQL made the model worse** (−3.7 points against base at the same 768-token setting; 125 fixed / 182 broken, p = 0.001).
  - The targets were bare SQL with no reasoning, so the model learned to stop thinking before answering. Median answer length fell from 425 to 166 characters.
  - The worst losses were on challenging questions (−9.7).
  - The 300-question holdout showed the same thing, so GRPO started from the base model with a fresh adapter.
- **Filtering prompts by difficulty before GRPO.** GRPO learns from the differences between the 8 answers in a group. If all 8 are right, or all 8 wrong, every advantage is zero and the question teaches nothing.
  - The base model answered each of the 7,113 training questions 8 times. 4,064 were always right and 1,893 always wrong.
  - Training used only the 1,156 questions with 1–7 correct answers.

  ![Prompt filter histogram](bench/charts/prompt_filter.png)
- **Choosing the checkpoint on a holdout, not on dev.** 300 questions split off from BIRD *train* were never trained on. Every checkpoint beat base there (70.3%). Checkpoint 250 scored highest at 74.7% and was picked before dev was touched.

  ![Holdout accuracy by checkpoint](bench/charts/holdout_checkpoints.png)
- **Training run:** 290 steps (2 epochs over the 1,156 questions), 8 answers per question, β = 0.001. Mean reward rose from 0.650 in epoch 1 to 0.699 in epoch 2. Answers grew longer (about 240 → 290 tokens) as the model reasoned more before writing SQL.

  ![GRPO training curves](bench/charts/grpo_training.png)

### Serving: vLLM 0.35 vs SGLang 1.0

Setup: the merged model (adapter folded into the base) on one H100, 256 BIRD dev prompts, greedy decoding, up to 1,024 output tokens.

| Concurrent requests | vLLM output tok/s | SGLang output tok/s | vLLM p50 latency | SGLang p50 latency |
| --- | --- | --- | --- | --- |
| 1 | 229 | 236 | 1.17 s | 1.11 s |
| 8 | 1,574 | 1,483 | 1.31 s | 1.40 s |
| 32 | 4,487 | 3,382 | 1.73 s | 2.19 s |
| 64 | 5,729 | 5,358 | 2.27 s | 2.75 s |

With one user, SGLang is slightly faster: 4.2 ms per output token against 4.4 ms. Under load, vLLM pulls ahead, most clearly at 32 concurrent requests (+33% throughput). Both engines served every request without error. Their accuracy on the 256 prompts was the same within noise (52.7% vs 53.9%).

![Serving throughput and latency](bench/charts/serving.png)

## Run it yourself

The stack is two containers. vLLM serves the base model with this project's LoRA adapter under the name `sql-r1-mini`. An MCP server in front of it gives an agent two tools:

- `list_databases`: lists the databases it can query.
- `ask_database(question, db_id, evidence="")`: has the trained model write SQL, runs that SQL read-only with a timeout, and returns the rows.

The agent handles the conversation; the small model only writes SQL.

### 1. Databases

Point `SQLR1_DB_DIR` at a folder of SQLite files. Two layouts work: BIRD's (`<db_id>/<db_id>.sqlite`) or plain `*.sqlite` files. The folder is mounted read-only. To use the 11 BIRD dev databases (about 1.5 GB):

```bash
wget https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip   # server is in Beijing; can be slow
unzip dev.zip
cd dev_20240627 && unzip dev_databases.zip && cd ..          # the databases are a zip inside the zip
export SQLR1_DB_DIR=$PWD/dev_20240627/dev_databases
```

### 2. Start the stack (Docker + NVIDIA GPU)

You need Docker with GPU access: the NVIDIA Container Toolkit on Linux, or Docker Desktop with the WSL 2 backend on Windows.

| GPU | Command | What runs |
| --- | --- | --- |
| 16 GB or more | `make up` | `Qwen/Qwen3-4B-Instruct-2507` (bf16) + the adapter from Hugging Face, 8,192-token context. The first start downloads ~8 GB. |
| 6 GB (tested on an RTX 2060) | `make up-small` | A 4-bit GPTQ copy of the base model (`vllm/Qwen3-4B-Instruct-2507-GPTQ-Int4`) + the adapter, 4,096-token context. The weights (~3.7 GB) are downloaded first into `./models`, with resume. |

Without `make`, run `docker compose up --build -d`, or for the small setup `bash scripts/fetch_small_gpu_models.sh`, then `docker compose -f compose.yaml -f compose.small-gpu.yaml up --build -d`.

Before you use the 6 GB setup:

- The accuracy numbers above were measured in bf16. The 4-bit setup was not measured, so treat it as a demo.
- Each answer takes 6–14 s on the RTX 2060, against about 1 s on an H100.
- Close games and other GPU-heavy apps first. The comments in [compose.small-gpu.yaml](compose.small-gpu.yaml) explain each memory setting.

The MCP server starts once vLLM reports healthy. To check both:

```bash
docker compose ps              # both services: running (healthy)
curl -s localhost:8000/v1/models   # lists sql-r1-mini
```

Both ports are bound to `127.0.0.1` because neither service has authentication. Stop everything with `make down` (or `docker compose down`).

### 3. Connect an agent

The MCP endpoint is `http://127.0.0.1:8100/mcp`. In Claude Code:

```bash
claude mcp add --transport http sql-r1-mini http://127.0.0.1:8100/mcp
```

Then ask something like *"Using sql-r1-mini, which city in the schools database has the highest average SAT math score?"*. A call to `ask_database` returns JSON like this (a real response from the RTX 2060 setup; the model's reasoning text is left out):

```json
{
  "db_id": "schools",
  "question": "Which city has the highest average SAT math score?",
  "sql": "SELECT city\nFROM schools\nWHERE sat_math IS NOT NULL\nGROUP BY city\nORDER BY AVG(sat_math) DESC\nLIMIT 1;",
  "error": null,
  "columns": ["city"],
  "rows": [["Oakland"]],
  "row_count": 1,
  "truncated": false,
  "latency_ms": {"generate": 14102.2, "execute": 8.0}
}
```

Errors come back as data, not exceptions, so the agent can read them and retry. That covers bad SQL, a timeout, an unknown database, or the model server being down. Results are capped at 50 rows (`truncated: true` when cut).

### Without Docker

```bash
pip install -e ".[serve]"
vllm serve Qwen/Qwen3-4B-Instruct-2507 --enable-lora \
    --lora-modules sql-r1-mini=Lelouch404/sql-r1-mini-qwen3-4b --max-lora-rank 32
# in another shell; stdio transport, for clients that launch the server themselves:
claude mcp add sql-r1-mini -e SQLR1_DB_DIR=$SQLR1_DB_DIR -e SQLR1_MODEL=sql-r1-mini \
    -- python mcp_server/server.py
```

`python mcp_server/server.py --http --port 8100` serves over HTTP instead. `SQLR1_LLM_URL` points the MCP server at any OpenAI-compatible endpoint; the default is `http://localhost:8000/v1`.

### Tests (CPU only, no GPU or BIRD data needed)

```bash
pip install -e ".[dev,serve]"
pytest -q
```

The tests build tiny SQLite databases and use a fake model. CI runs the same suite on every push.

### Retraining

Training ran on a single H100 80 GB pod. [scripts/setup_pod.sh](scripts/setup_pod.sh) installs the environments and downloads Qwen and BIRD. After that, the pipeline is:

1. `make data`: filter and split BIRD train.
2. `python -m sqlr1.rollout_filter rollout`, then `python -m sqlr1.rollout_filter filter`: sample 8 answers per training question, then keep the questions with 1–7 correct.
3. `make grpo`: train (about 3 h 45 min).
4. `make eval MODEL=...`: evaluate.

[docs/SYSTEM.md](docs/SYSTEM.md) explains each stage and the design decisions behind it.

## Stack

PyTorch · Hugging Face Transformers, TRL, PEFT (LoRA) · vLLM · SGLang · SQLite · FastMCP · Docker · GitHub Actions · Trackio

## Roadmap

- [x] Data loading, schema prompts, sandboxed SQL execution, reward + tests
- [x] Baseline evaluation on BIRD dev
- [x] LoRA SFT (lost to base; documented above)
- [x] GRPO training run
- [x] vLLM vs SGLang serving benchmark
- [x] MCP server
- [x] Docker image and CI (also runs on a 6 GB RTX 2060: `make up-small`)
- [x] Publish LoRA adapter on Hugging Face
- [ ] Demo recording

## Acknowledgments

- [BIRD benchmark](https://bird-bench.github.io)
- [Arctic-Text2SQL-R1](https://arxiv.org/abs/2505.20315) (Snowflake AI Research)
- [DeepSeekMath](https://arxiv.org/abs/2402.03300), which introduced GRPO
