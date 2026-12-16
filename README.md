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
