# sql-r1-mini

**Text-to-SQL with reinforcement learning.** A small open model (Qwen3-4B) is post-trained to turn natural-language questions into SQL. It uses LoRA fine-tuning and then GRPO, with a reward that comes from actually running the generated SQL against real databases. The trained model is then served with vLLM, benchmarked against SGLang, and exposed as an MCP tool that AI agents can call.

> **Status: in progress (Dec 2026).** Training, evaluation and serving code is landing this week. Results will be added below as they come in.

## Why

Most text-to-SQL fine-tuning teaches a model to copy one reference query. This project rewards the model for any query that **returns the right rows**, and teaches it to learn from its own mistakes. The approach follows [Arctic-Text2SQL-R1](https://arxiv.org/abs/2505.20315), which showed that a simple execution-based reward is enough for strong results on the BIRD benchmark.

## How it works

```mermaid
flowchart LR
    A[BIRD train<br/>filtered] --> B[LoRA SFT]
    B --> C[GRPO trainer<br/>TRL]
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
- **Training:** LoRA SFT on BIRD train, then GRPO (group-relative advantages, small KL penalty) using Hugging Face TRL, with vLLM generating rollouts.
- **Evaluation:** execution accuracy on BIRD dev, overall and by difficulty. Dev is never used for training or checkpoint selection.
- **Serving:** vLLM with LoRA adapters and prefix caching. Database schemas repeat across requests, so this workload is a natural fit for prefix caching.
- **Benchmark:** vLLM vs SGLang, with prefix caching on and off, at 1 / 8 / 32 / 64 concurrent users (throughput, time to first token, p99 latency).
- **Agent interface:** an MCP server with an `ask_database` tool. It generates the SQL, runs it read-only, and returns the rows.

## Results

| Model | BIRD-dev execution accuracy |
| --- | --- |
| Qwen3-4B-Instruct (base) | coming soon |
| + LoRA SFT | coming soon |
| + GRPO | coming soon |

Serving benchmark charts will go here.

## Stack

PyTorch · Hugging Face Transformers, TRL, PEFT (LoRA) · vLLM · SGLang · SQLite · FastMCP · Docker · GitHub Actions · Weights & Biases

## Roadmap

- [ ] Data loading, schema prompts, sandboxed SQL execution, reward + tests
- [ ] Baseline evaluation on BIRD dev
- [ ] LoRA SFT
- [ ] GRPO training run
- [ ] vLLM vs SGLang serving benchmark
- [ ] MCP server
- [ ] Docker image and CI
- [ ] Publish LoRA adapter on Hugging Face

## Acknowledgments

- [BIRD benchmark](https://bird-bench.github.io)
- [Arctic-Text2SQL-R1](https://arxiv.org/abs/2505.20315) (Snowflake AI Research)
- [DeepSeekMath](https://arxiv.org/abs/2402.03300), which introduced GRPO
