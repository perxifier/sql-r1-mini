---
base_model: Qwen/Qwen3-4B-Instruct-2507
library_name: peft
license: apache-2.0
language: en
pipeline_tag: text-generation
tags:
  - text-to-sql
  - sql
  - grpo
  - reinforcement-learning
  - lora
  - bird
datasets:
  - birdsql/bird
---

# sql-r1-mini: Qwen3-4B text-to-SQL, trained with GRPO

A LoRA adapter for [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
that turns a question plus a SQLite schema into a SQL query. It was trained with GRPO
(reinforcement learning) using a reward that **runs the generated SQL** and checks whether it
returns the same rows as the reference query. There was no supervised fine-tuning step.

Code, configs and every result file: [github.com/perxifier/sql-r1-mini](https://github.com/perxifier/sql-r1-mini)

## Results on BIRD dev

1,534 questions, greedy decoding, up to 1,024 new tokens, execution accuracy (the set of
returned rows must match the reference query's).

| | Base Qwen3-4B-Instruct-2507 | + this adapter |
|---|---|---|
| **Overall** | 60.6% | **62.7%** |
| Simple (925) | 67.9% | 69.5% |
| Moderate (464) | 50.0% | 53.2% |
| Challenging (145) | 48.3% | 49.7% |
| Query executes without error | 95.4% | 97.1% |

Compared per question: 105 questions went from wrong to right and 73 from right to wrong
(two-sided sign test p = 0.020). The gain overall is statistically significant; the gains
within each difficulty level are not, taken alone. The checkpoint (step 250 of 290) was chosen
on a 300-question holdout split from BIRD train. BIRD dev was evaluated once, for this table.

For comparison, supervised fine-tuning on the gold SQL alone (no reasoning in the targets)
*lowered* dev accuracy to 56.6%, because it taught the model to answer without reasoning.

## How to use

The adapter was trained with one prompt format. Use the same format, or accuracy will drop.

```python
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

SYSTEM = ("You are an expert data analyst who writes correct SQLite queries. "
          "Use only the tables and columns in the given schema.")
INSTRUCTION = ("Think briefly step by step, then give exactly one SQLite query that answers "
               "the question, in a ```sql code block.")

def messages(schema: str, question: str, evidence: str = "") -> list[dict]:
    user = f"Database schema:\n{schema}\n\n"
    if evidence:
        user += f"External knowledge: {evidence}\n\n"
    user += f"Question: {question}\n\n{INSTRUCTION}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

llm = LLM("Qwen/Qwen3-4B-Instruct-2507", enable_lora=True, max_lora_rank=32, max_model_len=8192)
out = llm.chat(messages(schema, question), SamplingParams(temperature=0.0, max_tokens=1024),
               lora_request=LoRARequest("sql-r1-mini", 1, "Lelouch404/sql-r1-mini-qwen3-4b"))
answer = out[0].outputs[0].text   # reasoning, then the query in the last ```sql block
```

`schema` is the `CREATE TABLE` statements followed by 3 sample rows per table, with cell
values cut to 40 characters (see `src/sqlr1/schema.py` in the repo). Take the SQL from the
**last** ```sql block of the answer. Leave room for the reasoning: answers are about
300 tokens on average, and a limit of 768 cut off roughly 1% of them.

With PEFT instead: `PeftModel.from_pretrained(base_model, "Lelouch404/sql-r1-mini-qwen3-4b")`.

## Training

- **Start:** the base instruct model with a fresh LoRA adapter (r 32, alpha 64, all linear
  layers, 66M trainable parameters = 1.6%).
- **Reward:** 1.0 if the query returns the same set of rows as the reference, 0.1 if it runs
  but returns different rows, 0.0 for no SQL, an error or a timeout (5 s). Queries run
  read-only.
- **Data:** BIRD train (69 databases) minus a 300-question holdout and minus prompts longer
  than 4,096 tokens. Before training, the base model answered each question 8 times; only
  the 1,156 questions it got right 1 to 7 times were kept (16%). Questions it always or never
  solves give GRPO no learning signal.
- **GRPO (TRL 1.20):** 8 answers per question, 8 questions per step, 290 steps (2 epochs),
  learning rate 1e-5 (constant after 10 warmup steps), KL coefficient 0.001,
  temperature 1.0, up to 1,024 tokens per answer. One H100, 3 h 45 min.

## Limitations

- SQLite only, and trained only on BIRD's databases and question style.
- The model reasons before answering, so each query costs about 300 tokens of output.
- Execution accuracy checks the returned rows, not whether the query is the best one.
  BIRD's reference queries contain some errors, which affects both training and the score.
- Prompts with very wide schemas (over about 4,000 tokens) were not seen in training.

## License

The adapter is released under Apache 2.0, the license of the base model. BIRD is distributed
under CC BY-SA 4.0.
