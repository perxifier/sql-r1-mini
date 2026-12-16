# Local-disk copy made by setup_pod.sh (master copy: /workspace/data/bird). SQL must run on
# local disk: on the network volume, cold page reads turn fast queries into timeouts.
BIRD ?= /root/bird
OUT  ?= /workspace/data/processed
MODEL ?= /workspace/models/qwen3-4b

.PHONY: data test lint eval sft grpo bench mcp up up-small down

data:
	python -m sqlr1.data --bird-dir $(BIRD) --out-dir $(OUT) --tokenizer $(MODEL) $(ARGS)

test:
	pytest -q

lint:
	ruff check .

# Targets below are filled in on the pod (Day 1 prompts 2-4, Day 2-3).
eval:
	python -m sqlr1.eval --model $(MODEL) $(ARGS)

sft:
	python -m sqlr1.train_sft --config configs/sft.yaml $(ARGS)

grpo:
	python -m sqlr1.train_grpo --config configs/grpo.yaml $(ARGS)

bench:
	bash bench/run_bench.sh

mcp:
	python mcp_server/server.py

# vLLM (GPU) + MCP server. Set SQLR1_DB_DIR to a folder of SQLite databases.
up:
	docker compose up --build -d

# 6 GB consumer GPU (RTX 2060): 4-bit base from ./models, see compose.small-gpu.yaml
up-small:
	bash scripts/fetch_small_gpu_models.sh
	docker compose -f compose.yaml -f compose.small-gpu.yaml up --build -d

down:
	docker compose down
