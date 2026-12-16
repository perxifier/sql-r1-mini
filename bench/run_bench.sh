#!/usr/bin/env bash
# Serving benchmark: the same merged model behind vLLM, then SGLang, same prompts and load.
#   bash bench/run_bench.sh                        # full: 256 dev prompts, concurrency 1 8 32 64
#   N=20 CONC="1 8" bash bench/run_bench.sh        # smoke test
# Each engine runs in its own venv (never mixed); the client runs in the train venv.
# Results: bench/results/serve_vllm.json, serve_sglang.json. Server logs: /workspace/logs/.
set -euo pipefail

MODEL=${MODEL:-/workspace/models/sql-r1-mini-merged}
N=${N:-256}
CONC=${CONC:-"1 8 32 64"}
MEM=0.85                 # same GPU memory share for both engines
REPO=$(cd "$(dirname "$0")/.." && pwd)
CLIENT=/workspace/.venv-train/bin/python
cd "$REPO"

wait_healthy() {  # $1 = url, $2 = server pid
  for _ in $(seq 1 180); do                       # up to 15 min (first start compiles kernels)
    curl -sf "$1/health" >/dev/null && return 0
    kill -0 "$2" 2>/dev/null || { echo "server died during startup"; return 1; }
    sleep 5
  done
  echo "server not healthy after 15 min"; return 1
}

stop_server() {  # kill the server's whole process group, then wait for the GPU to be free
  kill -- -"$1" 2>/dev/null || true
  for _ in $(seq 1 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$used" -lt 2000 ] && return 0
    sleep 2
  done
  echo "warning: GPU memory still in use after stopping the server"
}

bench_engine() {  # $1 = name, $2 = port, $3 = version, rest = server command
  local name=$1 port=$2 version=$3; shift 3
  echo "=== $name ($version) $(date -u +%T)"
  setsid "$@" > "/workspace/logs/serve_${name}.log" 2>&1 &
  local pid=$!
  trap 'stop_server '"$pid" EXIT
  wait_healthy "http://localhost:$port" "$pid"
  # shellcheck disable=SC2086
  "$CLIENT" bench/serve_bench.py --engine "$name" --engine-version "$version" \
      --url "http://localhost:$port" --n "$N" --concurrency $CONC
  stop_server "$pid"
  trap - EXIT
}

VLLM_V=$(grep -i '^vllm==' env/train-lock.txt | cut -d= -f3)
SGL_V=$(grep -i '^sglang==' env/sglang-lock.txt | cut -d= -f3)

bench_engine vllm 8000 "$VLLM_V" \
  /workspace/.venv-train/bin/vllm serve "$MODEL" --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization "$MEM" --seed 0

bench_engine sglang 30000 "$SGL_V" \
  /workspace/.venv-sglang/bin/python -m sglang.launch_server --model-path "$MODEL" \
  --port 30000 --context-length 8192 --mem-fraction-static "$MEM"

echo "done $(date -u +%T)"
