#!/usr/bin/env bash
# Download the weights compose.small-gpu.yaml serves into ./models, on the host.
#
#   bash scripts/fetch_small_gpu_models.sh
#
# Why not let vLLM download them inside the container: on a flaky connection Docker's network
# drops long transfers and the Hugging Face client can hang forever on a dead socket. curl -C -
# resumes a partial file, and the loop retries until every byte is there. Safe to re-run.
set -euo pipefail

fetch() {  # fetch <repo> <file> <dest_dir>
    local url="https://huggingface.co/$1/resolve/main/$2" out="$3/$2"
    mkdir -p "$3"
    for attempt in $(seq 1 50); do
        # -C - resumes; --speed-limit/--speed-time abort a transfer stuck below 10 KB/s for 60 s
        if curl -fL --retry 3 -C - --speed-limit 10240 --speed-time 60 -o "$out" "$url"; then
            echo "ok  $out ($(wc -c < "$out") bytes)"
            return 0
        fi
        echo "retry $attempt: $out ($(wc -c < "$out" 2>/dev/null || echo 0) bytes so far)"
        sleep 5
    done
    echo "FAILED $out" >&2
    return 1
}

BASE=vllm/Qwen3-4B-Instruct-2507-GPTQ-Int4
BASE_DIR=models/qwen3-4b-instruct-2507-gptq-int4
for f in config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json \
         merges.txt special_tokens_map.json added_tokens.json chat_template.jinja recipe.yaml \
         model.safetensors; do
    fetch "$BASE" "$f" "$BASE_DIR"
done

ADAPTER=Lelouch404/sql-r1-mini-qwen3-4b
ADAPTER_DIR=models/sql-r1-mini-lora
for f in adapter_config.json adapter_model.safetensors; do
    fetch "$ADAPTER" "$f" "$ADAPTER_DIR"
done

# Sizes published by the Hub; a mismatch means a truncated or corrupted download.
check() {
    local got; got=$(wc -c < "$1")
    if [ "$got" -ne "$2" ]; then echo "SIZE MISMATCH $1: $got != $2" >&2; exit 1; fi
}
check "$BASE_DIR/model.safetensors" 3429751984
check "$ADAPTER_DIR/adapter_model.safetensors" 264308896
echo "all files present"
