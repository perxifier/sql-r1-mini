#!/usr/bin/env bash
# One-time pod bootstrap: tools, the two venvs, Qwen weights, BIRD train + dev.
# Safe to re-run; finished steps are skipped. Re-run it after every pod restart too,
# since RunPod wipes everything outside /workspace (~/.bashrc, uv, apt packages).
#
# Before the first run (manual):
#   1. RunPod: create a 150 GB network volume, then an H100 80GB pod on it, mounted at
#      /workspace, with a container disk of >= 50 GB (the BIRD databases are copied there,
#      31 GB). Add your SSH public key in RunPod settings. Connect VS Code Remote-SSH
#      with the "SSH over exposed TCP" address (the ssh.runpod.io proxy can't do VS Code).
#   2. On the pod:
#        cd /workspace && git clone https://github.com/perxifier/sql-r1-mini
#        git -C sql-r1-mini config user.name "..."     # repo-local: survives restarts,
#        git -C sql-r1-mini config user.email "..."    # unlike --global (~/.gitconfig)
#   3. Run this script in tmux (the downloads take a while):
#        mkdir -p /workspace/logs && tmux new -s setup
#        bash /workspace/sql-r1-mini/scripts/setup_pod.sh 2>&1 | tee /workspace/logs/setup_pod.log
#      Detach with Ctrl-b d. Watch with: tail -f /workspace/logs/setup_pod.log
#   4. Afterwards, once: `hf auth login` with a Write token (kept under /workspace).
#      Trackio (experiment tracking) uses that same login; no other key is needed.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$REPO/scripts/pod_env.sh"

WS=/workspace
TRAIN_PY=$WS/.venv-train/bin/python
SGLANG_PY=$WS/.venv-sglang/bin/python
MODEL_ID=Qwen/Qwen3-4B-Instruct-2507
MODEL_DIR=$WS/models/qwen3-4b
BIRD_DIR=$WS/data/bird            # master copy on the network volume (permanent)
LOCAL_BIRD=/root/bird             # fast copy on the container disk (wiped with the pod)
BIRD_URL=https://bird-bench.oss-cn-beijing.aliyuncs.com

step() { echo; echo "=== $* ==="; }

step "system tools"
missing=""
for tool in tmux unzip wget rsync; do
  command -v "$tool" >/dev/null || missing="$missing $tool"
done
if [ -n "$missing" ]; then
  apt-get update -qq && apt-get install -y -qq $missing
fi
mkdir -p $WS/models $WS/data/bird $WS/data/processed $WS/ckpt $WS/logs
grep -qF "scripts/pod_env.sh" ~/.bashrc 2>/dev/null \
  || echo "source $REPO/scripts/pod_env.sh" >> ~/.bashrc
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
df -h $WS

step "train env: $WS/.venv-train (vLLM, TRL, PEFT + this repo)"
# The [train] extra uses trl[vllm], which pins a vLLM version that TRL's GRPO supports.
[ -x "$TRAIN_PY" ] || uv venv $WS/.venv-train --python 3.12
uv pip install --python "$TRAIN_PY" -e "$REPO[train,serve,dev]"

step "SGLang env: $WS/.venv-sglang (serving benchmark only)"
# Separate venv because SGLang and vLLM each pin their own torch. Never mix the two.
[ -x "$SGLANG_PY" ] || uv venv $WS/.venv-sglang --python 3.12
if ! uv pip install --python "$SGLANG_PY" "sglang[all]"; then
  echo "WARN: SGLang install failed. Only the serving benchmark needs it; fix it later."
fi

step "model: $MODEL_ID -> $MODEL_DIR (~8 GB)"
$WS/.venv-train/bin/hf download "$MODEL_ID" --local-dir "$MODEL_DIR"

fetch_bird() {  # $1 = train | dev
  local split=$1 inner
  if find "$BIRD_DIR" -type d -name "${split}_databases" | grep -q .; then
    echo "BIRD $split: already unpacked"
    return
  fi
  wget -c --progress=dot:giga -O "$BIRD_DIR/$split.zip" "$BIRD_URL/$split.zip"
  unzip -q -o "$BIRD_DIR/$split.zip" -d "$BIRD_DIR"
  # KNOW THIS: the SQLite files are a zip inside the zip (<split>_databases.zip).
  inner=$(find "$BIRD_DIR" -name "${split}_databases.zip" -not -path '*__MACOSX*' | head -n1)
  if [ -n "$inner" ]; then
    unzip -q -o "$inner" -d "$(dirname "$inner")"
    rm "$inner"
  fi
  find "$BIRD_DIR" -type d -name __MACOSX -prune -exec rm -rf {} +
  rm "$BIRD_DIR/$split.zip"
}

step "BIRD dev + train -> $BIRD_DIR (train is several GB; the server is in Beijing, can be slow)"
fetch_bird dev
fetch_bird train

step "BIRD -> $LOCAL_BIRD (local disk copy; data, eval and GRPO read the databases from here)"
# KNOW THIS: SQLite reads scattered 4 KB pages. On the network volume each cold read is a
# network round trip, so heavy gold queries (2-4 s on local disk) blew the 5 s timeout and
# were dropped as "slow". A timeout must measure the query, not the storage, so every
# SQL execution reads this local copy. rsync skips files that are already there.
need_kb=$(du -sk "$BIRD_DIR" | cut -f1)
free_kb=$(df -k --output=avail /root | tail -1)
if [ ! -d "$LOCAL_BIRD" ] && [ "$free_kb" -lt "$need_kb" ]; then
  echo "container disk too small: need $((need_kb / 1048576)) GB free under /root," \
       "have $((free_kb / 1048576)) GB. Create the pod with a bigger container disk (>= 50 GB)."
  exit 1
fi
rsync -a "$BIRD_DIR/" "$LOCAL_BIRD/"
du -sh "$LOCAL_BIRD"

step "verify: every question's database file exists (local copy)"
"$TRAIN_PY" - "$LOCAL_BIRD" <<'EOF'
import json, sys
from pathlib import Path
from sqlr1.data import find_split

bird = Path(sys.argv[1])
for split in ("train", "dev"):
    json_path, db_root = find_split(bird, split)
    examples = json.loads(json_path.read_text(encoding="utf-8"))
    dbs = {e["db_id"] for e in examples}
    missing = sorted(d for d in dbs if not (db_root / d / f"{d}.sqlite").is_file())
    print(f"{split}: {len(examples)} questions, {len(dbs)} databases at {db_root}")
    if missing:
        sys.exit(f"{split}: missing .sqlite for {missing}. Delete {db_root} and re-run.")
EOF

step "GPU + library versions"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
"$TRAIN_PY" -c "
import torch, vllm, trl, peft, transformers
print('torch', torch.__version__, '| cuda', torch.cuda.is_available())
print('vllm', vllm.__version__, '| trl', trl.__version__, '| peft', peft.__version__,
      '| transformers', transformers.__version__)"

# Exact versions go into git, so the laptop knows which TRL/vLLM APIs the pod has.
mkdir -p "$REPO/env"
uv pip freeze --python "$TRAIN_PY" > "$REPO/env/train-lock.txt"
uv pip freeze --python "$SGLANG_PY" > "$REPO/env/sglang-lock.txt" || true

step "accounts"
if $WS/.venv-train/bin/hf auth whoami >/dev/null 2>&1; then
  echo "HF: logged in"
else
  echo "HF: not logged in -> hf auth login"
fi
if "$TRAIN_PY" -c "import trackio" 2>/dev/null; then
  echo "Trackio: installed (uses the HF login above)"
else
  echo "Trackio: missing -> uv pip install --python $TRAIN_PY trackio"
fi
if git -C "$REPO" config user.email >/dev/null; then
  echo "git: identity set"
else
  echo "git: no identity -> step 2 at the top of this script"
fi

echo
echo "Done. Open a new shell (or: source $REPO/scripts/pod_env.sh), then:"
echo "  source $WS/.venv-train/bin/activate"
echo "  make data OUT=$WS/data/smoke ARGS='--limit 20'   # smoke test first"
