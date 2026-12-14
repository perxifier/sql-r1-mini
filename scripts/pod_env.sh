# Pod shell environment. setup_pod.sh adds `source <this file>` to ~/.bashrc.
# On RunPod only /workspace survives a restart, so every cache, interpreter and secret lives there.
export HF_HOME=/workspace/.cache/huggingface        # model downloads + the HF login token
export UV_CACHE_DIR=/workspace/.cache/uv
export UV_PYTHON_INSTALL_DIR=/workspace/.uv/python  # venvs point at this interpreter
export PATH="$HOME/.local/bin:$PATH"                # where the uv installer puts uv

# Secrets stay out of git. Create once:
#   echo 'export SOME_API_KEY=...' > /workspace/.secrets.env && chmod 600 /workspace/.secrets.env
# (Nothing needs it today: HF keeps its own token under HF_HOME, and Trackio uses that.)
if [ -f /workspace/.secrets.env ]; then
  source /workspace/.secrets.env
fi
