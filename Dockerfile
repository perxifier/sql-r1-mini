# MCP server image: CPU only. The model runs in the separate `vllm` service (compose.yaml).
#   docker build -t sql-r1-mini-mcp .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, pinned to the versions the tests ran with, so a code change
# doesn't re-download them (Docker reuses this layer).
RUN pip install "fastmcp==4.2.10" "openai==3.71.0"

# The package itself has no runtime dependencies of its own (stdlib only).
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-deps .
COPY mcp_server ./mcp_server

# Never run as root: the server only needs to read the mounted databases.
RUN useradd --create-home --uid 10001 app
USER app

ENV SQLR1_DB_DIR=/data/databases \
    SQLR1_LLM_URL=http://vllm:8000/v1 \
    SQLR1_MODEL=sql-r1-mini

EXPOSE 8100
HEALTHCHECK --interval=15s --timeout=3s --retries=5 \
    CMD python -c "import socket; socket.create_connection(('127.0.0.1', 8100), 2)"

CMD ["python", "mcp_server/server.py", "--http", "--host", "0.0.0.0", "--port", "8100"]
