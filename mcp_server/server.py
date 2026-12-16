"""MCP server: lets an agent (Claude Code, an IDE, ...) query SQLite databases with sql-r1-mini.

    SQLR1_DB_DIR=/root/bird/dev_20240627/dev_databases python mcp_server/server.py        # stdio
    SQLR1_DB_DIR=... python mcp_server/server.py --http --port 8100                        # HTTP

Settings (environment variables):
    SQLR1_DB_DIR   folder of databases: BIRD layout (<db_id>/<db_id>.sqlite) or *.sqlite files
    SQLR1_LLM_URL  OpenAI-compatible endpoint serving the model (default http://localhost:8000/v1),
                   e.g. `vllm serve /workspace/models/sql-r1-mini-merged`
    SQLR1_MODEL    model name on that endpoint (default: the first one it lists)

The agent does the conversation; the small trained model writes the SQL; the read-only,
time-limited executor is the safety layer between both models and the database.
"""

from __future__ import annotations

import argparse
import os

from fastmcp import FastMCP

from sqlr1.ask import MAX_ROWS, ask, find_databases, table_names

DB_DIR = os.environ.get("SQLR1_DB_DIR", "data/databases")
LLM_URL = os.environ.get("SQLR1_LLM_URL", "http://localhost:8000/v1")
MODEL = os.environ.get("SQLR1_MODEL")
MAX_TOKENS = 1024  # what the model was trained and evaluated with

mcp = FastMCP(
    "sql-r1-mini",
    instructions=(
        "Answers questions about SQLite databases with a small model trained for text-to-SQL. "
        "Call list_databases first, then ask_database with one concrete question. Put any "
        "domain knowledge the question needs (definitions, formulas, value spellings) in "
        "`evidence`. Queries are read-only; at most 50 rows come back."
    ),
)


def openai_generate(messages: list[dict]) -> str:
    """Greedy completion from the OpenAI-compatible server, same settings as eval."""
    from openai import OpenAI

    client = OpenAI(base_url=LLM_URL, api_key=os.environ.get("SQLR1_LLM_KEY", "none"))
    model = MODEL or client.models.list().data[0].id
    reply = client.chat.completions.create(model=model, messages=messages, temperature=0.0,
                                           max_tokens=MAX_TOKENS)
    return reply.choices[0].message.content or ""


# Swappable so tests can run the real MCP tools against a fake model.
GENERATE = openai_generate


@mcp.tool
def list_databases() -> list[dict]:
    """List the databases this server can query, with their table names."""
    return [{"db_id": db_id, "tables": table_names(path)}
            for db_id, path in find_databases(DB_DIR).items()]


@mcp.tool
def ask_database(question: str, db_id: str, evidence: str = "") -> dict:
    """Answer a natural-language question about one database.

    Returns the generated SQL, the model's short reasoning, column names, up to 50 rows,
    whether rows were cut off, latency, and `error` (null on success). On an error, rephrase
    the question or add evidence and call again.
    """
    return ask(question, db_id, find_databases(DB_DIR), GENERATE, evidence=evidence,
               max_rows=MAX_ROWS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--http", action="store_true", help="serve over HTTP instead of stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8100)
    args = ap.parse_args()
    if args.http:
        mcp.run(transport="http", host=args.host, port=args.port)
    else:
        mcp.run()  # stdio: the client starts this process and talks over stdin/stdout


if __name__ == "__main__":
    main()
