"""The MCP tools end to end through FastMCP's in-memory client (real protocol, fake model)."""

import asyncio
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mcp_server"))
fastmcp = pytest.importorskip("fastmcp")  # the `serve` extra; skipped where it isn't installed

import server  # noqa: E402
from fastmcp.client import Client  # noqa: E402


@pytest.fixture
def mcp(db_path, monkeypatch):
    monkeypatch.setattr(server, "DB_DIR", str(Path(db_path).parent))
    monkeypatch.setattr(server, "GENERATE", lambda messages: (
        "Count the rows.\n```sql\nSELECT COUNT(*) AS n FROM schools\n```"))
    return server.mcp


def call(mcp, tool: str, args: dict | None = None):
    async def go():
        async with Client(mcp) as client:
            return await client.call_tool(tool, args or {})
    return asyncio.run(go())


def test_server_exposes_exactly_the_two_tools(mcp):
    async def names():
        async with Client(mcp) as client:
            return sorted(t.name for t in await client.list_tools())
    assert asyncio.run(names()) == ["ask_database", "list_databases"]


def test_list_databases_over_mcp(mcp):
    result = call(mcp, "list_databases")
    assert result.data == [{"db_id": "schools", "tables": ["empty_table", "notes", "schools"]}]


def test_ask_database_over_mcp(mcp):
    out = call(mcp, "ask_database", {"question": "How many schools?", "db_id": "schools"}).data
    assert out["error"] is None
    assert out["sql"] == "SELECT COUNT(*) AS n FROM schools"
    assert out["columns"] == ["n"] and out["rows"] == [[4]]


def test_unknown_database_comes_back_as_data_not_a_protocol_error(mcp):
    out = call(mcp, "ask_database", {"question": "q", "db_id": "missing"}).data
    assert out["available"] == ["schools"]
