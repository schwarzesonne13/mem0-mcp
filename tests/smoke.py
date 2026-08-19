"""End-to-end smoke test against a running server + Qdrant + embedder.

Prereqs: Qdrant up (docker compose up -d qdrant), a valid .env (LLM/embedder
keys), and the server running (uv run -m mcp_mem0).

Run:
    uv run python tests/smoke.py
    # or point at another host:
    MCP_URL=http://localhost:8080/mcp uv run python tests/smoke.py

It exercises add/search/update/delete against a collection, then verifies that
two separate clients sharing the same collection name see each other's memories,
while different collection names stay isolated.
"""

from __future__ import annotations

import asyncio
import os

from fastmcp import Client
from fastmcp.client.transports import StreamableHttpTransport

MCP_URL = os.environ.get("MCP_URL", "http://localhost:8080/mcp")
# The header now carries the *collection name*.
HEADER = os.environ.get("MEM0_COLLECTION_HEADER", "X-Collection")


def _client(collection: str) -> Client:
    return Client(StreamableHttpTransport(MCP_URL, headers={HEADER: collection}))


def _result(call) -> object:
    # fastmcp returns a CallToolResult; prefer structured data when present.
    return getattr(call, "data", None) if getattr(call, "data", None) is not None else call.structured_content


async def crud_cycle(collection: str, user_id: str, fact: str) -> None:
    async with _client(collection) as c:
        added = _result(await c.call_tool("add_memory", {"messages": fact, "user_id": user_id}))
        print(f"[{collection}] add ->", added)

        found = _result(await c.call_tool("search_memory", {"query": fact, "user_id": user_id}))
        print(f"[{collection}] search ->", found)
        results = (found or {}).get("results", [])
        assert results, f"[{collection}] expected search hits for its own memory"
        mem_id = results[0]["id"]

        updated = _result(
            await c.call_tool("update_memory", {"memory_id": mem_id, "text": fact + " (updated)"})
        )
        print(f"[{collection}] update ->", updated)

        listed = _result(await c.call_tool("list_memories", {"user_id": user_id}))
        assert (listed or {}).get("results"), f"[{collection}] list should be non-empty"

        deleted = _result(await c.call_tool("delete_memory", {"memory_id": mem_id}))
        print(f"[{collection}] delete ->", deleted)


async def assert_sharing() -> None:
    """Two independent clients on the SAME collection name share memories."""
    collection, user_id = "shared_room", "u1"
    fact = "The launch date is May 3rd"
    async with _client(collection) as writer:  # client A
        added = _result(await writer.call_tool("add_memory", {"messages": fact, "user_id": user_id}))
        mem_id = added["results"][0]["id"]
    async with _client(collection) as reader:  # client B, separate connection
        found = _result(await reader.call_tool("search_memory", {"query": "launch date", "user_id": user_id}))
        hits = (found or {}).get("results", [])
        assert hits, "client B should see client A's memory in the shared collection"
        await reader.call_tool("delete_memory", {"memory_id": mem_id})
    print("[sharing] second client sees the first client's memory -> OK")


async def assert_optional_scope() -> None:
    """Search/list without a user_id span the whole collection (all users)."""
    collection = "mixed"
    async with _client(collection) as c:
        a = _result(await c.call_tool("add_memory", {"messages": "Alice loves hiking", "user_id": "alice"}))
        b = _result(await c.call_tool("add_memory", {"messages": "Bob loves sailing", "user_id": "bob"}))
        ids = [a["results"][0]["id"], b["results"][0]["id"]]

        # No user_id -> should see BOTH users' memories.
        listed = _result(await c.call_tool("list_memories", {}))
        users_seen = {r["memory"].split()[0] for r in (listed or {}).get("results", [])}
        assert {"Alice", "Bob"} <= users_seen, f"unscoped list missed users: {users_seen}"

        found = _result(await c.call_tool("search_memory", {"query": "loves sailing"}))
        assert (found or {}).get("results"), "unscoped search should find Bob's memory"

        for mem_id in ids:
            await c.call_tool("delete_memory", {"memory_id": mem_id})
    print("[optional-scope] unscoped search/list sees all users in the collection -> OK")


async def assert_isolation() -> None:
    """Different collection names stay isolated."""
    async with _client("team_a") as a:
        await a.call_tool("add_memory", {"messages": "The user studies orbital mechanics", "user_id": "u1"})
    async with _client("team_b") as b:
        found = _result(await b.call_tool("search_memory", {"query": "orbital mechanics", "user_id": "u1"}))
        hits = (found or {}).get("results", [])
        assert not hits, f"cross-collection leak: team_b saw {hits}"
    print("[isolation] team_b cannot see team_a's memories -> OK")


async def main() -> None:
    await crud_cycle("acme", "u1", "The user prefers tea over coffee")
    await assert_sharing()
    await assert_optional_scope()
    await assert_isolation()
    print("\nSMOKE OK")


if __name__ == "__main__":
    asyncio.run(main())
