"""Launch the real MCP HTTP server with an in-memory fake mem0 backend.

Lets the full HTTP + header-routing + tool path be exercised end-to-end without
Qdrant or any API key. Only the mem0/Qdrant vector layer is faked; everything
else (transport, client resolution, collection routing, tool wiring) is real.

    uv run python tests/run_fake_server.py
"""

from __future__ import annotations

import os
import uuid

from mcp_mem0 import server


class FakeMemory:
    """Minimal stand-in for mem0 AsyncMemory for one collection."""

    def __init__(self) -> None:
        self._store: dict[str, dict] = {}

    @staticmethod
    def _text(messages) -> str:
        if isinstance(messages, str):
            return messages
        if isinstance(messages, dict):
            return str(messages.get("content", messages))
        return " ".join(str(m.get("content", m)) for m in messages)

    async def add(self, messages, *, user_id=None, agent_id=None, run_id=None, metadata=None, infer=True):
        if user_id is None and agent_id is None and run_id is None:
            raise ValueError("At least one of user_id/agent_id/run_id required")
        mem_id = str(uuid.uuid4())
        self._store[mem_id] = {
            "id": mem_id,
            "memory": self._text(messages),
            "user_id": user_id,
            "agent_id": agent_id,
            "run_id": run_id,
            "metadata": metadata or {},
        }
        return {"results": [{"id": mem_id, "memory": self._store[mem_id]["memory"], "event": "ADD"}]}

    def _scope_ok(self, rec, filters) -> bool:
        for key in ("user_id", "agent_id", "run_id"):
            if key in filters and filters[key] != "*" and rec.get(key) != filters[key]:
                return False
        return True

    async def search(self, query, *, top_k=20, filters=None, threshold=0.1, **_):
        filters = filters or {}
        q = set(query.lower().split())
        out = []
        for rec in self._store.values():
            if not self._scope_ok(rec, filters):
                continue
            overlap = len(q & set(rec["memory"].lower().split()))
            if overlap:
                out.append({"id": rec["id"], "memory": rec["memory"], "score": float(overlap)})
        out.sort(key=lambda r: r["score"], reverse=True)
        return {"results": out[:top_k]}

    async def get(self, memory_id):
        rec = self._store.get(memory_id)
        return dict(rec) if rec else None

    async def get_all(self, *, filters=None, top_k=20, **_):
        filters = filters or {}
        out = [
            {"id": r["id"], "memory": r["memory"]}
            for r in self._store.values()
            if self._scope_ok(r, filters)
        ]
        return {"results": out[:top_k]}

    async def update(self, memory_id, text=None, metadata=None, data=None):
        if memory_id not in self._store:
            raise ValueError(f"Memory {memory_id} not found")
        if text is not None:
            self._store[memory_id]["memory"] = text
        if metadata is not None:
            self._store[memory_id]["metadata"].update(metadata)
        return {"message": "Memory updated successfully!"}

    async def delete(self, memory_id):
        self._store.pop(memory_id, None)
        return {"message": "Memory deleted successfully!"}

    async def delete_all(self, user_id=None, agent_id=None, run_id=None):
        filters = {k: v for k, v in {"user_id": user_id, "agent_id": agent_id, "run_id": run_id}.items() if v}
        ids = [i for i, r in self._store.items() if self._scope_ok(r, filters)]
        for i in ids:
            del self._store[i]
        return {"message": f"Deleted {len(ids)} memories"}

    async def history(self, memory_id):
        rec = self._store.get(memory_id)
        return [{"id": memory_id, "event": "ADD", "memory": rec["memory"]}] if rec else []


class FakeManager:
    def __init__(self) -> None:
        self._by_collection: dict[str, FakeMemory] = {}

    async def get_memory(self, name: str) -> FakeMemory:
        collection = server.settings.collection_name(name)
        return self._by_collection.setdefault(collection, FakeMemory())

    def collections(self) -> list[str]:
        return sorted(self._by_collection)


def main() -> None:
    # Swap the real manager for the in-memory fake (tools read the module global).
    server.manager = FakeManager()
    server.mcp.run(
        transport="http",
        host=os.environ.get("MCP_HOST", "127.0.0.1"),
        port=int(os.environ.get("MCP_PORT", "8080")),
        path=os.environ.get("MCP_PATH", "/mcp"),
        show_banner=False,
    )


if __name__ == "__main__":
    main()
