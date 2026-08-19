"""FastMCP server exposing mem0 memory operations.

The target Qdrant collection is taken from an HTTP header on every request, so
clients that send the same name share a collection. Within a collection, memories
are scoped by mem0's ``user_id``/``agent_id``/``run_id`` (a default ``user_id`` is
applied when the caller omits all three, since mem0 requires at least one).
"""

from __future__ import annotations

from typing import Annotated, Any, Optional, Union

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from pydantic import Field
from starlette.requests import Request
from starlette.responses import JSONResponse

from .config import get_settings
from .context import CollectionResolutionError, resolve_collection
from .memory_manager import get_manager

settings = get_settings()
manager = get_manager()

mcp = FastMCP(
    name="mem0-memory",
    instructions=(
        "Long-term memory backed by mem0 + Qdrant. Each request targets a Qdrant "
        "collection named by the configured collection header; clients that send "
        "the same name share memories. Use add_memory to store facts from a "
        "conversation, search_memory to retrieve relevant ones, and update_memory / "
        "delete_memory to maintain them. Scope memories within a collection with "
        "user_id (and optionally agent_id / run_id)."
    ),
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
Messages = Union[str, list[dict[str, Any]]]


async def _memory_for_request():
    """Resolve the collection from the request and return its AsyncMemory."""
    try:
        collection = resolve_collection(settings)
    except CollectionResolutionError as exc:
        raise ToolError(str(exc)) from exc
    return await manager.get_memory(collection)


def _scope_filters(
    user_id: Optional[str],
    agent_id: Optional[str],
    run_id: Optional[str],
    extra: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build a mem0 ``filters`` dict for search/get_all.

    mem0 requires at least one of user_id/agent_id/run_id. When the caller
    supplies no scope (and no id inside ``extra``), a ``user_id`` wildcard is used
    so the query spans the whole collection (all users) rather than being narrowed
    to a single default user.
    """
    filters: dict[str, Any] = dict(extra) if extra else {}
    if user_id is not None:
        filters["user_id"] = user_id
    if agent_id is not None:
        filters["agent_id"] = agent_id
    if run_id is not None:
        filters["run_id"] = run_id
    if not any(k in filters for k in ("user_id", "agent_id", "run_id")):
        # "*" is a mem0 wildcard (matched then skipped at the Qdrant layer),
        # i.e. no scope filter -> the whole collection.
        filters["user_id"] = "*"
    return filters


# ---------------------------------------------------------------------------
# Core tools: add / search / update / delete
# ---------------------------------------------------------------------------
@mcp.tool
async def add_memory(
    messages: Annotated[
        Messages,
        Field(
            description=(
                "Content to remember: a plain string, or a list of chat messages "
                "like [{'role': 'user', 'content': '...'}]."
            )
        ),
    ],
    user_id: Annotated[Optional[str], Field(description="Scope the memory to this user.")] = None,
    agent_id: Annotated[Optional[str], Field(description="Optional agent scope.")] = None,
    run_id: Annotated[Optional[str], Field(description="Optional run/session scope.")] = None,
    metadata: Annotated[
        Optional[dict[str, Any]], Field(description="Arbitrary metadata stored with the memory.")
    ] = None,
    infer: Annotated[
        bool,
        Field(description="If true (default) mem0 extracts salient facts via the LLM; if false the raw text is stored verbatim."),
    ] = True,
) -> dict[str, Any]:
    """Add memories to the request's collection (selected by the collection header).

    Returns the created/updated memory records under the "results" key.
    """
    memory = await _memory_for_request()
    if user_id is None and agent_id is None and run_id is None:
        user_id = settings.mem0_default_user_id
    try:
        return await memory.add(
            messages,
            user_id=user_id,
            agent_id=agent_id,
            run_id=run_id,
            metadata=metadata,
            infer=infer,
        )
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool
async def search_memory(
    query: Annotated[str, Field(description="Natural-language query to search memories.")],
    user_id: Annotated[Optional[str], Field(description="Optional: restrict search to this user. Omit to search the whole collection (all users).")] = None,
    agent_id: Annotated[Optional[str], Field(description="Optional agent scope.")] = None,
    run_id: Annotated[Optional[str], Field(description="Optional run/session scope.")] = None,
    top_k: Annotated[int, Field(description="Maximum number of results.", ge=1, le=100)] = 10,
    threshold: Annotated[
        Optional[float], Field(description="Minimum similarity score (0-1) to include a result.")
    ] = None,
    filters: Annotated[
        Optional[dict[str, Any]],
        Field(description="Extra mem0 metadata filters, merged with the scope ids."),
    ] = None,
) -> dict[str, Any]:
    """Semantically search memories in the request's collection.

    The collection is chosen solely by the collection header; user_id (and
    agent_id / run_id) only narrow within it and are optional. Omit them to
    search the whole collection. Returns matches with scores under "results".
    """
    memory = await _memory_for_request()
    scoped = _scope_filters(user_id, agent_id, run_id, extra=filters)
    kwargs: dict[str, Any] = {"top_k": top_k, "filters": scoped}
    if threshold is not None:
        kwargs["threshold"] = threshold
    try:
        return await memory.search(query, **kwargs)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool
async def update_memory(
    memory_id: Annotated[str, Field(description="ID of the memory to update.")],
    text: Annotated[str, Field(description="New content for the memory.")],
    metadata: Annotated[
        Optional[dict[str, Any]], Field(description="Metadata to merge into the memory.")
    ] = None,
) -> dict[str, Any]:
    """Update an existing memory's content (and optionally its metadata)."""
    memory = await _memory_for_request()
    try:
        return await memory.update(memory_id, text=text, metadata=metadata)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool
async def delete_memory(
    memory_id: Annotated[str, Field(description="ID of the memory to delete.")],
) -> dict[str, Any]:
    """Delete a single memory by ID from the request's collection."""
    memory = await _memory_for_request()
    try:
        return await memory.delete(memory_id)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


# ---------------------------------------------------------------------------
# Convenience tools
# ---------------------------------------------------------------------------
@mcp.tool
async def get_memory(
    memory_id: Annotated[str, Field(description="ID of the memory to fetch.")],
) -> Optional[dict[str, Any]]:
    """Fetch a single memory by ID (returns null if it does not exist)."""
    memory = await _memory_for_request()
    return await memory.get(memory_id)


@mcp.tool
async def list_memories(
    user_id: Annotated[Optional[str], Field(description="Optional: list memories for this user. Omit to list the whole collection (all users).")] = None,
    agent_id: Annotated[Optional[str], Field(description="Optional agent scope.")] = None,
    run_id: Annotated[Optional[str], Field(description="Optional run/session scope.")] = None,
    top_k: Annotated[int, Field(description="Maximum number of memories to return.", ge=1, le=1000)] = 50,
    filters: Annotated[
        Optional[dict[str, Any]],
        Field(description="Extra mem0 metadata filters, merged with the scope ids."),
    ] = None,
) -> dict[str, Any]:
    """List memories in the request's collection under the "results" key.

    Omit user_id / agent_id / run_id to list the whole collection.
    """
    memory = await _memory_for_request()
    scoped = _scope_filters(user_id, agent_id, run_id, extra=filters)
    try:
        return await memory.get_all(filters=scoped, top_k=top_k)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


@mcp.tool
async def memory_history(
    memory_id: Annotated[str, Field(description="ID of the memory whose change history to fetch.")],
) -> list[dict[str, Any]]:
    """Return the change history of a single memory."""
    memory = await _memory_for_request()
    return await memory.history(memory_id)


@mcp.tool
async def delete_all_memories(
    user_id: Annotated[Optional[str], Field(description="Delete all memories for this user.")] = None,
    agent_id: Annotated[Optional[str], Field(description="Optional agent scope.")] = None,
    run_id: Annotated[Optional[str], Field(description="Optional run/session scope.")] = None,
) -> dict[str, Any]:
    """Delete all memories matching a scope within the request's collection.

    At least one of user_id / agent_id / run_id must be provided.
    """
    if user_id is None and agent_id is None and run_id is None:
        raise ToolError("Provide at least one of user_id, agent_id, run_id to delete_all_memories.")
    memory = await _memory_for_request()
    try:
        return await memory.delete_all(user_id=user_id, agent_id=agent_id, run_id=run_id)
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


# ---------------------------------------------------------------------------
# Health check (plain HTTP, outside the MCP protocol)
# ---------------------------------------------------------------------------
@mcp.custom_route("/health", methods=["GET"])
async def health(_request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok", "collections_cached": manager.collections()})
