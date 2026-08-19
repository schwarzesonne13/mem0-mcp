"""MCP server exposing mem0 memory operations over a multi-tenant Qdrant backend.

Each MCP client is mapped to its own Qdrant collection (physical isolation),
resolved from an HTTP header on every request. Add / search / update / delete
memory tools are exposed over the streamable-HTTP transport.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
