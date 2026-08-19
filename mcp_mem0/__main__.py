"""Entry point: run the mem0 MCP server over streamable-HTTP.

    uv run -m mcp_mem0        # or: mcp-mem0
"""

from __future__ import annotations

from .config import get_settings
from .server import mcp


def main() -> None:
    settings = get_settings()
    mcp.run(
        transport=settings.mcp_transport,
        host=settings.mcp_host,
        port=settings.mcp_port,
        path=settings.mcp_path,
        show_banner=settings.mcp_show_banner,
    )


if __name__ == "__main__":
    main()
