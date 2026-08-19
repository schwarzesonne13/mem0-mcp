# syntax=docker/dockerfile:1

# Multi-stage build. Two useful targets:
#   --target runtime  -> the MCP server (default)
#   --target test     -> image that runs the test suite
#
# Uses the official uv image (bundles CPython 3.13) and installs from the
# frozen uv.lock for reproducible builds.

# ---------------------------------------------------------------------------
# deps: install third-party dependencies only (best layer caching)
# ---------------------------------------------------------------------------
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS deps

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Only the manifests -> this layer is reused until dependencies change.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project

# ---------------------------------------------------------------------------
# runtime: the MCP server
# ---------------------------------------------------------------------------
FROM deps AS runtime

# Now install the project itself on top of the cached deps layer.
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen

ENV PATH="/app/.venv/bin:$PATH" \
    MCP_HOST=0.0.0.0 \
    MCP_PORT=8080 \
    MCP_PATH=/mcp

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0) if urllib.request.urlopen('http://127.0.0.1:8080/health').status==200 else sys.exit(1)"]

# Run the server directly from the venv (no uv resolution at start-up).
CMD ["python", "-m", "mcp_mem0"]

# ---------------------------------------------------------------------------
# test: same image + test deps, runs pytest by default
# ---------------------------------------------------------------------------
FROM deps AS test

COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --extra test

ENV PATH="/app/.venv/bin:$PATH"

# Unit tests need no Qdrant/keys. Override the command to run the e2e smoke.
CMD ["pytest", "-q"]
