"""Environment-driven configuration.

`Settings` reads every knob from the environment (a local ``.env`` is loaded
automatically). It also knows how to assemble the base mem0 config dict that is
shared by every client; only ``collection_name`` and ``history_db_path`` differ
per client and are filled in by the memory manager.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All server configuration, populated from environment variables / ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---- MCP server / transport -------------------------------------------------
    mcp_host: str = Field(default="0.0.0.0")
    mcp_port: int = Field(default=8080)
    mcp_path: str = Field(default="/mcp")
    mcp_transport: str = Field(default="http")  # http (streamable) | streamable-http | sse
    mcp_show_banner: bool = Field(default=True)

    # ---- Collection routing ----------------------------------------------------
    # Header carrying the target Qdrant collection name on each HTTP request.
    # Different clients that send the same name share the same collection.
    mem0_collection_header: str = Field(default="X-Collection")
    # Physical collection name = f"{prefix}{name}". Set the prefix empty to use
    # the header value verbatim as the Qdrant collection name.
    mem0_collection_prefix: str = Field(default="mem0_")
    # Fallback collection used when the header is absent. If empty, a missing
    # header is an error.
    mem0_default_collection: Optional[str] = Field(default=None)
    # Default within-collection scope (mem0 requires at least one of
    # user_id/agent_id/run_id). Used when a tool call does not supply one.
    mem0_default_user_id: str = Field(default="default")

    # ---- Qdrant -----------------------------------------------------------------
    qdrant_host: str = Field(default="localhost")
    qdrant_port: int = Field(default=6333)
    # Optional full URL (e.g. https://xyz.cloud.qdrant.io:6333). If set together
    # with an api key it takes precedence over host/port.
    qdrant_url: Optional[str] = Field(default=None)
    qdrant_api_key: Optional[str] = Field(default=None)
    qdrant_on_disk: bool = Field(default=True)

    # ---- Embeddings dimension (must match the embedder model) -------------------
    mem0_embedding_dims: int = Field(default=1536)

    # ---- LLM (fact extraction) --------------------------------------------------
    mem0_llm_provider: str = Field(default="openai")
    mem0_llm_model: Optional[str] = Field(default=None)
    mem0_llm_api_key: Optional[str] = Field(default=None)
    mem0_llm_base_url: Optional[str] = Field(default=None)
    mem0_llm_temperature: float = Field(default=0.1)
    mem0_llm_max_tokens: int = Field(default=2000)

    # ---- Embedder ---------------------------------------------------------------
    mem0_embedder_provider: str = Field(default="openai")
    mem0_embedder_model: Optional[str] = Field(default=None)
    mem0_embedder_api_key: Optional[str] = Field(default=None)
    mem0_embedder_base_url: Optional[str] = Field(default=None)

    # ---- History (SQLite) -------------------------------------------------------
    # One SQLite history DB per collection lives under this directory, keeping the
    # change-history of each tenant isolated and avoiding cross-instance write
    # contention.
    mem0_history_dir: str = Field(
        default_factory=lambda: os.path.join(os.path.expanduser("~"), ".mem0", "history")
    )

    # ---------------------------------------------------------------------------
    # Derived helpers
    # ---------------------------------------------------------------------------
    def collection_name(self, name: str) -> str:
        return f"{self.mem0_collection_prefix}{name}"

    def _qdrant_config(self, collection_name: str) -> dict[str, Any]:
        """Build the Qdrant vector-store config for one collection.

        mem0's QdrantConfig validator requires one of: ``path``, ``host``+``port``,
        or ``url``+``api_key``. We prefer ``url``+``api_key`` when both are set
        (managed Qdrant), otherwise fall back to ``host``+``port`` (local docker,
        no auth). ``path`` (embedded) is intentionally not used for the HTTP
        multi-tenant server.
        """
        cfg: dict[str, Any] = {
            "collection_name": collection_name,
            "embedding_model_dims": self.mem0_embedding_dims,
            "on_disk": self.qdrant_on_disk,
        }
        if self.qdrant_url and self.qdrant_api_key:
            cfg["url"] = self.qdrant_url
            cfg["api_key"] = self.qdrant_api_key
        else:
            cfg["host"] = self.qdrant_host
            cfg["port"] = self.qdrant_port
            if self.qdrant_api_key:
                cfg["api_key"] = self.qdrant_api_key
        return cfg

    def _llm_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {
            "temperature": self.mem0_llm_temperature,
            "max_tokens": self.mem0_llm_max_tokens,
        }
        if self.mem0_llm_model:
            cfg["model"] = self.mem0_llm_model
        if self.mem0_llm_api_key:
            cfg["api_key"] = self.mem0_llm_api_key
        base_url_key = _base_url_key(self.mem0_llm_provider)
        if self.mem0_llm_base_url and base_url_key:
            cfg[base_url_key] = self.mem0_llm_base_url
        return {"provider": self.mem0_llm_provider, "config": cfg}

    def _embedder_config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = {"embedding_dims": self.mem0_embedding_dims}
        if self.mem0_embedder_model:
            cfg["model"] = self.mem0_embedder_model
        if self.mem0_embedder_api_key:
            cfg["api_key"] = self.mem0_embedder_api_key
        base_url_key = _base_url_key(self.mem0_embedder_provider)
        if self.mem0_embedder_base_url and base_url_key:
            cfg[base_url_key] = self.mem0_embedder_base_url
        return {"provider": self.mem0_embedder_provider, "config": cfg}

    def history_db_path(self, collection_name: str) -> str:
        return os.path.join(self.mem0_history_dir, f"{collection_name}.db")

    def build_mem0_config(self, collection_name: str) -> dict[str, Any]:
        """Assemble the full mem0 config dict for a single client's collection."""
        return {
            "version": "v1.1",
            "vector_store": {
                "provider": "qdrant",
                "config": self._qdrant_config(collection_name),
            },
            "llm": self._llm_config(),
            "embedder": self._embedder_config(),
            "history_db_path": self.history_db_path(collection_name),
        }


# Providers whose per-provider base-url key differs. mem0 stores the override
# under a provider-specific attribute (e.g. ``openai_base_url``), so a generic
# "base_url" key would be ignored.
_BASE_URL_KEYS: dict[str, str] = {
    "openai": "openai_base_url",
    "ollama": "ollama_base_url",
    "lmstudio": "lmstudio_base_url",
    "vllm": "vllm_base_url",
    "deepseek": "deepseek_base_url",
    "xai": "xai_base_url",
    "anthropic": "anthropic_base_url",
}


def _base_url_key(provider: str) -> Optional[str]:
    return _BASE_URL_KEYS.get((provider or "").lower())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()
