"""Unit tests that need no Qdrant / LLM: collection resolution + config assembly."""

from __future__ import annotations

import pytest

from mcp_mem0.config import Settings
from mcp_mem0.context import CollectionResolutionError, resolve_collection


def _settings(**over) -> Settings:
    # _env_file=None: ignore any local .env so tests are deterministic.
    return Settings(_env_file=None, **over)


def test_missing_header_without_default_errors():
    # Outside an HTTP request get_http_headers() is empty; with no default this
    # is a hard error.
    with pytest.raises(CollectionResolutionError):
        resolve_collection(_settings(mem0_default_collection=None))


def test_default_collection_used_when_header_absent():
    assert resolve_collection(_settings(mem0_default_collection="docs")) == "docs"


def test_invalid_collection_name_rejected():
    with pytest.raises(CollectionResolutionError):
        resolve_collection(_settings(mem0_default_collection="../etc"))
    with pytest.raises(CollectionResolutionError):
        resolve_collection(_settings(mem0_default_collection="a" * 65))


def test_collection_name_and_config():
    s = _settings(mem0_collection_prefix="mem0_", mem0_embedding_dims=1536)
    assert s.collection_name("docs") == "mem0_docs"

    cfg = s.build_mem0_config("mem0_docs")
    assert cfg["version"] == "v1.1"
    qc = cfg["vector_store"]["config"]
    assert qc["collection_name"] == "mem0_docs"
    assert qc["embedding_model_dims"] == 1536
    # Local docker path: host+port, no url.
    assert qc["host"] == "localhost" and qc["port"] == 6333
    assert "url" not in qc
    assert cfg["history_db_path"].endswith("mem0_docs.db")


def test_empty_prefix_uses_header_verbatim():
    s = _settings(mem0_collection_prefix="")
    assert s.collection_name("docs") == "docs"


def test_managed_qdrant_prefers_url_and_key():
    s = _settings(qdrant_url="https://x.cloud.qdrant.io:6333", qdrant_api_key="k")
    qc = s.build_mem0_config("mem0_x")["vector_store"]["config"]
    assert qc["url"] == "https://x.cloud.qdrant.io:6333"
    assert qc["api_key"] == "k"
    assert "host" not in qc


def test_ollama_base_url_key_mapping():
    s = _settings(
        mem0_llm_provider="ollama",
        mem0_llm_base_url="http://localhost:11434",
        mem0_embedder_provider="ollama",
        mem0_embedder_base_url="http://localhost:11434",
    )
    cfg = s.build_mem0_config("mem0_x")
    assert cfg["llm"]["config"]["ollama_base_url"] == "http://localhost:11434"
    assert cfg["embedder"]["config"]["ollama_base_url"] == "http://localhost:11434"
