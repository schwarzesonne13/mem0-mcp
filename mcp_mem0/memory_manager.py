"""Per-collection cache/factory of mem0 ``AsyncMemory`` instances.

mem0's ``AsyncMemory`` binds a single Qdrant collection at construction time, so
one instance is built per client collection and reused across requests. The
constructor performs blocking I/O (opens the Qdrant client, creates the
collection, opens the SQLite history DB), therefore construction is offloaded to
a worker thread and guarded by a lock to avoid duplicate initialisation races.
The async methods (add/search/...) are awaited directly — internally mem0
offloads their blocking work with ``asyncio.to_thread``.
"""

from __future__ import annotations

import asyncio
import os

import anyio
from mem0 import AsyncMemory

from .config import Settings, get_settings


class MemoryManager:
    """Builds and caches one ``AsyncMemory`` per Qdrant collection."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._instances: dict[str, AsyncMemory] = {}
        # Guards the cache dict + construction so a collection is built once.
        self._lock = asyncio.Lock()

    async def get_memory(self, name: str) -> AsyncMemory:
        """Return the ``AsyncMemory`` bound to the given collection ``name``."""
        collection = self._settings.collection_name(name)

        # Fast path: already built.
        instance = self._instances.get(collection)
        if instance is not None:
            return instance

        async with self._lock:
            # Re-check inside the lock (another task may have built it).
            instance = self._instances.get(collection)
            if instance is not None:
                return instance

            config = self._settings.build_mem0_config(collection)
            os.makedirs(self._settings.mem0_history_dir, exist_ok=True)
            # Construction is blocking -> run in a thread to keep the loop free.
            instance = await anyio.to_thread.run_sync(AsyncMemory.from_config, config)
            self._instances[collection] = instance
            return instance

    def collections(self) -> list[str]:
        """Names of collections currently held in the cache (for diagnostics)."""
        return sorted(self._instances)


_manager: MemoryManager | None = None


def get_manager() -> MemoryManager:
    """Return the process-wide manager singleton."""
    global _manager
    if _manager is None:
        _manager = MemoryManager()
    return _manager
