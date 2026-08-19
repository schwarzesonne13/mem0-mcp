"""Resolve the target Qdrant collection from the HTTP request.

The collection name is taken directly from an HTTP header, so any set of clients
that send the same name share the same collection. The value is untrusted, so it
is validated with a strict allowlist before being turned into a Qdrant collection
name. This blocks injection / traversal into arbitrary collections and caps
resource exhaustion from unbounded distinct collection names.
"""

from __future__ import annotations

import re

from fastmcp.server.dependencies import get_http_headers

from .config import Settings, get_settings

# Allowed collection name: letters, digits, dash, underscore; 1..64 chars.
_COLLECTION_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class CollectionResolutionError(ValueError):
    """Raised when a valid collection name cannot be determined from the request."""


def resolve_collection(settings: Settings | None = None) -> str:
    """Return the validated collection name for the current HTTP request.

    Order of resolution:
      1. The configured header (case-insensitive) if present and valid.
      2. ``MEM0_DEFAULT_COLLECTION`` if configured.
    Raises ``CollectionResolutionError`` when neither yields a valid name.
    """
    settings = settings or get_settings()
    header_name = settings.mem0_collection_header

    # get_http_headers() lowercases keys and, by default, drops `authorization`;
    # `include=` re-adds the configured header so an Authorization-style token
    # header also works. Returns {} outside an HTTP request (e.g. stdio/tests).
    headers = get_http_headers(include={header_name.lower()})
    raw = headers.get(header_name.lower())

    if raw is None or raw.strip() == "":
        if settings.mem0_default_collection:
            raw = settings.mem0_default_collection
        else:
            raise CollectionResolutionError(
                f"Missing collection: send the '{header_name}' header "
                f"(or set MEM0_DEFAULT_COLLECTION)."
            )

    name = raw.strip()
    if not _COLLECTION_NAME_RE.match(name):
        raise CollectionResolutionError(
            f"Invalid collection {name!r}: must match [A-Za-z0-9_-] and be 1-64 chars."
        )
    return name
