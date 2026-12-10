"""What the graph stores of `edgecase.integrations` share, which needs no framework."""

from __future__ import annotations

from typing import Any

# Lists of this many items or more are left out of sanitized query results, as Neo4j's graph
# stores leave them out (embeddings, mostly, which take up a prompt to no use)
_LIST_LIMIT = 128


def _sanitized(value: Any) -> Any:
    """`value` without the lists of `_LIST_LIMIT` items or more in it, as the Neo4j graph stores
    sanitize query results: a key of a map whose value is one is dropped, and so is an item of a
    list."""
    if isinstance(value, dict):
        return {
            k: _sanitized(v)
            for k, v in value.items()
            if not (isinstance(v, list) and len(v) >= _LIST_LIMIT)
        }
    if isinstance(value, (list, tuple)):
        items = [
            _sanitized(v) for v in value if not (isinstance(v, list) and len(v) >= _LIST_LIMIT)
        ]
        return items if isinstance(value, list) else tuple(items)
    return value
