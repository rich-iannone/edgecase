"""What the graph stores of `edgecase.integrations` share, which needs no framework."""

from __future__ import annotations

from typing import Any, Optional

from edgecase.graph import Graph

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


def _ontology_graph(ontology: Any) -> Graph:
    """The graph `from_ossie()` makes of an ontology, given as a document or as that graph,
    checked to have concepts."""
    from edgecase.ossie import _graph_concepts, _ontology_of

    ontology = _ontology_of(ontology)
    _graph_concepts(ontology)
    return ontology


def _declared_schema(
    graph: Graph, ontology: Graph, sample: int, label_key: Optional[str]
) -> dict[str, Any]:
    """The schema an ontology declares, as `Graph.get_schema()` gives a graph's: the `"nodes"`
    and `"relationships"` of the labels and relationship types it declares, each property with
    its declared type and the examples of its values in `graph` (none if it has none), and the
    `"patterns"` it declares, with `None` for `Any`."""
    from edgecase.ossie import _declared

    declared = _declared(ontology)
    found = graph.get_schema(sample=sample, label_key=label_key)

    def groups(names: dict[str, dict[str, str]], key: str) -> dict[str, dict]:
        result = {}
        for name, props in names.items():
            seen = found[key].get(name, {}).get("properties", {})
            empty = {"sample": [], "distinct": 0}
            result[name] = {
                "properties": {
                    prop: {**seen.get(prop, empty), "type": kind} for prop, kind in props.items()
                }
            }
        return result

    return {
        "nodes": groups(declared["labels"], "nodes"),
        "relationships": groups(declared["types"], "relationships"),
        "patterns": [
            {"source": start, "rel": rel, "target": end} for start, rel, end in declared["patterns"]
        ],
        "described": declared["described"],
        "sentences": declared["sentences"],
    }
