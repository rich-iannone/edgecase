"""The summaries that `Graph.plot(reduce=...)` draws of a graph too large to draw whole."""

import math
from typing import Any, Dict, List, Tuple

from edgecase import _core as rust

# The most blocks that a summary of communities has, the largest
BLOCKS_MAX = 500

# Each kind of reduction, with its options and their defaults
_KINDS: Dict[str, Dict[str, Any]] = {
    "communities": {"by": None, "resolution": 1.0, "max": BLOCKS_MAX},
}

# The arguments of `plot()` that each kind sets, where the call leaves them out
PLOT_DEFAULTS: Dict[str, Dict[str, str]] = {
    "communities": {"size_by": "nodes", "edge_width_by": "links", "label_by": "label"},
}


def reduce_options(reduce: Any) -> Tuple[str, Dict[str, Any]]:
    """The kind of reduction that `reduce` (as `plot()` takes it) asks for, and its options, with
    the defaults for those it leaves out."""
    if isinstance(reduce, str):
        kind, given = reduce, {}
    elif isinstance(reduce, dict):
        given = dict(reduce)
        kind = given.pop("to", None)
        if kind is None:
            raise ValueError(
                "reduce: a dict needs the kind of reduction under 'to', e.g. "
                "{'to': 'communities', 'by': 'dept'}"
            )
    else:
        raise TypeError(
            f"reduce must be a string or a dict, not {type(reduce).__name__}; e.g. "
            "reduce='communities'"
        )
    if kind not in _KINDS:
        kinds = ", ".join(repr(k) for k in _KINDS)
        raise ValueError(f"Unknown reduce {kind!r}; use {kinds}")
    unknown = sorted(set(given) - set(_KINDS[kind]), key=str)
    if unknown:
        known = ", ".join(repr(k) for k in ["to", *_KINDS[kind]])
        raise ValueError(f"reduce: unknown option {unknown[0]!r} for {kind!r}; it takes {known}")
    return kind, {**_KINDS[kind], **given}


def reduced(graph: Any, reduce: Any) -> Tuple[Any, Dict[str, Any]]:
    """The summary graph of `graph` that `reduce` asks for, and a note of what was reduced and by
    how much: the kind, the graph's nodes and edges, and what the summary shows of them."""
    _, options = reduce_options(reduce)
    return _communities(graph, options["by"], options["resolution"], options["max"])


def _communities(graph: Any, by: Any, resolution: Any, most: Any) -> Tuple[Any, Dict[str, Any]]:
    """The summary of `graph`'s blocks: an attribute's values with `by`, or else its Louvain
    communities at `resolution`; the `most` largest of them."""
    if isinstance(most, bool) or not isinstance(most, int) or most < 1:
        raise ValueError(f"reduce: 'max' must be a whole number of 1 or more, not {most!r}")
    values: List[Any] = []
    if by is None:
        if (
            isinstance(resolution, bool)
            or not isinstance(resolution, (int, float))
            or not math.isfinite(resolution)
            or resolution <= 0
        ):
            raise ValueError(f"reduce: 'resolution' must be a positive number, not {resolution!r}")
        sizes, inside, hubs, links, left_out = rust.block_summary(
            graph._graph, None, float(resolution)
        )
    else:
        if not isinstance(by, str):
            raise TypeError(f"reduce: 'by' must be a node attribute's name, not {by!r}")
        ids: List[int] = []
        blocks: List[int] = []
        numbers: Dict[Any, int] = {}
        # In the order of the node IDs, so that of blocks of a size, the first is the one with
        # the lowest
        for nid, value in sorted(graph.get_node_attrs(by).items()):
            if value is None:
                continue
            key = value
            try:
                hash(key)
            except TypeError:
                key = repr(value)
            block = numbers.get(key)
            if block is None:
                block = numbers[key] = len(values)
                values.append(value)
            ids.append(nid)
            blocks.append(block)
        if not ids:
            raise ValueError(f"reduce: no node has a value of {by!r} to group the nodes by")
        sizes, inside, hubs, links, left_out = rust.block_summary(graph._graph, (ids, blocks))

    # The blocks shown, the largest first (the first found of those of a size), and their places
    order = sorted(range(len(sizes)), key=lambda b: (-sizes[b], b))[:most]
    place = {b: i for i, b in enumerate(order)}

    taken: set = set()
    names: List[str] = []
    nodes: List[Tuple[str, Dict[str, Any]]] = []
    for i, b in enumerate(order):
        hub = graph.get_label_from_id(hubs[b]) or str(hubs[b])
        name = _unique(str(values[b]) if values else hub, taken)
        names.append(name)
        attrs = {by: values[b]} if values else {"community": i}
        attrs.update(nodes=sizes[b], edges=inside[b], hub=hub)
        nodes.append((name, attrs))

    from edgecase.graph import Graph

    summary = Graph(directed=graph.is_directed())
    summary.add_nodes(nodes)
    # The edges between the blocks shown, in their order
    shown = sorted(
        (place[a], place[b], count) for a, b, count in links if a in place and b in place
    )
    summary.add_edges([(names[a], names[b], {"links": count}) for a, b, count in shown])

    note = {
        "to": "communities",
        "by": by,
        "nodes": graph.count_nodes(),
        "edges": graph.count_edges(),
        "blocks": len(sizes),
        "shown": len(order),
        "shown_nodes": sum(sizes[b] for b in order),
        "left_out_edges": left_out,
    }
    return summary, note


def _unique(name: str, taken: set) -> str:
    """`name`, or with a number after it if it is in `taken`, which it is then added to."""
    unique, k = name, 2
    while unique in taken:
        unique, k = f"{name} ({k})", k + 1
    taken.add(unique)
    return unique
