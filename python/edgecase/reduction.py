"""The summaries that `Graph.plot(reduce=...)` draws of a graph too large to draw whole."""

import math
from typing import Any, Dict, List, Optional, Tuple

from edgecase import _core as rust
from edgecase.svg_renderer import SVG_ELEMENTS_MAX

# The most blocks that a summary of communities has, the largest
BLOCKS_MAX = 500

# The most nodes that a sample has
SAMPLE_MAX = 2_000

# Each kind of reduction, with its options and their defaults: a core of at most as many nodes
# and edges as are drawn as SVG elements. Each can draw the whole graph behind the summary, as an
# image, with "backdrop" (see `_core.draw_backdrop()`)
_KINDS: Dict[str, Dict[str, Any]] = {
    "communities": {"by": None, "resolution": 1.0, "max": BLOCKS_MAX, "backdrop": False},
    "core": {"k": None, "max": SVG_ELEMENTS_MAX, "backdrop": False},
    "ego": {"nodes": None, "radius": 1, "backdrop": False},
    "sample": {"by": None, "resolution": 1.0, "max": SAMPLE_MAX, "seed": 42, "backdrop": False},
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
    how much: the kind, the graph's nodes and edges, and what the summary shows of them. With
    the option `"backdrop"`, the note has under `"backdrop"` what places the graph behind the
    summary (see `backdrop_anchors()`)."""
    kind, options = reduce_options(reduce)
    backdrop = options["backdrop"]
    if not isinstance(backdrop, bool):
        raise TypeError(f"reduce: 'backdrop' must be True or False, not {backdrop!r}")
    if kind == "core":
        summary, note = _core(graph, options["k"], options["max"])
    elif kind == "ego":
        summary, note = _ego(graph, options["nodes"], options["radius"])
    elif kind == "sample":
        summary, note = _sample(
            graph, options["by"], options["resolution"], options["max"], options["seed"]
        )
    else:
        summary, note = _communities(graph, options["by"], options["resolution"], options["max"])
    if backdrop:
        note["backdrop"] = note.pop("blocks_shown", True)
    else:
        note.pop("blocks_shown", None)
    return summary, note


def backdrop_anchors(summary: Any, note: Dict[str, Any]) -> Optional[Tuple[List[int], Any]]:
    """For `_core.draw_backdrop()`, what places the graph behind `summary` (with its note, as
    `reduced()` gives them): for each of its nodes, the graph's node that it is, or the block that
    it stands for, with the blocks; or None without the option `"backdrop"`."""
    drawn = note.get("backdrop")
    if not drawn:
        return None
    # In the order of the summary's nodes, which is the scene's
    ids = list(summary.get_node_ids(limit=None))
    if drawn is True:
        return ids, None
    blocks, block_of = drawn
    return [block_of[nid] for nid in ids], blocks


def plot_defaults(summary: Any, note: Dict[str, Any]) -> Dict[str, Any]:
    """The arguments of `plot()` that the summary (with its note, as `reduced()` gives them) is
    drawn with where the call leaves them out, and whether its sizes and widths are in proportion
    to their values (`"proportional"`)."""
    if note["to"] == "communities":
        # The edges' width only where there are edges, which have the attribute
        defaults = {"size_by": "nodes", "label_by": "label", "proportional": True}
        if summary.count_edges():
            defaults["edge_width_by"] = "links"
        return defaults
    if note["to"] == "ego":
        # A set, which is not taken as a path
        return {"highlight": set(note["centers"])}
    if note["to"] == "sample":
        return {"color_by": note["by"] or "community"}
    return {}


def legend_note(graph: Any, note: Dict[str, Any]) -> Dict[str, Any]:
    """The block of the legend that says what of `graph` the summary shows, from its note (as
    `reduced()` gives it): its title and its lines."""
    nodes, edges = note["nodes"], note["edges"]
    kind = note["to"]
    if kind == "communities":
        title = "Communities" if note["by"] is None else f"Groups by {note['by']}"
        blocks, shown = note["blocks"], note["shown"]
        lines = [f"{_count(blocks)} shown" if shown == blocks else f"{_of(shown, blocks)} shown"]
        if note["shown_nodes"] == nodes:
            lines.append(f"from {_count(nodes)} nodes, {_count(edges)} edges")
        else:
            lines.append(f"from {_of(note['shown_nodes'], nodes)} nodes")
        return {"kind": "note", "title": title, "lines": lines}
    lines = [
        f"{_of(note['shown_nodes'], nodes)} nodes",
        f"{_of(note['shown_edges'], edges)} edges",
    ]
    if kind == "core":
        title = f"The {note['k']}-core"
    elif kind == "ego":
        centers = note["centers"]
        if len(centers) == 1:
            title = f"Around {graph.get_label_from_id(centers[0]) or centers[0]}"
        else:
            title = f"Around {len(centers):,} nodes"
        radius = note["radius"]
        lines.insert(0, f"within {radius} edge{'' if radius == 1 else 's'}")
    else:
        title = "Sample"
        blocks = note["blocks"]
        if note["by"] is None:
            lines.append(f"from {_count(blocks)} communit{'y' if blocks == 1 else 'ies'}")
        else:
            lines.append(f"from {_count(blocks)} group{'' if blocks == 1 else 's'} by {note['by']}")
            if note["left_out_nodes"]:
                lines.append(f"{_count(note['left_out_nodes'])} with no {note['by']}")
    return {"kind": "note", "title": title, "lines": lines}


def _count(n: int) -> str:
    """`n` for the legend: in full below 10,000, and to three figures above, as 21.9k or 1M."""
    if n < 10_000:
        return f"{n:,}"
    # Rounded first, so that 999,999 is 1M rather than 1e+03k
    n = round(n, 3 - len(str(n)))
    for size, unit in ((10**9, "B"), (10**6, "M"), (10**3, "k")):
        if n >= size:
            return f"{n / size:g}{unit}"
    return f"{n:,}"


def _of(part: int, whole: int) -> str:
    """`part` of `whole`, as "342 of 1M" (or "all 1M"), in full where the short forms would look
    alike."""
    short, total = _count(part), _count(whole)
    if part == whole:
        return f"all {total}"
    if short == total:
        return f"{part:,} of {whole:,}"
    return f"{short} of {total}"


def _whole(value: Any, name: str, least: int) -> None:
    """Raise unless `value` is a whole number of `least` or more."""
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ValueError(
            f"reduce: {name!r} must be a whole number of {least} or more, not {value!r}"
        )


def _subgraph(graph: Any, ids: List[int]) -> Any:
    """The subgraph of `graph` on the node IDs `ids`, which keeps their IDs and attributes and
    the label to show."""
    from edgecase.graph import Graph

    summary = Graph._from_rust(rust.subgraph(graph._graph, ids))
    summary._display_attr = getattr(graph, "_display_attr", None)
    return summary


def _core(graph: Any, k: Any, most: Any) -> Tuple[Any, Dict[str, Any]]:
    """The k-core of `graph`, with `k` left out the smallest that has at most `most` nodes and
    edges in all, or else the largest, unless it has more nodes than that."""
    if k is not None:
        _whole(k, "k", 0)
    _whole(most, "max", 1)
    chosen = k is None
    k, top, ids = rust.core_nodes(graph._graph, k, most)
    # A core whose edges alone are too many is drawn (the edges as an image), but not one with
    # too many nodes to lay out, which a reduction is meant to spare
    if chosen and len(ids) > most:
        raise ValueError(
            f"reduce='core': even the largest core, at k={k}, has {len(ids):,} nodes, more than "
            f"'max' allows ({most:,}); give 'k' to draw it anyway, or use "
            "reduce='communities'"
        )
    summary = _subgraph(graph, ids)
    note = {
        "to": "core",
        "k": k,
        "max_k": top,
        "nodes": graph.count_nodes(),
        "edges": graph.count_edges(),
        "shown_nodes": summary.count_nodes(),
        "shown_edges": summary.count_edges(),
    }
    return summary, note


def _ego(graph: Any, nodes: Any, radius: Any) -> Tuple[Any, Dict[str, Any]]:
    """The nodes of `graph` within `radius` edges of `nodes` (or of the node with the most
    edges), either way along them."""
    _whole(radius, "radius", 0)
    if nodes is None:
        refs: List[Any] = []
    elif isinstance(nodes, (int, str)) and not isinstance(nodes, bool):
        refs = [nodes]
    elif isinstance(nodes, (list, tuple, set, frozenset)) and nodes:
        refs = list(nodes)
    else:
        raise TypeError(
            f"reduce: 'nodes' must be a node ID or label, or a list of them, not {nodes!r}"
        )
    centers = []
    for ref in refs:
        if isinstance(ref, bool) or not isinstance(ref, (int, str)):
            raise TypeError(f"reduce: 'nodes' takes node IDs or labels, not {ref!r}")
        try:
            centers.append(graph._resolve_node_id(ref, auto_create=False))
        except Exception:
            raise ValueError(f"reduce: no node {ref!r}") from None
    centers, ids = rust.ego_nodes(graph._graph, centers, radius)
    summary = _subgraph(graph, ids)
    note = {
        "to": "ego",
        "centers": centers,
        "radius": radius,
        "nodes": graph.count_nodes(),
        "edges": graph.count_edges(),
        "shown_nodes": summary.count_nodes(),
        "shown_edges": summary.count_edges(),
    }
    return summary, note


def _blocks(graph: Any, by: Any, resolution: Any) -> Tuple[Any, List[Any], float]:
    """The blocks of `graph` for `_core.block_summary()` and `_core.walk_sample()`: with `by`,
    `(node IDs, block of each)` for the values of that attribute, and the values; without it,
    `None` for the Louvain communities at `resolution`. Then `resolution`, checked."""
    values: List[Any] = []
    if by is None:
        if (
            isinstance(resolution, bool)
            or not isinstance(resolution, (int, float))
            or not math.isfinite(resolution)
            or resolution <= 0
        ):
            raise ValueError(f"reduce: 'resolution' must be a positive number, not {resolution!r}")
        return None, values, float(resolution)
    if not isinstance(by, str):
        raise TypeError(f"reduce: 'by' must be a node attribute's name, not {by!r}")
    ids: List[int] = []
    blocks: List[int] = []
    numbers: Dict[Any, int] = {}
    # In the order of the node IDs, so that of blocks of a size, the first is the one with the
    # lowest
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
    return (ids, blocks), values, 1.0


def _sample(
    graph: Any, by: Any, resolution: Any, most: Any, seed: Any
) -> Tuple[Any, Dict[str, Any]]:
    """At most `most` of `graph`'s nodes, sampled from `seed` by random walks in strata of the
    blocks of `by` or of the Louvain communities at `resolution`, with the edges among them; for
    communities, with the rank of each node's as `community`."""
    _whole(most, "max", 1)
    _whole(seed, "seed", 0)
    members, _, resolution = _blocks(graph, by, resolution)
    ids, ranks, blocks, left_out = rust.walk_sample(graph._graph, members, resolution, most, seed)
    summary = _subgraph(graph, ids)
    if by is None:
        summary.set_node_attrs("community", dict(zip(ids, ranks)))
    note = {
        "to": "sample",
        "by": by,
        "nodes": graph.count_nodes(),
        "edges": graph.count_edges(),
        "blocks": blocks,
        "shown_nodes": summary.count_nodes(),
        "shown_edges": summary.count_edges(),
        "left_out_nodes": left_out,
    }
    return summary, note


def _communities(graph: Any, by: Any, resolution: Any, most: Any) -> Tuple[Any, Dict[str, Any]]:
    """The summary of `graph`'s blocks: an attribute's values with `by`, or else its Louvain
    communities at `resolution`; the `most` largest of them."""
    _whole(most, "max", 1)
    members, values, resolution = _blocks(graph, by, resolution)
    sizes, inside, hubs, links, left_out, blocks = rust.block_summary(
        graph._graph, members, resolution
    )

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
        # For a backdrop, which `reduced()` keeps only if it is asked for: the blocks, and the
        # block of each of the summary's nodes
        "blocks_shown": (
            blocks,
            {summary._resolve_node_id(name, auto_create=False): b for name, b in zip(names, order)},
        ),
    }
    return summary, note


def _unique(name: str, taken: set) -> str:
    """`name`, or with a number after it if it is in `taken`, which it is then added to."""
    unique, k = name, 2
    while unique in taken:
        unique, k = f"{name} ({k})", k + 1
    taken.add(unique)
    return unique
