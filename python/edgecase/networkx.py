import importlib.util
import warnings
from typing import Optional

from edgecase._arguments import check_module, user_stacklevel
from edgecase.graph import Graph


def to_networkx(graph: Graph, multigraph: bool = False):
    """Convert an EdgeCase Graph to a NetworkX graph.

    Creates a NetworkX graph preserving directionality, node/edge attributes, and optionally
    multiple edges between nodes. Useful for validation against NetworkX algorithms and leveraging
    the NetworkX ecosystem.

    Nodes are added in ID order, each named by its label (or by its numeric ID if it has none; if
    some label is that number as a string, by an `n`-prefixed string instead), and edges in ID
    order. A weight is stored as the `weight` edge attribute and the graph name, if
    any, as `nx_graph.graph["name"]`.

    Parameters
    ----------
    graph
        The EdgeCase Graph object to convert.
    multigraph
        If `True`, create a MultiGraph/MultiDiGraph preserving edge IDs and multiple edges. If
        `False`, create a Graph/DiGraph. When `False` and multiple edges exist, only the last edge
        of each pair is kept, with its attributes alone (and a warning).

    Returns
    -------
    networkx.Graph or networkx.DiGraph or networkx.MultiGraph or networkx.MultiDiGraph
        A NetworkX graph with the same structure and attributes.

    Raises
    ------
    ImportError
        If NetworkX is not installed.

    See Also
    --------
    from_networkx : Convert a NetworkX graph, keeping parallel edges from a MultiGraph.
    to_igraph : Convert a graph to igraph, with names for the vertices.
    to_dict_of_dicts : Convert a graph to the nested dicts NetworkX builds from.

    Examples
    --------
    The seven bridges of Königsberg join four land masses, so some pairs have two bridges. With
    `multigraph=True` they all come across, attributes and all, and NetworkX can confirm Euler's
    answer that no walk crosses each bridge once:

    ```{python}
    import networkx as nx

    import edgecase as ec

    konigsberg = ec.konigsberg()
    bridges = ec.to_networkx(konigsberg, multigraph=True)

    print(bridges.number_of_nodes(), bridges.number_of_edges())
    print(bridges.nodes["Kneiphof"])
    nx.has_eulerian_path(bridges)
    ```

    A plain `nx.Graph` has one edge per pair, so without `multigraph=True` the pairs of bridges
    collapse into one edge each, with a warning. Five edges are left, and NetworkX now finds a walk
    that crosses each of them once:

    ```{python}
    import textwrap
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        simple = ec.to_networkx(konigsberg)

    print(textwrap.fill(str(caught[0].message), 72))

    print(simple.number_of_edges())
    nx.has_eulerian_path(simple)
    ```
    """
    try:
        import networkx as nx
    except ImportError:
        raise ImportError(
            "NetworkX is required for graph conversion. Install it with: pip install networkx"
        )

    # Determine the appropriate NetworkX graph type
    if multigraph:
        nx_graph = nx.MultiDiGraph() if graph.is_directed() else nx.MultiGraph()
    else:
        nx_graph = nx.DiGraph() if graph.is_directed() else nx.Graph()
    if graph.get_graph_name():
        nx_graph.graph["name"] = graph.get_graph_name()

    # Use label as NetworkX node ID if it exists, otherwise use the numeric ID (or, if a label is
    # that number as a string, a string that no label is, so `from_networkx()` can read it back)
    from edgecase.io import _node_keys

    node_ids = sorted(graph.get_node_ids(limit=None))
    labels = {node_id: graph.get_label_from_id(node_id) for node_id in node_ids}
    keys = _node_keys([(node_id, label, {}) for node_id, label in labels.items()])
    nx_ids = {}
    for node_id, label in labels.items():
        if label is None:
            label = node_id if keys[node_id] == str(node_id) else keys[node_id]
        nx_ids[node_id] = label

    # Add nodes with attributes (as `(node, attrs)` pairs, so no attribute name can collide
    # with an argument of `add_node()`)
    nx_graph.add_nodes_from(
        (nx_ids[node_id], dict(graph.get_node(node_id).attributes or {})) for node_id in node_ids
    )

    edges = sorted(graph.get_edges_as_tuples())  # (id, source, target) tuples, in ID order

    def edge_attrs_of(edge_id):
        edge = graph.get_edge(edge_id)
        edge_attrs = dict(edge.attributes or {})
        if edge.weight is not None:
            edge_attrs["weight"] = edge.weight
        return edge_attrs

    if multigraph:
        # MultiGraph: preserve edge IDs (as edge keys) and multiple edges
        nx_graph.add_edges_from(
            (
                nx_ids[source],
                nx_ids[target],
                edge_id,
                {**edge_attrs_of(edge_id), "edgecase_edge_id": edge_id},
            )
            for edge_id, source, target in edges
        )
    else:
        # Simple Graph: warn if multiple edges exist (either way round, when undirected)
        directed = graph.is_directed()
        pairs = [
            (source, target) if directed else (min(source, target), max(source, target))
            for _, source, target in edges
        ]
        if len(set(pairs)) < len(pairs):
            warnings.warn(
                "Graph contains multiple edges between some node pairs. "
                "Only the last edge will be preserved. Use multigraph=True "
                "to preserve all edges.",
                UserWarning,
                stacklevel=user_stacklevel(),
            )

        # The last edge of a pair replaces the earlier ones whole, so that no attribute of an
        # earlier edge is left where the last one has none
        last = {}
        for pair, (edge_id, source, target) in zip(pairs, edges):
            last[pair] = (nx_ids[source], nx_ids[target], edge_attrs_of(edge_id))
        nx_graph.add_edges_from(last.values())

    return nx_graph


def from_networkx(nx_graph, weighted: Optional[bool] = None):
    """Convert a NetworkX graph to an EdgeCase Graph.

    Creates an EdgeCase graph from NetworkX, preserving directionality, node/edge attributes, and
    multiple edges (for MultiGraph/MultiDiGraph). Auto-detects weighted graphs unless explicitly
    specified.

    Each node is labeled with `str(node)`. Every node attribute is kept as an attribute, including
    ones named `label` or `type`. A numeric `weight` becomes the edge weight and every other edge
    attribute is kept; the edge keys of a MultiGraph, and the `edgecase_edge_id` attribute that
    `to_networkx()` adds, are dropped. A `name` in `nx_graph.graph` becomes the graph name. The
    graph is built as a single step.

    Parameters
    ----------
    nx_graph
        The NetworkX graph to convert.
    weighted
        If `True`, create a weighted graph. If `None` (default), auto-detect by checking if any edge
        has a numeric 'weight' attribute. If `False`, edge weights are dropped.

    Returns
    -------
    Graph
        An EdgeCase Graph object with the same structure and attributes.

    Raises
    ------
    ImportError
        If NetworkX is not installed.
    TypeError
        If `nx_graph` isn't a NetworkX graph.
    ValueError
        If two nodes have the same `str()`, such as `1` and `"1"`.

    See Also
    --------
    to_networkx : Convert a graph to NetworkX, as a MultiGraph if it has parallel edges.
    from_igraph : Convert an igraph graph, with vertex names as labels.
    from_dict_of_dicts : Read the nested dicts of NetworkX's adjacency structure.

    Examples
    --------
    NetworkX's copy of Zachary's karate club stores each member's club as a node attribute and the
    number of contexts each pair met in as `weight`. The nodes are numbered, so the labels are the
    numbers as strings:

    ```{python}
    import networkx as nx

    import edgecase as ec

    karate = ec.from_networkx(nx.karate_club_graph())

    print(karate.count_nodes(), karate.count_edges(), karate.is_weighted())
    print(karate.get_graph_name())
    karate.get_node("0").attributes
    ```

    A MultiGraph keeps parallel edges, so the bridges of Königsberg survive a trip through
    NetworkX. All seven come back with their names; the MultiGraph's edge keys and the edge IDs
    that `to_networkx()` adds are dropped:

    ```{python}
    bridges = ec.to_networkx(ec.konigsberg(), multigraph=True)
    konigsberg = ec.from_networkx(bridges)

    print(konigsberg.count_nodes(), konigsberg.count_edges())
    konigsberg.get_edge_df(labels=True).head(3)
    ```
    """
    # Only availability matters here: the conversion uses methods on `nx_graph` itself.
    if importlib.util.find_spec("networkx") is None:
        raise ImportError(
            "NetworkX is required for graph conversion. Install it with: pip install networkx"
        )
    if not all(hasattr(nx_graph, name) for name in ("nodes", "edges", "graph", "is_directed")):
        raise TypeError(f"nx_graph= must be a NetworkX graph; got {type(nx_graph).__name__}")

    from edgecase.io import _build_graph, _code, _numeric_weight

    # Nodes keep their NetworkX attributes as given (`type`, `label` and the like are plain
    # attributes too); `str(node)` becomes the label
    nodes = [(node, str(node), dict(node_attrs)) for node, node_attrs in nx_graph.nodes(data=True)]

    # A numeric `weight` becomes the edge weight; the edge key, and the `edgecase_edge_id` that
    # `to_networkx()` adds, are dropped
    edges = []
    for u, v, edge_attrs in nx_graph.edges(data=True):
        edge_attrs = dict(edge_attrs)
        edge_attrs.pop("edgecase_edge_id", None)
        weight = _numeric_weight(edge_attrs.get("weight"))
        if weight is not None:
            del edge_attrs["weight"]
        edges.append((u, v, weight, edge_attrs))

    # Auto-detect if graph is weighted
    if weighted is None:
        weighted = any(weight is not None for _, _, weight, _ in edges)

    name = nx_graph.graph.get("name")
    return _build_graph(
        nodes,
        edges,
        nx_graph.is_directed(),
        weighted,
        name if isinstance(name, str) and name else None,
        _code("from_networkx", nx_graph),
    )


__all__ = ["to_networkx", "from_networkx"]

check_module(__name__)
