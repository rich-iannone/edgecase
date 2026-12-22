import ast
import html
import json
import math
import numbers
import os
import re
import uuid
import warnings
import xml.etree.ElementTree as ET
from array import array
from collections.abc import Mapping
from itertools import chain
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import polars as pl

from edgecase import cypher_temporal
from edgecase import vectors as _vectors
from edgecase._arguments import check_module, user_stacklevel
from edgecase.cypher import _TokenParser, cypher_error, labels_of, parse_create
from edgecase.graph import (
    Graph,
    _combine_arg,
    _combine_lookup,
    _exact_as_floats,
    _is_count,
    _mixed_items,
    _report_texts,
    _restore_types,
    _type_record,
    _value_kind,
)
from edgecase.steps import KIND_BUILD_EDGES, KIND_BUILD_NODES, LabelPairs, StepDelta
from edgecase.vectors import Vector


def from_matrix_market(
    filepath: Union[str, Path],
    directed: Optional[bool] = None,
    weighted: Optional[bool] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from a Matrix Market coordinate format file.

    Matrix Market is a standard format for representing sparse matrices and networks. This function
    reads coordinate format files (.mtx) and automatically detects graph properties from the header
    line:

    - Symmetry: 'symmetric' -> undirected, 'general' -> directed
    - Data type: 'pattern' -> unweighted, 'real'/'integer' -> weighted

    The function automatically converts 1-indexed node IDs (Matrix Market standard) to 0-indexed
    node IDs used internally.

    Parameters
    ----------
    filepath
        Path to the Matrix Market (.mtx) file.
    directed
        Whether to create a directed graph. If None (default), automatically detected from file
        header ('symmetric' -> False, 'general' -> True).
    weighted
        Whether the graph is weighted. If None (default), automatically detected from file header
        ('pattern' -> False, 'real'/'integer' -> True).
    graph_name
        Name for the graph.

    Returns
    -------
    Graph
        A graph constructed from the Matrix Market file

    See Also
    --------
    from_scipy_sparse_array : Build a graph from a SciPy sparse matrix.
    to_scipy_sparse_array : Convert a graph to a sparse matrix, for `scipy.io.mmwrite()`.
    from_graph6 : Read graph6, another compact format for graph collections.

    Notes
    -----
    - Matrix Market files use 1-based indexing, which is automatically converted to 0-based indexing
    - Only coordinate format (sparse) is supported
    - Header format: %%MatrixMarket matrix coordinate <type> <symmetry>
      * Symmetry: 'symmetric' -> undirected, 'general' -> directed
      * Type: 'pattern' -> unweighted, 'real'/'integer' -> weighted
    - Parameters `directed` and `weighted` override auto-detection when provided

    Examples
    --------
    The header line says how to read the rest. Here `pattern symmetric` (as in many SuiteSparse
    collection files) means no values and an undirected graph, with each edge listed once:

    ```{python}
    import tempfile
    from pathlib import Path

    import edgecase as ec

    folder = Path(tempfile.mkdtemp())
    (folder / "ring.mtx").write_text(
        "%%MatrixMarket matrix coordinate pattern symmetric\\n"
        "% a ring of four\\n"
        "4 4 4\\n"
        "2 1\\n"
        "3 2\\n"
        "4 3\\n"
        "4 1\\n"
    )
    ring = ec.from_matrix_market(folder / "ring.mtx")

    print(ring.is_directed(), ring.is_weighted())
    ring.get_edges_str_repr(use_labels=True)
    ```

    The file's rows are numbered from 1, and the nodes are labeled from `"0"`, as in SciPy. EdgeCase
    doesn't write Matrix Market itself, but SciPy writes a graph's sparse matrix. The towns network
    comes back with its 26 roads and their distances, but a matrix has no place for the town names,
    which are lost:

    ```{python}
    import scipy.io

    towns = ec.towns()
    scipy.io.mmwrite(folder / "towns.mtx", ec.to_scipy_sparse_array(towns))
    copy = ec.from_matrix_market(folder / "towns.mtx")

    print(copy.count_nodes(), copy.count_edges(), copy.is_weighted())
    copy.get_node_df()["label"].head(3).to_list()
    ```
    """
    filepath = Path(filepath)

    # Parse header to detect graph properties
    detected_directed = None
    detected_weighted = None

    with open(filepath, "r", encoding="utf-8") as f:
        first_line = f.readline().strip()

        # Parse Matrix Market header: %%MatrixMarket matrix coordinate <type> <symmetry>
        if first_line.startswith("%%MatrixMarket"):
            parts = first_line.lower().split()

            # Check symmetry (last part)
            if len(parts) >= 5:
                symmetry = parts[4]
                if symmetry == "symmetric":
                    detected_directed = False
                elif symmetry in ("general", "skew-symmetric"):
                    detected_directed = True

            # Check data type (4th part)
            if len(parts) >= 4:
                data_type = parts[3]
                if data_type == "pattern":
                    detected_weighted = False
                elif data_type in ("real", "integer", "complex"):
                    detected_weighted = True

    # Use provided values or fall back to detected values or defaults
    use_directed = (
        directed
        if directed is not None
        else (detected_directed if detected_directed is not None else False)
    )
    use_weighted = (
        weighted
        if weighted is not None
        else (detected_weighted if detected_weighted is not None else False)
    )

    # Read the entries and add them in Rust (a line parsed in Python and an edge added through
    # a DataFrame used to cost about 4 µs and 400 bytes)
    graph = Graph(directed=use_directed, weighted=use_weighted, graph_name=graph_name)
    first = graph._graph.next_node_id
    labels, sources, targets = graph._graph._add_matrix_market(str(filepath))
    typecode = "I" if graph._graph.next_node_id <= 2**32 else "Q"
    pairs = LabelPairs(labels, array(typecode, sources), array(typecode, targets), first)
    code = _code("from_matrix_market", filepath)
    graph._record_step(
        KIND_BUILD_NODES,
        "from_matrix_market",
        code,
        delta=StepDelta(nodes_added=labels, edges_added=pairs),
    )

    return graph


# =============================================================================
# Shared helpers
# =============================================================================

# Namespace for the `json` marker EdgeCase puts on GraphML keys and GEXF attributes whose values
# are JSON-encoded (lists, dicts, mixed types), so they read back as the original values
_EC_NS = "https://github.com/rich-iannone/edgecase"
_EC_JSON = f"{{{_EC_NS}}}json"

_GRAPHML_NS = "http://graphml.graphdrawing.org/xmlns"

_GEXF_VERSIONS = {
    "1.2draft": ("http://www.gexf.net/1.2draft", "http://www.gexf.net/1.2draft/viz", "1.2"),
    "1.3": ("http://gexf.net/1.3", "http://gexf.net/1.3/viz", "1.3"),
}


def _code(func: str, *sources: Any) -> str:
    """The code string recorded in a reader's build step, e.g. `from_gml('net.gml')`."""
    args = []
    for source in sources:
        if isinstance(source, Path):
            source = str(source)
        if source is None or (isinstance(source, (str, bytes)) and len(source) <= 60):
            args.append(repr(source))
        else:
            args.append(f"<{type(source).__name__}>")
    return f"{func}({', '.join(args)})"


def _build_graph(
    nodes: list[tuple[Any, Optional[str], dict]],
    edges: list[tuple[Any, Any, Optional[float], dict]],
    directed: bool,
    weighted: bool,
    graph_name: Optional[str],
    code: str,
    keys_are_ids: bool = False,
    edge_ids: Optional[list[int]] = None,
) -> Graph:
    """
    Build a graph from parsed file contents, recording it as a single step.

    `nodes` holds `(file_key, label, attributes)` in file order and `edges` holds
    `(source_key, target_key, weight, attributes)`. Edges may name keys with no node entry; those
    nodes are created, labeled with the key. A node without a label is labeled with its key. When
    the labels aren't unique (common in Gephi and Cytoscape exports, where the label is only a
    display name), every node is labeled with its key instead and the file's label is kept in a
    `name` attribute (`file_label` if `name` is taken).

    The nodes are numbered in order unless `keys_are_ids`, when the keys (all positive integers)
    are the node IDs. `edge_ids`, if given, are the IDs of the edges.
    """
    keys, labels, node_attrs = (list(c) for c in zip(*nodes)) if nodes else ([], [], [])
    sources, targets, weights, edge_attrs = (
        (list(c) for c in zip(*edges)) if edges else ([], [], [], [])
    )
    return _build_columns(
        keys,
        labels,
        [_clean(attrs) for attrs in node_attrs],
        sources,
        targets,
        weights,
        [_clean(attrs) for attrs in edge_attrs],
        directed,
        weighted,
        graph_name,
        code,
        keys_are_ids,
        edge_ids,
    )


def _build_columns(
    keys: list,
    labels: Optional[list],
    node_attrs: Optional[list[Optional[dict]]],
    sources: list,
    targets: list,
    weights: Optional[list[Optional[float]]],
    edge_attrs: Optional[list[Optional[dict]]],
    directed: bool,
    weighted: bool,
    graph_name: Optional[str],
    code: str,
    keys_are_ids: bool = False,
    edge_ids: Optional[list[int]] = None,
) -> Graph:
    """`_build_graph()` from columns: the nodes' keys, labels and attributes, and the edges'
    source and target keys, weights and attributes. Each attribute is a dict without `None`
    values or `None`, and `labels`, `node_attrs`, `weights` or `edge_attrs` can be `None` for
    none at all."""
    keys = list(keys)
    index = dict(zip(keys, range(len(keys))))
    if len(index) < len(keys):
        seen: set = set()
        dupe = next(key for key in keys if key in seen or seen.add(key))
        raise ValueError(f"Node id {dupe!r} appears more than once in the file")
    given = len(keys)
    for key in chain.from_iterable(zip(sources, targets)):
        if key not in index:
            index[key] = len(keys)
            keys.append(key)

    if labels is None:
        resolved = [str(key) for key in keys]
    else:
        resolved = [str(key) if label is None else str(label) for key, label in zip(keys, labels)]
        resolved += [str(key) for key in keys[given:]]
    if len(set(resolved)) < len(resolved):
        seen = set()
        dupe = next(label for label in resolved if label in seen or seen.add(label))
        by_key = [str(key) for key in keys]
        if len(set(by_key)) < len(by_key):
            raise ValueError(f"Node label {dupe!r} is used by more than one node")
        named = node_attrs is not None and any(a is not None and "name" in a for a in node_attrs)
        attr = "file_label" if named else "name"
        warnings.warn(
            f"Node label {dupe!r} is used by more than one node, so the file's node ids are used "
            f"as labels instead; the labels from the file are kept in the {attr!r} attribute",
            stacklevel=user_stacklevel(),
        )
        node_attrs = [None] * given if node_attrs is None else list(node_attrs)
        for i, label in enumerate(labels):
            if label is not None:
                node_attrs[i] = {**(node_attrs[i] or {}), attr: str(label)}
        resolved = by_key
    if node_attrs is not None:
        node_attrs = node_attrs + [None] * (len(keys) - given)

    graph = Graph(directed=directed, weighted=weighted, graph_name=graph_name)
    first = graph._graph.next_node_id
    graph._graph.add_nodes_from(resolved, node_attrs, keys if keys_are_ids else None)
    ids = keys if keys_are_ids else range(first, first + len(keys))
    # The step log reads each edge's labels from the positions of its ends among the nodes
    typecode = "I" if len(keys) <= 2**32 else "Q"
    source_at = array(typecode, map(index.__getitem__, sources))
    target_at = array(typecode, map(index.__getitem__, targets))
    graph._graph.add_edges_from(
        [ids[s] for s in source_at],
        [ids[t] for t in target_at],
        weights if weighted else None,
        edge_attrs,
        edge_ids,
    )
    pairs = LabelPairs(resolved, source_at, target_at)

    method = code.split("(", 1)[0]
    graph._record_step(
        KIND_BUILD_NODES, method, code, delta=StepDelta(nodes_added=resolved, edges_added=pairs)
    )
    return graph


def _clean(attrs: dict) -> Optional[dict]:
    """Drop `None` values; `None` for an empty dict (what the Rust constructors expect)."""
    kept = {k: v for k, v in attrs.items() if v is not None}
    return kept or None


def _nodes_of(graph: Graph) -> list[tuple[int, Optional[str], dict]]:
    """`(id, label, attributes)` for every node, in ID order."""
    out = []
    for nid in sorted(graph.get_node_ids(limit=None)):
        node = graph.get_node(nid)
        out.append((nid, node.label, dict(node.attributes or {})))
    return out


def _edges_of(graph: Graph) -> list[tuple[int, int, Optional[float], dict]]:
    """`(source_id, target_id, weight, attributes)` for every edge, in ID order."""
    out = []
    for eid, _, _ in sorted(graph._graph.edges()):
        edge = graph.get_edge(eid)
        out.append((edge.source, edge.target, edge.weight, dict(edge.attributes or {})))
    return out


def _node_keys(nodes: list[tuple[int, Optional[str], dict]]) -> dict[int, str]:
    """The id each node gets in a file: its label, or (if unlabeled) a string of its ID."""
    taken = {label for _, label, _ in nodes if label is not None}
    keys: dict[int, str] = {}
    for nid, label, _ in nodes:
        if label is None:
            label = str(nid)
            while label in taken:
                label = f"n{label}"
            taken.add(label)
        keys[nid] = label
    return keys


def _has_parallel_edges(edges: list, directed: bool) -> bool:
    seen = set()
    for source, target, _, _ in edges:
        pair = (source, target) if directed else (min(source, target), max(source, target))
        if pair in seen:
            return True
        seen.add(pair)
    return False


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _numeric_weight(value: Any) -> Optional[float]:
    """`value` as a float if it's a real number (NumPy's too, `bool` excluded), else `None`."""
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return float(value)
    return None


def _xy(value: Any) -> Optional[tuple[float, float]]:
    """An `(x, y)` position from a 2- or 3-item sequence of finite numbers, else `None`."""
    if isinstance(value, (list, tuple)) and len(value) in (2, 3) and all(map(_is_number, value)):
        x, y = float(value[0]), float(value[1])
        if math.isfinite(x) and math.isfinite(y):
            return x, y
    return None


def _value_type(values: list) -> str:
    """The typed-attribute type for a set of values: boolean, long, double, string or json."""
    if all(isinstance(v, bool) for v in values):
        return "boolean"
    if all(isinstance(v, int) and not isinstance(v, bool) for v in values):
        return "long"
    if all(_is_number(v) for v in values):
        return "double"
    if all(isinstance(v, str) for v in values):
        return "string"
    return "json"


def _json_default(value: Any) -> Any:
    """How JSON writes a value it has no type for: a `Vector` as its list of numbers, and
    anything else as its string."""
    if isinstance(value, Vector):
        return value.tolist()
    return str(value)


def _encode_value(value: Any, kind: str) -> str:
    if kind == "boolean":
        return "true" if value else "false"
    if kind == "long":
        return str(value)
    if kind == "double":
        return repr(float(value))
    if kind == "string":
        return value
    return json.dumps(value, default=_json_default)


def _decode_value(text: str, kind: str, is_json: bool = False) -> Any:
    """Decode a typed attribute value (GraphML `attr.type` or GEXF `type`)."""
    if is_json:
        try:
            return json.loads(text)
        except ValueError:
            return text
    kind = kind.lower()
    try:
        if kind == "boolean":
            lowered = text.strip().lower()
            if lowered in ("true", "1"):
                return True
            if lowered in ("false", "0"):
                return False
            return text
        if kind in ("int", "long", "integer", "short", "byte"):
            try:
                return int(text)
            except ValueError:
                return float(text)
        if kind in ("float", "double"):
            return float(text)
    except ValueError:
        return text
    return text


def _typed_columns(rows: list[dict]) -> dict[str, str]:
    """Attribute name -> value type, over every non-`None` value in `rows` (names sorted)."""
    values: dict[str, list] = {}
    for row in rows:
        for name, value in row.items():
            if value is not None:
                values.setdefault(name, []).append(value)
    return {name: _value_type(values[name]) for name in sorted(values)}


def _local(tag: str) -> str:
    """An XML tag without its namespace."""
    return tag.rsplit("}", 1)[-1]


def _namespace(tag: str) -> str:
    """The `{namespace}` prefix of an XML tag ('' if it has none)."""
    return tag[: tag.index("}") + 1] if tag.startswith("{") else ""


def _write_xml(root: "ET.Element", filepath: Union[str, Path]) -> None:
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(Path(filepath), encoding="utf-8", xml_declaration=True)


def _load_json(source: Union[dict, list, str, bytes, Path]) -> Any:
    """JSON data from a dict/list, a JSON string or bytes, or a path to a JSON file."""
    if isinstance(source, (dict, list)):
        return source
    if isinstance(source, bytes):
        return json.loads(source)
    if isinstance(source, str) and source.lstrip()[:1] in ("{", "["):
        return json.loads(source)
    with open(Path(source), encoding="utf-8") as f:
        return json.load(f)


def _write_json(data: dict, filepath: Union[str, Path]) -> None:
    with open(Path(filepath), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)
        f.write("\n")


# =============================================================================
# GraphML I/O
# =============================================================================


def from_graphml(
    filepath: Union[str, Path],
    directed: Optional[bool] = None,
    weighted: Optional[bool] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from a GraphML file.

    GraphML is an XML-based format used by Cytoscape, Gephi, yEd, igraph, NetworkX and many
    bioinformatics tools. Every `<data>` value is read with the type its `<key>` declares (boolean,
    int, long, float, double or string), and a key's `<default>` fills in for elements without a
    value. Node and edge attributes all come through, `type` and `rel` included.

    A node's label comes from a node key named `label` if there is one, and otherwise from the
    node's `id`. An edge key named `weight` sets edge weights. Only the first `<graph>` element is
    read; nodes and edges in nested graphs are included in it.

    Parameters
    ----------
    filepath
        Path to the GraphML (.graphml) file.
    directed
        Whether to create a directed graph. If `None`, detected from the `edgedefault` attribute of
        the `<graph>` element.
    weighted
        Whether the graph has weights. If `None`, detected from the presence of a `weight` key for
        edges.
    graph_name
        Name for the graph. If `None`, uses the graph's `name` data (as NetworkX writes it), or
        else the `id` attribute of the `<graph>` element.

    Returns
    -------
    Graph
        A graph constructed from the GraphML file, built as a single step.

    See Also
    --------
    to_graphml : Write a graph to a GraphML file, with typed keys.
    from_gexf : Read a Gephi GEXF file, with node positions and colors.
    from_networkx : Convert a NetworkX graph directly, without a file.

    Examples
    --------
    A GraphML file from another tool declares each attribute's type in a `<key>`, and may give it a
    `<default>`. Here only TP53 is marked `essential`, so the other two genes get the default:

    ```{python}
    import tempfile
    from pathlib import Path

    import edgecase as ec

    folder = Path(tempfile.mkdtemp())
    (folder / "genes.graphml").write_text('''\\
    <?xml version="1.0" encoding="UTF-8"?>
    <graphml xmlns="http://graphml.graphdrawing.org/xmlns">
      <key id="d0" for="node" attr.name="label" attr.type="string"/>
      <key id="d1" for="node" attr.name="essential" attr.type="boolean">
        <default>false</default>
      </key>
      <key id="d2" for="edge" attr.name="weight" attr.type="double"/>
      <graph edgedefault="undirected">
        <node id="n0"><data key="d0">TP53</data>
          <data key="d1">true</data></node>
        <node id="n1"><data key="d0">MDM2</data></node>
        <node id="n2"><data key="d0">CDKN1A</data></node>
        <edge source="n0" target="n1"><data key="d2">0.99</data></edge>
        <edge source="n0" target="n2"><data key="d2">0.95</data></edge>
      </graph>
    </graphml>
    ''')
    genes = ec.from_graphml(folder / "genes.graphml")

    genes.get_node_df()
    ```

    A graph written by `to_graphml()` comes back with its attributes' types, lists included. The
    metro's stations keep their lines and zones, and its edges their weights:

    ```{python}
    ec.to_graphml(ec.metro(), folder / "metro.graphml")
    metro = ec.from_graphml(folder / "metro.graphml")

    print(metro.count_nodes(), metro.count_edges(), metro.is_weighted())
    metro.get_node("Market").attributes
    ```

    The one change is that a position written as a tuple comes back as a list, since JSON has no
    tuples.
    """
    root = ET.parse(Path(filepath)).getroot()
    ns = _namespace(root.tag)

    keys: dict[str, dict] = {}
    for key in root.iter(f"{ns}key"):
        default = key.find(f"{ns}default")
        keys[key.get("id", "")] = {
            "for": key.get("for", "all"),
            "name": key.get("attr.name") or key.get("id", ""),
            "type": key.get("attr.type", "string"),
            "json": key.get(_EC_JSON) == "true",
            "default": None if default is None else default.text,
        }

    graph_elem = root.find(f".//{ns}graph")
    if graph_elem is None:
        raise ValueError("No <graph> element found in GraphML file")

    if directed is None:
        directed = graph_elem.get("edgedefault", "undirected") == "directed"
    if weighted is None:
        weighted = any(k["name"] == "weight" and k["for"] in ("edge", "all") for k in keys.values())

    defaults = {
        domain: {
            k["name"]: _decode_value(k["default"], k["type"], k["json"])
            for k in keys.values()
            if k["default"] is not None and k["for"] in (domain, "all")
        }
        for domain in ("graph", "node", "edge")
    }

    def read_data(elem: "ET.Element", domain: str) -> dict:
        values = dict(defaults[domain])
        for data in elem.findall(f"{ns}data"):
            if len(data):
                # Structured content (e.g. yEd's graphics elements) has no plain value
                continue
            key = keys.get(data.get("key", ""))
            text = data.text or ""
            if key is None:
                values[data.get("key", "")] = text
            elif text.strip() or key["type"] == "string":
                values[key["name"]] = _decode_value(text, key["type"], key["json"])
        return values

    if graph_name is None:
        name = read_data(graph_elem, "graph").get("name")
        graph_name = name if isinstance(name, str) else graph_elem.get("id")

    nodes = []
    for node in graph_elem.iter(f"{ns}node"):
        values = read_data(node, "node")
        label = values.pop("label", None)
        nodes.append((node.get("id", ""), label, values))

    edges = []
    for edge in graph_elem.iter(f"{ns}edge"):
        values = read_data(edge, "edge")
        weight = None
        if _is_number(values.get("weight")):
            weight = float(values.pop("weight"))
        edges.append((edge.get("source", ""), edge.get("target", ""), weight, values))

    return _build_graph(
        nodes, edges, directed, weighted, graph_name, _code("from_graphml", filepath)
    )


def to_graphml(
    graph: Graph,
    filepath: Union[str, Path],
) -> None:
    """
    Write a graph to a GraphML file.

    Each node is written with its label as its `id` (unlabeled nodes get their numeric ID), and
    every node and edge attribute is written as typed `<data>`: booleans as `boolean`, integers as
    `long`, other numbers as `double` and strings as `string`. Lists, dicts and attributes with
    mixed types are stored as JSON strings, marked so that `from_graphml()` decodes them again.
    Edge weights go in a `weight` key. The file can be read by NetworkX, igraph, Gephi, Cytoscape
    and yEd.

    Parameters
    ----------
    graph
        The graph to write.
    filepath
        Output file path.

    See Also
    --------
    from_graphml : Read a GraphML file, decoding the values stored as JSON.
    to_gexf : Write a graph for Gephi, with dynamic and visual attributes.
    to_networkx : Convert a graph to NetworkX directly, without a file.

    Examples
    --------
    The metro network's stations carry three kinds of attribute: a list of lines, a position pair
    and a zone number. Each gets a typed `<key>` (shown here from `for=` on), and the list and the
    pair are marked as JSON:

    ```{python}
    import tempfile
    from pathlib import Path

    import edgecase as ec

    path = Path(tempfile.mkdtemp()) / "metro.graphml"
    ec.to_graphml(ec.metro(), path)

    for key in path.read_text().splitlines()[2:9]:
        print(key.strip().split(" ", 2)[2])
    ```

    `from_graphml()` decodes them again, so the stations come back as they were (the position as a
    list rather than a tuple):

    ```{python}
    copy = ec.from_graphml(path)

    print(copy.count_nodes(), copy.count_edges(), copy.is_weighted())
    copy.get_node("Market").attributes
    ```

    The JSON marker is EdgeCase's own, so other tools read those values as strings. NetworkX gets
    the zone as a number but the lines as text:

    ```{python}
    import networkx as nx

    nx.read_graphml(path).nodes["Market"]
    ```
    """
    nodes = _nodes_of(graph)
    edges = _edges_of(graph)
    node_keys = _node_keys(nodes)
    edge_rows = [
        {**attrs, "weight": weight} if weight is not None else attrs
        for _, _, weight, attrs in edges
    ]

    root = ET.Element(
        "graphml",
        {
            "xmlns": _GRAPHML_NS,
            "xmlns:xsi": "http://www.w3.org/2001/XMLSchema-instance",
            "xsi:schemaLocation": f"{_GRAPHML_NS} {_GRAPHML_NS}/1.0/graphml.xsd",
        },
    )

    key_ids: dict[str, dict[str, tuple[str, str]]] = {}
    count = 0
    graph_name = graph.get_graph_name()
    domains = (
        ("graph", [{"name": graph_name}] if graph_name else []),
        ("node", [attrs for _, _, attrs in nodes]),
        ("edge", edge_rows),
    )
    for domain, rows in domains:
        key_ids[domain] = {}
        for name, kind in _typed_columns(rows).items():
            attrib = {
                "id": f"d{count}",
                "for": domain,
                "attr.name": name,
                "attr.type": "string" if kind == "json" else kind,
            }
            if kind == "json":
                attrib["edgecase:json"] = "true"
                root.set("xmlns:edgecase", _EC_NS)
            ET.SubElement(root, "key", attrib)
            key_ids[domain][name] = (f"d{count}", kind)
            count += 1

    def add_data(elem: "ET.Element", values: dict, domain: str) -> None:
        for name, value in values.items():
            if value is not None:
                key_id, kind = key_ids[domain][name]
                ET.SubElement(elem, "data", key=key_id).text = _encode_value(value, kind)

    graph_attrib = {"edgedefault": "directed" if graph.is_directed() else "undirected"}
    if graph_name:
        graph_attrib["id"] = graph_name
    graph_elem = ET.SubElement(root, "graph", graph_attrib)
    if graph_name:
        add_data(graph_elem, {"name": graph_name}, "graph")

    for nid, _, attrs in nodes:
        add_data(ET.SubElement(graph_elem, "node", id=node_keys[nid]), attrs, "node")
    for (source, target, _, _), values in zip(edges, edge_rows):
        elem = ET.SubElement(graph_elem, "edge", source=node_keys[source], target=node_keys[target])
        add_data(elem, values, "edge")

    _write_xml(root, filepath)


# =============================================================================
# GML I/O
# =============================================================================

_GML_KEY = re.compile(r"[A-Za-z][A-Za-z0-9_]*$")
_GML_INT = re.compile(r"[+-]?\d+$")
_GML_FLOAT = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$|[+-]?(INF|NAN)$", re.IGNORECASE)


def from_gml(
    filepath: Union[str, Path],
    directed: Optional[bool] = None,
    weighted: Optional[bool] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from a GML (Graph Modelling Language) file.

    GML is a hierarchical ASCII-based format common in network science tools. Every key in a
    `node` or `edge` block other than `id`, `label`, `source` and `target` becomes an attribute:
    numbers stay numbers, HTML entities in strings (`&quot;`, `&#233;`) are decoded, a key repeated
    within a block becomes a list, and a nested block (such as `graphics [ ... ]`) becomes a dict.

    A node's label comes from its `label` key, and otherwise from its `id`. An edge's weight comes
    from its `weight` key or, when no edge in the file has one, from `value`.

    Parameters
    ----------
    filepath
        Path to the GML file.
    directed
        Whether to create a directed graph. If `None`, detected from the `directed` field in the
        `graph` block (0 = undirected, 1 = directed).
    weighted
        Whether the graph has weights. If `None`, detected from the presence of `weight` (or
        `value`) fields on edges.
    graph_name
        Name for the graph. If `None`, uses the `name` (or `label`) field of the `graph` block.

    Returns
    -------
    Graph
        A graph constructed from the GML file, built as a single step.

    See Also
    --------
    to_gml : Write a graph to a GML file, with lists as repeated keys.
    from_graphml : Read a GraphML file, with typed attributes.
    from_pajek : Read a Pajek file, with coordinates as positions.

    Examples
    --------
    A GML file from another tool may encode accents as HTML entities, keep drawing details in a
    nested `graphics` block, and give edge weights as `value`. Here the weights are flights a week:

    ```{python}
    import tempfile
    from pathlib import Path

    import edgecase as ec

    folder = Path(tempfile.mkdtemp())
    (folder / "flights.gml").write_text('''\\
    graph [
      directed 1
      node [ id 0 label "S&#227;o Paulo" graphics [ x 10.0 y 20.0 ] ]
      node [ id 1 label "Rio de Janeiro" graphics [ x 40.0 y 25.0 ] ]
      node [ id 2 label "Bras&#237;lia" graphics [ x 15.0 y 60.0 ] ]
      edge [ source 0 target 1 value 210 ]
      edge [ source 0 target 2 value 95 ]
      edge [ source 1 target 2 value 60 ]
    ]
    ''')
    flights = ec.from_gml(folder / "flights.gml")

    print(flights.get_edge_df()["weight"].to_list())
    print(flights.get_node("São Paulo").attributes)
    flights.get_edges_str_repr(use_labels=True)
    ```

    A graph written by `to_gml()` comes back with its counts and weights. Lists come back as lists
    when they have two or more items, since GML writes them as repeated keys, but a list of one item
    reads back as a single value: the metro's Mill Lane is on the Red line only.

    ```{python}
    ec.to_gml(ec.metro(), folder / "metro.gml")
    metro = ec.from_gml(folder / "metro.gml")

    print(metro.count_nodes(), metro.count_edges(), metro.is_weighted())
    [metro.get_node(s).attributes["lines"] for s in ["Westgate", "Mill Lane"]]
    ```
    """
    with open(Path(filepath), encoding="utf-8") as f:
        content = f.read()

    parsed = _gml_parse(_gml_tokenize(content))

    graph_block = next(
        (val for key, val in parsed if key == "graph" and isinstance(val, list)), None
    )
    if graph_block is None:
        raise ValueError("No 'graph' block found in GML file")

    props = _gml_dict([(k, v) for k, v in graph_block if k not in ("node", "edge")])
    if directed is None:
        directed = props.get("directed") == 1
    if graph_name is None:
        name = props.get("name", props.get("label"))
        graph_name = name if isinstance(name, str) else None

    nodes = []
    for key, block in graph_block:
        if key == "node" and isinstance(block, list):
            values = _gml_dict(block)
            if "id" not in values:
                raise ValueError("A GML node block has no 'id'")
            node_id = values.pop("id")
            label = values.pop("label", None)
            nodes.append((node_id, None if label is None else str(label), values))

    edge_blocks = [block for key, block in graph_block if key == "edge" and isinstance(block, list)]
    weight_key = "weight" if any(k == "weight" for b in edge_blocks for k, _ in b) else "value"
    edges = []
    for block in edge_blocks:
        values = _gml_dict(block)
        if "source" not in values or "target" not in values:
            raise ValueError("A GML edge block needs both a 'source' and a 'target'")
        source, target = values.pop("source"), values.pop("target")
        weight = None
        if _is_number(values.get(weight_key)):
            weight = float(values.pop(weight_key))
        edges.append((source, target, weight, values))

    if weighted is None:
        weighted = any(weight is not None for _, _, weight, _ in edges)

    return _build_graph(nodes, edges, directed, weighted, graph_name, _code("from_gml", filepath))


def _gml_tokenize(text: str) -> list[str]:
    """Tokenize GML text into a flat list of tokens."""
    tokens: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c in " \t\r\n":
            i += 1
        elif c == "#":
            while i < n and text[i] != "\n":
                i += 1
        elif c in "[]":
            tokens.append(c)
            i += 1
        elif c == '"':
            j = i + 1
            while j < n and text[j] != '"':
                if text[j] == "\\":
                    j += 1
                j += 1
            tokens.append(text[i : j + 1])
            i = j + 1
        else:
            j = i
            while j < n and text[j] not in ' \t\r\n[]"#':
                j += 1
            tokens.append(text[i:j])
            i = j
    return tokens


def _gml_parse(tokens: list[str]) -> list:
    """Parse tokenized GML into nested `(key, value)` lists, with values decoded."""
    pos = 0

    def block(depth: int) -> list:
        nonlocal pos
        items: list = []
        while pos < len(tokens):
            key = tokens[pos]
            if key == "]":
                if depth == 0:
                    raise ValueError("Unexpected ']' in GML file")
                pos += 1
                return items
            if pos + 1 >= len(tokens) or tokens[pos + 1] == "]":
                raise ValueError(f"GML key {key!r} has no value")
            value = tokens[pos + 1]
            pos += 2
            items.append((key, block(depth + 1) if value == "[" else _gml_value(value)))
        if depth:
            raise ValueError("Unclosed '[' in GML file")
        return items

    return block(0)


def _gml_value(token: str) -> Any:
    if token.startswith('"'):
        return html.unescape(token[1:-1])
    if _GML_INT.match(token):
        return int(token)
    if _GML_FLOAT.match(token):
        return float(token)
    return token


def _gml_dict(items: list) -> dict:
    """A block's `(key, value)` pairs as a dict: repeated keys gather into lists."""
    out: dict = {}
    repeated: set = set()
    for key, value in items:
        if isinstance(value, list):
            value = _gml_dict(value)
        if key in repeated:
            out[key].append(value)
        elif key in out:
            out[key] = [out[key], value]
            repeated.add(key)
        else:
            out[key] = value
    return out


def _gml_str(text: str) -> str:
    """A quoted GML string; `&`, `"` and non-ASCII characters become HTML entities."""
    text = text.replace("&", "&amp;").replace('"', "&quot;")
    return '"' + "".join(c if 32 <= ord(c) < 127 else f"&#{ord(c)};" for c in text) + '"'


def _gml_lines(key: str, value: Any, indent: str, reserved: tuple = ()) -> list[str]:
    """GML lines for one attribute (lists become repeated keys, dicts nested blocks)."""
    if value is None:
        return []
    if not _GML_KEY.match(key) or key in reserved:
        raise ValueError(
            f"Attribute name {key!r} can't be written to GML: names must start with a letter and "
            f"hold only letters, digits and underscores, and {', '.join(reserved)} are reserved"
            if reserved
            else f"Attribute name {key!r} can't be written to GML: names must start with a letter "
            "and hold only letters, digits and underscores"
        )
    if isinstance(value, bool):
        return [f"{indent}{key} {int(value)}"]
    if isinstance(value, int):
        return [f"{indent}{key} {value}"]
    if isinstance(value, float):
        if math.isnan(value):
            return [f"{indent}{key} NAN"]
        if math.isinf(value):
            return [f"{indent}{key} {'-' if value < 0 else ''}INF"]
        return [f"{indent}{key} {value!r}"]
    if isinstance(value, dict):
        lines = [f"{indent}{key} ["]
        for k, v in value.items():
            lines.extend(_gml_lines(str(k), v, indent + "  "))
        return lines + [f"{indent}]"]
    if isinstance(value, (list, tuple)):
        return [line for item in value for line in _gml_lines(key, item, indent)]
    return [f"{indent}{key} {_gml_str(str(value))}"]


def to_gml(
    graph: Graph,
    filepath: Union[str, Path],
) -> None:
    """
    Write a graph to a GML file.

    Nodes are written with their numeric IDs as `id` and their labels as `label`; edges with
    their weights as `weight`. Every attribute is written too: numbers and strings as they are,
    booleans as `1` and `0` (GML has no boolean type), lists as repeated keys and dicts as nested
    blocks. A graph with parallel edges is marked `multigraph 1` so NetworkX accepts it.

    Parameters
    ----------
    graph
        The graph to write.
    filepath
        Output file path.

    Raises
    ------
    ValueError
        If an attribute name isn't a valid GML key (a letter followed by letters, digits and
        underscores), or a node attribute is named `id` or `label`, or an edge attribute is named
        `source` or `target`.

    See Also
    --------
    from_gml : Read a GML file, turning repeated keys into lists.
    to_graphml : Write a graph to GraphML, which keeps every attribute's type.
    to_pajek : Write a graph for Pajek, with positions as coordinates.

    Examples
    --------
    GML has numbers and strings but no lists, so each metro station's lines and position are
    written as repeated keys:

    ```{python}
    import tempfile
    from pathlib import Path

    import edgecase as ec

    path = Path(tempfile.mkdtemp()) / "metro.gml"
    ec.to_gml(ec.metro(), path)

    print("\\n".join(path.read_text().splitlines()[:20]))
    ```

    Reading the file back gives the same 20 stations and 25 weighted links, but a list of one item
    is lost in the writing: Mill Lane is on the Red line only, and a single `lines` key reads back
    as a string:

    ```{python}
    copy = ec.from_gml(path)

    print(copy.count_nodes(), copy.count_edges(), copy.is_weighted())
    [copy.get_node(s).attributes["lines"] for s in ["Westgate", "Mill Lane"]]
    ```

    Booleans are lost the same way, written as `1` and `0` and read back as numbers. GraphML keeps
    both, as typed values.
    """
    nodes = _nodes_of(graph)
    edges = _edges_of(graph)

    lines = ["graph ["]
    lines.append(f"  directed {1 if graph.is_directed() else 0}")
    if _has_parallel_edges(edges, graph.is_directed()):
        lines.append("  multigraph 1")
    if graph.get_graph_name():
        lines.append(f"  name {_gml_str(graph.get_graph_name())}")

    for nid, label, attrs in nodes:
        lines.append("  node [")
        lines.append(f"    id {nid}")
        if label is not None:
            lines.append(f"    label {_gml_str(label)}")
        for key, value in attrs.items():
            lines.extend(_gml_lines(key, value, "    ", reserved=("id", "label")))
        lines.append("  ]")

    for source, target, weight, attrs in edges:
        lines.append("  edge [")
        lines.append(f"    source {source}")
        lines.append(f"    target {target}")
        values = {**attrs, "weight": weight} if weight is not None else attrs
        for key, value in values.items():
            lines.extend(_gml_lines(key, value, "    ", reserved=("source", "target")))
        lines.append("  ]")

    lines.append("]")

    with open(Path(filepath), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


# =============================================================================
# SIF I/O
# =============================================================================


def from_sif(
    filepath: Union[str, Path],
    directed: Optional[bool] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from a Simple Interaction Format (SIF) file.

    SIF is Cytoscape's native text format. Each line has the form::

        nodeA <interaction_type> nodeB [nodeC ...]

    A node with no interactions can appear alone on a line. Fields are separated by tabs or, in a
    file without tabs, by spaces. Each edge keeps its interaction type in its `rel` attribute, so
    `to_sif()` writes it back.

    Parameters
    ----------
    filepath
        Path to the SIF file.
    directed
        Whether to create a directed graph. Defaults to `False`.
    graph_name
        Name for the graph.

    Returns
    -------
    Graph
        A graph constructed from the SIF file, built as a single step.

    See Also
    --------
    to_sif : Write a graph to a SIF file, one line per source and type.
    from_tsv_edge_list : Read a delimited edge list, with weights.
    from_graphml : Read a GraphML file, with node and edge attributes.

    Examples
    --------
    Each SIF line is a source, an interaction type and one or more targets. Here proteins bind each
    other (`pp`), a drug acts on one of them (`pd`), and BRCA1 is listed alone, with no
    interactions:

    ```{python}
    import tempfile
    from pathlib import Path

    import edgecase as ec

    folder = Path(tempfile.mkdtemp())
    (folder / "p53.sif").write_text(
        "TP53\\tpp\\tMDM2\\tCDKN1A\\n"
        "nutlin-3\\tpd\\tMDM2\\n"
        "CDKN1A\\tpp\\tCDK2\\n"
        "BRCA1\\n"
    )
    p53 = ec.from_sif(folder / "p53.sif")

    print(p53.count_nodes(), p53.count_edges())
    p53.get_edge_df(labels=True)
    ```

    The interaction type is kept in `rel`, which `to_sif()` writes back. A file from `to_sif()`
    gives back its edges, but no attributes, since SIF has none: the proteins network comes back
    with all 31 proteins and 56 interactions and nothing else.

    ```{python}
    ec.to_sif(ec.proteins(), folder / "proteins.sif", interaction_type="pp")
    proteins = ec.from_sif(folder / "proteins.sif")

    print(proteins.count_nodes(), proteins.count_edges())
    proteins.get_node_df().columns
    ```
    """
    if directed is None:
        directed = False

    labels: dict[str, None] = {}
    edges = []
    with open(Path(filepath), encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split("\t")
            if len(parts) == 1:
                parts = line.split()

            source = parts[0].strip()
            labels.setdefault(source)
            if len(parts) < 3:
                continue
            rel = parts[1].strip()
            for target in parts[2:]:
                target = target.strip()
                if target:
                    labels.setdefault(target)
                    edges.append((source, target, None, {"rel": rel}))

    nodes = [(label, label, {}) for label in labels]
    return _build_graph(nodes, edges, directed, False, graph_name, _code("from_sif", filepath))


def to_sif(
    graph: Graph,
    filepath: Union[str, Path],
    interaction_type: str = "interacts_with",
) -> None:
    """
    Write a graph to a Simple Interaction Format (SIF) file.

    Each edge's interaction type is its `rel` attribute, or `interaction_type` for edges without
    one. Edges sharing a source and an interaction type are written on one line, and nodes with no
    edges on lines of their own. SIF has no place for weights or other attributes.

    Parameters
    ----------
    graph
        The graph to write.
    filepath
        Output file path.
    interaction_type
        The interaction type for edges with no `rel` attribute. Defaults to `"interacts_with"`.

    See Also
    --------
    from_sif : Read a SIF file, keeping each edge's interaction type.
    to_tsv_edge_list : Write a plain edge list, with weights.
    to_graphml : Write a graph to GraphML, which keeps the attributes too.

    Examples
    --------
    SIF is Cytoscape's plain interaction list. The proteins network's 56 interactions take 27
    lines, since each protein's partners share a line:

    ```{python}
    import tempfile
    from pathlib import Path

    import edgecase as ec

    proteins = ec.proteins()
    path = Path(tempfile.mkdtemp()) / "proteins.sif"
    ec.to_sif(proteins, path, interaction_type="pp")

    print("\\n".join(path.read_text().splitlines()[:5]))
    ```

    SIF keeps who interacts with whom, and how, but nothing about the proteins themselves. Read
    back, the network has all 31 proteins and 56 interactions, but no expression levels or pathways:

    ```{python}
    copy = ec.from_sif(path)

    print(copy.count_nodes(), copy.count_edges())
    copy.get_node_df().columns
    ```

    An attribute that relates two things can travel as edges instead. Four proteins have a
    `drug_target`; as edges with their own interaction type, the drugs go into the file:

    ```{python}
    targets = proteins.get_node_df().drop_nulls("drug_target")
    for row in targets.iter_rows(named=True):
        proteins.add_edge(row["drug_target"], row["label"], rel="pd",
                          auto_create_nodes=True)
    ec.to_sif(proteins, path, interaction_type="pp")

    print("\\n".join(path.read_text().splitlines()[-2:]))
    ```
    """
    nodes = _nodes_of(graph)
    keys = _node_keys(nodes)

    groups: dict[tuple[str, str], list[str]] = {}
    connected: set[int] = set()
    for source, target, _, attrs in _edges_of(graph):
        rel = attrs.get("rel")
        rel = interaction_type if rel is None else str(rel)
        groups.setdefault((keys[source], rel), []).append(keys[target])
        connected.update((source, target))

    with open(Path(filepath), "w", encoding="utf-8") as f:
        for (source, rel), targets in groups.items():
            f.write("\t".join([source, rel, *targets]) + "\n")
        for nid, _, _ in nodes:
            if nid not in connected:
                f.write(f"{keys[nid]}\n")


# =============================================================================
# TSV Edge List I/O
# =============================================================================


def from_tsv_edge_list(
    filepath: Union[str, Path],
    source_col: Union[str, int] = 0,
    target_col: Union[str, int] = 1,
    weight_col: Union[str, int, None] = None,
    directed: bool = False,
    graph_name: Optional[str] = None,
    delimiter: str = "\t",
    comment: str = "#",
    skip_rows: int = 0,
    has_header: bool = False,
) -> Graph:
    """
    Create a graph from a tab-separated (or custom-delimited) edge list file.

    Common export format from BioGRID, STRING, IntAct, and other databases. Lines with too few
    columns are skipped, and a weight that isn't a number leaves its edge without a weight.

    Parameters
    ----------
    filepath
        Path to the edge list file.
    source_col
        Column index (0-based int) or header name for source nodes.
    target_col
        Column index (0-based int) or header name for target nodes.
    weight_col
        Column index or header name for edge weights. If `None`, no weights.
    directed
        Whether to create a directed graph.
    graph_name
        Name for the graph.
    delimiter
        Column delimiter. Defaults to tab.
    comment
        Lines starting with this character are skipped.
    skip_rows
        Number of initial lines to skip (before header detection).
    has_header
        If `True`, the first non-skipped, non-comment line is treated as a header row and column
        names can be used for `source_col`, etc.

    Returns
    -------
    Graph
        A graph constructed from the edge list file, built as a single step.

    See Also
    --------
    to_tsv_edge_list : Write a graph's edges and weights as a delimited file.
    from_sif : Read Cytoscape's SIF, with interaction types.
    from_csv : Read node and edge tables, with attributes, from CSV.

    Examples
    --------
    Database exports such as STRING's put a comment or two above a header row, and score each
    interaction in a named column. With `has_header=True`, the columns can be picked by name:

    ```{python}
    import tempfile
    from pathlib import Path

    import edgecase as ec

    folder = Path(tempfile.mkdtemp())
    (folder / "string.txt").write_text(
        "# STRING v12, Homo sapiens\\n"
        "protein1 protein2 combined_score\\n"
        "TP53 MDM2 999\\n"
        "TP53 CDKN1A 998\\n"
        "MDM2 MDM4 991\\n"
    )
    string = ec.from_tsv_edge_list(
        folder / "string.txt",
        source_col="protein1",
        target_col="protein2",
        weight_col="combined_score",
        delimiter=" ",
        has_header=True,
    )

    string.get_edge_df(labels=True)
    ```

    A file from `to_tsv_edge_list()` has a header row too (`source`, `target` and `weight`). The
    towns network's 26 roads come back with their distances, but the towns' populations are lost,
    along with any town that has no roads:

    ```{python}
    towns = ec.towns()
    towns.add_node("Oakley", population=900)
    ec.to_tsv_edge_list(towns, folder / "roads.tsv")

    roads = ec.from_tsv_edge_list(
        folder / "roads.tsv", weight_col="weight", has_header=True
    )

    print(roads.count_nodes(), roads.count_edges(), roads.is_weighted())
    roads.get_node_df().columns
    ```

    Without `has_header=True`, the header row would be read as an edge from a node named `source`.
    """
    columns = {"source_col": source_col, "target_col": target_col, "weight_col": weight_col}
    named = [name for name, col in columns.items() if isinstance(col, str)]
    if named and not has_header:
        raise ValueError(f"{named[0]}={columns[named[0]]!r} names a column, so has_header=True")

    def column_index(name: str, header: list[str]) -> Optional[int]:
        col = columns[name]
        if not isinstance(col, str):
            return col
        if col not in header:
            raise ValueError(f"{name}={col!r} isn't in the header row: {header}")
        return header.index(col)

    indices: Optional[tuple] = None if has_header else (source_col, target_col, weight_col)
    labels: dict[str, None] = {}
    edges = []
    with open(Path(filepath), encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            if line_num <= skip_rows:
                continue
            stripped = line.strip()
            if not stripped or stripped.startswith(comment):
                continue

            # only the line break is trimmed, so a trailing empty field (a missing weight) stays
            cols = line.rstrip("\r\n").split(delimiter)
            if indices is None:
                header = [c.strip() for c in cols]
                indices = tuple(column_index(name, header) for name in columns)
                continue

            src_idx, tgt_idx, wgt_idx = indices
            needed = max(src_idx, tgt_idx, -1 if wgt_idx is None else wgt_idx)
            if len(cols) <= needed:
                continue
            source = cols[src_idx].strip()
            target = cols[tgt_idx].strip()
            if not source or not target:
                continue

            weight = None
            if wgt_idx is not None:
                try:
                    weight = float(cols[wgt_idx].strip())
                except ValueError:
                    pass

            labels.setdefault(source)
            labels.setdefault(target)
            edges.append((source, target, weight, {}))

    nodes = [(label, label, {}) for label in labels]
    weighted = weight_col is not None
    return _build_graph(
        nodes, edges, directed, weighted, graph_name, _code("from_tsv_edge_list", filepath)
    )


def to_tsv_edge_list(
    graph: Graph,
    filepath: Union[str, Path],
    delimiter: str = "\t",
    header: bool = True,
    weight: bool = True,
) -> None:
    """
    Write a graph to a tab-separated edge list file.

    Each edge is written as its source and target labels, followed by its weight in a weighted
    graph (left empty for an edge without one). Nodes with no edges and attributes aren't written.

    Parameters
    ----------
    graph
        The graph to write.
    filepath
        Output file path.
    delimiter
        Column delimiter. Defaults to tab.
    header
        Whether to write a header row.
    weight
        Whether to include a weight column (only if the graph is weighted).

    See Also
    --------
    from_tsv_edge_list : Read a delimited edge list, by column position or name.
    to_sif : Write a graph to Cytoscape's SIF, with interaction types.
    to_pandas_edgelist : Convert the edges to a pandas DataFrame, with attributes.

    Examples
    --------
    An edge list holds the edges and their weights, and nothing else. The towns network is weighted
    by road distance, so each line is a pair of towns and the kilometers between them, separated by
    tabs:

    ```{python}
    import tempfile
    from pathlib import Path

    import edgecase as ec

    towns = ec.towns()
    towns.add_node("Oakley", population=900)

    path = Path(tempfile.mkdtemp()) / "roads.tsv"
    ec.to_tsv_edge_list(towns, path)

    path.read_text().splitlines()[:4]
    ```

    The file starts with a header row, so it reads back with `has_header=True` and the weight column
    named. The 26 roads come back with their distances, but Oakley, a new town with no roads yet,
    is missing, and so are the populations:

    ```{python}
    copy = ec.from_tsv_edge_list(path, weight_col="weight", has_header=True)

    print(towns.count_nodes(), copy.count_nodes(), copy.count_edges())
    copy.get_node_df().columns
    ```
    """
    keys = _node_keys(_nodes_of(graph))
    include_weight = weight and graph.is_weighted()

    with open(Path(filepath), "w", encoding="utf-8") as f:
        if header:
            cols = ["source", "target"]
            if include_weight:
                cols.append("weight")
            f.write(delimiter.join(cols) + "\n")

        for source, target, edge_weight, _ in _edges_of(graph):
            parts = [keys[source], keys[target]]
            if include_weight:
                parts.append("" if edge_weight is None else repr(float(edge_weight)))
            f.write(delimiter.join(parts) + "\n")


# =============================================================================
# GEXF I/O
# =============================================================================


def from_gexf(
    filepath: Union[str, Path],
    directed: Optional[bool] = None,
    weighted: Optional[bool] = None,
    graph_name: Optional[str] = None,
    return_meta: bool = False,
) -> Union[Graph, tuple[Graph, dict[str, str]]]:
    """
    Create a graph from a GEXF file.

    GEXF is the XML format of Gephi. Versions 1.1draft, 1.2draft and 1.3 are read. Node and edge
    attributes declared in `<attributes>` blocks are read with their declared types (and their
    defaults); an edge's `label` and `kind` become attributes. Gephi's visual data is read too: a
    `viz:position` becomes a `pos` attribute (so `plot(layout="pos")` reproduces the Gephi
    layout), a `viz:color` becomes a hex `color` and a `viz:size` a `size`, unless the node
    already has an attribute of that name. Time information in dynamic graphs is ignored.

    A node's label comes from its `label`. Gephi doesn't require labels to be unique; when they
    aren't, the node ids become the labels and the file's labels are kept in a `name` attribute.

    Parameters
    ----------
    filepath
        Path to the GEXF (.gexf) file.
    directed
        Whether to create a directed graph. If `None`, the graph is directed when its
        `defaultedgetype` is `directed` or any edge has `type="directed"`.
    weighted
        Whether the graph has weights. If `None`, detected from the presence of `weight` on edges.
    graph_name
        Name for the graph. If `None`, uses the `name` attribute of the `<graph>` element.
    return_meta
        Whether to also return the file's `<meta>` block (see below).

    Returns
    -------
    Graph | tuple[Graph, dict[str, str]]
        A graph constructed from the GEXF file, built as a single step. With
        `return_meta=True`, a tuple `(graph, meta)`, where `meta` maps each of `creator`,
        `description`, `keywords` and `lastmodifieddate` that the file's `<meta>` block holds
        to its text (an empty dict if there's no `<meta>` block). NetworkX's `read_gexf()` keeps
        the description and keywords as `G.graph["description"]` and `G.graph["keywords"]`;
        EdgeCase graphs have no graph-level attributes, so they are returned here.

    See Also
    --------
    to_gexf : Write a graph to a GEXF file, with its layout as positions.
    from_graphml : Read a GraphML file, with typed attributes.
    Graph.plot : Draw a graph, in the layout read from Gephi with `layout="pos"`.

    Examples
    --------
    A Gephi export declares its attributes with their types, and keeps the drawing in `viz:`
    elements. The color becomes a hex `color`, the size a `size`, and the position `pos`, beside the
    declared attributes; an edge's `label` becomes an attribute too:

    ```{python}
    import tempfile
    from pathlib import Path

    import edgecase as ec

    folder = Path(tempfile.mkdtemp())
    (folder / "follows.gexf").write_text('''\\
    <?xml version="1.0" encoding="UTF-8"?>
    <gexf xmlns="http://gexf.net/1.3" xmlns:viz="http://gexf.net/1.3/viz"
          version="1.3">
      <graph defaultedgetype="directed">
        <attributes class="node">
          <attribute id="0" title="followers" type="integer"/>
        </attributes>
        <nodes>
          <node id="a" label="ana">
            <attvalues><attvalue for="0" value="5200"/></attvalues>
            <viz:color r="230" g="80" b="60"/><viz:size value="12.5"/>
            <viz:position x="10.0" y="-4.0" z="0.0"/>
          </node>
          <node id="b" label="ben">
            <attvalues><attvalue for="0" value="310"/></attvalues>
            <viz:color r="70" g="130" b="180"/><viz:size value="4.0"/>
            <viz:position x="-6.0" y="2.0" z="0.0"/>
          </node>
        </nodes>
        <edges><edge id="0" source="b" target="a" label="follows"/></edges>
      </graph>
    </gexf>
    ''')
    follows = ec.from_gexf(folder / "follows.gexf")

    print(follows.get_edges_str_repr(use_labels=True))
    print(follows.get_edge_df()["label"][0])
    follows.get_node_df()
    ```

    A file from `to_gexf()` comes back with its attributes and its layout, so `plot(layout="pos")`
    draws the towns where they are on the map:

    ```{python}
    ec.to_gexf(ec.towns(), folder / "towns.gexf")
    towns = ec.from_gexf(folder / "towns.gexf")

    towns.plot(layout="pos", label_by="label")
    ```
    """
    root = ET.parse(Path(filepath)).getroot()
    if _local(root.tag) != "gexf":
        raise ValueError(f"Not a GEXF file: the root element is <{_local(root.tag)}>")
    ns = _namespace(root.tag)

    graph_elem = root.find(f"{ns}graph")
    if graph_elem is None:
        raise ValueError("No <graph> element found in GEXF file")

    declared: dict[str, dict[str, tuple]] = {"node": {}, "edge": {}}
    for block in graph_elem.findall(f"{ns}attributes"):
        cls = block.get("class", "node")
        if cls not in declared:
            continue
        for attribute in block.findall(f"{ns}attribute"):
            default = attribute.find(f"{ns}default")
            aid = attribute.get("id", "")
            declared[cls][aid] = (
                attribute.get("title") or aid,
                attribute.get("type", "string"),
                attribute.get(_EC_JSON) == "true",
                None if default is None else default.text,
            )

    def read_attvalues(elem: "ET.Element", cls: str) -> dict:
        values = {
            title: _decode_value(default, kind, is_json)
            for title, kind, is_json, default in declared[cls].values()
            if default is not None
        }
        container = elem.find(f"{ns}attvalues")
        if container is not None:
            for attvalue in container.findall(f"{ns}attvalue"):
                aid = attvalue.get("for", attvalue.get("id", ""))
                title, kind, is_json, _ = declared[cls].get(aid, (aid, "string", False, None))
                values[title] = _decode_value(attvalue.get("value", ""), kind, is_json)
        return values

    def read_viz(elem: "ET.Element", values: dict) -> None:
        for child in elem:
            name = _local(child.tag)
            try:
                if name == "position" and "pos" not in values:
                    values["pos"] = [float(child.get("x", 0)), float(child.get("y", 0))]
                elif name == "color" and "color" not in values:
                    values["color"] = _gexf_hex(child)
                elif name in ("size", "thickness") and name not in values:
                    values[name] = float(child.get("value", 1))
                elif name == "shape" and "shape" not in values:
                    values["shape"] = child.get("value")
            except ValueError:
                continue

    nodes = []
    for node in graph_elem.iter(f"{ns}node"):
        values = read_attvalues(node, "node")
        read_viz(node, values)
        nodes.append((node.get("id", ""), node.get("label"), values))

    edge_directed = False
    edges = []
    for edge in graph_elem.iter(f"{ns}edge"):
        values = read_attvalues(edge, "edge")
        for name in ("label", "kind"):
            if edge.get(name) is not None:
                values.setdefault(name, edge.get(name))
        read_viz(edge, values)
        edge_directed = edge_directed or edge.get("type") == "directed"
        weight = edge.get("weight")
        edges.append(
            (
                edge.get("source", ""),
                edge.get("target", ""),
                None if weight is None else float(weight),
                values,
            )
        )

    if directed is None:
        directed = graph_elem.get("defaultedgetype", "undirected") == "directed" or edge_directed
    if weighted is None:
        weighted = any(weight is not None for _, _, weight, _ in edges)
    if graph_name is None:
        graph_name = graph_elem.get("name")

    graph = _build_graph(nodes, edges, directed, weighted, graph_name, _code("from_gexf", filepath))
    if not return_meta:
        return graph
    meta: dict[str, str] = {}
    meta_elem = root.find(f"{ns}meta")
    if meta_elem is not None:
        if meta_elem.get("lastmodifieddate") is not None:
            meta["lastmodifieddate"] = meta_elem.get("lastmodifieddate", "")
        for name in ("creator", "description", "keywords"):
            child = meta_elem.find(f"{ns}{name}")
            if child is not None:
                meta[name] = child.text or ""
    return graph, meta


def _gexf_hex(elem: "ET.Element") -> str:
    """A `#rrggbb` (or `#rrggbbaa`) color from a `viz:color` element."""
    if elem.get("hex"):
        text = elem.get("hex", "").lstrip("#")
        if not re.fullmatch(r"[0-9a-fA-F]{6}", text):
            raise ValueError(text)
        rgb = "#" + text.lower()
    else:
        rgb = "#" + "".join(f"{int(elem.get(c, 0)):02x}" for c in "rgb")
    alpha = float(elem.get("a", 1))
    return rgb if alpha >= 1 else rgb + f"{round(alpha * 255):02x}"


def to_gexf(
    graph: Graph,
    filepath: Union[str, Path],
    version: str = "1.2draft",
    description: Optional[str] = None,
    keywords: Union[str, list[str], None] = None,
) -> None:
    """
    Write a graph to a GEXF file, for Gephi.

    Nodes are written with their numeric IDs as `id` and their labels as `label`, edges with their
    weights as `weight`. Every node and edge attribute is declared and written as a typed
    attribute value (lists, dicts and mixed types as JSON strings, which `from_gexf()` decodes).
    A node's `pos` attribute (stored by the `layout_*()` methods) is also written as a
    `viz:position`, so Gephi opens the graph in that layout; a hex `color` attribute is written as
    a `viz:color` and a numeric `size` as a `viz:size`.

    Parameters
    ----------
    graph
        The graph to write.
    filepath
        Output file path.
    version
        The GEXF version: `"1.2draft"` (the default, which NetworkX can also read) or `"1.3"`.
    description
        Optional description of the graph, written to the file's `<meta>` block (where Gephi
        shows it, and NetworkX's `read_gexf()` reads it into `G.graph["description"]`).
    keywords
        Optional keywords for the `<meta>` block: a string, or a list of strings joined with
        `", "`.

    See Also
    --------
    from_gexf : Read a GEXF file, with Gephi's positions, colors and sizes.
    to_graphml : Write a graph to GraphML, for Cytoscape, yEd and igraph.
    Graph.layout_spring : Compute a layout, written to Gephi as node positions.

    Examples
    --------
    The towns' positions are map coordinates, and each becomes a `viz:position`, so Gephi opens
    the network as a map. A numeric `size` becomes a `viz:size`; here it grows with the population:

    ```{python}
    import tempfile
    from pathlib import Path

    import edgecase as ec

    towns = ec.towns()
    population = towns.get_node_attrs("population")
    towns.set_node_attrs("size", {n: p / 2000 for n, p in population.items()})

    path = Path(tempfile.mkdtemp()) / "towns.gexf"
    ec.to_gexf(
        towns,
        path,
        description="Towns and roads",
        keywords=["towns", "roads"],
    )

    print("\\n".join(path.read_text().splitlines()[17:26]))
    ```

    Each attribute is also written as a typed value, so nothing is lost on the way back.
    `from_gexf()` returns the graph with its attributes, and the description and keywords with
    `return_meta=True`:

    ```{python}
    copy, meta = ec.from_gexf(path, return_meta=True)

    print(copy.count_nodes(), copy.count_edges(), copy.is_weighted())
    print(copy.get_node("Ashby").attributes)
    meta
    ```
    """
    if version not in _GEXF_VERSIONS:
        raise ValueError(f"version must be one of {sorted(_GEXF_VERSIONS)}, not {version!r}")
    ns, viz_ns, number = _GEXF_VERSIONS[version]

    nodes = _nodes_of(graph)
    edges = _edges_of(graph)

    if not isinstance(keywords, (str, type(None))):
        keywords = list(keywords)
        if not all(isinstance(k, str) for k in keywords):
            raise TypeError("keywords must be a string or a list of strings")
        keywords = ", ".join(keywords)
    if description is not None and not isinstance(description, str):
        raise TypeError("description must be a string")

    root = ET.Element("gexf", {"xmlns": ns, "xmlns:viz": viz_ns, "version": number})
    meta_elem = ET.SubElement(root, "meta")
    ET.SubElement(meta_elem, "creator").text = "EdgeCase"
    if description is not None:
        ET.SubElement(meta_elem, "description").text = description
    if keywords is not None:
        ET.SubElement(meta_elem, "keywords").text = keywords

    graph_attrib = {
        "defaultedgetype": "directed" if graph.is_directed() else "undirected",
        "mode": "static",
    }
    if graph.get_graph_name():
        graph_attrib["name"] = graph.get_graph_name()
    graph_elem = ET.SubElement(root, "graph", graph_attrib)

    declared: dict[str, dict[str, tuple[str, str]]] = {}
    for cls, rows in (("node", [a for _, _, a in nodes]), ("edge", [a for *_, a in edges])):
        columns = _typed_columns(rows)
        declared[cls] = {}
        if not columns:
            continue
        block = ET.SubElement(graph_elem, "attributes", {"class": cls, "mode": "static"})
        for i, (title, kind) in enumerate(columns.items()):
            attrib = {"id": str(i), "title": title, "type": "string" if kind == "json" else kind}
            if kind == "json":
                attrib["edgecase:json"] = "true"
                root.set("xmlns:edgecase", _EC_NS)
            ET.SubElement(block, "attribute", attrib)
            declared[cls][title] = (str(i), kind)

    def add_attvalues(elem: "ET.Element", values: dict, cls: str) -> None:
        present = [(k, v) for k, v in values.items() if v is not None]
        if present:
            container = ET.SubElement(elem, "attvalues")
            for title, value in present:
                aid, kind = declared[cls][title]
                ET.SubElement(
                    container, "attvalue", {"for": aid, "value": _encode_value(value, kind)}
                )

    nodes_elem = ET.SubElement(graph_elem, "nodes")
    for nid, label, attrs in nodes:
        attrib = {"id": str(nid)}
        if label is not None:
            attrib["label"] = label
        elem = ET.SubElement(nodes_elem, "node", attrib)
        add_attvalues(elem, attrs, "node")
        color = attrs.get("color")
        if isinstance(color, str) and re.fullmatch(r"#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?", color):
            rgb = {c: str(int(color[i : i + 2], 16)) for c, i in zip("rgb", (1, 3, 5))}
            if len(color) == 9:
                rgb["a"] = repr(round(int(color[7:9], 16) / 255, 3))
            ET.SubElement(elem, "viz:color", rgb)
        xy = _xy(attrs.get("pos"))
        if xy is not None:
            ET.SubElement(elem, "viz:position", x=repr(xy[0]), y=repr(xy[1]), z="0.0")
        if _is_number(attrs.get("size")) and math.isfinite(attrs["size"]):
            ET.SubElement(elem, "viz:size", value=repr(float(attrs["size"])))

    edges_elem = ET.SubElement(graph_elem, "edges")
    for i, (source, target, weight, attrs) in enumerate(edges):
        attrib = {"id": str(i), "source": str(source), "target": str(target)}
        if weight is not None:
            attrib["weight"] = repr(float(weight))
        add_attvalues(ET.SubElement(edges_elem, "edge", attrib), attrs, "edge")

    _write_xml(root, filepath)


# =============================================================================
# Node-link JSON and Cytoscape.js JSON
# =============================================================================


def from_node_link(
    source: Union[dict, str, bytes, Path],
    directed: Optional[bool] = None,
    weighted: Optional[bool] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from node-link JSON data.

    Node-link is the JSON layout used by D3.js and by NetworkX's `node_link_data()`: a `nodes`
    list of objects with an `id`, an `edges` (or `links`) list of objects with a `source` and a
    `target`, and top-level `directed` and `graph` fields. Each node's `id` becomes its label and
    every other field becomes an attribute; an edge's numeric `weight` sets its weight, its `key`
    (NetworkX's multigraph edge key) is dropped, and every other field becomes an attribute.

    Parameters
    ----------
    source
        The data: a dict, a JSON string, or a path to a JSON file.
    directed
        Whether to create a directed graph. If `None`, read from the `directed` field.
    weighted
        Whether the graph has weights. If `None`, detected from numeric `weight` fields on edges.
    graph_name
        Name for the graph. If `None`, uses the `name` in the `graph` field.

    Returns
    -------
    Graph
        A graph constructed from the data, built as a single step.

    See Also
    --------
    to_node_link : Convert a graph to node-link JSON, for D3.js and NetworkX.
    from_cytoscape : Read Cytoscape.js JSON, with positions.
    from_networkx : Convert a NetworkX graph directly, without JSON.

    Examples
    --------
    D3.js examples often use `links` for the edges and a `value` for their strength. Every field
    but the `id`, `source` and `target` becomes an attribute; only a field named `weight` sets the
    edge weights, so `value` stays an attribute:

    ```{python}
    import edgecase as ec

    data = {
        "nodes": [
            {"id": "Myriel", "group": 1},
            {"id": "Napoleon", "group": 1},
            {"id": "Valjean", "group": 2},
        ],
        "links": [
            {"source": "Napoleon", "target": "Myriel", "value": 1},
            {"source": "Valjean", "target": "Myriel", "value": 5},
        ],
    }
    miserables = ec.from_node_link(data)

    print(miserables.is_weighted(), miserables.get_node("Valjean").attributes)
    miserables.get_edge_df(labels=True)
    ```

    Data from `to_node_link()` comes back whole, since JSON keeps each attribute's type. The
    courses network has its 17 courses and 19 prerequisites, and each course its title, department,
    credits and level:

    ```{python}
    courses = ec.from_node_link(ec.to_node_link(ec.courses()))

    print(courses.count_nodes(), courses.count_edges(), courses.is_directed())
    courses.get_node("CS101").attributes
    ```
    """
    data = _load_json(source)
    if not isinstance(data, dict) or not isinstance(data.get("nodes"), list):
        raise ValueError("Node-link data must be an object with a 'nodes' list")
    edge_list = data.get("edges", data.get("links", []))

    if directed is None:
        directed = bool(data.get("directed", False))
    if graph_name is None and isinstance(data.get("graph"), dict):
        name = data["graph"].get("name")
        graph_name = name if isinstance(name, str) else None

    nodes = []
    for node in data["nodes"]:
        values = dict(node)
        if "id" not in values:
            raise ValueError("Every node in node-link data needs an 'id'")
        key = _hashable(values.pop("id"))
        nodes.append((key, str(key), values))

    edges = []
    for edge in edge_list:
        values = dict(edge)
        if "source" not in values or "target" not in values:
            raise ValueError("Every edge in node-link data needs a 'source' and a 'target'")
        src, tgt = _hashable(values.pop("source")), _hashable(values.pop("target"))
        values.pop("key", None)
        weight = float(values.pop("weight")) if _is_number(values.get("weight")) else None
        edges.append((src, tgt, weight, values))

    if weighted is None:
        weighted = any(weight is not None for _, _, weight, _ in edges)

    return _build_graph(
        nodes, edges, directed, weighted, graph_name, _code("from_node_link", source)
    )


def _hashable(value: Any) -> Any:
    """JSON node ids can be lists (NetworkX writes tuple nodes that way); make them tuples."""
    if isinstance(value, list):
        return tuple(_hashable(v) for v in value)
    if isinstance(value, dict):
        raise ValueError(f"A node id can't be an object: {value!r}")
    return value


def to_node_link(
    graph: Graph,
    filepath: Union[str, Path, None] = None,
    edges: str = "edges",
) -> dict:
    """
    Convert a graph to node-link JSON data.

    The result has the layout D3.js and NetworkX's `node_link_graph()` read: `directed`,
    `multigraph` (true when the graph has parallel edges), `graph` (holding the graph's `name`),
    `nodes` (each node's label as `id`, plus its attributes) and `edges` (`source`, `target`,
    `weight` and the edge's attributes).

    Parameters
    ----------
    graph
        The graph to convert.
    filepath
        If given, the data is also written to this file as JSON.
    edges
        The name of the edge list: `"edges"` (the default, as in NetworkX 3.6 and later) or
        `"links"` (as in D3.js and earlier NetworkX).

    Returns
    -------
    dict
        The node-link data.

    See Also
    --------
    from_node_link : Read node-link JSON, from a dict, a string or a file.
    to_cytoscape : Convert a graph to Cytoscape.js JSON, with positions.
    to_networkx : Convert a graph to NetworkX directly, without JSON.

    Examples
    --------
    Each course becomes a node object, its label the `id` and its attributes beside it, and each
    prerequisite an edge object from one course to the next:

    ```{python}
    import edgecase as ec

    courses = ec.courses()
    data = ec.to_node_link(courses)

    print({k: v for k, v in data.items() if k not in ("nodes", "edges")})
    print(data["edges"][0])
    data["nodes"][0]
    ```

    The data is plain JSON, ready for a D3.js page or for NetworkX, which reads it with every
    attribute in place. D3 examples often call the edges `links`, which `edges="links"` gives:

    ```{python}
    import networkx as nx

    nx_courses = nx.node_link_graph(data, edges="edges")

    print(nx_courses)
    print(list(ec.to_node_link(courses, edges="links")))
    nx_courses.nodes["CS101"]
    ```
    """
    if edges not in ("edges", "links"):
        raise ValueError(f"edges must be 'edges' or 'links', not {edges!r}")
    node_rows = _nodes_of(graph)
    edge_rows = _edges_of(graph)
    keys = _node_keys(node_rows)

    data: dict = {
        "directed": graph.is_directed(),
        "multigraph": _has_parallel_edges(edge_rows, graph.is_directed()),
        "graph": {"name": graph.get_graph_name()} if graph.get_graph_name() else {},
        "nodes": [
            {"id": keys[nid], **{k: v for k, v in attrs.items() if k != "id"}}
            for nid, _, attrs in node_rows
        ],
        edges: [],
    }
    for source, target, weight, attrs in edge_rows:
        record: dict = {"source": keys[source], "target": keys[target]}
        if weight is not None:
            record["weight"] = weight
        reserved = ("source", "target", "weight") if weight is not None else ("source", "target")
        record.update((k, v) for k, v in attrs.items() if k not in reserved)
        data[edges].append(record)

    if filepath is not None:
        _write_json(data, filepath)
    return data


def from_cytoscape(
    source: Union[dict, list, str, bytes, Path],
    directed: Optional[bool] = None,
    weighted: Optional[bool] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from Cytoscape.js JSON data.

    This is the JSON that Cytoscape.js uses for its `elements` (and that the Cytoscape desktop
    app exports as `.cyjs`, and NetworkX's `cytoscape_data()` writes). The elements can be an
    object of `nodes` and `edges` lists or one flat list (with a `group` field on each element).
    Each node's `name` becomes its label (its `id` if it has no name), and the other `data` fields
    become attributes. A node's `position` becomes a `pos` attribute, with y flipped so it points
    up as in EdgeCase's layouts. An edge's numeric `weight` sets its weight; its `id` (and
    NetworkX's `key`) are dropped.

    Cytoscape doesn't require node names to be unique. When they aren't, the node ids become the
    labels and the names are kept in a `name` attribute.

    Parameters
    ----------
    source
        The data: a dict, a JSON string, or a path to a JSON file.
    directed
        Whether to create a directed graph. If `None`, read from the top-level `directed` field
        (undirected if there's none).
    weighted
        Whether the graph has weights. If `None`, detected from numeric `weight` fields on edges.
    graph_name
        Name for the graph. If `None`, uses the `name` in the top-level `data` field.

    Returns
    -------
    Graph
        A graph constructed from the data, built as a single step.

    See Also
    --------
    to_cytoscape : Convert a graph to Cytoscape.js JSON, with positions.
    from_node_link : Read node-link JSON, as written by D3 and NetworkX.
    from_graphml : Read a GraphML file, as exported by the Cytoscape desktop app.

    Examples
    --------
    A Cytoscape.js page often keeps its elements in one flat list, with a `group` on each. The
    `name` becomes the label, and the position becomes `pos` with y pointing up:

    ```{python}
    import edgecase as ec

    elements = [
        {"group": "nodes", "data": {"id": "n1", "name": "TP53"},
         "position": {"x": 0, "y": 0}},
        {"group": "nodes", "data": {"id": "n2", "name": "MDM2"},
         "position": {"x": 120, "y": 40}},
        {"group": "edges",
         "data": {"id": "e1", "source": "n1", "target": "n2",
                  "weight": 0.99}},
    ]
    graph = ec.from_cytoscape(elements)

    print(graph.get_edges_str_repr(use_labels=True), graph.is_weighted())
    graph.get_node("MDM2").attributes
    ```

    Data from `to_cytoscape()` comes back whole, since JSON keeps each attribute's type. The
    proteins network has its 31 proteins and 56 interactions, and each protein its expression,
    pathway and position (as a list):

    ```{python}
    proteins = ec.from_cytoscape(ec.to_cytoscape(ec.proteins()))

    print(proteins.count_nodes(), proteins.count_edges())
    proteins.get_node("REP1").attributes
    ```
    """
    data = _load_json(source)
    elements = data.get("elements", []) if isinstance(data, dict) else data
    if isinstance(elements, dict):
        node_elements = elements.get("nodes", [])
        edge_elements = elements.get("edges", [])
    elif isinstance(elements, list):
        node_elements, edge_elements = [], []
        for element in elements:
            if not isinstance(element, dict):
                raise ValueError("Every Cytoscape element must be an object with a 'data' object")
            group = element.get("group")
            is_edge = group == "edges" or (group is None and "source" in element.get("data", {}))
            (edge_elements if is_edge else node_elements).append(element)
    else:
        raise ValueError("Cytoscape data must have an 'elements' object or list")
    if not all(isinstance(element, dict) for element in (*node_elements, *edge_elements)):
        raise ValueError("Every Cytoscape element must be an object with a 'data' object")

    info = data.get("data", {}) if isinstance(data, dict) else {}
    if isinstance(info, list):
        # NetworkX writes the graph's attributes as a list of pairs
        info = dict(info)
    if directed is None:
        directed = bool(data.get("directed", False)) if isinstance(data, dict) else False
    if graph_name is None:
        name = info.get("name")
        graph_name = name if isinstance(name, str) else None

    nodes = []
    for element in node_elements:
        values = dict(element.get("data", {}))
        if "id" not in values:
            raise ValueError("Every node in Cytoscape data needs a 'data' object with an 'id'")
        key = str(values.pop("id"))
        name = values.pop("name", None)
        if "value" in values and str(values["value"]) in (key, str(name)):
            # NetworkX's copy of the node's own key
            del values["value"]
        position = element.get("position")
        if "pos" not in values and isinstance(position, dict):
            xy = _xy([position.get("x"), position.get("y")])
            if xy is not None:
                values["pos"] = [xy[0], -xy[1]]
        nodes.append((key, None if name is None else str(name), values))

    edges = []
    for element in edge_elements:
        values = dict(element.get("data", {}))
        if "source" not in values or "target" not in values:
            raise ValueError("Every edge in Cytoscape data needs a 'source' and a 'target'")
        src, tgt = str(values.pop("source")), str(values.pop("target"))
        values.pop("id", None)
        values.pop("key", None)
        weight = float(values.pop("weight")) if _is_number(values.get("weight")) else None
        edges.append((src, tgt, weight, values))

    if weighted is None:
        weighted = any(weight is not None for _, _, weight, _ in edges)

    return _build_graph(
        nodes, edges, directed, weighted, graph_name, _code("from_cytoscape", source)
    )


def to_cytoscape(
    graph: Graph,
    filepath: Union[str, Path, None] = None,
) -> dict:
    """
    Convert a graph to Cytoscape.js JSON data.

    The result can be passed to Cytoscape.js as `elements` (or opened in the Cytoscape desktop
    app, or read by NetworkX's `cytoscape_graph()`). Each node's label is its `id` and `name`, and
    its attributes join them in `data`; a node's `pos` attribute becomes its `position` (with y
    flipped, since y points down on screen). Each edge gets an `id`, its `source` and `target`,
    its `weight`, and its attributes (plus a `key` numbering parallel edges, if there are any, as
    NetworkX expects). Attributes named like those fields are left out.

    Parameters
    ----------
    graph
        The graph to convert.
    filepath
        If given, the data is also written to this file as JSON.

    Returns
    -------
    dict
        The Cytoscape.js data: `data` (the graph's name), `directed`, `multigraph` and `elements`.

    See Also
    --------
    from_cytoscape : Read Cytoscape.js JSON, from a dict, a string or a file.
    to_node_link : Convert a graph to node-link JSON, for D3 and NetworkX.
    to_graphml : Write a graph to GraphML, for the Cytoscape desktop app.

    Examples
    --------
    Each protein becomes a node element, with its attributes in `data` and its position, y flipped
    for the screen, in `position`:

    ```{python}
    import edgecase as ec

    proteins = ec.proteins()
    data = ec.to_cytoscape(proteins)

    data["elements"]["nodes"][0]
    ```

    JSON has a type for each of these values, so they come back as they were (the position as a
    list). Written to a file and read back, the network has its 31 proteins and 56 interactions:

    ```{python}
    import tempfile
    from pathlib import Path

    path = Path(tempfile.mkdtemp()) / "proteins.cyjs"
    ec.to_cytoscape(proteins, path)
    copy = ec.from_cytoscape(path)

    print(copy.count_nodes(), copy.count_edges())
    copy.get_node("REP1").attributes
    ```
    """
    node_rows = _nodes_of(graph)
    edge_rows = _edges_of(graph)
    keys = _node_keys(node_rows)

    nodes = []
    for nid, _, attrs in node_rows:
        key = keys[nid]
        xy = _xy(attrs.get("pos"))
        values = {
            k: v
            for k, v in attrs.items()
            if k not in ("id", "name", "value") and not (k == "pos" and xy is not None)
        }
        element: dict = {"data": {"id": key, "value": key, "name": key, **values}}
        if xy is not None:
            element["position"] = {"x": xy[0], "y": -xy[1]}
        nodes.append(element)

    # Element ids are shared between nodes and edges in Cytoscape.js, so keep them apart
    taken = set(keys.values())
    directed = graph.is_directed()
    multigraph = _has_parallel_edges(edge_rows, directed)
    pair_counts: dict[tuple[int, int], int] = {}
    edges = []
    for i, (source, target, weight, attrs) in enumerate(edge_rows):
        edge_id = f"e{i}"
        while edge_id in taken:
            edge_id = f"e{edge_id}"
        record: dict = {"id": edge_id, "source": keys[source], "target": keys[target]}
        if multigraph:
            # NetworkX's `cytoscape_graph()` tells parallel edges apart by `key`
            pair = (source, target) if directed else (min(source, target), max(source, target))
            record["key"] = pair_counts.get(pair, 0)
            pair_counts[pair] = record["key"] + 1
        if weight is not None:
            record["weight"] = weight
        record.update((k, v) for k, v in attrs.items() if k not in record)
        edges.append({"data": record})

    data = {
        "data": {"name": graph.get_graph_name()} if graph.get_graph_name() else {},
        "directed": directed,
        "multigraph": multigraph,
        "elements": {"nodes": nodes, "edges": edges},
    }
    if filepath is not None:
        _write_json(data, filepath)
    return data


# =============================================================================
# Parquet node and edge tables
# =============================================================================

# The key of the Parquet file metadata that holds the graph's settings
_PARQUET_KEY = "edgecase"

_LAYOUT_COLUMNS = ("layout_x", "layout_y", "layout_z")


def to_parquet(
    graph: Graph,
    nodes_path: Union[str, Path],
    edges_path: Union[str, Path],
) -> None:
    """
    Write a graph as two Parquet files, a node table and an edge table.

    Parquet is the compact, typed column format that Polars, pandas, DuckDB, Spark and most other
    data tools read, so the files can be queried without EdgeCase. The node table has a row per
    node: its `id`, its `label`, a column per attribute, and, when the nodes have positions from a
    `layout_*()` method, `layout_x` and `layout_y` (and `layout_z` for a 3D layout) in place of the
    `pos` attribute. The edge table has a row per edge: its `id`, the node IDs of its `source` and
    `target`, its `weight` (when the edges have weights), and a column per attribute. The rows are
    in ID order, and an attribute that a node or edge doesn't have is null.

    A Parquet column has one type. Integers beside floats are written as floats, and attributes
    holding dictionaries, or values of mixed types, are written as JSON strings, which
    `from_parquet()` decodes again. Attributes the graph read from a table are written with the
    types their columns had (as `get_node_df()` gives them), so an `Int32` column stays `Int32`
    in the file. The graph's direction, whether it's weighted, and its name are
    kept in the files' metadata, so `from_parquet()` gives back the same graph, with the same node
    and edge IDs.

    Parameters
    ----------
    graph
        The graph to write.
    nodes_path
        The file for the node table.
    edges_path
        The file for the edge table.

    See Also
    --------
    from_parquet : Read the node and edge tables back into the same graph.
    from_csv : Read node and edge tables from CSV files.
    Graph.get_node_df : Get the node table as a Polars DataFrame, without a file.

    Notes
    -----
    Attributes named like the columns EdgeCase writes (`id` and `label` on nodes, `id`, `source`
    and `target` on edges, and `weight` when the edges have weights) are left out, as in
    `get_node_df()` and `get_edge_df()`, and so are node attributes named `layout_x`, `layout_y`
    and `layout_z`. The metadata needs Polars 1.30 or later; with an earlier version the files are
    written without it, with a warning.

    Examples
    --------
    The node table has a typed column per attribute. The metro's lines are a list column, and the
    stations' positions become `layout_x` and `layout_y`:

    ```{python}
    import tempfile
    from pathlib import Path

    import polars as pl

    import edgecase as ec

    folder = Path(tempfile.mkdtemp())
    nodes, edges = folder / "nodes.parquet", folder / "edges.parquet"
    ec.to_parquet(ec.metro(), nodes, edges)

    pl.read_parquet(nodes).head(3)
    ```

    The files can be queried without EdgeCase. Here Polars finds the stations on the Ring line:

    ```{python}
    stations = pl.read_parquet(nodes)

    stations.filter(pl.col("lines").list.contains("Ring"))["label"].to_list()
    ```
    """
    nodes = _nodes_of(graph)
    positions = [_position(attrs.get("pos")) for _, _, attrs in nodes]
    node_attrs = []
    for (_, _, attrs), position in zip(nodes, positions):
        if position is not None:
            del attrs["pos"]
        node_attrs.append(attrs)
    node_columns = [
        pl.Series("id", [nid for nid, _, _ in nodes], dtype=pl.Int64),
        pl.Series("label", [label for _, label, _ in nodes], dtype=pl.String),
    ]
    attr_columns, node_json = _parquet_columns(node_attrs, {"id", "label", *_LAYOUT_COLUMNS})
    node_columns += attr_columns
    if any(p is not None for p in positions):
        dims = 3 if any(p is not None and len(p) == 3 for p in positions) else 2
        for d in range(dims):
            values = [p[d] if p is not None and len(p) > d else None for p in positions]
            node_columns.append(pl.Series(_LAYOUT_COLUMNS[d], values, dtype=pl.Float64))

    edge_ids = sorted(eid for eid, _, _ in graph._graph.edges())
    edges = [graph.get_edge(eid) for eid in edge_ids]
    weights = graph.is_weighted() or any(edge.weight is not None for edge in edges)
    edge_columns = [
        pl.Series("id", edge_ids, dtype=pl.Int64),
        pl.Series("source", [edge.source for edge in edges], dtype=pl.Int64),
        pl.Series("target", [edge.target for edge in edges], dtype=pl.Int64),
    ]
    if weights:
        edge_columns.append(pl.Series("weight", [e.weight for e in edges], dtype=pl.Float64))
    attr_columns, edge_json = _parquet_columns(
        [dict(edge.attributes or {}) for edge in edges],
        {"id", "source", "target", "weight"} if weights else {"id", "source", "target"},
    )
    edge_columns += attr_columns

    settings = {
        "directed": graph.is_directed(),
        "weighted": graph.is_weighted(),
        "graph_name": graph.get_graph_name(),
    }
    if not hasattr(pl, "read_parquet_metadata"):
        warnings.warn(
            f"Polars {pl.__version__} can't write Parquet metadata (that needs Polars 1.30 or "
            "later), so the graph's direction, weighting and name aren't saved, and attributes "
            "written as JSON will read back as strings",
            stacklevel=user_stacklevel(),
        )
    node_vectors = _vector_names(node_attrs)
    edge_attrs = [edge.attributes or {} for edge in edges]
    edge_vectors = _vector_names(edge_attrs)
    # Columns read from tables are written with the types they were read with, where that fits
    node_table = _restore_types(
        pl.DataFrame(node_columns),
        graph._graph._types_of(True, [nid for nid, _, _ in nodes], True),
        {"id", "label", *_LAYOUT_COLUMNS, *node_json, *node_vectors},
    )
    edge_table = _restore_types(
        pl.DataFrame(edge_columns),
        graph._graph._types_of(False, edge_ids, True),
        {"id", "source", "target", "weight", *edge_json, *edge_vectors},
    )
    node_settings = {**settings, "json": node_json, "vectors": node_vectors}
    edge_settings = {**settings, "json": edge_json, "vectors": edge_vectors}
    _write_parquet(node_table, nodes_path, node_settings)
    _write_parquet(edge_table, edges_path, edge_settings)


def _vector_names(rows: list[dict]) -> list[str]:
    """The attributes in `rows` that hold vectors (and nothing else), sorted."""
    names = {name for row in rows for name, value in row.items() if isinstance(value, Vector)}
    return sorted(
        name
        for name in names
        if all(row.get(name) is None or isinstance(row[name], Vector) for row in rows)
    )


def _position(value: Any) -> Optional[tuple[float, ...]]:
    """A `pos` attribute as `(x, y)` or `(x, y, z)`, if it is one (finite numbers), else `None`."""
    if _xy(value) is None:
        return None
    position = tuple(float(v) for v in value)
    return position if all(map(math.isfinite, position)) else None


def _parquet_columns(rows: list[dict], reserved: set[str]) -> tuple[list[pl.Series], list[str]]:
    """A column per attribute in `rows` (names sorted), and the names of those written as JSON."""
    columns = []
    as_json = []
    for name in sorted(set().union(*rows) - reserved):
        values = [row.get(name) for row in rows]
        column = _typed_column(name, values)
        if column is None:
            encoded = [None if v is None else json.dumps(v, default=_json_default) for v in values]
            column = pl.Series(name, encoded, dtype=pl.String)
            as_json.append(name)
        columns.append(column)
    return columns, as_json


def _typed_column(name: str, values: list) -> Optional[pl.Series]:
    """
    `values` as a column of one Parquet type, or `None` if they don't share one.

    Ints beside floats become floats (when that's exact), at any depth of lists. Dictionaries
    don't count as sharing a type, since a struct column would add the keys each one is missing.
    """
    present = [v for v in values if v is not None]
    if any(isinstance(v, Vector) for v in present):
        # vectors make a column of 32-bit float arrays, unless something else is with them
        if all(isinstance(v, Vector) for v in present):
            return _vectors.vector_series(name, values)
        return None
    kinds = {_value_kind(v) for v in present}
    if (len(kinds) > 1 and kinds != {"int", "float"}) or "dict" in kinds:
        return None
    if kinds == {"list"} and _mixed_items(present):
        return None
    if {"int", "float"} <= _leaf_kinds(present):
        if not _exact_items(present):
            return None
        values = [_floats(v) for v in values]
    try:
        column = pl.Series(name, values, strict=True)
    except (TypeError, ValueError, OverflowError, pl.exceptions.PolarsError):
        return None
    dtype = column.dtype
    while dtype.is_nested():
        if dtype.base_type() == pl.Struct:
            return None
        dtype = dtype.inner
    # other tools can't read a file with 128-bit integers in it at all
    return None if dtype == pl.Object or str(dtype) in ("Int128", "UInt128") else column


def _leaf_kinds(values: list) -> set[str]:
    """The kinds of the values that aren't lists, at any depth of lists."""
    kinds = set()
    for value in values:
        if isinstance(value, (list, tuple)):
            kinds |= _leaf_kinds(value)
        elif value is not None:
            kinds.add(_value_kind(value))
    return kinds


def _exact_items(values: list) -> bool:
    """Whether every int among `values` (at any depth of lists) converts to a float exactly."""
    return all(
        _exact_items(v) if isinstance(v, (list, tuple)) else _exact_as_floats([v])
        for v in values
        if v is not None
    )


def _floats(value: Any) -> Any:
    """`value` with its numbers (at any depth of lists) as floats."""
    if isinstance(value, (list, tuple)):
        return [_floats(v) for v in value]
    return None if value is None else float(value)


def _write_parquet(frame: pl.DataFrame, filepath: Union[str, Path], settings: dict) -> None:
    if hasattr(pl, "read_parquet_metadata"):
        frame.write_parquet(filepath, metadata={_PARQUET_KEY: json.dumps(settings)})
    else:
        frame.write_parquet(filepath)


def _parquet_settings(filepath: Union[str, Path, None]) -> dict:
    """The settings `to_parquet()` keeps in a file's metadata (`{}` for other files)."""
    if filepath is None or not hasattr(pl, "read_parquet_metadata"):
        return {}
    try:
        settings = json.loads(pl.read_parquet_metadata(filepath).get(_PARQUET_KEY, ""))
    except (ValueError, TypeError):
        return {}
    return settings if isinstance(settings, dict) else {}


def from_parquet(
    nodes_path: Union[str, Path, None],
    edges_path: Union[str, Path, None],
    directed: Optional[bool] = None,
    weighted: Optional[bool] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from Parquet files of a node table and an edge table.

    This reads the files `to_parquet()` writes, and gives back the graph that was written: the
    same node and edge IDs, labels, weights, attributes and layout positions, and the same
    direction and name. It also reads node and edge tables written by other tools, such as Polars,
    pandas, DuckDB or Spark, when their columns are named as `to_parquet()` names them:

    - the node table needs an `id` or a `label` column. The `id` values identify the nodes (the
      `label` values do, if there's no `id`), and `label` gives the node labels; a node without a
      label is labeled with its `id`. `layout_x` and `layout_y` (and `layout_z`) give each node a
      `pos` attribute, and every other column an attribute.
    - the edge table needs `source` and `target` columns, holding `id` values of the node table.
      A numeric `weight` column gives the weights, an `id` column of distinct positive integers
      the edge IDs, and every other column an attribute.

    When the `id` values are positive integers, they become the node IDs, and otherwise the nodes
    are numbered in table order, with the `id` values kept in a `file_id` attribute (where the
    node table also has a `label` column, as without one they're the labels). The same goes for
    the edges' `id` values, kept in `file_id` when they aren't distinct positive integers. A
    `file_id` column of the table's own takes precedence. A null is an attribute that the node or
    edge doesn't have.

    Parameters
    ----------
    nodes_path
        The node table's file, or `None` to create the nodes from the edges, each labeled with its
        `source` or `target` value.
    edges_path
        The edge table's file, or `None` for a graph without edges.
    directed
        Whether to create a directed graph. If `None`, taken from the files' metadata, as
        `to_parquet()` writes it, and undirected for files without it.
    weighted
        Whether the graph has weights. If `None`, taken from the files' metadata, and for files
        without it, weighted when the edge table has a numeric `weight` column.
    graph_name
        Name for the graph. If `None`, taken from the files' metadata.

    Returns
    -------
    Graph
        A graph constructed from the tables, built as a single step.

    See Also
    --------
    to_parquet : Write a graph as typed node and edge tables.
    from_csv : Read node and edge tables from CSV files.
    from_pandas_edgelist : Build a graph from a pandas or Polars edge list.

    Examples
    --------
    Files written by `to_parquet()` give back the same graph: the same IDs, labels, weights,
    attributes and positions, so the node and edge tables match the original's:

    ```{python}
    import tempfile
    from pathlib import Path

    import polars as pl

    import edgecase as ec

    metro = ec.metro()
    folder = Path(tempfile.mkdtemp())
    ec.to_parquet(metro, folder / "nodes.parquet", folder / "edges.parquet")
    copy = ec.from_parquet(folder / "nodes.parquet", folder / "edges.parquet")

    print(copy.get_node_df().equals(metro.get_node_df()))
    print(copy.get_edge_df().equals(metro.get_edge_df()))
    copy.get_node("Market").attributes
    ```

    The one change is that a position written as a tuple comes back as a list.

    An edge table from elsewhere needs only `source` and `target` columns, and a numeric `weight`
    column makes the graph weighted:

    ```{python}
    pl.DataFrame(
        {
            "source": ["a", "a", "b"],
            "target": ["b", "c", "c"],
            "weight": [0.5, 2.0, 1.0],
        }
    ).write_parquet(folder / "other.parquet")
    graph = ec.from_parquet(None, folder / "other.parquet")

    print(graph.count_nodes(), graph.count_edges(), graph.is_weighted())
    ```
    """
    if nodes_path is None and edges_path is None:
        raise ValueError("from_parquet() needs a node table, an edge table, or both")
    node_settings = _parquet_settings(nodes_path)
    edge_settings = _parquet_settings(edges_path)
    settings = {**node_settings, **edge_settings}
    if directed is None:
        directed = bool(settings.get("directed", False))
    if weighted is None and "weighted" in settings:
        weighted = bool(settings["weighted"])
    if graph_name is None and isinstance(settings.get("graph_name"), str):
        graph_name = settings["graph_name"]
    return _from_tables(
        None if nodes_path is None else pl.read_parquet(nodes_path),
        None if edges_path is None else pl.read_parquet(edges_path),
        node_settings.get("json", []),
        edge_settings.get("json", []),
        directed,
        weighted,
        graph_name,
        _code("from_parquet", nodes_path, edges_path),
        node_vectors=node_settings.get("vectors", []),
        edge_vectors=edge_settings.get("vectors", []),
    )


# The attribute that keeps a table's `id` values where they can't be the IDs
_FILE_ID = "file_id"


def _from_tables(
    node_table: Optional[pl.DataFrame],
    edge_table: Optional[pl.DataFrame],
    node_json: list,
    edge_json: list,
    directed: bool,
    weighted: Optional[bool],
    graph_name: Optional[str],
    code: str,
    node_vectors: list = (),
    edge_vectors: list = (),
) -> Graph:
    """A graph from a node table and an edge table with the columns `to_parquet()` writes, for
    `from_parquet()` and `from_csv()`. `node_json` and `edge_json` name the columns written as
    JSON, `node_vectors` and `edge_vectors` those written from vectors (besides the columns of
    32-bit float arrays, which are read as vectors anyway), and `weighted=None` is weighted when
    the edges have a numeric `weight` column."""
    # Column by column, as a loop over the rows cost about 3 µs and 500 bytes an edge
    keys, labels, node_attrs = [], None, None
    keys_are_ids = True
    # The `id` values, in a `file_id` attribute, if they turn out not to be the IDs
    node_file_ids = None
    # The type records of the attribute columns (but those written as JSON or from vectors)
    records = [0, 0]
    if node_table is not None:
        table = node_table
        if "id" not in table.columns and "label" not in table.columns:
            raise ValueError("A node table needs an 'id' or a 'label' column")
        key_column = "id" if "id" in table.columns else "label"
        if table[key_column].null_count():
            raise ValueError(f"Every node needs a {key_column!r} value")
        has_layout = "layout_x" in table.columns and "layout_y" in table.columns
        columns = _table_columns(table, node_json, node_vectors)
        ids = columns.pop("id", None)
        labels = columns.pop("label", None)
        layout = [columns.pop(name, None) for name in _LAYOUT_COLUMNS]
        names = [n for n in columns if n not in node_json and n not in node_vectors]
        records[0] = _type_record(table, names)
        keys = _key_column(table[key_column], labels if ids is None else ids)
        if ids is not None and labels is not None and _FILE_ID not in columns:
            node_file_ids = ids
        keys_are_ids = _positive_ints(table[key_column])
        node_attrs = _row_attrs(columns)
        if has_layout:
            node_attrs = node_attrs or [None] * table.height
            z = layout[2] or [None] * table.height
            for i, (x, y) in enumerate(zip(layout[0], layout[1])):
                if x is not None and y is not None:
                    pos = [x, y] + ([] if z[i] is None else [z[i]])
                    node_attrs[i] = {**(node_attrs[i] or {}), "pos": pos}

    sources, targets, weights, edge_attrs = [], [], None, None
    edge_ids = None
    if edge_table is not None:
        table = edge_table
        if "source" not in table.columns or "target" not in table.columns:
            raise ValueError("An edge table needs 'source' and 'target' columns")
        if table["source"].null_count() or table["target"].null_count():
            raise ValueError("Every edge needs a 'source' and a 'target'")
        columns = _table_columns(table, edge_json, edge_vectors)
        sources = _key_column(table["source"], columns.pop("source"))
        targets = _key_column(table["target"], columns.pop("target"))
        keys_are_ids = (
            keys_are_ids and _positive_ints(table["source"]) and _positive_ints(table["target"])
        )
        ids = columns.pop("id", None)
        if "weight" in columns and table.schema["weight"].is_numeric():
            columns.pop("weight")
            weights = table["weight"].cast(pl.Float64).to_list()
        names = [n for n in columns if n not in edge_json and n not in edge_vectors]
        records[1] = _type_record(table, names)
        edge_attrs = _row_attrs(columns)
        if ids is not None and table["id"].n_unique() == table.height and _positive_ints(
            table["id"]
        ):
            edge_ids = ids
        elif ids is not None and _FILE_ID not in columns:
            edge_attrs = _with_file_ids(edge_attrs or [None] * table.height, ids)

    if weighted is None:
        weighted = weights is not None and edge_table["weight"].null_count() < len(weights)

    if node_file_ids is not None and not keys_are_ids:
        node_attrs = _with_file_ids(node_attrs or [None] * len(node_file_ids), node_file_ids)
    graph = _build_columns(
        keys,
        labels,
        node_attrs,
        sources,
        targets,
        weights,
        edge_attrs,
        directed,
        weighted,
        graph_name,
        code,
        keys_are_ids,
        edge_ids,
    )
    graph._graph._stamp_types((0, 0, 0, 0), *records)
    return graph


def _key_column(column: pl.Series, values: list) -> list:
    """The values of a column of node keys, those of lists made tuples (see `_hashable()`)."""
    if column.dtype.is_nested():
        return [_hashable(value) for value in values]
    return values


def _positive_ints(column: pl.Series) -> bool:
    """Whether a column's values are all positive integers, which can be node or edge IDs."""
    if not column.dtype.is_integer() or column.null_count():
        return False
    return column.len() == 0 or column.min() >= 1


def _row_attrs(columns: dict[str, list]) -> Optional[list[Optional[dict]]]:
    """Each row's attributes from attribute columns, without `None` values (`None` for a row
    with none), or `None` when there are no columns."""
    if not columns:
        return None
    names = list(columns)
    return [
        {name: value for name, value in zip(names, row) if value is not None} or None
        for row in zip(*columns.values())
    ]


def _with_file_ids(attrs: list[Optional[dict]], values: list) -> list[Optional[dict]]:
    """Row attributes with each row's value from `values`, if not `None`, as its `file_id`."""
    return [
        a if value is None else {**(a or {}), _FILE_ID: value} for a, value in zip(attrs, values)
    ]


def from_csv(
    nodes_path: Union[str, Path, bytes, None],
    edges_path: Union[str, Path, bytes, None],
    directed: bool = False,
    weighted: Optional[bool] = None,
    graph_name: Optional[str] = None,
    separator: str = ",",
) -> Graph:
    """
    Create a graph from CSV files of a node table and an edge table.

    The tables are read as `from_parquet()` reads its files, with the columns named the same way,
    which are those that Cosmograph, Graphistry and many other tools export:

    - the node table needs an `id` or a `label` column. The `id` values identify the nodes (the
      `label` values do, if there's no `id`), and `label` gives the node labels; a node without a
      label is labeled with its `id`. `layout_x` and `layout_y` (and `layout_z`) give each node a
      `pos` attribute, and every other column an attribute.
    - the edge table needs `source` and `target` columns, holding `id` values of the node table.
      A numeric `weight` column gives the weights, an `id` column of distinct positive integers
      the edge IDs, and every other column an attribute.

    When the `id` values are positive integers, they become the node IDs, and otherwise the nodes
    are numbered in table order, with the `id` values kept in a `file_id` attribute (where the
    node table also has a `label` column, as without one they're the labels). The same goes for
    the edges' `id` values, kept in `file_id` when they aren't distinct positive integers. A
    `file_id` column of the table's own takes precedence.

    Each column's type is taken from all of its values: a column of whole numbers is read as
    integers, one with a decimal point anywhere as floats, and any other as strings. An empty
    field is an attribute that the node or edge doesn't have.

    Parameters
    ----------
    nodes_path
        The node table's file, or its text (a string with a line break, or bytes), or `None` to
        create the nodes from the edges, each labeled with its `source` or `target` value.
    edges_path
        The edge table's file, or its text, or `None` for a graph without edges.
    directed
        Whether to create a directed graph. Default is `False`.
    weighted
        Whether the graph has weights. If `None` (default), it's weighted when the edge table has
        a numeric `weight` column.
    graph_name
        Name for the graph.
    separator
        The character between the fields of a row. Default is `","`; use `"\\t"` for TSV files.

    Returns
    -------
    Graph
        A graph constructed from the tables, built as a single step.

    See Also
    --------
    from_parquet : Read node and edge tables from Parquet, with types kept.
    from_tsv_edge_list : Read a delimited edge list, by column position or name.
    from_pandas_edgelist : Build a graph from a pandas or Polars edge list.

    Examples
    --------
    A node table of models, with their names and authors, and an edge table of which model each
    one was made from. The IDs start at 0, so they can't be node IDs: the nodes are numbered in
    table order, and the file's IDs are kept in `file_id`:

    ```{python}
    import tempfile
    from pathlib import Path

    import polars as pl

    import edgecase as ec

    folder = Path(tempfile.mkdtemp())
    pl.DataFrame(
        {
            "id": [0, 1, 2],
            "label": ["base-7b", "base-7b-gguf", "base-7b-chat"],
            "author": ["lab", "quant", "lab"],
        }
    ).write_csv(folder / "nodes.csv")
    pl.DataFrame({"source": [0, 0], "target": [1, 2]}).write_csv(
        folder / "edges.csv"
    )

    models = ec.from_csv(
        folder / "nodes.csv", folder / "edges.csv", directed=True
    )

    print(models.count_nodes(), models.count_edges(), models.is_directed())
    models.get_node("base-7b-gguf").attributes
    ```

    Without a node table, the nodes come from the edges. The table can also be given as text:

    ```{python}
    graph = ec.from_csv(None, "source,target,weight\\na,b,0.5\\nb,c,2.0\\n")

    print(graph.count_nodes(), graph.count_edges(), graph.is_weighted())
    ```

    CSV has no types, so each column's type is worked out from its values, and a list or a dict
    can only be text.
    """
    if nodes_path is None and edges_path is None:
        raise ValueError("from_csv() needs a node table, an edge table, or both")

    def read(source: Union[str, Path, bytes, None]) -> Optional[pl.DataFrame]:
        if source is None:
            return None
        if isinstance(source, str) and "\n" in source:
            source = source.encode("utf-8")
        elif isinstance(source, str):
            source = Path(source)
        return pl.read_csv(source, separator=separator, infer_schema_length=None)

    return _from_tables(
        read(nodes_path),
        read(edges_path),
        [],
        [],
        directed,
        weighted,
        graph_name,
        _code("from_csv", nodes_path, edges_path),
    )


def _table_columns(
    table: pl.DataFrame, json_columns: list, vector_columns: list = ()
) -> dict[str, list]:
    """The columns of a table as lists, with those `to_parquet()` wrote as JSON decoded, and
    those of vectors (`vector_columns`, and any of 32-bit float arrays) as `Vector`s."""
    vectors = _vectors.frame_vectors(table, tuple(vector_columns))
    columns = {name: vectors.get(name) or table[name].to_list() for name in table.columns}
    for name in json_columns:
        if name in columns and table.schema[name] == pl.String:
            columns[name] = [None if v is None else _json_value(v) for v in columns[name]]
    return columns


def _json_value(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return text


# =============================================================================
# Pajek I/O
# =============================================================================

_PAJEK_TOKEN = re.compile(r'"([^"]*)"|(\S+)')


def _pajek_tokens(line: str) -> list[str]:
    return [quoted if bare == "" else bare for quoted, bare in _PAJEK_TOKEN.findall(line)]


def _pajek_number(token: str) -> Union[int, float, None]:
    try:
        return int(token)
    except ValueError:
        pass
    try:
        number = float(token)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _pajek_pairs(tokens: list[str]) -> dict:
    """`key value` pairs, with values read as int, then float, then string."""
    values = {}
    for key, text in zip(tokens[::2], tokens[1::2]):
        number = _pajek_number(text)
        values[key] = text if number is None else number
    return values


def from_pajek(
    filepath: Union[str, Path],
    directed: Optional[bool] = None,
    weighted: Optional[bool] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from a Pajek (.net) file.

    Pajek's format lists vertices under `*Vertices n` (each as `id "label"`, optionally followed by
    `x y` or `x y z` coordinates and `key value` parameters) and edges under `*Edges` (undirected)
    or `*Arcs` (directed), as `source target [weight]` lines with optional `key value` parameters.
    `*Edgeslist` and `*Arcslist` lines (a vertex followed by all its neighbors) are read too.
    Coordinates become a `pos` attribute and parameters become attributes. A two-mode network
    (`*Vertices n n1`) gets a `part` attribute: 0 for the first `n1` vertices and 1 for the rest.
    A relation label in a section header (`*Arcs :2 "advice"`) becomes the `rel` attribute of the
    section's edges.

    Vertices that are counted but not listed are labeled with their numbers. Only the first
    network in a file is read, and `*Matrix` sections aren't supported.

    Parameters
    ----------
    filepath
        Path to the Pajek file.
    directed
        Whether to create a directed graph. If `None`, the graph is directed when the file has an
        `*Arcs` or `*Arcslist` section. In a directed graph, each `*Edges` line becomes a pair of
        opposite arcs.
    weighted
        Whether the graph has weights. If `None`, detected from the presence of weights on edges.
    graph_name
        Name for the graph. If `None`, taken from the `*Network` line.

    Returns
    -------
    Graph
        A graph constructed from the Pajek file, built as a single step.

    See Also
    --------
    to_pajek : Write a graph to a Pajek file, numbering the vertices.
    from_gml : Read a GML file, with nested blocks as dicts.
    from_graphml : Read a GraphML file, with typed attributes.

    Examples
    --------
    A Pajek file can hold more than one relation among the same vertices, each in its own `*Arcs`
    section. Here three colleagues are asked who they go to for advice and who they count as
    friends; the coordinates place them for drawing:

    ```{python}
    import tempfile
    from pathlib import Path

    import edgecase as ec

    folder = Path(tempfile.mkdtemp())
    (folder / "office.net").write_text(
        "*Vertices 3\\n"
        '1 "Ana" 0.2 0.8\\n'
        '2 "Ben" 0.5 0.2\\n'
        '3 "Cy" 0.8 0.8\\n'
        '*Arcs :1 "advice"\\n'
        "2 1\\n"
        "3 1\\n"
        '*Arcs :2 "friendship"\\n'
        "1 3\\n"
        "3 1\\n"
    )
    office = ec.from_pajek(folder / "office.net")

    print(office.get_node("Ana").attributes)
    office.get_edge_df(labels=True)
    ```

    Each section's relation becomes the `rel` of its arcs, and the coordinates become `pos`.

    A file from `to_pajek()` comes back with its positions, weights and single-valued attributes,
    but not attributes that hold lists. The metro's stations keep their zones and lose their lines,
    which `to_pajek()` warns about (the warning is silenced here):

    ```{python}
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ec.to_pajek(ec.metro(), folder / "metro.net")
    metro = ec.from_pajek(folder / "metro.net")

    print(metro.count_nodes(), metro.count_edges(), metro.is_weighted())
    metro.get_node("Market").attributes
    ```
    """
    with open(Path(filepath), encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()

    count: Optional[int] = None
    first_mode: Optional[int] = None
    vertices: dict[int, tuple[Optional[str], dict]] = {}
    rows: list[tuple[int, int, Optional[float], dict, bool]] = []
    name: Optional[str] = None
    section: Optional[str] = None
    relation: dict = {}
    seen_network = False
    has_arcs = False

    for number, raw in enumerate(lines, 1):
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        if line.startswith("*"):
            head, _, rest = line[1:].partition(" ")
            head = head.lower()
            section = None
            if head == "network":
                if seen_network:
                    break
                seen_network = True
                name = rest.strip() or None
            elif head == "vertices":
                parts = rest.split()
                try:
                    count = int(parts[0])
                    first_mode = int(parts[1]) if len(parts) > 1 else None
                except (IndexError, ValueError):
                    raise ValueError(f"Line {number}: bad *Vertices line {raw!r}") from None
                section = "vertices"
            elif head in ("arcs", "edges", "arcslist", "edgeslist"):
                section = head
                has_arcs = has_arcs or head in ("arcs", "arcslist")
                relation = {}
                tokens = _pajek_tokens(rest)
                if tokens and tokens[0].startswith(":"):
                    label = tokens[1] if len(tokens) > 1 else tokens[0][1:]
                    relation = {"rel": label}
            elif head == "matrix":
                raise ValueError("Pajek *Matrix sections aren't supported")
            continue
        if section is None:
            continue

        tokens = _pajek_tokens(line)
        try:
            if section == "vertices":
                vid = int(tokens[0])
                label = tokens[1] if len(tokens) > 1 else None
                rest = tokens[2:]
                coords = []
                while rest and len(coords) < 3 and _pajek_number(rest[0]) is not None:
                    coords.append(float(rest.pop(0)))
                values = {}
                if len(coords) >= 2:
                    values["pos"] = coords[:2]
                if len(rest) % 2:
                    values["shape"] = rest.pop(0)
                values.update(_pajek_pairs(rest))
                vertices[vid] = (label, values)
            elif section in ("arcs", "edges"):
                source, target = int(tokens[0]), int(tokens[1])
                rest = tokens[2:]
                weight = None
                if rest and _pajek_number(rest[0]) is not None:
                    weight = float(rest.pop(0))
                values = {**relation, **_pajek_pairs(rest)}
                rows.append((source, target, weight, values, section == "arcs"))
            else:
                source = int(tokens[0])
                for target in tokens[1:]:
                    rows.append((source, int(target), None, dict(relation), section == "arcslist"))
        except (IndexError, ValueError):
            raise ValueError(
                f"Line {number}: can't read {raw!r} in the *{section} section"
            ) from None

    if directed is None:
        directed = has_arcs
    if weighted is None:
        weighted = any(weight is not None for _, _, weight, _, _ in rows)
    if graph_name is None:
        graph_name = name

    ids = sorted(set(range(1, (count or 0) + 1)) | set(vertices))
    nodes = []
    for vid in ids:
        label, values = vertices.get(vid, (None, {}))
        if first_mode is not None:
            values.setdefault("part", 0 if vid <= first_mode else 1)
        nodes.append((vid, label, values))

    edges = []
    for source, target, weight, values, is_arc in rows:
        edges.append((source, target, weight, values))
        if directed and not is_arc and source != target:
            edges.append((target, source, weight, dict(values)))

    return _build_graph(nodes, edges, directed, weighted, graph_name, _code("from_pajek", filepath))


_PAJEK_LINE_BREAK = re.compile(r"\r\n|[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]")


def _pajek_quote(text: str, always: bool = False) -> str:
    """
    A Pajek token; quoted when needed. Pajek has no escapes, so `"` becomes `'` and a line break
    becomes a space; any other whitespace is kept inside the quotes.
    """
    text = _PAJEK_LINE_BREAK.sub(" ", text.replace('"', "'"))
    if always or not text or any(c.isspace() for c in text):
        return f'"{text}"'
    return text


def to_pajek(
    graph: Graph,
    filepath: Union[str, Path],
) -> None:
    """
    Write a graph to a Pajek (.net) file.

    Vertices are numbered 1 to n in node ID order and written with their labels (quoted, with any
    `"` replaced by `'` and any line break by a space, since Pajek has no escapes). A node's `pos`
    attribute is written as its coordinates, and its other attributes as `key value` parameters.
    Edges are written under `*Arcs` (directed graphs) or `*Edges`, with their weights and
    attributes. Pajek parameters hold single values, so attributes holding lists, dicts or `None`
    are left out, with a warning; booleans are written as `1` and `0`.

    Parameters
    ----------
    graph
        The graph to write.
    filepath
        Output file path.

    See Also
    --------
    from_pajek : Read a Pajek file, with coordinates as positions.
    to_gml : Write a graph to GML, which keeps lists as repeated keys.
    to_graphml : Write a graph to GraphML, which keeps every attribute.

    Examples
    --------
    Each metro station is written as a numbered vertex with its position as coordinates and its zone
    as a parameter. Its list of lines can't be written, since a Pajek parameter holds one value, and
    the warning says so:

    ```{python}
    import tempfile
    import textwrap
    import warnings
    from pathlib import Path

    import edgecase as ec

    path = Path(tempfile.mkdtemp()) / "metro.net"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ec.to_pajek(ec.metro(), path)

    print(textwrap.fill(str(caught[0].message), 72))
    print("\\n".join(path.read_text().splitlines()[:5]))
    ```

    The edges follow under `*Edges`, each with its weight and its other attributes as
    parameters:

    ```{python}
    lines = path.read_text().splitlines()
    print("\\n".join(lines[lines.index("*Edges") :][:4]))
    ```

    Read back, the network has its 20 stations and 25 weighted links, and each station its position
    and zone, but no lines:

    ```{python}
    copy = ec.from_pajek(path)

    print(copy.count_nodes(), copy.count_edges(), copy.is_weighted())
    copy.get_node("Market").attributes
    ```
    """
    nodes = _nodes_of(graph)
    edges = _edges_of(graph)
    index = {nid: i for i, (nid, _, _) in enumerate(nodes, 1)}
    skipped: set[str] = set()

    def params(values: dict) -> list[str]:
        out = []
        for key, value in values.items():
            if isinstance(value, bool):
                value = int(value)
            if isinstance(value, (int, float)):
                text = repr(value) if isinstance(value, float) else str(value)
            elif isinstance(value, str):
                text = value
            else:
                skipped.add(key)
                continue
            out += [_pajek_quote(key), _pajek_quote(text)]
        return out

    lines = []
    if graph.get_graph_name():
        lines.append(f"*Network {' '.join(graph.get_graph_name().split())}")
    lines.append(f"*Vertices {len(nodes)}")
    for nid, label, attrs in nodes:
        parts = [str(index[nid]), _pajek_quote(str(nid) if label is None else label, always=True)]
        xy = _xy(attrs.get("pos"))
        if xy is not None:
            parts += [repr(xy[0]), repr(xy[1])]
            attrs = {k: v for k, v in attrs.items() if k != "pos"}
        lines.append(" ".join(parts + params(attrs)))

    lines.append("*Arcs" if graph.is_directed() else "*Edges")
    for source, target, weight, attrs in edges:
        parts = [str(index[source]), str(index[target])]
        if weight is not None:
            parts.append(repr(float(weight)))
        lines.append(" ".join(parts + params(attrs)))

    if skipped:
        warnings.warn(
            "Pajek parameters hold single values, so these attributes weren't written: "
            + ", ".join(sorted(skipped)),
            stacklevel=user_stacklevel(),
        )

    with open(Path(filepath), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
        f.write("\n")


# =============================================================================
# LEDA I/O
# =============================================================================

_LEDA_ITEM = re.compile(r"\|\{(.*)\}\|")
_LEDA_EDGE = re.compile(r"(\S+)\s+(\S+)\s+(\S+)\s+\|\{(.*)\}\|")
_LEDA_NUMERIC = {"int", "integer", "long", "short", "float", "double", "real"}


def from_leda(
    source: Union[str, bytes, Path, Sequence[str]],
    directed: Optional[bool] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from a LEDA native graph (`LEDA.GRAPH`) file.

    The format, from the LEDA C++ library, starts with three header lines (`LEDA.GRAPH`, the node
    data type and the edge data type) and a direction line (`-1` for directed, `-2` for
    undirected). Then come the number of nodes and one `|{data}|` line per node, and the number
    of edges and one `source target reversal |{data}|` line per edge, with nodes numbered from 1.
    Lines starting with `#` are comments.

    Each node is labeled with its data (or its number, if the data is empty). Edge data of a
    numeric type (`int`, `double` and the like) becomes the edge weight, giving a weighted graph;
    other non-empty edge data is kept in a `label` attribute. The reversal field (used by LEDA's
    bidirected graphs) is ignored. Files from LEDA versions before 4.5 have no direction line;
    their graphs are directed.

    Parameters
    ----------
    source
        A path to the file, the text itself (a string with at least one newline, or `""` for
        no lines), or a list of lines.
    directed
        Whether to create a directed graph. If `None` (the default), taken from the file's
        direction line.
    graph_name
        Name for the graph.

    Returns
    -------
    Graph
        A graph built as a single step.

    Raises
    ------
    ValueError
        If the text isn't a valid LEDA graph: a missing header, a bad count, a node or edge line
        that can't be read, an edge naming a node number outside 1 to n, or non-numeric data under
        a numeric edge type.

    See Also
    --------
    to_leda : Encode a graph as a LEDA native graph.
    from_gml : Read GML, which keeps all the attributes.
    from_tsv_edge_list : Read an edge list from a delimited text file.

    Examples
    --------
    A LEDA file names the node and edge data types up front. Here the edges carry `string` data,
    which comes back as a `label` attribute, and `-2` makes the graph undirected:

    ```{python}
    import edgecase as ec

    text = '''LEDA.GRAPH
    # three towns and the roads between them
    string
    string
    -2
    3
    |{Harwick}|
    |{Lowmoor}|
    |{Penstone}|
    2
    1 2 0 |{A41}|
    2 3 0 |{B4520}|
    '''
    roads = ec.from_leda(text)

    roads.get_edge_df(labels=True)
    ```

    With numeric edge data (`int`, `double` and the like) the graph is weighted. The `project()`
    network's weights survive a round trip, and so does its 66-day critical path:

    ```{python}
    project = ec.project()
    copy = ec.from_leda(ec.to_leda(project))

    print(copy.count_nodes(), copy.count_edges(), copy.is_weighted())
    [copy.get_label_from_id(i) for i in copy.dag_longest_path()]
    ```

    The tasks' owners, durations and positions aren't in the file, so the copy's nodes have only
    labels.
    """
    lines = [line.strip() for line in _text_lines(source)]
    lines = [line for line in lines if line and not line.startswith("#")]
    if len(lines) < 4 or lines[0] != "LEDA.GRAPH":
        raise ValueError("Not a LEDA graph: the text must start with a LEDA.GRAPH header")
    edge_type = lines[2].lower()
    position = 3

    def count(what: str) -> int:
        nonlocal position
        try:
            value = int(lines[position])
        except (IndexError, ValueError):
            line = lines[position] if position < len(lines) else "the end of the text"
            raise ValueError(f"Expected the number of {what}, got {line!r}") from None
        if value < 0:
            raise ValueError(f"The number of {what} can't be negative, got {value}")
        position += 1
        return value

    file_directed = True
    if lines[position].lstrip("+-").isdigit() and int(lines[position]) < 0:
        if lines[position] not in ("-1", "-2"):
            raise ValueError(f"The direction line must be -1 or -2, got {lines[position]!r}")
        file_directed = lines[position] == "-1"
        position += 1
    if directed is None:
        directed = file_directed

    n = count("nodes")
    nodes = []
    for number in range(1, n + 1):
        line = lines[position] if position < len(lines) else ""
        match = _LEDA_ITEM.fullmatch(line)
        if match is None:
            raise ValueError(f"Can't read node {number}: expected '|{{data}}|', got {line!r}")
        nodes.append((number, match.group(1) or None, {}))
        position += 1

    m = count("edges")
    weighted = edge_type in _LEDA_NUMERIC
    edges = []
    for number in range(1, m + 1):
        line = lines[position] if position < len(lines) else ""
        match = _LEDA_EDGE.fullmatch(line)
        if match is None:
            raise ValueError(
                f"Can't read edge {number}: expected 'source target reversal |{{data}}|', "
                f"got {line!r}"
            )
        ends = []
        for text in match.group(1, 2):
            if not text.isdigit() or not 1 <= int(text) <= n:
                raise ValueError(f"Edge {number} names node {text!r}, outside 1 to {n}")
            ends.append(int(text))
        data = match.group(4)
        weight, attrs = None, {}
        if weighted and data:
            try:
                weight = float(data)
            except ValueError:
                raise ValueError(
                    f"Edge {number} has data {data!r}, which isn't a number of type {edge_type!r}"
                ) from None
        elif data:
            attrs = {"label": data}
        edges.append((ends[0], ends[1], weight, attrs))
        position += 1

    return _build_graph(nodes, edges, directed, weighted, graph_name, _code("from_leda", source))


def _leda_item(text: str, what: str) -> str:
    if "}|" in text or "\n" in text or "\r" in text:
        raise ValueError(f"The {what} {text!r} can't be written to LEDA: it holds '}}|' or a newline")
    return f"|{{{text}}}|"


def to_leda(
    graph: Graph,
    filepath: Union[str, Path, None] = None,
) -> str:
    """
    Encode a graph as a LEDA native graph (`LEDA.GRAPH`).

    Nodes are numbered 1 to n in node ID order and written with their labels as `string` data
    (an unlabeled node gets its ID). The edge data is the weight (type `double`) in a weighted
    graph, the `label` attribute (type `string`) when any edge has one, and nothing (type `void`)
    otherwise. Other attributes aren't written. Undirected graphs get direction line `-2` and
    directed graphs `-1`; every reversal field is 0.

    Parameters
    ----------
    graph
        The graph to encode. Its labels (and edge `label` attributes) can't hold `}|` or a
        newline, since the format has no escapes.
    filepath
        If given, the text is also written to this file.

    Returns
    -------
    str
        The LEDA text.

    See Also
    --------
    from_leda : Read a LEDA native graph from a file or text.
    to_gml : Write a graph to GML, which keeps all the attributes.
    to_tsv_edge_list : Write a graph's edges as a delimited table.

    Examples
    --------
    The `project()` network has 16 tasks and 20 dependencies, each weighted by the days its first
    task takes. In LEDA's format the node lines carry the labels and the edge lines carry the
    weights, with nodes numbered from 1:

    ```{python}
    import edgecase as ec

    project = ec.project()
    text = ec.to_leda(project)
    lines = text.splitlines()

    print("\\n".join(lines[:8] + ["..."] + lines[21:25]))
    ```

    The weights are all the format keeps besides the labels, but they're enough for the critical
    path, which takes 66 days in the copy too. The tasks' owners, durations and positions
    are gone:

    ```{python}
    copy = ec.from_leda(text)

    print(copy.dag_longest_path_length())
    print(project.get_node("Sign lease").attributes)
    print(copy.get_node("Sign lease").attributes)
    ```
    """
    nodes = _nodes_of(graph)
    edges = _edges_of(graph)
    index = {nid: i for i, (nid, _, _) in enumerate(nodes, 1)}
    if graph.is_weighted():
        edge_type = "double"
        data = ["" if w is None else repr(float(w)) for _, _, w, _ in edges]
    elif any("label" in attrs for *_, attrs in edges):
        edge_type = "string"
        data = ["" if a.get("label") is None else str(a["label"]) for *_, a in edges]
    else:
        edge_type = "void"
        data = [""] * len(edges)

    lines = ["LEDA.GRAPH", "string", edge_type, "-1" if graph.is_directed() else "-2"]
    lines.append(str(len(nodes)))
    for nid, label, _ in nodes:
        lines.append(_leda_item(str(nid) if label is None else label, "node label"))
    lines.append(str(len(edges)))
    for (source, target, _, _), text in zip(edges, data):
        lines.append(f"{index[source]} {index[target]} 0 {_leda_item(text, 'edge label')}")
    return _write_text(lines, filepath)


# =============================================================================
# LaTeX (TikZ) output
# =============================================================================

_DOC_WRAPPER_TIKZ = r"""\documentclass{{report}}
\usepackage{{tikz}}
\usepackage{{subcaption}}

\begin{{document}}
{content}
\end{{document}}"""


_FIG_WRAPPER = r"""\begin{{figure}}
{content}{caption}{label}
\end{{figure}}"""


_SUBFIG_WRAPPER = r"""  \begin{{subfigure}}{{{size}\textwidth}}
{content}{caption}{label}
  \end{{subfigure}}"""


def _latex_node_values(graph: Graph, spec: Union[str, dict], what: str) -> dict[int, Any]:
    """Node ID -> value, from a node attribute name or a dict keyed by node ID or label."""
    if isinstance(spec, dict):
        return {graph._resolve_node_id(node): value for node, value in spec.items()}
    if not isinstance(spec, str):
        raise TypeError(f"{what}= must be a node attribute name or a dict, got {spec!r}")
    values = {}
    for nid, _, attrs in _nodes_of(graph):
        if spec in attrs:
            values[nid] = attrs[spec]
    return values


def _latex_edge_values(
    graph: Graph, edges: list[tuple[int, int, int, dict]], spec: Union[str, dict], what: str
) -> dict[int, Any]:
    """
    Edge ID -> value, from an edge attribute name or a dict keyed by edge ID or by a
    `(source, target)` pair of node IDs or labels (which covers every edge between them).
    """
    if isinstance(spec, str):
        return {eid: attrs[spec] for eid, _, _, attrs in edges if spec in attrs}
    if not isinstance(spec, dict):
        raise TypeError(f"{what}= must be an edge attribute name or a dict, got {spec!r}")
    directed = graph.is_directed()
    by_pair: dict[tuple[int, int], list[int]] = {}
    for eid, source, target, _ in edges:
        pair = (source, target) if directed else (min(source, target), max(source, target))
        by_pair.setdefault(pair, []).append(eid)
    ids = {eid for eid, *_ in edges}
    values = {}
    for key, value in spec.items():
        if isinstance(key, int) and not isinstance(key, bool):
            if key not in ids:
                raise ValueError(f"{what}= names edge {key}, which isn't in the graph")
            values[key] = value
        elif isinstance(key, tuple) and len(key) == 2:
            s, t = (graph._resolve_node_id(node) for node in key)
            pair = (s, t) if directed else (min(s, t), max(s, t))
            if pair not in by_pair:
                raise ValueError(f"{what}= names the node pair {key!r}, which has no edge")
            for eid in by_pair[pair]:
                values[eid] = value
        else:
            raise TypeError(
                f"{what}= keys must be edge IDs or (source, target) node pairs, got {key!r}"
            )
    return values


def to_latex_raw(
    graph: Graph,
    pos: Union[str, dict] = "pos",
    tikz_options: str = "",
    default_node_options: str = "",
    node_options: Union[str, dict] = "node_options",
    node_label: Union[str, dict] = "label",
    default_edge_options: str = "",
    edge_options: Union[str, dict] = "edge_options",
    edge_label: Union[str, dict] = "label",
    edge_label_options: Union[str, dict] = "edge_label_options",
) -> str:
    """
    The LaTeX/TikZ code that draws a graph, as a bare `tikzpicture` environment.

    The output matches NetworkX's `to_latex_raw()`: one `\\draw` path places every node, then a
    `scope` draws each edge as `\\draw (u) to (v);` (with `[->]` arrows in a directed graph and
    `loop` added to self-loops). TikZ names each node by its ID, and the node's text is its label
    unless `node_label=` gives other text. Use `to_latex()` to wrap the picture in a figure (and,
    by default, a compilable document).

    Every per-node and per-edge setting is either the name of an attribute to read or a dict.
    Node dicts are keyed by node ID or label; edge dicts by edge ID or by a `(source, target)`
    pair of nodes, which covers every edge between them.

    Parameters
    ----------
    graph
        The graph to draw.
    pos
        The node attribute holding each node's position, or a dict of positions. A position is an
        `(x, y)` pair (rounded to 3 decimals) or a TikZ coordinate string such as `"(1, 2)"` or
        `"(45:2)"`. The default reads the `pos` attribute the `layout_*()` methods set. If no node
        has a position, the nodes are placed on a circle of radius 2.
    tikz_options
        Options for the `tikzpicture` environment, such as `"[scale=2]"`.
    default_node_options
        Options for the path that draws all the nodes, such as `"[circle, draw]"`.
    node_options
        Per-node TikZ options (attribute name or dict), such as `"red"` or `"[fill=blue!20]"`.
    node_label
        Per-node text (attribute name or dict); LaTeX such as `"$v_1$"` is allowed. A node with
        none shows its label.
    default_edge_options
        Options for the scope that draws all the edges. The default is `[-]` for undirected
        graphs and `[->]` for directed ones; options with no `-` get that arrow style prepended.
    edge_options
        Per-edge TikZ options (attribute name or dict), such as `"bend left"`.
    edge_label
        Per-edge text (attribute name or dict). An edge with none has no label.
    edge_label_options
        Per-edge options for the label text (attribute name or dict), such as `"[above]"`.

    Returns
    -------
    str
        The `tikzpicture` code.

    Raises
    ------
    ValueError
        If some nodes have positions and others don't, or a position isn't a pair or a string.

    Technical Notes
    ---------------
    NetworkX writes each node under its own name; EdgeCase uses node IDs, which are always valid
    TikZ names (labels may hold characters such as `.`, `,` or `:` that TikZ reads specially).
    Labels are written as they are, so LaTeX special characters in them (`_`, `&`, `%`, `#`)
    need escaping or math mode, as in NetworkX.

    See Also
    --------
    to_latex : Wrap the picture in a figure and, by default, a compilable document.
    Graph.layout_spring : Compute the `pos` positions the picture places nodes at.
    to_dot : Write a graph in Graphviz's DOT language, for drawing with Graphviz.

    Examples
    --------
    Königsberg's land masses have positions in their `pos` attribute, and the picture places them
    there. Pairs of bridges join the same two land masses, so they'd be drawn on top of each other;
    bending one each way, by edge ID, keeps them apart, and each bridge's name labels its edge:

    ```{python}
    import edgecase as ec

    konigsberg = ec.konigsberg()
    bends = {1: "bend left=20", 2: "bend right=20",
             4: "bend left=20", 5: "bend right=20"}

    print(ec.to_latex_raw(
        konigsberg,
        default_node_options="[circle, draw]",
        edge_options=bends,
        edge_label="bridge",
    ))
    ```

    TikZ names the nodes by ID, as in `(1)`, and shows their labels. A per-edge setting given as a
    string is the name of an attribute to read, so options for every edge need a dict:

    ```{python}
    above = {edge: "[sloped, above]" for edge in konigsberg.get_edge_ids()}
    code = ec.to_latex_raw(konigsberg, edge_label="bridge",
                           edge_label_options=above)

    print(code.splitlines()[7])
    ```

    The `kind` attribute (island or bank) isn't drawn unless a setting reads it.
    """
    i4 = "\n    "
    i8 = "\n        "
    nodes = _nodes_of(graph)
    edges = [
        (eid, s, t, dict(graph.get_edge(eid).attributes or {}))
        for eid, s, t in sorted(graph._graph.edges())
    ]

    if isinstance(pos, dict):
        positions = {graph._resolve_node_id(node): value for node, value in pos.items()}
    else:
        positions = _latex_node_values(graph, pos, "pos")
    if not positions:
        positions = {
            nid: f"({round(360.0 * i / len(nodes), 3)}:2)" for i, (nid, _, _) in enumerate(nodes)
        }
    places = {}
    for nid, label, _ in nodes:
        name = str(nid) if label is None else label
        if nid not in positions:
            raise ValueError(f"Node {name!r} has no position")
        place = positions[nid]
        if not isinstance(place, str):
            try:
                x, y = place
                place = f"({round(x, 3)}, {round(y, 3)})"
            except (TypeError, ValueError):
                raise ValueError(
                    f"The position of node {name!r} isn't an (x, y) pair or a string: {place!r}"
                ) from None
        places[nid] = place

    n_opts = _latex_node_values(graph, node_options, "node_options")
    n_text = _latex_node_values(graph, node_label, "node_label")
    e_opts_of = _latex_edge_values(graph, edges, edge_options, "edge_options")
    e_text = _latex_edge_values(graph, edges, edge_label, "edge_label")
    e_label_opts = _latex_edge_values(graph, edges, edge_label_options, "edge_label_options")

    topts = "" if tikz_options == "" else f"[{tikz_options.strip('[]')}]"
    defn = "" if default_node_options == "" else f"[{default_node_options.strip('[]')}]"
    linestyle = "->" if graph.is_directed() else "-"
    if default_edge_options == "":
        defe = "[" + linestyle + "]"
    elif "-" in default_edge_options:
        defe = default_edge_options
    else:
        defe = f"[{linestyle},{default_edge_options.strip('[]')}]"

    result = "  \\begin{tikzpicture}" + topts
    result += i4 + "  \\draw" + defn
    for nid, label, _ in nodes:
        nopts = f"[{str(n_opts[nid]).strip('[]')}]" if nid in n_opts else ""
        text = n_text[nid] if nid in n_text else (str(nid) if label is None else label)
        result += i8 + f"{places[nid]} node{nopts} ({nid}){{{text}}}"
    result += ";\n"

    result += "      \\begin{scope}" + defe
    for eid, u, v, _ in edges:
        e_opts = f"{e_opts_of[eid]}".strip("[]") if eid in e_opts_of else ""
        if u == v and "loop" not in e_opts:
            e_opts = "loop," + e_opts
        e_opts = f"[{e_opts}]" if e_opts != "" else ""
        els = f"[{str(e_label_opts.get(eid, '')).strip('[]')}]"
        label = f" node{els} {{{e_text[eid]}}}" if eid in e_text else ""
        result += i8 + f"\\draw{e_opts} ({u}) to{label} ({v});"
    result += "\n      \\end{scope}\n    \\end{tikzpicture}\n"
    return result


def to_latex(
    graphs: Union[Graph, Sequence[Graph]],
    pos: Union[str, dict, Sequence[Union[str, dict]]] = "pos",
    tikz_options: str = "",
    default_node_options: str = "",
    node_options: Union[str, dict] = "node_options",
    node_label: Union[str, dict] = "node_label",
    default_edge_options: str = "",
    edge_options: Union[str, dict] = "edge_options",
    edge_label: Union[str, dict] = "edge_label",
    edge_label_options: Union[str, dict] = "edge_label_options",
    caption: str = "",
    latex_label: str = "",
    sub_captions: Optional[Sequence[str]] = None,
    sub_labels: Optional[Sequence[str]] = None,
    n_rows: int = 1,
    as_document: bool = True,
    document_wrapper: str = _DOC_WRAPPER_TIKZ,
    figure_wrapper: str = _FIG_WRAPPER,
    subfigure_wrapper: str = _SUBFIG_WRAPPER,
    filepath: Union[str, Path, None] = None,
) -> str:
    """
    LaTeX code that draws one or more graphs with TikZ, in a figure environment.

    A single graph is drawn in a `figure`; a list of graphs is drawn as `subfigure`s of one
    figure, arranged in `n_rows=` rows. By default the figure is wrapped in a minimal `report`
    document that loads `tikz` and `subcaption`, so the output compiles as it is (with `pdflatex`,
    say). The output matches NetworkX's `to_latex()`, and `filepath=` covers its `write_latex()`.
    Each picture comes from `to_latex_raw()`, which describes the drawing settings.

    Parameters
    ----------
    graphs
        The graph to draw, or a list of graphs to draw as subfigures.
    pos
        Node positions, as in `to_latex_raw()`. For a list of graphs, a list with one setting per
        graph is allowed too.
    tikz_options
        Options for each `tikzpicture` environment.
    default_node_options
        Options for the path that draws all the nodes.
    node_options
        Per-node TikZ options (attribute name or dict).
    node_label
        Per-node text (attribute name or dict). A node with none shows its label.
    default_edge_options
        Options for the scope that draws all the edges.
    edge_options
        Per-edge TikZ options (attribute name or dict).
    edge_label
        Per-edge text (attribute name or dict).
    edge_label_options
        Per-edge options for the label text (attribute name or dict).
    caption
        The figure's caption, if any.
    latex_label
        The figure's `\\label`, for `\\ref` from the text, if any.
    sub_captions
        One caption per subfigure (for a list of graphs).
    sub_labels
        One `\\label` per subfigure (for a list of graphs).
    n_rows
        The number of rows of subfigures; each subfigure is `1 / n_rows` of the text width wide.
    as_document
        Whether to wrap the figure in a compilable document.
    document_wrapper
        A format string with a `{content}` field that wraps the figure into a document.
    figure_wrapper
        A format string with `{content}`, `{caption}` and `{label}` fields for the figure.
    subfigure_wrapper
        A format string with `{size}`, `{content}`, `{caption}` and `{label}` fields for each
        subfigure.
    filepath
        If given, the code is also written to this file.

    Returns
    -------
    str
        The LaTeX code.

    Raises
    ------
    ValueError
        If the lists of graphs, positions, subfigure captions and subfigure labels differ in
        length, or a graph's positions are incomplete (see `to_latex_raw()`).

    See Also
    --------
    to_latex_raw : The bare `tikzpicture` code, with the drawing settings explained.
    to_dot : Write a graph in Graphviz's DOT language, for drawing with Graphviz.
    Graph.plot : Draw a graph in a notebook.

    Examples
    --------
    The `causal()` diagram has one unobserved cause, Genetics, which a dashed outline can mark. The
    settings come from the `observed` attribute, read into a dict keyed by node ID. The output is a
    whole document that compiles as it is:

    ```{python}
    import edgecase as ec

    causal = ec.causal()
    observed = causal.get_node_attrs("observed")
    dashed = {node: "dashed" for node, seen in observed.items() if not seen}

    code = ec.to_latex(
        causal,
        default_node_options="[draw, rounded corners]",
        node_options=dashed,
        caption="Causes of heart disease",
        latex_label="fig:causal",
    )
    lines = code.splitlines()

    print("\\n".join(lines[:11] + ["..."] + lines[-5:]))
    ```

    A list of graphs becomes subfigures of one figure. Each subfigure is `1 / n_rows` of the text
    width wide, following NetworkX, so `n_rows=2` puts two graphs side by side. Here the drawn
    positions are compared with a circular layout, and the document is left out:

    ```{python}
    code = ec.to_latex(
        [ec.causal(), ec.causal().layout_circular()],
        sub_captions=["As drawn", "Circular"],
        n_rows=2,
        as_document=False,
    )

    for line in code.splitlines():
        if "sub" in line or "caption" in line:
            print(line)
    ```

    Everything comes from positions, labels and these settings, so attributes that no setting reads
    don't appear.
    """
    settings = (
        tikz_options,
        default_node_options,
        node_options,
        node_label,
        default_edge_options,
        edge_options,
        edge_label,
        edge_label_options,
    )
    if isinstance(graphs, Graph):
        raw = to_latex_raw(graphs, pos, *settings)
    else:
        graphs = list(graphs)
        count = len(graphs)
        positions = [pos] * count if isinstance(pos, (str, dict)) else list(pos)
        sub_captions = [""] * count if sub_captions is None else list(sub_captions)
        sub_labels = [""] * count if sub_labels is None else list(sub_labels)
        if not (count == len(positions) == len(sub_captions) == len(sub_labels)):
            raise ValueError(
                "The lists of graphs, positions, sub_captions and sub_labels must be the same "
                "length"
            )
        size = 1 / n_rows
        raw = ""
        for graph, place, subcap, sublbl in zip(graphs, positions, sub_captions, sub_labels):
            subraw = to_latex_raw(graph, place, *settings)
            cap = f"    \\caption{{{subcap}}}" if subcap else ""
            lbl = f"\\label{{{sublbl}}}" if sublbl else ""
            raw += subfigure_wrapper.format(size=size, content=subraw, caption=cap, label=lbl)
            raw += "\n"

    raw = raw[:-1]
    cap = f"\n  \\caption{{{caption}}}" if caption else ""
    lbl = f"\\label{{{latex_label}}}" if latex_label else ""
    text = figure_wrapper.format(content=raw, caption=cap, label=lbl)
    if as_document:
        text = document_wrapper.format(content=text)
    if filepath is not None:
        with open(Path(filepath), "w", encoding="utf-8") as f:
            f.write(text)
    return text


# =============================================================================
# graph6 / sparse6
# =============================================================================

_PLUS_63 = bytes((i + 63) & 0xFF for i in range(256))


def _n_to_data(n: int) -> list[int]:
    """The graph6/sparse6 encoding of a node count, as 6-bit values."""
    if n <= 62:
        return [n]
    if n <= 258047:
        return [63, (n >> 12) & 0x3F, (n >> 6) & 0x3F, n & 0x3F]
    if n <= 68719476735:
        return [63, 63] + [(n >> shift) & 0x3F for shift in (30, 24, 18, 12, 6, 0)]
    raise ValueError(f"graph6 and sparse6 hold at most 68719476735 nodes, not {n}")


def _data_to_n(data: bytes) -> tuple[int, bytes]:
    """Split 6-bit values into the node count and the rest."""
    if not data:
        raise ValueError("graph6/sparse6 data is empty")
    if data[0] <= 62:
        return data[0], data[1:]
    if len(data) >= 4 and data[1] <= 62:
        return (data[1] << 12) + (data[2] << 6) + data[3], data[4:]
    if len(data) >= 8:
        return sum(data[2 + i] << (30 - 6 * i) for i in range(6)), data[8:]
    raise ValueError("graph6/sparse6 data ends inside the node count")


def _undirected_index(graph: Graph, fmt: str) -> tuple[int, list[tuple[int, int]]]:
    """The node count and `(i, j)` edge positions (0-based, in node ID order)."""
    if graph.is_directed():
        raise ValueError(f"{fmt} holds undirected graphs only; this graph is directed")
    ids = sorted(graph.get_node_ids(limit=None))
    index = {nid: i for i, nid in enumerate(ids)}
    pairs = [(index[s], index[t]) for _, s, t in sorted(graph._graph.edges())]
    return len(ids), pairs


def _six_bit_lines(source: Union[str, bytes, Path], header: bytes) -> list[bytes]:
    """The non-empty lines of graph6/sparse6 input as 6-bit values, headers removed."""
    if isinstance(source, Path) or (isinstance(source, str) and os.path.isfile(source)):
        raw = Path(source).read_bytes()
    elif isinstance(source, str):
        raw = source.encode("ascii", errors="replace")
    elif isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
    else:
        raise TypeError(f"source= must be a string, bytes or a path; got {type(source).__name__}")
    lines = []
    for line in raw.splitlines():
        line = line.strip()
        if line.startswith(header):
            line = line[len(header) :]
        if not line:
            continue
        if any(c < 63 or c > 126 for c in line.lstrip(b":;&")):
            raise ValueError(f"Not graph6/sparse6 data: {line[:40]!r}")
        lines.append(line)
    if not lines:
        raise ValueError("No graph6/sparse6 data found")
    return lines


def _numbered_graph(n: int, edges: list[tuple[int, int]], code: str) -> Graph:
    """An undirected graph with nodes labeled '1' to 'n' (edges given 0-based)."""
    nodes = [(i, str(i + 1), {}) for i in range(n)]
    return _build_graph(nodes, [(i, j, None, {}) for i, j in edges], False, False, None, code)


def to_graph6(
    graph: Graph,
    filepath: Union[str, Path, None] = None,
    header: bool = False,
) -> str:
    """
    Encode a graph in graph6 format.

    graph6 is the compact text format of nauty, the House of Graphs and many graph enumeration
    tools: one line of printable ASCII per graph, holding the node count and the upper triangle of
    the adjacency matrix. It stores structure only: node order (by ID) is kept, but labels,
    weights and attributes aren't.

    Parameters
    ----------
    graph
        The graph to encode. It must be undirected, with no self-loops or parallel edges (use
        `to_sparse6()` for those).
    filepath
        If given, the encoding is also written to this file (as one line).
    header
        Whether to start the encoding with the `>>graph6<<` header.

    Returns
    -------
    str
        The graph6 encoding, without a trailing newline.

    See Also
    --------
    from_graph6 : Read graph6 data, one graph or a whole collection.
    to_sparse6 : Encode a graph in sparse6, which also holds parallel edges.
    to_adjlist : Write a graph as a plain-text adjacency list, with labels.

    Examples
    --------
    graph6 packs the upper triangle of the adjacency matrix into printable characters. The proteins
    network's 31 proteins and 56 interactions take one line, which starts:

    ```{python}
    import edgecase as ec

    proteins = ec.proteins()
    code = ec.to_graph6(proteins)

    print(len(code))
    code[:40] + "..."
    ```

    Only the structure is kept. Read back, the network is the same graph, but its proteins are
    numbered `"1"` to `"31"` in node ID order, and their names and attributes are gone:

    ```{python}
    copy = ec.from_graph6(code)

    print(copy.is_isomorphic(proteins))
    copy.get_node_df()["label"].head(3).to_list()
    ```

    A matrix has one entry per pair, so graph6 can't hold parallel edges, and Königsberg's bridges
    raise an error that points to sparse6:

    ```{python}
    try:
        ec.to_graph6(ec.konigsberg())
    except ValueError as error:
        print(error)
    ```
    """
    n, pairs = _undirected_index(graph, "graph6")
    bits = bytearray((n * (n - 1) // 2 + 5) // 6)
    for i, j in pairs:
        if i == j:
            raise ValueError("graph6 can't hold self-loops; use to_sparse6() instead")
        if i > j:
            i, j = j, i
        p = j * (j - 1) // 2 + i
        mask = 32 >> (p % 6)
        if bits[p // 6] & mask:
            raise ValueError("graph6 can't hold parallel edges; use to_sparse6() instead")
        bits[p // 6] |= mask
    text = (bytes(_n_to_data(n)) + bytes(bits)).translate(_PLUS_63).decode("ascii")
    if header:
        text = ">>graph6<<" + text
    if filepath is not None:
        with open(Path(filepath), "w", encoding="ascii") as f:
            f.write(text + "\n")
    return text


def from_graph6(source: Union[str, bytes, Path]) -> Union[Graph, list[Graph]]:
    """
    Create a graph from graph6 data.

    The nodes are labeled `"1"` to `"n"` in the order of the adjacency matrix. A file (or string)
    can hold one graph per line, as graph collections like the House of Graphs do; then a list of
    graphs is returned.

    Parameters
    ----------
    source
        The graph6 data, as a string or bytes, or a path to a file holding it. A string naming an
        existing file is read as a path. A `>>graph6<<` header is allowed.

    Returns
    -------
    Graph or list[Graph]
        The graph, or a list of graphs if the input has more than one line.

    See Also
    --------
    to_graph6 : Encode a graph in graph6, one line of text.
    from_sparse6 : Read sparse6, which also holds parallel edges and self-loops.
    Graph.is_isomorphic : Check whether a graph read back has the same structure.

    Examples
    --------
    Collections such as the House of Graphs, or the output of nauty's `geng`, hold one graph per
    line, and a list of graphs comes back. Here are four graphs on four nodes (a path, a star, a
    cycle and a complete graph), and only the cycle has an Eulerian circuit:

    ```{python}
    import edgecase as ec

    graphs = ec.from_graph6("Ch\\nCs\\nCl\\nC~\\n")

    print([g.count_edges() for g in graphs])
    [g.is_eulerian() for g in graphs]
    ```

    A graph from `to_graph6()` comes back with its structure only. The proteins network has its 31
    nodes and 56 edges, numbered `"1"` to `"31"` in the original's node ID order, but no names:

    ```{python}
    proteins = ec.proteins()
    copy = ec.from_graph6(ec.to_graph6(proteins))

    print(copy.count_nodes(), copy.count_edges())
    print(copy.is_isomorphic(proteins))
    copy.get_node_df()["label"].head(3).to_list()
    ```
    """
    graphs = []
    for line in _six_bit_lines(source, b">>graph6<<"):
        if line[:1] in (b":", b";", b"&"):
            raise ValueError("This is sparse6 or digraph6 data, not graph6")
        n, data = _data_to_n(bytes(c - 63 for c in line))
        expected = (n * (n - 1) // 2 + 5) // 6
        if len(data) != expected:
            raise ValueError(
                f"graph6 data for {n} nodes needs {expected} adjacency characters, not {len(data)}"
            )
        edges = []
        for byte_index, byte in enumerate(data):
            if not byte:
                continue
            for k in range(6):
                if byte & (32 >> k):
                    p = 6 * byte_index + k
                    j = (1 + math.isqrt(8 * p + 1)) // 2
                    if j < n:
                        edges.append((p - j * (j - 1) // 2, j))
        graphs.append(_numbered_graph(n, edges, _code("from_graph6", source)))
    return graphs[0] if len(graphs) == 1 else graphs


def to_sparse6(
    graph: Graph,
    filepath: Union[str, Path, None] = None,
    header: bool = False,
) -> str:
    """
    Encode a graph in sparse6 format.

    sparse6 is graph6's companion for sparse graphs: it lists edges rather than the whole
    adjacency matrix, so it's much shorter for graphs with few edges, and it can hold self-loops
    and parallel edges. Like graph6 it stores structure only (node order by ID is kept).

    Parameters
    ----------
    graph
        The graph to encode. It must be undirected.
    filepath
        If given, the encoding is also written to this file (as one line).
    header
        Whether to start the encoding with the `>>sparse6<<` header.

    Returns
    -------
    str
        The sparse6 encoding (starting with `:`), without a trailing newline.

    See Also
    --------
    from_sparse6 : Read sparse6 data, one graph or a whole collection.
    to_graph6 : Encode a graph in graph6, shorter for dense graphs.
    to_adjlist : Write a graph as a plain-text adjacency list, with labels.

    Examples
    --------
    sparse6 lists the edges, so it can hold the parallel edges that graph6 can't. Königsberg's
    seven bridges fit in a few characters, and come back as seven edges:

    ```{python}
    import edgecase as ec

    code = ec.to_sparse6(ec.konigsberg())
    copy = ec.from_sparse6(code)

    print(code)
    print(copy.count_nodes(), copy.count_edges())
    ```

    The land masses come back numbered `"1"` to `"4"`, since only the structure is written.

    Listing edges is shorter than a matrix when there are few of them. The proteins network's 56
    interactions among 31 proteins take 58 characters in sparse6 and 79 in graph6:

    ```{python}
    proteins = ec.proteins()

    len(ec.to_sparse6(proteins)), len(ec.to_graph6(proteins))
    ```
    """
    n, pairs = _undirected_index(graph, "sparse6")
    k = max(1, (n - 1).bit_length())

    def enc(x: int) -> list[int]:
        return [(x >> (k - 1 - i)) & 1 for i in range(k)]

    bits: list[int] = []
    current = 0
    for v, u in sorted((max(i, j), min(i, j)) for i, j in pairs):
        if v == current:
            bits.append(0)
            bits.extend(enc(u))
        elif v == current + 1:
            current += 1
            bits.append(1)
            bits.extend(enc(u))
        else:
            current = v
            bits.append(1)
            bits.extend(enc(v))
            bits.append(0)
            bits.extend(enc(u))
    if k < 6 and n == (1 << k) and (-len(bits)) % 6 >= k and current < n - 1:
        # Padding with 1s here would read back as an edge to node n - 1, so pad with a 0 first
        bits.append(0)
    bits.extend([1] * ((-len(bits)) % 6))

    data = [int("".join(map(str, bits[i : i + 6])), 2) for i in range(0, len(bits), 6)]
    text = ":" + (bytes(_n_to_data(n)) + bytes(data)).translate(_PLUS_63).decode("ascii")
    if header:
        text = ">>sparse6<<" + text
    if filepath is not None:
        with open(Path(filepath), "w", encoding="ascii") as f:
            f.write(text + "\n")
    return text


def from_sparse6(source: Union[str, bytes, Path]) -> Union[Graph, list[Graph]]:
    """
    Create a graph from sparse6 data.

    The nodes are labeled `"1"` to `"n"`. Self-loops and parallel edges are kept. A file (or
    string) can hold one graph per line; then a list of graphs is returned. Incremental sparse6
    (lines starting with `;`) isn't supported.

    Parameters
    ----------
    source
        The sparse6 data, as a string or bytes, or a path to a file holding it. A string naming an
        existing file is read as a path. A `>>sparse6<<` header is allowed.

    Returns
    -------
    Graph or list[Graph]
        The graph, or a list of graphs if the input has more than one line.

    See Also
    --------
    to_sparse6 : Encode a graph in sparse6, with parallel edges and self-loops.
    from_graph6 : Read graph6, sparse6's companion for dense graphs.
    Graph.is_isomorphic : Check whether a graph read back has the same structure.

    Examples
    --------
    A sparse6 string starts with `:`. This one is Königsberg, from `to_sparse6()`, and its pairs
    of parallel bridges come back as pairs of edges:

    ```{python}
    import edgecase as ec

    konigsberg = ec.from_sparse6(":C__`V")

    print(konigsberg.count_nodes(), konigsberg.count_edges())
    konigsberg.get_edges_str_repr(use_labels=True)
    ```

    Only the structure is kept, so the land masses are numbered `"1"` to `"4"` in the original's
    node ID order, and the bridges' names are lost. The structure is all Euler's question needs, and
    the answer is still no:

    ```{python}
    konigsberg.has_eulerian_path()
    ```
    """
    graphs = []
    for line in _six_bit_lines(source, b">>sparse6<<"):
        if line[:1] == b";":
            raise ValueError("Incremental sparse6 (starting with ';') isn't supported")
        if line[:1] != b":":
            raise ValueError("sparse6 data starts with ':'")
        n, data = _data_to_n(bytes(c - 63 for c in line[1:]))
        k = max(1, (n - 1).bit_length())

        edges = []
        v = 0
        for b, x in _sparse6_pairs(data, k):
            if b:
                v += 1
            if x >= n or v >= n:
                # The 1s padding the last character can read as an oversized number
                break
            if x > v:
                v = x
            else:
                edges.append((x, v))
        graphs.append(_numbered_graph(n, edges, _code("from_sparse6", source)))
    return graphs[0] if len(graphs) == 1 else graphs


def _sparse6_pairs(data: bytes, k: int):
    """The `(b, x)` pairs of sparse6 edge data: a 1-bit flag and a k-bit number."""
    chunks = iter(data)
    d = 0
    d_len = 0
    while True:
        if d_len < 1:
            try:
                d = next(chunks)
            except StopIteration:
                return
            d_len = 6
        d_len -= 1
        b = (d >> d_len) & 1
        x = d & ((1 << d_len) - 1)
        x_len = d_len
        while x_len < k:
            try:
                d = next(chunks)
            except StopIteration:
                return
            d_len = 6
            x = (x << 6) + d
            x_len += 6
        x >>= x_len - k
        d_len = x_len - k
        yield b, x


# =============================================================================
# NumPy, SciPy sparse and pandas
# =============================================================================


def _require(module: str) -> Any:
    """Import an optional dependency, with an install hint if it's missing."""
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as err:
        package = module.split(".", 1)[0]
        raise ImportError(
            f"This function needs {package}, which isn't installed (`pip install {package}`)"
        ) from err


def _node_order(graph: Graph, nodelist: Optional[Sequence]) -> list[int]:
    """Node IDs in matrix order: `nodelist` (IDs or labels) or else ID order."""
    if nodelist is None:
        return sorted(graph.get_node_ids(limit=None))
    ids = [graph._node_id_or_raise(node) for node in nodelist]
    if len(set(ids)) < len(ids):
        raise ValueError("nodelist names a node more than once")
    return ids


def _node_names(graph: Graph, ids: list[int]) -> list[str]:
    """The name each node gets in an export (its label, or its ID if unlabeled), for `ids`."""
    keys = _node_keys(
        [(nid, graph.get_label_from_id(nid), {}) for nid in graph.get_node_ids(limit=None)]
    )
    return [keys[nid] for nid in ids]


def _matrix_entries(
    graph: Graph,
    ids: list[int],
    weighted: Optional[bool],
    multigraph_weight: str,
) -> tuple[Any, Any, Any]:
    """
    The `(rows, cols, values)` arrays of a graph's adjacency matrix, one entry per nonzero cell.

    An edge counts its weight (1 if it has none or weights aren't used). Parallel edges combine
    by `multigraph_weight` ("sum", "min" or "max"). An undirected edge fills both of its cells, a
    self-loop only its diagonal cell. Edges to nodes outside `ids` are left out.
    """
    np = _require("numpy")
    reduce = {"sum": np.add, "min": np.minimum, "max": np.maximum}.get(multigraph_weight)
    if reduce is None:
        raise ValueError(
            f"multigraph_weight must be 'sum', 'min' or 'max', not {multigraph_weight!r}"
        )
    index = {nid: i for i, nid in enumerate(ids)}
    use_weights = graph._use_weights(weighted)
    directed = graph.is_directed()
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for _, source, target, weight in graph._graph._weighted_edges():
        i, j = index.get(source), index.get(target)
        if i is None or j is None:
            continue
        value = weight if use_weights and weight is not None else 1.0
        rows.append(i)
        cols.append(j)
        vals.append(value)
        if not directed and i != j:
            rows.append(j)
            cols.append(i)
            vals.append(value)
    r = np.asarray(rows, dtype=np.int64)
    c = np.asarray(cols, dtype=np.int64)
    v = np.asarray(vals, dtype=float)
    if len(r):
        order = np.lexsort((c, r))
        r, c, v = r[order], c[order], v[order]
        starts = np.flatnonzero(np.r_[True, (r[1:] != r[:-1]) | (c[1:] != c[:-1])])
        r, c, v = r[starts], c[starts], reduce.reduceat(v, starts)
    return r, c, v


def _from_entries(
    n: int,
    rows: Any,
    cols: Any,
    vals: Any,
    directed: bool,
    weighted: Optional[bool],
    parallel_edges: bool,
    node_labels: Optional[Sequence],
    graph_name: Optional[str],
    code: str,
) -> Graph:
    """
    Build a graph from the edge cells of a square matrix (already checked for symmetry when
    undirected, and with each undirected edge's cell given only once).
    """
    np = _require("numpy")
    if len(vals) and not np.all(np.isfinite(vals)):
        raise ValueError(
            "The matrix has non-finite entries; pass the value it uses for non-edges as nonedge="
        )
    if node_labels is None:
        labels = [str(i) for i in range(n)]
    else:
        labels = [str(label) for label in node_labels]
        if len(labels) != n:
            raise ValueError(f"node_labels has {len(labels)} labels for {n} nodes")
        if len(set(labels)) < n:
            raise ValueError("node_labels holds the same label more than once")

    if parallel_edges:
        if len(vals) and not (np.all(vals >= 0) and np.all(vals == np.floor(vals))):
            raise ValueError("With parallel_edges=True, each entry must be a whole number of edges")
        weighted = bool(weighted)
        edges = [
            (i, j, 1.0, {})
            for i, j, count in zip(rows.tolist(), cols.tolist(), vals.tolist())
            for _ in range(int(count))
        ]
    else:
        if weighted is None:
            weighted = bool(np.any(vals != 1))
        edges = [
            (i, j, value, {})
            for i, j, value in zip(rows.tolist(), cols.tolist(), vals.astype(float).tolist())
        ]
    nodes = [(i, label, {}) for i, label in enumerate(labels)]
    return _build_graph(nodes, edges, directed, weighted, graph_name, code)


def _from_dense(
    array: Any,
    directed: bool,
    weighted: Optional[bool],
    parallel_edges: bool,
    node_labels: Optional[Sequence],
    nonedge: float,
    graph_name: Optional[str],
    code: str,
) -> Graph:
    np = _require("numpy")
    matrix = np.asarray(array)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"The matrix must be square, not of shape {matrix.shape}")
    if not (np.issubdtype(matrix.dtype, np.number) or matrix.dtype == bool) or np.iscomplexobj(
        matrix
    ):
        raise TypeError(f"The matrix must hold real numbers, not {matrix.dtype}")
    matrix = matrix.astype(float)
    edge = ~np.isnan(matrix) if math.isnan(nonedge) else matrix != nonedge
    if not directed:
        if not (np.array_equal(edge, edge.T) and np.array_equal(matrix[edge], matrix.T[edge])):
            raise ValueError(
                "The matrix isn't symmetric, so it can't describe an undirected graph; "
                "pass directed=True"
            )
        edge = np.triu(edge)
    rows, cols = np.nonzero(edge)
    return _from_entries(
        matrix.shape[0],
        rows,
        cols,
        matrix[rows, cols],
        directed,
        weighted,
        parallel_edges,
        node_labels,
        graph_name,
        code,
    )


def to_numpy_array(
    graph: Graph,
    nodelist: Optional[Sequence[Union[int, str]]] = None,
    weighted: Optional[bool] = None,
    nonedge: float = 0.0,
    multigraph_weight: str = "sum",
    dtype: Any = None,
) -> Any:
    """
    Convert a graph to a NumPy adjacency matrix.

    Entry `[i, j]` holds the weight of the edge from node `i` to node `j` (1 for an edge with no
    weight), or `nonedge=` when there's no such edge. An undirected graph gives a symmetric
    matrix, and a self-loop puts its weight on the diagonal once. Parallel edges are combined:
    by default their weights are summed, so in an unweighted graph the entry counts the edges.
    The result matches NetworkX's `to_numpy_array()`.

    Parameters
    ----------
    graph
        The graph to convert.
    nodelist
        The nodes (IDs or labels) for the rows and columns, in order. Edges to nodes outside it
        are left out. If `None`, every node is used, in ID order.
    weighted
        Whether entries hold edge weights (`True`) or count edges (`False`). If `None`, follows
        the graph's `weighted` setting.
    nonedge
        The value for node pairs with no edge between them, such as `0.0` (the default) or
        `float("inf")` for distance-style matrices.
    multigraph_weight
        How parallel edges combine: `"sum"` (the default), `"min"` or `"max"`.
    dtype
        The NumPy dtype of the result (float by default).

    Returns
    -------
    numpy.ndarray
        The adjacency matrix, with its rows and columns in node ID order (or in the order of
        `nodelist=`, if given).

    See Also
    --------
    from_numpy_array : Build a graph from a NumPy array, reading counts as parallel edges.
    to_scipy_sparse_array : Convert a graph to a sparse matrix, storing only the edges.
    to_pandas_adjacency : Convert a graph to a pandas adjacency matrix, labeled by node.

    Examples
    --------
    The rows follow the node IDs unless `nodelist=` sets the order, here by label. Königsberg's
    parallel bridges are summed, so Kneiphof's entries count its two bridges to each bank:

    ```{python}
    import edgecase as ec

    banks = ["North Bank", "Kneiphof", "Lomse", "South Bank"]
    array = ec.to_numpy_array(ec.konigsberg(), nodelist=banks)

    array
    ```

    An array is ready for NumPy's arithmetic. Each row's sum is its land mass's number of bridges,
    and all four are odd, which is Euler's reason that no walk crosses every bridge once:

    ```{python}
    array.sum(axis=1)
    ```

    The bridges' names don't come across, since an entry holds only a number.
    """
    np = _require("numpy")
    ids = _node_order(graph, nodelist)
    rows, cols, vals = _matrix_entries(graph, ids, weighted, multigraph_weight)
    matrix = np.full((len(ids), len(ids)), nonedge, dtype=float)
    matrix[rows, cols] = vals
    return matrix if dtype is None else matrix.astype(dtype)


def from_numpy_array(
    array: Any,
    directed: bool = False,
    weighted: Optional[bool] = None,
    parallel_edges: bool = False,
    node_labels: Optional[Sequence[Union[int, str]]] = None,
    nonedge: float = 0.0,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from a NumPy adjacency matrix.

    Each entry that isn't `nonedge=` (0 by default) becomes an edge from the row's node to the
    column's node, weighted by the entry. For an undirected graph the matrix must be symmetric,
    and each edge is read once from the upper triangle (with the diagonal holding self-loops).

    Parameters
    ----------
    array
        A square array (or anything `numpy.asarray()` accepts) of real numbers.
    directed
        Whether to create a directed graph.
    weighted
        Whether the edges get the entries as weights. If `None`, they do when any edge's entry
        isn't 1.
    parallel_edges
        If `True`, each entry is a count of parallel edges (it must be a whole number), so an
        entry of 3 gives three edges. This is how an unweighted multigraph's matrix reads back.
    node_labels
        Labels for the nodes, in row order. If `None`, the nodes are labeled `"0"`, `"1"`, ...
    nonedge
        The entry value that means "no edge" (it can be `float("nan")` or `float("inf")`).
    graph_name
        Name for the graph.

    Returns
    -------
    Graph
        A graph with one node per row, built as a single step.

    See Also
    --------
    to_numpy_array : Convert a graph to a NumPy array, with parallel edges combined.
    from_scipy_sparse_array : Build a graph from a SciPy sparse matrix.
    from_pandas_adjacency : Build a graph from a labeled pandas adjacency matrix.

    Examples
    --------
    A symmetric array gives an undirected graph, read once from the upper triangle. Entries other
    than 1 make it weighted:

    ```{python}
    import numpy as np

    import edgecase as ec

    km = np.array([[0, 26, 50], [26, 0, 33], [50, 33, 0]])
    towns = ["Harwick", "Lowmoor", "Penstone"]
    roads = ec.from_numpy_array(km, node_labels=towns)

    print(roads.get_edges_str_repr(use_labels=True))
    roads.get_edge_df()["weight"].to_list()
    ```

    An array from `to_numpy_array()` sums parallel edges, so Königsberg's pairs of bridges are 2s.
    Read back as they are, those 2s are weights on five edges; with `parallel_edges=True`, they're
    counts again, and all seven bridges come back (though not their names):

    ```{python}
    banks = ["North Bank", "Kneiphof", "Lomse", "South Bank"]
    array = ec.to_numpy_array(ec.konigsberg(), nodelist=banks)

    weighted = ec.from_numpy_array(array, node_labels=banks)
    bridges = ec.from_numpy_array(
        array, node_labels=banks, parallel_edges=True
    )

    print(weighted.count_edges(), weighted.is_weighted())
    print(bridges.count_edges(), bridges.is_weighted())
    ```
    """
    return _from_dense(
        array,
        directed,
        weighted,
        parallel_edges,
        node_labels,
        nonedge,
        graph_name,
        _code("from_numpy_array", array),
    )


def to_scipy_sparse_array(
    graph: Graph,
    nodelist: Optional[Sequence[Union[int, str]]] = None,
    weighted: Optional[bool] = None,
    multigraph_weight: str = "sum",
    dtype: Any = None,
    format: str = "csr",
) -> Any:
    """
    Convert a graph to a SciPy sparse adjacency matrix.

    The sparse counterpart of `to_numpy_array()`: entry `[i, j]` holds the weight of the edge from
    node `i` to node `j` (1 for an edge with no weight), with parallel edges combined, and only
    node pairs joined by an edge are stored. The result matches NetworkX's
    `to_scipy_sparse_array()`.

    Parameters
    ----------
    graph
        The graph to convert.
    nodelist
        The nodes (IDs or labels) for the rows and columns, in order. Edges to nodes outside it
        are left out. If `None`, every node is used, in ID order.
    weighted
        Whether entries hold edge weights (`True`) or count edges (`False`). If `None`, follows
        the graph's `weighted` setting.
    multigraph_weight
        How parallel edges combine: `"sum"` (the default), `"min"` or `"max"`.
    dtype
        The NumPy dtype of the result (float by default).
    format
        The sparse format: `"csr"` (the default), `"csc"`, `"coo"`, `"lil"`, `"dok"`, `"bsr"` or
        `"dia"`.

    Returns
    -------
    scipy.sparse.sparray
        The sparse adjacency matrix.

    See Also
    --------
    from_scipy_sparse_array : Build a graph from a SciPy sparse matrix.
    to_numpy_array : Convert a graph to a dense NumPy array.
    from_matrix_market : Read a Matrix Market file, the format `scipy.io.mmwrite()` writes.

    Examples
    --------
    A sparse matrix stores only the entries for edges. The proteins network's 56 interactions are
    112 entries, one for each direction, out of 961 cells:

    ```{python}
    import edgecase as ec

    matrix = ec.to_scipy_sparse_array(ec.proteins())

    print(matrix.shape, matrix.nnz)
    ```

    SciPy's graph routines take the matrix as it is. Every protein can reach every other, and the
    farthest pair is six interactions apart:

    ```{python}
    from scipy.sparse import csgraph

    n_components, _ = csgraph.connected_components(matrix, directed=False)
    hops = csgraph.shortest_path(matrix, directed=False, unweighted=True)

    print(n_components, hops.max())
    ```

    Only the structure and the weights come across. The rows follow the node IDs (or `nodelist=`),
    and the proteins' names and attributes are left behind.
    """
    sparse = _require("scipy.sparse")
    ids = _node_order(graph, nodelist)
    rows, cols, vals = _matrix_entries(graph, ids, weighted, multigraph_weight)
    if dtype is not None:
        vals = vals.astype(dtype)
    matrix = sparse.coo_array((vals, (rows, cols)), shape=(len(ids), len(ids)))
    return matrix.asformat(format)


def from_scipy_sparse_array(
    matrix: Any,
    directed: bool = False,
    weighted: Optional[bool] = None,
    parallel_edges: bool = False,
    node_labels: Optional[Sequence[Union[int, str]]] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from a SciPy sparse adjacency matrix.

    Each stored, nonzero entry becomes an edge from the row's node to the column's node, weighted
    by the entry (explicitly stored zeros aren't edges, and duplicate entries in COO data are
    summed first). For an undirected graph the matrix must be symmetric, and each edge is read
    once from the upper triangle (with the diagonal holding self-loops).

    Parameters
    ----------
    matrix
        A square SciPy sparse array or matrix, in any format.
    directed
        Whether to create a directed graph.
    weighted
        Whether the edges get the entries as weights. If `None`, they do when any edge's entry
        isn't 1.
    parallel_edges
        If `True`, each entry is a count of parallel edges (it must be a whole number).
    node_labels
        Labels for the nodes, in row order. If `None`, the nodes are labeled `"0"`, `"1"`, ...
    graph_name
        Name for the graph.

    Returns
    -------
    Graph
        A graph with one node per row, built as a single step.

    See Also
    --------
    to_scipy_sparse_array : Convert a graph to a SciPy sparse matrix.
    from_numpy_array : Build a graph from a dense NumPy array.
    from_matrix_market : Read a Matrix Market file of a sparse matrix.

    Examples
    --------
    COO data is a list of (row, column, value) triples, as it often comes from a log. Repeated
    pairs are summed, so two calls from 0 to 1 make one edge of weight 2:

    ```{python}
    import scipy.sparse as sp

    import edgecase as ec

    rows, cols = [0, 0, 1, 2], [1, 1, 2, 0]
    calls = sp.coo_array(([1, 1, 1, 1], (rows, cols)), shape=(3, 3))
    graph = ec.from_scipy_sparse_array(calls, directed=True)

    print(graph.get_edges_str_repr(use_labels=True))
    graph.get_edge_df()["weight"].to_list()
    ```

    A matrix from `to_scipy_sparse_array()` gives back the structure: the proteins network's 31
    proteins and 56 interactions. The names and attributes stay behind, so the nodes are labeled
    by row, unless `node_labels=` gives them back:

    ```{python}
    proteins = ec.proteins()
    matrix = ec.to_scipy_sparse_array(proteins)
    names = proteins.get_node_df()["label"].to_list()

    copy = ec.from_scipy_sparse_array(matrix, node_labels=names)

    print(copy.count_nodes(), copy.count_edges())
    copy.get_node_df()["label"].head(3).to_list()
    ```
    """
    np = _require("numpy")
    sparse = _require("scipy.sparse")
    if not sparse.issparse(matrix):
        raise TypeError(f"Expected a SciPy sparse array or matrix, not {type(matrix).__name__}")
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"The matrix must be square, not of shape {matrix.shape}")
    if not np.issubdtype(matrix.dtype, np.number) or np.iscomplexobj(matrix.data[:0]):
        raise TypeError(f"The matrix must hold real numbers, not {matrix.dtype}")
    coo = sparse.coo_array(matrix, dtype=float)
    coo.sum_duplicates()
    coo.eliminate_zeros()
    rows, cols, vals = coo.row.astype(np.int64), coo.col.astype(np.int64), coo.data
    if len(vals) and not np.all(np.isfinite(vals)):
        raise ValueError("The matrix has non-finite entries")
    if not directed:
        csr = coo.tocsr()
        if (csr != csr.T).nnz:
            raise ValueError(
                "The matrix isn't symmetric, so it can't describe an undirected graph; "
                "pass directed=True"
            )
        upper = rows <= cols
        rows, cols, vals = rows[upper], cols[upper], vals[upper]
    order = np.lexsort((cols, rows))
    return _from_entries(
        matrix.shape[0],
        rows[order],
        cols[order],
        vals[order],
        directed,
        weighted,
        parallel_edges,
        node_labels,
        graph_name,
        _code("from_scipy_sparse_array", matrix),
    )


def from_biadjacency_matrix(
    matrix: Any,
    weighted: Optional[bool] = None,
    parallel_edges: bool = False,
    row_labels: Optional[Sequence[Union[int, str]]] = None,
    column_labels: Optional[Sequence[Union[int, str]]] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a bipartite graph from a biadjacency matrix.

    A biadjacency matrix has one row per node on one side of a bipartite graph and one column
    per node on the other, and entry `[i, j]` is the weight of the edge between row node `i`
    and column node `j` (`0` for no edge). It is how two-mode data usually arrives: a
    people-by-events attendance table, a document-by-term matrix, a customer-by-product
    purchase matrix. This is the inverse of `Graph.biadjacency_matrix()` (pass it the row nodes
    as `row_nodes=` if the graph is disconnected, since it can't otherwise tell which side each
    component's nodes belong to).

    The graph is undirected, with the row nodes first and then the column nodes. Each node gets
    a `bipartite` attribute, `0` for the rows and `1` for the columns, as in NetworkX's
    `bipartite.from_biadjacency_matrix()`, which this matches.

    Parameters
    ----------
    matrix
        A 2-D array of real numbers: a list of rows, anything `numpy.asarray()` accepts, or a
        SciPy sparse array or matrix (whose explicitly stored zeros aren't edges, and whose
        duplicate entries are summed). It need not be square.
    weighted
        Whether the edges get the entries as weights. If `None`, they do when any edge's entry
        isn't 1.
    parallel_edges
        If `True`, each entry is a count of parallel edges (it must be a whole number), so an
        entry of 3 gives three edges.
    row_labels
        Labels for the row nodes, in order. If `None`, they are labeled `"0"` to `"r - 1"`.
    column_labels
        Labels for the column nodes, in order. If `None`, they are labeled `"r"` to
        `"r + c - 1"`, continuing the row numbering as NetworkX does.
    graph_name
        Name for the graph.

    Returns
    -------
    Graph
        An undirected graph with `r + c` nodes, built as a single step.

    Raises
    ------
    ValueError
        If the matrix is not 2-D or has non-finite entries, a list of labels has the wrong
        length, or a label is used more than once.
    TypeError
        If the matrix does not hold real numbers.

    See Also
    --------
    Graph.biadjacency_matrix : Build the matrix back from a bipartite graph.
    from_numpy_array : Build a graph from a square adjacency matrix.
    Graph.bipartite_projection : Project a two-mode graph onto one of its sides.

    Examples
    --------
    Two-mode data often arrives as a table of rows against columns, such as who attended which
    event. Each 1 becomes an edge, and the `bipartite` attribute records each node's side:

    ```{python}
    import edgecase as ec

    attendance = [[1, 1, 0], [0, 1, 1]]
    graph = ec.from_biadjacency_matrix(
        attendance,
        row_labels=["ann", "bob"],
        column_labels=["party", "talk", "game"],
    )

    print(graph.get_edges_str_repr(use_labels=True))
    graph.get_node_df()["bipartite"].to_list()
    ```

    `Graph.biadjacency_matrix()` goes the other way, returning the matrix with the IDs of its rows
    and columns. Davis's Southern Women, 18 women and the 14 events they attended, come back with
    their 89 attendances and the women's names, given back as labels:

    ```{python}
    davis = ec.davis_southern_women()
    matrix, row_ids, column_ids = davis.biadjacency_matrix()

    copy = ec.from_biadjacency_matrix(
        matrix,
        row_labels=[davis.get_label_from_id(i) for i in row_ids],
        column_labels=[davis.get_label_from_id(i) for i in column_ids],
    )

    print(copy.count_nodes(), copy.count_edges())
    copy.get_node_df().head(3)
    ```
    """
    np = _require("numpy")
    try:
        import scipy.sparse as sparse
    except ImportError:
        sparse = None
    if sparse is not None and sparse.issparse(matrix):
        if matrix.ndim != 2:
            raise ValueError(f"The matrix must be 2-D, not of shape {matrix.shape}")
        if not np.issubdtype(matrix.dtype, np.number) or np.iscomplexobj(matrix.data[:0]):
            raise TypeError(f"The matrix must hold real numbers, not {matrix.dtype}")
        coo = sparse.coo_array(matrix, dtype=float)
        coo.sum_duplicates()
        coo.eliminate_zeros()
        rows, cols, vals = coo.row.astype(np.int64), coo.col.astype(np.int64), coo.data
        order = np.lexsort((cols, rows))
        rows, cols, vals = rows[order], cols[order], vals[order]
        n, m = matrix.shape
    else:
        dense = np.asarray(matrix)
        if dense.ndim != 2:
            raise ValueError(f"The matrix must be 2-D, not of shape {dense.shape}")
        if not (np.issubdtype(dense.dtype, np.number) or dense.dtype == bool) or np.iscomplexobj(
            dense
        ):
            raise TypeError(f"The matrix must hold real numbers, not {dense.dtype}")
        dense = dense.astype(float)
        rows, cols = np.nonzero(dense)
        vals = dense[rows, cols]
        n, m = dense.shape
    if len(vals) and not np.all(np.isfinite(vals)):
        raise ValueError("The matrix has non-finite entries")

    def labels_for(given, count, start, name):
        if given is None:
            return [str(start + i) for i in range(count)]
        out = [str(label) for label in given]
        if len(out) != count:
            raise ValueError(f"{name} has {len(out)} labels for {count} {name.split('_')[0]}s")
        return out

    labels = labels_for(row_labels, n, 0, "row_labels") + labels_for(
        column_labels, m, n, "column_labels"
    )
    if len(set(labels)) < len(labels):
        raise ValueError("row_labels and column_labels hold the same label more than once")

    if parallel_edges:
        if len(vals) and not (np.all(vals >= 0) and np.all(vals == np.floor(vals))):
            raise ValueError("With parallel_edges=True, each entry must be a whole number of edges")
        weighted = bool(weighted)
        edges = [
            (i, n + j, 1.0, {})
            for i, j, count in zip(rows.tolist(), cols.tolist(), vals.tolist())
            for _ in range(int(count))
        ]
    else:
        if weighted is None:
            weighted = bool(np.any(vals != 1))
        edges = [
            (i, n + j, value, {})
            for i, j, value in zip(rows.tolist(), cols.tolist(), vals.tolist())
        ]
    nodes = [(i, label, {"bipartite": int(i >= n)}) for i, label in enumerate(labels)]
    return _build_graph(
        nodes, edges, False, weighted, graph_name, _code("from_biadjacency_matrix", matrix)
    )


def to_pandas_adjacency(
    graph: Graph,
    nodelist: Optional[Sequence[Union[int, str]]] = None,
    weighted: Optional[bool] = None,
    nonedge: float = 0.0,
    multigraph_weight: str = "sum",
    dtype: Any = None,
) -> Any:
    """
    Convert a graph to a pandas adjacency matrix.

    The same matrix as `to_numpy_array()`, as a DataFrame whose index and columns are the node
    labels (an unlabeled node is named by its ID). The result matches NetworkX's
    `to_pandas_adjacency()`.

    Parameters
    ----------
    graph
        The graph to convert.
    nodelist
        The nodes (IDs or labels) for the rows and columns, in order. Edges to nodes outside it
        are left out. If `None`, every node is used, in ID order.
    weighted
        Whether entries hold edge weights (`True`) or count edges (`False`). If `None`, follows
        the graph's `weighted` setting.
    nonedge
        The value for node pairs with no edge between them.
    multigraph_weight
        How parallel edges combine: `"sum"` (the default), `"min"` or `"max"`.
    dtype
        The NumPy dtype of the values (float by default).

    Returns
    -------
    pandas.DataFrame
        The adjacency matrix, labeled by node.

    See Also
    --------
    from_pandas_adjacency : Build a graph from a labeled pandas adjacency matrix.
    to_numpy_array : Convert a graph to a NumPy array, without labels.
    to_pandas_edgelist : Convert a graph's edges to a pandas DataFrame, with attributes.

    Examples
    --------
    The rows and columns are labeled with the nodes, so a part of a network reads as a table.
    With `nodelist=`, four of the towns give a distance table, with 0 for towns that have no
    direct road:

    ```{python}
    import edgecase as ec

    towns = ec.towns()
    four = ["Ashby", "Bramford", "Calder", "Dunholt"]

    ec.to_pandas_adjacency(towns, nodelist=four)
    ```

    The table holds the weights, so the distances come across, but the populations don't. With
    `nonedge=float("inf")`, a pair with no direct road reads as infinitely far apart instead:

    ```{python}
    ec.to_pandas_adjacency(towns, nodelist=four, nonedge=float("inf"))
    ```
    """
    pd = _require("pandas")
    ids = _node_order(graph, nodelist)
    matrix = to_numpy_array(graph, ids, weighted, nonedge, multigraph_weight, dtype)
    names = _node_names(graph, ids)
    return pd.DataFrame(matrix, index=names, columns=names)


def from_pandas_adjacency(
    df: Any,
    directed: bool = False,
    weighted: Optional[bool] = None,
    parallel_edges: bool = False,
    nonedge: float = 0.0,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from a pandas adjacency matrix.

    The index and the columns must hold the same node names (in any order; the columns are put
    in index order). Each node is labeled with its name, in index order, and each entry that
    isn't `nonedge=` becomes an edge as in `from_numpy_array()`.

    Parameters
    ----------
    df
        A square DataFrame of real numbers.
    directed
        Whether to create a directed graph. An undirected graph needs a symmetric matrix.
    weighted
        Whether the edges get the entries as weights. If `None`, they do when any edge's entry
        isn't 1.
    parallel_edges
        If `True`, each entry is a count of parallel edges (it must be a whole number).
    nonedge
        The entry value that means "no edge".
    graph_name
        Name for the graph.

    Returns
    -------
    Graph
        A graph built as a single step.

    See Also
    --------
    to_pandas_adjacency : Convert a graph to a pandas adjacency matrix, labeled by node.
    from_numpy_array : Build a graph from an unlabeled NumPy array.
    from_pandas_edgelist : Build a graph from a pandas edge list, with attributes.

    Examples
    --------
    The index gives the node labels and their order, and the columns are matched to it by name,
    so they can come in any order:

    ```{python}
    import pandas as pd

    import edgecase as ec

    km = pd.DataFrame(
        {
            "Penstone": [50, 33, 0],
            "Harwick": [0, 26, 50],
            "Lowmoor": [26, 0, 33],
        },
        index=["Harwick", "Lowmoor", "Penstone"],
    )
    roads = ec.from_pandas_adjacency(km)

    print(roads.get_edges_str_repr(use_labels=True))
    roads.get_edge_df()["weight"].to_list()
    ```

    A table from `to_pandas_adjacency()` comes back with its labels and weights. Four of the towns
    give five roads, with their distances, and no populations:

    ```{python}
    four = ["Ashby", "Bramford", "Calder", "Dunholt"]
    table = ec.to_pandas_adjacency(ec.towns(), nodelist=four)
    copy = ec.from_pandas_adjacency(table)

    print(copy.count_nodes(), copy.count_edges(), copy.is_weighted())
    copy.get_node_df().columns
    ```
    """
    if not all(hasattr(df, name) for name in ("index", "columns", "reindex")):
        raise TypeError(f"df= must be a pandas DataFrame; got {type(df).__name__}")
    names = list(df.index)
    if len(set(names)) < len(names) or set(names) != set(df.columns) or df.shape[1] != len(names):
        raise ValueError("The index and the columns must hold the same node names, once each")
    return _from_dense(
        df.reindex(columns=names).to_numpy(),
        directed,
        weighted,
        parallel_edges,
        names,
        nonedge,
        graph_name,
        _code("from_pandas_adjacency", df),
    )


def to_pandas_edgelist(
    graph: Graph,
    source: str = "source",
    target: str = "target",
) -> Any:
    """
    Convert a graph to a pandas edge list.

    One row per edge, in edge ID order: the endpoints' labels (an unlabeled node is named by its
    ID) in the `source=` and `target=` columns, a `weight` column when any edge has a weight, and
    one column per edge attribute (missing values are `None`/`NaN`). Parallel edges are separate
    rows. `from_pandas_edgelist()` and NetworkX's `from_pandas_edgelist()` read it back.

    Parameters
    ----------
    graph
        The graph to convert.
    source
        The name of the source column.
    target
        The name of the target column.

    Returns
    -------
    pandas.DataFrame
        The edge list.

    See Also
    --------
    from_pandas_edgelist : Build a graph from a pandas or Polars edge list.
    to_pandas_adjacency : Convert a graph to a pandas adjacency matrix.
    Graph.get_edge_df : Get the edges as a Polars DataFrame, by node ID.

    Examples
    --------
    Each payment is a row, with the payer and payee by name and the amount and date as columns:

    ```{python}
    import edgecase as ec

    payments = ec.payments()
    df = ec.to_pandas_edgelist(payments)

    df.head(4)
    ```

    The table is ready for pandas. Summing each payer's payments puts Cruz ahead of Acme, the
    employer that pays the wages, since Cruz is in a ring of large payments and starts a chain:

    ```{python}
    df.groupby("source")["amount"].sum().nlargest(3)
    ```

    The edge list holds the edges only, so the payers' and payees' `kind` (person or
    business) stays behind, and a node with no payments would have no row.
    """
    pd = _require("pandas")
    if source == target:
        raise ValueError("source and target must be different column names")
    node_rows = [(nid, graph.get_label_from_id(nid), {}) for nid in graph.get_node_ids(limit=None)]
    keys = _node_keys(node_rows)
    edge_rows = _edges_of(graph)
    columns: dict[str, list] = {source: [], target: []}
    has_weight = any(weight is not None for _, _, weight, _ in edge_rows)
    if has_weight:
        columns["weight"] = []
    reserved = set(columns)
    rows = []
    for s, t, weight, attrs in edge_rows:
        row = {source: keys[s], target: keys[t]}
        if has_weight:
            row["weight"] = weight
        for name, value in attrs.items():
            if name not in reserved:
                row[name] = value
                columns.setdefault(name, [])
        rows.append(row)
    for row in rows:
        for name, values in columns.items():
            values.append(row.get(name))
    return pd.DataFrame(columns)


def _missing(value: Any) -> bool:
    """Whether a DataFrame cell is missing: `None`, `NaN` or pandas' `NA`/`NaT`."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return True
    return type(value).__name__ in ("NAType", "NaTType")


def from_pandas_edgelist(
    df: Any,
    source: str = "source",
    target: str = "target",
    edge_attr: Union[bool, str, Sequence[str], None] = None,
    directed: bool = False,
    weighted: Optional[bool] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from a pandas (or Polars) edge list.

    Each row becomes an edge from the node in the `source=` column to the node in the `target=`
    column; the nodes are created as they first appear and labeled with their values (as
    strings). A numeric `weight` value among the attribute columns sets the edge's weight, and
    missing values (`None`, `NaN`, `NA`) leave that attribute unset.

    Parameters
    ----------
    df
        The edge list, as a pandas or Polars DataFrame.
    source
        The name of the source column.
    target
        The name of the target column.
    edge_attr
        Which other columns become edge attributes: `None` (the default) for none, `True` for
        all of them, or a column name or a list of column names. This follows NetworkX's
        `from_pandas_edgelist()`.
    directed
        Whether to create a directed graph.
    weighted
        Whether the graph has weights. If `None`, it does when any edge gets a weight.
    graph_name
        Name for the graph.

    Returns
    -------
    Graph
        A graph built as a single step.

    See Also
    --------
    to_pandas_edgelist : Convert a graph's edges to a pandas DataFrame.
    from_csv : Read node and edge tables from CSV, with node attributes.
    from_pandas_adjacency : Build a graph from a labeled pandas adjacency matrix.

    Examples
    --------
    Columns other than the endpoints are left out unless `edge_attr=` names them, and a numeric
    `weight` among them sets the edge weights:

    ```{python}
    import pandas as pd

    import edgecase as ec

    df = pd.DataFrame({
        "source": ["Ana", "Ben", "Ana"],
        "target": ["Ben", "Cruz", "Cruz"],
        "weight": [20.0, 35.0, 12.5],
        "memo": ["lunch", "tickets", None],
    })
    graph = ec.from_pandas_edgelist(df, edge_attr=True, directed=True)

    graph.get_edge_df(labels=True)
    ```

    The missing memo leaves that edge without one. A table from `to_pandas_edgelist()` comes back
    with every edge and its attributes, but nothing about the nodes: the payments network's 35
    payments, among its 18 payers and payees, without their `kind`:

    ```{python}
    df = ec.to_pandas_edgelist(ec.payments())
    payments = ec.from_pandas_edgelist(df, edge_attr=True, directed=True)

    print(payments.count_nodes(), payments.count_edges())
    print(payments.get_node_df().columns)
    payments.get_edge_df().columns
    ```
    """
    if not hasattr(df, "columns"):
        raise TypeError(f"df= must be a pandas or Polars DataFrame; got {type(df).__name__}")
    if edge_attr is True:
        attr_cols = [c for c in df.columns if c not in (source, target)]
    elif edge_attr is None or edge_attr is False:
        attr_cols = []
    elif isinstance(edge_attr, (str, int)):
        attr_cols = [edge_attr]
    else:
        attr_cols = list(edge_attr)
    absent = [c for c in (source, target, *attr_cols) if c not in df.columns]
    if absent:
        raise ValueError(f"The DataFrame has no column {absent[0]!r}")

    columns = [df[c].to_list() for c in (source, target, *attr_cols)]
    names = [str(c) for c in attr_cols]
    nodes: list = []
    seen: set = set()
    edges = []
    for row in zip(*columns):
        src, tgt = row[0], row[1]
        for key in (src, tgt):
            if _missing(key):
                raise ValueError("The source and target columns can't have missing values")
            if key not in seen:
                seen.add(key)
                nodes.append((key, None, {}))
        attrs = {name: value for name, value in zip(names, row[2:]) if not _missing(value)}
        weight = float(attrs.pop("weight")) if _is_number(attrs.get("weight")) else None
        edges.append((src, tgt, weight, attrs))
    if weighted is None:
        weighted = any(weight is not None for _, _, weight, _ in edges)
    return _build_graph(
        nodes, edges, directed, weighted, graph_name, _code("from_pandas_edgelist", df)
    )


# =============================================================================
# Adjacency lists
# =============================================================================


def _text_lines(source: Union[str, bytes, Path, Sequence[str]]) -> list[str]:
    """
    The lines of a text format. A `Path`, or a nonempty string with no newline, is a file to
    read; a string with a newline (or `""`, or bytes) is the text itself; a list holds the lines.
    """
    if isinstance(source, Path) or (isinstance(source, str) and source and "\n" not in source):
        with open(Path(source), encoding="utf-8") as f:
            return f.read().splitlines()
    if isinstance(source, bytes):
        return source.decode("utf-8").splitlines()
    if isinstance(source, str):
        return source.splitlines()
    return [line.rstrip("\n") for line in source]


def _split(line: str, delimiter: Optional[str], maxsplit: int = -1) -> list[str]:
    """Split a line on `delimiter` (any whitespace if `None`), dropping empty fields."""
    if delimiter is None:
        return line.split(None, maxsplit)
    return [part.strip() for part in line.split(delimiter, maxsplit) if part.strip()]


def _uncomment(line: str, comments: Optional[str]) -> str:
    if comments:
        p = line.find(comments)
        if p >= 0:
            return line[:p]
    return line


def _token_names(graph: Graph, delimiter: str, fmt: str) -> dict[int, str]:
    """Node ID -> name for a format that separates names with `delimiter`, checking each name."""
    keys = _node_keys(
        [(nid, graph.get_label_from_id(nid), {}) for nid in graph.get_node_ids(limit=None)]
    )
    for name in keys.values():
        bad = (
            not name
            or name != name.strip()
            or "#" in name
            or "\n" in name
            or "\r" in name
            or delimiter in name
            or (not delimiter.strip() and any(c.isspace() for c in name))
        )
        if bad:
            raise ValueError(
                f"The node label {name!r} can't be written to {fmt}: labels there can't be "
                "empty or contain the delimiter, whitespace or '#'"
            )
    return keys


def _adjacency_rows(graph: Graph, edges: list) -> dict[int, list]:
    """
    Node ID -> the edges listed on its line (in edge order), NetworkX-style: a directed edge under
    its source, an undirected edge under whichever endpoint comes first in node ID order.
    `edges` holds `(source, target, ...)` tuples; each row holds `(neighbor, *rest)`.
    """
    rows: dict[int, list] = {nid: [] for nid in sorted(graph.get_node_ids(limit=None))}
    directed = graph.is_directed()
    for source, target, *rest in edges:
        if directed or source <= target:
            rows[source].append((target, *rest))
        else:
            rows[target].append((source, *rest))
    return rows


def _write_text(lines: list[str], filepath: Union[str, Path, None]) -> str:
    text = "".join(line + "\n" for line in lines)
    if filepath is not None:
        with open(Path(filepath), "w", encoding="utf-8") as f:
            f.write(text)
    return text


def to_adjlist(
    graph: Graph,
    filepath: Union[str, Path, None] = None,
    delimiter: str = " ",
) -> str:
    """
    Encode a graph as an adjacency list.

    Each line holds a node followed by its neighbors, as in NetworkX's `write_adjlist()`: nodes
    are listed in ID order by label (an unlabeled node is named by its ID), a directed edge is
    listed under its source, and an undirected edge once, under whichever endpoint comes first.
    Parallel edges repeat the neighbor. The format holds structure only: weights and attributes
    aren't written.

    Parameters
    ----------
    graph
        The graph to encode. Its labels can't be empty or contain the delimiter, whitespace or
        `#` (the comment marker).
    filepath
        If given, the adjacency list is also written to this file.
    delimiter
        The separator between names on a line.

    Returns
    -------
    str
        The adjacency list, one line per node.

    See Also
    --------
    from_adjlist : Read an adjacency list from a file or text.
    to_multiline_adjlist : Write an adjacency list that keeps weights and edge attributes.
    to_dict_of_lists : The same neighbor lists as a Python dict.

    Examples
    --------
    In the `courses()` network an edge runs from a course to one that needs it, so each line holds
    a course followed by the courses it opens up. Courses that open nothing stand alone:

    ```{python}
    import edgecase as ec

    courses = ec.courses()
    text = ec.to_adjlist(courses)

    print(text)
    ```

    Only the structure is kept. Read back as a directed graph, it's the same network, but the
    course titles, departments and credits are gone:

    ```{python}
    copy = ec.from_adjlist(text, directed=True)

    print(copy.count_nodes(), copy.count_edges(), copy.is_isomorphic(courses))
    copy.get_node_df().columns
    ```

    Names are split on whitespace, so labels with spaces can't be written, as in the `metro()`
    network:

    ```{python}
    import textwrap

    try:
        ec.to_adjlist(ec.metro())
    except ValueError as error:
        print(textwrap.fill(str(error), 72))
    ```
    """
    if not delimiter:
        raise ValueError("delimiter can't be empty")
    keys = _token_names(graph, delimiter, "an adjacency list")
    rows = _adjacency_rows(graph, [(s, t) for _, s, t in sorted(graph._graph.edges())])
    lines = [
        delimiter.join([keys[nid]] + [keys[nbr] for (nbr,) in nbrs]) for nid, nbrs in rows.items()
    ]
    return _write_text(lines, filepath)


def from_adjlist(
    source: Union[str, bytes, Path, Sequence[str]],
    directed: bool = False,
    delimiter: Optional[str] = None,
    comments: Optional[str] = "#",
    parallel_edges: bool = False,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from an adjacency list.

    Each line holds a node followed by its neighbors, as written by `to_adjlist()` or NetworkX's
    `write_adjlist()`. Every name becomes a node, labeled with the name: first the nodes that start
    a line, in line order, then any that appear only as neighbors. Each neighbor gives an edge
    from the line's node.

    Parameters
    ----------
    source
        A path to the file, the text itself (a string with at least one newline, or `""` for
        no lines), or a list of lines.
    directed
        Whether to create a directed graph.
    delimiter
        The separator between names on a line. If `None` (the default), any run of whitespace.
    comments
        The marker that starts a comment (the rest of the line is ignored), or `None` for none.
    parallel_edges
        If `False` (the default), a node pair listed more than once (in either order, for an
        undirected graph) gives one edge, as NetworkX's `read_adjlist()` does. If `True`, every
        listing gives an edge, as `read_adjlist(create_using=nx.MultiGraph)` does.
    graph_name
        Name for the graph.

    Returns
    -------
    Graph
        A graph built as a single step.

    See Also
    --------
    to_adjlist : Encode a graph as an adjacency list.
    from_multiline_adjlist : Read an adjacency list that holds weights and edge attributes.
    from_dict_of_lists : Create a graph from neighbor lists in a Python dict.

    Examples
    --------
    In this survey each student listed their friends. Read as an undirected graph, Ada and Ben,
    who listed each other, are joined by one edge:

    ```{python}
    import edgecase as ec

    text = '''\\
    # who each student named as a friend
    Ada Ben Cleo
    Ben Ada
    Cleo Dev
    Dev
    '''
    friends = ec.from_adjlist(text)

    friends.get_edges_str_repr(use_labels=True)
    ```

    As a directed graph, each listing is an edge, so the friendships that go both ways show up:

    ```{python}
    named = ec.from_adjlist(text, directed=True)

    named.get_edges_str_repr(use_labels=True)
    ```

    A file from `to_adjlist()` comes back with its structure only. The `courses()` network keeps
    its 17 courses and 19 prerequisites, but not their titles:

    ```{python}
    courses = ec.courses()
    copy = ec.from_adjlist(ec.to_adjlist(courses), directed=True)

    print(copy.count_nodes(), copy.count_edges(), copy.is_isomorphic(courses))
    copy.get_node_df().columns
    ```
    """
    nodes: list = []
    seen_nodes: set = set()
    edges = []
    seen_pairs: set = set()
    for line in _text_lines(source):
        names = _split(_uncomment(line, comments), delimiter)
        if not names:
            continue
        u = names[0]
        if u not in seen_nodes:
            seen_nodes.add(u)
            nodes.append((u, u, {}))
        for v in names[1:]:
            if not parallel_edges:
                pair = (u, v) if directed or u <= v else (v, u)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
            edges.append((u, v, None, {}))
    return _build_graph(nodes, edges, directed, False, graph_name, _code("from_adjlist", source))


def _literal_ok(value: Any) -> bool:
    """Whether `repr(value)` reads back with `ast.literal_eval()`."""
    if value is None or isinstance(value, (bool, int, str)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, (list, tuple)):
        return all(_literal_ok(v) for v in value)
    if isinstance(value, dict):
        return all(_literal_ok(k) and _literal_ok(v) for k, v in value.items())
    return False


def to_multiline_adjlist(
    graph: Graph,
    filepath: Union[str, Path, None] = None,
    delimiter: str = " ",
) -> str:
    """
    Encode a graph as a multiline adjacency list.

    The layout of NetworkX's `write_multiline_adjlist()`: for each node (in ID order), a line with
    its name and neighbor count, then one line per neighbor with the neighbor's name and the
    edge's data as a Python dict (its `weight`, if set, and its attributes). Edges are listed as
    in `to_adjlist()`, so each undirected edge appears once. Unlike `to_adjlist()`, weights and
    edge attributes are kept; node attributes aren't.

    Parameters
    ----------
    graph
        The graph to encode. Its labels can't be empty or contain the delimiter, whitespace or
        `#`, and its edge attributes must be plain values (numbers, strings, booleans, `None`,
        and lists, tuples and dicts of them).
    filepath
        If given, the adjacency list is also written to this file.
    delimiter
        The separator between a name and what follows it.

    Returns
    -------
    str
        The multiline adjacency list.

    See Also
    --------
    from_multiline_adjlist : Read a multiline adjacency list from a file or text.
    to_adjlist : Write an adjacency list with structure only.
    to_dict_of_dicts : The same neighbors and edge data as a Python dict.

    Examples
    --------
    The `teams()` network joins people to the projects they work on, weighted by hours a week.
    Each person's line gives their number of projects, and each project line after it carries the
    edge's data:

    ```{python}
    import edgecase as ec

    teams = ec.teams()
    text = ec.to_multiline_adjlist(teams)

    print("\\n".join(text.splitlines()[:8]))
    ```

    Read back, the weights and the `hours` attribute are there, so the hours each project gets add
    up as before:

    ```{python}
    import polars as pl

    copy = ec.from_multiline_adjlist(text)
    edges = copy.get_edge_df(labels=True)

    print(copy.count_nodes(), copy.count_edges(), copy.is_weighted())
    edges.group_by("target").agg(pl.col("hours").sum()).sort("target")
    ```

    Node attributes aren't written, so the people's roles are gone:

    ```{python}
    teams.get_node("Priya").attributes, copy.get_node("Priya").attributes
    ```
    """
    if not delimiter:
        raise ValueError("delimiter can't be empty")
    keys = _token_names(graph, delimiter, "a multiline adjacency list")
    edge_rows = [(s, t, (w, attrs)) for s, t, w, attrs in _edges_of(graph)]
    lines = []
    for nid, nbrs in _adjacency_rows(graph, edge_rows).items():
        lines.append(f"{keys[nid]}{delimiter}{len(nbrs)}")
        for nbr, (weight, attrs) in nbrs:
            data = {} if weight is None else {"weight": weight}
            data.update((k, v) for k, v in attrs.items() if k not in data)
            if not _literal_ok(data):
                raise ValueError(
                    f"The edge data {data!r} can't be written to a multiline adjacency list, "
                    "which holds plain values only (finite numbers, strings, booleans, None, and "
                    "lists and dicts of them)"
                )
            lines.append(f"{keys[nbr]}{delimiter}{data!r}")
    return _write_text(lines, filepath)


def _edge_data(text: str, comments: Optional[str], line_no: int) -> Any:
    """The edge data after a neighbor's name: a Python literal, possibly with a comment after it."""
    cuts = [len(text)]
    if comments:
        cuts += [m.start() for m in re.finditer(re.escape(comments), text)]
    for cut in sorted(set(cuts), reverse=True):
        candidate = text[:cut].strip()
        if not candidate:
            return {}
        try:
            return ast.literal_eval(candidate)
        except (ValueError, SyntaxError, TypeError):
            continue
    raise ValueError(f"Line {line_no}: can't read the edge data {text.strip()!r}")


def from_multiline_adjlist(
    source: Union[str, bytes, Path, Sequence[str]],
    directed: bool = False,
    delimiter: Optional[str] = None,
    comments: Optional[str] = "#",
    parallel_edges: bool = False,
    weighted: Optional[bool] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from a multiline adjacency list.

    Reads the layout of `to_multiline_adjlist()` and NetworkX's `write_multiline_adjlist()`: a
    line with a node's name and neighbor count, then that many lines, each with a neighbor's name
    and (optionally) the edge's data as a Python dict. A numeric `weight` in the data sets the
    edge's weight and the other entries become edge attributes; data that's a bare number is
    taken as the weight. Nodes are created in the order of their count lines, then any that
    appear only as neighbors. Unlike NetworkX's reader, string values containing spaces or `#`
    are kept intact.

    Parameters
    ----------
    source
        A path to the file, the text itself (a string with at least one newline, or `""` for
        no lines), or a list of lines.
    directed
        Whether to create a directed graph.
    delimiter
        The separator after a name. If `None` (the default), any run of whitespace.
    comments
        The marker that starts a comment, or `None` for none.
    parallel_edges
        If `False` (the default), a node pair listed more than once (in either order, for an
        undirected graph) gives one edge, keeping the first listing's data. If `True`, every
        listing gives an edge.
    weighted
        Whether the graph has weights. If `None`, it does when any edge has a numeric `weight`.
    graph_name
        Name for the graph.

    Returns
    -------
    Graph
        A graph built as a single step.

    See Also
    --------
    to_multiline_adjlist : Encode a graph as a multiline adjacency list.
    from_adjlist : Read an adjacency list with structure only.
    from_dict_of_dicts : Create a graph from neighbors and edge data in a Python dict.

    Examples
    --------
    Each airport's line gives its number of routes, followed by one line per route. Edge data can
    be a dict, or a bare number taken as the weight, and a string with a space stays whole:

    ```{python}
    import edgecase as ec

    text = '''\\
    LHR 2
    JFK {'weight': 5570, 'carrier': 'British Airways'}
    CDG 344
    JFK 1
    SFO {'weight': 4152, 'carrier': 'United'}
    '''
    routes = ec.from_multiline_adjlist(text)

    routes.get_edge_df(labels=True)
    ```

    A file from `to_multiline_adjlist()` keeps the weights and edge attributes. The `teams()`
    network comes back with the hours each person works on each project, but not their roles:

    ```{python}
    teams = ec.teams()
    copy = ec.from_multiline_adjlist(ec.to_multiline_adjlist(teams))

    print(copy.count_nodes(), copy.count_edges(), copy.is_weighted())
    copy.get_edge_df(labels=True).head(3)
    ```
    """
    lines = _text_lines(source)
    nodes: list = []
    seen_nodes: set = set()
    edges = []
    seen_pairs: set = set()
    position = 0

    def next_line() -> tuple[int, str]:
        nonlocal position
        while position < len(lines):
            position += 1
            line = lines[position - 1].strip()
            if line and not (comments and line.startswith(comments)):
                return position, line
        return position, ""

    while True:
        line_no, line = next_line()
        if not line:
            break
        parts = _split(_uncomment(line, comments), delimiter)
        if not parts:
            continue
        if len(parts) != 2 or not parts[1].isdigit():
            raise ValueError(f"Line {line_no}: expected a node name and its neighbor count")
        u, count = parts[0], int(parts[1])
        if u not in seen_nodes:
            seen_nodes.add(u)
            nodes.append((u, u, {}))
        for _ in range(count):
            line_no, line = next_line()
            if not line:
                raise ValueError(f"The file ends before all of node {u!r}'s neighbors are listed")
            if delimiter is None:
                fields = line.split(None, 1)
                name, rest = fields[0], fields[1] if len(fields) > 1 else ""
            else:
                name, _, rest = line.partition(delimiter)
            name = name.strip()
            if comments and comments in name:
                name, rest = name[: name.find(comments)].strip(), ""
            if not name:
                raise ValueError(f"Line {line_no}: expected a neighbor's name")
            data = _edge_data(rest, comments, line_no)
            weight = None
            if _is_number(data):
                data, weight = {}, float(data)
            elif not isinstance(data, dict):
                raise ValueError(f"Line {line_no}: the edge data must be a dict, not {data!r}")
            else:
                data = dict(data)
                if _is_number(data.get("weight")):
                    weight = float(data.pop("weight"))
            if not parallel_edges:
                pair = (u, name) if directed or u <= name else (name, u)
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
            edges.append((u, name, weight, {str(k): v for k, v in data.items()}))

    if weighted is None:
        weighted = any(weight is not None for _, _, weight, _ in edges)
    return _build_graph(
        nodes, edges, directed, weighted, graph_name, _code("from_multiline_adjlist", source)
    )


# =============================================================================
# JSON adjacency and tree data
# =============================================================================


def to_adjacency_data(
    graph: Graph,
    filepath: Union[str, Path, None] = None,
) -> dict:
    """
    Convert a graph to adjacency JSON data.

    The layout of NetworkX's `adjacency_data()`: `directed`, `multigraph` (true when the graph has
    parallel edges), `graph` (a list of `[key, value]` pairs, holding the graph's `name`), `nodes`
    (each node's label as `id`, plus its attributes) and `adjacency`, which holds, for each node in
    the same order, a list of its neighbors: each neighbor's `id` with the edge's `weight` and
    attributes, and in a multigraph the edge's `key` (its index among the parallel edges). An
    undirected edge is listed under both of its endpoints, a self-loop once.

    Parameters
    ----------
    graph
        The graph to convert.
    filepath
        If given, the data is also written to this file as JSON.

    Returns
    -------
    dict
        The adjacency data.

    See Also
    --------
    from_adjacency_data : Create a graph from adjacency JSON data.
    to_node_link : Convert a graph to node-link JSON data, with one list of edges.
    to_dict_of_dicts : Neighbors and edge data as a Python dict, without node attributes.

    Examples
    --------
    Adjacency data lists the nodes with their attributes, and for each node, in the same order, its
    neighbors with the data of the edges to them. In the `friends()` network, Ada's entries are:

    ```{python}
    import edgecase as ec

    data = ec.to_adjacency_data(ec.friends())

    print(list(data))
    print(data["nodes"][0])
    data["adjacency"][0]
    ```

    It's the layout of NetworkX's `adjacency_data()`, so NetworkX reads it as it is, with the
    graph's name, the clubs and the years:

    ```{python}
    import networkx as nx

    nx_graph = nx.adjacency_graph(data)

    print(nx_graph)
    nx_graph["Ada"]["Ben"]
    ```

    Each undirected edge is listed under both of its endpoints, so the 43 friendships take 86
    neighbor entries:

    ```{python}
    sum(len(neighbors) for neighbors in data["adjacency"])
    ```
    """
    node_rows = _nodes_of(graph)
    edge_rows = _edges_of(graph)
    keys = _node_keys(node_rows)
    directed = graph.is_directed()
    multigraph = _has_parallel_edges(edge_rows, directed)

    # Each node's neighbors in order of first appearance, with each neighbor's edges grouped
    neighbors: dict[int, dict[int, list[dict]]] = {nid: {} for nid, _, _ in node_rows}
    edge_keys: dict[tuple[int, int], int] = {}
    for source, target, weight, attrs in edge_rows:
        pair = (source, target) if directed else (min(source, target), max(source, target))
        key = edge_keys.get(pair, 0)
        edge_keys[pair] = key + 1
        record: dict = {}
        if weight is not None:
            record["weight"] = weight
        record.update((k, v) for k, v in attrs.items() if k not in ("id", "key", *record))
        if multigraph:
            record["key"] = key
        neighbors[source].setdefault(target, []).append(record)
        if not directed and source != target:
            neighbors[target].setdefault(source, []).append(record)

    data = {
        "directed": directed,
        "multigraph": multigraph,
        "graph": [["name", graph.get_graph_name()]] if graph.get_graph_name() else [],
        "nodes": [
            {"id": keys[nid], **{k: v for k, v in attrs.items() if k != "id"}}
            for nid, _, attrs in node_rows
        ],
        "adjacency": [
            [
                {"id": keys[nbr], **record}
                for nbr, records in neighbors[nid].items()
                for record in records
            ]
            for nid, _, _ in node_rows
        ],
    }
    if filepath is not None:
        _write_json(data, filepath)
    return data


def from_adjacency_data(
    source: Union[dict, str, bytes, Path],
    directed: Optional[bool] = None,
    weighted: Optional[bool] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from adjacency JSON data.

    Reads the layout of `to_adjacency_data()` and NetworkX's `adjacency_data()`. Each node's `id`
    becomes its label and its other fields become attributes. Each neighbor entry gives an edge:
    its numeric `weight` sets the edge's weight, its `key` is dropped and its other fields become
    edge attributes. In undirected data, where each edge is listed under both endpoints, a node
    pair gets as many edges as the longer of its two listings.

    Parameters
    ----------
    source
        The data: a dict, a JSON string, or a path to a JSON file.
    directed
        Whether to create a directed graph. If `None`, read from the `directed` field.
    weighted
        Whether the graph has weights. If `None`, detected from numeric `weight` fields.
    graph_name
        Name for the graph. If `None`, uses the `name` in the `graph` field.

    Returns
    -------
    Graph
        A graph built as a single step.

    See Also
    --------
    to_adjacency_data : Convert a graph to adjacency JSON data.
    from_node_link : Create a graph from node-link JSON data.
    from_dict_of_dicts : Create a graph from neighbors and edge data in a Python dict.

    Examples
    --------
    NetworkX's `adjacency_data()` writes this layout. Its copy of the Les Misérables network has a
    weight on each edge, the number of chapters two characters appear in together, and the graph
    is weighted:

    ```{python}
    import edgecase as ec
    import networkx as nx

    data = nx.adjacency_data(nx.les_miserables_graph())
    graph = ec.from_adjacency_data(data)

    print(graph.count_nodes(), graph.count_edges(), graph.is_weighted())
    graph.get_edge_df(labels=True).sort("weight", descending=True).head(3)
    ```

    Data from `to_adjacency_data()`, here through a JSON file, keeps the node and edge attributes
    and the graph's name. The `friends()` network comes back whole:

    ```{python}
    import tempfile
    from pathlib import Path

    path = Path(tempfile.mkdtemp()) / "friends.json"
    ec.to_adjacency_data(ec.friends(), filepath=path)
    copy = ec.from_adjacency_data(path)

    print(copy.get_graph_name(), copy.count_nodes(), copy.count_edges())
    print(copy.get_node("Ada").attributes)
    copy.get_edge_df()["since"].head(3).to_list()
    ```
    """
    data = _load_json(source)
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("nodes"), list)
        or not isinstance(data.get("adjacency"), list)
    ):
        raise ValueError("Adjacency data must be an object with 'nodes' and 'adjacency' lists")
    if len(data["nodes"]) != len(data["adjacency"]):
        raise ValueError("Adjacency data needs one 'adjacency' list per node")

    if directed is None:
        directed = bool(data.get("directed", False))
    if graph_name is None:
        info = data.get("graph", {})
        if isinstance(info, list):
            info = {pair[0]: pair[1] for pair in info if isinstance(pair, list) and len(pair) == 2}
        name = info.get("name") if isinstance(info, dict) else None
        graph_name = name if isinstance(name, str) else None

    nodes = []
    for node in data["nodes"]:
        values = dict(node)
        if "id" not in values:
            raise ValueError("Every node in adjacency data needs an 'id'")
        key = _hashable(values.pop("id"))
        nodes.append((key, str(key), values))

    edges = []
    # Undirected: node pair -> {listing node: its edges}, in order of first appearance
    listings: dict[frozenset, dict[Any, list]] = {}
    for (u, _, _), entries in zip(nodes, data["adjacency"]):
        for entry in entries:
            values = dict(entry)
            if "id" not in values:
                raise ValueError("Every neighbor in adjacency data needs an 'id'")
            v = _hashable(values.pop("id"))
            values.pop("key", None)
            weight = float(values.pop("weight")) if _is_number(values.get("weight")) else None
            edge = (u, v, weight, values)
            if directed:
                edges.append(edge)
            else:
                listings.setdefault(frozenset((u, v)), {}).setdefault(u, []).append(edge)
    for sides in listings.values():
        edges.extend(max(sides.values(), key=len))

    if weighted is None:
        weighted = any(weight is not None for _, _, weight, _ in edges)
    return _build_graph(
        nodes, edges, directed, weighted, graph_name, _code("from_adjacency_data", source)
    )


def to_tree_data(
    graph: Graph,
    root: Union[int, str],
    filepath: Union[str, Path, None] = None,
    ident: str = "id",
    children: str = "children",
) -> dict:
    """
    Convert a tree to nested JSON tree data.

    The layout of NetworkX's `tree_data()` (and of D3.js hierarchies): the root node as an object
    holding its label under `ident=`, its attributes, and (unless it's a leaf) its children under
    `children=`, each child an object of the same kind. Children are listed in edge ID order.
    Edge weights and attributes aren't kept.

    Parameters
    ----------
    graph
        The tree. A directed graph must be an arborescence with every edge pointing away from
        `root=`; an undirected graph must be a tree (connected, with no cycles), and is oriented
        away from `root=`.
    root
        The root node (ID or label).
    filepath
        If given, the data is also written to this file as JSON.
    ident
        The field that holds each node's label.
    children
        The field that holds each node's children.

    Returns
    -------
    dict
        The tree data, nested from the root.

    See Also
    --------
    from_tree_data : Create a tree from nested JSON tree data.
    to_adjacency_data : Convert any graph to adjacency JSON data.
    Graph.is_tree : Check whether a graph is a tree.

    Examples
    --------
    The `org_chart()` network is a tree, with edges from each manager to their reports. Nested from
    the CEO, each person is an object with their attributes and, under `children`, the people who
    report to them:

    ```{python}
    import edgecase as ec

    org = ec.org_chart()
    tree = ec.to_tree_data(org, "Mira")

    print([child["id"] for child in tree["children"]])
    {key: value for key, value in tree.items() if key != "children"}
    ```

    A leaf has no `children` field. The HR manager has no reports:

    ```{python}
    tree["children"][3]
    ```

    Every node but the root needs exactly one parent. A second manager for one person makes the
    chart a graph that isn't a tree:

    ```{python}
    org.add_edge("Uma", "Dara")

    try:
        ec.to_tree_data(org, "Mira")
    except ValueError as error:
        print(error)
    ```
    """
    if ident == children:
        raise ValueError("ident and children must be different fields")
    root_id = graph._node_id_or_raise(root, "root")
    node_rows = _nodes_of(graph)
    keys = _node_keys(node_rows)
    edges = sorted(graph._graph.edges())
    if len(edges) != len(node_rows) - 1:
        raise ValueError(
            f"The graph isn't a tree: it has {len(node_rows)} nodes and {len(edges)} edges"
        )
    directed = graph.is_directed()
    incident: dict[int, list[tuple[int, int]]] = {nid: [] for nid, _, _ in node_rows}
    for eid, source, target in edges:
        incident[source].append((eid, target))
        if not directed:
            incident[target].append((eid, source))

    kids: dict[int, list[int]] = {root_id: []}
    parent_edge = {root_id: None}
    order = [root_id]
    for nid in order:
        for eid, nbr in incident[nid]:
            if eid == parent_edge[nid]:
                continue
            if nbr in kids:
                raise ValueError(
                    f"The graph isn't a tree rooted at {root!r}: node {keys[nbr]!r} is reached "
                    "more than once"
                )
            kids[nbr] = []
            kids[nid].append(nbr)
            parent_edge[nbr] = eid
            order.append(nbr)
    if len(order) < len(node_rows):
        raise ValueError(f"The graph isn't a tree rooted at {root!r}: not every node is reached")

    records = {}
    for nid, _, attrs in node_rows:
        clash = next((k for k in (ident, children) if k in attrs), None)
        if clash is not None:
            raise ValueError(
                f"Node {keys[nid]!r} has an attribute {clash!r}, which tree data uses for "
                "its own field; pass a different ident= or children="
            )
        records[nid] = {ident: keys[nid], **attrs}
    for nid in order:
        if kids[nid]:
            records[nid][children] = [records[kid] for kid in kids[nid]]
    data = records[root_id]
    if filepath is not None:
        _write_json(data, filepath)
    return data


def from_tree_data(
    source: Union[dict, str, bytes, Path],
    ident: str = "id",
    children: str = "children",
    directed: bool = True,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a tree from nested JSON tree data.

    Reads the layout of `to_tree_data()`, NetworkX's `tree_data()` and D3.js hierarchies: an
    object for the root node, holding its id under `ident=` and its children (objects of the
    same kind) under `children=`. Each node is labeled with its id and gets the object's other
    fields as attributes, and each child gets an edge from its parent. Nodes are added in
    depth-first order, as NetworkX's `tree_graph()` does.

    Parameters
    ----------
    source
        The data: a dict, a JSON string, or a path to a JSON file.
    ident
        The field that holds each node's id.
    children
        The field that holds each node's children.
    directed
        Whether to create a directed tree (edges from parent to child, the default) or an
        undirected one.
    graph_name
        Name for the graph.

    Returns
    -------
    Graph
        The tree, built as a single step.

    See Also
    --------
    to_tree_data : Convert a tree to nested JSON tree data.
    from_adjacency_data : Create any graph from adjacency JSON data.
    Graph.is_tree : Check whether a graph is a tree.

    Examples
    --------
    D3.js hierarchies often name each node under `name`, which `ident=` reads. Here is a small
    file tree, with a size on each file:

    ```{python}
    import edgecase as ec

    data = {
        "name": "src",
        "children": [
            {"name": "core", "children": [
                {"name": "graph.rs", "size": 7200},
                {"name": "io.rs", "size": 3100},
            ]},
            {"name": "main.rs", "size": 400},
        ],
    }
    files = ec.from_tree_data(data, ident="name")

    print(files.get_edges_str_repr(use_labels=True))
    files.get_node("io.rs").attributes
    ```

    Tree data written by `to_tree_data()` keeps the node attributes. The `org_chart()` network
    comes back from a JSON file with its 20 people, 19 reporting lines and job titles:

    ```{python}
    import tempfile
    from pathlib import Path

    org = ec.org_chart()
    path = Path(tempfile.mkdtemp()) / "org.json"
    ec.to_tree_data(org, "Mira", filepath=path)
    copy = ec.from_tree_data(path)

    print(copy.count_nodes(), copy.count_edges(), copy.is_isomorphic(org))
    copy.get_node("Jonas").attributes["title"]
    ```
    """
    if ident == children:
        raise ValueError("ident and children must be different fields")
    data = _load_json(source)
    nodes = []
    edges = []
    stack: list[tuple[Any, Any]] = [(data, None)]
    while stack:
        record, parent = stack.pop()
        if not isinstance(record, dict) or ident not in record:
            raise ValueError(f"Every node in tree data must be an object with an {ident!r} field")
        values = dict(record)
        key = _hashable(values.pop(ident))
        kids = values.pop(children, [])
        if not isinstance(kids, list):
            raise ValueError(f"The {children!r} field must be a list")
        nodes.append((key, str(key), values))
        if parent is not None:
            edges.append((parent, key, None, {}))
        stack.extend((kid, key) for kid in reversed(kids))
    return _build_graph(nodes, edges, directed, False, graph_name, _code("from_tree_data", source))


def to_dict_of_dicts(
    graph: Graph,
    nodelist: Optional[Sequence[Union[int, str]]] = None,
    edge_data: Any = None,
    multigraph: Optional[bool] = None,
) -> dict:
    """
    Convert a graph to a dict of dicts.

    The layout of NetworkX's `to_dict_of_dicts()`: `{u: {v: data}}`, with an entry for every node
    (keyed by its label, or its ID if unlabeled) mapping each neighbor to the data of the edge
    between them, a dict holding the edge's `weight` (when it has one) and attributes. A directed
    edge is listed under its source, an undirected edge under both of its endpoints, a self-loop
    once. In a multigraph each data dict is replaced by `{key: data}`, with one entry per
    parallel edge, keyed by its index among them (the layout of a NetworkX `MultiGraph`).

    Parameters
    ----------
    graph
        The graph to convert.
    nodelist
        The nodes (IDs or labels) to include, in order. Edges to nodes outside it are left out.
        If `None`, every node is used, in ID order.
    edge_data
        If given, every edge gets this value instead of its data (as in NetworkX, where
        `edge_data=1` gives a dict-of-dicts adjacency matrix).
    multigraph
        Whether to use the multigraph layout. If `None` (the default), it's used when the graph
        has parallel edges. `False` raises an error for a graph with parallel edges, which the
        plain layout can't hold.

    Returns
    -------
    dict
        The dict of dicts.

    See Also
    --------
    from_dict_of_dicts : Create a graph from a dict of dicts.
    to_dict_of_lists : Neighbor lists alone, without the edge data.
    to_adjacency_data : Adjacency JSON data, which also keeps node attributes.

    Examples
    --------
    In the `currency()` network each edge is an exchange rate. As a dict of dicts, the data for the
    edge from one currency to another is two lookups away:

    ```{python}
    import edgecase as ec

    rates = ec.to_dict_of_dicts(ec.currency())

    rates["USD"]["EUR"]
    ```

    So following a cycle of trades is a product of lookups. Changing dollars to euros, euros to
    pounds and pounds back to dollars gains a tenth of a percent, an arbitrage:

    ```{python}
    def rate(a, b):
        return rates[a][b]["rate"]

    rate("USD", "EUR") * rate("EUR", "GBP") * rate("GBP", "USD")
    ```

    Parallel edges need one more level, keyed by each edge's index among them. The `konigsberg()`
    network has two bridges from Kneiphof to each bank, and the copy has all seven:

    ```{python}
    bridges = ec.to_dict_of_dicts(ec.konigsberg())
    copy = ec.from_dict_of_dicts(bridges, multigraph_input=True)

    print(copy.count_edges())
    bridges["Kneiphof"]["North Bank"]
    ```

    Node attributes aren't kept, so the currencies' names and the land masses' kinds are gone.
    """
    ids = _node_order(graph, nodelist)
    names = dict(zip(ids, _node_names(graph, ids)))
    directed = graph.is_directed()
    if edge_data is None:
        edges = _edges_of(graph)
    else:
        edges = [(s, t, None, {}) for _, s, t in sorted(graph._graph.edges())]
    edges = [edge for edge in edges if edge[0] in names and edge[1] in names]
    parallel = _has_parallel_edges(edges, directed)
    if multigraph is None:
        multigraph = parallel
    elif not multigraph and parallel:
        raise ValueError(
            "The graph has parallel edges, which a plain dict of dicts can't hold; "
            "pass multigraph=True"
        )

    out: dict = {names[nid]: {} for nid in ids}
    for source, target, weight, attrs in edges:
        if edge_data is None:
            data: Any = {"weight": weight} if weight is not None else {}
            data.update((k, v) for k, v in attrs.items() if k != "weight")
        else:
            data = edge_data
        u, v = names[source], names[target]
        sides = [(u, v)] if directed or u == v else [(u, v), (v, u)]
        for a, b in sides:
            if multigraph:
                keyed = out[a].setdefault(b, {})
                keyed[len(keyed)] = data if edge_data is not None else dict(data)
            else:
                out[a][b] = data if edge_data is not None else dict(data)
    return out


def from_dict_of_dicts(
    d: dict,
    directed: bool = False,
    multigraph_input: bool = False,
    weighted: Optional[bool] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from a dict of dicts.

    Reads the layout of `to_dict_of_dicts()` and NetworkX's `to_dict_of_dicts()`: `{u: {v: data}}`,
    where each `data` dict describes the edge from `u` to `v`. Every key becomes a node, labeled
    with the key as text, in order (followed by any nodes that appear only as neighbors). A
    numeric `weight` in an edge's data sets its weight; the other fields become edge attributes.
    In undirected input, where each edge is usually listed under both endpoints, a node pair
    gets one edge, whose data merges both listings (as NetworkX's `from_dict_of_dicts()` does).

    Parameters
    ----------
    d
        The dict of dicts.
    directed
        Whether to create a directed graph.
    multigraph_input
        If `True`, each `data` is instead `{key: data}`, with one entry per parallel edge (the
        layout of a NetworkX `MultiGraph`), and every entry becomes an edge. For an undirected
        graph, a node pair's edges are read from whichever endpoint lists them first.
    weighted
        Whether the graph has weights. If `None`, it does when any edge has a numeric `weight`.
    graph_name
        Name for the graph.

    Returns
    -------
    Graph
        A graph built as a single step.

    See Also
    --------
    to_dict_of_dicts : Convert a graph to a dict of dicts.
    from_dict_of_lists : Create a graph from neighbor lists, without edge data.
    from_adjacency_data : Create a graph from adjacency JSON data, with node attributes.

    Examples
    --------
    In undirected data each road can be listed under both of its towns. Each pair gets one edge,
    and its data merges both listings, so the toll noted under Lowmoor alone is kept:

    ```{python}
    import edgecase as ec

    roads = {
        "Harwick": {"Lowmoor": {"weight": 26}},
        "Lowmoor": {"Harwick": {"weight": 26, "toll": True},
                    "Penstone": {"weight": 33}},
    }

    ec.from_dict_of_dicts(roads).get_edge_df(labels=True)
    ```

    The `currency()` network round trips with its exchange rates, given `directed=True`, since the
    rate from one currency to another differs from the rate back. The currencies' names, which are
    node attributes, don't:

    ```{python}
    currency = ec.currency()
    copy = ec.from_dict_of_dicts(ec.to_dict_of_dicts(currency), directed=True)

    print(copy.count_nodes(), copy.count_edges(), copy.is_weighted())
    copy.get_node("USD").attributes, currency.get_node("USD").attributes
    ```

    With parallel edges, `multigraph_input=True` reads one more level, keyed by edge:

    ```{python}
    bridges = ec.to_dict_of_dicts(ec.konigsberg())

    ec.from_dict_of_dicts(bridges, multigraph_input=True).count_edges()
    ```
    """
    if not isinstance(d, dict):
        raise TypeError(f"d must be a dict of dicts, not {type(d).__name__}")

    def check(u: Any, v: Any, data: Any, what: str) -> None:
        if not isinstance(data, dict):
            raise TypeError(f"{what} must be a dict, but the edge {u!r}-{v!r} has {data!r}")

    def edge(u: Any, v: Any, data: dict) -> tuple:
        values = dict(data)
        weight = float(values.pop("weight")) if _is_number(values.get("weight")) else None
        return (u, v, weight, values)

    edges: list = []
    merged: dict = {}  # without multigraph_input: node pair -> its index in `edges`
    seen: set = set()  # with multigraph_input, undirected: pairs already read
    for u, nbrs in d.items():
        if not isinstance(nbrs, dict):
            raise TypeError(f"The neighbors of {u!r} must be a dict, not {type(nbrs).__name__}")
        for v, data in nbrs.items():
            if multigraph_input:
                check(u, v, data, "With multigraph_input=True, each neighbor's entry")
                for value in data.values():
                    check(u, v, value, "Each parallel edge's data")
                if directed or (u, v) not in seen:
                    edges.extend(edge(u, v, value) for value in data.values())
                    seen.add((v, u))
                continue
            check(u, v, data, "Edge data")
            pair = (u, v) if directed else frozenset((u, v))
            if pair not in merged:
                merged[pair] = len(edges)
                edges.append(edge(u, v, data))
            else:
                # NetworkX updates the edge's data dict with each later listing
                s, t, weight, values = edges[merged[pair]]
                _, _, new_weight, new_values = edge(u, v, data)
                values.update(new_values)
                if new_weight is not None:
                    weight = new_weight
                edges[merged[pair]] = (s, t, weight, values)

    if weighted is None:
        weighted = any(weight is not None for _, _, weight, _ in edges)
    nodes = [(u, str(u), {}) for u in d]
    return _build_graph(
        nodes, edges, directed, weighted, graph_name, _code("from_dict_of_dicts", d)
    )


def to_dict_of_lists(
    graph: Graph,
    nodelist: Optional[Sequence[Union[int, str]]] = None,
) -> dict:
    """
    Convert a graph to a dict of lists.

    The layout of NetworkX's `to_dict_of_lists()`: `{u: [v, ...]}`, with an entry for every node
    (keyed by its label, or its ID if unlabeled) listing its neighbors (successors, in a directed
    graph) in order of first appearance. A neighbor is listed once, however many parallel edges
    join the two, and an undirected edge is listed under both of its endpoints. Weights and
    attributes aren't kept.

    Parameters
    ----------
    graph
        The graph to convert.
    nodelist
        The nodes (IDs or labels) to include, in order. Edges to nodes outside it are left out.
        If `None`, every node is used, in ID order.

    Returns
    -------
    dict
        The dict of lists.

    See Also
    --------
    from_dict_of_lists : Create a graph from a dict of lists.
    to_dict_of_dicts : Neighbors with the data of the edges to them.
    to_adjlist : The same neighbor lists as lines of text.

    Examples
    --------
    In the `friends()` network a dict of lists gives each person's friends by name:

    ```{python}
    import edgecase as ec

    friends = ec.friends()
    lists = ec.to_dict_of_lists(friends)

    lists["Ada"]
    ```

    Plain Python can then walk it. The friends of Ada's friends, other than Ada's own friends, are
    the likeliest new friendships:

    ```{python}
    reach = {other for friend in lists["Ada"] for other in lists[friend]}

    sorted(reach - set(lists["Ada"]) - {"Ada"})
    ```

    Only the structure is kept. The copy has every friendship, but not the year it began, nor
    anyone's club:

    ```{python}
    copy = ec.from_dict_of_lists(lists)

    print(copy.count_nodes(), copy.count_edges(), copy.is_isomorphic(friends))
    copy.get_edge_df().columns
    ```
    """
    ids = _node_order(graph, nodelist)
    names = dict(zip(ids, _node_names(graph, ids)))
    directed = graph.is_directed()
    neighbors: dict[int, dict[int, None]] = {nid: {} for nid in ids}
    for _, source, target in sorted(graph._graph.edges()):
        if source in names and target in names:
            neighbors[source][target] = None
            if not directed:
                neighbors[target][source] = None
    return {names[nid]: [names[nbr] for nbr in nbrs] for nid, nbrs in neighbors.items()}


def from_dict_of_lists(
    d: dict,
    directed: bool = False,
    parallel_edges: bool = False,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from a dict of lists.

    Reads the layout of `to_dict_of_lists()` and NetworkX's `to_dict_of_lists()`: `{u: [v, ...]}`,
    listing each node's neighbors. Every key becomes a node, labeled with the key as text, in
    order (followed by any nodes that appear only as neighbors), and each listed neighbor gives
    an edge from the key's node.

    Parameters
    ----------
    d
        The dict of lists (any iterable of neighbors other than a string will do).
    directed
        Whether to create a directed graph.
    parallel_edges
        If `False` (the default), a node pair listed more than once (in either order, for an
        undirected graph) gives one edge, as NetworkX's `from_dict_of_lists()` does. If `True`,
        a directed graph gets an edge for every listing, and an undirected one for every
        listing except those of edges already listed under the other endpoint (as
        `from_dict_of_lists(create_using=nx.MultiGraph)` does).
    graph_name
        Name for the graph.

    Returns
    -------
    Graph
        A graph built as a single step.

    See Also
    --------
    to_dict_of_lists : Convert a graph to a dict of lists.
    from_dict_of_dicts : Create a graph from neighbors with edge data.
    from_adjlist : Create a graph from neighbor lists in a text file.

    Examples
    --------
    A dict of lists is a common way to write down dependencies. Here each service lists the ones it
    needs, so the reverse of a topological order is an order to start them in:

    ```{python}
    import edgecase as ec

    needs = {
        "app": ["web", "db", "cache"],
        "web": ["auth"],
        "auth": ["db"],
        "cache": [],
        "db": [],
    }
    services = ec.from_dict_of_lists(needs, directed=True)

    order = services.topological_sort()

    [services.get_label_from_id(i) for i in reversed(order)]
    ```

    In undirected data each edge is usually listed under both of its nodes, and gives one edge.
    The `friends()` network's 43 friendships come back, but not the year each began:

    ```{python}
    friends = ec.friends()
    copy = ec.from_dict_of_lists(ec.to_dict_of_lists(friends))

    print(copy.count_nodes(), copy.count_edges())
    copy.get_edge_df().columns
    ```
    """
    if not isinstance(d, dict):
        raise TypeError(f"d must be a dict of lists, not {type(d).__name__}")
    edges = []
    seen_pairs: set = set()
    done: set = set()  # parallel_edges, undirected: nodes whose lists were read
    for u, nbrs in d.items():
        if isinstance(nbrs, (str, bytes, dict)) or not hasattr(nbrs, "__iter__"):
            raise TypeError(f"The neighbors of {u!r} must be a list, not {type(nbrs).__name__}")
        for v in nbrs:
            if parallel_edges:
                if not directed and v in done:
                    continue
            else:
                pair = (u, v) if directed else frozenset((u, v))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)
            edges.append((u, v, None, {}))
        done.add(u)
    nodes = [(u, str(u), {}) for u in d]
    return _build_graph(nodes, edges, directed, False, graph_name, _code("from_dict_of_lists", d))


# =============================================================================
# Cypher
# =============================================================================


def from_cypher(
    source: Union[str, Path],
    directed: bool = True,
    label_key: Optional[str] = "name",
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from Cypher `CREATE` patterns.

    Cypher is the query language of Neo4j, Memgraph and other graph databases, and its `CREATE`
    clauses are a compact way to write a graph:

    ```
    CREATE (alice:Person {name: 'Alice', age: 31})-[:KNOWS {since: 2020}]->(bob:Person),
           (bob)-[:KNOWS]->(carol:Person {name: 'Carol'})
    ```

    Each node pattern `(variable:Label {properties})` creates a node, and naming the variable again
    (`(bob)`) refers back to it; relationships (`-[:TYPE {properties}]->` or `<-[...]-`) join the
    nodes on either side, and patterns can be chained and separated by commas. The text can hold
    any number of `CREATE` clauses and `;`-separated statements, with `//` and `/* */` comments.
    Other clauses (`MATCH`, `MERGE`, `RETURN`, ...) raise an error, since they don't describe a
    graph by themselves. To run a `MATCH` query on a graph, use `Graph.match()`,
    `Graph.select_match()` or `Graph.count_matches()`.

    Cypher's names are mapped onto EdgeCase's as follows:

    - a node's label (its unique name in EdgeCase) is its `label_key` property (`name` by
      default), or else its variable; nodes with neither are labeled `n1`, `n2`, ... in order
    - the Cypher labels of a node (`:Person`) go into its `type` attribute: a string for one
      label, a list for several
    - a relationship's type (`:KNOWS`) goes into the edge's `rel` attribute
    - a numeric `weight` property becomes the edge weight (and the graph is then weighted)
    - all other properties become attributes, with their values as strings, ints, floats,
      bools or lists; `null` values are left out, as in Neo4j
    - dates and times, written with `date()`, `localdatetime()`, `datetime()`, `localtime()` or
      `time()` and ISO 8601 text or a map of the parts (`date('1990-05-01')`,
      `datetime({year: 2020, month: 1, timezone: 'Europe/Stockholm'})`), become Python `date`,
      `datetime` and `time` values, those of `datetime()` and `time()` with a time zone (UTC
      when the text gives none); durations (`duration('P1DT2H')`) become `timedelta`s, which
      have no months, so a duration with months or years is an error

    Parameters
    ----------
    source
        The Cypher text, or a `Path` to a file holding it (a string is always read as the text
        itself, since a `CREATE` clause often fits on one line).
    directed
        Whether to create a directed graph (the default, since Cypher relationships have a
        direction). With `False`, the directions are ignored, and relationships written without
        one (`-[:R]-` or `--`) are allowed.
    label_key
        The property that gives node labels, or `None` to label nodes by their variables only.
    graph_name
        Name for the graph.

    Returns
    -------
    Graph
        A graph built as a single step.

    Raises
    ------
    ValueError
        If the text isn't valid `CREATE` Cypher; the message gives the line and column. Also if
        a node has both Cypher labels and a `type` property, or a relationship has both a type
        and a `rel` property, since both would go into the same attribute, or if a date, time or
        duration can't be read or has months.

    See Also
    --------
    to_cypher : Encode a graph as a Cypher `CREATE` statement.
    Graph.match : Run a Cypher `MATCH` query on a graph.
    from_node_link : Create a graph from node-link JSON data.

    Notes
    -----
    A variable names one node throughout the text, while Neo4j forgets variables at the end of
    each `;`-separated statement. When two nodes end up with the same label (two people with the
    same name, say), every node is labeled by its variable (or `n1`, `n2`, ...) instead and the
    `label_key` values are kept in a `name` attribute, with a warning.

    Examples
    --------
    A chain of patterns creates nodes and the relationships between them, and naming a variable
    again, as with `(b)`, refers back to its node. The `name` properties become the labels:

    ```{python}
    import edgecase as ec

    graph = ec.from_cypher(
        "CREATE (a:Person {name: 'Alice'})-[:KNOWS {since: 2020}]->"
        "(b:Person {name: 'Bob'}), "
        "(b)-[:LIKES {weight: 0.5}]->(:Food {name: 'Pizza'})"
    )

    graph.get_edge_df(labels=True)
    ```

    The Cypher labels go into `type`, and the numeric `weight` made the graph weighted:

    ```{python}
    print(graph.is_weighted())
    graph.get_node("Alice").attributes
    ```

    Dates and times become Python values, which a query can compare and take apart:

    ```{python}
    people = ec.from_cypher(
        "CREATE (:Person {name: 'Ann', born: date('1990-05-01')}), "
        "(:Person {name: 'Bo', born: date('1985-12-31')})"
    )

    print(people.get_node("Ann").attributes)
    people.match(
        "MATCH (p:Person) WHERE p.born < date('1989-01-01') RETURN p.name, p.born.year"
    )
    ```

    A statement from `to_cypher()` comes back whole. The `payments()` network keeps its amounts,
    dates and the kinds of its accounts:

    ```{python}
    payments = ec.payments()
    copy = ec.from_cypher(ec.to_cypher(payments))

    print(copy.count_nodes(), copy.count_edges())
    print(copy.get_node("Acme").attributes)
    copy.get_edge_df()["rel"].unique().to_list()
    ```

    The edges had no `rel`, so they come back with the default relationship type, `RELATED_TO`.
    """
    if isinstance(source, Path):
        text = source.read_text(encoding="utf-8")
    elif isinstance(source, bytes):
        text = source.decode("utf-8")
    elif isinstance(source, str):
        text = source
    else:
        raise TypeError(f"source must be Cypher text or a Path, not {type(source).__name__}")

    # nodes: [variable or None, labels, properties, position]; edges: (s, t, type, props)
    parsed: list[list] = []
    variables: dict[str, int] = {}
    parsed_edges: list[tuple[int, int, Optional[str], dict]] = []

    def node_index(node) -> int:
        # `null` means no property, as in Neo4j
        props = {k: v.value for k, v in node.props.items() if v.value is not None}
        if node.variable is not None and node.variable in variables:
            if node.labels or props:
                raise cypher_error(text, node.pos, f"the variable `{node.variable}` is already "
                                   "declared")
            return variables[node.variable]
        parsed.append([node.variable, [group[0] for group in node.labels], props, node.pos])
        if node.variable is not None:
            variables[node.variable] = len(parsed) - 1
        return len(parsed) - 1

    for pattern in parse_create(text):
        ends = [node_index(node) for node in pattern.nodes]
        for k, rel in enumerate(pattern.rels):
            if rel.direction == "either" and directed:
                raise cypher_error(
                    text, rel.pos,
                    "a relationship needs a direction (-> or <-) in a directed graph; pass "
                    "directed=False to read relationships without one",
                )
            s, t = (ends[k + 1], ends[k]) if rel.direction == "in" else (ends[k], ends[k + 1])
            props = {key: v.value for key, v in rel.props.items() if v.value is not None}
            parsed_edges.append((s, t, rel.types[0] if rel.types else None, props))

    taken = set(variables)
    for _, _, props, _ in parsed:
        if label_key is not None and label_key in props:
            taken.add(str(props[label_key]))
    counter = 0
    nodes = []
    for variable, labels, props, pos in parsed:
        key = variable
        if key is None:
            counter += 1
            while f"n{counter}" in taken:
                counter += 1
            key = f"n{counter}"
        attrs = dict(props)
        label = None
        if label_key is not None and label_key in attrs:
            label = str(attrs.pop(label_key))
        if labels:
            if "type" in attrs:
                raise cypher_error(text, pos, "a node has both labels and a 'type' property")
            attrs["type"] = labels[0] if len(labels) == 1 else labels
        nodes.append((key, label, attrs))

    weighted = False
    edges = []
    for s, t, rel_type, props in parsed_edges:
        attrs = dict(props)
        if rel_type is not None:
            if "rel" in attrs:
                raise ValueError(
                    f"Cypher: a relationship of type {rel_type!r} also has a 'rel' property"
                )
            attrs["rel"] = rel_type
        weight = attrs.get("weight")
        if isinstance(weight, (int, float)) and not isinstance(weight, bool):
            weighted = True
            weight = float(attrs.pop("weight"))
        else:
            weight = None
        edges.append((nodes[s][0], nodes[t][0], weight, attrs))

    return _build_graph(nodes, edges, directed, weighted, graph_name, _code("from_cypher", source))


_CYPHER_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _cypher_name(name: str) -> str:
    """A name as written in Cypher: bare if it's a simple identifier, else in backticks."""
    return name if _CYPHER_NAME.fullmatch(name) else "`" + name.replace("`", "``") + "`"


def _cypher_value(value: Any, where: str) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where} is {value}, which Cypher can't write")
        return repr(value).replace("e+", "e")
    if isinstance(value, str):
        out = value.replace("\\", "\\\\").replace("'", "\\'")
        out = out.replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")
        return f"'{out}'"
    if isinstance(value, Vector):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        if any(v is None for v in value):
            raise ValueError(f"{where} is a list holding None, which Cypher can't store")
        return "[" + ", ".join(_cypher_value(v, where) for v in value) + "]"
    if cypher_temporal.kind(value) is not None:
        # a date, datetime, time or timedelta, as the Cypher function that makes it
        return cypher_temporal.literal(value)
    raise ValueError(
        f"{where} is a {type(value).__name__}, which can't be a Cypher property (properties are "
        "strings, numbers, booleans, dates, times, durations or lists of them)"
    )


def _cypher_map(props: dict, where: str) -> str:
    items = [
        f"{_cypher_name(str(k))}: {_cypher_value(v, f'{where} property {k!r}')}"
        for k, v in props.items()
        if v is not None
    ]
    return " {" + ", ".join(items) + "}" if items else ""


def to_cypher(
    graph: Graph,
    filepath: Union[str, Path, None] = None,
    label_key: str = "name",
    default_rel: str = "RELATED_TO",
) -> str:
    """
    Encode a graph as a Cypher `CREATE` statement.

    The statement creates every node, then every edge, so running it in Neo4j, Memgraph or any
    other Cypher database loads the graph. It's the reverse of `from_cypher()`, so the mapping is
    the same:

    - each node becomes `(nK:Type {name: 'label', ...})`, with variables `n1`, `n2`, ... in node
      ID order, its label in the `label_key` property, and its `type` attribute (a string or a
      list of strings) as its Cypher labels
    - each edge becomes `(nI)-[:REL {...}]->(nJ)`, with its `rel` attribute as the relationship
      type (`default_rel` if it has none) and its weight, if the graph is weighted, in a
      `weight` property
    - other attributes become properties; `None` values are left out, and a `Vector` becomes a
      list of floats (the form Neo4j's vector indexes read)
    - a Python `date` becomes `date('2015-07-21')`, a `datetime` `localdatetime(...)`, or with a
      time zone `datetime(...)` (a named zone in brackets, as in
      `'2015-07-21T21:40:00+02:00[Europe/Stockholm]'`), a `time` `localtime(...)` or `time(...)`,
      and a `timedelta` `duration('P1DT2H')`, each with ISO 8601 text, so they load as Cypher's
      dates, times and durations

    Cypher relationships always have a direction, so the edges of an undirected graph are
    written from source to target; read them back with `from_cypher(..., directed=False)`.

    Parameters
    ----------
    graph
        The graph to encode.
    filepath
        If given, the statement is also written to this file.
    label_key
        The property that holds node labels.
    default_rel
        The relationship type for edges without a `rel` attribute (Cypher needs one for every
        relationship).

    Returns
    -------
    str
        The `CREATE` statement, ending in `;` (an empty string for an empty graph).

    Raises
    ------
    ValueError
        If an attribute value can't be a Cypher property (a dict, say, or NaN), or a labeled
        node also has a `label_key` attribute. Cypher properties are strings, numbers, booleans,
        dates, times, durations and lists of them.

    See Also
    --------
    from_cypher : Create a graph from Cypher `CREATE` patterns.
    Graph.match : Run a Cypher `MATCH` query on a graph.
    to_node_link : Convert a graph to node-link JSON data, for other tools.

    Examples
    --------
    In the `payments()` network people and businesses pay each other. A node's `type` attribute
    becomes its Cypher label, so the kinds are copied there, capitalized as Neo4j's convention has
    it, and the payments get a relationship type of their own:

    ```{python}
    import edgecase as ec

    payments = ec.payments()
    kinds = payments.get_node_attrs("kind")
    payments.set_node_attrs("type", {n: k.title() for n, k in kinds.items()})

    statement = ec.to_cypher(payments, default_rel="PAID")
    lines = statement.splitlines()

    print("\\n".join(lines[:3] + ["  ..."] + lines[19:21]))
    ```

    Run in Neo4j or Memgraph, the statement loads the graph. Read back, every property is kept,
    with its type, and the relationship type is in `rel`:

    ```{python}
    copy = ec.from_cypher(statement)

    print(copy.count_nodes(), copy.count_edges(), copy.is_weighted())
    copy.get_edge_df(labels=True).head(3)
    ```

    Cypher relationships always have a direction, so an undirected graph's edges are written from
    source to target, and `directed=False` reads them back as undirected:

    ```{python}
    friends = ec.friends()
    copy = ec.from_cypher(ec.to_cypher(friends), directed=False)

    print(copy.is_directed(), copy.count_edges())
    copy.get_node("Ada").attributes
    ```

    Dates, times and durations are written with the Cypher functions that make them:

    ```{python}
    import datetime as dt

    meetings = ec.Graph().add_nodes(["Ann", "Bo"]).add_edge(
        "Ann", "Bo", day=dt.date(2026, 3, 2), length=dt.timedelta(minutes=45)
    )

    print(ec.to_cypher(meetings))
    ```
    """
    nodes = _nodes_of(graph)
    if not nodes:
        return _write_text([], filepath)
    variable = {nid: f"n{k}" for k, (nid, _, _) in enumerate(nodes, 1)}
    parts = []
    for nid, label, attrs in nodes:
        where = f"node {label if label is not None else nid!r}"
        if label is not None and label_key in attrs:
            raise ValueError(
                f"The {where} has a {label_key!r} attribute as well as a label, and both would "
                "be written to the same property; choose another label_key"
            )
        types = labels_of(attrs.get("type"))
        labels = ""
        if types is not None:
            del attrs["type"]
            labels = "".join(":" + _cypher_name(t) for t in types)
        props = ({label_key: label} if label is not None else {}) | attrs
        parts.append(f"({variable[nid]}{labels}{_cypher_map(props, where)})")
    weighted = graph.is_weighted()
    for k, (source, target, weight, attrs) in enumerate(_edges_of(graph), 1):
        rel = attrs.pop("rel", None)
        rel = default_rel if rel is None else str(rel)
        if weighted and weight is not None:
            attrs = {"weight": weight} | attrs
        props = _cypher_map(attrs, f"edge {k}")
        parts.append(f"({variable[source]})-[:{_cypher_name(rel)}{props}]->({variable[target]})")
    lines = ["CREATE"] + [f"  {p}," for p in parts[:-1]] + [f"  {parts[-1]};"]
    return _write_text(lines, filepath)


# =============================================================================
# DOT (Graphviz)
# =============================================================================


# Graphviz counts every non-ASCII character as a letter
_DOT_NAME = r"[A-Za-z_\x80-\U0010FFFF][A-Za-z_0-9\x80-\U0010FFFF]*"
_DOT_NUMERAL = r"-?(?:\.[0-9]+|[0-9]+(?:\.[0-9]*)?)"
_DOT_TOKEN = re.compile(
    rf"""
      (?P<space>\s+|//[^\n]*|/\*.*?\*/|(?<![^\n])\#[^\n]*)
    | (?P<edgeop>->|--)
    | (?P<id>{_DOT_NAME})
    | (?P<numeral>{_DOT_NUMERAL})
    | (?P<punct>[{{}}\[\];,:=+])
    """,
    re.VERBOSE | re.DOTALL,
)
_DOT_BARE = re.compile(f"{_DOT_NAME}|{_DOT_NUMERAL}")
_DOT_KEYWORDS = frozenset({"strict", "graph", "digraph", "node", "edge", "subgraph"})
_DOT_WEIGHT = re.compile(r"\s*[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\s*")


def _html_end(text: str, pos: int) -> int:
    """The end of the HTML string (`<...>`, with nested `<>`) starting at `pos`, or -1."""
    depth = 0
    for k in range(pos, len(text)):
        if text[k] == "<":
            depth += 1
        elif text[k] == ">":
            depth -= 1
            if depth == 0:
                return k + 1
    return -1


def _quoted_end(text: str, pos: int) -> int:
    """The end of the quoted string starting at `pos` (only `\\"` is an escape), or -1."""
    k = pos + 1
    while k < len(text):
        if text.startswith('\\"', k):
            k += 2
        elif text[k] == '"':
            return k + 1
        else:
            k += 1
    return -1


class _DotParser(_TokenParser):
    """A parser for DOT, Graphviz's graph language."""

    FORMAT = "DOT"

    def __init__(self, text: str):
        super().__init__(text)
        pos = 0
        while pos < len(text):
            if text[pos] in '"<':
                end = (_quoted_end if text[pos] == '"' else _html_end)(text, pos)
                if end < 0:
                    what = "a quoted" if text[pos] == '"' else "an HTML"
                    self._fail(f"{what} string that never ends", pos)
                self.tokens.append(("string" if text[pos] == '"' else "html", text[pos:end], pos))
                pos = end
                continue
            m = _DOT_TOKEN.match(text, pos)
            if m is None:
                if text.startswith("/*", pos):
                    self._fail("a comment that never ends", pos)
                self._fail(f"unexpected character {text[pos]!r}", pos)
            if m.lastgroup != "space":
                self.tokens.append((m.lastgroup, m.group(), pos))
            pos = m.end()

    def _keyword(self, word: str) -> bool:
        """Whether the next token is the keyword `word` (keywords ignore case)."""
        return (
            self.i < len(self.tokens)
            and self.tokens[self.i][0] == "id"
            and self.tokens[self.i][1].lower() == word
        )

    def _id(self, what: str) -> str:
        kind, value, _ = self._next(what)
        if kind == "id" and value.lower() not in _DOT_KEYWORDS or kind in ("numeral", "html"):
            return value
        if kind == "string":
            out = self._unquote(value)
            while self._peek() == "+":
                self.i += 1
                kind, value, _ = self._next("a quoted string after '+'")
                if kind != "string":
                    self.i -= 1
                    self._fail(f"only quoted strings can be joined with '+', found {value!r}")
                out += self._unquote(value)
            return out
        self.i -= 1
        found = f"the keyword {value!r}" if kind == "id" else repr(value)
        self._fail(f"expected {what}, found {found}")

    @staticmethod
    def _unquote(token: str) -> str:
        # As in Graphviz: \" is a quote, a backslash before a newline joins the lines, and any
        # other backslash is kept (for Graphviz's own escapes, like \n in labels)
        return re.sub(r'\\(?:"|\r?\n)', lambda m: '"' if m.group() == '\\"' else "", token[1:-1])

    def parse(self) -> list[tuple[Optional[str], bool, dict, list]]:
        graphs = []
        while self.i < len(self.tokens):
            graphs.append(self._graph())
        if not graphs:
            self._fail("the text holds no graph", 0)
        return graphs

    def _graph(self) -> tuple[Optional[str], bool, dict, list]:
        self.strict = self._keyword("strict")
        if self.strict:
            self.i += 1
        if not (self._keyword("graph") or self._keyword("digraph")):
            found = self._peek()
            what = "but the text ended" if found is None else f"found {found!r}"
            self._fail(f"expected 'graph' or 'digraph', {what}")
        self.directed = self._next("")[1].lower() == "digraph"
        name = None if self._peek() == "{" else self._id("the graph's name or '{'")
        # nodes: {id: attributes} in order of appearance; edges: [source, target, attributes]
        self.nodes: dict[str, dict] = {}
        self.edges: list[tuple[str, str, dict]] = []
        self.edge_index: dict[Any, int] = {}
        self._block({}, {})
        return name, self.directed, self.nodes, self.edges

    def _block(self, node_defaults: dict, edge_defaults: dict) -> list[str]:
        """A `{ ... }` block; returns the nodes it names. Defaults set inside stay inside."""
        self._expect("{", "'{'")
        node_defaults, edge_defaults = dict(node_defaults), dict(edge_defaults)
        members: dict[str, None] = {}
        while self._peek() != "}":
            if self._peek() is None:
                self._expect("}", "'}'")
            self._statement(node_defaults, edge_defaults, members)
            if self._peek() == ";":
                self.i += 1
        self.i += 1
        return list(members)

    def _statement(self, node_defaults: dict, edge_defaults: dict, members: dict) -> None:
        for word, defaults in (("graph", None), ("node", node_defaults), ("edge", edge_defaults)):
            if self._keyword(word):
                self.i += 1
                if self._peek() != "[":
                    self._expect("[", f"'[' after '{word}'")
                attrs = self._attr_lists()
                if defaults is not None:
                    defaults.update(attrs)
                return
        if self._keyword("subgraph") or self._peek() == "{":
            group = self._subgraph(node_defaults, edge_defaults, members)
        else:
            start = self.i
            self._id("a statement")
            if self._peek() == "=":
                # a graph attribute, which has nowhere to go in an EdgeCase graph
                self.i += 1
                self._id("a value")
                return
            self.i = start
            group = [self._node_id(node_defaults, members)]
            if not (self.i < len(self.tokens) and self.tokens[self.i][0] == "edgeop"):
                self.nodes[group[0]].update(self._attr_lists())
                return
        self._edge_chain(group, node_defaults, edge_defaults, members)

    def _subgraph(self, node_defaults: dict, edge_defaults: dict, members: dict) -> list[str]:
        if self._keyword("subgraph"):
            self.i += 1
            if self._peek() != "{":
                self._id("the subgraph's name or '{'")
        group = self._block(node_defaults, edge_defaults)
        members.update(dict.fromkeys(group))
        return group

    def _node_id(self, node_defaults: dict, members: dict) -> str:
        node = self._id("a node")
        if self._peek() == ":":
            # a port, and maybe a compass point; they only matter for drawing
            self.i += 1
            self._id("a port")
            if self._peek() == ":":
                self.i += 1
                self._id("a compass point")
        if node not in self.nodes:
            self.nodes[node] = dict(node_defaults)
        members[node] = None
        return node

    def _edge_chain(
        self, group: list[str], node_defaults: dict, edge_defaults: dict, members: dict
    ) -> None:
        groups = [group]
        want = "->" if self.directed else "--"
        while self.i < len(self.tokens) and self.tokens[self.i][0] == "edgeop":
            if self._peek() != want:
                kind = "digraph" if self.directed else "graph"
                self._fail(f"a {kind} joins nodes with {want}, not {self._peek()}")
            self.i += 1
            if self._keyword("subgraph") or self._peek() == "{":
                groups.append(self._subgraph(node_defaults, edge_defaults, members))
            else:
                groups.append([self._node_id(node_defaults, members)])
        attrs = self._attr_lists()
        for tails, heads in zip(groups, groups[1:]):
            for u in tails:
                for v in heads:
                    key = (u, v) if self.directed else frozenset((u, v))
                    if self.strict and key in self.edge_index:
                        # a strict graph merges repeated edges
                        self.edges[self.edge_index[key]][2].update(attrs)
                        continue
                    self.edge_index[key] = len(self.edges)
                    self.edges.append((u, v, edge_defaults | attrs))

    def _attr_lists(self) -> dict:
        """Any number of `[name=value, ...]` lists (a name alone means `name=true`)."""
        attrs: dict[str, str] = {}
        while self._peek() == "[":
            self.i += 1
            while self._peek() != "]":
                key = self._id("an attribute name or ']'")
                if self._peek() == "=":
                    self.i += 1
                    attrs[key] = self._id("an attribute value")
                else:
                    attrs[key] = "true"
                if self._peek() in (",", ";"):
                    self.i += 1
            self.i += 1
        return attrs


def from_dot(
    source: Union[str, bytes, Path],
    weighted: Optional[bool] = None,
    graph_name: Optional[str] = None,
) -> Union[Graph, list[Graph]]:
    """
    Create a graph from DOT, the graph language of Graphviz.

    DOT is the input format of Graphviz's `dot`, `neato` and other layout programs, and many
    tools write it (Doxygen, compilers, build systems, Terraform):

    ```
    digraph G {
        node [shape=box];
        start -> {parse check} -> done [color=gray];
        check [label="Type check"];
    }
    ```

    Everything in the language can be read: `graph` and `digraph` (and `strict`, which merges
    repeated edges), node and edge statements with attribute lists, chains (`a -> b -> c`),
    subgraphs and clusters (an edge to `{b c}` goes to both nodes), `node [...]` and
    `edge [...]` defaults (which apply to the nodes and edges made after them, within their
    subgraph), quoted strings joined with `+`, HTML strings (`<<b>bold</b>>`), ports
    (`a:out:n`, which are ignored) and `//`, `/* */` and `#` comments.

    A node's DOT ID becomes its label, and its `label` attribute (if any) stays an attribute.
    All attribute values are strings, as DOT has no other kind, except that an edge's `weight`
    becomes its weight when it's a number. HTML strings keep their outer `<` and `>`, so
    `to_dot()` writes them back as HTML. Graph attributes (`rankdir=LR`) and the grouping of
    nodes into subgraphs are read but not kept.

    Parameters
    ----------
    source
        The DOT text, or a path to a file holding it. A string with no `{` is read as a path.
    weighted
        Whether the graph has weights. If `None`, it does when some edge has a numeric `weight`
        attribute. With `False`, `weight` stays an ordinary (string) attribute.
    graph_name
        Name for the graph. If `None`, the graph's DOT ID is used (`G` above).

    Returns
    -------
    Graph or list[Graph]
        The graph, built as a single step, or a list of graphs if the text holds several.

    Raises
    ------
    ValueError
        If the text isn't valid DOT, or uses `--` in a digraph or `->` in a graph. The message
        gives the line and column.

    See Also
    --------
    to_dot : Encode a graph as DOT, the graph language of Graphviz.
    from_gml : Read GML, which keeps lists and numbers.
    from_cypher : Create a graph from Cypher `CREATE` patterns.

    Examples
    --------
    DOT's shorthand all comes through. An `edge [...]` default sets the weight of the edges after
    it, an edge to `{lint check}` goes to both nodes, and a chain makes one edge per step:

    ```{python}
    import edgecase as ec

    build = ec.from_dot('''
        digraph build {
            edge [weight=2];
            parse -> {lint check} -> done;
            check [label="Type check"];
        }
    ''')

    print(build.get_edges_str_repr(use_labels=True))
    build.get_edge_df()["weight"].to_list()
    ```

    The DOT IDs are the labels, so a `label` attribute stays an attribute. The graph's name is its
    DOT ID:

    ```{python}
    print(build.get_node("check").attributes)
    build.get_graph_name()
    ```

    Text from `to_dot()` comes back with its structure and attributes, but every value is now a
    string. The `courses()` network's credits and levels were numbers:

    ```{python}
    courses = ec.courses()
    copy = ec.from_dot(ec.to_dot(courses))

    print(copy.count_nodes(), copy.count_edges(), copy.is_isomorphic(courses))
    copy.get_node("CS201").attributes
    ```
    """
    if isinstance(source, Path) or (isinstance(source, str) and "{" not in source):
        text = Path(source).read_text(encoding="utf-8")
    elif isinstance(source, bytes):
        text = source.decode("utf-8")
    elif isinstance(source, str):
        text = source
    else:
        raise TypeError(f"source must be DOT text or a path, not {type(source).__name__}")

    graphs = []
    for name, directed, nodes, edges in _DotParser(text).parse():
        weights = [
            float(attrs["weight"])
            if isinstance(attrs.get("weight"), str) and _DOT_WEIGHT.fullmatch(attrs["weight"])
            else None
            for _, _, attrs in edges
        ]
        is_weighted = any(w is not None for w in weights) if weighted is None else weighted
        edge_list = []
        for (u, v, attrs), weight in zip(edges, weights):
            if is_weighted and weight is not None:
                attrs = {k: a for k, a in attrs.items() if k != "weight"}
            else:
                weight = None
            edge_list.append((u, v, weight, attrs))
        graphs.append(
            _build_graph(
                [(key, key, attrs) for key, attrs in nodes.items()],
                edge_list,
                directed,
                is_weighted,
                name if graph_name is None else graph_name,
                _code("from_dot", source),
            )
        )
    return graphs[0] if len(graphs) == 1 else graphs


def _dot_id(value: Any, where: str) -> str:
    """A value as a DOT ID: bare when that's allowed, else quoted (or as an HTML string)."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{where} is {value}, which DOT can't write")
        text = repr(value)
        return text if _DOT_BARE.fullmatch(text) else f'"{text}"'
    if not isinstance(value, str):
        raise ValueError(
            f"{where} is a {type(value).__name__}, but DOT values are strings or numbers"
        )
    if _DOT_BARE.fullmatch(value) and value.lower() not in _DOT_KEYWORDS:
        return value
    if value.startswith("<") and _html_end(value, 0) == len(value):
        return value
    if re.search(r"\\(?:\r?\n|$)", value):
        raise ValueError(
            f"{where} has a backslash at the end of a line, which a DOT string can't hold"
        )
    return '"' + value.replace('"', '\\"') + '"'


def _dot_attrs(attrs: dict, where: str) -> str:
    items = [
        f"{_dot_id(str(k), f'{where} attribute name {k!r}')}="
        f"{_dot_id(v, f'{where} attribute {k!r}')}"
        for k, v in attrs.items()
        if v is not None
    ]
    return " [" + ", ".join(items) + "]" if items else ""


def to_dot(graph: Graph, filepath: Union[str, Path, None] = None) -> str:
    """
    Encode a graph as DOT, the graph language of Graphviz.

    The text can be drawn with Graphviz (`dot -Tsvg graph.dot`) or read back with `from_dot()`.
    It's a `digraph` or `graph` named after the graph (if it has a name), with one statement per
    node, in node ID order, then one per edge:

    ```
    digraph G {
      a [color=red];
      b;
      a -> b [weight=2.0];
    }
    ```

    Node labels are the DOT IDs, attributes go in `[...]` lists and, in a weighted graph, the
    weight is the `weight` attribute (which Graphviz uses to keep heavy edges short). IDs and
    values are quoted only when DOT needs it; strings that look like `<...>` HTML are written as
    HTML strings, and booleans as `true` and `false`.

    Parameters
    ----------
    graph
        The graph to encode.
    filepath
        If given, the text is also written to this file.

    Returns
    -------
    str
        The DOT text.

    Raises
    ------
    ValueError
        If an attribute value isn't a string, number or boolean (DOT has no lists or dicts), is
        NaN or infinite, or is a string with a backslash at the end of a line. Also if a weighted
        graph's edge has a `weight` attribute as well as its weight.

    See Also
    --------
    from_dot : Create a graph from DOT text or a file.
    to_latex : Draw a graph with TikZ, for LaTeX documents.
    to_gml : Write a graph to GML, which keeps lists and numbers.

    Notes
    -----
    DOT values are untyped, so `from_dot()` reads every attribute back as a string (`3` comes back
    as `'3'`), except the edge weight.

    Examples
    --------
    DOT values are strings or numbers, with no lists, so the positions in the `control_flow()`
    network can't be written as they are:

    ```{python}
    import edgecase as ec

    flow = ec.control_flow()

    try:
        ec.to_dot(flow)
    except ValueError as error:
        print(error)
    ```

    Graphviz's `neato` reads a position as `"x,y!"`, the `!` pinning the node in place. With the
    positions in that form, the code in each block and the branch on each edge go along:

    ```{python}
    pos = flow.get_node_attrs("pos")
    pinned = {n: f"{x:g},{y:g}!" for n, (x, y) in pos.items()}
    flow.set_node_attrs("pos", pinned)

    lines = ec.to_dot(flow).splitlines()

    print("\\n".join(lines[:4] + ["  ..."] + lines[13:16] + ["  ..."]))
    ```

    Labels with spaces are quoted. Read back, numbers become strings, as DOT values have no type.
    In the `courses()` network the credits come back as `'4'`:

    ```{python}
    copy = ec.from_dot(ec.to_dot(ec.courses()))

    copy.get_node("CS201").attributes
    ```
    """
    directed = graph.is_directed()
    name = graph.get_graph_name()
    head = "digraph" if directed else "graph"
    if name:
        head += " " + _dot_id(name, "the graph name")
    nodes = _nodes_of(graph)
    keys = {nid: _dot_id(key, f"node {key!r}") for nid, key in _node_keys(nodes).items()}
    lines = [head + " {"]
    for nid, _, attrs in nodes:
        lines.append(f"  {keys[nid]}{_dot_attrs(attrs, f'node {keys[nid]}')};")
    op = " -> " if directed else " -- "
    weighted = graph.is_weighted()
    for k, (source, target, weight, attrs) in enumerate(_edges_of(graph), 1):
        if weighted and weight is not None:
            if "weight" in attrs:
                raise ValueError(
                    f"Edge {k} has a 'weight' attribute as well as its weight, and DOT has one "
                    "place for both"
                )
            attrs = {"weight": weight} | attrs
        lines.append(f"  {keys[source]}{op}{keys[target]}{_dot_attrs(attrs, f'edge {k}')};")
    lines.append("}")
    return _write_text(lines, filepath)


# =============================================================================
# Knowledge graphs
# =============================================================================


def _merge_types(old: Any, new: Any) -> Any:
    """The `type` of an entity found again with `new`: the labels of both, in the order they
    were found, as a string while there's one and a list once there are several. A `type` that
    isn't labels (see `labels_of()`) is replaced."""
    old_labels, new_labels = labels_of(old), labels_of(new)
    if old_labels is None or new_labels is None:
        return new
    merged = list(dict.fromkeys(old_labels + new_labels))
    return merged[0] if len(merged) == 1 else merged


def _knowledge_graph(directed: Optional[bool], graph: Optional[Graph], graph_name: Optional[str]):
    """The graph a knowledge-graph reader writes into: `graph`, or a new one."""
    if graph is None:
        return Graph(directed=True if directed is None else directed, graph_name=graph_name)
    if not isinstance(graph, Graph):
        raise TypeError(f"graph= must be a Graph to add to, or None; got {type(graph).__name__}")
    if directed is not None and directed != graph.is_directed():
        kind = "directed" if graph.is_directed() else "undirected"
        raise ValueError(f"directed={directed!r} doesn't match graph=, which is {kind}")
    if graph_name is not None:
        raise ValueError("graph_name= names a new graph, so it can't be given with graph=")
    return graph


def _entity_label(value: Any, what: str) -> str:
    """An entity's node label: its name or id as a string (which must not be empty)."""
    if value is None or (isinstance(value, str) and not value):
        raise ValueError(f"{what} has no name")
    return str(value)


def _upsert_knowledge(
    graph: Graph,
    nodes: list[tuple[str, dict]],
    edges: list[tuple[str, str, None, dict]],
    combine: Any,
    defaults: dict,
    code: str,
    key: tuple = ("rel",),
) -> Graph:
    """
    Upsert `nodes` and then `edges` (keyed by their endpoints and the attributes of `key`) into
    `graph` as one change: both are planned before anything changes, so an error leaves the
    graph as it was, and the call is recorded as a single step.

    `defaults` gives the policies of attributes such as `type` that `combine=` doesn't name in a
    dictionary (a single policy for every attribute doesn't reach them). With `key=()`, an edge
    is keyed by its endpoints alone, and merges into the lowest-ID edge between them.
    """
    base = _combine_lookup(combine)
    named = combine if isinstance(combine, Mapping) else {}

    def policy(key: str) -> Any:
        return defaults[key] if key in defaults and key not in named else base(key)

    added_nodes, merged_nodes, *_ = graph._plan_upsert_nodes(nodes, {}, policy)
    new_ends, added_edges, merged_edges, _ = graph._plan_upsert_edges(
        edges, {}, key, policy, True
    )

    # The existing nodes and edges whose values change (not every one the call names)
    def changes_anything(old: dict, changes: dict) -> bool:
        return any(key not in old or old[key] != value for key, value in changes.items())

    nodes_changed = [
        node_id
        for node_id, changes in merged_nodes.items()
        if changes_anything(graph.get_node(node_id).attributes or {}, changes)
    ]
    edges_changed = []
    for edge_id, changes in merged_edges.items():
        edge = graph.get_edge(edge_id)
        if changes_anything({**(edge.attributes or {}), "weight": edge.weight}, changes):
            edges_changed.append(edge_id)

    with graph._atomic():
        graph._apply_upsert_nodes(added_nodes, merged_nodes)
        graph._apply_upsert_edges(new_ends, added_edges, merged_edges)

    if graph._recording_depth == 0:

        def label(end: tuple) -> str:
            return end[1] if end[0] == "new" else graph._node_label(end[1])

        attrs_changed: dict[str, int] = {}
        for changes in [merged_nodes[i] for i in nodes_changed] + [
            merged_edges[i] for i in edges_changed
        ]:
            for key in changes:
                attrs_changed[key] = attrs_changed.get(key, 0) + 1
        nodes_added = list(dict.fromkeys([*added_nodes, *new_ends]))
        graph._record_step(
            KIND_BUILD_EDGES,
            code.split("(", 1)[0],
            code,
            delta=StepDelta(
                nodes_added=nodes_added,
                edges_added=[(label(s), label(t)) for s, t, _ in added_edges.values()],
                nodes_mutated=[graph._node_label(i) for i in nodes_changed],
                edges_mutated=[graph._edge_ends(i) for i in edges_changed],
                attrs_changed=attrs_changed,
            ),
            narration=_knowledge_narration(
                len(nodes_added), len(added_edges), len(nodes_changed), len(edges_changed)
            ),
        )
    return graph


def _knowledge_narration(
    nodes_added: int, edges_added: int, nodes_changed: int, edges_changed: int
) -> str:
    """Such as "4 nodes and 3 edges added, 1 node updated."."""

    def counts(n_nodes: int, n_edges: int) -> str:
        found = [(n_nodes, "node"), (n_edges, "edge")]
        return " and ".join(f"{n} {noun}{'' if n == 1 else 's'}" for n, noun in found if n)

    parts = []
    if nodes_added or edges_added:
        parts.append(f"{counts(nodes_added, edges_added)} added")
    if nodes_changed or edges_changed:
        parts.append(f"{counts(nodes_changed, edges_changed)} updated")
    return (", ".join(parts) or "Nothing new") + "."


def _knowledge_code(func: str, source: Any, args: dict, combine: Any, given: bool) -> str:
    """The step code of a knowledge-graph reader, showing the arguments that aren't defaults."""
    shown = "".join(f", {name}={value!r}" for name, value in args.items())
    return (
        f"{_code(func, source)[:-1]}{shown}{_combine_arg(combine)}{', graph=G' if given else ''})"
    )


def from_triples(
    triples: Union[list, pl.DataFrame],
    columns: Sequence[str] = ("subject", "predicate", "object"),
    types: Optional[dict] = None,
    combine: Any = None,
    directed: Optional[bool] = None,
    graph: Optional[Graph] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from (subject, predicate, object) triples.

    ![Read triples](../assets/graphs/from-triples.light.svg){.lightbox fig-alt="Before: a table of five subject, predicate, object triples: Scrooge EMPLOYS Bob, Bob FATHER_OF Tim, Marley HAUNTS Scrooge, Scrooge EMPLOYS Bob again and Scrooge HELPS Tim, with the two EMPLOYS rows in the accent color. After from_triples(), a directed graph of the four characters with an edge for each relationship, labeled with its predicate. The repeated triple makes one edge, Scrooge EMPLOYS Bob, drawn in the accent color." width="100%"}

    A triple is the simplest thing a language model writes out when it reads text for a
    knowledge graph: two entities and the relationship between them, such as `("Scrooge",
    "EMPLOYS", "Bob Cratchit")`. `from_triples()` reads a list or a table of them into a graph.
    Each subject and object becomes a node labeled with its name, and each triple an edge from
    the subject to the object with the predicate in its `rel` attribute, so that `Graph.match()`
    and `Graph.schema_text()` read the predicate as the relationship's type.

    A triple found more than once (the same subject, predicate and object) makes one edge, as
    `Graph.upsert_edges()` would: its attributes are combined by `combine=`, with `"replace"`
    by default, so the last value wins. Two entities joined by different predicates get an
    edge for each.

    Entity types go in through `types=`, a dict from name to type, which becomes the node's
    `type` attribute (its label in Cypher). An entity found with a type it doesn't have yet
    keeps both, as a list such as `["Person", "Character"]`, so an extractor that calls
    Scrooge a Person in one chunk and a Character in the next isn't overruled by either.

    With `graph=`, the triples are added to an existing graph rather than a new one: entities
    the graph already has (by label) and edges it already has (by their endpoints and `rel`)
    are merged into, not repeated, so a graph can be built a chunk of text at a time. Every
    change is worked out before the graph changes, so an error leaves it as it was, and the
    call is recorded as a single step in the step log (see `Graph.steps`).

    Parameters
    ----------
    triples
        The triples: a list of `(subject, predicate, object)` tuples, or `(subject,
        predicate, object, attrs)` with a dict of edge attributes, or a Polars DataFrame with a
        column for each part (named by `columns=`), whose other columns become edge attributes
        (nulls are left out). Subjects and objects are names, and anything but a string is
        converted with `str()`. A `weight` attribute becomes the edge weight.
    columns
        The DataFrame's subject, predicate and object columns. Default is `("subject",
        "predicate", "object")`.
    types
        Optional dict from entity name to type (a string, or a list of strings for several).
        Names that no triple mentions are ignored. Default is `None`.
    combine
        How the attributes of a repeated edge combine, as in `Graph.upsert_edges()`: a policy
        for every attribute, or a dict mapping attribute names to policies. Default is `None`,
        which uses `"replace"` throughout, except that types are gathered as described above
        (unless a dict names `type`).
    directed
        Whether the new graph is directed. Default is `None`, which creates a directed graph (a
        predicate reads from the subject to the object) or, with `graph=`, keeps that graph's
        direction; giving the other direction raises an error.
    graph
        Optional graph to add the triples to. Default is `None`, which creates a new one.
    graph_name
        Name for the new graph (not with `graph=`).

    Returns
    -------
    Graph
        The new graph, or `graph` when it's given, with the triples added in a single step.

    Raises
    ------
    ValueError
        If a subject or object is `None` or empty, a predicate isn't a non-empty string, a
        triple has a `rel` attribute (its predicate is its `rel`), the DataFrame lacks one of
        `columns=`, `combine=` names an unknown policy, or `directed=` or `graph_name=` is given
        with a `graph=` it doesn't fit.
    TypeError
        If a triple isn't one of the accepted shapes, `graph=` isn't a `Graph`, or a weight
        isn't a number.

    See Also
    --------
    from_graph_documents : Create a graph from LangChain `GraphDocument` objects.
    Graph.upsert_edges : Add edges, or merge them into the edges already in the graph.
    Graph.find_duplicate_nodes : Find nodes that name the same entity in different ways.

    Examples
    --------
    Three triples make a directed graph of four characters, with the predicates in `rel`:

    ```{python}
    import edgecase as ec

    graph = ec.from_triples(
        [
            ("Scrooge", "EMPLOYS", "Bob Cratchit"),
            ("Bob Cratchit", "FATHER_OF", "Tiny Tim"),
            ("Marley", "HAUNTS", "Scrooge"),
        ]
    )

    graph.get_edge_df(labels=True)
    ```

    A table works too, with its other columns as edge attributes. The triple found in two
    chunks makes one edge, and `"union"` keeps both chunks:

    ```{python}
    import polars as pl

    found = pl.DataFrame(
        {
            "subject": ["Scrooge", "Bob Cratchit", "Scrooge"],
            "predicate": ["EMPLOYS", "FATHER_OF", "EMPLOYS"],
            "object": ["Bob Cratchit", "Tiny Tim", "Bob Cratchit"],
            "chunk": ["c1", "c1", "c4"],
        }
    )

    ec.from_triples(found, combine={"chunk": "union"}).get_edge_df(labels=True)
    ```

    Types become the nodes' `type`. Adding a triple that calls Scrooge a Character gives him
    both types, while Bob keeps his one:

    ```{python}
    graph = ec.from_triples(
        [("Scrooge", "EMPLOYS", "Bob")], types={"Scrooge": "Person", "Bob": "Person"}
    )
    ec.from_triples(
        [("Scrooge", "OWNS", "the counting-house")],
        types={"Scrooge": "Character", "the counting-house": "Place"},
        graph=graph,
    )

    print(graph.get_node("Scrooge").attributes)
    graph.get_node("Bob").attributes
    ```

    ### A book read a chunk at a time

    A language model reading *A Christmas Carol* writes out the triples it finds in each
    chunk. Adding each chunk's triples to one graph, with a weight of 1 each, summed, counts
    how often every relationship was found, and `"union"` keeps the chunks it was found in:

    ```{python}
    chunks = {
        "c1": [("Marley", "PARTNER_OF", "Scrooge"), ("Scrooge", "UNCLE_OF", "Fred")],
        "c2": [("Marley", "WARNS", "Scrooge"), ("Scrooge", "EMPLOYS", "Bob Cratchit")],
        "c3": [
            ("Bob Cratchit", "FATHER_OF", "Tiny Tim"),
            ("Scrooge", "EMPLOYS", "Bob Cratchit"),
        ],
        "c4": [("Scrooge", "UNCLE_OF", "Fred"), ("Scrooge", "HELPS", "Tiny Tim")],
    }

    carol = ec.Graph(directed=True)
    for chunk, triples in chunks.items():
        ec.from_triples(
            [(s, p, o, {"weight": 1, "chunks": chunk}) for s, p, o in triples],
            combine={"weight": "sum", "chunks": "union"},
            graph=carol,
        )

    carol.get_edge_df(labels=True)
    ```

    The eight triples make six edges, and the two found twice are drawn thicker:

    ```{python}
    carol.plot(edge_width_by="weight", label_by="label", seed=1)
    ```
    """
    if isinstance(triples, pl.DataFrame):
        columns = tuple(columns)
        if len(columns) != 3 or not all(isinstance(c, str) for c in columns):
            raise ValueError(
                f"columns= must name the subject, predicate and object columns; got {columns!r}"
            )
        missing = [c for c in columns if c not in triples.columns]
        if missing:
            raise ValueError(f"the DataFrame has no column {missing[0]!r} (see columns=)")
        items = []
        for row in triples.iter_rows(named=True):
            subject, predicate, obj = (row.pop(c) for c in columns)
            items.append((subject, predicate, obj, row))
    else:
        items = []
        for item in triples:
            if (
                isinstance(item, (str, bytes))
                or not isinstance(item, (tuple, list))
                or not (len(item) == 3 or (len(item) == 4 and isinstance(item[3], dict)))
            ):
                raise TypeError(
                    f"each triple must be (subject, predicate, object) or (subject, predicate, "
                    f"object, attrs); got {item!r}"
                )
            items.append((*item[:3], dict(item[3]) if len(item) == 4 else {}))
    if types is not None and not isinstance(types, dict):
        raise TypeError(f"types= must be a dict from node label to type; got {types!r}")
    types = {str(label): kind for label, kind in (types or {}).items()}

    nodes, edges = [], []
    for i, (subject, predicate, obj, attrs) in enumerate(items):
        where = f"triple {i} ({subject!r}, {predicate!r}, {obj!r})"
        ends = (
            _entity_label(subject, f"the subject of {where}"),
            _entity_label(obj, f"the object of {where}"),
        )
        if not isinstance(predicate, str) or not predicate:
            raise ValueError(f"the predicate of {where} must be a non-empty string")
        if "rel" in attrs:
            raise ValueError(f"{where} has a 'rel' attribute, but its predicate is its rel")
        for end in ends:
            nodes.append((end, {} if types.get(end) is None else {"type": types[end]}))
        edges.append((*ends, None, {**attrs, "rel": predicate}))

    args: dict[str, Any] = {}
    if tuple(columns) != ("subject", "predicate", "object"):
        args["columns"] = tuple(columns)
    if types:
        args["types"] = types
    args.update(
        (k, v) for k, v in (("directed", directed), ("graph_name", graph_name)) if v is not None
    )
    code = _knowledge_code("from_triples", triples, args, combine, graph is not None)
    graph = _knowledge_graph(directed, graph, graph_name)
    return _upsert_knowledge(graph, nodes, edges, combine, {"type": _merge_types}, code)


def _field(obj: Any, name: str, default: Any = None) -> Any:
    """`obj.name`, or `obj[name]` for a mapping (a GraphDocument read from JSON)."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _document_id(source: Any) -> Optional[str]:
    """A GraphDocument's source document's id, as LangChain's `add_graph_documents()` finds it:
    its metadata's `id`, its own `id`, or else the MD5 hash of its text."""
    if source is None:
        return None
    metadata = _field(source, "metadata") or {}
    found = metadata.get("id") or _field(source, "id")
    if found is None:
        import hashlib

        text = _field(source, "page_content") or ""
        found = hashlib.md5(text.encode("utf-8")).hexdigest()
    return str(found)


def from_graph_documents(
    documents: Any,
    include_source: bool = False,
    source_ids: Optional[str] = "text_unit_ids",
    combine: Any = None,
    directed: Optional[bool] = None,
    graph: Optional[Graph] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph from LangChain `GraphDocument` objects.

    ![Read GraphDocuments](../assets/graphs/from-graph-documents.light.svg){.lightbox fig-alt="Before: two cards, the GraphDocuments a language model wrote for chunks c1 and c2 of a book. c1 holds the nodes Scrooge and Bob, both of type Person, and the relationship Scrooge EMPLOYS Bob; c2 holds Marley, of type Ghost, and Scrooge again, with Marley HAUNTS Scrooge. After from_graph_documents(), a directed chain Marley HAUNTS Scrooge EMPLOYS Bob, each node named with its type, the Ghost in a second color, and tagged with the chunks it was found in: Marley c2, Bob c1, and Scrooge, found in both and drawn in the accent color, c1, c2." width="100%"}

    LangChain's `LLMGraphTransformer` has a language model read a list of documents and writes
    out what it finds in each as a `GraphDocument`: its `nodes` (each with an `id`, a `type`
    and `properties`), its `relationships` (a `source` and a `target` node, a `type` and
    `properties`) and the `source` document it was read from (with `page_content` and
    `metadata`). `from_graph_documents()` reads a list of them into one graph, much as
    `Neo4jGraph.add_graph_documents()` writes them to Neo4j. LangChain isn't needed, or
    imported: any objects with those attributes will do, and so will dicts with those keys
    (such as GraphDocuments saved as JSON with `model_dump()`).

    The parts of a GraphDocument become these parts of the graph:

    - a node's `id` is its label (converted to a string), its `type` goes into the `type`
      attribute (its label in Cypher) and its properties become attributes
    - a relationship becomes an edge from its source to its target, with its `type` in the
      `rel` attribute and its properties as attributes (a `weight` becomes the edge weight);
      its source and target become nodes too, if the document doesn't list them
    - every node and edge records the documents it was found in, as a list of their ids in a
      `text_unit_ids` attribute (the name GraphRAG uses; see `source_ids=`). A document's id
      is the `id` in its metadata, as in LangChain, or else the document's own `id`, or else
      the MD5 hash of its text, which is what LangChain falls back on.

    An entity or relationship found in several documents is one node or edge, as in
    `from_triples()`: nodes match by label, and edges by their endpoints and `rel`. Their
    attributes combine by `combine=` (`"replace"` by default), the document ids are gathered
    with `"union"`, and an entity found with two types keeps both, as a list such as
    `["Person", "Character"]`. With `include_source=True`, each document becomes a node too,
    of type `Document`, holding its text and metadata, with a `MENTIONS` edge to every entity
    found in it.

    With `graph=`, the documents are added to an existing graph rather than a new one, merging
    into the entities and relationships it already has. Every change is worked out before the
    graph changes, so an error leaves it as it was, and the call is recorded as a single step
    in the step log (see `Graph.steps`).

    Parameters
    ----------
    documents
        The GraphDocuments, as a list, or a single one. Each can be an object with `nodes`,
        `relationships` and `source` attributes or a dict with those keys, and so can its
        nodes, relationships and source document. A relationship's source and target can also
        be plain ids. A document without a `source` records no ids.
    include_source
        If `True`, add a `Document` node for each source document, with its metadata as
        attributes and its `page_content` in `text`, joined to each entity in it by a
        `MENTIONS` edge. Default is `False`.
    source_ids
        The attribute that records the ids of the documents each node and edge was found in,
        or `None` to record none. Default is `"text_unit_ids"`.
    combine
        How the attributes of an entity or relationship found again combine, as in
        `Graph.upsert_edges()`: a policy for every attribute, or a dict mapping attribute
        names to policies. Default is `None`, which uses `"replace"` throughout, except that
        types and document ids are gathered as described above (unless a dict names them).
    directed
        Whether the new graph is directed. Default is `None`, which creates a directed graph
        (relationships read from source to target) or, with `graph=`, keeps that graph's
        direction; giving the other direction raises an error.
    graph
        Optional graph to add the documents to. Default is `None`, which creates a new one.
    graph_name
        Name for the new graph (not with `graph=`).

    Returns
    -------
    Graph
        The new graph, or `graph` when it's given, with the documents added in a single step.

    Raises
    ------
    ValueError
        If a node has no id, a relationship's type isn't a non-empty string, a node has both a
        type and a `type` property, a relationship has a `rel` property (its type is its
        `rel`), `combine=` names an unknown policy, or `directed=` or `graph_name=` is given
        with a `graph=` it doesn't fit.
    TypeError
        If `source_ids=` isn't a string or `None`, `graph=` isn't a `Graph`, or a weight isn't
        a number.

    See Also
    --------
    from_triples : Create a graph from (subject, predicate, object) triples.
    Graph.schema_text : Describe a graph's schema for a language model.
    Graph.find_duplicate_nodes : Find nodes that name the same entity in different ways.

    Notes
    -----
    Nodes match by `id` alone, as in `add_graph_documents(baseEntityLabel=True)`, rather than
    by `id` and type, so an entity typed differently in two documents is one node with both
    types. The `Document` nodes are labeled with the document ids, so an entity with the
    same name as a document id would be merged into it.

    Examples
    --------
    A GraphDocument as a dict, with its two characters and the relationship between them,
    makes a graph of two nodes. Each records the id of the chunk it came from:

    ```{python}
    import edgecase as ec

    scrooge = {"id": "Scrooge", "type": "Person"}
    bob = {"id": "Bob Cratchit", "type": "Person"}
    doc = {
        "nodes": [scrooge, bob],
        "relationships": [
            {
                "source": scrooge,
                "target": bob,
                "type": "EMPLOYS",
                "properties": {"wage": "15 shillings"},
            }
        ],
        "source": {
            "page_content": "Scrooge paid Bob fifteen shillings a week.",
            "metadata": {"id": "c1"},
        },
    }

    graph = ec.from_graph_documents(doc)
    graph.get_node_df()
    ```

    The relationship's type is the edge's `rel`. With `include_source=True`, the chunk
    becomes a `Document` node, which mentions both characters:

    ```{python}
    ec.from_graph_documents(doc, include_source=True).get_edge_df(labels=True)
    ```

    ### Four chunks of a book

    An `LLMGraphTransformer` reading *A Christmas Carol* a chunk at a time returns a
    GraphDocument for each. Here are four, written as dicts by a small helper:

    ```{python}
    def chunk(chunk_id, *found):
        rels = [
            {"source": {"id": s, "type": a}, "target": {"id": t, "type": b}, "type": r}
            for s, a, r, t, b in found
        ]
        source = {"page_content": "...", "metadata": {"id": chunk_id}}
        return {"nodes": [], "relationships": rels, "source": source}

    docs = [
        chunk("c1", ("Marley", "Ghost", "HAUNTS", "Scrooge", "Person")),
        chunk("c2", ("Scrooge", "Person", "EMPLOYS", "Bob Cratchit", "Person")),
        chunk(
            "c3",
            ("Bob Cratchit", "Person", "FATHER_OF", "Tiny Tim", "Person"),
            ("Scrooge", "Person", "UNCLE_OF", "Fred", "Person"),
        ),
        chunk("c4", ("Scrooge", "Person", "HELPS", "Tiny Tim", "Person")),
    ]

    carol = ec.from_graph_documents(docs)
    carol.get_node_df()
    ```

    Scrooge, found in all four chunks, is one node that lists them all. The graph's schema,
    written for a language model's prompt, shows the types and relationships it found:

    ```{python}
    print(carol.schema_text())
    ```

    Colored by type, Marley's ghost stands apart from the people:

    ```{python}
    carol.plot(color_by="type", label_by="label", seed=1)
    ```
    """
    if source_ids is not None and not isinstance(source_ids, str):
        raise TypeError(f"source_ids= must be an attribute name or None; got {source_ids!r}")
    if isinstance(documents, dict) or hasattr(documents, "relationships"):
        documents = [documents]

    nodes, edges = [], []
    for d, doc in enumerate(documents):
        source = _field(doc, "source")
        doc_id = _document_id(source)
        provenance = {source_ids: [doc_id]} if source_ids and doc_id is not None else {}
        if include_source and doc_id is not None:
            metadata = _field(source, "metadata") or {}
            attrs = {k: v for k, v in metadata.items() if k not in ("id", "type", "label")}
            attrs.update(text=_field(source, "page_content"), type="Document")
            nodes.append((doc_id, attrs))
        mentioned: dict[str, None] = {}

        def entity(node: Any, where: str) -> str:
            """Add `node` (a GraphDocument node, or a bare id) and return its label."""
            if isinstance(node, dict) or hasattr(node, "id"):
                label = _entity_label(_field(node, "id"), where)
                kind = _field(node, "type")
                props = dict(_field(node, "properties") or {})
            else:
                label, kind, props = _entity_label(node, where), None, {}
            if "type" in props and kind:
                raise ValueError(f"{where} has both a type and a 'type' property")
            if kind:
                props["type"] = kind
            nodes.append((label, {**props, **provenance}))
            mentioned[label] = None
            return label

        for n, node in enumerate(_field(doc, "nodes") or []):
            entity(node, f"node {n} of document {d}")
        for r, rel in enumerate(_field(doc, "relationships") or []):
            where = f"relationship {r} of document {d}"
            ends = (
                entity(_field(rel, "source"), f"the source of {where}"),
                entity(_field(rel, "target"), f"the target of {where}"),
            )
            kind = _field(rel, "type")
            if not isinstance(kind, str) or not kind:
                raise ValueError(f"the type of {where} must be a non-empty string")
            props = dict(_field(rel, "properties") or {})
            if "rel" in props:
                raise ValueError(f"{where} has a 'rel' property, but its type is its rel")
            edges.append((*ends, None, {**props, "rel": kind, **provenance}))
        if include_source and doc_id is not None:
            edges.extend((doc_id, label, None, {"rel": "MENTIONS"}) for label in mentioned)

    args: dict[str, Any] = {"include_source": True} if include_source else {}
    if source_ids != "text_unit_ids":
        args["source_ids"] = source_ids
    args.update(
        (k, v) for k, v in (("directed", directed), ("graph_name", graph_name)) if v is not None
    )
    code = _knowledge_code("from_graph_documents", documents, args, combine, graph is not None)
    graph = _knowledge_graph(directed, graph, graph_name)
    defaults = {"type": _merge_types}
    if source_ids:
        defaults[source_ids] = "union"
    return _upsert_knowledge(graph, nodes, edges, combine, defaults, code)


# =============================================================================
# GraphRAG tables
# =============================================================================

# The tables GraphRAG's indexer writes, in the order it writes them
_GRAPHRAG_TABLES = (
    "documents",
    "text_units",
    "entities",
    "relationships",
    "communities",
    "community_reports",
    "covariates",
)

# The columns `to_graphrag()` writes first, in GraphRAG's order, with their types
_GRAPHRAG_COLUMNS = {
    "entities": {
        "id": pl.String,
        "human_readable_id": pl.Int64,
        "title": pl.String,
        "type": pl.String,
        "description": pl.String,
        "text_unit_ids": pl.List(pl.String),
        "frequency": pl.Int64,
        "degree": pl.Int64,
    },
    "relationships": {
        "id": pl.String,
        "human_readable_id": pl.Int64,
        "source": pl.String,
        "target": pl.String,
        "description": pl.String,
        "weight": pl.Float64,
        "combined_degree": pl.Int64,
        "text_unit_ids": pl.List(pl.String),
    },
    "text_units": {
        "id": pl.String,
        "human_readable_id": pl.Int64,
        "text": pl.String,
        "n_tokens": pl.Int64,
        "document_id": pl.String,
        "entity_ids": pl.List(pl.String),
        "relationship_ids": pl.List(pl.String),
        "covariate_ids": pl.List(pl.String),
    },
}


def _polars_table(table: Any, name: str) -> pl.DataFrame:
    """A table given as a Polars or pandas DataFrame, as a Polars one."""
    if isinstance(table, pl.DataFrame):
        return table
    if type(table).__module__.split(".")[0] == "pandas" and hasattr(table, "columns"):
        return pl.from_pandas(table)
    raise TypeError(
        f"the {name} table must be a Polars or pandas DataFrame; got {type(table).__name__}"
    )


def _graphrag_tables(output: Any) -> dict[str, pl.DataFrame]:
    """GraphRAG's tables by name, from its output directory (every `*.parquet` file in it, in
    the order GraphRAG writes them and then by name) or from a dict of DataFrames."""
    if isinstance(output, Mapping):
        tables = {}
        for name, table in output.items():
            if not isinstance(name, str):
                raise TypeError(f"table names must be strings; got {name!r}")
            tables[name] = _polars_table(table, name)
        for name in ("entities", "relationships"):
            if name not in tables:
                raise ValueError(f"the tables have no {name!r} table")
        return tables
    if not isinstance(output, (str, os.PathLike)):
        raise TypeError(
            "output= must be GraphRAG's output directory or a dict of tables; "
            f"got {type(output).__name__}"
        )
    folder = Path(output)
    if not folder.is_dir():
        raise FileNotFoundError(f"{str(folder)!r} isn't a directory")
    files = {path.stem: path for path in folder.glob("*.parquet") if path.is_file()}
    for name in ("entities", "relationships"):
        if name not in files:
            raise FileNotFoundError(f"{str(folder)!r} has no {name}.parquet")
    order = [n for n in _GRAPHRAG_TABLES if n in files] + sorted(set(files) - {*_GRAPHRAG_TABLES})
    tables = {}
    for name in order:
        table = pl.read_parquet(files[name])
        # pandas writes an index that isn't a plain row count as a column of its own
        index = [c for c in table.columns if re.fullmatch(r"__index_level_\d+__", c)]
        tables[name] = table.drop(index)
    return tables


def _graphrag_rows(table: pl.DataFrame, name: str, required: Sequence[str]) -> list[dict]:
    """The rows of a GraphRAG table as dicts, without their nulls."""
    for column in required:
        if column not in table.columns:
            raise ValueError(f"the {name} table has no {column!r} column")
    return [{k: v for k, v in row.items() if v is not None} for row in table.to_dicts()]


def _graphrag_communities(table: pl.DataFrame, entity_ids: dict[Any, str]) -> dict[str, list[int]]:
    """Each entity's community at each level (by its title, as a list by level) from GraphRAG's
    `communities` table. `entity_ids` maps the entities' `id` values to their titles."""
    found: dict[str, dict[int, Any]] = {}
    for row in _graphrag_rows(table, "communities", ("community", "level", "entity_ids")):
        if "level" not in row or "community" not in row:
            continue
        level, community = row["level"], row["community"]
        for entity_id in row.get("entity_ids") or []:
            title = entity_ids.get(entity_id)
            if title is None:
                continue
            levels = found.setdefault(title, {})
            if levels.get(level, community) != community:
                raise ValueError(
                    f"entity {title!r} is in communities {levels[level]!r} and {community!r}, "
                    f"both at level {level!r}"
                )
            levels[level] = community
    return {title: [levels[k] for k in sorted(levels)] for title, levels in found.items()}


def from_graphrag(
    output: Union[str, Path, Mapping],
    text_units: bool = False,
    directed: bool = False,
    graph_name: Optional[str] = None,
) -> tuple[Graph, dict[str, pl.DataFrame]]:
    """
    Create a graph from Microsoft GraphRAG's output tables.

    ![Read GraphRAG tables](../assets/graphs/from-graphrag.light.svg){.lightbox fig-alt="Before: GraphRAG's entities table, with the titles SCROOGE, MARLEY, BOB and TIM and their types, MARLEY a GHOST and the others PERSON, and its relationships table, with MARLEY to SCROOGE at weight 8, SCROOGE to BOB at 6 and BOB to TIM at 9; the MARLEY to SCROOGE row is in the accent color. After from_graphrag(), an undirected weighted graph of the four entities, the ghost in a second color, with an edge for each relationship labeled with its weight, and the MARLEY to SCROOGE edge in the accent color." width="100%"}

    Microsoft GraphRAG builds a knowledge graph by having a language model read a corpus a chunk
    (a *text unit*) at a time, then clusters the graph into a hierarchy of communities and has
    the model write a report on each. Its indexer writes the results as Parquet tables in its
    output directory: `entities`, `relationships`, `communities`, `community_reports`,
    `text_units`, `documents` and, when claims are extracted, `covariates`. `from_graphrag()`
    reads them back, giving the graph and the other tables:

    - each row of `entities` becomes a node labeled with its `title`. Its `type` goes into the
      `type` attribute (its label in Cypher) and its other columns (`description`,
      `text_unit_ids`, `frequency` and the rest) become attributes, with its `id` kept in
      `file_id`, as `from_parquet()` keeps ids that can't be node IDs.
    - each row of `relationships` becomes an edge between the entities its `source` and
      `target` name, weighted by its `weight`, with its other columns as attributes and its `id`
      in `file_id`.
    - with a `communities` table, each node gets a `communities` attribute: the community it's
      in at each level, so `communities[0]` is its community at level 0, the coarsest, and the
      last is the finest. Entities outside the communities (GraphRAG clusters only the largest
      connected component) don't get one.
    - the other tables come back as they are, as Polars DataFrames in a dict by name, ready to
      be looked up by community or passed back to `to_graphrag()`.

    The entities' `degree` and the relationships' `combined_degree` are left out, since they're
    counts of the graph that would go stale as it changes; `to_graphrag()` counts them again.

    GraphRAG keeps each relationship's source and target in the order the language model wrote
    them, but treats the graph as undirected: it counts degrees and finds communities without
    regard to direction. The graph is undirected by default for the same reason, and each edge
    keeps its source and target in their order. With `text_units=True`, each text unit becomes a
    node too, of type `TextUnit`, with a `MENTIONS` edge to every entity found in it.

    Parameters
    ----------
    output
        GraphRAG's output directory, holding `entities.parquet`, `relationships.parquet` and the
        other tables (every `.parquet` file in it is read), or a dict from table name to a
        Polars or pandas DataFrame. Only `entities` and `relationships` are needed, and in them
        only the entities' `title` and the relationships' `source` and `target` columns.
    text_units
        If `True`, add a node for each row of the `text_units` table (which must be there),
        labeled with its `id` and holding its other columns, of type `TextUnit`, with a
        `MENTIONS` edge to each entity whose `text_unit_ids` include it. The table is then left
        out of the tables returned. Default is `False`.
    directed
        Whether the graph is directed, with each edge from its relationship's source to its
        target. Default is `False`, which counts degrees and finds communities as GraphRAG does.
    graph_name
        Name for the graph.

    Returns
    -------
    tuple[Graph, dict[str, pl.DataFrame]]
        The graph, built as a single step, and the other tables by name, as Polars DataFrames:
        those GraphRAG writes in its order, then any others by name.

    Raises
    ------
    FileNotFoundError
        If `output` isn't a directory, or has no `entities.parquet` or `relationships.parquet`.
    ValueError
        If the dict has no `entities` or `relationships` table, either table lacks its needed
        columns, an entity's title is missing or another entity's too, a relationship names an
        entity that isn't there, a weight is NaN, an entity is in two communities at one level,
        or `text_units=True` and the `text_units` table is missing, lacks an `id`, repeats one,
        uses an entity's title or has a `type` column.
    TypeError
        If `output` isn't a path or a dict, or a table isn't a Polars or pandas DataFrame.

    See Also
    --------
    to_graphrag : Write a graph as GraphRAG's tables.
    from_graph_documents : Create a graph from LangChain `GraphDocument` objects.
    from_parquet : Create a graph from Parquet files of a node table and an edge table.

    Notes
    -----
    GraphRAG counts two relationships between the same pair of entities once in an entity's
    degree, where `Graph.degree()` counts both, so the two differ for a pair joined both ways.

    Examples
    --------
    GraphRAG's two main tables, as a language model reading *A Christmas Carol* might fill them
    (in GraphRAG the ids are UUIDs):

    ```{python}
    import polars as pl

    import edgecase as ec

    entities = pl.DataFrame(
        [
            ("e1", "SCROOGE", "PERSON", "A miser who keeps a counting-house", ["t1", "t2"]),
            ("e2", "MARLEY", "PERSON", "Scrooge's late partner, now a ghost", ["t1"]),
            ("e3", "BOB CRATCHIT", "PERSON", "Scrooge's clerk", ["t2", "t3"]),
            ("e4", "TINY TIM", "PERSON", "Bob Cratchit's youngest son", ["t3"]),
        ],
        schema=["id", "title", "type", "description", "text_unit_ids"],
        orient="row",
    )
    relationships = pl.DataFrame(
        [
            ("r1", "MARLEY", "SCROOGE", "Marley's ghost warns Scrooge", 8.0, ["t1"]),
            ("r2", "SCROOGE", "BOB CRATCHIT", "Scrooge employs Bob", 6.0, ["t2"]),
            ("r3", "BOB CRATCHIT", "TINY TIM", "Bob is Tiny Tim's father", 9.0, ["t3"]),
        ],
        schema=["id", "source", "target", "description", "weight", "text_unit_ids"],
        orient="row",
    )

    graph, tables = ec.from_graphrag({"entities": entities, "relationships": relationships})
    graph.get_node_df()
    ```

    Each relationship is an edge, weighted by its `weight`, and the ids are kept in `file_id`:

    ```{python}
    graph.get_edge_df(labels=True)
    ```

    ### Communities and their reports

    GraphRAG clusters the entities into a hierarchy of communities and writes a report on each.
    Here level 0 has one community of all four, which level 1 splits in two:

    ```{python}
    communities = pl.DataFrame(
        {
            "community": [0, 1, 2],
            "level": [0, 1, 1],
            "parent": [-1, 0, 0],
            "children": [[1, 2], [], []],
            "entity_ids": [["e1", "e2", "e3", "e4"], ["e1", "e2"], ["e3", "e4"]],
        }
    )
    reports = pl.DataFrame(
        {
            "community": [0, 1, 2],
            "title": ["Scrooge's Christmas Eve", "Marley's warning", "The Cratchit household"],
        }
    )

    graph, tables = ec.from_graphrag(
        {
            "entities": entities,
            "relationships": relationships,
            "communities": communities,
            "community_reports": reports,
        }
    )
    graph.get_node("TINY TIM").attributes["communities"]
    ```

    Tiny Tim is in community 0 at level 0 and in community 2 at level 1. The reports come back
    as a table, so the one on his own community is a filter away:

    ```{python}
    finest = graph.get_node("TINY TIM").attributes["communities"][-1]

    tables["community_reports"].filter(pl.col("community") == finest)
    ```

    ### An output directory, with its text units

    GraphRAG writes its tables to its output directory. `christmas_carol()` is a knowledge graph
    of the whole book, made as GraphRAG makes one, and `to_graphrag()` writes it as GraphRAG's
    tables, which stand in here for an output directory of GraphRAG's own. Read back with
    `text_units=True`, the 38 text units the book was read in are nodes too:

    ```{python}
    import tempfile
    from pathlib import Path

    output = Path(tempfile.mkdtemp())
    ec.to_graphrag(ec.christmas_carol(text_units=True), output)

    carol, _ = ec.from_graphrag(output, text_units=True)
    carol.count_nodes(), carol.count_edges()
    ```

    That's the 179 entities and 377 relationships, and 38 `TextUnit` nodes with 311 `MENTIONS`
    edges, one to each entity found in each text unit. So the neighbors of a text unit are what
    was found in it. Here it's the one in the fourth stave where Caroline is glad of a
    creditor's death and the Cratchits mourn Tiny Tim, with the relationships among its
    entities:

    ```{python}
    carol.ego_graph("c33", weighted=False).plot(
        color_by="type", label_by="label", seed=2
    )
    ```
    """
    tables = _graphrag_tables(output)
    entity_table, relationship_table = tables.pop("entities"), tables.pop("relationships")
    entities = _graphrag_rows(entity_table, "entities", ("title",))
    relationships = _graphrag_rows(relationship_table, "relationships", ("source", "target"))

    nodes, titles, entity_ids = [], set(), {}
    own_file_id = _FILE_ID in entity_table.columns
    for i, row in enumerate(entities):
        title = row.pop("title", None)
        if not isinstance(title, str) or not title:
            raise ValueError(f"entity {i} has no title")
        if title in titles:
            raise ValueError(f"two entities have the title {title!r}")
        titles.add(title)
        row.pop("degree", None)
        attrs = {}
        if "id" in row:
            entity_ids[row["id"]] = title
            if not own_file_id:
                attrs[_FILE_ID] = row.pop("id")
        attrs.update(row)
        nodes.append((title, title, attrs))

    if "communities" in tables:
        if "communities" in entity_table.columns:
            raise ValueError(
                "the entities table has a 'communities' column, which the communities table "
                "would replace"
            )
        found = _graphrag_communities(tables["communities"], entity_ids)
        for title, _, attrs in nodes:
            if title in found:
                attrs["communities"] = found[title]

    weighted = "weight" in relationship_table.columns and (
        relationship_table.schema["weight"].is_numeric()
    )
    own_file_id = _FILE_ID in relationship_table.columns
    edges = []
    for i, row in enumerate(relationships):
        ends = row.pop("source", None), row.pop("target", None)
        for end, value in zip(("source", "target"), ends):
            if value not in titles:
                raise ValueError(f"the {end} of relationship {i}, {value!r}, isn't an entity")
        row.pop("combined_degree", None)
        weight = None
        if weighted and "weight" in row:
            weight = float(row.pop("weight"))
            if math.isnan(weight):
                raise ValueError(f"relationship {i} has a NaN weight")
        attrs = {_FILE_ID: row.pop("id")} if "id" in row and not own_file_id else {}
        attrs.update(row)
        edges.append((*ends, weight, attrs))

    if text_units:
        if "text_units" not in tables:
            raise ValueError("text_units=True needs a 'text_units' table")
        units = _graphrag_rows(tables.pop("text_units"), "text_units", ("id",))
        unit_ids: dict[Any, str] = {}
        for i, row in enumerate(units):
            unit_id = row.pop("id", None)
            if unit_id is None or unit_id == "":
                raise ValueError(f"text unit {i} has no id")
            if "type" in row:
                raise ValueError(
                    "the text_units table has a 'type' column, but a text unit's type is TextUnit"
                )
            label = str(unit_id)
            if label in titles:
                raise ValueError(f"text unit {label!r} has the same id as an entity's title")
            if unit_id in unit_ids:
                raise ValueError(f"two text units have the id {label!r}")
            unit_ids[unit_id] = label
            row.pop("entity_ids", None)
            row.pop("relationship_ids", None)
            nodes.append((label, label, {"type": "TextUnit", **row}))
        mentions: dict[Any, list[str]] = {unit_id: [] for unit_id in unit_ids}
        for title, _, attrs in nodes[: len(entities)]:
            for unit_id in attrs.get("text_unit_ids") or []:
                if unit_id in mentions and title not in mentions[unit_id]:
                    mentions[unit_id].append(title)
        for unit_id, found_in in mentions.items():
            edges.extend(
                (unit_ids[unit_id], title, None, {"rel": "MENTIONS"}) for title in found_in
            )

    args = [("text_units", text_units, False), ("directed", directed, False)]
    args.append(("graph_name", graph_name, None))
    shown = "".join(f", {name}={value!r}" for name, value, default in args if value != default)
    code = f"{_code('from_graphrag', output)[:-1]}{shown})"
    graph = _build_graph(nodes, edges, bool(directed), weighted, graph_name, code)
    return graph, tables


def _graphrag_degrees(rows: list[tuple[str, str]], titles: list[str]) -> dict[str, int]:
    """Each entity's degree as GraphRAG counts it: the relationships at it, with a pair of
    entities joined more than once (either way round) counted once, and a self-loop twice."""
    degree = dict.fromkeys(titles, 0)
    for a, b in dict.fromkeys(tuple(sorted(pair)) for pair in rows):
        degree[a] += 1
        degree[b] += 1
    return degree


def _graphrag_id(attrs: dict, seed: str) -> str:
    """A row's `id`: its `file_id`, or else a UUID made from `seed` (the same each time)."""
    value = attrs.get(_FILE_ID)
    if value is not None and value != "":
        return str(value)
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"edgecase:{seed}"))


def _graphrag_readable_ids(rows: list[dict]) -> list[int]:
    """The `human_readable_id` values: those the rows have, if every row has a distinct integer,
    and otherwise the row numbers from 0, as GraphRAG numbers them."""
    found = [row.get("human_readable_id") for row in rows]
    usable = all(isinstance(v, int) and not isinstance(v, bool) for v in found)
    if usable and len(set(found)) == len(found):
        return found
    return list(range(len(rows)))


def _graphrag_text(value: Any) -> str:
    """A `description` as text: a list of them (from merging) is joined by line breaks."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "\n".join(str(v) for v in value if v is not None)
    return str(value)


def _graphrag_ids(value: Any) -> list[str]:
    """A list of ids, such as `text_unit_ids`, as strings."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value if v is not None]
    return [str(value)]


def _graphrag_frame(name: str, core: dict[str, list], rows: list[dict]) -> pl.DataFrame:
    """A table with `core`'s columns first, typed as GraphRAG types them, then a column for each
    other attribute in `rows`, typed as `to_parquet()` types them."""
    types = _GRAPHRAG_COLUMNS[name]
    columns = [pl.Series(column, values, dtype=types[column]) for column, values in core.items()]
    reserved = {_FILE_ID, *types, "communities"}
    extra, _ = _parquet_columns(rows, reserved)
    return pl.DataFrame(columns + extra)


def to_graphrag(
    graph: Graph,
    output: Union[str, Path, None] = None,
    tables: Optional[Mapping] = None,
    text_unit_type: str = "TextUnit",
) -> dict[str, pl.DataFrame]:
    """
    Write a graph as Microsoft GraphRAG's output tables.

    ![Write GraphRAG tables](../assets/graphs/to-graphrag.light.svg){.lightbox fig-alt="Before: an undirected weighted graph of four entities, MARLEY joined to SCROOGE at weight 8, SCROOGE to BOB at 6 and BOB to TIM at 9, with the SCROOGE to BOB edge in the accent color. After to_graphrag(), GraphRAG's entities table, giving each title its degree: SCROOGE 2, MARLEY 1, BOB 2 and TIM 1; and its relationships table, giving each relationship its combined_degree, the sum of its ends' degrees: 3 for MARLEY to SCROOGE, 4 for SCROOGE to BOB, in the accent color as the highest, which GraphRAG ranks first, and 3 for BOB to TIM." width="100%"}

    Microsoft GraphRAG's search (its global, local and DRIFT search) reads the tables its
    indexer writes. `to_graphrag()` writes a graph as those tables, so that a graph built or
    cleaned up in EdgeCase can be searched by GraphRAG: one read with `from_graphrag()` whose
    duplicate entities have been merged with `Graph.merge_nodes()`, say, or one built from a
    language model's triples with `from_triples()`. The tables are written with GraphRAG's
    columns, in its order:

    - `entities` has a row per node: its label as `title`, its `type` (the first, if it has
      several), and its `description`, `text_unit_ids` and `frequency` attributes. A
      description that's a list, as merging gives, is joined by line breaks, and `frequency`
      defaults to the number of text units. `degree` is the number of entities it's joined to.
    - `relationships` has a row per edge between two entities: the titles of its `source` and
      `target`, its `description` and `text_unit_ids`, and its `weight` (1.0 for an edge
      without one, as in GraphRAG). `combined_degree` is the sum of its ends' degrees, which
      GraphRAG ranks relationships by.
    - `text_units` has a row per text-unit node (of type `text_unit_type=`), or else is the
      `text_units` table given in `tables=`. Either way, its `entity_ids` and
      `relationship_ids` are worked out again from the entities' and relationships'
      `text_unit_ids`, so they name the entities and relationships the graph has now. The edges
      at text-unit nodes, such as the `MENTIONS` edges `from_graphrag()` adds, aren't
      relationships.
    - every other table in `tables=` (the communities, their reports, the documents) is written
      as it's given.

    Each entity and relationship keeps the `id` that `from_graphrag()` put in its `file_id`.
    The others get a UUID made from the entity's title, or from the relationship's ends and edge
    ID, so writing the same graph twice gives the same ids. `human_readable_id` is kept when
    every row has a distinct one (community reports cite entities by it), and otherwise numbers
    the rows from 0. Other attributes are written as extra columns, which GraphRAG ignores.

    Parameters
    ----------
    graph
        The graph to write.
    output
        The directory to write the tables into, as `<name>.parquet` files, which is created if
        it doesn't exist. Default is `None`, which writes no files and only returns the tables.
    tables
        The other tables to write, as a dict from name to a Polars or pandas DataFrame, such as
        those `from_graphrag()` returns. Default is `None`, which writes only the tables made
        from the graph.
    text_unit_type
        The `type` of the nodes that are text units rather than entities. Default is
        `"TextUnit"`, the type `from_graphrag(text_units=True)` gives them.

    Returns
    -------
    dict[str, pl.DataFrame]
        The tables by name, as written: `entities`, `relationships`, `text_units` when there
        are text-unit nodes, then those of `tables=`.

    Raises
    ------
    ValueError
        If `tables=` has an `entities` or `relationships` table, a name that isn't a file name,
        or a `text_units` table without an `id` column or beside text-unit nodes, or two
        entities or relationships have the same `file_id`.
    TypeError
        If `graph` isn't a `Graph`, or a table isn't a Polars or pandas DataFrame.

    See Also
    --------
    from_graphrag : Create a graph from GraphRAG's output tables.
    Graph.merge_nodes : Merge nodes that name the same entity.
    to_parquet : Write a graph as typed node and edge tables.

    Notes
    -----
    The tables of `tables=` are written as they're given, so after entities are merged or
    removed, the `entity_ids` of the communities can name entities the graph no longer has.
    GraphRAG's global search needs the `entities`, `communities` and `community_reports`
    tables. Its local and DRIFT search also need `text_units` and `relationships`, and the
    embeddings of the entities' descriptions in GraphRAG's vector store, which `to_graphrag()`
    doesn't write.

    Examples
    --------
    A graph read from a language model's triples becomes GraphRAG's tables. Each node is an
    entity, with an id made from its title and its degree as GraphRAG counts it:

    ```{python}
    import edgecase as ec

    carol = ec.from_triples(
        [
            ("Marley", "HAUNTS", "Scrooge"),
            ("Scrooge", "EMPLOYS", "Bob Cratchit"),
            ("Bob Cratchit", "FATHER_OF", "Tiny Tim"),
        ],
        types={
            "Marley": "Ghost",
            "Scrooge": "Person",
            "Bob Cratchit": "Person",
            "Tiny Tim": "Person",
        },
    )

    tables = ec.to_graphrag(carol)
    tables["entities"]
    ```

    Each edge is a relationship, with a weight of 1.0 and its `rel` as an extra column:

    ```{python}
    tables["relationships"].drop("id")
    ```

    ### Merging duplicate entities before GraphRAG searches

    A language model reading a long book often finds one person under two names. Here
    `to_graphrag()` writes the graph of `christmas_carol()` as GraphRAG's output, in which
    Scrooge's late partner is MARLEY in the first five text units and JACOB MARLEY from the
    sixth on:

    ```{python}
    import tempfile
    from pathlib import Path

    import polars as pl

    output = Path(tempfile.mkdtemp())
    ec.to_graphrag(ec.christmas_carol(text_units=True), output)

    marley = ["JACOB MARLEY", "MARLEY"]
    pl.read_parquet(output / "entities.parquet").filter(pl.col("title").is_in(marley)).select(
        "title", "frequency", "degree", pl.col("text_unit_ids").list.join(", ")
    )
    ```

    Reading the tables back and merging the two keeps both descriptions and every text unit,
    and adds up the frequencies and the weights of the edges they share. Writing the tables
    back over GraphRAG's, with its text units in `tables=`, gives the entity its new degree,
    and the text units its id in place of MARLEY's:

    ```{python}
    graph, rest = ec.from_graphrag(output)
    graph.merge_nodes(
        marley,
        combine={
            "description": "append",
            "descriptions": "union",
            "text_unit_ids": "union",
            "frequency": "sum",
            "weight": "sum",
        },
    )
    ec.to_graphrag(graph, output, tables=rest)

    pl.read_parquet(output / "entities.parquet").filter(pl.col("title").is_in(marley)).select(
        "title", "frequency", "degree", pl.col("text_unit_ids").list.sort().list.join(", ")
    )
    ```

    Scrooge's edges to the two names, of weights 74 and 37, are now one of 111, the strongest
    in the book, where before it was his edge to the GHOST, of 79:

    ```{python}
    relationships = pl.read_parquet(output / "relationships.parquet")
    scrooge = (pl.col("source") == "SCROOGE") | (pl.col("target") == "SCROOGE")
    relationships.filter(scrooge).sort(
        "weight", "source", "target", descending=[True, False, False]
    ).select("source", "target", "weight").head(3)
    ```
    """
    if not isinstance(graph, Graph):
        raise TypeError(f"graph must be a Graph; got {type(graph).__name__}")
    given: dict[str, pl.DataFrame] = {}
    for name, table in (tables or {}).items():
        if not isinstance(name, str) or not name or Path(name).name != name or name in (".", ".."):
            raise ValueError(f"table names must be file names, without a directory; got {name!r}")
        if name in ("entities", "relationships"):
            raise ValueError(f"tables= can't have an {name!r} table, which is made from the graph")
        given[name] = _polars_table(table, name)

    def is_unit(attrs: dict) -> bool:
        return text_unit_type in (labels_of(attrs.get("type")) or [])

    nodes = _nodes_of(graph)
    keys = _node_keys(nodes)
    entities = [(nid, attrs) for nid, _, attrs in nodes if not is_unit(attrs)]
    units = [(nid, attrs) for nid, _, attrs in nodes if is_unit(attrs)]
    if units and "text_units" in given:
        raise ValueError(
            f"the graph has {text_unit_type} nodes and tables= has a 'text_units' table, and "
            "only one can be written"
        )
    entity_nodes = {nid for nid, _ in entities}
    edges = []
    for eid, _, _ in sorted(graph._graph.edges()):
        edge = graph.get_edge(eid)
        if edge.source in entity_nodes and edge.target in entity_nodes:
            edges.append((eid, edge))

    def unique(ids: list[str], what: str) -> list[str]:
        if len(set(ids)) < len(ids):
            seen: set[str] = set()
            dupe = next(i for i in ids if i in seen or seen.add(i))
            raise ValueError(f"two {what} have the id {dupe!r} (their 'file_id')")
        return ids

    titles = [keys[nid] for nid, _ in entities]
    entity_rows = [attrs for _, attrs in entities]
    entity_ids = unique(
        [_graphrag_id(attrs, f"entity:{title}") for title, attrs in zip(titles, entity_rows)],
        "entities",
    )
    ends = [(keys[edge.source], keys[edge.target]) for _, edge in edges]
    edge_rows = [dict(edge.attributes or {}) for _, edge in edges]
    relationship_ids = unique(
        [
            _graphrag_id(attrs, f"relationship:{source}:{target}:{eid}")
            for (eid, _), (source, target), attrs in zip(edges, ends, edge_rows)
        ],
        "relationships",
    )
    degree = _graphrag_degrees(ends, titles)

    entity_units = [_graphrag_ids(attrs.get("text_unit_ids")) for attrs in entity_rows]
    frequency = []
    for attrs, found_in in zip(entity_rows, entity_units):
        value = attrs.get("frequency")
        usable = isinstance(value, int) and not isinstance(value, bool)
        frequency.append(value if usable else len(found_in))
    out = {
        "entities": _graphrag_frame(
            "entities",
            {
                "id": entity_ids,
                "human_readable_id": _graphrag_readable_ids(entity_rows),
                "title": titles,
                "type": [(labels_of(attrs.get("type")) or [None])[0] for attrs in entity_rows],
                "description": [_graphrag_text(attrs.get("description")) for attrs in entity_rows],
                "text_unit_ids": entity_units,
                "frequency": frequency,
                "degree": [degree[title] for title in titles],
            },
            entity_rows,
        )
    }

    weights = []
    for (_, edge), attrs in zip(edges, edge_rows):
        weight = edge.weight if edge.weight is not None else attrs.get("weight")
        weights.append(float(weight) if _is_number(weight) else 1.0)
    relationship_units = [_graphrag_ids(attrs.get("text_unit_ids")) for attrs in edge_rows]
    out["relationships"] = _graphrag_frame(
        "relationships",
        {
            "id": relationship_ids,
            "human_readable_id": _graphrag_readable_ids(edge_rows),
            "source": [source for source, _ in ends],
            "target": [target for _, target in ends],
            "description": [_graphrag_text(attrs.get("description")) for attrs in edge_rows],
            "weight": weights,
            "combined_degree": [degree[source] + degree[target] for source, target in ends],
            "text_unit_ids": relationship_units,
        },
        edge_rows,
    )

    # Each text unit's entities and relationships, gathered as GraphRAG gathers them
    found: dict[str, tuple[list[str], list[str]]] = {}
    for ids, kind in ((entity_ids, 0), (relationship_ids, 1)):
        for row_id, unit_ids in zip(ids, entity_units if kind == 0 else relationship_units):
            for unit_id in unit_ids:
                found.setdefault(unit_id, ([], []))[kind].append(row_id)

    if units:
        unit_rows = [{k: v for k, v in attrs.items() if k != "type"} for _, attrs in units]
        unit_ids = [keys[nid] for nid, _ in units]
        n_tokens = [attrs.get("n_tokens") for attrs in unit_rows]
        n_tokens = [v if isinstance(v, int) and not isinstance(v, bool) else None for v in n_tokens]
        documents = [attrs.get("document_id") for attrs in unit_rows]
        out["text_units"] = _graphrag_frame(
            "text_units",
            {
                "id": unit_ids,
                "human_readable_id": _graphrag_readable_ids(unit_rows),
                "text": [_graphrag_text(attrs.get("text")) for attrs in unit_rows],
                "n_tokens": n_tokens,
                "document_id": [None if v is None else str(v) for v in documents],
                "entity_ids": [found.get(u, ([], []))[0] for u in unit_ids],
                "relationship_ids": [found.get(u, ([], []))[1] for u in unit_ids],
                "covariate_ids": [_graphrag_ids(a.get("covariate_ids")) for a in unit_rows],
            },
            unit_rows,
        )
    elif "text_units" in given:
        table = given["text_units"]
        if "id" not in table.columns:
            raise ValueError("the text_units table has no 'id' column")
        unit_ids = [None if v is None else str(v) for v in table["id"].to_list()]
        list_type = pl.List(pl.String)
        given["text_units"] = table.with_columns(
            pl.Series("entity_ids", [found.get(u, ([], []))[0] for u in unit_ids], list_type),
            pl.Series("relationship_ids", [found.get(u, ([], []))[1] for u in unit_ids], list_type),
        )
    out.update(given)

    if output is not None:
        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        for name, table in out.items():
            table.write_parquet(folder / f"{name}.parquet")
    return out


# The directory that save_kg() writes: its manifest's name, format and version, and the
# tables it makes itself
_KG_MANIFEST = "manifest.json"
_KG_FORMAT = "edgecase-kg"
_KG_VERSION = 1
_KG_TABLES = ("nodes", "edges", "communities", "reports")


def _kg_table_name(name: Any) -> bool:
    """Whether `name` can name a table of a saved graph: a file name, without a directory."""
    return (
        isinstance(name, str) and bool(name) and Path(name).name == name and name not in (".", "..")
    )


def _kg_count(value: Any) -> bool:
    """Whether `value` is an integer of at least 0 (and not a bool)."""
    return _is_count(value) and value >= 0


def _kg_vectors(filepath: Path) -> dict[str, Optional[int]]:
    """The vector columns of a table `to_parquet()` wrote, with their lengths (`None` where the
    vectors' lengths differ)."""
    named = set(_parquet_settings(filepath).get("vectors", []))
    return {
        name: dtype.size if isinstance(dtype, pl.Array) else None
        for name, dtype in pl.read_parquet_schema(filepath).items()
        if name in named or _vectors.is_vector_dtype(dtype)
    }


def _kg_manifest(folder: Path) -> dict:
    """The manifest of a directory `save_kg()` wrote, checked."""
    filepath = folder / _KG_MANIFEST
    if not filepath.is_file():
        raise FileNotFoundError(
            f"{str(folder)!r} has no {_KG_MANIFEST}, so it isn't a directory save_kg() wrote"
        )
    try:
        manifest = json.loads(filepath.read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"{str(filepath)!r} isn't valid JSON: {error}") from None
    if not isinstance(manifest, dict) or manifest.get("format") != _KG_FORMAT:
        raise ValueError(f"{str(filepath)!r} isn't a manifest that save_kg() wrote")
    version = manifest.get("version")
    if not _kg_count(version) or version > _KG_VERSION:
        raise ValueError(
            f"{str(filepath)!r} has format version {version!r}, and this version of EdgeCase "
            f"reads versions up to {_KG_VERSION}"
        )
    tables = manifest.get("tables")
    if (
        not isinstance(tables, dict)
        or "nodes" not in tables
        or "edges" not in tables
        or not all(_kg_table_name(name) and _kg_count(rows) for name, rows in tables.items())
    ):
        raise ValueError(f"{str(filepath)!r} doesn't list the tables as save_kg() does")
    name = manifest.get("graph_name")
    if (
        not isinstance(manifest.get("directed"), bool)
        or not isinstance(manifest.get("weighted"), bool)
        or not (name is None or isinstance(name, str))
    ):
        raise ValueError(
            f"{str(filepath)!r} doesn't give the graph's direction, weighting and name as "
            "save_kg() does"
        )
    return manifest


def save_kg(
    graph: Graph,
    path: Union[str, Path],
    reports: Any = None,
    tables: Optional[Mapping] = None,
    overwrite: bool = False,
) -> dict:
    """
    Save a knowledge graph, with its communities and their reports, to a directory.

    ![Save a knowledge graph](../assets/graphs/save-kg.light.svg){.lightbox fig-alt="Before: four people from A Christmas Carol, Marley HAUNTS Scrooge, Scrooge EMPLOYS Bob and Bob FATHER_OF Tim, in two communities drawn as accent regions: Marley and Scrooge, and Bob and Tim. After save_kg() with a report on each community, the directory carol/ lists its files: manifest.json, nodes.parquet with 4 rows, edges.parquet with 3 rows, and, in the accent color, communities.parquet with 2 rows and reports.parquet with 2 rows." width="100%"}

    A knowledge graph built for GraphRAG is more than its nodes and edges. Its entities have
    embeddings, its communities have been found, and a language model has written a report on
    each of them, which took time and cost money. `save_kg()` keeps all of it together in one
    directory of Parquet files, which `load_kg()` reads back:

    - `nodes.parquet` and `edges.parquet` are the node and edge tables `to_parquet()` writes, so
      the nodes' vectors and the community each is in at each level (their `communities`
      attribute, from `cmty_leiden_hierarchical()` or `from_graphrag()`) come back with them.
    - `communities.parquet` has a row per community, made from the nodes' `communities`, with the
      columns of the table `cmty_leiden_hierarchical()` returns: `community`, `level`, `parent`,
      `children`, `node_ids`, `edge_ids` and `size`. It's written when a node has communities.
    - `reports.parquet` is `reports=`, as it's given.
    - every table in `tables=` (the text units the entities were found in, say) is written as
      `<name>.parquet`.
    - `manifest.json` says what the directory holds: the format and its version, the version of
      EdgeCase that wrote it, the graph's name, whether it's directed and weighted, each table
      with its number of rows, and the nodes' and edges' vectors with their lengths.

    Each table is an ordinary Parquet file, so Polars, pandas, DuckDB and the like can read it
    without EdgeCase.

    Parameters
    ----------
    graph
        The graph to save.
    path
        The directory to save it in, which is created if it doesn't exist.
    reports
        The reports on the communities: a table with `community` and `full_content` columns, as
        `Graph.summarize_communities()` returns and GraphRAG's `community_reports` has (as a
        Polars or pandas DataFrame), or a dict from community to text. Default is `None`, for no
        reports.
    tables
        Other tables to save, as a dict from name to a Polars or pandas DataFrame. The names
        `nodes`, `edges`, `communities` and `reports` are taken. Default is `None`, for none.
    overwrite
        Whether to save into a directory that isn't empty. The files of the graph saved there
        before are replaced, or removed if this graph doesn't have them, and no other file is
        touched. Default is `False`, which raises an error if the directory isn't empty.

    Returns
    -------
    dict
        The manifest, as written to `manifest.json`.

    Raises
    ------
    FileExistsError
        If `path` is a directory that isn't empty and `overwrite=` is `False`, or is a file.
    ValueError
        If a name in `tables=` is taken or isn't a file name, `reports=` lacks a `community` or
        `full_content` column or has two reports on a community, or the nodes' communities
        don't form a hierarchy.
    TypeError
        If `graph` isn't a `Graph`, a table isn't a Polars or pandas DataFrame, or a report or a
        community isn't what it should be.

    See Also
    --------
    load_kg : Load a knowledge graph saved with `save_kg()`.
    to_parquet : Write a graph as typed node and edge tables.
    to_graphrag : Write a graph as Microsoft GraphRAG's output tables.
    Graph.summarize_communities : Write a report on each community with a language model.

    Notes
    -----
    The graph's data is saved, but not its history: the steps in `Graph.steps` and the
    computations behind computed attributes aren't, and `load_kg()` gives a graph whose one
    step is the load. Reports are saved as they're given, so they aren't checked against the
    graph's communities. Saving needs Polars 1.30 or later to keep the types of attributes
    written as JSON (see `to_parquet()`).

    Examples
    --------
    Here four people from *A Christmas Carol* fall into two communities, Scrooge with Marley and
    the Cratchits, and a language model has written a report on each (two lines stand in for
    its reports):

    ```{python}
    import json
    import tempfile
    from pathlib import Path

    import edgecase as ec

    carol = ec.from_triples(
        [
            ("Marley", "HAUNTS", "Scrooge"),
            ("Scrooge", "EMPLOYS", "Bob Cratchit"),
            ("Bob Cratchit", "FATHER_OF", "Tiny Tim"),
        ],
        directed=False,
    )
    carol.cmty_leiden_hierarchical(seed=1)
    reports = {0: "Scrooge and his late partner.", 1: "The Cratchits."}

    folder = Path(tempfile.mkdtemp()) / "carol"
    manifest = ec.save_kg(carol, folder, reports=reports)

    sorted(file.name for file in folder.iterdir())
    ```

    The manifest lists the tables, with their numbers of rows:

    ```{python}
    print(json.dumps(manifest["tables"]))
    ```

    ### Keeping the embeddings with the graph

    Embedding thousands of descriptions takes a while, so the vectors are worth keeping. They
    go into the node table as columns of numbers, and the manifest gives their lengths, which
    a vector store needs before it reads them:

    ```{python}
    carol.set_node_vectors(
        "embedding",
        [[0.9, 0.1, 0.0], [0.8, 0.3, 0.1], [0.1, 0.9, 0.2], [0.0, 0.8, 0.5]],
    )
    manifest = ec.save_kg(carol, folder, reports=reports, overwrite=True)

    manifest["vectors"]
    ```
    """
    if not isinstance(graph, Graph):
        raise TypeError(f"graph must be a Graph; got {type(graph).__name__}")
    folder = Path(path)
    given: dict[str, pl.DataFrame] = {}
    for name, table in (tables or {}).items():
        if not _kg_table_name(name):
            raise ValueError(f"table names must be file names, without a directory; got {name!r}")
        if name.lower() in _KG_TABLES:
            raise ValueError(
                f"tables= can't have a {name!r} table, since save_kg() writes {name.lower()!r}"
            )
        given[name] = _polars_table(table, name)
    report_table = None
    if reports is not None:
        texts = _report_texts(reports)
        if isinstance(reports, Mapping):
            report_table = pl.DataFrame(
                {
                    "community": list(texts),
                    "full_content": [report.content for report in texts.values()],
                },
                schema={"community": pl.Int64, "full_content": pl.String},
            )
        else:
            report_table = _polars_table(reports, "reports")
    communities = graph._communities_table()
    if communities.is_empty():
        communities = None

    old: list[str] = []
    if folder.exists() and not folder.is_dir():
        raise FileExistsError(f"{str(folder)!r} is a file, not a directory")
    if folder.exists() and any(folder.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"{str(folder)!r} isn't empty; use overwrite=True to save over the graph in it"
            )
        try:
            old = list(_kg_manifest(folder)["tables"])
        except (FileNotFoundError, ValueError):
            old = []
    folder.mkdir(parents=True, exist_ok=True)

    to_parquet(graph, folder / "nodes.parquet", folder / "edges.parquet")
    counts = {"nodes": graph.count_nodes(), "edges": graph.count_edges()}
    for name, table in [("communities", communities), ("reports", report_table), *given.items()]:
        if table is not None:
            table.write_parquet(folder / f"{name}.parquet")
            counts[name] = table.height
    from edgecase import __version__

    manifest = {
        "format": _KG_FORMAT,
        "version": _KG_VERSION,
        "edgecase": __version__,
        "graph_name": graph.get_graph_name(),
        "directed": graph.is_directed(),
        "weighted": graph.is_weighted(),
        "tables": counts,
        "vectors": {
            "nodes": _kg_vectors(folder / "nodes.parquet"),
            "edges": _kg_vectors(folder / "edges.parquet"),
        },
    }
    (folder / _KG_MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for name in old:
        if name not in counts:
            (folder / f"{name}.parquet").unlink(missing_ok=True)
    return manifest


def load_kg(path: Union[str, Path]) -> tuple[Graph, dict[str, pl.DataFrame]]:
    """
    Load a knowledge graph saved with `save_kg()`, with its communities and their reports.

    ![Load a knowledge graph](../assets/graphs/load-kg.light.svg){.lightbox fig-alt="Before: the directory carol/ that save_kg() wrote, listing manifest.json, nodes.parquet with 4 rows, edges.parquet with 3 rows, and, in the accent color, communities.parquet with 2 rows and reports.parquet with 2 rows. After load_kg(), the graph of four people from A Christmas Carol, Marley HAUNTS Scrooge, Scrooge EMPLOYS Bob and Bob FATHER_OF Tim, back in its two communities, drawn as accent regions: Marley and Scrooge, and Bob and Tim." width="100%"}

    `load_kg()` reads the directory that `save_kg()` wrote. The graph comes back as it was
    saved, with the same node and edge IDs, its attributes and vectors, and the communities its
    nodes are in, so `Graph.retrieve()`, `Graph.community_context()` and the like work on it
    straight away. The other tables come back beside it, by name: `communities` (when the nodes
    have communities), `reports` (when there were reports) and the tables given in `tables=`.

    The manifest is checked first, and each table against the number of rows it gives, so a
    directory that isn't one `save_kg()` wrote, or that has been changed since, is an error
    rather than a graph with something missing.

    Parameters
    ----------
    path
        The directory `save_kg()` wrote.

    Returns
    -------
    tuple[Graph, dict[str, pl.DataFrame]]
        The graph, and its other tables by name, in the order they were saved.

    Raises
    ------
    FileNotFoundError
        If the directory has no `manifest.json`, or lacks a table the manifest lists.
    ValueError
        If the manifest isn't one `save_kg()` wrote, or is from a later version of the format,
        or a table doesn't have the number of rows it gives.

    See Also
    --------
    save_kg : Save a knowledge graph, with its communities and their reports, to a directory.
    from_parquet : Create a graph from Parquet files of a node table and an edge table.
    from_graphrag : Create a graph from GraphRAG's output tables.

    Examples
    --------
    A graph saved with its communities and a report on each comes back with them. Here are four
    people from *A Christmas Carol* in two communities:

    ```{python}
    import tempfile
    from pathlib import Path

    import edgecase as ec

    carol = ec.from_triples(
        [
            ("Marley", "HAUNTS", "Scrooge"),
            ("Scrooge", "EMPLOYS", "Bob Cratchit"),
            ("Bob Cratchit", "FATHER_OF", "Tiny Tim"),
        ],
        directed=False,
    )
    carol.cmty_leiden_hierarchical(seed=1)
    reports = {0: "Scrooge and his late partner.", 1: "The Cratchits."}

    folder = Path(tempfile.mkdtemp()) / "carol"
    ec.save_kg(carol, folder, reports=reports)

    graph, tables = ec.load_kg(folder)
    graph.get_node_df()
    ```

    The communities table gives each community's members and the edges among them:

    ```{python}
    tables["communities"]
    ```

    The reports go to the methods that take `reports=`, as when they were written. Retrieving
    Tiny Tim's community puts the report on the Cratchits ahead of what the graph says of them:

    ```{python}
    found = graph.retrieve("Tiny Tim", method="community", reports=tables["reports"])
    print(found.to_context("triples"))
    ```

    ### Serving a saved graph to an agent

    The MCP server reads a saved graph, with its reports, from the command line, so an agent
    can query a graph built once:

    ```bash
    python -m edgecase.integrations.mcp --kg carol
    ```
    """
    folder = Path(path)
    manifest = _kg_manifest(folder)
    files = {name: folder / f"{name}.parquet" for name in manifest["tables"]}
    for name, filepath in files.items():
        if not filepath.is_file():
            raise FileNotFoundError(
                f"{str(folder)!r} has no {filepath.name}, which its manifest lists"
            )
    found = {}
    for name, filepath in files.items():
        found[name] = pl.read_parquet(filepath)
        if found[name].height != manifest["tables"][name]:
            raise ValueError(
                f"{filepath.name} has {found[name].height} rows, but the manifest says "
                f"{manifest['tables'][name]}, so it was changed after save_kg() wrote it"
            )
    node_settings = _parquet_settings(files["nodes"])
    edge_settings = _parquet_settings(files["edges"])
    graph = _from_tables(
        found.pop("nodes"),
        found.pop("edges"),
        node_settings.get("json", []),
        edge_settings.get("json", []),
        manifest["directed"],
        manifest["weighted"],
        manifest["graph_name"],
        _code("load_kg", path),
        node_vectors=node_settings.get("vectors", []),
        edge_vectors=edge_settings.get("vectors", []),
    )
    return graph, found


__all__ = [
    "from_matrix_market",
    "from_graphml",
    "to_graphml",
    "from_gml",
    "to_gml",
    "from_sif",
    "to_sif",
    "from_tsv_edge_list",
    "to_tsv_edge_list",
    "from_gexf",
    "to_gexf",
    "from_node_link",
    "to_node_link",
    "from_cytoscape",
    "to_cytoscape",
    "from_parquet",
    "from_csv",
    "to_parquet",
    "from_pajek",
    "to_pajek",
    "from_leda",
    "to_leda",
    "to_latex",
    "to_latex_raw",
    "from_graph6",
    "to_graph6",
    "from_sparse6",
    "to_sparse6",
    "to_numpy_array",
    "from_numpy_array",
    "from_biadjacency_matrix",
    "to_scipy_sparse_array",
    "from_scipy_sparse_array",
    "to_pandas_adjacency",
    "from_pandas_adjacency",
    "to_pandas_edgelist",
    "from_pandas_edgelist",
    "to_adjlist",
    "from_adjlist",
    "to_multiline_adjlist",
    "from_multiline_adjlist",
    "to_adjacency_data",
    "from_adjacency_data",
    "to_tree_data",
    "from_tree_data",
    "to_dict_of_dicts",
    "from_dict_of_dicts",
    "to_dict_of_lists",
    "from_dict_of_lists",
    "to_cypher",
    "from_cypher",
    "to_dot",
    "from_dot",
    "from_triples",
    "from_graph_documents",
    "from_graphrag",
    "to_graphrag",
    "save_kg",
    "load_kg",
]

check_module(__name__)
