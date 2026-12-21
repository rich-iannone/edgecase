from typing import Optional, Sequence, Union

from edgecase import _core as _ec
from edgecase._arguments import check_module
from edgecase.graph import Graph


def to_adjacency_matrix(graph: Graph, nonedge: float = 0.0) -> tuple[list[list[float]], list[int]]:
    """Convert an EdgeCase Graph to an adjacency matrix.

    Returns an adjacency matrix representation of the graph along with the node IDs in the order
    they appear in the matrix. The matrix value at position `[i][j]` represents the edge weight from
    node i to node j (or `1.0` for unweighted graphs), or the `nonedge=` value if no edge exists.

    Parameters
    ----------
    graph
        The EdgeCase Graph object to convert.
    nonedge
        Value to use for non-edges in the matrix. Common choices are: (1) `0.0` (the default) for a
        standard adjacency matrix, (2) `float('inf')` for distance/shortest path algorithms, and (3)
        `-1` for algorithms that need to distinguish non-edges.

    Returns
    -------
    tuple[list[list[float]], list[int]]
        A tuple containing: (1) a matrix as a 2D list where `matrix[i][j]` is the edge weight from
        node i to j, and (2) node_ids comprising a list of node IDs in the order they appear in the
        matrix.

    See Also
    --------
    from_adjacency_matrix : Build a graph from a square matrix of weights.
    to_numpy_array : Convert a graph to a NumPy adjacency array.
    to_scipy_sparse_array : Convert a graph to a SciPy sparse adjacency matrix.

    Notes
    -----
    - for undirected graphs, the matrix is symmetric
    - for directed graphs, `matrix[i][j]` represents edge from i to j
    - self-loops appear on the diagonal
    - the rows and columns follow the returned `node_ids`, which aren't in sorted order

    Examples
    --------
    The rows and columns follow the node IDs returned with the matrix, which aren't in sorted
    order, so they're the way to put labels on the rows. Here are the land masses of Königsberg:

    ```{python}
    import edgecase as ec

    konigsberg = ec.konigsberg()
    matrix, node_ids = ec.to_adjacency_matrix(konigsberg)

    labels = [konigsberg.get_label_from_id(i) for i in node_ids]
    for label, row in zip(labels, matrix):
        print(f"{label:>10}", row)
    ```

    A matrix has one cell for each pair, so it can't hold parallel edges. Kneiphof has two bridges
    to each bank, but each pair's cell holds a single `1.0`, so the seven bridges become five edges.

    With `nonedge=float("inf")`, a pair without an edge reads as infinitely far apart rather than
    0, as shortest-path code expects. Here is the South Bank's row:

    ```{python}
    far, node_ids = ec.to_adjacency_matrix(konigsberg, nonedge=float("inf"))

    far[node_ids.index(konigsberg.get_id_from_label("South Bank"))]
    ```
    """
    matrix, node_ids = _ec.to_adjacency_matrix(graph._graph, None, nonedge)
    return matrix, node_ids


def from_adjacency_matrix(
    matrix: Sequence[Sequence[float]],
    directed: bool = False,
    weighted: Optional[bool] = None,
    node_labels: Optional[Sequence[Union[str, int]]] = None,
):
    """Create an EdgeCase Graph from an adjacency matrix.

    Constructs a graph from a 2D matrix where non-zero values indicate edges. The value at
    `matrix[i][j]` becomes the edge weight from node i to node j.

    Parameters
    ----------
    matrix
        A square 2D matrix (list of lists, numpy array, etc.) where: (1) non-zero values indicate
        edges, (2) the value becomes the edge weight (for weighted graphs), and (3) `matrix[i][j]`
        represents an edge from node i to node j.
    directed
        If `True`, create a directed graph. If `False`, only the upper triangle is used for edge
        creation (lower triangle is ignored).
    weighted
        If `True`, use matrix values as edge weights. If `False`, all edges have weight `1.0`. If
        `None` (the default), auto-detect as weighted if any non-zero value is not equal to `1.0`.
    node_labels
        Labels for the nodes. If provided, must have length equal to the matrix dimension. If
        `None`, nodes are labeled `"0"`, `"1"`, `"2"`, etc.

    Returns
    -------
    Graph
        A new EdgeCase Graph constructed from the matrix.

    Raises
    ------
    ValueError
        If the matrix is not square, or if node_labels length doesn't match the matrix dimension.

    See Also
    --------
    to_adjacency_matrix : Convert a graph to a square matrix, with its node order.
    from_numpy_array : Build a graph from a NumPy adjacency array.
    from_scipy_sparse_array : Build a graph from a SciPy sparse matrix.

    Notes
    -----
    - for undirected graphs, only the upper triangle of the matrix is used
    - zero values are treated as non-edges
    - the diagonal represents self-loops
    - works with numpy arrays (they are converted to lists internally)

    Examples
    --------
    Values other than 0 and 1 make the graph weighted. In an undirected graph only the upper
    triangle is read, so the lower one can be left empty:

    ```{python}
    import edgecase as ec

    km = [
        [0, 26, 50],
        [0, 0, 33],
        [0, 0, 0],
    ]
    towns = ["Harwick", "Lowmoor", "Penstone"]
    roads = ec.from_adjacency_matrix(km, node_labels=towns)

    print(roads.is_weighted(), roads.get_edges_str_repr(use_labels=True))
    roads.get_edge_df()["weight"].to_list()
    ```

    A matrix from `to_adjacency_matrix()` comes back with its node labels taken from the node IDs
    returned with it. Everything else is lost: the attributes, and any parallel edges, so
    Königsberg's seven bridges come back as five:

    ```{python}
    konigsberg = ec.konigsberg()
    matrix, node_ids = ec.to_adjacency_matrix(konigsberg)
    labels = [konigsberg.get_label_from_id(i) for i in node_ids]

    copy = ec.from_adjacency_matrix(matrix, node_labels=labels)

    print(copy.count_nodes(), copy.count_edges())
    copy.get_node_df().columns
    ```
    """
    # Convert to list of lists if needed (e.g., numpy array)
    matrix_list = [list(row) for row in matrix]

    # Convert node_labels to list of strings if provided
    labels_list = None
    if node_labels is not None:
        labels_list = [str(label) for label in node_labels]

    # Call the Rust function (signature: matrix, node_labels, directed, weighted)
    rust_graph = _ec.from_adjacency_matrix(matrix_list, labels_list, directed, weighted)

    # Wrap in Python Graph
    graph = Graph._from_rust(rust_graph)

    return graph


__all__ = ["to_adjacency_matrix", "from_adjacency_matrix"]

check_module(__name__)
