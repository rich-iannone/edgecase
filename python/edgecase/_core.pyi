"""
Type stubs for the Rust extension, for the classes that are part of the public API.

The rest of `_core` is internal: the Python modules wrap it, so it's typed as `Any` here.
`Vector`'s docstring is the one Rust gives it (`src/vectors.rs`); a test checks they match.
"""

from typing import Any, Iterable, Iterator, SupportsFloat, overload

class Vector:
    """
    A fixed list of numbers, such as an embedding of a node's description.

    `Graph.set_node_vectors()` gives nodes a `Vector` each, from a matrix or a dict, and
    `vector_search()`, `add_knn_edges()` and `find_duplicate_nodes(method="vector")` compare them.
    A `Vector` can also be made from any sequence of numbers (a list, a tuple, a 1-D NumPy array)
    and given to a node like any other attribute value.

    The numbers are kept as 32-bit floats, as embedding models write them, so a vector takes half
    the memory of a list of Python floats; reading one back gives the shortest decimal for each
    float, so `0.1` comes back as `0.1`. A `Vector` can't be changed once made.

    It's an ordinary attribute value, so it goes wherever attributes go: into subgraphs, through
    merges and upserts, out to NetworkX and igraph, and into Parquet files and back. In a
    DataFrame, vectors are an `Array(Float32, n)` column, and that's the column type that comes
    into a graph as vectors. Text formats (node-link JSON, GraphML, GEXF, Cypher) write a vector
    as a list of numbers.

    Its length is `len()`, it takes indexes and slices (a slice is a list), and two vectors with
    the same numbers are equal and hash alike. `tolist()` gives the numbers as a list, and
    `numpy.asarray()` as a `float32` array.

    Parameters
    ----------
    values
        The numbers: an iterable of ints and floats, or another `Vector`. There must be at least
        one, and each must be finite and within the range of a 32-bit float.

    Raises
    ------
    TypeError
        If `values` isn't an iterable of numbers (a string, say).
    ValueError
        If `values` is empty, or holds NaN, an infinity or a number too large for a 32-bit float.

    See Also
    --------
    Graph.set_node_vectors : Give nodes vectors, such as embeddings of their descriptions.
    Graph.vector_search : Find the nodes whose vectors are nearest a query.
    Graph.add_knn_edges : Join each node to the nodes whose vectors are nearest its own.

    Examples
    --------
    ```{python}
    import edgecase as ec

    v = ec.Vector([0.1, 0.2, 0.3])
    v
    ```

    It works like a short list that can't change:

    ```{python}
    len(v), v[0], v[1:], v.tolist()
    ```

    A vector is an attribute value, so a node can hold one under any name:

    ```{python}
    carol = ec.Graph().add_node("Scrooge", embedding=v)
    carol.get_node("Scrooge").attributes
    ```

    Long vectors show their first and last numbers:

    ```{python}
    ec.Vector(range(384))
    ```
    """

    def __init__(self, values: Vector | Iterable[SupportsFloat]) -> None: ...
    def __len__(self) -> int: ...
    @overload
    def __getitem__(self, index: int) -> float: ...
    @overload
    def __getitem__(self, index: slice) -> list[float]: ...
    def __iter__(self) -> Iterator[float]: ...
    def __eq__(self, other: object) -> bool: ...
    def __ne__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...
    def tolist(self) -> list[float]:
        """The values as a list of Python floats."""
    def __array__(self, dtype: Any = None, copy: bool | None = None) -> Any: ...

def __getattr__(name: str) -> Any: ...
