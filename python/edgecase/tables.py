from typing import TYPE_CHECKING, Optional

import polars as pl

from edgecase._arguments import check_module
from edgecase.graph import Graph

# Great Tables is imported when a table is made, as it takes longer to import than EdgeCase
if TYPE_CHECKING:
    from great_tables import GT

# the centrality measures, with their column labels
_MEASURES = {"degree": "Degree", "betweenness": "Betweenness", "pagerank": "PageRank"}

# the rows of the summary: row group, statistic, and decimals (0 for a count)
_SUMMARY_ROWS = [
    ("Size", "Nodes", 0),
    ("Size", "Edges", 0),
    ("Structure", "Density", 3),
    ("Structure", "Mean degree", 2),
    ("Structure", "Clustering", 3),
    ("Structure", "Components", 0),
]
_CENTRALITY_ROWS = [
    ("Centrality", "Highest degree", 0),
    ("Centrality", "Highest betweenness", 3),
    ("Centrality", "Highest PageRank", 3),
]


def _scores(graph: Graph, measure: str) -> dict[int, float]:
    """A centrality measure of every node, keyed by node ID."""
    if measure == "degree":
        return graph.degrees(return_dict=True)
    if measure == "betweenness":
        return graph.betweenness_centrality(return_dict=True)
    return graph.pagerank(return_dict=True)


def _statistics(graph: Graph, include_centrality: bool) -> list[Optional[float]]:
    """The values of the summary's rows, in order."""
    values = [
        graph.count_nodes(),
        graph.count_edges(),
        graph.density(),
        graph.average_degree(),
        graph.average_clustering_coefficient(),
        graph.count_weakly_connected_components(),
    ]
    if include_centrality:
        for measure in _MEASURES:
            scores = _scores(graph, measure)
            values.append(max(scores.values()) if scores else None)
    return values


def _format(table: "GT", rows: list[tuple[str, str, int]]) -> "GT":
    """Format each row with its own number of decimals."""
    for decimals in sorted({decimals for _, _, decimals in rows}):
        indices = [i for i, row in enumerate(rows) if row[2] == decimals]
        if decimals == 0:
            table = table.fmt_integer(rows=indices)
        else:
            table = table.fmt_number(rows=indices, decimals=decimals)
    return table.sub_missing()


def tbl_network_summary(
    graph: Graph,
    by: Optional[str] = None,
    include_centrality: bool = True,
) -> "GT":
    """
    Create a publication-ready summary table of network statistics.

    The table has a row for each statistic, in three groups: the size of the network (nodes and
    edges), its structure (density, mean degree, mean clustering coefficient and number of
    connected components), and the highest centrality of any node (degree, betweenness and
    PageRank). With `by=`, it gains a column for each value of a node attribute, describing the
    nodes with that value and the edges among them.

    The statistics are those of `density()`, `average_degree()`,
    `average_clustering_coefficient()` and `count_weakly_connected_components()`, so a directed
    graph's components are its weakly connected ones. The centralities are those of `degrees()`,
    `betweenness_centrality()` and `pagerank()`, with their defaults. The graph isn't modified.

    Parameters
    ----------
    graph
        The graph to summarize.
    by
        A node attribute to group the nodes by. Each of its values gets a column, in sorted
        order, after the column for the whole network. Nodes without a value count only in the
        whole network's column.
    include_centrality
        Whether to include the rows of centrality measures.

    Returns
    -------
    GT
        A Great Tables table, which renders in a notebook and can be styled further or saved
        with the `great_tables` methods.

    Raises
    ------
    ValueError
        If `by` isn't a node attribute of `graph`.

    See Also
    --------
    tbl_centrality : The nodes ranked by their centrality.
    Graph.density : The density, one of the statistics.
    Graph.subgraph : The subgraph each `by=` column describes.

    Examples
    --------
    The summary of a small graph, two triangles joined by an edge:

    ```{python}
    import edgecase as ec

    graph = ec.Graph.from_edges([
        ("A", "B"), ("B", "C"), ("C", "A"),
        ("C", "D"),
        ("D", "E"), ("E", "F"), ("F", "D"),
    ])

    ec.tbl_network_summary(graph)
    ```

    The clustering coefficient is 1 for the four nodes that are only in a triangle, and 1/3 for
    C and D, whose bridge leads to a neighbor outside their triangle: a mean of 0.778.

    ### Comparing the two factions of a karate club

    Zachary's karate club split in two, and the `faction` node attribute records the side each
    member joined. With `by="faction"`, each faction gets a column describing its members and
    the friendships among them:

    ```{python}
    ec.tbl_network_summary(ec.karate_club(), by="faction")
    ```

    The two factions hold 68 of the club's 78 friendships, so only 10 cross between them, and
    friends of a member are more often friends of each other within a faction than in the club
    as a whole: the clustering is 0.720 and 0.652, against 0.571.
    """
    node_df = graph.get_node_df()
    if by is not None and by not in node_df.columns:
        raise ValueError(f"{by!r} isn't a node attribute; the attributes are {node_df.columns}")

    from great_tables import GT

    rows = _SUMMARY_ROWS + (_CENTRALITY_ROWS if include_centrality else [])
    data = {
        "group": [group for group, _, _ in rows],
        "statistic": [statistic for _, statistic, _ in rows],
        "network": _statistics(graph, include_centrality),
    }
    labels = {"network": "Network"}
    if by is not None:
        values = node_df.get_column(by).drop_nulls().unique().sort().to_list()
        for i, value in enumerate(values):
            ids = node_df.filter(pl.col(by) == value).get_column("id").to_list()
            data[f"group_{i}"] = _statistics(graph.subgraph(ids), include_centrality)
            labels[f"group_{i}"] = str(value)

    table = GT(
        pl.DataFrame(data, schema_overrides={c: pl.Float64 for c in labels}),
        rowname_col="statistic",
        groupname_col="group",
    ).cols_label(**labels)
    if by is not None:
        table = table.tab_spanner(label=by, columns=[c for c in labels if c != "network"])
    return _format(table, rows)


def tbl_centrality(
    graph: Graph,
    measures: Optional[list[str]] = None,
    top: Optional[int] = 10,
) -> "GT":
    """
    Create a table of the nodes ranked by their centrality.

    Each row is a node, labeled by its label (or its ID, if it has none), and each column is a
    centrality measure. The rows are ranked by the first measure, highest first, with ties in
    the order of the node IDs. The measures are those of `degrees()`,
    `betweenness_centrality()` and `pagerank()`, with their defaults. The graph isn't modified.

    Parameters
    ----------
    graph
        The graph whose nodes to rank.
    measures
        The centrality measures, in the order of their columns: any of `"degree"`,
        `"betweenness"` and `"pagerank"`. The first one ranks the nodes. Defaults to all three,
        ranked by degree.
    top
        The number of nodes to show, from the top of the ranking. `None` shows every node.

    Returns
    -------
    GT
        A Great Tables table, which renders in a notebook and can be styled further or saved
        with the `great_tables` methods.

    Raises
    ------
    ValueError
        If `measures` is empty or names an unknown measure, or `top` isn't positive.

    See Also
    --------
    tbl_network_summary : The statistics of the whole network.
    Graph.betweenness_centrality : Betweenness, one of the measures, stored on the nodes.
    Graph.pagerank : PageRank, one of the measures, stored on the nodes.

    Examples
    --------
    The nodes of a small graph, two triangles joined by an edge, ranked by betweenness:

    ```{python}
    import edgecase as ec

    graph = ec.Graph.from_edges([
        ("A", "B"), ("B", "C"), ("C", "A"),
        ("C", "D"),
        ("D", "E"), ("E", "F"), ("F", "D"),
    ])

    ec.tbl_centrality(graph, measures=["betweenness", "degree"], top=4)
    ```

    C and D, the ends of the bridge, tie at 0.6, and keep the order of their node IDs.

    ### The key stations of a metro

    Ranking the stations of `metro()` by betweenness, the share of shortest routes that pass
    through each one. The metro is weighted by travel time, so the shortest routes are the
    fastest:

    ```{python}
    ec.tbl_centrality(ec.metro(), measures=["betweenness", "degree"], top=5)
    ```

    Eastfield is second with only three tracks, since every route to Business Park and the
    airport passes through it, while Central, where the Red and Blue lines cross, is fourth.
    """
    measures = list(_MEASURES) if measures is None else list(measures)
    if not measures:
        raise ValueError(
            "measures is empty; give one or more of 'degree', 'betweenness', 'pagerank'"
        )
    unknown = [measure for measure in measures if measure not in _MEASURES]
    if unknown:
        raise ValueError(
            f"Unknown measure {unknown[0]!r}; use 'degree', 'betweenness' or 'pagerank'"
        )
    if top is not None and top < 1:
        raise ValueError(f"top must be positive or None, not {top}")

    ids = graph.get_node_ids(limit=None)
    data = {"id": ids}
    data["node"] = [
        label if (label := graph.get_label_from_id(nid)) is not None else str(nid) for nid in ids
    ]
    for measure in measures:
        scores = _scores(graph, measure)
        data[measure] = [scores.get(nid) for nid in ids]

    df = pl.DataFrame(data).sort([measures[0], "id"], descending=[True, False], nulls_last=True)
    if top is not None:
        df = df.head(top)

    from great_tables import GT

    table = GT(df.drop("id"), rowname_col="node").cols_label(
        **{measure: _MEASURES[measure] for measure in measures}
    )
    if "degree" in measures:
        table = table.fmt_integer(columns="degree")
    real = [measure for measure in measures if measure != "degree"]
    if real:
        table = table.fmt_number(columns=real, decimals=3)
    return table.sub_missing()


check_module(__name__)
