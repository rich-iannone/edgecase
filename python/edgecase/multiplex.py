from typing import Any, Optional, Union

from edgecase._arguments import check_arguments
from edgecase.graph import Graph


class MultiplexGraph:
    """
    Container for multiple graph layers on the same node set.

    A multiplex (multi-layer) network holds several `Graph` objects that share the same set of node
    labels but carry different edge types. For example, a protein-protein interaction layer, a
    co-expression layer, and a genetic interaction layer can be combined so that cross-layer
    algorithms (PageRank, community detection) integrate information from all three.

    Parameters
    ----------
    layers
        A dictionary mapping layer names to `Graph` objects. Every graph must contain exactly the
        same set of node labels.

    Raises
    ------
    ValueError
        If `layers` is empty or if the node-label sets of the graphs differ.

    See Also
    --------
    MultiplexGraph.multiplex_pagerank : PageRank over all the layers, weighted by layer.
    MultiplexGraph.multiplex_community_detection : Communities found in all the layers at once.
    metro : A metro network whose lines make the layers of a multiplex.

    Examples
    --------
    Two layers on the same three genes, one of protein interactions and one of co-expression:

    ```{python}
    import edgecase as ec

    ppi = ec.Graph().add_nodes(["A", "B", "C"]).add_edge("A", "B")
    coex = ec.Graph().add_nodes(["A", "B", "C"]).add_edge("B", "C")

    mpx = ec.MultiplexGraph({"ppi": ppi, "coex": coex})
    mpx
    ```

    ### A metro, a layer per line

    `metro()` records each track's line in the `line` edge attribute, so grouping the tracks by
    line gives one layer per line, each holding all 20 stations:

    ```{python}
    metro = ec.metro()
    stations = metro.get_node_df().select("label")
    tracks = metro.get_edge_df(labels=True)

    mpx = ec.MultiplexGraph({
        line: ec.Graph().upsert_nodes(stations).add_edges(
            group.select("source", "target").rows()
        )
        for (line,), group in tracks.group_by("line", maintain_order=True)
    })
    mpx.layer_names
    ```

    A station that a line doesn't reach is isolated in that line's layer. Counting the rest
    gives the stations each line serves:

    ```{python}
    {
        name: layer.count_nodes() - len(layer.isolates())
        for name, layer in mpx.layers.items()
    }
    ```

    The lines serve 29 stations between them, counting a station once for each line, so 9 of
    the 20 stations are interchanges. The Airport layer is mostly isolated nodes: three stations
    with tracks between them and 17 without.
    """

    def __init__(self, layers: dict[str, Graph]) -> None:
        if not layers:
            raise ValueError("At least one layer is required")

        self._layers: dict[str, Graph] = dict(layers)

        ref_name, ref_graph = next(iter(self._layers.items()))
        ref_labels = self._node_labels(ref_graph)

        for name, g in self._layers.items():
            if name == ref_name:
                continue
            other_labels = self._node_labels(g)
            if other_labels != ref_labels:
                raise ValueError(f"Node labels in layer '{name}' do not match layer '{ref_name}'")

    @staticmethod
    def _node_labels(graph: Graph) -> set[str]:
        node_ids = graph.get_node_ids(limit=None)
        labels = set()
        for nid in node_ids:
            label = graph.get_label_from_id(nid)
            labels.add(label if label is not None else str(nid))
        return labels

    def __repr__(self) -> str:
        n_nodes = self.count_shared_nodes()
        layer_parts = []
        for name, g in self._layers.items():
            layer_parts.append(f"{name}({g.count_edges()} edges)")
        layers_str = ", ".join(layer_parts)
        return f"MultiplexGraph({n_nodes} nodes, layers=[{layers_str}])"

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def layers(self) -> dict[str, Graph]:
        """
        Return the dictionary of layer name to Graph.

        The dictionary is a copy, but its graphs are the layers themselves, the graphs the
        `MultiplexGraph` was given.

        See Also
        --------
        MultiplexGraph.get_layer : One layer, by name.
        MultiplexGraph.layer_names : The names alone.

        Examples
        --------
        ```{python}
        import edgecase as ec

        ppi = ec.Graph().add_nodes(["A", "B", "C"]).add_edge("A", "B")
        coex = ec.Graph().add_nodes(["A", "B", "C"]).add_edge("B", "C")
        mpx = ec.MultiplexGraph({"ppi": ppi, "coex": coex})

        {name: layer.count_edges() for name, layer in mpx.layers.items()}
        ```

        Each value is the graph that was passed in, not a copy of it:

        ```{python}
        mpx.layers["ppi"] is ppi
        ```
        """
        return dict(self._layers)

    @property
    def layer_names(self) -> list[str]:
        """
        Return the list of layer names.

        The names are in the order the layers were given.

        See Also
        --------
        MultiplexGraph.layers : The names with their graphs.
        MultiplexGraph.count_layers : The number of layers.

        Examples
        --------
        ```{python}
        import edgecase as ec

        ppi = ec.Graph().add_nodes(["A", "B", "C"]).add_edge("A", "B")
        coex = ec.Graph().add_nodes(["A", "B", "C"]).add_edge("B", "C")
        mpx = ec.MultiplexGraph({"ppi": ppi, "coex": coex})

        mpx.layer_names
        ```
        """
        return list(self._layers.keys())

    def get_layer(self, name: str) -> Graph:
        """
        Return a single layer by name.

        Parameters
        ----------
        name
            Layer name.

        Raises
        ------
        KeyError
            If the layer does not exist.

        See Also
        --------
        MultiplexGraph.layers : Every layer, by name.
        MultiplexGraph.layer_names : The names of the layers.

        Examples
        --------
        ```{python}
        import edgecase as ec

        ppi = ec.Graph().add_nodes(["A", "B", "C"]).add_edge("A", "B")
        coex = ec.Graph().add_nodes(["A", "B", "C"]).add_edge("B", "C")
        mpx = ec.MultiplexGraph({"ppi": ppi, "coex": coex})

        mpx.get_layer("coex").get_edge_df(labels=True)
        ```

        The layer is an ordinary `Graph`, so its own methods apply to it. Its node table is where
        `multiplex_pagerank()` and `multiplex_community_detection()` store their results.
        """
        if name not in self._layers:
            raise KeyError(f"No layer named '{name}'")
        return self._layers[name]

    def count_shared_nodes(self) -> int:
        """
        Return the number of nodes (shared across all layers).

        See Also
        --------
        MultiplexGraph.node_labels : The labels of those nodes.
        MultiplexGraph.count_layers : The number of layers.

        Examples
        --------
        ```{python}
        import edgecase as ec

        ppi = ec.Graph().add_nodes(["A", "B", "C"]).add_edge("A", "B")
        coex = ec.Graph().add_nodes(["A", "B", "C"]).add_edge("B", "C")
        mpx = ec.MultiplexGraph({"ppi": ppi, "coex": coex})

        mpx.count_shared_nodes()
        ```

        Node C has no edge in the `ppi` layer but is counted, since every layer holds every node.
        """
        ref_graph = next(iter(self._layers.values()))
        return ref_graph.count_nodes()

    def count_layers(self) -> int:
        """
        Return the number of layers.

        See Also
        --------
        MultiplexGraph.layer_names : The names of the layers.
        MultiplexGraph.count_shared_nodes : The number of nodes each layer holds.

        Examples
        --------
        ```{python}
        import edgecase as ec

        ppi = ec.Graph().add_nodes(["A", "B", "C"]).add_edge("A", "B")
        coex = ec.Graph().add_nodes(["A", "B", "C"]).add_edge("B", "C")
        mpx = ec.MultiplexGraph({"ppi": ppi, "coex": coex})

        mpx.count_layers()
        ```
        """
        return len(self._layers)

    def node_labels(self) -> set[str]:
        """
        Return the set of node labels shared across all layers.

        A node without a label is named by its ID, as a string.

        See Also
        --------
        MultiplexGraph.count_shared_nodes : The number of those nodes.
        MultiplexGraph.get_layer : One layer, whose node table holds the labels with their IDs.

        Examples
        --------
        A set has no order, so sorting the labels gives the same list every time:

        ```{python}
        import edgecase as ec

        ppi = ec.Graph().add_nodes(["A", "B", "C"]).add_edge("A", "B")
        coex = ec.Graph().add_nodes(["A", "B", "C"]).add_edge("B", "C")
        mpx = ec.MultiplexGraph({"ppi": ppi, "coex": coex})

        sorted(mpx.node_labels())
        ```
        """
        return self._node_labels(next(iter(self._layers.values())))

    # ------------------------------------------------------------------
    # Supra-adjacency helpers
    # ------------------------------------------------------------------

    def _layer_edges(
        self,
        layer_weights: Optional[dict[str, float]] = None,
    ):
        """
        Yield `(source_label, target_label, weight, directed)` for every edge of every layer.

        The weight is the layer weight times the edge's own weight (`1.0` if it has none).
        """
        if layer_weights is None:
            layer_weights = {}

        for name, g in self._layers.items():
            w = layer_weights.get(name, 1.0)
            directed = g.is_directed()
            for _, s, t, edge_weight in g._graph._weighted_edges():
                s_label = g.get_label_from_id(s)
                t_label = g.get_label_from_id(t)
                if s_label is None:
                    s_label = str(s)
                if t_label is None:
                    t_label = str(t)
                yield s_label, t_label, w * (1.0 if edge_weight is None else edge_weight), directed

    def _build_supra_adjacency(
        self,
        layer_weights: Optional[dict[str, float]] = None,
    ) -> tuple[list[str], dict[str, dict[str, float]]]:
        """
        Build a weighted supra-adjacency structure from all layers.

        Returns (labels_list, adj) where adj[u][v] = aggregated weight. Undirected edges count in
        both directions, except self-loops, which count once.
        """
        labels = sorted(self.node_labels())
        adj: dict[str, dict[str, float]] = {lbl: {} for lbl in labels}

        for s_label, t_label, w, directed in self._layer_edges(layer_weights):
            adj[s_label][t_label] = adj[s_label].get(t_label, 0.0) + w
            if not directed and s_label != t_label:
                adj[t_label][s_label] = adj[t_label].get(s_label, 0.0) + w

        return labels, adj

    def _store(self, attr_name: str, values: dict[str, Any]) -> None:
        """Store `values`, keyed by node label, as the node attribute `attr_name` of every
        layer."""
        for g in self._layers.values():
            by_id = {}
            for nid in g.get_node_ids(limit=None):
                label = g.get_label_from_id(nid)
                by_id[nid] = values[label if label is not None else str(nid)]
            g.set_node_attrs(attr_name, by_id)

    # ------------------------------------------------------------------
    # Algorithms
    # ------------------------------------------------------------------

    def multiplex_pagerank(
        self,
        layer_weights: Optional[dict[str, float]] = None,
        damping: float = 0.85,
        max_iter: int = 100,
        tol: float = 1e-6,
        attr_name: Optional[str] = None,
        return_dict: bool = False,
    ) -> Union[dict[str, float], "MultiplexGraph"]:
        """
        Compute PageRank across all layers with configurable layer weights.

        Builds a supra-adjacency representation that aggregates edges from every layer, then runs
        power-iteration PageRank on the aggregate. Each edge counts with its own weight (`1.0` if
        it has none) times its layer's weight, and an undirected edge counts in both directions.
        The rank of a node with no out-going weight is spread evenly over all nodes, as in
        `Graph.pagerank()`, so the result matches standard PageRank on the aggregate graph.

        Parameters
        ----------
        layer_weights
            A `{layer_name: weight}` dictionary controlling each layer's contribution. Defaults to
            equal weight (`1.0`) for every layer.
        damping
            Damping factor (probability of following an edge vs. random jump).
        max_iter
            Maximum number of power iterations.
        tol
            Convergence tolerance.
        attr_name
            The node attribute that stores the scores, on every layer. Defaults to
            `"multiplex_pagerank"`.
        return_dict
            If `True`, return a `{node_label: score}` dictionary and store nothing. Otherwise
            store the scores and return `self` for method chaining.

        Returns
        -------
        dict or MultiplexGraph
            Scores keyed by node label, or `self`, with each node's score stored on it in every
            layer. The layers are the graphs the `MultiplexGraph` was given, so they gain the
            attribute too.

        See Also
        --------
        Graph.pagerank : PageRank on a single graph.
        MultiplexGraph.multiplex_community_detection : Communities, from the same aggregate.
        metro : A metro network whose lines make the layers of a multiplex.

        Examples
        --------
        Each node's score is stored as `multiplex_pagerank` in every layer, so the node table of
        either layer shows it:

        ```{python}
        import edgecase as ec

        ppi = (
            ec.Graph()
            .add_nodes(["A", "B", "C"])
            .add_edges([("A", "B"), ("A", "C")])
        )
        coex = ec.Graph().add_nodes(["A", "B", "C"]).add_edge("A", "B")
        mpx = ec.MultiplexGraph({"ppi": ppi, "coex": coex})

        mpx.multiplex_pagerank()
        mpx.get_layer("coex").get_node_df().select("label", "multiplex_pagerank")
        ```

        The edge from A to B is in both layers, so it counts twice, and B ranks above C, which
        only the `ppi` layer links to A.

        ### Ranking the stations of a metro

        A layer for each line of `metro()`, grouping its tracks by their `line` attribute:

        ```{python}
        metro = ec.metro()
        stations = metro.get_node_df().select("label")
        tracks = metro.get_edge_df(labels=True)

        mpx = ec.MultiplexGraph({
            line: ec.Graph().upsert_nodes(stations).add_edges(
                group.select("source", "target").rows()
            )
            for (line,), group in tracks.group_by("line", maintain_order=True)
        })

        mpx.multiplex_pagerank()
        (
            mpx.get_layer("Red").get_node_df()
            .select("label", "multiplex_pagerank")
            .sort("multiplex_pagerank", descending=True)
            .head(6)
        )
        ```

        With every line counting once, the layers add up to the metro itself, and the scores are
        its PageRank, `metro.pagerank(weighted=False)`. The downtown stations Riverside, Museum,
        Market and Old Town are nearly tied, and Central, where the Red and Blue lines cross, is
        sixth.

        Riders don't count every line the same, though. Weighting each line by its trains an
        hour, and storing the scores under another name to keep the first:

        ```{python}
        service = {"Red": 12, "Blue": 12, "Ring": 6, "Green": 4, "Airport": 4}
        mpx.multiplex_pagerank(layer_weights=service, attr_name="by_service")
        (
            mpx.get_layer("Red").get_node_df()
            .select("label", "multiplex_pagerank", "by_service")
            .sort("by_service", descending=True)
            .head(5)
        )
        ```

        Central, where the two busiest lines cross, pulls ahead at 0.089, against 0.067 with
        every line counting once.
        """
        labels, adj = self._build_supra_adjacency(layer_weights)
        n = len(labels)
        if n == 0:
            if return_dict:
                return {}
            return self

        out_weight = {src: sum(adj[src].values()) for src in labels}
        scores = {lbl: 1.0 / n for lbl in labels}

        for _ in range(max_iter):
            # Rank at nodes without out-going weight is spread over all nodes
            dangling = sum(scores[src] for src in labels if out_weight[src] <= 0)
            base = (1.0 - damping) / n + damping * dangling / n
            new_scores = {lbl: base for lbl in labels}
            for src in labels:
                if out_weight[src] > 0:
                    share = damping * scores[src] / out_weight[src]
                    for tgt, weight in adj[src].items():
                        new_scores[tgt] += share * weight

            # Normalize
            total = sum(new_scores.values())
            if total > 0:
                new_scores = {k: v / total for k, v in new_scores.items()}

            diff = sum(abs(new_scores[k] - scores[k]) for k in labels)
            scores = new_scores
            if diff < tol:
                break

        if return_dict:
            return scores
        self._store(attr_name or "multiplex_pagerank", scores)
        return self

    def multiplex_community_detection(
        self,
        layer_weights: Optional[dict[str, float]] = None,
        method: str = "louvain",
        resolution: float = 1.0,
        attr_name: Optional[str] = None,
        return_dict: bool = False,
    ) -> Union[dict[str, int], "MultiplexGraph"]:
        """
        Detect communities considering all layers simultaneously.

        Builds an aggregate weighted graph from all layers, then runs a community detection
        algorithm on it. The aggregation sums edge weights (`1.0` for an edge without one) across
        layers, each scaled by its layer's weight. The aggregate is undirected: the edges between
        two nodes, in either direction, add up to one edge.

        Parameters
        ----------
        layer_weights
            A `{layer_name: weight}` dictionary controlling each layer's contribution. Defaults to
            equal weight (`1.0`) for every layer.
        method
            Community detection method: `"louvain"` (default) or `"walktrap"`.
        resolution
            Resolution parameter (Louvain only).  Higher values produce more communities.
        attr_name
            The node attribute that stores the communities, on every layer. Defaults to
            `"multiplex_cmty"`.
        return_dict
            If `True`, return a `{node_label: community_id}` dictionary and store nothing.
            Otherwise store the communities and return `self` for method chaining.

        Returns
        -------
        dict or MultiplexGraph
            Community assignments keyed by node label, or `self`, with each node's community
            stored on it in every layer. The layers are the graphs the `MultiplexGraph` was
            given, so they gain the attribute too.

        Raises
        ------
        ValueError
            If `method` is not `"louvain"` or `"walktrap"`.

        See Also
        --------
        Graph.cmty_louvain : Louvain communities of a single graph.
        Graph.cmty_walktrap : Walktrap communities of a single graph.
        MultiplexGraph.multiplex_pagerank : PageRank, from the same aggregate.

        Examples
        --------
        Four people who call and email each other. A and B do both, so their tie counts twice in
        the aggregate, and B's single email to C doesn't pull C away from D, whom C calls:

        ```{python}
        import edgecase as ec

        people = ["A", "B", "C", "D"]
        calls = ec.Graph().add_nodes(people).add_edges([("A", "B"), ("C", "D")])
        email = ec.Graph().add_nodes(people).add_edges([("A", "B"), ("B", "C")])
        mpx = ec.MultiplexGraph({"calls": calls, "email": email})

        mpx.multiplex_community_detection()
        mpx.get_layer("email").get_node_df().select("label", "multiplex_cmty")
        ```

        Each node's community is stored as `multiplex_cmty` in every layer.

        ### The districts of a metro

        A layer for each line of `metro()`, grouping its tracks by their `line` attribute, with
        each station's fare zone carried into every layer:

        ```{python}
        metro = ec.metro()
        stations = metro.get_node_df().select("label", "zone")
        tracks = metro.get_edge_df(labels=True)

        mpx = ec.MultiplexGraph({
            line: ec.Graph().upsert_nodes(stations).add_edges(
                group.select("source", "target").rows()
            )
            for (line,), group in tracks.group_by("line", maintain_order=True)
        })

        mpx.multiplex_community_detection()
        (
            mpx.get_layer("Ring").get_node_df()
            .group_by("multiplex_cmty", "zone")
            .len()
            .sort("multiplex_cmty", "zone")
        )
        ```

        Community 1 is zone 1 exactly: the seven downtown stations, six of them on the Ring and
        the seventh, Central, where the Red and Blue lines cross. No single line covers downtown,
        but together they make it one community. The outer zones split by direction instead: the
        east end out to the airport (0), the harbor at the end of the Blue line (2), and the
        stations of the west and north along the Green line (3).
        """
        if method not in ("louvain", "walktrap"):
            raise ValueError(f"Unknown method '{method}'; use 'louvain' or 'walktrap'")

        labels = sorted(self.node_labels())
        if not labels:
            if return_dict:
                return {}
            return self

        # Sum each pair's weights, in both directions, into one undirected edge
        pair_weights: dict[tuple[str, str], float] = {}
        for s_label, t_label, w, _ in self._layer_edges(layer_weights):
            key = (min(s_label, t_label), max(s_label, t_label))
            pair_weights[key] = pair_weights.get(key, 0.0) + w

        # Build an aggregate Graph with weighted edges
        agg = Graph(weighted=True)
        for lbl in labels:
            agg.add_node(label=lbl)
        for (src, tgt), weight in sorted(pair_weights.items()):
            agg.add_edge(source=src, target=tgt, weight=weight)

        if method == "louvain":
            communities_by_id = agg.cmty_louvain(resolution=resolution, return_dict=True)
        else:
            communities_by_id = agg.cmty_walktrap(return_dict=True)

        # Map node IDs back to labels
        communities: dict[str, int] = {}
        for nid, cmty in communities_by_id.items():
            label = agg.get_label_from_id(nid)
            if label is not None:
                communities[label] = cmty
            else:
                communities[str(nid)] = cmty

        if return_dict:
            return communities
        self._store(attr_name or "multiplex_cmty", communities)
        return self


check_arguments(MultiplexGraph)
