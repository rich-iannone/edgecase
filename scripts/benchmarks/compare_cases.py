"""The comparison cases: one task run in EdgeCase, NetworkX and igraph, with the answers checked.

Each library gets the same simple graph, built from one edge list of a bundled dataset (with
self-loops and repeated pairs dropped), and node `i` is the i-th label in sorted order in all
three. A task's result in each library is reduced to a common form (a value per node, a set of
node groups, a number) and the forms are compared with the case's check:

- `equal`: the same value.
- `close`: the same numbers, to a relative tolerance.
- `scaled`: the same values per node up to one constant factor (the libraries normalize some
  centralities differently).
- `higher` / `lower`: a heuristic's score (the modularity of the communities found, the cost
  of a tree) is as good as the other library's, to a tolerance.
- `valid`: each library's answer is checked on its own (a proper coloring, an order that
  respects every edge), since several answers are right.
- `counts`: generators, whose graphs should have the same number of nodes and about the same
  number of edges.
- `none`: no check (layouts, which have no single right answer).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable

import edgecase as ec
import igraph as ig
import networkx as nx
import polars as pl
from harness import best_of

LIBRARIES = ("edgecase", "networkx", "igraph")


@dataclass
class Data:
    """A graph as an edge list over node indices, with what the cases need to know about it."""

    name: str
    directed: bool
    labels: list[str]
    pairs: list[tuple[int, int]]
    weights: list[float] | None

    @property
    def n(self) -> int:
        return len(self.labels)

    def edgecase(self) -> ec.Graph:
        columns = {
            "source": [self.labels[a] for a, _ in self.pairs],
            "target": [self.labels[b] for _, b in self.pairs],
        }
        if self.weights is not None:
            columns["weight"] = self.weights
        return ec.Graph(
            directed=self.directed,
            weighted=self.weights is not None,
            nodes_df=pl.DataFrame({"id": self.labels}),
            edges_df=pl.DataFrame(columns),
        )

    def networkx(self):
        h = nx.DiGraph() if self.directed else nx.Graph()
        h.add_nodes_from(range(self.n))
        if self.weights is None:
            h.add_edges_from(self.pairs)
        else:
            h.add_weighted_edges_from((a, b, w) for (a, b), w in zip(self.pairs, self.weights))
        return h

    def igraph(self):
        i = ig.Graph(n=self.n, edges=self.pairs, directed=self.directed)
        if self.weights is not None:
            i.es["weight"] = self.weights
        return i

    def build(self, library: str):
        return getattr(self, library)()

    @property
    def source(self) -> int:
        return self._ends[0]

    @property
    def target(self) -> int:
        return self._ends[1]

    @property
    def _ends(self) -> tuple[int, int]:
        """The highest-degree node and the node a breadth-first search from it reaches last."""
        if not hasattr(self, "_found"):
            h = self.networkx()
            source = max(range(self.n), key=lambda v: (h.degree(v), -v))
            order = list(nx.bfs_tree(h, source))
            self._found = (source, order[-1])
        return self._found

    def evaluator(self):
        """An igraph copy of the graph, for scoring the communities each library finds."""
        if not hasattr(self, "_evaluator"):
            self._evaluator = ig.Graph(n=self.n, edges=self.pairs, directed=False)
        return self._evaluator


def _simple(graph: ec.Graph, directed: bool) -> tuple[list[str], list[tuple[int, int]]]:
    """The labels in sorted order and the edges as index pairs, without loops or repeats."""
    label = {v: graph.get_label_from_id(v) for v in graph.get_node_ids(limit=None)}
    seen = set()
    for _, a, b in graph.get_edges_as_tuples():
        if a != b:
            pair = (label[a], label[b])
            seen.add(pair if directed else tuple(sorted(pair)))
    labels = sorted({v for pair in seen for v in pair})
    index = {v: i for i, v in enumerate(labels)}
    return labels, sorted((index[a], index[b]) for a, b in seen)


DATASETS = {
    "condmat": ("condmat", False),
    "power_grid": ("power_grid", False),
    "celegans": ("celegans", False),
    "football": ("football", False),
    "wiki_vote": ("wiki_vote", True),
    "gnutella": ("gnutella", True),
}


def _largest_component(labels, pairs):
    """The labels and pairs of the largest (weakly) connected component, re-indexed."""
    parent = list(range(len(labels)))

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    for a, b in pairs:
        parent[find(a)] = find(b)
    roots = [find(v) for v in range(len(labels))]
    biggest = max(set(roots), key=roots.count)
    keep = [v for v in range(len(labels)) if roots[v] == biggest]
    index = {v: i for i, v in enumerate(keep)}
    return [labels[v] for v in keep], [(index[a], index[b]) for a, b in pairs if a in index]


@lru_cache(maxsize=None)
def dataset(key: str) -> Data:
    """A dataset by key; `_w` adds weights from 1 to 10, `_dag` points edges low to high, and
    `_lcc` keeps the largest connected component."""
    base = key.removesuffix("_w").removesuffix("_dag").removesuffix("_lcc")
    loader, directed = DATASETS[base]
    labels, pairs = _simple(getattr(ec, loader)(), directed)
    if key.endswith("_lcc"):
        labels, pairs = _largest_component(labels, pairs)
    weights = None
    if key.endswith("_w"):
        rng = random.Random(7)
        weights = [float(rng.randint(1, 10)) for _ in pairs]
    if key.endswith("_dag"):
        directed = True
    return Data(key, directed, labels, pairs, weights)


class Run:
    """What one timed call sees: the graph in one library, and anything else it needs."""

    def __init__(self, data: Data, library: str, extra: Callable | None):
        self.d = data
        self.library = library
        self.g = data.build(library) if data is not None else None
        self.other = extra(data, library) if extra is not None else None

    def node(self, index: int):
        """A node as this library names it: the label in EdgeCase, the index elsewhere."""
        return self.d.labels[index] if self.library == "edgecase" else index


@dataclass
class Case:
    task: str
    section: str
    data: str | None
    run: dict[str, Callable[[Run], Any]]
    out: dict[str, Callable[[Any, Run], Any]]
    check: str
    tol: float = 1e-6
    extra: Callable | None = None
    note: str = ""


# Converters from each library's result to a common form ------------------------------------


def ec_nodes(result, r):
    return {v - 1: x for v, x in result.items()}


def ec_groups(result, r):
    if isinstance(result, dict):
        groups = {}
        for v, c in result.items():
            groups.setdefault(c, set()).add(v - 1)
        result = groups.values()
    return {frozenset(v - 1 for v in group) for group in result}


def ec_edge_pairs(edge_ids, r):
    ends = {e: (a, b) for e, a, b in r.g.get_edges_as_tuples()}
    return {frozenset((ends[e][0] - 1, ends[e][1] - 1)) for e in edge_ids}


def ec_edge_map(result, r):
    ends = {e: (a, b) for e, a, b in r.g.get_edges_as_tuples()}
    return {frozenset((ends[e][0] - 1, ends[e][1] - 1)): x for e, x in result.items()}


def ec_membership(result, r):
    return [result[v + 1] for v in range(r.d.n)]


def by_index(result, r):
    return dict(enumerate(result))


def as_is(result, r):
    return result


def groups(result, r):
    return {frozenset(group) for group in result}


def nx_membership(result, r):
    member = [0] * r.d.n
    for c, group in enumerate(result):
        for v in group:
            member[v] = c
    return member


def ig_membership(result, r):
    return list(result.membership)


def quality(member):
    """Score a membership list by its modularity, in the same evaluator for every library."""

    def score(result, r):
        found = member(result, r)
        return {"modularity": r.d.evaluator().modularity(found), "groups": len(set(found))}

    return score


def as_float(result, r):
    return float(result)


def size_of(graph):
    """Node and edge counts of a generated graph, in any of the three libraries."""
    if isinstance(graph, ec.Graph):
        return graph.count_nodes(), graph.count_edges()
    if isinstance(graph, ig.Graph):
        return graph.vcount(), graph.ecount()
    return graph.number_of_nodes(), graph.number_of_edges()


def proper_coloring(colors, r):
    ok = all(colors[a] != colors[b] for a, b in r.d.pairs)
    return {"valid": ok, "size": len(set(colors.values()))}


def topological(order, r):
    position = {v: i for i, v in enumerate(order)}
    ok = len(order) == r.d.n and all(position[a] < position[b] for a, b in r.d.pairs)
    return {"valid": ok, "size": len(order)}


def dominating(nodes, r):
    chosen = set(nodes)
    covered = set(chosen)
    for a, b in r.d.pairs:
        if a in chosen:
            covered.add(b)
        if b in chosen:
            covered.add(a)
    return {"valid": len(covered) == r.d.n, "size": len(chosen)}


def independent(nodes, r):
    chosen = set(nodes)
    ok = not any(a in chosen and b in chosen for a, b in r.d.pairs)
    free = [v for v in range(r.d.n) if v not in chosen]
    blocked = set()
    for a, b in r.d.pairs:
        if a in chosen:
            blocked.add(b)
        if b in chosen:
            blocked.add(a)
    maximal = all(v in blocked for v in free)
    return {"valid": ok and maximal, "size": len(chosen)}


def shuffled(data, library):
    """A copy of the graph with the node order shuffled, for the isomorphism test."""
    order = list(range(data.n))
    random.Random(3).shuffle(order)
    pairs = [(order[a], order[b]) for a, b in data.pairs]
    labels = [f"s{i:06d}" for i in range(data.n)]
    return Data(data.name, data.directed, labels, pairs, None).build(library)


def jaccard_pairs(data):
    rng = random.Random(5)
    return [tuple(rng.sample(range(data.n), 2)) for _ in range(20000)]


def terminals(data):
    return [round(i * (data.n - 1) / 19) for i in range(20)]


def mst_cost(result, r):
    if r.library == "edgecase":
        return sum(w for _, _, w in result)
    if r.library == "networkx":
        return result.size(weight="weight")
    return sum(result.es["weight"])


def _ig_triangles(result, r):
    count = [0] * r.d.n
    for tri in result:
        for v in tri:
            count[v] += 1
    return dict(enumerate(count))


TRIADS = ("003 012 102 021D 021U 021C 111D 111U 030T 030C 201 120D 120U 120C 210 300").split()

N_GEN = 100_000


def _cases() -> list[Case]:
    E, X, I = LIBRARIES  # noqa: E741 - short names for the three libraries
    cases = []

    def add(task, section, data, ec_run, nx_run, ig_run, out, check, **kw):
        run = {E: ec_run, X: nx_run, I: ig_run}
        run = {lib: fn for lib, fn in run.items() if fn is not None}
        out = dict(zip(LIBRARIES, out))
        cases.append(Case(task, section, data, run, out, check, **kw))

    add(
        "Build from an edge list",
        "Construction",
        "condmat",
        lambda r: ec.Graph.from_edges(r.other),
        lambda r: nx.Graph(r.other),
        lambda r: ig.Graph(n=r.d.n, edges=r.other),
        (lambda g, r: size_of(g),) * 3,
        "equal",
        extra=lambda d, lib: (
            [(d.labels[a], d.labels[b]) for a, b in d.pairs] if lib != I else d.pairs
        ),
        note="EdgeCase and NetworkX from label pairs, igraph from index pairs",
    )

    # Paths and distances
    add(
        "Distances from one node",
        "Paths and distances",
        "condmat",
        lambda r: r.g.single_source_shortest_path_length(r.node(r.d.source), return_dict=True),
        lambda r: nx.single_source_shortest_path_length(r.g, r.d.source),
        lambda r: r.g.distances(source=[r.d.source])[0],
        (
            ec_nodes,
            as_is,
            lambda res, r: {v: x for v, x in enumerate(res) if math.isfinite(x)},
        ),
        "close",
    )
    add(
        "Weighted distances from one node",
        "Paths and distances",
        "condmat_w",
        lambda r: r.g.single_source_shortest_path_length(r.node(r.d.source), return_dict=True),
        lambda r: nx.single_source_dijkstra_path_length(r.g, r.d.source),
        lambda r: r.g.distances(source=[r.d.source], weights="weight")[0],
        (
            ec_nodes,
            as_is,
            lambda res, r: {v: x for v, x in enumerate(res) if math.isfinite(x)},
        ),
        "close",
    )
    add(
        "Shortest path length, two nodes",
        "Paths and distances",
        "condmat",
        lambda r: r.g.shortest_path_length(r.node(r.d.source), r.node(r.d.target)),
        lambda r: nx.shortest_path_length(r.g, r.d.source, r.d.target),
        lambda r: r.g.distances(source=[r.d.source], target=[r.d.target])[0][0],
        (as_float,) * 3,
        "close",
    )
    add(
        "Mean distance",
        "Paths and distances",
        "power_grid",
        lambda r: r.g.mean_distance(),
        lambda r: nx.average_shortest_path_length(r.g),
        lambda r: r.g.average_path_length(),
        (as_float,) * 3,
        "close",
    )
    add(
        "Diameter",
        "Paths and distances",
        "power_grid",
        lambda r: r.g.diameter(),
        lambda r: nx.diameter(r.g),
        lambda r: r.g.diameter(),
        (as_float,) * 3,
        "equal",
    )
    add(
        "Minimum spanning tree",
        "Paths and distances",
        "condmat_w",
        lambda r: r.g.minimum_spanning_tree(return_subgraph=False),
        lambda r: nx.minimum_spanning_tree(r.g),
        lambda r: r.g.spanning_tree(weights="weight"),
        (mst_cost,) * 3,
        "close",
    )
    add(
        "Steiner tree, 20 terminals",
        "Paths and distances",
        "power_grid_w",
        lambda r: r.g.steiner_tree([r.node(t) for t in terminals(r.d)], return_subgraph=False),
        lambda r: nx.approximation.steiner_tree(r.g, terminals(r.d), method="mehlhorn"),
        None,
        (
            lambda res, r: sum(w for _, _, w in res),
            lambda res, r: res.size(weight="weight"),
            None,
        ),
        "lower",
        tol=1e-9,
        note="both use Mehlhorn's 2-approximation; the check is that EdgeCase's tree costs no more",
    )

    # Components and connectivity
    add(
        "Connected components",
        "Components and connectivity",
        "condmat",
        lambda r: r.g.weakly_connected_components(),
        lambda r: list(nx.connected_components(r.g)),
        lambda r: list(r.g.connected_components()),
        (ec_groups, groups, groups),
        "equal",
    )
    add(
        "Strongly connected components",
        "Components and connectivity",
        "wiki_vote",
        lambda r: r.g.strongly_connected_components(),
        lambda r: list(nx.strongly_connected_components(r.g)),
        lambda r: list(r.g.connected_components(mode="strong")),
        (ec_groups, groups, groups),
        "equal",
    )
    add(
        "Articulation points",
        "Components and connectivity",
        "condmat",
        lambda r: r.g.articulation_points(),
        lambda r: list(nx.articulation_points(r.g)),
        lambda r: r.g.articulation_points(),
        (lambda res, r: {v - 1 for v in res}, lambda res, r: set(res), lambda res, r: set(res)),
        "equal",
    )
    add(
        "Bridges",
        "Components and connectivity",
        "condmat",
        lambda r: r.g.bridges(),
        lambda r: list(nx.bridges(r.g)),
        lambda r: r.g.bridges(),
        (
            ec_edge_pairs,
            lambda res, r: {frozenset(e) for e in res},
            lambda res, r: {frozenset(r.g.es[e].tuple) for e in res},
        ),
        "equal",
    )
    add(
        "Biconnected components",
        "Components and connectivity",
        "condmat",
        lambda r: r.g.biconnected_components(),
        lambda r: list(nx.biconnected_components(r.g)),
        lambda r: list(r.g.biconnected_components()),
        (ec_groups, groups, groups),
        "equal",
    )
    add(
        "k-core decomposition",
        "Components and connectivity",
        "condmat",
        lambda r: r.g.coreness(return_dict=True),
        lambda r: nx.core_number(r.g),
        lambda r: r.g.coreness(),
        (ec_nodes, as_is, by_index),
        "equal",
    )
    add(
        "Maximum flow value",
        "Components and connectivity",
        "power_grid_w",
        lambda r: r.g.maximum_flow_value(r.node(r.d.source), r.node(r.d.target)),
        lambda r: nx.maximum_flow_value(r.g, r.d.source, r.d.target, capacity="weight"),
        lambda r: r.g.maxflow_value(r.d.source, r.d.target, capacity="weight"),
        (as_float,) * 3,
        "close",
    )
    add(
        "Global minimum cut (Stoer-Wagner)",
        "Components and connectivity",
        "power_grid_w",
        lambda r: r.g.stoer_wagner()[0],
        lambda r: nx.stoer_wagner(r.g)[0],
        lambda r: r.g.mincut_value(capacity="weight"),
        (as_float,) * 3,
        "close",
    )
    add(
        "Edge connectivity",
        "Components and connectivity",
        "power_grid",
        lambda r: r.g.edge_connectivity(),
        lambda r: nx.edge_connectivity(r.g),
        lambda r: r.g.edge_connectivity(),
        (as_float,) * 3,
        "equal",
    )

    # Centrality
    add(
        "Degree centrality",
        "Centrality",
        "condmat",
        lambda r: r.g.degree_centrality(return_dict=True),
        lambda r: nx.degree_centrality(r.g),
        lambda r: r.g.degree(),
        (ec_nodes, as_is, by_index),
        "scaled",
    )
    add(
        "PageRank",
        "Centrality",
        "condmat",
        lambda r: r.g.pagerank(return_dict=True),
        lambda r: nx.pagerank(r.g, tol=1e-6 / r.g.number_of_nodes()),
        lambda r: r.g.pagerank(),
        (ec_nodes, as_is, by_index),
        "close",
        tol=1e-3,
        note="NetworkX's tol is per node, so it gets 1e-6 / n to match EdgeCase's total of 1e-6",
    )
    add(
        "Betweenness (exact)",
        "Centrality",
        "power_grid",
        lambda r: r.g.betweenness_centrality(return_dict=True),
        lambda r: nx.betweenness_centrality(r.g),
        lambda r: r.g.betweenness(),
        (ec_nodes, as_is, by_index),
        "scaled",
    )
    add(
        "Edge betweenness",
        "Centrality",
        "power_grid",
        lambda r: r.g.edge_betweenness_centrality(return_dict=True),
        lambda r: nx.edge_betweenness_centrality(r.g),
        lambda r: r.g.edge_betweenness(),
        (
            ec_edge_map,
            lambda res, r: {frozenset(e): x for e, x in res.items()},
            lambda res, r: {frozenset(e.tuple): x for e, x in zip(r.g.es, res)},
        ),
        "scaled",
    )
    add(
        "Closeness",
        "Centrality",
        "power_grid",
        lambda r: r.g.closeness_centrality(return_dict=True),
        lambda r: nx.closeness_centrality(r.g),
        lambda r: r.g.closeness(),
        (ec_nodes, as_is, by_index),
        "close",
    )
    add(
        "Harmonic centrality",
        "Centrality",
        "power_grid",
        lambda r: r.g.harmonic_centrality(return_dict=True),
        lambda r: nx.harmonic_centrality(r.g),
        lambda r: r.g.harmonic_centrality(),
        (ec_nodes, as_is, by_index),
        "scaled",
    )
    add(
        "Eigenvector centrality",
        "Centrality",
        "condmat_lcc",
        lambda r: r.g.eigen_centrality(return_dict=True),
        lambda r: nx.eigenvector_centrality_numpy(r.g),
        lambda r: r.g.eigenvector_centrality(),
        (ec_nodes, as_is, by_index),
        "scaled",
        tol=1e-3,
        note="NetworkX's eigenvector_centrality_numpy (ARPACK)",
    )
    add(
        "Katz centrality",
        "Centrality",
        "power_grid",
        lambda r: r.g.katz_centrality(return_dict=True),
        lambda r: nx.katz_centrality(r.g),
        None,
        (ec_nodes, as_is, None),
        "scaled",
        tol=1e-3,
    )
    add(
        "HITS hub scores",
        "Centrality",
        "wiki_vote",
        lambda r: r.g.hub_centrality(return_dict=True),
        lambda r: nx.hits(r.g)[0],
        lambda r: r.g.hub_score(),
        (ec_nodes, as_is, by_index),
        "scaled",
        tol=1e-3,
    )
    add(
        "Burt's constraint",
        "Centrality",
        "power_grid",
        lambda r: r.g.constraint(return_dict=True),
        lambda r: nx.constraint(r.g),
        lambda r: r.g.constraint(),
        (ec_nodes, as_is, by_index),
        "close",
    )
    add(
        "Subgraph centrality",
        "Centrality",
        "celegans",
        lambda r: r.g.subgraph_centrality(return_dict=True),
        lambda r: nx.subgraph_centrality(r.g),
        None,
        (ec_nodes, as_is, None),
        "close",
    )

    # Clustering and cliques
    add(
        "Triangles per node",
        "Clustering and cliques",
        "condmat",
        lambda r: r.g.count_triangles(),
        lambda r: nx.triangles(r.g),
        lambda r: r.g.list_triangles(),
        (ec_nodes, as_is, _ig_triangles),
        "equal",
    )
    add(
        "Transitivity",
        "Clustering and cliques",
        "condmat",
        lambda r: r.g.transitivity(),
        lambda r: nx.transitivity(r.g),
        lambda r: r.g.transitivity_undirected(),
        (as_float,) * 3,
        "close",
    )
    add(
        "Average clustering",
        "Clustering and cliques",
        "condmat",
        lambda r: r.g.average_clustering_coefficient(),
        lambda r: nx.average_clustering(r.g),
        lambda r: r.g.transitivity_avglocal_undirected(mode="zero"),
        (as_float,) * 3,
        "close",
    )
    add(
        "Local clustering",
        "Clustering and cliques",
        "condmat",
        lambda r: r.g.local_clustering_coefficient(return_dict=True),
        lambda r: nx.clustering(r.g),
        lambda r: r.g.transitivity_local_undirected(mode="zero"),
        (lambda res, r: {v - 1: x or 0.0 for v, x in res.items()}, as_is, by_index),
        "close",
    )
    add(
        "Square clustering",
        "Clustering and cliques",
        "power_grid",
        lambda r: r.g.square_clustering(return_dict=True),
        lambda r: nx.square_clustering(r.g),
        None,
        (ec_nodes, as_is, None),
        "close",
    )
    add(
        "Maximal cliques",
        "Clustering and cliques",
        "condmat",
        lambda r: r.g.find_cliques(),
        lambda r: list(nx.find_cliques(r.g)),
        lambda r: r.g.maximal_cliques(),
        (ec_groups, groups, groups),
        "equal",
    )
    add(
        "Clique number",
        "Clustering and cliques",
        "condmat",
        lambda r: r.g.clique_number(),
        lambda r: max(len(c) for c in nx.find_cliques(r.g)),
        lambda r: r.g.clique_number(),
        (as_float,) * 3,
        "equal",
    )
    add(
        "Rich-club coefficient",
        "Clustering and cliques",
        "condmat",
        lambda r: r.g.rich_club_coefficient(),
        lambda r: nx.rich_club_coefficient(r.g, normalized=False),
        None,
        (as_is, as_is, None),
        "close",
    )
    add(
        "k-truss (k = 4)",
        "Clustering and cliques",
        "condmat",
        lambda r: r.g.k_truss(4),
        lambda r: nx.k_truss(r.g, 4),
        None,
        (lambda g, r: size_of(g),) * 2 + (None,),
        "equal",
    )

    # Communities
    add(
        "Louvain communities",
        "Communities",
        "condmat",
        lambda r: r.g.cmty_louvain(return_dict=True),
        lambda r: nx.community.louvain_communities(r.g, seed=1),
        lambda r: r.g.community_multilevel(),
        (quality(ec_membership), quality(nx_membership), quality(ig_membership)),
        "higher",
        tol=0.01,
    )
    add(
        "Leiden communities",
        "Communities",
        "condmat",
        lambda r: r.g.cmty_leiden(seed=1, return_dict=True),
        None,
        lambda r: r.g.community_leiden(objective_function="modularity", n_iterations=-1),
        (quality(ec_membership), None, quality(ig_membership)),
        "higher",
        tol=0.01,
        note="igraph runs Leiden to convergence (n_iterations=-1)",
    )
    add(
        "Label propagation",
        "Communities",
        "condmat",
        lambda r: r.g.cmty_label_propagation(seed=1, return_dict=True),
        lambda r: list(nx.community.asyn_lpa_communities(r.g, seed=1)),
        lambda r: r.g.community_label_propagation(),
        (quality(ec_membership), quality(nx_membership), quality(ig_membership)),
        "higher",
        tol=0.02,
        note="EdgeCase and NetworkX run the same asynchronous method; igraph's is its own",
    )
    add(
        "Greedy modularity (CNM)",
        "Communities",
        "power_grid",
        lambda r: r.g.cmty_fast_greedy(return_dict=True),
        lambda r: nx.community.greedy_modularity_communities(r.g),
        lambda r: r.g.community_fastgreedy().as_clustering(),
        (quality(ec_membership), quality(nx_membership), quality(ig_membership)),
        "higher",
        tol=0.01,
    )
    add(
        "Walktrap",
        "Communities",
        "power_grid",
        lambda r: r.g.cmty_walktrap(return_dict=True),
        None,
        lambda r: r.g.community_walktrap().as_clustering(),
        (quality(ec_membership), None, quality(ig_membership)),
        "higher",
        tol=0.01,
    )
    add(
        "Girvan-Newman (edge betweenness)",
        "Communities",
        "football",
        lambda r: r.g.cmty_edge_btwns(return_dict=True),
        None,
        lambda r: r.g.community_edge_betweenness().as_clustering(),
        (quality(ec_membership), None, quality(ig_membership)),
        "higher",
        tol=0.01,
    )
    add(
        "Modularity of a partition",
        "Communities",
        "condmat",
        lambda r: r.g.modularity([r.d.labels[s::5] for s in range(5)]),
        lambda r: nx.community.modularity(r.g, [set(range(s, r.d.n, 5)) for s in range(5)]),
        lambda r: r.g.modularity([v % 5 for v in range(r.d.n)]),
        (as_float,) * 3,
        "close",
    )

    # Directed graphs and DAGs
    add(
        "Topological sort",
        "Directed graphs",
        "condmat_dag",
        lambda r: r.g.topological_sort(),
        lambda r: list(nx.topological_sort(r.g)),
        lambda r: r.g.topological_sorting(),
        (lambda res, r: topological([v - 1 for v in res], r), topological, topological),
        "valid",
    )
    add(
        "Longest path in a DAG",
        "Directed graphs",
        "condmat_dag",
        lambda r: r.g.dag_longest_path_length(),
        lambda r: nx.dag_longest_path_length(r.g),
        None,
        (as_float, as_float, None),
        "equal",
    )
    add(
        "Transitive reduction",
        "Directed graphs",
        "power_grid_dag",
        lambda r: r.g.transitive_reduction(),
        lambda r: nx.transitive_reduction(r.g),
        None,
        (lambda g, r: size_of(g),) * 2 + (None,),
        "equal",
    )
    add(
        "Triad census",
        "Directed graphs",
        "gnutella",
        lambda r: r.g.triadic_census(),
        lambda r: nx.triadic_census(r.g),
        lambda r: r.g.triad_census(),
        (as_is, as_is, lambda res, r: dict(zip(TRIADS, list(res)))),
        "equal",
    )
    add(
        "Reciprocity",
        "Directed graphs",
        "wiki_vote",
        lambda r: r.g.reciprocity(),
        lambda r: nx.reciprocity(r.g),
        lambda r: r.g.reciprocity(),
        (as_float,) * 3,
        "close",
    )

    # Matching, coloring and covering
    add(
        "Maximum weight matching",
        "Matching and coloring",
        "power_grid_w",
        lambda r: r.g.maximum_weight_matching(),
        lambda r: nx.max_weight_matching(r.g),
        None,
        (
            lambda res, r: sum(r.g.get_edge(e).weight for e in res),
            lambda res, r: sum(r.g[a][b]["weight"] for a, b in res),
            None,
        ),
        "close",
    )
    add(
        "Greedy coloring",
        "Matching and coloring",
        "condmat",
        lambda r: r.g.greedy_color(),
        lambda r: nx.greedy_color(r.g),
        lambda r: r.g.vertex_coloring_greedy(),
        (
            lambda res, r: proper_coloring(ec_nodes(res, r), r),
            proper_coloring,
            lambda res, r: proper_coloring(dict(enumerate(res)), r),
        ),
        "valid",
    )
    add(
        "Dominating set",
        "Matching and coloring",
        "condmat",
        lambda r: r.g.dominating_set(),
        lambda r: nx.dominating_set(r.g),
        None,
        (lambda res, r: dominating([v - 1 for v in res], r), dominating, None),
        "valid",
    )
    add(
        "Maximal independent set",
        "Matching and coloring",
        "condmat",
        lambda r: r.g.maximal_independent_set(seed=1),
        lambda r: nx.maximal_independent_set(r.g, seed=1),
        None,
        (lambda res, r: independent([v - 1 for v in res], r), independent, None),
        "valid",
    )

    # Structure
    add(
        "Degree assortativity",
        "Structure",
        "condmat",
        lambda r: r.g.assortativity_degree(),
        lambda r: nx.degree_assortativity_coefficient(r.g),
        lambda r: r.g.assortativity_degree(directed=False),
        (as_float,) * 3,
        "close",
    )
    add(
        "Girth",
        "Structure",
        "power_grid",
        lambda r: r.g.girth(),
        lambda r: nx.girth(r.g),
        lambda r: r.g.girth(),
        (as_float,) * 3,
        "equal",
    )
    add(
        "Planarity test",
        "Structure",
        "power_grid",
        lambda r: r.g.is_planar(),
        lambda r: nx.is_planar(r.g),
        None,
        (as_is, as_is, None),
        "equal",
    )
    add(
        "Algebraic connectivity",
        "Structure",
        "power_grid",
        lambda r: r.g.algebraic_connectivity(),
        lambda r: nx.algebraic_connectivity(r.g),
        None,
        (as_float, as_float, None),
        "close",
        tol=1e-4,
    )
    add(
        "Isomorphism with a shuffled copy",
        "Structure",
        "power_grid",
        lambda r: r.g.is_isomorphic(r.other),
        lambda r: nx.is_isomorphic(r.g, r.other),
        lambda r: r.g.isomorphic(r.other),
        (as_is,) * 3,
        "equal",
        extra=shuffled,
    )
    add(
        "Weisfeiler-Lehman hash",
        "Structure",
        "condmat",
        lambda r: r.g.weisfeiler_lehman_graph_hash(),
        lambda r: nx.weisfeiler_lehman_graph_hash(r.g),
        None,
        (as_is, as_is, None),
        "equal",
    )
    add(
        "Line graph",
        "Structure",
        "condmat",
        lambda r: r.g.line_graph(),
        lambda r: nx.line_graph(r.g),
        lambda r: r.g.linegraph(),
        (lambda g, r: size_of(g),) * 3,
        "equal",
    )
    add(
        "Jaccard coefficient, 20,000 pairs",
        "Structure",
        "condmat",
        lambda r: r.g.jaccard_coefficient(r.other),
        lambda r: list(nx.jaccard_coefficient(r.g, r.other)),
        lambda r: r.g.similarity_jaccard(pairs=r.other, loops=False),
        (
            lambda res, r: [x for _, _, x in res],
            lambda res, r: [x for _, _, x in res],
            lambda res, r: list(res),
        ),
        "close",
        extra=lambda d, lib: [
            (d.labels[a], d.labels[b]) if lib == E else (a, b) for a, b in jaccard_pairs(d)
        ],
    )

    # Generators
    gen = (lambda g, r: size_of(g),) * 3
    add(
        f"G(n, p), {N_GEN:,} nodes",
        "Generators",
        None,
        lambda r: ec.Graph().add_gnp_graph(N_GEN, 10 / N_GEN, seed=1),
        lambda r: nx.fast_gnp_random_graph(N_GEN, 10 / N_GEN, seed=1),
        lambda r: ig.Graph.Erdos_Renyi(n=N_GEN, p=10 / N_GEN),
        gen,
        "counts",
        tol=0.02,
    )
    add(
        f"Barabasi-Albert, {N_GEN:,} nodes",
        "Generators",
        None,
        lambda r: ec.Graph().add_pa_graph(N_GEN, m=3, seed=1),
        lambda r: nx.barabasi_albert_graph(N_GEN, 3, seed=1),
        lambda r: ig.Graph.Barabasi(N_GEN, 3),
        gen,
        "counts",
        tol=0.02,
    )
    add(
        f"Watts-Strogatz, {N_GEN:,} nodes",
        "Generators",
        None,
        lambda r: ec.Graph().add_smallworld_graph(N_GEN, k=6, p=0.1, seed=1),
        lambda r: nx.watts_strogatz_graph(N_GEN, 6, 0.1, seed=1),
        lambda r: ig.Graph.Watts_Strogatz(1, N_GEN, 3, 0.1),
        gen,
        "counts",
        tol=0.02,
    )
    add(
        f"Random 3-regular, {N_GEN:,} nodes",
        "Generators",
        None,
        lambda r: ec.Graph().add_random_regular_graph(N_GEN, 3, seed=1),
        lambda r: nx.random_regular_graph(3, N_GEN, seed=1),
        lambda r: ig.Graph.K_Regular(N_GEN, 3),
        gen,
        "counts",
        tol=0.0,
    )
    add(
        "2-D grid, 300 x 300",
        "Generators",
        None,
        lambda r: ec.Graph().add_grid_2d(300, 300),
        lambda r: nx.grid_2d_graph(300, 300),
        lambda r: ig.Graph.Lattice([300, 300], circular=False),
        gen,
        "counts",
        tol=0.0,
    )

    # Layouts
    add(
        "Spring layout (Fruchterman-Reingold)",
        "Layout",
        "power_grid",
        lambda r: r.g.layout_spring(seed=1, return_dict=True),
        lambda r: nx.spring_layout(r.g, seed=1),
        lambda r: r.g.layout_fruchterman_reingold(),
        (None,) * 3,
        "none",
        note="each library's default number of iterations",
    )
    add(
        "Kamada-Kawai layout",
        "Layout",
        "football",
        lambda r: r.g.layout_kamada_kawai(return_dict=True),
        lambda r: nx.kamada_kawai_layout(r.g),
        lambda r: r.g.layout_kamada_kawai(),
        (None,) * 3,
        "none",
    )
    return cases


CASES = {case.task: case for case in _cases()}


def run_case(task: str, library: str, repeat: int = 5, budget: float = 1.0) -> dict:
    """Time one task in one library, and reduce its result to the common form."""
    case = CASES[task]
    data = dataset(case.data) if case.data is not None else None
    fn = case.run[library]
    runs = []

    def setup():
        runs.append(Run(data, library, case.extra))
        return runs[-1]

    seconds, repeats, result = best_of(fn, setup, repeat=repeat, budget=budget)
    convert = case.out.get(library)
    value = convert(result, runs[-1]) if convert is not None else None
    reply = {"status": "ok", "seconds": seconds, "repeats": repeats, "value": value}
    if data is not None:
        reply["nodes"], reply["edges"] = data.n, len(data.pairs)
    return reply
