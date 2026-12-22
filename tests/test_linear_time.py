"""Methods that are linear in principle stay linear in practice, and still give the right
results.

The growth tests time each method on a sparse graph and on one eight times larger. A linear
method takes about eight times as long on the larger one, and a quadratic one about sixty-four
times, so a ratio above 24 is taken as quadratic. Each time is the best of three calls, and a
call that takes under 5 ms on the larger graph passes outright: a quadratic method can't be that
fast at 16,000 nodes, and at that scale timer noise would dominate the ratio. A higher ratio
only fails once four more rounds of timing both sizes haven't brought it down. The growth tests
are `serial`, run on their own after the parallel run: beside other tests, the larger graph,
which no longer fits in the cache, slows down far more than the smaller one. They're skipped where
`CI` is set, as shared runners slow down unevenly enough to fail them now and then; run them
locally with `-m serial`.
"""

import functools
import gc
import itertools
import os
import random
import time
from fractions import Fraction

import networkx as nx
import polars as pl
import pytest

import edgecase as ec

SMALL, LARGE = 2_000, 16_000


def sparse(n, directed=False, seed=0, acyclic=False):
    """A path through nodes "0" to str(n - 1) plus n random chords (no self-loops), each from
    the smaller node to the larger if `acyclic`."""
    rng = random.Random(seed)
    src = [*range(n - 1), *(rng.randrange(n) for _ in range(n))]
    dst = [*range(1, n), *(rng.randrange(n) for _ in range(n))]
    pairs = [(s, t) for s, t in zip(src, dst) if s != t]
    if acyclic:
        pairs = [(min(s, t), max(s, t)) for s, t in pairs]
    edges = pl.DataFrame({"source": [s for s, _ in pairs], "target": [t for _, t in pairs]})
    return ec.Graph(directed=directed, edges_df=edges)


def chain(n, directed=False, closed=False):
    """Nodes "0" to str(n - 1) joined in a path, or in a cycle if `closed`."""
    ends = [*range(1, n), *([0] if closed else [])]
    edges = pl.DataFrame({"source": range(len(ends)), "target": ends})
    return ec.Graph(directed=directed, edges_df=edges)


def best_time(g, call, n, best=float("inf")):
    """The best of `best` and three timed calls, with garbage collection off."""
    gc.disable()
    try:
        for _ in range(3):
            start = time.perf_counter()
            call(g, n)
            best = min(best, time.perf_counter() - start)
    finally:
        gc.enable()
    return best


def delete_every_other(g, what):
    """Delete every other node, or every other edge, of `g` through a selection."""
    if what == "nodes":
        g.select_nodes_by_id(g.get_node_ids(limit=None)[::2]).delete_nodes_ws()
    else:
        g.select_edges_by_id(g.get_edge_ids(limit=None)[::2]).delete_edges_ws()


def select_all_then(trav):
    def call(g, n):
        g.clear_selection()
        g.select_nodes_by_id(g.get_node_ids(limit=None))
        getattr(g, trav)()

    return call


def weighted_dominating_set(g, n):
    g.set_node_attrs("w", {v: 1.0 + v % 3 for v in g.get_node_ids(limit=None)})
    g.minimum_weighted_dominating_set(node_weight_attr="w")


def directed(n):
    return sparse(n, directed=True)


def acyclic(n):
    return sparse(n, directed=True, acyclic=True)


@functools.cache
def twin(n):
    """A second copy of `sparse(n)`, built once, to match against."""
    return sparse(n)


def torus(n):
    """A square grid of about n nodes that wraps around: simple, 4-regular, 4-edge-connected."""
    side = round(n**0.5)
    cells = range(side * side)
    right = [r * side + (c + 1) % side for r in range(side) for c in range(side)]
    down = [(r + 1) % side * side + c for r in range(side) for c in range(side)]
    return ec.Graph(edges_df=pl.DataFrame({"source": [*cells, *cells], "target": [*right, *down]}))


def doubled_torus(n):
    """`torus(n)` with one edge doubled, so no longer simple."""
    g = torus(n)
    g.add_edge("0", "1")
    return g


def circulant(n):
    """Nodes 0 to n - 1 in a ring, each with arcs to the next three: 3-edge-connected, with
    every way back from a node to the ones before it a third of the way round."""
    pairs = [(i, (i + step) % n) for i in range(n) for step in (1, 2, 3)]
    edges = pl.DataFrame({"source": [s for s, _ in pairs], "target": [t for _, t in pairs]})
    return ec.Graph(directed=True, edges_df=edges)


def k5_chain(n):
    """About n / 5 copies of K5 in a row, each joined to the next by two edges: 2-edge-connected,
    with every node of degree 4 or more."""
    blocks = n // 5
    k5 = list(itertools.combinations(range(5), 2))
    pairs = [(5 * b + i, 5 * b + j) for b in range(blocks) for i, j in k5]
    pairs += [(5 * b + i, 5 * b + 5 + i) for b in range(blocks - 1) for i in (0, 1)]
    edges = pl.DataFrame({"source": [s for s, _ in pairs], "target": [t for _, t in pairs]})
    return ec.Graph(edges_df=edges)


GROWTH = {
    "bridges": (directed, lambda g, n: g.bridges()),
    "has_bridges": (lambda n: chain(n, True, True), lambda g, n: g.has_bridges()),
    "reachable_nodes": (directed, lambda g, n: g.reachable_nodes("0")),
    "get_neighbors_in": (
        directed,
        lambda g, n: [g.get_neighbors(v, mode="in") for v in g.get_node_ids(limit=None)],
    ),
    "get_neighbors_all": (
        directed,
        lambda g, n: [g.get_neighbors(v, mode="all") for v in g.get_node_ids(limit=None)],
    ),
    # each call deletes from a fresh copy of the graph
    "delete_nodes_ws": (sparse, lambda g, n: delete_every_other(sparse(n), "nodes")),
    "delete_edges_ws": (sparse, lambda g, n: delete_every_other(sparse(n), "edges")),
    "local_bridges_path": (chain, lambda g, n: g.local_bridges()),
    "local_bridges_no_span": (sparse, lambda g, n: g.local_bridges(with_span=False)),
    "k_core": (sparse, lambda g, n: g.k_core(2)),
    "k_core_directed": (directed, lambda g, n: g.k_core(2)),
    "k_truss": (sparse, lambda g, n: g.k_truss(3)),
    "maximum_independent_set": (sparse, lambda g, n: g.maximum_independent_set()),
    "minimum_weighted_dominating_set": (sparse, weighted_dominating_set),
    "is_dominating_set": (directed, lambda g, n: g.is_dominating_set(g.dominating_set())),
    # the nodes worth moving wait in a heap of gains
    "maximum_cut": (sparse, lambda g, n: g.maximum_cut(seed=1)),
    "minimum_edge_cut": (directed, lambda g, n: g.minimum_edge_cut("0", str(n - 1))),
    "minimum_node_cut": (directed, lambda g, n: g.minimum_node_cut("0", str(n - 1))),
    "minimum_cut_value": (sparse, lambda g, n: g.minimum_cut_value("0", str(n - 1))),
    "node_connectivity_between": (
        sparse,
        lambda g, n: g.node_connectivity_between("0", str(n - 1)),
    ),
    "edge_connectivity": (directed, lambda g, n: g.edge_connectivity()),
    "edge_connectivity_undirected": (sparse, lambda g, n: g.edge_connectivity()),
    "edge_connectivity_bridgeless": (torus, lambda g, n: g.edge_connectivity()),
    # flows from the nodes before, in breadth-first order one way and then the other
    "edge_connectivity_circulant": (circulant, lambda g, n: g.edge_connectivity()),
    # parallel edges: contractions, then a Gomory-Hu tree cut off at the smallest cut so far
    "edge_connectivity_multigraph": (doubled_torus, lambda g, n: g.edge_connectivity()),
    "edge_connectivity_doubled_cycle": (
        lambda n: from_pairs(2 * [(str(i), str((i + 1) % n)) for i in range(n)]),
        lambda g, n: g.edge_connectivity(),
    ),
    "is_locally_k_edge_connected": (
        sparse,
        lambda g, n: g.is_locally_k_edge_connected("0", str(n - 1), 2),
    ),
    "single_source_shortest_path": (sparse, lambda g, n: g.single_source_shortest_path("0")),
    "multi_source_shortest_path": (
        sparse,
        lambda g, n: g.multi_source_shortest_path([str(i) for i in range(0, n, 2)]),
    ),
    "edge_subgraph": (sparse, lambda g, n: g.edge_subgraph(g.get_edge_ids(limit=None))),
    "edge_lookups": (
        sparse,
        lambda g, n: [g.get_node_ids_by_edge_id(e) for e in g.get_edge_ids(limit=None)],
    ),
    "select_nodes_in_neighborhood": (
        directed,
        lambda g, n: g.select_nodes_in_neighborhood(["0", "1"], k=n, mode="all"),
    ),
    "trav_out": (directed, select_all_then("trav_out")),
    "trav_in": (directed, select_all_then("trav_in")),
    "trav_both": (directed, select_all_then("trav_both")),
    "random_walk_in": (
        directed,
        lambda g, n: g.random_walk("0", n, mode="in", seed=1, return_list=True),
    ),
    "random_edge_walk_in": (
        directed,
        lambda g, n: g.random_edge_walk("0", n, mode="in", seed=1, return_list=True),
    ),
    "is_connected": (sparse, lambda g, n: g.is_connected()),
    "is_eulerian": (lambda n: chain(n, True, True), lambda g, n: g.is_eulerian()),
    "average_neighbor_degree_in": (
        directed,
        lambda g, n: g.average_neighbor_degree(source_mode="in", target_mode="in"),
    ),
    # not bipartite, so the step log names an odd cycle
    "is_bipartite": (sparse, lambda g, n: g.is_bipartite()),
    "which_mutual": (directed, lambda g, n: g.which_mutual()),
    "k_edge_components": (sparse, lambda g, n: g.k_edge_components(2)),
    "k_edge_components_directed": (directed, lambda g, n: g.k_edge_components(1)),
    "k_edge_subgraphs": (sparse, lambda g, n: g.k_edge_subgraphs(2)),
    "k_edge_components_k4": (torus, lambda g, n: g.k_edge_components(4)),
    "k_edge_subgraphs_k4": (torus, lambda g, n: g.k_edge_subgraphs(4)),
    # pieces with cuts smaller than k: maximum-adjacency merges, then a threshold Gomory-Hu tree
    "k_edge_components_k3": (k5_chain, lambda g, n: g.k_edge_components(3)),
    "k_edge_subgraphs_k3": (k5_chain, lambda g, n: g.k_edge_subgraphs(3)),
    "k_edge_components_sparse_k3": (sparse, lambda g, n: g.k_edge_components(3)),
    "k_edge_subgraphs_sparse_k3": (sparse, lambda g, n: g.k_edge_subgraphs(3)),
    # passes both ways over each block, splitting it at each cut smaller than k
    "k_edge_components_circulant_k3": (circulant, lambda g, n: g.k_edge_components(3)),
    "k_edge_subgraphs_circulant_k3": (circulant, lambda g, n: g.k_edge_subgraphs(3)),
    "k_edge_components_directed_k2": (directed, lambda g, n: g.k_edge_components(2)),
    "k_edge_subgraphs_directed_k2": (directed, lambda g, n: g.k_edge_subgraphs(2)),
    "k_edge_augmentation": (sparse, lambda g, n: g.k_edge_augmentation(2)),
    "network_robustness": (sparse, lambda g, n: g.network_robustness(return_dict=True)),
    "minimum_spanning_arborescence": (directed, lambda g, n: g.minimum_spanning_arborescence()),
    "maximum_branching": (directed, lambda g, n: g.maximum_branching()),
    # the first tree of the ranked iterators takes one solve, not one per tree edge
    "iter_spanning_arborescences": (directed, lambda g, n: next(g.iter_spanning_arborescences())),
    "iter_spanning_trees": (sparse, lambda g, n: next(g.iter_spanning_trees())),
    "contract_nodes_multi": (
        sparse,
        lambda g, n: g.contract_nodes_multi([str(i) for i in range(0, n, 4)]),
    ),
    # one blossom stage per matched pair
    "minimum_edge_cover": (sparse, lambda g, n: g.minimum_edge_cover()),
    "maximum_weight_matching": (sparse, lambda g, n: g.maximum_weight_matching()),
    "is_cograph": (sparse, lambda g, n: g.is_cograph()),
    # maximum cardinality search with the nodes bucketed by count
    "is_chordal_tree": (chain, lambda g, n: g.is_chordal()),
    "chordal_graph_cliques_tree": (chain, lambda g, n: g.chordal_graph_cliques()),
    # each odd node searches only as far as its nearest unpaired odd nodes
    "eulerize": (sparse, lambda g, n: g.eulerize()),
    # the VF2++ matching order, kept in ordered sets
    "is_isomorphic": (sparse, lambda g, n: g.is_isomorphic(twin(n))),
    "find_isomorphism": (sparse, lambda g, n: g.find_isomorphism(twin(n))),
    # the strongly connected components that the start nodes need come from splitting the
    # graph's, not from a search for each node
    "simple_cycles_directed": (lambda n: chain(n, True, True), lambda g, n: g.simple_cycles()),
    "simple_cycles_acyclic": (acyclic, lambda g, n: g.simple_cycles()),
    # one resumed DFS for the cycles, an incremental topological order for the put-back
    "minimum_feedback_edge_set": (directed, lambda g, n: g.minimum_feedback_edge_set()),
    # one shortest-path search from all n / 10 terminals at once
    "steiner_tree": (sparse, lambda g, n: g.steiner_tree([str(i) for i in range(0, n, 10)])),
    # one search from the growing tree, settled only as far as the next prize node needs
    "prize_collecting_steiner_tree": (
        sparse,
        lambda g, n: g.prize_collecting_steiner_tree({str(i): 8.0 for i in range(0, n, 100)}),
    ),
    "prize_collecting_steiner_tree (path)": (
        chain,
        lambda g, n: g.prize_collecting_steiner_tree({str(i): 11.0 for i in range(0, n, 10)}),
    ),
    # edge counts into the module kept as it grows, the candidates in a heap
    "expand_seed_set": (
        sparse,
        lambda g, n: g.expand_seed_set([str(i) for i in range(5)], max_size=n // 2),
    ),
}


# Ratios allowed above 24. Putting removed edges back while keeping the graph acyclic takes
# O(m^1.5) time in all, about 23 times as long on the larger graph.
LIMITS = {"minimum_feedback_edge_set": 40}


@pytest.mark.serial
@pytest.mark.skipif(bool(os.environ.get("CI")), reason="timings on shared runners are too noisy")
@pytest.mark.parametrize("name", list(GROWTH))
def test_grows_linearly(name):
    make, call = GROWTH[name]
    limit = LIMITS.get(name, 24)
    big, little = make(LARGE), make(SMALL)
    large = best_time(big, call, LARGE)
    if large < 0.005:
        return
    small = best_time(little, call, SMALL)
    # A busy machine stalls now and then for longer than a whole call; a quadratic method is
    # slow on every round, so the sizes are timed again before a high ratio counts
    for _ in range(4):
        if large / max(small, 1e-6) < limit:
            return
        large = best_time(big, call, LARGE, large)
        small = best_time(little, call, SMALL, small)
    ratio = large / max(small, 1e-6)
    assert ratio < limit, f"{name}: {small:.4f}s at {SMALL}, {large:.4f}s at {LARGE}"


def random_multigraph(seed, directed, n_max=12):
    """A small random graph with parallel edges and self-loops, and its (source, target) labels."""
    rng = random.Random(seed)
    n = rng.randrange(2, n_max)
    pairs = [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randrange(1, 3 * n))]
    edges = pl.DataFrame({"source": [s for s, _ in pairs], "target": [t for _, t in pairs]})
    return ec.Graph(directed=directed, edges_df=edges)


def edge_ends(g):
    return {e: g.get_node_ids_by_edge_id(e) for e in g.get_edge_ids(limit=None)}


def reaches(g, start, goal):
    """Whether `goal` can be reached from `start` along edge directions."""
    seen, stack = {start}, [start]
    while stack:
        for nxt in g.get_neighbors(stack.pop()):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return goal in seen


@pytest.mark.parametrize("seed", range(40))
def test_directed_bridges_are_edges_on_no_cycle(seed):
    # u -> v lies on a cycle exactly when v can reach u; self-loops are cycles on their own
    g = random_multigraph(seed, directed=True)
    expected = [e for e, (u, v) in edge_ends(g).items() if not reaches(g, v, u)]
    assert sorted(g.bridges()) == sorted(expected)
    assert g.has_bridges() is bool(expected)


def from_pairs(pairs, directed=False):
    edges = pl.DataFrame({"source": [s for s, _ in pairs], "target": [t for _, t in pairs]})
    return ec.Graph(directed=directed, edges_df=edges)


def test_directed_bridges_parallel_edges_and_self_loops():
    g = from_pairs([("a", "b"), ("a", "b"), ("b", "b"), ("b", "c"), ("c", "b")], directed=True)
    # both copies of a -> b are bridges (nothing leads back to a); the rest lie on cycles
    assert sorted(g.bridges()) == sorted(g.find_edge_ids("a", "b"))
    assert g.has_bridges() is True
    assert chain(10, directed=True, closed=True).has_bridges() is False


@pytest.mark.parametrize("seed", range(20))
def test_get_neighbors_in_and_all_order(seed):
    g = random_multigraph(seed, directed=True)
    ends = edge_ends(g)
    for v in g.get_node_ids(limit=None):
        preds = list(dict.fromkeys(s for s, t in ends.values() if t == v))
        out = g.get_neighbors(v, mode="out")
        assert g.get_neighbors(v, mode="in") == preds
        assert g.get_neighbors(v, mode="all") == out + [p for p in preds if p not in out]


@pytest.mark.parametrize("seed", range(20))
def test_reachable_nodes_is_the_weak_component(seed):
    g = random_multigraph(seed, directed=True)
    h = nx.MultiGraph(list(edge_ends(g).values()))
    h.add_nodes_from(g.get_node_ids(limit=None))
    for v in g.get_node_ids(limit=None):
        assert g.reachable_nodes(v) == sorted(nx.node_connected_component(h, v) - {v})


def simple_graph(seed, n=14, m=30):
    rng = random.Random(seed)
    pairs = {tuple(sorted(rng.sample(range(n), 2))) for _ in range(m)}
    edges = pl.DataFrame({"source": [s for s, _ in pairs], "target": [t for _, t in pairs]})
    g = ec.Graph(edges_df=edges)
    h = nx.Graph()
    h.add_edges_from((str(s), str(t)) for s, t in pairs)
    return g, h


def labelled_edges(g):
    return {frozenset(g.get_label_from_id(x) for x in ends) for ends in edge_ends(g).values()}


@pytest.mark.parametrize("seed", range(30))
def test_k_core_and_k_truss_match_networkx(seed):
    g, h = simple_graph(seed)
    for k in range(1, 5):
        core = g.k_core(k)
        assert labelled_edges(core) == {frozenset(e) for e in nx.k_core(h, k).edges()}
    for k in range(3, 6):
        truss = g.k_truss(k)
        assert labelled_edges(truss) == {frozenset(e) for e in nx.k_truss(h, k).edges()}


def test_k_truss_keeps_parallel_edges_together():
    g = from_pairs([("a", "b"), ("a", "b"), ("b", "c"), ("c", "a"), ("c", "d")])
    truss = g.k_truss(3)
    # the doubled a-b edge is on the triangle twice over; c-d is on none
    assert sorted(truss.get_label_from_id(v) for v in truss.get_node_ids()) == ["a", "b", "c"]
    assert len(truss.get_edge_ids()) == 4


@pytest.mark.parametrize("seed", range(30))
def test_flow_cuts_match_networkx(seed):
    g, h = simple_graph(seed, n=10, m=22)
    nodes = sorted(h.nodes)
    s, t = nodes[0], nodes[-1]
    if not nx.has_path(h, s, t):
        return
    sid, tid = g.get_id_from_label(s), g.get_id_from_label(t)
    value = nx.edge_connectivity(h, s, t)
    assert g.minimum_cut_value(s, t) == value
    cut = g.minimum_edge_cut(s, t)
    assert len(cut) == value
    rest = h.copy()
    rest.remove_edges_from((g.get_label_from_id(a), g.get_label_from_id(b)) for a, b in cut)
    assert not nx.has_path(rest, s, t)
    assert g.is_locally_k_edge_connected(s, t, 2) is (value >= 2)
    if not h.has_edge(s, t):
        k = nx.node_connectivity(h, s, t)
        assert g.node_connectivity_between(s, t) == k
        node_cut = g.minimum_node_cut(s, t)
        assert len(node_cut) == k and sid not in node_cut and tid not in node_cut
        rest = h.copy()
        rest.remove_nodes_from(g.get_label_from_id(v) for v in node_cut)
        assert not nx.has_path(rest, s, t)


def smallest_cut(g):
    """The fewest edges leaving any proper subset of the nodes, by trying every subset."""
    nodes = g.get_node_ids(limit=None)
    ends = [(u, v) for u, v in edge_ends(g).values() if u != v]
    best = None
    # the first node is always on the near side, which covers every cut once
    for size in range(len(nodes) - 1):
        for rest in itertools.combinations(nodes[1:], size):
            near = {nodes[0], *rest}
            out = sum(u in near and v not in near for u, v in ends)
            back = sum(v in near and u not in near for u, v in ends)
            cut = min(out, back) if g.is_directed() else out + back
            best = cut if best is None else min(best, cut)
    return best or 0


@pytest.mark.parametrize("seed", range(60))
def test_edge_connectivity_is_the_smallest_cut(seed):
    g = random_multigraph(seed, directed=seed % 2 == 1)
    assert g.edge_connectivity() == smallest_cut(g)


@pytest.mark.parametrize("seed", range(30))
def test_edge_connectivity_matches_networkx(seed):
    rng = random.Random(seed)
    is_directed = seed % 2 == 1
    h = nx.gnp_random_graph(rng.randrange(10, 40), rng.uniform(0.15, 0.6), seed, is_directed)
    h.remove_nodes_from(list(nx.isolates(h)))
    g = from_pairs([(str(u), str(v)) for u, v in h.edges], directed=is_directed)
    assert g.edge_connectivity() == nx.edge_connectivity(h)


def clusters(seed):
    """Up to four random dense clusters, each joined to the ones before by up to three edges (a
    one-node cluster may be left isolated): a simple graph whose smallest cuts are mostly smaller
    than its degrees."""
    rng = random.Random(seed)
    h, base = nx.Graph(), 0
    for _ in range(rng.randrange(1, 5)):
        size = rng.randrange(1, 14)
        p = rng.uniform(0.4, 1)
        h.add_edges_from(
            (base + i, base + j)
            for i, j in itertools.combinations(range(size), 2)
            if rng.random() < p
        )
        h.add_node(base)
        if base:
            for _ in range(rng.randrange(4)):
                h.add_edge(rng.randrange(base), base + rng.randrange(size))
        base += size
    h = nx.relabel_nodes(h, str)
    g = from_pairs(list(h.edges))
    for v in nx.isolates(h):
        g.add_node(v)
    return g, h


@pytest.mark.parametrize("seed", range(40))
def test_edge_connectivity_of_clusters_matches_networkx(seed):
    g, h = clusters(seed)
    assert g.edge_connectivity() == (nx.edge_connectivity(h) if len(h) > 1 else 0)


@pytest.mark.parametrize("seed", range(60))
def test_edge_connectivity_of_multigraphs_is_the_weighted_minimum_cut(seed):
    # A ring of blocks, each joined to the next by a few edges, with edges repeated up to three
    # times: the smallest cut is a block's edges or two of the links, mostly above 2
    rng = random.Random(seed)
    blocks, size = rng.randrange(2, 8), rng.randrange(2, 7)
    pairs = []
    for b in range(blocks):
        here = [b * size + i for i in range(size)]
        pairs += [(u, v) for u, v in itertools.combinations(here, 2)] * rng.randrange(1, 3)
        nxt = (b + 1) % blocks * size
        pairs += [(rng.choice(here), nxt + rng.randrange(size)) for _ in range(rng.randrange(1, 4))]
    pairs += [(u, v) for u, v in pairs if rng.random() < 0.2]
    h = nx.Graph()
    for u, v in pairs:
        if u != v:
            h.add_edge(u, v, weight=h.get_edge_data(u, v, {"weight": 0})["weight"] + 1)
    g = from_pairs([(str(u), str(v)) for u, v in pairs])
    assert g.edge_connectivity() == nx.stoer_wagner(h)[0]


@pytest.mark.parametrize("seed", range(40))
def test_k_edge_components_for_larger_k_match_networkx(seed):
    g, h = clusters(seed)
    if len(h) < 2:
        return  # NetworkX gives no components at all for a single node
    for k in (3, 4, 5):
        for ours, theirs in (
            (g.k_edge_components(k), nx.k_edge_components(h, k)),
            (g.k_edge_subgraphs(k), nx.k_edge_subgraphs(h, k)),
        ):
            got = sorted(sorted(g.get_label_from_id(v) for v in c) for c in ours)
            assert got == sorted(sorted(c) for c in theirs)


def test_k_edge_components_of_a_k5_chain():
    g = k5_chain(30)

    def larger(groups):
        return sorted(sorted(int(g.get_label_from_id(v)) for v in c) for c in groups if len(c) > 1)

    k5s = [[5 * b + i for i in range(5)] for b in range(6)]
    for k in (3, 4):
        assert larger(g.k_edge_components(k)) == larger(g.k_edge_subgraphs(k)) == k5s
    # nodes 0 and 1 of a block have more paths through the neighboring blocks, but no more edges
    # among themselves
    assert larger(g.k_edge_components(5)) == [[5 * b, 5 * b + 1] for b in range(6)]
    assert larger(g.k_edge_components(6)) == [[5 * b, 5 * b + 1] for b in range(1, 5)]
    assert larger(g.k_edge_subgraphs(5)) == []


def test_edge_connectivity_checks_every_node():
    # x has the fewest edges (3), and only the two edges into the K5 cut it to 2
    big = [f"a{i}" for i in range(50)]
    small = [f"b{i}" for i in range(5)]
    pairs = [*itertools.combinations(big, 2), *itertools.combinations(small, 2)]
    pairs += [("x", "a0"), ("x", "a1"), ("x", "a2"), ("a3", "b0"), ("a4", "b1")]
    assert from_pairs(pairs).edge_connectivity() == 2
    # weakly connected, every node has an edge out, but nothing leads back to a
    one_way = from_pairs([("a", "b"), ("b", "c"), ("c", "b")], directed=True)
    assert one_way.edge_connectivity() == 0
    assert chain(6, directed=True, closed=True).edge_connectivity() == 1


@pytest.mark.parametrize("seed", range(30))
def test_k_edge_components_for_small_k_match_networkx(seed):
    g, h = simple_graph(seed, n=16, m=24)
    for k in (1, 2):
        expected = sorted(sorted(c) for c in nx.k_edge_components(h, k))
        for groups in (g.k_edge_components(k), g.k_edge_subgraphs(k)):
            assert sorted(sorted(g.get_label_from_id(v) for v in c) for c in groups) == expected
    d = nx.gnp_random_graph(16, 0.15, seed=seed, directed=True)
    dg = from_pairs([(str(u), str(v)) for u, v in d.edges], directed=True)
    d = d.subgraph({x for e in d.edges for x in e})
    expected = sorted(sorted(str(v) for v in c) for c in nx.strongly_connected_components(d))
    for groups in (dg.k_edge_components(1), dg.k_edge_subgraphs(1)):
        assert sorted(sorted(dg.get_label_from_id(v) for v in c) for c in groups) == expected


@pytest.mark.parametrize("seed", range(20))
def test_directed_k_edge_components_match_networkx(seed):
    rng = random.Random(seed)
    d = nx.gnp_random_graph(rng.randrange(8, 24), rng.uniform(0.1, 0.4), seed, directed=True)
    d.remove_nodes_from(list(nx.isolates(d)))
    g = from_pairs([(str(u), str(v)) for u, v in d.edges], directed=True)
    for k in (2, 3, 4):
        for ours, theirs in (
            (g.k_edge_components(k), nx.k_edge_components(d, k)),
            (g.k_edge_subgraphs(k), nx.k_edge_subgraphs(d, k)),
        ):
            got = sorted(sorted(g.get_label_from_id(v) for v in c) for c in ours)
            assert got == sorted(sorted(str(v) for v in c) for c in theirs)


def flow_classes(arcs, nodes, k):
    """The classes of `nodes` mutually joined by k arc-disjoint paths both ways, using the arcs
    among them (repeats adding up), by a maximum flow for every pair."""
    h = nx.DiGraph()
    h.add_nodes_from(nodes)
    for s, t in arcs:
        if s != t and s in h and t in h:
            h.add_edge(s, t, capacity=h.get_edge_data(s, t, {"capacity": 0})["capacity"] + 1)
    left, classes = set(nodes), []
    while left:
        first = min(left)
        joined = {first}
        for v in left - joined:
            if min(nx.maximum_flow_value(h, *pair) for pair in ((first, v), (v, first))) >= k:
                joined.add(v)
        classes.append(sorted(joined))
        left -= joined
    return sorted(classes)


@pytest.mark.parametrize("seed", range(40))
def test_directed_k_edge_components_with_repeated_arcs_match_flows(seed):
    # rings of dense blocks, each joined to the next and the one before by a few arcs, with some
    # arcs repeated: cuts below the degrees, found with a pass either way
    rng = random.Random(seed)
    blocks, size = rng.randrange(1, 6), rng.randrange(2, 7)
    arcs = []
    for b in range(blocks):
        here = [b * size + i for i in range(size)]
        arcs += [(u, v) for u in here for v in here if u != v and rng.random() < 0.8]
        nxt = (b + 1) % blocks * size
        arcs += [(rng.choice(here), nxt + rng.randrange(size)) for _ in range(rng.randrange(4))]
        arcs += [(nxt + rng.randrange(size), rng.choice(here)) for _ in range(rng.randrange(4))]
    arcs += [arc for arc in arcs if rng.random() < 0.2]
    arcs = [(s, t) for s, t in arcs if s != t]
    g = from_pairs(arcs, directed=True)
    labels = sorted({v for arc in arcs for v in arc})
    for k in (2, 3, 4):
        got = sorted(sorted(int(g.get_label_from_id(v)) for v in c) for c in g.k_edge_components(k))
        assert got == flow_classes(arcs, labels, k)
        todo, expected = [labels], []
        while todo:
            parts = flow_classes(arcs, todo.pop(), k)
            if len(parts) == 1:
                expected += parts
            else:
                todo += parts
        got = sorted(sorted(int(g.get_label_from_id(v)) for v in c) for c in g.k_edge_subgraphs(k))
        assert got == sorted(expected)


@pytest.mark.parametrize("seed", range(40))
def test_k_edge_components_of_multigraphs_match_flows(seed):
    # Edges repeated up to seven times leave nodes with fewer neighbors than the smallest cut,
    # past what the dominating-set search settles on its own
    rng = random.Random(seed)
    n = rng.randrange(2, 12)
    edges = []
    for s in range(n):
        for t in range(s + 1, n):
            if rng.random() < 0.4:
                edges += [(s, t)] * rng.choice([1, 1, 2, 4, 7])
    g = from_pairs(edges, directed=False)
    labels = sorted({v for edge in edges for v in edge})
    arcs = edges + [(t, s) for s, t in edges]
    for k in (2, 3, 5, 8):
        got = sorted(sorted(int(g.get_label_from_id(v)) for v in c) for c in g.k_edge_components(k))
        assert got == flow_classes(arcs, labels, k)
    if len(labels) > 1:
        h = nx.Graph()
        for s, t in edges:
            h.add_edge(s, t, weight=h.get_edge_data(s, t, {"weight": 0})["weight"] + 1)
        cut = nx.stoer_wagner(h)[0] if nx.is_connected(h) else 0
        assert g.edge_connectivity() == cut


def test_arborescences_over_many_contractions_match_networkx():
    # Tied weights on a path with chords: Edmonds' algorithm contracts about 150 cycles, one
    # after another, each reweighting the in-edges of the ones before
    n = 400
    rng = random.Random(3)
    pairs = {(i, i + 1) for i in range(n - 1)}
    pairs |= {(rng.randrange(n), rng.randrange(n)) for _ in range(n)}
    pairs = sorted((s, t) for s, t in pairs if s != t)
    weights = [1.0 + (s * 31 + t) % 5 for s, t in pairs]
    d = nx.DiGraph()
    d.add_weighted_edges_from((s, t, w) for (s, t), w in zip(pairs, weights))
    g = ec.Graph(
        directed=True,
        weighted=True,
        edges_df=pl.DataFrame(
            {"source": [s for s, _ in pairs], "target": [t for _, t in pairs], "weight": weights}
        ),
    )
    for ours, theirs in (
        (g.minimum_spanning_arborescence(), nx.minimum_spanning_arborescence(d)),
        (g.maximum_spanning_arborescence(), nx.maximum_spanning_arborescence(d)),
        (g.maximum_branching(), nx.maximum_branching(d)),
    ):
        total = sum(g.get_edge(e).weight for e in ours.get_edge_ids(limit=None))
        assert total == theirs.size(weight="weight")


def test_k_edge_components_keep_doubled_edges_together():
    # the doubled a-b edge is no bridge, so a and b stay together for k = 2 (but not k = 3)
    g = from_pairs([("a", "b"), ("a", "b"), ("b", "c"), ("c", "c")])
    label = g.get_label_from_id
    assert [[label(v) for v in c] for c in g.k_edge_components(2)] == [["a", "b"], ["c"]]
    assert len(g.k_edge_components(3)) == 3


@pytest.mark.parametrize("seed", range(20))
def test_network_robustness_matches_recounting(seed):
    g = random_multigraph(seed, directed=seed % 2 == 1, n_max=20)
    h = nx.MultiGraph(list(edge_ends(g).values()))
    h.add_nodes_from(g.get_node_ids(limit=None))
    n = h.number_of_nodes()
    # highest degree first (a self-loop counts twice), ties by ID
    order = sorted(h, key=lambda v: (-h.degree(v), v))
    for steps in (None, 3):
        expected = []
        for i in range(len(order[:steps]) + 1):
            rest = h.subgraph(order[i:])
            biggest = max((len(c) for c in nx.connected_components(rest)), default=0)
            expected.append((i / n, biggest / n))
        assert g.network_robustness(steps=steps, return_dict=True) == expected


def test_maximum_independent_set_picks_fewest_neighbors_then_smallest_id():
    g = chain(5)  # 0 - 1 - 2 - 3 - 4
    ids = {g.get_label_from_id(v): v for v in g.get_node_ids()}
    # the ends tie on one neighbor and the smaller ID goes first; then 2 and 4 tie in turn
    assert g.maximum_independent_set() == sorted(ids[x] for x in ["0", "2", "4"])


@pytest.mark.parametrize("seed", range(30))
def test_greedy_sets_are_valid(seed):
    g = random_multigraph(seed, directed=seed % 2 == 0, n_max=20)
    mis = g.maximum_independent_set()
    assert g.is_independent_set(mis)
    chosen = set(mis)
    for v in g.get_node_ids(limit=None):
        if v not in chosen:  # maximal: every other node has a chosen neighbor
            assert chosen & set(g.get_neighbors(v, mode="all")) - {v}
    g.set_node_attrs("w", {v: float(v % 3) for v in g.get_node_ids(limit=None)})
    assert g.is_dominating_set(g.minimum_weighted_dominating_set(node_weight_attr="w"))
    assert g.is_dominating_set(g.minimum_weighted_dominating_set())


def test_local_bridges_spans_and_ids():
    # a 5-cycle with a tail: each cycle edge's span is 4, the tail edge is a bridge
    g = from_pairs([("0", "1"), ("1", "2"), ("2", "3"), ("3", "4"), ("4", "0"), ("4", "tail")])
    spans = dict(g.local_bridges())
    tail = g.find_edge_ids("4", "tail")[0]
    assert spans.pop(tail) == float("inf")
    assert set(spans.values()) == {4}
    assert g.local_bridges(with_span=False) == sorted([tail, *spans])
    assert dict(chain(50).local_bridges()) == {e: float("inf") for e in chain(50).get_edge_ids()}


@pytest.mark.parametrize("seed", range(20))
def test_local_bridges_without_spans_lists_the_same_edges(seed):
    g = random_multigraph(seed, directed=False, n_max=20)
    assert g.local_bridges(with_span=False) == [e for e, _ in g.local_bridges()]


@pytest.mark.parametrize("seed", range(40))
def test_local_bridge_spans_match_networkx(seed):
    rng = random.Random(seed)
    n = rng.randrange(3, 30)
    pairs = [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randrange(n, 3 * n))]
    weights = [rng.random() * 5 for _ in pairs]
    edges = pl.DataFrame(
        {"source": [s for s, _ in pairs], "target": [t for _, t in pairs], "weight": weights}
    )
    g = ec.Graph(weighted=True, edges_df=edges)
    h = nx.MultiGraph()
    h.add_nodes_from(g.get_node_ids(limit=None))
    for e in g.get_edge_ids(limit=None):
        h.add_edge(*g.get_node_ids_by_edge_id(e), key=e, weight=g.get_edge(e).weight)
    simple = nx.Graph(h)
    for weighted in (False, True):
        spans = dict(g.local_bridges(weighted=weighted))
        expected = {}
        for u, v, e in list(h.edges(keys=True)):
            if u == v or set(simple[u]) & set(simple[v]) - {u, v}:
                continue
            h.remove_edge(u, v, key=e)
            try:
                weight = "weight" if weighted else None
                expected[e] = nx.shortest_path_length(h, u, v, weight=weight)
            except nx.NetworkXNoPath:
                expected[e] = float("inf")
            h.add_edge(u, v, key=e, weight=g.get_edge(e).weight)
        assert spans.keys() == expected.keys()
        for e, span in spans.items():
            assert span == pytest.approx(expected[e], rel=1e-12)


def graph_state(g):
    """Everything a deletion can change, and the IDs the next additions get."""
    ids = g.get_node_ids(limit=None)
    neighbors = [[g.get_neighbors(v, mode=m) for m in ("out", "in", "all")] for v in ids]
    selected = sorted(g.get_selected_node_ids()), sorted(g.get_selected_edge_ids())
    state = ids, edge_ends(g), neighbors, selected
    g.add_node("new")
    if ids:
        g.add_edge(ids[0], "new")
    return state, g.get_node_ids(limit=None)[-1:], g.get_edge_ids(limit=None)[-1:]


@pytest.mark.parametrize("seed", range(60))
def test_bulk_deletes_match_one_at_a_time(seed):
    # parallel edges and self-loops: each edge leaves both of its ends' adjacency lists
    rng = random.Random(seed)
    directed = seed % 2 == 0
    for what in ("nodes", "edges"):
        bulk, single = random_multigraph(seed, directed), random_multigraph(seed, directed)
        if what == "nodes":
            nodes = bulk.get_node_ids(limit=None)
            nodes = rng.sample(nodes, rng.randrange(len(nodes) + 1))
            bulk.select_nodes_by_id(nodes).delete_nodes_ws()
            for v in nodes:
                single.delete_node(v)
        else:
            edges = bulk.get_edge_ids(limit=None)
            edges = rng.sample(edges, rng.randrange(len(edges) + 1))
            bulk.select_edges_by_id(edges).delete_edges_ws()
            for e in edges:
                single.delete_edge_by_id(e)
        assert graph_state(bulk) == graph_state(single)


def test_edge_deletions_record_the_removed_edges():
    g = from_pairs([("a", "b"), ("b", "c"), ("c", "c")])
    ab, bc, cc = g.get_edge_ids()
    g.delete_edge_by_id(ab)
    assert g.steps[-1].delta.edges_removed == [("a", "b")]
    g.select_edges_by_id([bc, cc]).delete_edges_ws()
    step = g.steps[-1]
    assert step.method == "delete_edges_ws"
    assert sorted(step.delta.edges_removed) == [("b", "c"), ("c", "c")]


def test_edge_lookups_stay_correct_around_edits():
    g = chain(40)
    ends = edge_ends(g)  # enough lookups to build the edge index
    first, *rest = sorted(ends)
    g.delete_edge_by_id(first)
    assert g.get_node_ids_by_edge_id(first) is None
    assert all(g.get_node_ids_by_edge_id(e) == ends[e] for e in rest)
    g.add_edge("0", "39")
    new = g.find_edge_ids("0", "39")[0]
    assert g.get_node_ids_by_edge_id(new) == (g.get_id_from_label("0"), g.get_id_from_label("39"))
    # a loop that looks an edge up and then deletes it
    for e in rest:
        assert g.get_node_ids_by_edge_id(e) == ends[e]
        g.delete_edge_by_id(e)
        assert g.get_node_ids_by_edge_id(e) is None
    assert g.get_edge_ids() == [new]


def test_edge_subgraph_reports_the_first_missing_edge():
    g = chain(10)
    ids = g.get_edge_ids()
    sub = g.edge_subgraph(ids[2:5])
    assert sorted(sub.get_edge_ids()) == sorted(ids[2:5])
    with pytest.raises(ValueError, match="Edge with ID 998 not found"):
        g.edge_subgraph([ids[0], 998, 999])


@pytest.mark.parametrize("seed", range(60))
def test_is_bipartite_names_an_odd_cycle(seed):
    g = random_multigraph(seed, directed=False)
    h = nx.Graph((u, v) for u, v in edge_ends(g).values() if u != v)
    h.add_nodes_from(g.get_node_ids(limit=None))
    g.is_bipartite()
    step = g.steps[-1]
    if nx.is_bipartite(h):  # self-loops aside
        assert "odd cycle" not in step.narration
        return
    cycle = [g.get_id_from_label(x) for x in step.delta.nodes_selected]
    assert len(cycle) % 2 == 1 and len(cycle) >= 3
    assert all(h.has_edge(cycle[i - 1], cycle[i]) for i in range(len(cycle)))
    assert cycle[0] == min(cycle) and cycle[1] < cycle[-1]


@pytest.mark.parametrize("seed", range(20))
def test_which_mutual_pairs_each_edge_with_its_reverses(seed):
    g = random_multigraph(seed, directed=True)
    ends = edge_ends(g)
    expected = sorted(
        (a, b)
        for a in ends
        for b in ends
        if a < b and ends[a][0] != ends[a][1] and ends[a] == ends[b][::-1]
    )
    assert sorted(g.which_mutual()) == expected


@pytest.mark.parametrize("is_directed", [False, True])
@pytest.mark.parametrize("steps", [0, 3])
def test_random_edge_walk_checks_mode(is_directed, steps):
    with pytest.raises(ValueError, match="Invalid mode"):
        chain(5, directed=is_directed).random_edge_walk("0", steps, mode="sideways")


def contracted(g, nodes, self_loops):
    """The graph, or the error, from merging `nodes` into the first one at a time."""
    from edgecase._core import contract_nodes

    inner = g._graph
    try:
        for node in nodes[1:]:
            inner = contract_nodes(inner, nodes[0], node, self_loops)
    except (KeyError, ValueError) as error:
        return type(error)
    return ec.Graph._from_rust(inner)


@pytest.mark.parametrize("seed", range(40))
def test_contract_nodes_multi_matches_one_at_a_time(seed):
    rng = random.Random(seed)
    g = random_multigraph(seed, directed=seed % 2 == 1)
    for v in g.get_node_ids(limit=None):
        g.set_node_attrs("x", {v: v * 10})
    weights = {e: rng.choice([1.0, 2.5]) for e in g.get_edge_ids(limit=None)}
    g.set_edge_attrs("w", weights)
    ids = g.get_node_ids(limit=None)
    for _ in range(4):
        nodes = rng.sample(ids, rng.randrange(1, len(ids) + 1))
        if rng.random() < 0.3:
            nodes.append(rng.choice(nodes))
        for self_loops in (True, False):
            expected = contracted(g, nodes, self_loops)
            if isinstance(expected, type):
                with pytest.raises(expected):
                    g.contract_nodes_multi(nodes, self_loops=self_loops)
                continue
            h = g.contract_nodes_multi(nodes, self_loops=self_loops)
            assert h.get_edge_df().rows() == expected.get_edge_df().rows()
            assert sorted(h.get_node_df().rows()) == sorted(expected.get_node_df().rows())
            # the nodes left keep their creation order
            gone = set(nodes[1:])
            kept = [v for v in g.get_node_creation_order() if v not in gone]
            assert h.get_node_creation_order() == kept


def weighted_pairs(seed, n):
    """Random weighted edges on n nodes, with ties, parallel edges and self-loops."""
    rng = random.Random(seed)
    pairs = [(rng.randrange(n), rng.randrange(n)) for _ in range(3 * n)]
    weights = [float(rng.randrange(1, 6)) for _ in pairs]
    return pairs, weights


@pytest.mark.parametrize("seed", range(20))
def test_matchings_have_the_networkx_weight(seed):
    n = 30 + 10 * seed
    pairs, weights = weighted_pairs(seed, n)
    g = ec.Graph(
        weighted=True,
        edges_df=pl.DataFrame(
            {"source": [a for a, _ in pairs], "target": [b for _, b in pairs], "weight": weights}
        ),
    )
    rows = g.get_edge_df().select("id", "source", "target", "weight").rows()
    ends = {e: (u, v, w) for e, u, v, w in rows}
    # parallel edges: the heaviest copy for the maximum matchings, the lightest for the minimum
    G, H = nx.Graph(), nx.Graph()
    G.add_nodes_from(g.get_node_ids(limit=None))
    for u, v, w in ends.values():
        if u != v and (not G.has_edge(u, v) or G[u][v]["weight"] < w):
            G.add_edge(u, v, weight=w)
        if u != v and (not H.has_edge(u, v) or H[u][v]["weight"] > w):
            H.add_edge(u, v, weight=w)

    def check(edges):
        nodes = [v for e in edges for v in ends[e][:2]]
        assert len(nodes) == len(set(nodes))
        return len(edges), sum(ends[e][2] for e in edges)

    count, weight = check(g.maximum_weight_matching())
    assert weight == sum(G[u][v]["weight"] for u, v in nx.max_weight_matching(G))
    count, weight = check(g.maximum_weight_matching(maxcardinality=True))
    best = nx.max_weight_matching(G, maxcardinality=True)
    assert (count, weight) == (len(best), sum(G[u][v]["weight"] for u, v in best))
    count, weight = check(g.minimum_weight_matching())
    best = nx.min_weight_matching(H)
    assert (count, weight) == (len(best), sum(H[u][v]["weight"] for u, v in best))
    G.remove_nodes_from(list(nx.isolates(G)))
    unweighted = from_pairs(list(G.edges()))
    cover = unweighted.minimum_edge_cover()
    covered = {v for e in cover for v in unweighted.get_node_ids_by_edge_id(e)}
    assert covered == set(unweighted.get_node_ids(limit=None))
    # Gallai: a minimum edge cover has one edge per node left over by a maximum matching
    assert len(cover) == len(G) - len(nx.max_weight_matching(G, maxcardinality=True))


def cotree_edges(rng, nodes):
    """The edges of a random cograph on `nodes`: split, recurse, and join the halves or not."""
    if len(nodes) < 2:
        return []
    k = rng.randrange(1, len(nodes))
    left, right = nodes[:k], nodes[k:]
    edges = cotree_edges(rng, left) + cotree_edges(rng, right)
    if rng.random() < 0.5:
        edges += [(a, b) for a in left for b in right]
    return edges


@pytest.mark.parametrize("seed", range(40))
def test_is_cograph_has_no_prime_module(seed):
    rng = random.Random(seed)
    nodes = [str(v) for v in range(rng.randrange(2, 40))]
    rng.shuffle(nodes)
    edges = cotree_edges(rng, nodes)
    # a few random changes usually make a prime module
    for _ in range(rng.randrange(3)):
        edges.append(tuple(rng.sample(nodes, 2)))
    g = ec.Graph()
    for v in nodes:
        g.add_node(v)
    for a, b in edges:
        g.add_edge(a, b)
    kinds = g.modular_decomposition().get_node_df()["type"].to_list()
    assert g.is_cograph() == ("prime" not in kinds)


def lightest_steiner_tree(h, terminals):
    """The weight of a lightest Steiner tree of `h`: a minimum spanning tree of the terminals
    plus the best set of other nodes."""
    others = [v for v in h if v not in terminals]
    best = float("inf")
    for r in range(len(others) + 1):
        for extra in itertools.combinations(others, r):
            sub = h.subgraph([*terminals, *extra])
            if nx.is_connected(sub):
                best = min(best, nx.minimum_spanning_tree(sub).size(weight="weight"))
    return best


@pytest.mark.parametrize("seed", range(80))
def test_steiner_tree_is_within_twice_the_lightest(seed):
    # A random tree plus chords, with parallel edges, self-loops and zero or tied weights
    rng = random.Random(seed)
    n = rng.randrange(3, 11)
    pairs = [(i, rng.randrange(i)) for i in range(1, n)]
    pairs += [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randrange(2 * n))]
    weights = [rng.choice([float(rng.randrange(6)), round(rng.uniform(0, 5), 3)]) for _ in pairs]
    g = ec.Graph.from_edges([(str(u), str(v), w) for (u, v), w in zip(pairs, weights)])
    h = nx.Graph()
    for (u, v), w in zip(pairs, weights):
        if u != v and h.get_edge_data(u, v, {"weight": w})["weight"] >= w:
            h.add_edge(u, v, weight=w)
    terminals = rng.sample(range(n), rng.randrange(2, n + 1))
    edges = g.steiner_tree([str(t) for t in terminals], return_subgraph=False)

    tree = nx.Graph()
    tree.add_nodes_from(terminals)
    for a, b, w in edges:
        u, v = int(g.get_label_from_id(a)), int(g.get_label_from_id(b))
        assert w == h[u][v]["weight"]  # the cheapest of any parallel edges
        tree.add_edge(u, v)
    assert nx.is_tree(tree) and tree.number_of_edges() == len(edges)
    assert all(v in terminals for v in tree if tree.degree(v) == 1)
    assert sum(w for _, _, w in edges) <= 2 * lightest_steiner_tree(h, terminals) + 1e-9


def greedy_prize_tree(h, prizes, penalty):
    """The edges of the greedy prize-collecting tree, with a fresh search from the whole tree
    for every prize node added."""
    tree, edges = {max(prizes, key=prizes.get)}, set()
    remaining = set(prizes) - tree
    while True:
        distances, paths = nx.multi_source_dijkstra(h, tree)
        benefit, best = max(
            ((prizes[v] - penalty * distances[v], v) for v in remaining if v in distances),
            default=(0, None),
        )
        if benefit <= 0:
            return edges
        path = paths[best]
        edges |= {frozenset(pair) for pair in zip(path, path[1:])}
        tree |= set(path)
        remaining.discard(best)


@pytest.mark.parametrize("seed", range(60))
def test_prize_collecting_steiner_tree_is_the_greedy_tree(seed):
    # Random weights and prizes, so that no two choices tie
    rng = random.Random(seed)
    directed = seed % 3 == 2
    n = rng.randrange(3, 40)
    pairs = [(i, rng.randrange(i)) for i in range(1, n)]
    pairs += [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randrange(2 * n))]
    weights = [rng.uniform(0.01, 4) for _ in pairs]
    g = ec.Graph(directed=directed)
    for v in range(n):
        g.add_node(str(v))
    h = nx.DiGraph() if directed else nx.Graph()
    h.add_nodes_from(range(n))
    for (u, v), w in zip(pairs, weights):
        g.add_edge(str(u), str(v), weight=w)
        if u != v and h.get_edge_data(u, v, {"weight": w})["weight"] >= w:
            h.add_edge(u, v, weight=w)
    top = rng.choice([2, 6, 20])
    prizes = {v: rng.uniform(0, top) for v in rng.sample(range(n), rng.randrange(1, n + 1))}
    penalty = rng.choice([0.1, 0.5, 1.0, 2.0])
    edges = g.prize_collecting_steiner_tree(
        {str(v): p for v, p in prizes.items()}, edge_penalty=penalty, return_subgraph=False
    )
    labels = {(int(g.get_label_from_id(a)), int(g.get_label_from_id(b))) for a, b, _ in edges}
    assert {frozenset(pair) for pair in labels} == greedy_prize_tree(h, prizes, penalty)


@pytest.mark.parametrize("seed", range(250))
def test_prize_collecting_steiner_tree_is_a_tree(seed):
    # Zero and tied weights, and tied prizes: the paths are spliced at tree nodes
    rng = random.Random(seed)
    n = rng.randrange(3, 40)
    pairs = [(i, rng.randrange(i)) for i in range(1, n)]
    pairs += [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randrange(2 * n))]
    g = ec.Graph.from_edges([(str(u), str(v), float(rng.randrange(4))) for u, v in pairs])
    prizes = {str(v): rng.choice([3.0, float(rng.randrange(8))]) for v in range(0, n, 2)}
    edges = g.prize_collecting_steiner_tree(prizes, return_subgraph=False)
    tree = nx.Graph([(a, b) for a, b, _ in edges])
    assert not edges or (nx.is_tree(tree) and tree.number_of_edges() == len(edges))


def rescored_seed_module(neighbors, seeds, max_size, min_score):
    """`expand_seed_set` by rescoring every candidate at each step, ties to the lowest ID."""
    module = set(seeds)
    while len(module) < (max_size if max_size is not None else 3 * len(set(seeds))):
        links = {}
        for node in module:
            for v in neighbors[node]:
                if v not in module:
                    links[v] = links.get(v, 0) + 1
        if not links:
            break
        score, node = max(
            (Fraction(k, len(neighbors[v])) if neighbors[v] else Fraction(0), -v)
            for v, k in links.items()
        )
        if score <= min_score:
            break
        module.add(-node)
    return sorted(module)


@pytest.mark.parametrize("seed", range(80))
def test_expand_seed_set_is_the_rescored_module(seed):
    # Parallel edges and self-loops count once per edge end, as in the degree
    rng = random.Random(seed)
    directed = seed % 4 == 3
    n = rng.randrange(2, 40)
    g = ec.Graph(directed=directed)
    for v in range(n):
        g.add_node(str(v))
    for _ in range(rng.randrange(3 * n)):
        a = rng.randrange(n)
        g.add_edge(str(a), str(a if rng.random() < 0.05 else rng.randrange(n)))
    neighbors = {v: [] for v in g.get_node_ids()}
    for e in g.get_edge_ids(limit=None):
        a, b = g.get_node_ids_by_edge_id(e)
        neighbors[a].append(b)
        if not directed:
            neighbors[b].append(a)
    seeds = rng.sample(g.get_node_ids(), rng.randrange(1, min(n, 6) + 1))
    max_size = rng.choice([None, n, rng.randrange(1, n + 2)])
    min_score = rng.choice([0.0, 0.25, 0.5, -1.0])
    module = g.expand_seed_set(seeds, max_size=max_size, min_score=min_score)
    assert module == rescored_seed_module(neighbors, seeds, max_size, min_score)
