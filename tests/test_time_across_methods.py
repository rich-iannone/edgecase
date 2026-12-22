"""Whether time, and the edge key, survive each method that returns a graph.

Methods that keep a subset of the edges, or copy or merge them, keep the edges' times (and the
index over them, rebuilt for what's left). Methods that build new edges return a static graph,
and the few that add edges to existing ones leave the new edges untimed.
"""

import warnings

import edgecase as ec
import polars as pl
import pytest


def base(directed=True):
    """Six edges among a, b, c and d at times 1 to 6, with the edge key `tx`."""
    df = pl.DataFrame(
        {
            "source": ["a", "b", "c", "a", "d", "b"],
            "target": ["b", "c", "a", "c", "a", "d"],
            "t": [1, 2, 3, 4, 5, 6],
            "tx": [1, 2, 3, 4, 5, 6],
        }
    )
    return ec.Graph(edges_df=df, directed=directed).set_time("t").set_edge_key("tx")


def undirected():
    return base(directed=False)


def ids(g, *names):
    return [g.get_id_from_label(name) for name in names]


def has_time(g):
    return g._graph._time_config() is not None


def edge_ids(g):
    return sorted(g.get_edge_ids(limit=None))


def check_index(g):
    """Views of `g` agree with the times its edges hold."""
    times = g.get_edge_attrs("t")
    assert edge_ids(g.time.window(3, 5)) == sorted(i for i, t in times.items() if 3 <= t < 5)
    assert edge_ids(g.time.until(2)) == sorted(i for i, t in times.items() if t <= 2)


def times_by_tx(g):
    """Each edge's (tx, t), which a copy of an edge keeps."""
    return sorted(
        (attrs.get("tx"), attrs.get("t"))
        for attrs in (g.get_edge(i).attributes or {} for i in edge_ids(g))
    )


def run(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


# Methods that keep a subset of the edges, or copy or merge them: every edge they return has the
# time of the edge it came from, and the graph keeps its edge key
KEPT = {
    "subgraph": lambda: (g := base()).subgraph(ids(g, "a", "b", "c")),
    "edge_subgraph": lambda: base().edge_subgraph([1, 2, 5]),
    "k_core": lambda: base().k_core(1),
    "k_shell": lambda: undirected().k_shell(2),
    "k_crust": lambda: undirected().k_crust(2),
    "k_truss": lambda: undirected().k_truss(3),
    "minimum_spanning_tree": lambda: undirected().minimum_spanning_tree(),
    "maximum_spanning_tree": lambda: undirected().maximum_spanning_tree(),
    "random_spanning_tree": lambda: undirected().random_spanning_tree(seed=1),
    "minimum_spanning_arborescence": lambda: base().minimum_spanning_arborescence(),
    "maximum_branching": lambda: base().maximum_branching(),
    "steiner_tree": lambda: undirected().steiner_tree(["a", "c"]),
    "directed_steiner_tree": lambda: base().directed_steiner_tree("a", ["c", "d"]),
    "prize_collecting_steiner_tree": lambda: undirected().prize_collecting_steiner_tree(
        {"a": 5, "c": 5}
    ),
    "ego_graph": lambda: base().ego_graph("a", 1),
    "bfs_tree": lambda: base().bfs_tree("a"),
    "dfs_tree": lambda: base().dfs_tree("a"),
    "transitive_reduction": lambda: base().edge_subgraph([1, 2]).transitive_reduction(),
    "transform_with_spanner": lambda: undirected().transform_with_spanner(2),
    "transform_to_subgraph_ws": lambda: (
        base().select_edges_by_id([1, 2]).transform_to_subgraph_ws()
    ),
    "node_percolation": lambda: base().node_percolation(0.5, seed=1),
    "edge_percolation": lambda: base().edge_percolation(0.5, seed=1),
    "reverse": lambda: base().reverse(),
    "to_undirected": lambda: base().to_undirected(),
    "contract_nodes": lambda: base().contract_nodes("a", "b"),
    "contracted_edge": lambda: base().contracted_edge("a", "b"),
    "contract_nodes_multi": lambda: base().contract_nodes_multi(["a", "b"]),
    "quotient_graph": lambda: base().quotient_graph([["a", "b"], ["c", "d"]]),
    "intersection": lambda: base().intersection(base()),
    "intersection_all": lambda: ec.Graph.intersection_all([base(), base()]),
    "difference": lambda: base().difference(base().edge_subgraph([1])),
    "symmetric_difference": lambda: base().symmetric_difference(base().edge_subgraph([1])),
    "union": lambda: base().union(base()),
    "union_all": lambda: ec.Graph.union_all([base(), base()]),
    "compose": lambda: base().compose(base()),
    "compose_all": lambda: ec.Graph.compose_all([base(), base()]),
    "window": lambda: base().time.window(2, 5),
}

# Methods whose result has two edges with one key value (both arcs of an edge, or an edge of each
# graph), so the result keeps the times but has no edge key, with a warning saying so
KEPT_WITHOUT_KEY = {
    "to_directed": lambda: undirected().to_directed(),
    "eulerize": lambda: undirected().eulerize(),
    "union": lambda: base().union(base().reverse()),
    "compose": lambda: base().compose(base().reverse()),
    "disjoint_union": lambda: base().disjoint_union(base()),
    "disjoint_union_all": lambda: ec.Graph.disjoint_union_all([base(), base()]),
}

# Methods that add edges to the ones they keep: the new edges are untimed
ADDING = {
    "transitive_closure": lambda: base().transitive_closure(),
    "full_join": lambda: base().full_join(base()),
}

# Methods that build new edges: the graph they return has no time
STATIC = {
    "complement": lambda: base().complement(),
    "line_graph": lambda: base().line_graph(),
    "power": lambda: undirected().power(2),
    "cartesian_product": lambda: base().cartesian_product(base()),
    "tensor_product": lambda: base().tensor_product(base()),
    "strong_product": lambda: base().strong_product(base()),
    "lexicographic_product": lambda: base().lexicographic_product(base()),
    "modular_product": lambda: undirected().modular_product(undirected()),
    "rooted_product": lambda: base().rooted_product(base(), "a"),
    "corona_product": lambda: undirected().corona_product(undirected()),
    "random_k_lift": lambda: base().random_k_lift(2, seed=1),
    "moral_graph": lambda: base().edge_subgraph([1, 2]).moral_graph(),
    "metric_closure": lambda: undirected().metric_closure(),
    "clique_graph": lambda: undirected().clique_graph(),
    "condensation": lambda: base().edge_subgraph([1, 2]).condensation(),
    "dag_to_branching": lambda: base().edge_subgraph([1, 2]).dag_to_branching(),
    "junction_tree": lambda: undirected().junction_tree(),
    "gomory_hu_tree": lambda: undirected().gomory_hu_tree(),
    "degree_preserving_rewire": lambda: base().degree_preserving_rewire(2, seed=1),
    "lattice_reference": lambda: undirected().lattice_reference(seed=1),
    "random_reference": lambda: undirected().random_reference(seed=1),
    "configuration_model": lambda: base().configuration_model([1, 1, 2, 2]),
    "modular_decomposition": lambda: undirected().modular_decomposition(),
}

# Methods that change the graph and return it
IN_PLACE = {
    "simplify": lambda g: g.simplify(),
    "remove_selfloops": lambda g: g.remove_selfloops(),
    "remove_duplicate_edges": lambda g: g.remove_duplicate_edges(),
    "relabel_nodes": lambda g: g.relabel_nodes({"a": "z"}),
    "merge_nodes": lambda g: g.merge_nodes(["a", "b"]),
    "select_nodes": lambda g: g.select_nodes(lambda node: True),
    "trav_out": lambda g: g.select_nodes(lambda node: True).trav_out(),
}

ORIGINAL = set(times_by_tx(base())) | set(times_by_tx(undirected()))


@pytest.mark.parametrize("name", KEPT)
def test_kept(name):
    g = run(KEPT[name])
    assert has_time(g)
    assert g.count_edges() > 0
    assert g.time.untimed() == []
    assert set(times_by_tx(g)) <= ORIGINAL
    check_index(g)
    assert g.get_edge_key() == ("tx",)


@pytest.mark.parametrize("name", KEPT_WITHOUT_KEY)
def test_kept_without_the_key(name):
    with pytest.warns(UserWarning, match="has no edge key"):
        g = KEPT_WITHOUT_KEY[name]()
    assert has_time(g)
    assert g.time.untimed() == []
    assert set(times_by_tx(g)) <= ORIGINAL
    check_index(g)
    assert g.get_edge_key() is None


@pytest.mark.parametrize("name", ADDING)
def test_added_edges_are_untimed(name):
    g = run(ADDING[name])
    assert has_time(g)
    times = g.get_edge_attrs("t")
    assert g.time.untimed() == sorted(set(edge_ids(g)) - set(times))
    assert 0 < len(times) < g.count_edges()
    assert edge_ids(g.time.window(3, 5)) == sorted(i for i, t in times.items() if 3 <= t < 5)


@pytest.mark.parametrize("name", STATIC)
def test_new_edges_have_no_time(name):
    g = run(STATIC[name])
    assert g.count_edges() > 0
    assert not has_time(g)


@pytest.mark.parametrize("name", IN_PLACE)
def test_in_place(name):
    g = base()
    assert run(lambda: IN_PLACE[name](g)) is g
    assert has_time(g)
    assert g.time.untimed() == []
    assert set(times_by_tx(g)) <= ORIGINAL
    check_index(g)
    assert g.get_edge_key() == ("tx",)


def test_merging_nodes_moves_keyed_edges():
    # The edges at b move to a, keeping their key values and times, apart from b -> c, which
    # a -> c absorbs
    g = base().merge_nodes(["a", "b"], into="a")
    assert sorted(g.get_edge_attrs("tx").values()) == [3, 4, 5, 6]
    assert edge_ids(g.time.window(6)) == [i for i, t in g.get_edge_attrs("t").items() if t == 6]
    with pytest.raises(ValueError, match="tx = 6"):
        g.add_edge("c", "d", tx=6)


def timed(edges, directed=True):
    """A graph with an edge at each (source, target, t)."""
    df = pl.DataFrame(
        {
            "source": [e[0] for e in edges],
            "target": [e[1] for e in edges],
            "t": [e[2] for e in edges],
        }
    )
    return ec.Graph(edges_df=df, directed=directed).set_time("t")


def test_to_undirected_merges_only_edges_at_one_time():
    # A message and a later reply stay two edges, and B -> A at 1 merges with A -> B at 1
    g = timed([("A", "B", 1), ("A", "B", 5), ("B", "A", 3), ("B", "C", 7), ("B", "A", 1)])
    u = g.to_undirected()
    assert sorted(u.get_edge_attrs("t").values()) == [1, 3, 5, 7]
    check_index(u)


def test_to_undirected_compares_the_whole_interval():
    df = pl.DataFrame({"source": ["A", "B"], "target": ["B", "A"], "s": [1, 1], "e": [2, 3]})
    g = ec.Graph(edges_df=df).set_time("s", end="e")
    assert g.to_undirected().count_edges() == 2


@pytest.mark.parametrize("method", ["union", "compose"])
def test_union_keeps_every_edge_at_another_time(method):
    g = timed([("A", "B", 1), ("A", "B", 3)])
    h = timed([("A", "B", 5), ("B", "C", 6), ("A", "B", 1)])
    result = getattr(g, method)(h)
    assert edge_ids(result) == [1, 2, 3, 4]
    assert sorted(result.get_edge_attrs("t").values()) == [1, 3, 5, 6]
    check_index(result)
