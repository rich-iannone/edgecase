"""Tests for Graph.cmty_leiden_hierarchical(), GraphRAG's community hierarchy."""

import edgecase as ec
import polars as pl
import pytest
from edgecase.steps import KIND_METRIC
from hypothesis import given, settings
from hypothesis import strategies as st

COLUMNS = ["community", "level", "parent", "children", "node_ids", "edge_ids", "size"]


def _connected(nodes: set, edges: list) -> bool:
    """Whether the graph induced on `nodes` is connected."""
    start = min(nodes)
    seen, todo = {start}, [start]
    while todo:
        v = todo.pop()
        for s, t in edges:
            for a, b in ((s, t), (t, s)):
                if a == v and b in nodes and b not in seen:
                    seen.add(b)
                    todo.append(b)
    return seen == nodes


def _check(graph: ec.Graph, table: pl.DataFrame, max_size: int, covered=None) -> None:
    """Every property of a hierarchy that can be checked without rerunning Leiden."""
    assert table.columns == COLUMNS
    edges = [(eid, s, t) for eid, s, t in graph._graph.edges()]
    pairs = [(s, t) for _, s, t in edges]
    rows = {r["community"]: r for r in table.iter_rows(named=True)}
    covered = set(graph.get_node_ids()) if covered is None else covered

    # The numbers run 0, 1, ... by level; level 0 is numbered by lowest node
    assert table["community"].to_list() == list(range(table.height))
    top = [r for r in rows.values() if r["level"] == 0]
    assert all(r["parent"] is None for r in top)
    assert [min(r["node_ids"]) for r in top] == sorted(min(r["node_ids"]) for r in top)
    assert sorted(v for r in top for v in r["node_ids"]) == sorted(covered)

    for r in rows.values():
        nodes = set(r["node_ids"])
        assert r["node_ids"] == sorted(nodes) and r["size"] == len(nodes)
        assert r["edge_ids"] == sorted(e for e, s, t in edges if s in nodes and t in nodes)
        assert _connected(nodes, pairs)  # Leiden's communities are connected
        if r["parent"] is not None:
            parent = rows[r["parent"]]
            assert r["level"] == parent["level"] + 1 and r["community"] in parent["children"]
        if r["children"]:
            assert r["size"] >= max(max_size, 2) and len(r["children"]) >= 2
            kids = [rows[c] for c in r["children"]]
            assert sorted(v for k in kids for v in k["node_ids"]) == r["node_ids"]
            # The children follow their lowest node
            assert [min(k["node_ids"]) for k in kids] == sorted(min(k["node_ids"]) for k in kids)

    # Each level's communities follow their parents
    for level in range(1, (table["level"].max() or 0) + 1):
        parents = table.filter(pl.col("level") == level)["parent"].to_list()
        assert parents == sorted(parents)

    # A node's communities are a path down the hierarchy, coarsest first
    for node_id in graph.get_node_ids():
        attrs = graph.get_node(node_id).attributes
        path = attrs["communities"]
        if node_id not in covered:
            assert path is None and attrs["community"] is None
            continue
        assert attrs["community"] == path[-1]
        assert [rows[c]["level"] for c in path] == list(range(len(path)))
        assert rows[path[0]]["parent"] is None
        assert all(rows[b]["parent"] == a for a, b in zip(path, path[1:]))
        assert not rows[path[-1]]["children"]
        assert all(node_id in rows[c]["node_ids"] for c in path)


class TestHierarchy:
    def test_karate(self):
        g = ec.karate_club()
        table = g.cmty_leiden_hierarchical(seed=1)
        _check(g, table, 10)
        assert table.filter(pl.col("level") == 0).height == 4
        assert table["level"].max() == 1
        # The two communities of 10 or more are split, the others aren't
        top = table.filter(pl.col("level") == 0)
        assert top.filter(pl.col("size") >= 10)["children"].list.len().min() >= 2
        assert top.filter(pl.col("size") < 10)["children"].list.len().max() == 0

    @pytest.mark.parametrize("size", [1, 3, 5, 20, 1000])
    def test_max_cluster_size(self, size):
        g = ec.les_miserables()
        table = g.cmty_leiden_hierarchical(max_cluster_size=size, seed=2)
        _check(g, table, size)

    def test_a_large_enough_limit_gives_cmty_leiden(self):
        g = ec.football()
        table = g.cmty_leiden_hierarchical(max_cluster_size=1000, seed=3)
        assert table["level"].to_list() == [0] * table.height
        flat = g.cmty_leiden(seed=3, return_dict=True)
        assert {
            n: c
            for r in table.iter_rows(named=True)
            for n in r["node_ids"]
            for c in [r["community"]]
        } == flat

    def test_a_clique_is_never_split(self):
        # Leiden keeps a clique whole, so it stays at level 0 however large it is
        g = ec.Graph().add_full_graph(12)
        table = g.cmty_leiden_hierarchical(max_cluster_size=4, seed=1)
        assert table.select("level", "size", "children").rows() == [(0, 12, [])]

    def test_exactly_max_is_split(self):
        # As in graspologic, a community of max_cluster_size nodes is clustered again. Level 0
        # doesn't depend on the limit, since it's drawn first from the same seed
        g = ec.karate_club()
        top = g.cmty_leiden_hierarchical(max_cluster_size=1000, seed=1).sort("size")[-1]
        size = top["size"][0]
        at = g.cmty_leiden_hierarchical(max_cluster_size=size, seed=1)
        above = g.cmty_leiden_hierarchical(max_cluster_size=size + 1, seed=1)
        for table in (at, above):
            assert table.filter(pl.col("level") == 0)["node_ids"].to_list() == (
                g.cmty_leiden_hierarchical(max_cluster_size=1000, seed=1)["node_ids"].to_list()
            )
        assert at.filter(pl.col("community") == top["community"][0])["children"][0].len() >= 2
        assert above.height == at.filter(pl.col("level") == 0).height

    def test_split_communities_go_deeper(self):
        g = ec.Graph().add_ring_of_cliques(12, 3)
        table = g.cmty_leiden_hierarchical(max_cluster_size=3, seed=1)
        _check(g, table, 3)
        assert table["level"].max() >= 1
        assert table.filter(pl.col("children").list.len() == 0)["size"].max() == 3

    def test_seed_is_reproducible(self):
        g = ec.dolphins()
        assert g.cmty_leiden_hierarchical(seed=7).equals(g.cmty_leiden_hierarchical(seed=7))

    def test_resolution(self):
        g = ec.les_miserables()
        fine = g.cmty_leiden_hierarchical(resolution=2.0, max_cluster_size=1000, seed=1)
        coarse = g.cmty_leiden_hierarchical(resolution=0.5, max_cluster_size=1000, seed=1)
        assert fine.height > coarse.height

    def test_cpm(self):
        g = ec.karate_club()
        table = g.cmty_leiden_hierarchical(objective="cpm", resolution=0.1, seed=1)
        _check(g, table, 10)
        flat = g.cmty_leiden(objective="cpm", resolution=0.1, seed=1, return_dict=True)
        assert table.filter(pl.col("level") == 0).height == len(set(flat.values()))

    def test_theta(self):
        g = ec.karate_club()
        _check(g, g.cmty_leiden_hierarchical(theta=0.5, seed=1), 10)


class TestEdges:
    def test_direction_is_ignored(self):
        karate = ec.karate_club()
        nodes = [str(n) for n in sorted(karate.get_node_ids())]
        pairs = [(str(s), str(t)) for _, s, t in sorted(karate._graph.edges())]
        flipped = [(t, s) if i % 2 else (s, t) for i, (s, t) in enumerate(pairs)]
        a = ec.Graph().add_nodes(nodes).add_edges(pairs).cmty_leiden_hierarchical(seed=4)
        b = (
            ec.Graph(directed=True)
            .add_nodes(nodes)
            .add_edges(flipped)
            .cmty_leiden_hierarchical(seed=4)
        )
        assert a.equals(b)

    def test_reciprocal_and_parallel_edges_add_up(self):
        two = [("A", "B"), ("B", "A"), ("B", "C"), ("C", "D"), ("D", "A"), ("A", "C")]
        directed = ec.Graph(directed=True).add_edges(two, auto_create_nodes=True)
        weighted = ec.Graph(weighted=True).add_edges(
            [("A", "B", 2.0), ("B", "C", 1.0), ("C", "D", 1.0), ("D", "A", 1.0), ("A", "C", 1.0)],
            auto_create_nodes=True,
        )
        for g in (directed, weighted):
            g.cmty_leiden_hierarchical(seed=1)
        assert (
            directed.get_node_df()["communities"].to_list()
            == weighted.get_node_df()["communities"].to_list()
        )

    def test_edge_ids_include_self_loops_and_parallel_edges(self):
        g = ec.Graph().add_edges(
            [
                ("A", "B"),
                ("A", "B"),
                ("B", "C"),
                ("A", "C"),
                ("C", "C"),
                ("C", "D"),
                ("D", "E"),
                ("E", "F"),
                ("F", "D"),
            ],
            auto_create_nodes=True,
        )
        table = g.cmty_leiden_hierarchical(seed=1)
        _check(g, table, 10)
        a, b, c = (g.get_id_from_label(v) for v in "ABC")
        inside = {e for ids in table["edge_ids"] for e in ids}
        loops_and_pairs = [eid for eid, s, t in g._graph.edges() if (s, t) in ((a, b), (c, c))]
        assert len(loops_and_pairs) == 3 and inside.issuperset(loops_and_pairs)

    def test_weights(self):
        # A heavy edge pulls C away from A and B, into D's community
        g = ec.Graph(weighted=True).add_edges(
            [
                ("A", "B", 1.0),
                ("B", "C", 1.0),
                ("C", "D", 50.0),
                ("D", "E", 1.0),
                ("E", "F", 1.0),
                ("F", "D", 1.0),
            ],
            auto_create_nodes=True,
        )
        g.cmty_leiden_hierarchical(seed=1)
        community = dict(g.get_node_df().select("label", "community").iter_rows())
        assert community["C"] == community["D"]


class TestLargestComponent:
    def test_the_other_nodes_get_none(self):
        g = (
            ec.Graph()
            .add_ring_of_cliques(3, 4)
            .add_edges([("x", "y"), ("y", "z")], auto_create_nodes=True)
        )
        g.add_nodes(["alone"])
        table = g.cmty_leiden_hierarchical(use_lcc=True, seed=1)
        small = {g.get_id_from_label(v) for v in ("x", "y", "z", "alone")}
        _check(g, table, 10, covered=set(g.get_node_ids()) - small)
        assert table["size"].sum() == 12
        df = g.get_node_df()
        assert (
            df.filter(pl.col("label").is_in(["x", "y", "z", "alone"]))["community"].null_count()
            == 4
        )

    def test_ties_go_to_the_lowest_node(self):
        g = ec.Graph().add_edges([("A", "B"), ("C", "D")], auto_create_nodes=True)
        table = g.cmty_leiden_hierarchical(use_lcc=True, seed=1)
        assert table["node_ids"].to_list() == [[g.get_id_from_label("A"), g.get_id_from_label("B")]]

    def test_a_rerun_clears_the_old_values(self):
        g = ec.Graph().add_edges([("A", "B"), ("B", "C"), ("D", "E")], auto_create_nodes=True)
        g.cmty_leiden_hierarchical(seed=1)
        assert g.get_node("D").attributes["community"] is not None
        g.cmty_leiden_hierarchical(use_lcc=True, seed=1)
        assert g.get_node("D").attributes == {"communities": None, "community": None}


class TestSmallGraphs:
    def test_empty_graph(self):
        g = ec.Graph()
        table = g.cmty_leiden_hierarchical()
        assert table.height == 0 and table.columns == COLUMNS
        assert table.schema["children"] == pl.List(pl.Int64)
        assert table.schema["node_ids"] == pl.List(pl.Int64)
        assert table.schema["parent"] == pl.Int64

    def test_isolated_nodes_are_their_own_communities(self):
        g = ec.Graph().add_nodes(list("ABC"))
        table = g.cmty_leiden_hierarchical(max_cluster_size=1)
        assert table.select("community", "level", "size").rows() == [
            (0, 0, 1),
            (1, 0, 1),
            (2, 0, 1),
        ]
        assert table["edge_ids"].to_list() == [[], [], []]
        assert g.get_node("A").attributes == {"communities": [0], "community": 0}

    def test_one_edge(self):
        g = ec.Graph().add_edges([("A", "B")], auto_create_nodes=True)
        table = g.cmty_leiden_hierarchical(max_cluster_size=1, seed=1)
        _check(g, table, 1)


class TestErrors:
    @pytest.mark.parametrize("size", [0, -1, True, 2.5, "10", None])
    def test_max_cluster_size(self, size):
        with pytest.raises(ValueError, match="max_cluster_size must be a positive integer"):
            ec.karate_club().cmty_leiden_hierarchical(max_cluster_size=size)

    def test_objective(self):
        with pytest.raises(ValueError, match="objective must be 'modularity' or 'cpm'"):
            ec.karate_club().cmty_leiden_hierarchical(objective="surprise")

    @pytest.mark.parametrize("theta", [0.0, -1.0, float("inf"), float("nan")])
    def test_theta(self, theta):
        with pytest.raises(ValueError, match="theta must be a positive number"):
            ec.karate_club().cmty_leiden_hierarchical(theta=theta)

    def test_an_error_changes_nothing(self):
        g = ec.karate_club()
        n = len(g.steps)
        with pytest.raises(ValueError):
            g.cmty_leiden_hierarchical(theta=0)
        assert len(g.steps) == n and "community" not in g.get_node_df().columns


class TestStep:
    def test_step(self):
        g = ec.Graph().add_ring_of_cliques(2, 3)
        table = g.cmty_leiden_hierarchical(max_cluster_size=2, seed=1)
        step = g.steps[-1]
        assert step.kind == KIND_METRIC and step.method == "cmty_leiden_hierarchical"
        assert step.code == "G.cmty_leiden_hierarchical(max_cluster_size=2, seed=1)"
        finest = dict(g.get_node_df().select("label", "community").iter_rows())
        assert step.delta.node_groups == finest
        assert step.delta.attrs_changed == {"communities": 6, "community": 6}
        n = table.height
        assert step.narration == f"cmty_leiden_hierarchical() found {n} communities on 1 level."
        assert step.result.equals(table)

    def test_default_code(self):
        g = ec.karate_club()
        g.cmty_leiden_hierarchical()
        assert g.steps[-1].code == "G.cmty_leiden_hierarchical()"
        g.cmty_leiden_hierarchical(use_lcc=True, objective="cpm", theta=0.1, resolution=0.2)
        assert g.steps[-1].code == (
            "G.cmty_leiden_hierarchical(resolution=0.2, objective='cpm', theta=0.1, use_lcc=True)"
        )

    def test_describe_lists_both_attributes(self, capsys):
        g = ec.karate_club()
        g.cmty_leiden_hierarchical(seed=1)
        g.describe()
        out = capsys.readouterr().out
        assert "cmty_leiden_hierarchical(seed=1) -> attr: 'communities' (34 of 34 nodes)" in out
        assert "cmty_leiden_hierarchical(seed=1) -> attr: 'community' (34 of 34 nodes)" in out


# Random graphs, checked against every property a hierarchy must have
@st.composite
def graphs(draw):
    n = draw(st.integers(1, 30))
    pairs = draw(st.lists(st.tuples(st.integers(0, n - 1), st.integers(0, n - 1)), max_size=80))
    directed = draw(st.booleans())
    g = ec.Graph(directed=directed).add_nodes([str(i) for i in range(n)])
    if pairs:
        g.add_edges([(str(s), str(t)) for s, t in pairs], auto_create_nodes=True)
    return g


class TestAgainstBruteForce:
    @settings(max_examples=150, deadline=None)
    @given(graphs(), st.integers(1, 12), st.integers(0, 2**32), st.booleans())
    def test_invariants(self, g, size, seed, use_lcc):
        table = g.cmty_leiden_hierarchical(max_cluster_size=size, seed=seed, use_lcc=use_lcc)
        covered = None
        if use_lcc:
            covered = set(table.filter(pl.col("level") == 0)["node_ids"].explode().drop_nulls())
            # The largest component, the one with the lowest node among those as large
            assert covered and _connected(covered, [(s, t) for _, s, t in g._graph.edges()])
        _check(g, table, size, covered)


# graspologic-native, the Leiden that GraphRAG clusters with
gn = pytest.importorskip("graspologic_native")

DATASETS = ["karate_club", "les_miserables", "dolphins", "football"]
SEEDS = range(50)


def _graspologic(g: ec.Graph, size: int, seed: int) -> pl.DataFrame:
    """The table for graspologic's hierarchy, called as graphrag/graphs/hierarchical_leiden.py
    calls it."""
    edges = g.get_edge_df()
    weights = edges["weight"] if "weight" in edges.columns else [1.0] * edges.height
    found = gn.hierarchical_leiden(
        [(str(s), str(t), float(w)) for s, t, w in zip(edges["source"], edges["target"], weights)],
        max_cluster_size=size,
        seed=seed,
        resolution=1.0,
        randomness=0.001,
        use_modularity=True,
        iterations=1,
    )
    rows = [(int(c.node), c.level, c.cluster, c.parent_cluster) for c in found]
    return (
        pl.DataFrame(
            rows,
            schema=dict.fromkeys(["node", "level", "community", "parent"], pl.Int64),
            orient="row",
        )
        .group_by("level", "community")
        .agg(pl.col("parent").first(), pl.col("node").sort().alias("node_ids"))
        .sort("level", "community")
    )


def _statistics(g: ec.Graph, size: int, hierarchy) -> dict:
    """The means over the seeds of the hierarchy's communities, deepest level, level-0
    communities and level-0 modularity."""
    found = {"communities": [], "deepest": [], "top": [], "modularity": []}
    for seed in SEEDS:
        table = hierarchy(g, size, seed)
        top = table.filter(pl.col("level") == 0)["node_ids"].to_list()
        found["communities"].append(table.height)
        found["deepest"].append(table["level"].max())
        found["top"].append(len(top))
        found["modularity"].append(g.modularity({n: c for c, ns in enumerate(top) for n in ns}))
    return {k: sum(v) / len(v) for k, v in found.items()}


def _ours(g: ec.Graph, size: int, seed: int) -> pl.DataFrame:
    return g.cmty_leiden_hierarchical(max_cluster_size=size, seed=seed)


class TestAgainstGraspologic:
    @pytest.mark.parametrize("name", DATASETS)
    @pytest.mark.parametrize("size", [5, 10, 20])
    def test_statistics(self, name, size):
        # Leiden is random, so the hierarchies are compared on average over 50 seeds
        g = getattr(ec, name)()
        ours = _statistics(g, size, _ours)
        theirs = _statistics(g, size, _graspologic)
        assert ours["top"] == pytest.approx(theirs["top"], abs=0.5)
        assert ours["modularity"] == pytest.approx(theirs["modularity"], abs=0.01)
        assert ours["communities"] == pytest.approx(theirs["communities"], rel=0.15)
        assert ours["deepest"] == pytest.approx(theirs["deepest"], abs=0.75)

    def test_the_same_hierarchy_on_a_clear_case(self):
        # Two triangles joined twice, and a K5: at level 0 the triangles are one community of 6,
        # which is split in two on its own; graspologic gives this for every seed
        edges = [
            ("A", "B"),
            ("B", "C"),
            ("C", "A"),
            ("D", "E"),
            ("E", "F"),
            ("F", "D"),
            ("C", "D"),
            ("B", "E"),
            ("F", "G"),
        ]
        edges += [(a, b) for i, a in enumerate("GHIJK") for b in "GHIJK"[i + 1 :]]
        g = ec.Graph.from_edges(edges)
        names = dict(g.get_node_df().select("id", "label").iter_rows())
        expected = [(0, None, "ABCDEF"), (0, None, "GHIJK"), (1, 0, "ABC"), (1, 0, "DEF")]
        for seed in range(10):
            for table in (_ours(g, 6, seed), _graspologic(g, 6, seed)):
                assert [
                    (level, parent, "".join(sorted(names[n] for n in nodes)))
                    for level, parent, nodes in table.select("level", "parent", "node_ids").rows()
                ] == expected
