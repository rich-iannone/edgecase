"""Tests for retrieve(), find_nodes() and Retrieval."""

import itertools
import math
import unicodedata
from collections import deque

import edgecase as ec
import polars as pl
import pytest
from edgecase import _core as rust
from hypothesis import given, settings
from hypothesis import strategies as st

NODE_COLUMNS = {"id": pl.Int64, "label": pl.String, "score": pl.Float64, "reason": pl.String}
EDGE_COLUMNS = {"id": pl.Int64, "source": pl.Int64, "target": pl.Int64, "score": pl.Float64}
FOUND_COLUMNS = {"id": pl.Int64, "label": pl.String, "score": pl.Float64}


def _carol():
    return ec.Graph(directed=True).add_edges(
        [
            ("Bob Cratchit", "Scrooge", {"rel": "WORKS_FOR"}),
            ("Tiny Tim", "Bob Cratchit", {"rel": "SON_OF"}),
            ("Mrs. Cratchit", "Bob Cratchit", {"rel": "MARRIED_TO"}),
            ("Fred", "Scrooge", {"rel": "NEPHEW_OF"}),
            ("Marley", "Scrooge", {"rel": "PARTNER_OF"}),
            ("Belle", "Scrooge", {"rel": "ENGAGED_TO"}),
            ("Scrooge", "Fezziwig", {"rel": "APPRENTICED_TO"}),
            ("Ghost of Christmas Past", "Scrooge", {"rel": "VISITS"}),
            ("Ghost of Christmas Present", "Scrooge", {"rel": "VISITS"}),
            ("Ghost of Christmas Present", "Tiny Tim", {"rel": "FORESEES"}),
            ("Marley", "Ghost of Christmas Past", {"rel": "SENDS"}),
        ],
        auto_create_nodes=True,
    )


def _labels(g, ids):
    return [g.get_label_from_id(i) for i in ids]


def _state(g):
    nodes = [(g.get_node(i).label, g.get_node(i).attributes) for i in sorted(g.get_node_ids())]
    edges = [
        (e.source, e.target, e.weight, e.attributes)
        for e in map(g.get_edge, sorted(g.get_edge_ids(limit=None)))
    ]
    return nodes, edges


def _edges(g):
    return [g.get_edge(i) for i in sorted(g.get_edge_ids(limit=None))]


def _steps(g, mode="all", rels=None):
    """Each node's walk steps, (edge, neighbour), by brute force."""
    out = {n: [] for n in g.get_node_ids(limit=None)}
    for e in _edges(g):
        rel = (e.attributes or {}).get("rel")
        rel_set = set(rel) if isinstance(rel, list) else {rel}
        if rels is not None and not rel_set & set(rels):
            continue
        if not g.is_directed() or mode in ("out", "all"):
            out[e.source].append((e.id, e.target))
        if (not g.is_directed() or mode in ("in", "all")) and (
            e.source != e.target or (g.is_directed() and mode == "in")
        ):
            out[e.target].append((e.id, e.source))
    return out


def _distances(g, seeds, mode="all", rels=None):
    steps = _steps(g, mode, rels)
    dist = dict.fromkeys(seeds, 0)
    queue = deque(seeds)
    while queue:
        node = queue.popleft()
        for _, other in steps[node]:
            if other not in dist:
                dist[other] = dist[node] + 1
                queue.append(other)
    return dist


def _degree(g, node):
    """GraphRAG's degree: distinct neighbours, a self-loop counting two."""
    pairs = {tuple(sorted((e.source, e.target))) for e in _edges(g)}
    return sum((a == node) + (b == node) for a, b in pairs)


def _pagerank(g, seeds, damping=0.85, mode="all", rels=None, weight=None):
    steps = _steps(g, mode, rels)
    nodes = sorted(steps)
    total = sum(seeds.values())
    restart = {n: seeds.get(n, 0) / total for n in nodes}
    x = dict(restart)
    for _ in range(500):
        nxt = dict.fromkeys(nodes, 0.0)
        stuck = 0.0
        for u in nodes:
            ws = [
                (other, 1.0 if weight is None else g.get_edge(e).attributes[weight])
                for e, other in steps[u]
            ]
            w_total = sum(w for _, w in ws)
            if w_total == 0:
                stuck += x[u]
                continue
            for other, w in ws:
                nxt[other] += damping * x[u] * w / w_total
        for n in nodes:
            nxt[n] += ((1 - damping) + damping * stuck) * restart[n]
        x = nxt
    return x


def _normal(text):
    folded = unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", text).casefold())
    return " ".join(folded.split())


def _levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j - 1] + (x != y), prev[j] + 1, cur[j - 1] + 1))
        prev = cur
    return prev[-1]


class TestKhop:
    def test_ranked_by_distance_then_degree(self):
        g = _carol()
        r = g.retrieve("Bob Cratchit", max_nodes=6)
        assert r.nodes.schema == pl.Schema(NODE_COLUMNS)
        assert r.edges.schema == pl.Schema(EDGE_COLUMNS)
        assert _labels(g, r.nodes["id"]) == [
            "Bob Cratchit",
            "Scrooge",
            "Tiny Tim",
            "Mrs. Cratchit",
            "Marley",
            "Ghost of Christmas Past",
        ]
        assert r.nodes["reason"].to_list() == [
            "seed",
            "1 hop",
            "1 hop",
            "1 hop",
            "2 hops",
            "2 hops",
        ]
        assert r.nodes["score"].to_list() == pytest.approx([1, 0.5, 0.5, 0.5, 1 / 3, 1 / 3])
        assert set(_labels(g, r.dropped_nodes)) == {
            "Ghost of Christmas Present",
            "Fred",
            "Belle",
            "Fezziwig",
        }
        assert r.truncated
        assert r.method == "khop"
        assert r.seeds == [g.get_id_from_label("Bob Cratchit")]

    def test_hops(self):
        g = _carol()
        assert g.retrieve("Tiny Tim", hops=0).nodes["label"].to_list() == ["Tiny Tim"]
        one = g.retrieve("Tiny Tim", hops=1).nodes["label"].to_list()
        assert one == ["Tiny Tim", "Bob Cratchit", "Ghost of Christmas Present"]

    def test_edges_are_the_induced_edges_ranked_by_combined_degree(self):
        g = _carol()
        r = g.retrieve("Tiny Tim", max_nodes=None)
        kept = set(r.nodes["id"])
        induced = {e.id for e in _edges(g) if e.source in kept and e.target in kept}
        assert set(r.edges["id"]) == induced
        for edge_id, source, target, score in r.edges.rows():
            assert score == _degree(g, source) + _degree(g, target)
        keys = [(-s, i) for i, _, _, s in r.edges.rows()]
        assert keys == sorted(keys)

    def test_mode(self):
        g = _carol()
        # Out from Tiny Tim: his father, then his father's employer
        out = g.retrieve("Tiny Tim", mode="out").nodes["label"].to_list()
        assert out == ["Tiny Tim", "Bob Cratchit", "Scrooge"]
        into = g.retrieve("Scrooge", mode="in", hops=1).nodes["label"].to_list()
        assert "Fezziwig" not in into and "Fred" in into

    def test_mode_is_ignored_on_an_undirected_graph(self):
        g = ec.Graph().add_edges([("a", "b"), ("c", "a")], auto_create_nodes=True)
        for mode in ("out", "in", "all"):
            assert g.retrieve("a", mode=mode).nodes.height == 3

    def test_rels(self):
        g = _carol()
        r = g.retrieve("Tiny Tim", rels=["SON_OF", "MARRIED_TO"])
        assert r.nodes["label"].to_list() == ["Tiny Tim", "Bob Cratchit", "Mrs. Cratchit"]
        assert sorted(r.edges["id"]) == [2, 3]
        assert g.retrieve("Tiny Tim", rels="SON_OF").nodes.height == 2

    def test_rels_on_an_edge_with_a_list(self):
        g = ec.Graph().add_edges(
            [("a", "b", {"rel": ["X", "Y"]}), ("b", "c", {"rel": "Z"}), ("c", "d")],
            auto_create_nodes=True,
        )
        assert g.retrieve("a", rels="Y", hops=3).nodes["label"].to_list() == ["a", "b"]
        assert g.retrieve("a", rels=["Y", "Z"], hops=3).nodes.height == 3

    def test_seeds_rank_by_score(self):
        g = _carol()
        r = g.retrieve({"Fred": 0.2, "Belle": 0.9}, hops=0)
        assert r.nodes["label"].to_list() == ["Belle", "Fred"]
        assert r.seeds == [g.get_id_from_label("Belle"), g.get_id_from_label("Fred")]

    def test_max_edges(self):
        g = _carol()
        r = g.retrieve("Bob Cratchit", max_nodes=None)
        r2 = g.retrieve("Bob Cratchit", max_nodes=None, max_edges=3)
        assert r2.edges.equals(r.edges.head(3))
        assert r2.dropped_edges == r.edges["id"].to_list()[3:]
        assert r2.dropped_nodes == []
        assert r2.truncated
        assert r2.graph.count_edges() == 3
        assert g.retrieve("Bob Cratchit", max_edges=0).edges.height == 0

    def test_weight_ranks_the_edges(self):
        g = ec.Graph().add_edges(
            [("a", "b", {"w": 1}), ("a", "c", {"w": 5}), ("b", "c", {"w": 3})],
            auto_create_nodes=True,
        )
        assert g.retrieve("a", weight="w").edges["score"].to_list() == [5, 3, 1]
        with pytest.raises(ValueError, match="no numeric 'x' attribute"):
            g.retrieve("a", weight="x")


class TestPagerank:
    def test_against_brute_force(self):
        g = _carol()
        seeds = {"Marley": 2.0, "Tiny Tim": 1.0}
        r = g.retrieve(seeds, method="ppr", max_nodes=None)
        expected = _pagerank(g, {g.get_id_from_label(k): v for k, v in seeds.items()})
        found = dict(zip(r.nodes["id"], r.nodes["score"]))
        assert found.keys() == {n for n, s in expected.items() if s > 0}
        for node, score in found.items():
            assert score == pytest.approx(expected[node], abs=1e-7)
        assert sum(found.values()) == pytest.approx(1)
        assert r.nodes["score"].to_list() == sorted(r.nodes["score"], reverse=True)

    def test_reasons(self):
        r = _carol().retrieve(["Marley", "Tiny Tim"], method="ppr", max_nodes=5)
        assert dict(zip(r.nodes["label"], r.nodes["reason"])) == {
            "Scrooge": "pagerank",
            "Tiny Tim": "seed",
            "Marley": "seed",
            "Bob Cratchit": "pagerank",
            "Ghost of Christmas Present": "pagerank",
        }

    def test_weighted_damping_mode_rels(self):
        g = ec.Graph(directed=True).add_edges(
            [
                ("a", "b", {"w": 1.0, "rel": "X"}),
                ("a", "c", {"w": 3.0, "rel": "X"}),
                ("b", "d", {"w": 2.0, "rel": "Y"}),
                ("c", "a", {"w": 1.0, "rel": "X"}),
                ("d", "c", {"w": 0.5, "rel": "X"}),
            ],
            auto_create_nodes=True,
        )
        a = g.get_id_from_label("a")
        for kwargs in [
            {"weight": "w"},
            {"damping": 0.5},
            {"mode": "out"},
            {"mode": "in", "weight": "w"},
            {"rels": ["X"]},
            {"mode": "out", "rels": "X", "weight": "w", "damping": 0.3},
        ]:
            r = g.retrieve("a", method="ppr", max_nodes=None, **kwargs)
            expected = _pagerank(g, {a: 1.0}, **kwargs)
            found = dict(zip(r.nodes["id"], r.nodes["score"]))
            assert found.keys() == {n for n, s in expected.items() if s > 1e-12}, kwargs
            for node, score in found.items():
                assert score == pytest.approx(expected[node], abs=1e-7), kwargs

    def test_damping_zero_keeps_the_seeds(self):
        r = _carol().retrieve({"Fred": 3, "Belle": 1}, method="ppr", damping=0)
        assert r.nodes.select("label", "score").rows() == [("Fred", 0.75), ("Belle", 0.25)]

    def test_a_seed_scoring_zero_is_kept(self):
        g = ec.Graph(directed=True).add_edges([("a", "b")], auto_create_nodes=True)
        g.add_node("z")
        r = g.retrieve({"a": 1, "z": 0}, method="ppr", mode="out")
        assert r.nodes.select("label", "reason").rows() == [
            ("a", "seed"),
            ("b", "pagerank"),
            ("z", "seed"),
        ]

    def test_weights_must_be_non_negative(self):
        g = ec.Graph().add_edges([("a", "b", {"w": -1})], auto_create_nodes=True)
        with pytest.raises(ValueError, match="non-negative"):
            g.retrieve("a", method="ppr", weight="w")


class TestSteiner:
    def test_joins_the_seeds_worth_joining(self):
        g = _carol()
        r = g.retrieve({"Marley": 0.9, "Bob Cratchit": 0.8, "Fezziwig": 0.2}, method="pcst")
        assert r.nodes.select("label", "reason").rows() == [
            ("Marley", "seed"),
            ("Scrooge", "connects"),
            ("Bob Cratchit", "seed"),
        ]
        assert r.nodes["score"].to_list() == pytest.approx([1, 0, 0.8 / 0.9])
        assert sorted(r.edges["id"]) == [1, 5]
        assert r.dropped_nodes == []
        # Worth it at 0.3: the prize, 1/3, is more than one edge's cost
        r = g.retrieve({"Marley": 0.9, "Bob Cratchit": 0.8, "Fezziwig": 0.3}, method="pcst")
        assert r.nodes["label"].to_list()[-1] == "Fezziwig"

    def test_cost(self):
        g = ec.Graph().add_edges(
            [("a", "x"), ("x", "y"), ("y", "z"), ("z", "b")], auto_create_nodes=True
        )
        # Four edges at 0.25 cost exactly the prize: no gain
        assert g.retrieve(["a", "b"], method="pcst").nodes["label"].to_list() == ["a"]
        r = g.retrieve(["a", "b"], method="pcst", cost=0.2)
        assert r.nodes["label"].to_list() == ["a", "x", "y", "z", "b"]
        assert r.graph.count_edges() == 4
        assert g.retrieve(["a", "b"], method="pcst", cost=0).nodes.height == 5

    def test_is_a_tree(self):
        g = ec.les_miserables()
        seeds = {"Valjean": 1.0, "Gavroche": 0.9, "Myriel": 0.8, "Fantine": 0.7, "Javert": 0.5}
        r = g.retrieve(seeds, method="pcst")
        assert r.graph.count_edges() == r.graph.count_nodes() - 1
        assert r.graph.is_connected()
        assert r.nodes["id"][0] == g.get_id_from_label("Valjean")

    def test_budget_keeps_whole_paths(self):
        g = ec.Graph().add_edges([("a", "x"), ("x", "b"), ("a", "c")], auto_create_nodes=True)
        r = g.retrieve({"a": 1, "b": 0.9, "c": 0.8}, method="pcst", max_nodes=2)
        # The path to b needs two nodes, so c (one edge away) goes in instead
        assert r.nodes["label"].to_list() == ["a", "c"]
        assert _labels(g, r.dropped_nodes) == ["x", "b"]

    def test_needs_a_score(self):
        with pytest.raises(ValueError, match="above 0"):
            _carol().retrieve({"Fred": 0}, method="pcst")


class TestPaths:
    def test_shortest_paths(self):
        g = _carol()
        r = g.retrieve(["Marley", "Tiny Tim"], method="paths")
        assert r.nodes.select("label", "reason").rows() == [
            ("Marley", "seed"),
            ("Tiny Tim", "seed"),
            ("Scrooge", "on a path"),
            ("Bob Cratchit", "on a path"),
        ]
        assert r.nodes["score"].to_list() == [1, 1, 1, 1]
        assert sorted(r.edges["id"]) == [1, 2, 5]

    def test_against_brute_force_lengths(self):
        g = ec.les_miserables()
        names = ["Valjean", "Myriel", "Gavroche", "Marius", "Child1"]
        r = g.retrieve(names, method="paths", max_nodes=None)
        ids = [g.get_id_from_label(n) for n in names]
        sub = r.graph
        for a, b in itertools.combinations(ids, 2):
            assert _distances(sub, [a])[b] == _distances(g, [a])[b]

    def test_score_is_the_share_of_paths(self):
        g = ec.Graph().add_edges([("a", "h"), ("b", "h"), ("c", "h")], auto_create_nodes=True)
        r = g.retrieve(["a", "b", "c"], method="paths")
        assert dict(zip(r.nodes["label"], r.nodes["score"])) == pytest.approx(
            {"a": 2 / 3, "b": 2 / 3, "c": 2 / 3, "h": 1.0}
        )

    def test_directed_takes_the_shorter_way(self):
        g = ec.Graph(directed=True).add_edges(
            [("a", "x"), ("x", "y"), ("y", "b"), ("b", "a")], auto_create_nodes=True
        )
        r = g.retrieve(["a", "b"], method="paths", mode="out")
        assert r.nodes["label"].to_list() == ["a", "b"]
        assert r.graph.count_edges() == 1

    def test_unjoined_seeds(self):
        g = ec.Graph().add_nodes(["a", "b"])
        r = g.retrieve(["a", "b"], method="paths")
        assert r.nodes.select("label", "score").rows() == [("a", 0.0), ("b", 0.0)]

    def test_budget(self):
        g = ec.Graph().add_edges(
            [("a", "x"), ("x", "b"), ("a", "p"), ("p", "q"), ("q", "c")], auto_create_nodes=True
        )
        r = g.retrieve(["a", "b", "c"], method="paths", max_nodes=4)
        assert r.nodes["label"].to_list() == ["a", "b", "c", "x"]
        assert _labels(g, r.dropped_nodes) == ["p", "q"]
        r = g.retrieve(["a", "b", "c"], method="paths", max_nodes=2)
        assert r.nodes["label"].to_list() == ["a", "b"]
        assert _labels(g, r.dropped_nodes) == ["c", "x"]


class TestCommunity:
    def _graph(self):
        g = ec.Graph().add_nodes(
            [
                ("a", {"communities": [0, 2], "community": 2}),
                ("b", {"communities": [0, 2], "community": 2}),
                ("c", {"communities": [0, 3], "community": 3}),
                ("d", {"communities": [1], "community": 1}),
                ("e", {}),
            ]
        )
        return g.add_edges([("a", "b"), ("b", "c"), ("c", "d")])

    def test_finest(self):
        r = self._graph().retrieve("a", method="community")
        assert r.nodes.select("label", "score", "reason").rows() == [
            ("a", 1.0, "seed"),
            ("b", 1.0, "community 2"),
        ]

    def test_level(self):
        r = self._graph().retrieve("a", method="community", level=0)
        assert r.nodes["label"].to_list() == ["a", "b", "c"]
        # d's hierarchy stops at level 0, so at level 1 it's in community 1
        r = self._graph().retrieve("d", method="community", level=1)
        assert r.nodes["label"].to_list() == ["d"]

    def test_share_of_the_seed_scores(self):
        r = self._graph().retrieve({"a": 3, "c": 1, "e": 1}, method="community")
        assert dict(zip(r.nodes["label"], r.nodes["score"])) == pytest.approx(
            {"a": 0.6, "b": 0.6, "c": 0.2, "e": 0.2}
        )

    def test_with_leiden(self):
        g = ec.les_miserables()
        g.cmty_leiden_hierarchical(max_cluster_size=10, seed=1)
        r = g.retrieve("Valjean", method="community", max_nodes=None)
        valjean = g.get_node(g.get_id_from_label("Valjean")).attributes["community"]
        members = {
            n
            for n in g.get_node_ids(limit=None)
            if g.get_node(n).attributes["community"] == valjean
        }
        assert set(r.nodes["id"]) == members

    def test_needs_communities(self):
        with pytest.raises(ValueError, match="cmty_leiden_hierarchical"):
            _carol().retrieve("Fred", method="community")


class TestSeeds:
    def test_forms(self):
        g = _carol()
        fred = g.get_id_from_label("Fred")
        expected = g.retrieve("Fred").nodes
        assert g.retrieve(fred).nodes.equals(expected)
        assert g.retrieve(["Fred"]).nodes.equals(expected)
        assert g.retrieve({"Fred": 1.0}).nodes.equals(expected)
        assert g.retrieve(pl.DataFrame({"id": [fred]})).nodes.equals(expected)

    def test_tables_from_search(self):
        g = _carol()
        found = g.find_nodes("ghost")
        r = g.retrieve(found, method="ppr")
        assert r.seeds == found["id"].to_list()
        expected = _pagerank(g, dict(zip(found["id"], found["score"])))
        top = r.nodes["id"][0]
        assert r.nodes["score"][0] == pytest.approx(expected[top], abs=1e-7)

    def test_duplicates_keep_the_best_score(self):
        g = _carol()
        fred = g.get_id_from_label("Fred")
        r = g.retrieve(pl.DataFrame({"id": [fred, fred], "score": [0.2, 0.7]}), method="ppr")
        assert r.seeds == [fred]

    @pytest.mark.parametrize(
        "seeds, error, match",
        [
            ([], ValueError, "at least one seed"),
            ({"Fred": -1}, ValueError, "non-negative"),
            ({"Fred": float("nan")}, ValueError, "non-negative"),
            ({"Fred": "high"}, ValueError, "non-negative"),
            (3.5, TypeError, "seeds must be"),
            (pl.DataFrame({"node": [1]}), ValueError, "'id' column"),
            ("Nobody", ec.NodeNotFoundError, "Nobody"),
        ],
    )
    def test_bad_seeds(self, seeds, error, match):
        with pytest.raises(error, match=match):
            _carol().retrieve(seeds)


class TestErrors:
    @pytest.mark.parametrize(
        "kwargs, error, match",
        [
            ({"method": "bfs"}, ValueError, "'khop', 'ppr', 'pcst', 'paths' or 'community'"),
            ({"hops": 1, "method": "ppr"}, ValueError, "hops= applies to method='khop' only"),
            ({"damping": 0.5}, ValueError, "damping= applies to method='ppr' only"),
            ({"cost": 0.5}, ValueError, "cost= applies to method='pcst' only"),
            ({"level": 0}, ValueError, "level= applies to method='community' only"),
            ({"max_nodes": 0}, ValueError, "max_nodes= must be a positive integer"),
            ({"max_nodes": True}, ValueError, "max_nodes= must be a positive integer"),
            ({"max_edges": -1}, ValueError, "max_edges= must be a non-negative integer"),
            ({"hops": -1}, ValueError, "hops= must be a non-negative integer"),
            ({"hops": 1.5}, ValueError, "hops= must be a non-negative integer"),
            ({"method": "ppr", "damping": 1}, ValueError, "less than 1"),
            ({"method": "ppr", "damping": -0.1}, ValueError, "less than 1"),
            ({"method": "pcst", "cost": -1}, ValueError, "non-negative number"),
            ({"method": "pcst", "cost": math.inf}, ValueError, "non-negative number"),
            ({"method": "community", "level": -1}, ValueError, "level= must be"),
            ({"mode": "both"}, ValueError, "'all', 'out' or 'in'"),
            ({"rels": 3}, TypeError, "rels= must be"),
            ({"rels": ["A", 3]}, TypeError, "rels= must be"),
            ({"weight": 3}, TypeError, "weight= must be"),
        ],
    )
    def test_raises(self, kwargs, error, match):
        g = _carol()
        with pytest.raises(error, match=match):
            g.retrieve("Fred", **kwargs)
        assert len(g.steps) == 1

    def test_rust_rejects_a_bad_mode(self):
        with pytest.raises(ValueError, match="mode="):
            rust.retrieval_hops(_carol()._graph, [1], 1, "both")


class TestRetrieval:
    def test_graph_keeps_ids_and_attributes(self):
        g = _carol()
        g.set_node_attrs("description", "Scrooge's nephew", nodes=["Fred"])
        r = g.retrieve("Fred", hops=1)
        assert sorted(r.graph.get_node_ids()) == sorted(r.nodes["id"])
        fred = g.get_id_from_label("Fred")
        assert r.graph.get_node(fred).attributes == {"description": "Scrooge's nephew"}
        assert sorted(r.graph.get_edge_ids()) == sorted(r.edges["id"])
        assert r.graph.get_edge(4).attributes == {"rel": "NEPHEW_OF"}
        assert r.graph.is_directed()
        # The retrieval's graph is a copy
        r.graph.get_node(fred).attributes["description"] = "changed"
        assert g.get_node(fred).attributes == {"description": "Scrooge's nephew"}

    def test_repr(self):
        g = _carol()
        assert repr(g.retrieve("Tiny Tim", hops=1)) == (
            "Retrieval(method='khop', 1 seed, 3 nodes, 2 edges)"
        )
        assert repr(g.retrieve(["Marley", "Fred"], method="ppr", max_nodes=3, max_edges=1)) == (
            "Retrieval(method='ppr', 2 seeds, 3 nodes, 1 edge, dropped 7 nodes and 1 edge)"
        )

    def test_to_context_follows_the_ranking(self):
        g = _carol()
        r = g.retrieve(["Marley", "Tiny Tim"], method="ppr", max_nodes=6)
        context = r.to_context()
        assert context.node_ids == r.nodes["id"].to_list()
        assert set(context.edge_ids) == set(r.edges["id"])
        assert context.edge_ids == [e for e in r.edges["id"] if e in context.edge_ids]
        # The budget leaves out the nodes ranked last
        small = r.to_context(max_tokens=context.tokens - 1)
        assert small.truncated
        assert small.node_ids == context.node_ids[: len(small.node_ids)]

    def test_to_context_formats(self):
        r = _carol().retrieve("Tiny Tim", hops=1)
        assert r.to_context("triples") == (
            "(Tiny Tim, SON_OF, Bob Cratchit)\n(Ghost of Christmas Present, FORESEES, Tiny Tim)"
        )
        assert r.to_context("json").startswith("{")
        with pytest.raises(ValueError, match="format="):
            r.to_context("yaml")

    def test_to_context_ranks_differ_from_the_graphs(self):
        g = _carol()
        r = g.retrieve(["Marley", "Tiny Tim"], method="ppr", max_nodes=None)
        # Scrooge comes first either way, but by PageRank the seeds come before Bob Cratchit,
        # who has more relationships
        by_degree = r.graph.to_context().node_ids
        assert r.to_context().node_ids == r.nodes["id"].to_list() != by_degree
        assert sorted(by_degree) == sorted(r.to_context().node_ids)


class TestStep:
    def test_graph_is_unchanged(self):
        g = _carol()
        before = _state(g)
        for method in ("khop", "ppr", "pcst", "paths"):
            g.retrieve(["Fred", "Tiny Tim"], method=method)
        g.find_nodes("scrooge")
        assert _state(g) == before

    def test_query_step(self):
        g = _carol()
        g.retrieve("Bob Cratchit", max_nodes=6)
        step = g.steps[-1]
        assert step.kind == "query"
        assert step.method == "retrieve"
        assert step.code == "G.retrieve('Bob Cratchit', max_nodes=6)"
        assert step.narration == (
            "retrieve() gathered 6 nodes and 6 edges within 2 hops of Bob Cratchit, leaving out "
            "4 nodes."
        )
        assert step.delta.nodes_selected[0] == "Bob Cratchit"
        assert step.delta.metric_values["Scrooge"] == 0.5

    def test_code_shows_the_non_default_arguments(self):
        g = _carol()
        g.retrieve(["Fred", "Belle"], method="ppr", damping=0.5, rels="X", mode="out")
        assert g.steps[-1].code == (
            "G.retrieve(<2 seeds>, method='ppr', damping=0.5, rels='X', mode='out')"
        )
        assert g.steps[-1].narration == (
            "retrieve() gathered 2 nodes and 0 edges by personalized PageRank from 2 seeds."
        )

    def test_no_step_inside_another(self):
        g = _carol()
        with g._no_recording():
            g.retrieve("Fred")
            g.find_nodes("fred")
        assert len(g.steps) == 1


class TestFindNodes:
    def _graph(self):
        return ec.Graph().add_nodes(
            [
                ("Ebenezer Scrooge", {"description": "A miser", "type": "PERSON"}),
                ("Jacob Marley", {"description": ["A ghost", "Scrooge's partner"]}),
                ("scrooge", {"type": "PLACE"}),
                ("Bob Cratchit", {"description": None}),
                ("Scrooge & Marley", {"type": ["FIRM", "PLACE"]}),
            ]
        )

    def test_contains(self):
        df = self._graph().find_nodes("Scrooge")
        assert df.schema == pl.Schema(FOUND_COLUMNS)
        # An exact match first, then the ties by ID
        assert df.rows() == [
            (3, "scrooge", 1.0),
            (1, "Ebenezer Scrooge", 7 / 16),
            (5, "Scrooge & Marley", 7 / 16),
        ]

    def test_exact(self):
        assert self._graph().find_nodes("  SCROOGE ", method="exact").rows() == [
            (3, "scrooge", 1.0)
        ]

    def test_fuzzy(self):
        g = self._graph()
        assert g.find_nodes("Bob Crachit", method="fuzzy").rows() == [
            (4, "Bob Cratchit", 1 - 1 / 12)
        ]
        assert g.find_nodes("Bob Crachit", method="fuzzy", threshold=0.95).height == 0

    def test_by_attribute_with_lists(self):
        df = self._graph().find_nodes("ghost", by="description")
        assert df.rows() == [(2, "Jacob Marley", 5 / 7)]

    def test_types_and_k(self):
        g = self._graph()
        assert g.find_nodes("scrooge", types="PLACE")["id"].to_list() == [3, 5]
        assert g.find_nodes("scrooge", k=1)["id"].to_list() == [3]
        assert g.find_nodes("scrooge", k=None).height == 3
        assert g.find_nodes("nobody").height == 0
        assert g.find_nodes("nobody").schema == pl.Schema(FOUND_COLUMNS)

    def test_unlabeled_nodes_are_skipped(self):
        g = ec.Graph().add_node(name="Fred").add_node("Fred")
        assert g.find_nodes("fred")["id"].to_list() == [2]
        assert g.find_nodes("fred", by="name").rows() == [(1, None, 1.0)]

    def test_step(self):
        g = self._graph()
        g.find_nodes("scrooge", method="exact", k=3)
        step = g.steps[-1]
        assert step.kind == "query"
        assert step.code == "G.find_nodes('scrooge', method='exact', k=3)"
        assert step.narration == "find_nodes() found 1 node matching 'scrooge'."
        assert step.delta.metric_values == {"scrooge": 1.0}

    @pytest.mark.parametrize(
        "args, kwargs, error, match",
        [
            ((3,), {}, TypeError, "finds text"),
            (("x",), {"by": 3}, TypeError, "by= must be"),
            (("x",), {"method": "regex"}, ValueError, "'contains', 'exact' or 'fuzzy'"),
            (("x",), {"k": 0}, ValueError, "k= must be"),
            (("x",), {"threshold": 0.5}, ValueError, "method='fuzzy' only"),
            (("x",), {"method": "fuzzy", "threshold": 0}, ValueError, "greater than 0"),
            (("x",), {"method": "fuzzy", "threshold": 2}, ValueError, "at most 1"),
            ((" ",), {}, ValueError, "needs text"),
        ],
    )
    def test_raises(self, args, kwargs, error, match):
        with pytest.raises(error, match=match):
            self._graph().find_nodes(*args, **kwargs)

    def test_non_text_raises(self):
        g = ec.Graph().add_node("a", name=7)
        with pytest.raises(TypeError, match="node 'a' has name=7"):
            g.find_nodes("7", by="name")

    def test_rust_rejects_a_bad_threshold(self):
        with pytest.raises(ValueError, match="greater than 0"):
            rust.string_scores("a", ["a"], 0.0)


# Small alphabets so that matches are common, with case and spaces to normalize
NAMES = st.text(alphabet="abAB c", max_size=6)


class TestFindAgainstBruteForce:
    @settings(max_examples=200, deadline=None)
    @given(
        names=st.lists(NAMES, max_size=10),
        query=NAMES.filter(lambda q: q.strip()),
        method=st.sampled_from(["contains", "exact", "fuzzy"]),
        threshold=st.sampled_from([0.3, 0.5, 0.75, 0.85, 1.0]),
    )
    def test_scores(self, names, query, method, threshold):
        g = ec.Graph()
        for name in names:
            g.add_node(name=name)
        q = _normal(query)
        expected = {}
        for node_id, name in enumerate(names, 1):
            v = _normal(name)
            if not v:
                continue
            if method == "exact" and v == q:
                expected[node_id] = 1.0
            elif method == "contains" and q in v:
                expected[node_id] = len(q) / len(v)
            elif method == "fuzzy":
                score = 1 - _levenshtein(q, v) / max(len(q), len(v))
                if score + 1e-9 >= threshold:
                    expected[node_id] = score
        kwargs = {"threshold": threshold} if method == "fuzzy" else {}
        df = g.find_nodes(query, by="name", method=method, k=None, **kwargs)
        found = dict(zip(df["id"], df["score"]))
        assert found.keys() == expected.keys()
        for node_id, score in expected.items():
            assert found[node_id] == pytest.approx(score)
        keys = [(-s, i) for i, s in zip(df["id"], df["score"])]
        assert keys == sorted(keys)


@st.composite
def _graphs(draw):
    directed = draw(st.booleans())
    n = draw(st.integers(1, 9))
    pairs = draw(
        st.lists(
            st.tuples(st.integers(1, n), st.integers(1, n), st.sampled_from(["X", "Y"])),
            max_size=20,
        )
    )
    g = ec.Graph(directed=directed).add_nodes([f"n{i}" for i in range(1, n + 1)])
    g.add_edges([(a, b, {"rel": rel}) for a, b, rel in pairs])
    seeds = draw(st.lists(st.integers(1, n), min_size=1, max_size=3, unique=True))
    return g, seeds


class TestWalksAgainstBruteForce:
    @settings(max_examples=150, deadline=None)
    @given(
        case=_graphs(),
        hops=st.integers(0, 3),
        mode=st.sampled_from(["all", "out", "in"]),
        rels=st.sampled_from([None, ["X"]]),
    )
    def test_khop(self, case, hops, mode, rels):
        g, seeds = case
        r = g.retrieve(seeds, hops=hops, mode=mode, rels=rels, max_nodes=None)
        dist = {n: d for n, d in _distances(g, seeds, mode, rels).items() if d <= hops}
        found = dict(zip(r.nodes["id"], r.nodes["score"]))
        assert found.keys() == dist.keys()
        for node, d in dist.items():
            assert found[node] == pytest.approx(1 / (1 + d))
        # Ranked by score, then seeds first, then degree, then ID
        keys = [
            (-found[n], n not in seeds, seeds.index(n) if n in seeds else 0, -_degree(g, n), n)
            for n in r.nodes["id"]
        ]
        assert keys == sorted(keys)

    @settings(max_examples=150, deadline=None)
    @given(
        case=_graphs(),
        mode=st.sampled_from(["all", "out", "in"]),
        rels=st.sampled_from([None, ["Y"]]),
    )
    def test_ppr(self, case, mode, rels):
        g, seeds = case
        r = g.retrieve(seeds, method="ppr", mode=mode, rels=rels, max_nodes=None)
        expected = _pagerank(g, dict.fromkeys(seeds, 1.0), mode=mode, rels=rels)
        found = dict(zip(r.nodes["id"], r.nodes["score"]))
        assert {n for n, s in expected.items() if s > 1e-9} <= found.keys()
        for node, score in found.items():
            assert score == pytest.approx(expected[node], abs=1e-7)

    @settings(max_examples=150, deadline=None)
    @given(
        case=_graphs(),
        mode=st.sampled_from(["all", "out", "in"]),
        rels=st.sampled_from([None, ["X"]]),
    )
    def test_paths(self, case, mode, rels):
        g, seeds = case
        r = g.retrieve(seeds, method="paths", mode=mode, rels=rels, max_nodes=None)
        kept = set(r.nodes["id"])
        assert set(seeds) <= kept
        for a, b in itertools.combinations(seeds, 2):
            best = min(
                _distances(g, [a], mode, rels).get(b, math.inf),
                _distances(g, [b], mode, rels).get(a, math.inf),
            )
            within = min(
                _distances(r.graph, [a], mode).get(b, math.inf),
                _distances(r.graph, [b], mode).get(a, math.inf),
            )
            if best < math.inf:
                assert within == best

    @settings(max_examples=150, deadline=None)
    @given(case=_graphs(), cost=st.sampled_from([0, 0.1, 0.25, 0.5, 1.0]))
    def test_pcst_is_a_tree_from_the_best_seed(self, case, cost):
        g, seeds = case
        prizes = {s: 1.0 - 0.2 * i for i, s in enumerate(seeds)}
        r = g.retrieve(prizes, method="pcst", cost=cost, max_nodes=None)
        assert r.nodes["id"][0] == seeds[0]
        assert r.graph.count_edges() == r.graph.count_nodes() - 1
        assert r.graph.is_connected()
        # Every node left out of the tree but a seed is a seed not worth its path
        dist = _distances(g, list(r.nodes["id"]))
        for s in seeds:
            if s not in set(r.nodes["id"]) and s in dist:
                assert prizes[s] - cost * dist[s] <= 1e-9

    @settings(max_examples=100, deadline=None)
    @given(
        case=_graphs(),
        max_nodes=st.integers(1, 5),
        method=st.sampled_from(["khop", "ppr", "pcst", "paths"]),
    )
    def test_budget(self, case, max_nodes, method):
        g, seeds = case
        full = g.retrieve(seeds, method=method, max_nodes=None)
        r = g.retrieve(seeds, method=method, max_nodes=max_nodes)
        assert r.nodes.height <= max_nodes
        assert not set(r.nodes["id"]) & set(r.dropped_nodes)
        if method in ("khop", "ppr"):
            assert r.nodes["id"].to_list() == full.nodes["id"].to_list()[:max_nodes]
            assert r.dropped_nodes == full.nodes["id"].to_list()[max_nodes:]
        kept = set(r.nodes["id"])
        for _, source, target, _ in r.edges.rows():
            assert source in kept and target in kept
