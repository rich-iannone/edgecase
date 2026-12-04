"""Tests for the `layout_*()` methods and plotting from stored positions.

The deterministic layouts are checked coordinate for coordinate against NetworkX; the iterative
ones are checked for the properties they guarantee (reproducibility, scale and center, fixed
nodes, edges drawn shorter than random pairs), and every layout for argument validation, step
recording and `return_dict=`.
"""

import itertools
import json
import math
import random
import re

import edgecase as ec
import networkx as nx
import pytest
from edgecase.steps import KIND_MUTATE

np = pytest.importorskip("numpy")


def to_nx(g):
    G = nx.DiGraph() if g.is_directed() else nx.Graph()
    G.add_nodes_from(sorted(g.get_node_ids(limit=None)))
    G.add_edges_from((s, t) for _, s, t in g.get_edges_as_tuples())
    return G


def max_diff(ours, theirs):
    assert set(ours) == set(theirs)
    return max(max(abs(ours[k][0] - theirs[k][0]), abs(ours[k][1] - theirs[k][1])) for k in ours)


def weighted_graph(edges):
    """A weighted graph on nodes 1..n from `(source, target, weight)` triples."""
    g = ec.Graph(weighted=True)
    for _ in range(max(max(s, t) for s, t, _ in edges)):
        g.add_node()
    for s, t, w in edges:
        g.add_edge(s, t, weight=w)
    return g


def extent(pos):
    """Largest absolute coordinate."""
    return max(max(abs(x), abs(y)) for x, y in pos.values())


def mean_edge_ratio(g, pos):
    """Mean edge length over the mean distance between random pairs of nodes."""

    def d(a, b):
        return math.dist(pos[a], pos[b])

    edges = [(s, t) for _, s, t in g.get_edges_as_tuples() if s != t]
    ids = list(pos)
    rng = random.Random(0)
    pairs = [tuple(rng.sample(ids, 2)) for _ in range(2000)]
    return (sum(d(*e) for e in edges) / len(edges)) / (sum(d(*p) for p in pairs) / len(pairs))


ALL_LAYOUTS = [
    "layout_circular",
    "layout_shell",
    "layout_random",
    "layout_spiral",
    "layout_spectral",
    "layout_force",
    "layout_spring",
    "layout_kamada_kawai",
    "layout_forceatlas2",
    "layout_arf",
    "layout_rings",
    "layout_group_in_a_box",
    "layout_embedding",
]
SEEDED = {
    "layout_random",
    "layout_force",
    "layout_spring",
    "layout_forceatlas2",
    "layout_arf",
    "layout_rings",
    "layout_group_in_a_box",
}


def call(g, method, **kwargs):
    if method in SEEDED:
        kwargs.setdefault("seed", 1)
    ids = g.get_node_ids(limit=None)
    if method == "layout_rings":
        return g.layout_rings({n: n % 3 for n in ids}, **kwargs)
    if method == "layout_group_in_a_box":
        return g.layout_group_in_a_box({n: n % 3 for n in ids}, **kwargs)
    if method == "layout_embedding":
        return g.layout_embedding({n: [n, n % 3, n % 5] for n in ids}, **kwargs)
    return getattr(g, method)(**kwargs)


# =============================================================================
# NetworkX parity for the deterministic layouts
# =============================================================================


class TestNetworkXParity:
    # NetworkX computes circle angles in float32, so its coordinates are off by up to ~6e-7
    TOL = 1e-6

    def test_circular(self):
        g = ec.karate_club()
        G = to_nx(g)
        ours = g.layout_circular(order="id", return_dict=True)
        assert max_diff(ours, nx.circular_layout(G)) < self.TOL
        ours = g.layout_circular(order="id", scale=2, center=(1, -1), return_dict=True)
        assert max_diff(ours, nx.circular_layout(G, scale=2, center=(1, -1))) < self.TOL

    @pytest.mark.parametrize(
        "nlist",
        [
            None,
            [[1, 2, 3], [4, 5, 6, 7, 8, 9, 10], list(range(11, 35))],
            [[1], list(range(2, 35))],
        ],
    )
    def test_shell(self, nlist):
        g = ec.karate_club()
        ours = g.layout_shell(nlist=nlist, scale=3, return_dict=True)
        assert max_diff(ours, nx.shell_layout(to_nx(g), nlist=nlist, scale=3)) < 3 * self.TOL

    def test_shell_rotate(self):
        g = ec.Graph().add_cycle_graph(9)
        nlist = [[1, 2, 3], [4, 5, 6, 7, 8, 9]]
        ours = g.layout_shell(nlist=nlist, rotate=0.3, return_dict=True)
        assert max_diff(ours, nx.shell_layout(to_nx(g), nlist=nlist, rotate=0.3)) < self.TOL

    @pytest.mark.parametrize("equidistant", [False, True])
    def test_spiral(self, equidistant):
        g = ec.karate_club()
        ours = g.layout_spiral(equidistant=equidistant, return_dict=True)
        theirs = nx.spiral_layout(to_nx(g), equidistant=equidistant)
        assert max_diff(ours, theirs) < self.TOL

    @pytest.mark.parametrize("align", ["vertical", "horizontal"])
    def test_bipartite(self, align):
        g = ec.Graph().add_complete_bipartite_graph(3, 4)
        ours = g.layout_bipartite(nodes=[1, 2, 3], align=align, return_dict=True)
        theirs = nx.bipartite_layout(to_nx(g), [1, 2, 3], align=align)
        assert max_diff(ours, theirs) < 1e-12

    @pytest.mark.parametrize("align", ["vertical", "horizontal"])
    def test_bfs(self, align):
        g = ec.Graph().add_balanced_tree(2, 3)
        ours = g.layout_bfs(1, align=align, return_dict=True)
        assert max_diff(ours, nx.bfs_layout(to_nx(g), 1, align=align)) < 1e-12

    def test_multipartite(self):
        g = ec.Graph().add_complete_bipartite_graph(3, 4)
        G = to_nx(g)
        nx.set_node_attributes(G, g.get_node_attrs("part"), "part")
        ours = g.layout_multipartite("part", return_dict=True)
        assert max_diff(ours, nx.multipartite_layout(G, "part")) < 1e-12

    def test_multipartite_dict(self):
        g = ec.Graph().add_path_graph(6)
        layers = {0: [1, 2], 1: [3, 4], 2: [5, 6]}
        G = to_nx(g)
        ours = g.layout_multipartite(subset_key=layers, return_dict=True)
        assert max_diff(ours, nx.multipartite_layout(G, layers)) < 1e-12

    @pytest.mark.parametrize(
        "make",
        [
            lambda: ec.Graph().add_lollipop_graph(5, 4),
            ec.karate_club,
            lambda: ec.Graph().add_path_graph(7),
        ],
    )
    def test_spectral_up_to_sign(self, make):
        g = make()
        ours = g.layout_spectral(return_dict=True)
        theirs = nx.spectral_layout(to_nx(g))
        ids = sorted(ours)
        for axis in range(2):
            a = np.array([ours[k][axis] for k in ids])
            b = np.array([theirs[k][axis] for k in ids])
            assert min(np.abs(a - b).max(), np.abs(a + b).max()) < 1e-9

    def test_spectral_sign_is_fixed(self):
        pos = ec.Graph().add_path_graph(7).layout_spectral(return_dict=True)
        ids = sorted(pos)
        for axis in range(2):
            first = next(pos[k][axis] for k in ids if abs(pos[k][axis]) > 1e-9)
            assert first > 0

    def test_kamada_kawai_stress_matches_networkx(self):
        def stress(G, pos):
            d = dict(nx.shortest_path_length(G))
            nodes = list(G)
            total = 0.0
            for i, u in enumerate(nodes):
                for v in nodes[i + 1 :]:
                    total += (math.dist(pos[u], pos[v]) - d[u][v]) ** 2 / d[u][v] ** 2
            return total

        g = ec.Graph().add_grid_graph([5, 5])
        G = to_nx(g)
        ours = stress(G, g.layout_kamada_kawai(scale=None, return_dict=True))
        # NetworkX's result is rescaled, so compare against its unscaled solver output
        from networkx.drawing.layout import _kamada_kawai_solve

        nodes = list(G)
        dist = dict(nx.shortest_path_length(G))
        D = np.array([[dist[a][b] for b in nodes] for a in nodes], float)
        start = nx.circular_layout(G)
        raw = _kamada_kawai_solve(D, np.array([start[k] for k in nodes]), 2)
        theirs = stress(G, dict(zip(nodes, map(tuple, raw))))
        assert ours <= theirs * 1.01


# =============================================================================
# Shared behavior
# =============================================================================


class TestShared:
    @pytest.mark.parametrize("method", ALL_LAYOUTS)
    def test_stores_positions_and_chains(self, method):
        g = ec.karate_club()
        assert call(g, method) is g
        pos = g.get_node_attrs("pos")
        assert set(pos) == set(g.get_node_ids(limit=None))
        assert all(isinstance(p, list) and len(p) == 2 for p in pos.values())

    @pytest.mark.parametrize("method", ALL_LAYOUTS)
    def test_return_dict_matches_stored(self, method):
        g = ec.karate_club()
        d = call(g, method, return_dict=True)
        assert not g.get_node_attrs("pos")
        call(g, method, attr_name="xy")
        stored = g.get_node_attrs("xy")
        assert all(isinstance(v, tuple) for v in d.values())
        assert max_diff(d, {k: tuple(v) for k, v in stored.items()}) == 0

    @pytest.mark.parametrize("method", ALL_LAYOUTS)
    def test_scale_and_center(self, method):
        g = ec.karate_club()
        pos = call(g, method, scale=2.5, center=(10, -4), return_dict=True)
        shifted = {k: (x - 10, y + 4) for k, (x, y) in pos.items()}
        if method == "layout_random":
            assert extent(shifted) <= 2.5
            return
        if method == "layout_rings":
            # The outermost ring has radius `scale`
            radii = [math.hypot(x, y) for x, y in shifted.values()]
            assert max(radii) == pytest.approx(2.5, rel=1e-9)
            return
        if method == "layout_group_in_a_box":
            # The boxes fill a frame `scale` across from the center and `scale / aspect` up
            assert max(abs(x) for x, _ in shifted.values()) < 2.5
            assert max(abs(y) for _, y in shifted.values()) < 2.5 / 1.5
            return
        assert extent(shifted) == pytest.approx(2.5, rel=1e-9)
        if method != "layout_shell":
            # Rescaled layouts are centered on the mean
            assert sum(x for x, _ in pos.values()) / len(pos) == pytest.approx(10)
            assert sum(y for _, y in pos.values()) / len(pos) == pytest.approx(-4)

    @pytest.mark.parametrize("method", ALL_LAYOUTS)
    def test_single_node_and_empty(self, method):
        one = ec.Graph().add_node(label="a")
        pos = call(one, method, center=(3, 4), return_dict=True)
        assert list(pos) == [1]
        assert all(math.isfinite(v) for v in pos[1])
        assert call(ec.Graph(), method, return_dict=True) == {}

    @pytest.mark.parametrize("method", ALL_LAYOUTS)
    def test_records_a_mutation_step(self, method):
        g = ec.karate_club()
        before = len(g.steps)
        call(g, method, attr_name="where")
        step = g.steps[-1]
        assert len(g.steps) == before + 1
        assert step.kind == KIND_MUTATE
        assert step.method == method
        assert step.code.startswith(f"G.{method}(")
        assert "attr_name='where'" in step.code
        assert step.delta.attrs_changed == {"where": 34}
        assert g._computations[-1][0] == method

    @pytest.mark.parametrize(
        "method, kwargs",
        [
            ("layout_bipartite", {}),
            ("layout_bfs", {"source": 1}),
            ("layout_multipartite", {"subset_key": "part"}),
        ],
    )
    def test_structured_layouts_record_steps(self, method, kwargs):
        g = ec.Graph().add_complete_bipartite_graph(2, 3)
        getattr(g, method)(**kwargs)
        assert g.steps[-1].method == method
        assert g.steps[-1].delta.attrs_changed == {"pos": 5}
        assert len(g.get_node_attrs("pos")) == 5

    @pytest.mark.parametrize("method", ALL_LAYOUTS)
    def test_return_dict_records_nothing(self, method):
        g = ec.karate_club()
        before = (len(g.steps), len(g._computations))
        call(g, method, return_dict=True)
        assert (len(g.steps), len(g._computations)) == before

    @pytest.mark.parametrize("method", ALL_LAYOUTS)
    @pytest.mark.parametrize("scale", [0, -1, float("nan"), "big", True])
    def test_bad_scale(self, method, scale):
        with pytest.raises(ValueError, match="scale"):
            call(ec.karate_club(), method, scale=scale)

    @pytest.mark.parametrize("method", ALL_LAYOUTS)
    @pytest.mark.parametrize("center", [(1,), "ab", (0, float("inf")), None])
    def test_bad_center(self, method, center):
        with pytest.raises(ValueError, match="center"):
            call(ec.karate_club(), method, center=center)

    def test_works_beyond_1000_nodes(self):
        g = ec.Graph().add_cycle_graph(1200)
        assert len(g.layout_circular(return_dict=True)) == 1200
        assert len(g.layout_spectral(return_dict=True)) == 1200

    def test_labels_accepted_where_nodes_are_named(self):
        g = ec.Graph().add_node(label="a").add_node(label="b").add_node(label="c")
        g.add_edge("a", "b").add_edge("b", "c")
        by_label = g.layout_shell(nlist=[["b"], ["a", "c"]], return_dict=True)
        by_id = g.layout_shell(nlist=[[2], [1, 3]], return_dict=True)
        assert by_label == by_id
        assert g.layout_bfs("b", return_dict=True) == g.layout_bfs(2, return_dict=True)


# =============================================================================
# Simple layouts
# =============================================================================


class TestSimpleLayouts:
    @staticmethod
    def circle_order(pos):
        return sorted(pos, key=lambda nid: (math.atan2(pos[nid][1], pos[nid][0]) + 1e-9) % math.tau)

    @staticmethod
    def chord_crossings(g, pos):
        rank = {nid: i for i, nid in enumerate(TestSimpleLayouts.circle_order(pos))}
        chords = [
            tuple(sorted((rank[s], rank[t]))) for _, s, t in g.get_edges_as_tuples() if s != t
        ]
        return sum(
            (a < c < b) != (a < d < b)
            for i, (a, b) in enumerate(chords)
            for c, d in chords[i + 1 :]
            if len({a, b, c, d}) == 4
        )

    def test_circular_follows_a_depth_first_search(self):
        # a tree in breadth-first numbering crosses itself in ID order, but not in DFS order
        tree = ec.Graph().add_balanced_tree(2, 3)
        assert self.circle_order(tree.layout_circular(return_dict=True)) == [
            1, 2, 4, 8, 9, 5, 10, 11, 3, 6, 12, 13, 7, 14, 15,
        ]
        assert self.chord_crossings(tree, tree.layout_circular(return_dict=True)) == 0
        assert self.chord_crossings(tree, tree.layout_circular(order="id", return_dict=True)) > 0
        karate = ec.karate_club()
        dfs = self.chord_crossings(karate, karate.layout_circular(return_dict=True))
        ids = self.chord_crossings(karate, karate.layout_circular(order="id", return_dict=True))
        assert dfs < ids / 2

    def test_circular_keeps_rings_and_pieces_in_id_order(self):
        for g in [ec.Graph().add_cycle_graph(9), ec.Graph().add_wheel_graph(9)]:
            assert self.circle_order(g.layout_circular(return_dict=True)) == list(range(1, 10))
        # each piece is searched in turn, from its lowest ID; direction is ignored
        g = ec.Graph(directed=True).add_nodes(["a", "b", "c", "d", "e"])
        g.add_edges([("d", "a"), ("e", "b"), ("c", "e")])
        pos = g.layout_circular(return_dict=True)
        assert self.circle_order(pos) == [1, 4, 2, 5, 3]

    def test_circular_given_order(self):
        g = ec.Graph().add_nodes(["a", "b", "c", "d"])
        pos = g.layout_circular(order=["c", "a", 4, "b"], return_dict=True)
        assert self.circle_order(pos) == [3, 1, 4, 2]
        g.layout_circular(order=["c", "a", 4, "b"])
        assert g.steps[-1].code == "G.layout_circular(order=['c', 'a', 4, 'b'], attr_name='pos')"
        g.layout_circular()
        assert g.steps[-1].code == "G.layout_circular(attr_name='pos')"

    @pytest.mark.parametrize(
        "order", ["bfs", ["a", "b", "c"], ["a", "b", "c", "c"], ["a", "b", "c", "x"]]
    )
    def test_circular_bad_order(self, order):
        g = ec.Graph().add_nodes(["a", "b", "c", "d"])
        with pytest.raises(ValueError):
            g.layout_circular(order=order)

    def test_random_is_reproducible_and_bounded(self):
        g = ec.Graph().add_path_graph(200)
        a = g.layout_random(seed=7, return_dict=True)
        assert a == g.layout_random(seed=7, return_dict=True)
        assert a != g.layout_random(seed=8, return_dict=True)
        assert extent(a) <= 1
        b = g.layout_random(seed=7, scale=3, center=(5, 5), return_dict=True)
        assert all(2 <= x <= 8 and 2 <= y <= 8 for x, y in b.values())

    def test_shell_by_attribute(self):
        g = ec.karate_club().coreness(attr_name="core")
        pos = g.layout_shell(nlist="core", return_dict=True)
        core = g.get_node_attrs("core")
        radius = {nid: math.hypot(*p) for nid, p in pos.items()}
        # Higher cores sit on outer shells (sorted value order, innermost first)
        for u in pos:
            for v in pos:
                if core[u] < core[v]:
                    assert radius[u] < radius[v] + 1e-12

    def test_shell_errors(self):
        g = ec.Graph().add_path_graph(4)
        with pytest.raises(ValueError, match="more than one shell"):
            g.layout_shell(nlist=[[1, 2], [2, 3, 4]])
        with pytest.raises(ValueError, match="Every node must be in a shell"):
            g.layout_shell(nlist=[[1, 2], [3]])
        with pytest.raises(ValueError, match="lack the attribute"):
            g._graph.set_node_attr(1, "grp", 0)
            g.layout_shell(nlist="grp")
        with pytest.raises(ValueError, match="rotate"):
            g.layout_shell(rotate=float("nan"))

    def test_spiral_resolution(self):
        with pytest.raises(ValueError, match="resolution"):
            ec.Graph().add_path_graph(5).layout_spiral(resolution=0)

    def test_bipartite_two_colors_by_default(self):
        g = ec.Graph().add_complete_bipartite_graph(2, 3)
        pos = g.layout_bipartite(return_dict=True)
        xs = {nid: round(p[0], 9) for nid, p in pos.items()}
        assert xs[1] == xs[2] != xs[3] == xs[4] == xs[5]

    def test_bipartite_errors(self):
        with pytest.raises(ValueError):
            ec.Graph().add_cycle_graph(5).layout_bipartite()
        with pytest.raises(ValueError, match="align"):
            ec.Graph().add_path_graph(3).layout_bipartite(align="diagonal")
        with pytest.raises(ValueError, match="aspect_ratio"):
            ec.Graph().add_path_graph(3).layout_bipartite(aspect_ratio=0)

    def test_multipartite_errors(self):
        g = ec.Graph().add_path_graph(3)
        with pytest.raises(ValueError, match="lack the attribute"):
            g.layout_multipartite("layer")
        with pytest.raises(TypeError):
            g.layout_multipartite(42)

    def test_bfs_layers_follow_distance(self):
        g = ec.Graph().add_balanced_tree(3, 2)
        pos = g.layout_bfs(1, return_dict=True)
        depth = {1: 0, **{n: 1 for n in (2, 3, 4)}, **{n: 2 for n in range(5, 14)}}
        xs = {nid: round(p[0], 9) for nid, p in pos.items()}
        for u in pos:
            for v in pos:
                assert (xs[u] == xs[v]) == (depth[u] == depth[v])

    def test_bfs_unreachable(self):
        g = ec.Graph().add_path_graph(3).add_node(label="island")
        with pytest.raises(ValueError):
            g.layout_bfs(1)

    def test_bfs_directed_follows_successors(self):
        g = ec.Graph(directed=True).add_path_graph(3)
        g.layout_bfs(1)
        with pytest.raises(ValueError):
            g.layout_bfs(3)


# =============================================================================
# Iterative layouts
# =============================================================================


class TestIterativeLayouts:
    @pytest.mark.parametrize(
        "method",
        [
            "layout_force",
            "layout_spring",
            "layout_forceatlas2",
            "layout_arf",
            "layout_kamada_kawai",
        ],
    )
    def test_reproducible(self, method):
        g = ec.karate_club()
        assert call(g, method, return_dict=True) == call(g, method, return_dict=True)

    @pytest.mark.parametrize(
        "method", ["layout_force", "layout_spring", "layout_forceatlas2", "layout_arf"]
    )
    def test_seed_changes_layout(self, method):
        g = ec.karate_club()
        assert call(g, method, seed=1, return_dict=True) != call(
            g, method, seed=2, return_dict=True
        )

    @pytest.mark.parametrize(
        "method, limit",
        [
            ("layout_force", 0.5),
            ("layout_spring", 0.5),
            ("layout_kamada_kawai", 0.5),
            ("layout_forceatlas2", 0.5),
            ("layout_spectral", 0.5),
            # ARF fills a disc evenly by design; with the default `a=1.1` edges are barely
            # shorter than random pairs (as in NetworkX), so pull them in harder
            ("layout_arf", 0.7),
        ],
    )
    def test_edges_shorter_than_random_pairs(self, method, limit):
        g = ec.Graph().add_grid_graph([12, 12])
        kwargs = {"a": 2.0} if method == "layout_arf" else {}
        assert mean_edge_ratio(g, call(g, method, return_dict=True, **kwargs)) < limit

    def test_kamada_kawai_path_distances(self):
        pos = ec.Graph().add_path_graph(6).layout_kamada_kawai(scale=None, return_dict=True)
        assert math.dist(pos[1], pos[6]) == pytest.approx(5, abs=1e-3)
        assert math.dist(pos[1], pos[2]) == pytest.approx(1, abs=1e-3)

    def test_kamada_kawai_weighted_lengths(self):
        g = weighted_graph([(1, 2, 1.0), (2, 3, 4.0)])
        pos = g.layout_kamada_kawai(scale=None, return_dict=True)
        assert math.dist(pos[2], pos[3]) == pytest.approx(4, abs=1e-3)
        pos = g.layout_kamada_kawai(weighted=False, scale=None, return_dict=True)
        assert math.dist(pos[2], pos[3]) == pytest.approx(1, abs=1e-3)

    def test_kamada_kawai_disconnected(self):
        g = ec.Graph().add_path_graph(4).add_path_graph(4)
        pos = g.layout_kamada_kawai(return_dict=True)
        assert len(pos) == 8 and all(math.isfinite(c) for p in pos.values() for c in p)

    def test_kamada_kawai_rejects_zero_weight(self):
        g = weighted_graph([(1, 2, 0.0), (2, 3, 1.0)])
        with pytest.raises(ValueError):
            g.layout_kamada_kawai()

    def test_spring_fixed_nodes_stay_put(self):
        g = ec.Graph().add_lollipop_graph(6, 4).layout_circular(attr_name="start")
        start = g.get_node_attrs("start")
        pos = g.layout_spring(initial="start", fixed=[1, 3], seed=2, return_dict=True)
        for nid in (1, 3):
            assert pos[nid] == pytest.approx(tuple(start[nid]))
        assert pos[5] != pytest.approx(tuple(start[5]))

    def test_spring_fixed_needs_initial(self):
        with pytest.raises(ValueError):
            ec.Graph().add_path_graph(4).layout_spring(fixed=[1])

    def test_initial_positions_used(self):
        g = ec.Graph().add_path_graph(10)
        init = {nid: (nid, 0.0) for nid in range(1, 11)}
        a = g.layout_spring(initial=init, iterations=1, return_dict=True)
        b = g.layout_spring(initial=init, iterations=1, seed=99, return_dict=True)
        # Fully specified starting positions leave nothing to the seed
        assert a == b

    @pytest.mark.parametrize(
        "method",
        [
            "layout_force",
            "layout_spring",
            "layout_kamada_kawai",
            "layout_forceatlas2",
            "layout_arf",
        ],
    )
    def test_bad_initial(self, method):
        g = ec.Graph().add_path_graph(3)
        with pytest.raises(ValueError, match="Initial position"):
            call(g, method, initial={1: (0.0, float("nan"))})
        with pytest.raises(ValueError, match="Initial position"):
            call(g, method, initial={1: "here"})
        with pytest.raises(ValueError, match="which no node has"):
            call(g, method, initial="nowhere")

    def test_spring_validation(self):
        g = ec.Graph().add_path_graph(3)
        with pytest.raises(ValueError):
            g.layout_spring(k=0)
        with pytest.raises(ValueError):
            g.layout_spring(threshold=-1)

    def test_forceatlas2_options(self):
        g = ec.karate_club()
        base = g.layout_forceatlas2(seed=3, return_dict=True)
        for kw in (
            dict(linlog=True),
            dict(dissuade_hubs=True),
            dict(strong_gravity=True),
            dict(node_size={1: 3.0}),
            dict(node_mass={1: 10.0}),
        ):
            pos = g.layout_forceatlas2(seed=3, return_dict=True, **kw)
            assert pos != base
            assert all(math.isfinite(c) for p in pos.values() for c in p)

    def test_forceatlas2_overlap_prevention(self):
        g = ec.Graph().add_full_graph(12)
        size = {nid: 1.0 for nid in range(1, 13)}
        pos = g.layout_forceatlas2(
            node_size=size, max_iter=300, seed=1, scale=None, return_dict=True
        )
        ids = sorted(pos)
        closest = min(math.dist(pos[u], pos[v]) for i, u in enumerate(ids) for v in ids[i + 1 :])
        assert closest > 1.5

    def test_forceatlas2_validation(self):
        g = ec.Graph().add_path_graph(3)
        with pytest.raises(ValueError):
            g.layout_forceatlas2(scaling_ratio=0)
        with pytest.raises(ValueError):
            g.layout_forceatlas2(jitter_tolerance=0)
        with pytest.raises(ValueError):
            g.layout_forceatlas2(gravity=-1)
        with pytest.raises(ValueError):
            g.layout_forceatlas2(node_mass={1: 0.0})
        with pytest.raises(ValueError, match="must be a number"):
            g.layout_forceatlas2(node_mass={1: "heavy"})
        with pytest.raises(ValueError):
            g.layout_forceatlas2(node_size={1: -1.0})

    def test_arf_validation(self):
        g = ec.Graph().add_path_graph(3)
        with pytest.raises(ValueError):
            g.layout_arf(a=1.0)
        with pytest.raises(ValueError):
            g.layout_arf(scaling=0)
        with pytest.raises(ValueError):
            g.layout_arf(dt=0)
        with pytest.raises(ValueError):
            g.layout_arf(etol=-1)

    def test_negative_weights_rejected(self):
        g = weighted_graph([(1, 2, -1.0), (2, 3, 1.0)])
        for method in ("layout_spring", "layout_forceatlas2", "layout_spectral"):
            with pytest.raises(ValueError):
                call(g, method)

    def test_weights_change_spring(self):
        g = weighted_graph([(1, 2, 10.0), (2, 3, 0.1), (3, 1, 0.1)])
        weighted = g.layout_spring(seed=1, scale=None, return_dict=True)
        plain = g.layout_spring(seed=1, scale=None, weighted=False, return_dict=True)
        assert weighted != plain
        assert math.dist(weighted[1], weighted[2]) < math.dist(weighted[2], weighted[3])

    def test_large_graph_runs_in_parallel_path(self):
        g = ec.Graph().add_newman_watts_strogatz_graph(400, 4, 0.1, seed=1)
        for method in ("layout_force", "layout_spring", "layout_forceatlas2", "layout_arf"):
            pos = call(g, method, return_dict=True)
            assert len(pos) == 400
            assert extent(pos) == pytest.approx(1.0)


class TestForceLayout:
    def test_three_dimensions_store_triples(self):
        g = ec.Graph().add_hypercube_graph(3).layout_force(dim=3, seed=4)
        stored = g.get_node_attrs("pos")
        assert len(stored) == 8
        assert all(isinstance(p, list) and len(p) == 3 for p in stored.values())
        pos = g.layout_force(dim=3, seed=4, return_dict=True)
        assert pos == {nid: tuple(p) for nid, p in stored.items()}
        assert max(abs(c) for p in pos.values() for c in p) == pytest.approx(1.0)
        # A cube's corners settle at the corners of a cube
        radii = [math.hypot(*p) for p in pos.values()]
        assert max(radii) == pytest.approx(min(radii), rel=1e-2)

    def test_center_in_three_dimensions(self):
        g = ec.Graph().add_hypercube_graph(3)
        for center, mean in (((1.0, 2.0), (1.0, 2.0, 0.0)), ((1.0, 2.0, 3.0), (1.0, 2.0, 3.0))):
            pos = g.layout_force(dim=3, center=center, seed=1, return_dict=True)
            got = [sum(p[d] for p in pos.values()) / 8 for d in range(3)]
            assert got == pytest.approx(mean)
        with pytest.raises(ValueError, match="center"):
            g.layout_force(center=(1.0, 2.0, 3.0))

    def test_same_layout_for_a_seed(self):
        g = ec.Graph().add_grid_graph([20, 20])
        for dim in (2, 3):
            a = g.layout_force(dim=dim, seed=7, return_dict=True)
            assert a == g.layout_force(dim=dim, seed=7, return_dict=True)
            assert a != g.layout_force(dim=dim, seed=8, return_dict=True)

    def test_fixed_nodes_stay_put(self):
        g = ec.Graph().add_lollipop_graph(6, 4).layout_circular(attr_name="start")
        start = g.get_node_attrs("start")
        pos = g.layout_force(initial="start", fixed=[1, 3], seed=2, return_dict=True)
        for nid in (1, 3):
            assert pos[nid] == tuple(start[nid])
        assert pos[5] != pytest.approx(tuple(start[5]))

    def test_fixed_needs_initial(self):
        g = ec.Graph().add_path_graph(4)
        with pytest.raises(ValueError, match="Fixed node 1 has no initial position"):
            g.layout_force(fixed=[1])
        with pytest.raises(ValueError, match="Fixed node 1 has no initial position"):
            g.layout_force(initial={2: (0.0, 0.0)}, fixed=[1])

    def test_initial_positions_set_the_units(self):
        g = ec.Graph().add_lollipop_graph(6, 4).layout_circular(attr_name="start")
        start = g.get_node_attrs("start")
        small = g.layout_force(initial="start", scale=None, seed=1, return_dict=True)
        big = {nid: (1000 * x, 1000 * y) for nid, (x, y) in start.items()}
        large = g.layout_force(initial=big, scale=None, seed=1, return_dict=True)
        for nid in small:
            assert large[nid] == pytest.approx(tuple(1000 * c for c in small[nid]))
        # Fully specified starting positions leave nothing to the seed
        assert small == g.layout_force(initial="start", scale=None, seed=9, return_dict=True)

    def test_initial_positions_in_three_dimensions(self):
        g = ec.Graph().add_path_graph(3)
        init = {1: (0.0, 0.0, 0.0), 2: (1.0, 0.0, 0.0), 3: (2.0, 1.0, 0.0)}
        pos = g.layout_force(dim=3, initial=init, fixed=[1], return_dict=True)
        assert pos[1] == (0.0, 0.0, 0.0) and len(pos[3]) == 3
        with pytest.raises(ValueError, match=r"\(x, y, z\) triple"):
            g.layout_force(dim=3, initial={1: (0.0, 0.0)})

    def test_cluster_by_gathers_the_groups(self):
        g = ec.karate_club()
        faction = g.get_node_attrs("faction")

        def spread(pos):
            """Mean distance within a faction over the mean distance across factions"""
            pairs = list(itertools.combinations(pos, 2))
            same = [math.dist(pos[u], pos[v]) for u, v in pairs if faction[u] == faction[v]]
            other = [math.dist(pos[u], pos[v]) for u, v in pairs if faction[u] != faction[v]]
            return (sum(same) / len(same)) / (sum(other) / len(other))

        # About 0.55 without the pull and 0.28 with it, for seeds 1 to 5
        plain = g.layout_force(seed=1, return_dict=True)
        pulled = g.layout_force(
            cluster_by="faction", cluster_strength=0.5, seed=1, return_dict=True
        )
        assert spread(plain) > 0.45 and spread(pulled) < 0.35
        as_dict = g.layout_force(cluster_by=faction, cluster_strength=0.5, seed=1, return_dict=True)
        assert as_dict == pulled
        # Nodes without a group are left alone, and any value can be a group
        some = {nid: [value] for nid, value in faction.items() if nid % 3}
        pos = g.layout_force(cluster_by=some, seed=1, return_dict=True)
        assert len(pos) == 34 and all(math.isfinite(c) for p in pos.values() for c in p)

    def test_collision_keeps_nodes_apart(self):
        g = ec.karate_club()

        def closest(pos):
            return min(math.dist(pos[u], pos[v]) for u, v in itertools.combinations(pos, 2))

        # About 3 apart at closest without collision, in units where an edge is about 10 long
        assert closest(g.layout_force(scale=None, seed=1, return_dict=True)) < 6
        g.set_node_attrs("size", 4.0)
        for node_size in (4, 4.0, "size", g.get_node_attrs("size")):
            pos = g.layout_force(
                node_size=node_size, collision=1, scale=None, seed=1, return_dict=True
            )
            assert closest(pos) > 7.9
        # Without collision, the sizes do nothing
        assert g.layout_force(node_size=4, scale=None, seed=1, return_dict=True) == g.layout_force(
            scale=None, seed=1, return_dict=True
        )

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            (dict(gravity=-1), "gravity must be a non-negative number"),
            (dict(repulsion=float("nan")), "repulsion must be a non-negative number"),
            (dict(link_strength=True), "link_strength must be a non-negative number"),
            (dict(collision="hard"), "collision must be a non-negative number"),
            (dict(link_distance=0), "link_distance must be a positive number"),
            (dict(friction=1.5), "friction must be between 0 and 1"),
            (dict(dim=4), "dim must be 2 or 3"),
            (dict(dim=True), "dim must be 2 or 3"),
            (dict(node_size=-1), "node_size= must be a non-negative number"),
            (dict(node_size={1: float("inf")}), "node_size= must be a non-negative number"),
            (dict(node_size={1: "big"}), "must be a number"),
        ],
    )
    def test_validation(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            ec.Graph().add_path_graph(3).layout_force(**kwargs)


# =============================================================================
# Rings, boxes and embeddings
# =============================================================================


def _radius(p, center=(0.0, 0.0)):
    return math.dist(p, center)


def _bounding_boxes(pos, group):
    boxes = {}
    for n, (x, y) in pos.items():
        x0, y0, x1, y1 = boxes.get(group[n], (x, y, x, y))
        boxes[group[n]] = (min(x0, x), min(y0, y), max(x1, x), max(y1, y))
    return boxes


class TestRingsLayout:
    def test_each_value_is_a_ring(self):
        g = ec.karate_club()
        ring = {n: n % 3 for n in g.get_node_ids(limit=None)}
        pos = g.layout_rings(ring, seed=1, return_dict=True)
        for n, p in pos.items():
            assert _radius(p) == pytest.approx((ring[n] + 1) / 3, abs=1e-12)
        pos = g.layout_rings(ring, scale=3, center=(2, -1), seed=1, return_dict=True)
        for n, p in pos.items():
            assert _radius(p, (2, -1)) == pytest.approx(ring[n] + 1, abs=1e-12)

    def test_a_lone_first_ring_is_the_center(self):
        g = ec.Graph().add_balanced_tree(3, 2)
        depth = g.single_source_shortest_path_length(1, return_dict=True)
        pos = g.layout_rings(depth, center=(1, 1), seed=1, return_dict=True)
        assert pos[1] == (1, 1)
        for n, p in pos.items():
            assert _radius(p, (1, 1)) == pytest.approx(depth[n] / 2, abs=1e-12)

    def test_order_and_bins(self):
        g = ec.karate_club()
        ids = g.get_node_ids(limit=None)
        ring = {n: "abc"[n % 3] for n in ids}
        pos = g.layout_rings(ring, order=["c", "b", "a"], seed=1, return_dict=True)
        for n, p in pos.items():
            assert _radius(p) == pytest.approx(("cba".index(ring[n]) + 1) / 3, abs=1e-12)
        # Equal ranges of the values, the largest value in the last
        value = {n: n / 34 for n in ids}
        pos = g.layout_rings(value, bins=2, seed=1, return_dict=True)
        assert {round(_radius(p), 9) for p in pos.values()} == {0.5, 1.0}
        assert all((_radius(pos[n]) > 0.75) == (value[n] >= 0.5 + 1 / 68) for n in ids)
        assert g.layout_rings({n: 7 for n in ids}, bins=3, seed=1, return_dict=True)

    def test_values_that_dont_sort_keep_their_first_order(self):
        g = ec.Graph().add_cycle_graph(6)
        ring = {1: "x", 2: 5, 3: [1], 4: "x", 5: 5, 6: [1]}
        pos = g.layout_rings(ring, seed=1, return_dict=True)
        radii = {n: round(_radius(p), 9) for n, p in pos.items()}
        assert radii[1] == radii[4] < radii[2] == radii[5] < radii[3] == radii[6] == 1.0

    def test_neighbors_are_kept_close(self):
        g = ec.Graph().add_balanced_tree(2, 4)
        g.single_source_shortest_path_length(1, attr_name="depth")
        assert _crossings(g, g.layout_rings("depth", seed=1, return_dict=True)) == 0
        karate = ec.karate_club().coreness(attr_name="core")
        rings = karate.layout_rings("core", order=[4, 3, 2, 1], seed=1, return_dict=True)
        shells = karate.layout_shell(nlist="core", return_dict=True)
        assert mean_edge_ratio(karate, rings) < 0.8 * mean_edge_ratio(karate, shells)

    def test_same_layout_for_a_seed(self):
        g = ec.dolphins().coreness(attr_name="core")
        first = g.layout_rings("core", seed=3, return_dict=True)
        assert g.layout_rings("core", seed=3, return_dict=True) == first

    @pytest.mark.parametrize(
        "kwargs, error, match",
        [
            (dict(ring_by=None), TypeError, "ring_by= must be"),
            (dict(ring_by={1: 0}), ValueError, "2 node"),
            (dict(ring_by="nothing"), ValueError, "which no node has"),
            (dict(order=[0, 1], bins=2), ValueError, "not both"),
            (dict(bins=0), ValueError, "bins must be a positive integer"),
            (dict(bins=True), ValueError, "bins must be a positive integer"),
            (dict(bins=1.5), ValueError, "bins must be a positive integer"),
            (dict(order=[0, 1, 0]), ValueError, "twice"),
            (dict(order=[0]), ValueError, "not in order="),
            (dict(ring_by={1: 0, 2: "a", 3: 1}, bins=2), ValueError, "finite numbers"),
            (dict(ring_by={1: 0, 2: math.inf, 3: 1}, bins=2), ValueError, "finite numbers"),
            (dict(scale=None), ValueError, "scale"),
        ],
    )
    def test_validation(self, kwargs, error, match):
        g = ec.Graph().add_path_graph(3)
        kwargs.setdefault("ring_by", {1: 0, 2: 1, 3: 1})
        with pytest.raises(error, match=match):
            g.layout_rings(**kwargs)


class TestGroupInABoxLayout:
    @staticmethod
    def _communities():
        return ec.Graph().add_random_partition_graph([16, 8, 4], 0.4, 0.03, seed=1)

    def test_each_group_has_a_box_of_its_own(self):
        g = self._communities()
        community = g.get_node_attrs("community")
        pos = g.layout_group_in_a_box("community", seed=1, return_dict=True)
        boxes = _bounding_boxes(pos, community)
        assert len(boxes) == 3
        for a, b in itertools.combinations(boxes.values(), 2):
            assert a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]
        # The larger the group, the more room it takes
        size = {c: (x1 - x0) * (y1 - y0) for c, (x0, y0, x1, y1) in boxes.items()}
        by_count = sorted(boxes, key=lambda c: sum(v == c for v in community.values()))
        assert [size[c] for c in by_count] == sorted(size.values())

    @pytest.mark.parametrize("aspect", [1, 1.5, 3])
    def test_the_frame(self, aspect):
        g = self._communities()
        pos = g.layout_group_in_a_box(
            "community", aspect=aspect, scale=2, center=(5, -5), seed=1, return_dict=True
        )
        assert max(abs(x - 5) for x, _ in pos.values()) < 2
        assert max(abs(y + 5) for _, y in pos.values()) < 2 / aspect
        raw = g.layout_group_in_a_box(
            "community", aspect=aspect, scale=None, seed=1, return_dict=True
        )
        assert all(0 < x < aspect and 0 < y < 1 for x, y in raw.values())
        for n, (x, y) in raw.items():
            f = 4 / aspect
            assert pos[n] == pytest.approx(((x - aspect / 2) * f + 5, (y - 0.5) * f - 5))

    def test_nodes_without_a_group_share_a_box(self):
        g = self._communities()
        community = g.get_node_attrs("community")
        some = {n: (None if n % 4 == 0 else [community[n]]) for n in community}
        pos = g.layout_group_in_a_box(some, seed=1, return_dict=True)
        assert set(pos) == set(community)
        group = {n: "none" if some[n] is None else some[n][0] for n in some}
        boxes = _bounding_boxes(pos, group)
        assert len(boxes) == 4
        for a, b in itertools.combinations(boxes.values(), 2):
            assert a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]
        # Leaving a node out of the dict is the same as giving it None
        partial = {n: v for n, v in some.items() if v is not None}
        assert g.layout_group_in_a_box(partial, seed=1, return_dict=True) == pos

    def test_same_layout_for_a_seed(self):
        g = self._communities()
        first = g.layout_group_in_a_box("community", seed=4, return_dict=True)
        assert g.layout_group_in_a_box("community", seed=4, return_dict=True) == first

    @pytest.mark.parametrize("aspect", [0, -1, math.nan, math.inf, True, "wide"])
    def test_bad_aspect(self, aspect):
        with pytest.raises(ValueError, match="aspect must be a positive number"):
            self._communities().layout_group_in_a_box("community", aspect=aspect)

    def test_group_by_is_needed(self):
        with pytest.raises(TypeError, match="group_by= must be"):
            self._communities().layout_group_in_a_box(None)


class TestEmbeddingLayout:
    @staticmethod
    def _vectors(n, seed=3):
        rng = random.Random(seed)
        return {
            i: [rng.gauss(0, 3), rng.gauss(0, 1), rng.gauss(0, 0.2), rng.gauss(5, 2)]
            for i in range(1, n + 1)
        }

    @staticmethod
    def _components(rows, dim):
        """Principal component scores, each axis turned so its largest entry is positive"""
        X = np.array(rows, float)
        X = X - X.mean(0)
        _, V = np.linalg.eigh(X.T @ X)
        V = V[:, ::-1][:, :dim]
        for j in range(dim):
            if V[np.argmax(abs(V[:, j])), j] < 0:
                V[:, j] *= -1
        return X @ V

    def test_principal_components(self):
        g = ec.Graph().add_path_graph(40)
        vectors = self._vectors(40)
        for dim in (2, 3):
            ours = g.layout_embedding(vectors, dim=dim, scale=None, return_dict=True)
            theirs = self._components([vectors[i] for i in range(1, 41)], dim)
            assert np.abs(np.array([ours[i] for i in range(1, 41)]) - theirs).max() < 1e-9

    def test_standardize(self):
        g = ec.Graph().add_path_graph(40)
        vectors = self._vectors(40)
        X = np.array([vectors[i] for i in range(1, 41)])
        z = (X - X.mean(0)) / X.std(0)
        ours = g.layout_embedding(vectors, standardize=True, scale=None, return_dict=True)
        theirs = self._components(z, 2)
        assert np.abs(np.array([ours[i] for i in range(1, 41)]) - theirs).max() < 1e-9
        # A column that doesn't change is left out rather than divided by zero
        flat = {i: v + [7.0] for i, v in vectors.items()}
        same = g.layout_embedding(flat, standardize=True, scale=None, return_dict=True)
        assert max_diff(same, ours) < 1e-9

    def test_positions_are_taken_as_they_are(self):
        g = ec.Graph().add_path_graph(5)
        points = {i: [i * 2.0, (i % 2) * 10.0] for i in range(1, 6)}
        raw = g.layout_embedding(points, scale=None, return_dict=True)
        assert raw == {i: tuple(p) for i, p in points.items()}
        assert g.layout_embedding(points, return_dict=True) == g.rescale_layout(
            pos=points, return_dict=True
        )
        # With standardize=True, each number is scaled to the same spread first
        scaled = g.layout_embedding(points, standardize=True, scale=None, return_dict=True)
        X = np.array([points[i] for i in range(1, 6)])
        z = (X - X.mean(0)) / X.std(0)
        assert np.abs(np.array([scaled[i] for i in range(1, 6)]) - z).max() < 1e-12

    def test_three_dimensions(self):
        g = ec.Graph().add_path_graph(10)
        vectors = self._vectors(10)
        g.layout_embedding(vectors, dim=3, center=(1, 2, 3))
        pos = g.get_node_attrs("pos")
        assert all(len(p) == 3 for p in pos.values())
        assert np.array(list(pos.values())).mean(0) == pytest.approx([1, 2, 3])
        g.set_node_attrs("vector", vectors).layout_embedding("vector", dim=3)
        assert g.steps[-1].code == "G.layout_embedding(embedding='vector', dim=3, attr_name='pos')"
        flat = g.layout_embedding(vectors, dim=3, center=(1, 2), return_dict=True)
        assert np.array(list(flat.values())).mean(0) == pytest.approx([1, 2, 0])

    def test_attribute_names(self):
        g = ec.karate_club().degree_centrality().pagerank().closeness_centrality()
        names = ["degree_centrality", "pagerank", "closeness_centrality"]
        columns = [g.get_node_attrs(name) for name in names]
        vectors = {n: [c[n] for c in columns] for n in g.get_node_ids(limit=None)}
        from_dict = g.layout_embedding(vectors, standardize=True, return_dict=True)
        assert g.layout_embedding(names, standardize=True, return_dict=True) == from_dict
        g.set_node_attrs("vector", vectors)
        assert g.layout_embedding("vector", standardize=True, return_dict=True) == from_dict

    def test_same_layout_beyond_one_block(self):
        g = ec.Graph().add_path_graph(2500)
        vectors = self._vectors(2500, seed=5)
        first = g.layout_embedding(vectors, return_dict=True)
        assert g.layout_embedding(vectors, return_dict=True) == first
        theirs = self._components([vectors[i] for i in range(1, 2501)], 2)
        raw = g.layout_embedding(vectors, scale=None, return_dict=True)
        assert np.abs(np.array([raw[i] for i in range(1, 2501)]) - theirs).max() < 1e-9

    @pytest.mark.parametrize(
        "embedding, kwargs, error, match",
        [
            (None, {}, TypeError, "embedding= must be"),
            ([], {}, TypeError, "must hold node attribute names"),
            (["a", 1], {}, TypeError, "must hold node attribute names"),
            (["nothing"], {}, ValueError, "which no node has"),
            ({1: [0, 1]}, {}, ValueError, "2 node"),
            ({1: [0, 1], 2: [0, 1], 3: "ab"}, {}, ValueError, "list of numbers"),
            ({1: [0, 1], 2: [0, 1], 3: 5}, {}, ValueError, "list of numbers"),
            ({1: [0, 1], 2: [0, 1], 3: [0, math.nan]}, {}, ValueError, "finite numbers"),
            ({1: [0, 1], 2: [0, 1], 3: [0, True]}, {}, ValueError, "finite numbers"),
            ({1: [0, 1], 2: [0, 1], 3: [0, 1, 2]}, {}, ValueError, "has 3 numbers"),
            ({1: [0], 2: [1], 3: [2]}, {}, ValueError, "fewer than dim=2"),
            ({1: [0, 1], 2: [0, 1], 3: [0, 1]}, dict(dim=3), ValueError, "fewer than dim=3"),
            ({1: [0, 1], 2: [0, 1], 3: [0, 1]}, dict(dim=4), ValueError, "dim must be 2 or 3"),
            ({1: [0, 1], 2: [0, 1], 3: [0, 1]}, dict(dim=True), ValueError, "dim must be 2 or 3"),
        ],
    )
    def test_validation(self, embedding, kwargs, error, match):
        with pytest.raises(error, match=match):
            ec.Graph().add_path_graph(3).layout_embedding(embedding, **kwargs)


# =============================================================================
# Plotting stored positions
# =============================================================================


class TestStoredLayoutPlotting:
    def test_plot_uses_stored_positions(self):
        g = ec.Graph().add_path_graph(3).layout_circular()
        svg = g.plot(layout="pos").svg
        assert svg.startswith("<svg")

    def test_plot_with_custom_attribute(self):
        g = ec.Graph().add_path_graph(3)
        g.layout_bfs(1, attr_name="tree")
        assert g.plot(layout="tree").svg.startswith("<svg")

    def test_y_axis_points_up(self):
        from edgecase.svg_renderer import _stored_layout

        g = ec.Graph().add_node(label="low").add_node(label="high")
        g._graph.set_node_attr(1, "pos", [0.0, 0.0])
        g._graph.set_node_attr(2, "pos", [0.0, 1.0])
        pos, _ = _stored_layout(g, [1, 2], "pos", 600.0, 400.0)
        assert pos["2"][1] < pos["1"][1]  # SVG y grows downward

    def test_unknown_layout_message(self):
        with pytest.raises(ValueError, match="name of a node attribute"):
            ec.Graph().add_path_graph(3).plot(layout="nope")

    def test_partially_stored_positions(self):
        g = ec.Graph().add_path_graph(3)
        g._graph.set_node_attr(1, "pos", [0.0, 0.0])
        with pytest.raises(ValueError, match="2 of 3 nodes"):
            g.plot(layout="pos")

    def test_invalid_stored_values(self):
        g = ec.Graph().add_path_graph(2)
        g._graph.set_node_attr(1, "pos", [0.0, 0.0])
        g._graph.set_node_attr(2, "pos", "far away")
        with pytest.raises(ValueError):
            g.plot(layout="pos")

    def test_coincident_nodes_pushed_apart_gently(self):
        # A pair at the same point used to be pushed 100 times too far, off the canvas
        from edgecase.svg_renderer import _remove_overlaps

        pos = {"1": (300.0, 200.0), "2": (300.0, 200.0), "3": (500.0, 300.0)}
        radii = {nid: 16.0 for nid in pos}
        moved = _remove_overlaps(pos, radii, padding=2.0, seed=1)
        a, b = moved["1"], moved["2"]
        assert math.dist(a, b) >= 34.0 - 1e-6
        assert all(math.dist(p, (300.0, 200.0)) < 40.0 for p in (a, b))

    def test_crowded_nodes_pushed_apart(self):
        from edgecase.svg_renderer import _remove_overlaps

        rng = random.Random(3)
        pos = {str(i): (rng.uniform(0, 100), rng.uniform(0, 100)) for i in range(150)}
        # Some at the same point, which a seeded random push separates
        pos.update({"150": pos["0"], "151": pos["0"]})
        radii = {nid: 5.0 for nid in pos}
        moved = _remove_overlaps(pos, radii, padding=2.0, seed=1)
        # No circles overlap, though the padding between some can be a little short
        pairs = itertools.combinations(moved.values(), 2)
        assert min(math.dist(p, q) for p, q in pairs) >= 10.0
        assert moved == _remove_overlaps(pos, radii, padding=2.0, seed=1)

    def test_traversal_plot_with_stored_positions(self):
        g = ec.Graph().add_grid_graph([3, 3]).layout_spectral()
        order = g.bfs(1, return_list=True)
        result = g.plot_traversal(visit_order=order, source=1, layout="pos")
        assert "<svg" in result.svg


class TestComponentPacking:
    """The default plot layout lays out each component alone and packs them."""

    @staticmethod
    def _boxes(positions, components):
        boxes = []
        for comp in components:
            xs = [positions[str(n)][0] for n in comp]
            ys = [positions[str(n)][1] for n in comp]
            boxes.append((min(xs), min(ys), max(xs), max(ys)))
        return boxes

    def test_components_do_not_overlap(self):
        from edgecase.svg_renderer import _force_directed_layout

        edges = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 6), (6, 3), (7, 8)]
        ids = [str(i) for i in range(10)]
        pos = _force_directed_layout(
            ids, [(str(s), str(t)) for s, t in edges], 600.0, 400.0, seed=1
        )
        assert set(pos) == set(ids)
        comps = [[0, 1, 2], [3, 4, 5, 6], [7, 8], [9]]
        boxes = self._boxes(pos, comps)
        for i, a in enumerate(boxes):
            for b in boxes[i + 1 :]:
                apart = a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]
                assert apart

    def test_pieces_fill_the_frame(self):
        # Two equal pieces laid out together were pushed into opposite corners and drawn
        # small; packed, each spans a good part of the frame
        from edgecase.svg_renderer import _force_directed_layout

        ring = [(i, (i + 1) % 8) for i in range(8)]
        edges = ring + [(s + 8, t + 8) for s, t in ring]
        ids = [str(i) for i in range(16)]
        pos = _force_directed_layout(
            ids, [(str(s), str(t)) for s, t in edges], 600.0, 400.0, seed=3
        )
        for x0, y0, x1, y1 in self._boxes(pos, [range(8), range(8, 16)]):
            assert max(x1 - x0, y1 - y0) > 150

    def test_reproducible_with_seed(self):
        from edgecase.svg_renderer import _force_directed_layout

        ids = [str(i) for i in range(6)]
        edges = [("0", "1"), ("1", "2"), ("3", "4")]
        a = _force_directed_layout(ids, edges, 600.0, 400.0, seed=5)
        b = _force_directed_layout(ids, edges, 600.0, 400.0, seed=5)
        assert a == b

    @staticmethod
    def _shelve_by_trying_every_width(widths, heights, gap, width, height, sum):
        # The search as it was written in Python: every row width that ends a row after some
        # piece, each shelved in full (with `sum` adding as the Python running it does)
        def shelve(row_width):
            rows = [[]]
            used = 0.0
            for k, w in enumerate(widths):
                if rows[-1] and used + gap + w > row_width:
                    rows.append([])
                    used = 0.0
                used += (gap if rows[-1] else 0.0) + w
                rows[-1].append(k)
            return rows

        best_rows, best_scale = None, -1.0
        for row_width in sorted({sum(widths[: k + 1]) + gap * k for k in range(len(widths))}):
            rows = shelve(row_width)
            total_w = max(sum(widths[k] for k in row) + gap * (len(row) - 1) for row in rows)
            total_h = sum(max(heights[k] for k in row) for row in rows) + gap * (len(rows) - 1)
            scale = min(width / max(total_w, 1e-9), height / max(total_h, 1e-9))
            if scale > best_scale * (1 + 1e-9):
                best_rows, best_scale = rows, scale
        return [len(row) for row in best_rows]

    @pytest.mark.parametrize("compensated", [True, False])
    def test_shelving_matches_trying_every_width(self, compensated):
        # The search skips row widths that can't win, and has to keep the same one. Python's
        # `sum()` compensates from 3.12 and the search has to add as it does
        import functools
        import operator
        import sys

        from edgecase._core import shelve_pieces

        if compensated and sys.version_info < (3, 12):
            pytest.skip("Python adds with compensation from 3.12")

        def add_up(values):
            return sum(values) if compensated else functools.reduce(operator.add, values, 0.0)

        rng = random.Random(0)
        for case in range(400):
            n = rng.choice([1, 2, 3, 5, 10, 40, 150])
            sizes = sorted((rng.randint(1, 60) for _ in range(n)), reverse=True)
            widths, heights = [], []
            for s in sizes:
                if s == 1 or case % 7 == 0 and rng.random() < 0.5:
                    w = h = 0.0  # a single node
                else:
                    side = 1.2 * math.sqrt(s)
                    # Some pieces fill their square, as one turned to the frame does
                    w, h = side, side * rng.choice([1.0, rng.uniform(0.2, 1.0)])
                    if case % 2:
                        w, h = h, w
                widths.append(w)
                heights.append(h)
            frame = rng.choice([(600.0, 400.0), (400.0, 600.0), (800.0, 200.0), (500.0, 500.0)])
            got = shelve_pieces(widths, heights, 1.2, *frame, compensated=compensated)
            want = self._shelve_by_trying_every_width(widths, heights, 1.2, *frame, add_up)
            assert got == want, case

    @staticmethod
    def _rings(sizes, dim):
        # Pieces that are rings of the given sizes (1 for a node alone), numbered in turn, and a
        # layout of each as a ring
        components, edges, start = [], [], 0
        for size in sizes:
            nodes = list(range(start, start + size))
            components.append(nodes)
            if size > 1:
                edges += [(nodes[k], nodes[(k + 1) % size]) for k in range(size)]
            start += size

        def lay(nodes, piece):
            turn = [2 * math.pi * j / len(nodes) for j in range(len(nodes))]
            ring = [(math.cos(a), math.sin(a), 0.3 * (-1) ** j) for j, a in enumerate(turn)]
            return {j: p[:dim] for j, p in enumerate(ring)}

        return components, edges, lay

    @staticmethod
    def _middle(at, nodes):
        return [sum(at[i][k] for i in nodes) / len(nodes) for k in range(len(at[nodes[0]]))]

    def test_pieces_in_3d_are_packed_in_a_ball(self):
        from edgecase.svg_renderer import _pack_components

        components, edges, lay = self._rings([40, 12, 12, 6, 6, 6] + [1] * 400, 3)
        at, _ = _pack_components(components, edges, 600.0, 400.0, lay, dim=3)
        assert sorted(at) == list(range(482)) and all(len(p) == 3 for p in at.values())
        # No two nodes of different pieces are nearer than the gap
        piece = {i: k for k, comp in enumerate(components) for i in comp}
        nodes = sorted(at)
        for a in nodes:
            for b in nodes[a + 1 :]:
                if piece[a] != piece[b]:
                    assert math.dist(at[a], at[b]) >= 1.2 * (1 - 1e-9), (a, b)
        # The largest in the middle, and as deep as wide, not on a sheet
        assert max(abs(v) for v in self._middle(at, components[0])) < 1e-9
        spreads = []
        for k in range(3):
            values = [p[k] for p in at.values()]
            mean = sum(values) / len(values)
            spreads.append(sum((v - mean) ** 2 for v in values) / len(values))
        assert min(spreads) / max(spreads) > 0.7

    def test_pieces_in_3d_are_packed_by_cluster(self):
        # The single nodes of a group make a ball of their own, with room around it, a larger
        # piece sits by that of the group most of its nodes are in, and at the side of it that
        # faces the group of the rest, turned to put them on that side
        from edgecase.svg_renderer import _pack_components

        components, edges, lay = self._rings([10] + [1] * 450, 3)
        groups = [2] * 7 + [1] * 3 + [3] * 300 + [2] * 100 + [1] * 50
        at, _ = _pack_components(components, edges, 600.0, 400.0, lay, dim=3, groups=groups)
        alone = range(10, 460)
        # No two nodes of different pieces nearer than the gap, the ring turned as it is
        for a in range(460):
            for b in range(max(a + 1, 10), 460):
                assert math.dist(at[a], at[b]) >= 1.2 * (1 - 1e-9), (a, b)

        def gap_to(g, nodes):
            return min(math.dist(at[i], at[j]) for i in nodes for j in alone if groups[j] == g)

        # The groups' balls apart, by more than the gap between nodes
        for g in (1, 2, 3):
            mine = [i for i in alone if groups[i] == g]
            assert min(gap_to(h, mine) for h in (1, 2, 3) if h != g) > 4 * 1.2
        # The ring by group 2's ball (its ball a little wider than it), on the side of it that
        # faces group 1's, and with its nodes of group 1 nearer that ball than the rest of it
        assert gap_to(2, range(10)) < 2.5
        ones = self._middle(at, [i for i in alone if groups[i] == 1])
        twos = self._middle(at, [i for i in alone if groups[i] == 2])
        assert math.dist(self._middle(at, list(range(10))), ones) < math.dist(twos, ones) - 3
        assert gap_to(1, range(7, 10)) < gap_to(1, range(7))

    def test_pieces_in_2d_are_shelved_by_cluster(self):
        # Each group's pieces are shelved together, so the groups' boxes don't overlap
        from edgecase.svg_renderer import _pack_components

        components, edges, lay = self._rings([12, 10, 8, 6] + [1] * 30, 2)
        groups = [0] * 36 + [0] * 30
        groups[0:12] = [1] * 12
        groups[12:22] = [2] * 10
        groups[22:30] = [1] * 8
        groups[30:36] = [2] * 6
        for i in range(36, 66):
            groups[i] = 1 if i % 2 else 2
        at, _ = _pack_components(components, edges, 600.0, 400.0, lay, groups=groups)
        boxes = []
        for g in (1, 2):
            xs = [at[i][0] for i in at if groups[i] == g]
            ys = [at[i][1] for i in at if groups[i] == g]
            boxes.append((min(xs), min(ys), max(xs), max(ys)))
        a, b = boxes
        assert a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1]
        # Without groups, the packing is as it was
        plain, _ = _pack_components(components, edges, 600.0, 400.0, lay)
        assert plain != at

    def test_ball_packer_rejects_bad_sizes(self):
        from edgecase._core import BallPacker

        packer = BallPacker(0.6)
        assert packer.pack([]) == []
        assert packer.pack([1.0]) == [(0.0, 0.0, 0.0)]
        with pytest.raises(ValueError, match="not negative"):
            packer.pack([-1.0])
        with pytest.raises(ValueError, match="not negative"):
            packer.pack([math.inf])
        with pytest.raises(ValueError, match="near must be finite"):
            packer.pack([1.0], (math.nan, 0.0, 0.0))
        with pytest.raises(ValueError, match="least must be"):
            BallPacker(0.0)

    def test_shelving_rejects_bad_sizes(self):
        from edgecase._core import shelve_pieces

        assert shelve_pieces([], [], 1.2, 600.0, 400.0, compensated=True) == []
        with pytest.raises(ValueError, match="same length"):
            shelve_pieces([1.0], [], 1.2, 600.0, 400.0, compensated=True)
        with pytest.raises(ValueError, match="not negative"):
            shelve_pieces([-1.0], [1.0], 1.2, 600.0, 400.0, compensated=True)
        with pytest.raises(ValueError, match="finite"):
            shelve_pieces([math.nan], [1.0], 1.2, 600.0, 400.0, compensated=True)


class TestPlotForces:
    """`plot(forces=)`: the forces of the default layout."""

    @staticmethod
    def _laid(g, **kw):
        from edgecase.svg_renderer import build_scene

        keep = {}
        build_scene(g, keep=keep, show_labels=False, **kw)
        return keep

    @pytest.mark.parametrize(
        ("forces", "error", "match"),
        [
            ([("gravity", 1)], TypeError, "is a dict of forces"),
            ({"spring": 1}, ValueError, "Unknown force 'spring'"),
            ({"gravity": -1}, ValueError, "non-negative number"),
            ({"repulsion": True}, ValueError, "non-negative number"),
            ({"friction": float("nan")}, ValueError, "non-negative number"),
            ({"link_distance": 0}, ValueError, "above 0"),
            ({"friction": 1.5}, ValueError, "from 0 to 1"),
            ({"cluster_by": 3}, TypeError, "name of a node attribute"),
            ({"cluster_by": "nope"}, ValueError, "which no node has"),
            ({"pieces": "packed"}, ValueError, "'apart' or 'together'"),
            ({"pieces": True}, ValueError, "'apart' or 'together'"),
        ],
    )
    def test_the_forces_are_checked(self, forces, error, match):
        with pytest.raises(error, match=match):
            ec.karate_club().plot(forces=forces)

    def test_those_left_out_are_plots(self):
        from edgecase.svg_renderer import PLOT_FORCES, _check_forces

        assert _check_forces(None) == PLOT_FORCES and PLOT_FORCES["gravity"] == 0.05
        assert _check_forces({"gravity": 1}) == {**PLOT_FORCES, "gravity": 1.0}
        # With the pieces together, the gravity is layout_force()'s, unless given
        together = {**PLOT_FORCES, "pieces": "together"}
        assert _check_forces({"pieces": "together"}) == {**together, "gravity": 0.25}
        assert _check_forces({"pieces": "together", "gravity": 0.1}) == {**together, "gravity": 0.1}

    @staticmethod
    def _in_pieces():
        # Thirty pieces of a path of four, the even ones in group "a" and the odd in "b"
        g = ec.Graph()
        grp = {}
        for k in range(30):
            ids = [f"p{k}n{i}" for i in range(4)]
            for s, t in zip(ids, ids[1:]):
                g.add_edge(s, t, auto_create_nodes=True)
            grp.update({nid: "ab"[k % 2] for nid in ids})
        g.set_node_attrs("grp", grp)
        return g

    @pytest.mark.parametrize("dim", [2, 3])
    def test_the_pieces_together_are_one_simulation(self, monkeypatch, dim):
        from edgecase import svg_renderer

        runs = []
        lay = svg_renderer._force_layout_raw
        monkeypatch.setattr(
            svg_renderer,
            "_force_layout_raw",
            lambda n, *a, **kw: runs.append(n) or lay(n, *a, **kw),
        )
        g = self._in_pieces()
        apart = self._laid(g, seed=1, dim=dim)["positions"]
        assert runs == [4] * 30
        runs.clear()
        forces = {"pieces": "together", "cluster_by": "grp"}
        together = self._laid(g, seed=1, dim=dim, forces=forces)["positions"]
        assert runs == [120] and together != apart and all(len(p) == dim for p in together.values())
        # The cluster force pulls each group together across the pieces
        grp = g.get_node_attrs("grp")

        def middle(value):
            ps = [p for nid, p in together.items() if grp[nid] == value]
            return [sum(c) / len(ps) for c in zip(*ps)]

        spread = max(math.dist(p, middle(grp[nid])) for nid, p in together.items())
        assert math.dist(middle("a"), middle("b")) > 0.5 * spread

    def test_one_piece_is_laid_out_as_apart(self):
        g = ec.karate_club()
        a = self._laid(g, seed=1)
        assert a == self._laid(g, seed=1, forces={"pieces": "together", "gravity": 0.05})
        assert a["positions"] != self._laid(g, seed=1, forces={"pieces": "together"})["positions"]

    def test_the_forces_change_the_layout(self):
        g = ec.karate_club()
        a = self._laid(g, seed=1)
        assert a == self._laid(g, seed=1, forces={"gravity": 0.05})
        assert a["positions"] != self._laid(g, seed=1, forces={"gravity": 0.5})["positions"]
        # The unit of the layout, for the viewer: about an edge
        assert 5 < a["unit"] < 20
        assert self._laid(g, layout="circular")["unit"] is None

    def test_cluster_by_pulls_the_groups_together(self):
        g = ec.karate_club()
        faction = g.get_node_attrs("faction")

        def ratio(forces):
            pos = self._laid(g, seed=1, forces=forces)["positions"]
            pairs = [(a, b) for a in pos for b in pos if a < b]
            within = [math.dist(pos[a], pos[b]) for a, b in pairs if faction[a] == faction[b]]
            between = [math.dist(pos[a], pos[b]) for a, b in pairs if faction[a] != faction[b]]
            return (sum(within) / len(within)) / (sum(between) / len(between))

        assert ratio({"cluster_by": "faction", "cluster_strength": 1}) < 0.7 * ratio({})

    def test_collision_keeps_the_nodes_apart_by_their_radii(self):
        from edgecase.svg_renderer import PLOT_FORCES, _force_directed_layout

        g = ec.les_miserables()
        ids = [str(i) for i in g.get_node_ids(limit=None)]
        edges = [(str(s), str(t)) for _, s, t in g.get_edges_as_tuples()]

        def overlap(collision):
            forces = {**PLOT_FORCES, "collision": collision}
            pos = _force_directed_layout(
                ids, edges, 700.0, 500.0, seed=1, forces=forces, radii=[9.0] * len(ids)
            )
            pairs = itertools.combinations(ids, 2)
            return sum(max(0.0, 18 - math.dist(pos[a], pos[b])) for a, b in pairs)

        assert overlap(1.0) < 0.5 * overlap(0.0)

    def test_the_viewer_starts_with_them(self):
        from edgecase.svg_renderer import PLOT_FORCES

        g = ec.karate_club()
        html = g.plot(backend="viewer", seed=1, forces={"gravity": 0.1})._repr_html_()
        options = json.loads(re.search(r'class="ec-options">(.*?)</script>', html).group(1))
        forces = options["forces"]
        assert forces["start"] == {**PLOT_FORCES, "gravity": 0.1}
        assert forces["default"] == PLOT_FORCES and 5 < forces["unit"] < 20
        html = g.plot(backend="viewer", layout="circular")._repr_html_()
        options = json.loads(re.search(r'class="ec-options">(.*?)</script>', html).group(1))
        assert options["forces"]["start"] == PLOT_FORCES and options["forces"]["unit"] is None
        # Those left out with the pieces together, for "Copy as code" to leave out
        html = g.plot(backend="viewer", seed=1, forces={"pieces": "together"})._repr_html_()
        options = json.loads(re.search(r'class="ec-options">(.*?)</script>', html).group(1))
        forces = options["forces"]
        assert forces["start"] == {**PLOT_FORCES, "pieces": "together", "gravity": 0.25}
        assert forces["default"] == {**PLOT_FORCES, "gravity": 0.25}


class TestLayoutCache:
    """`plot()` keeps its seeded force layout, and the overlap removal after it, on the graph,
    for another plot of it, until the graph's nodes or edges change."""

    @pytest.fixture
    def calls(self, monkeypatch):
        # How many times the layout and the overlap removal run
        from edgecase import svg_renderer

        count = {"layout": 0, "spread": 0}

        def counted(name, key):
            run = getattr(svg_renderer, name)

            def wrapper(*args, **kwargs):
                count[key] += 1
                return run(*args, **kwargs)

            monkeypatch.setattr(svg_renderer, name, wrapper)

        counted("_force_directed_layout", "layout")
        counted("_remove_overlaps", "spread")
        return count

    @staticmethod
    def _laid(g, **kw):
        from edgecase.svg_renderer import build_scene

        keep = {}
        build_scene(g, keep=keep, **kw)
        return keep

    @staticmethod
    def _fresh(g):
        # The graph with nothing kept, for what a first plot of it draws
        g.__dict__.pop("_layouts_kept", None)
        return g

    def test_a_second_plot_draws_from_it(self, calls):
        g = ec.les_miserables()
        first = g.plot(seed=1).svg
        assert calls == {"layout": 1, "spread": 1}
        assert g.plot(seed=1).svg == first
        assert calls == {"layout": 1, "spread": 1}
        # The same to the bit as a plot of the same graph from scratch
        assert ec.les_miserables().plot(seed=1).svg == first
        assert calls == {"layout": 2, "spread": 2}

    def test_it_keeps_the_unit_for_the_viewer(self, calls):
        g = ec.karate_club()
        a = self._laid(g, seed=1)
        b = self._laid(g, seed=1)
        assert calls["layout"] == 1 and a == b and 5 < b["unit"] < 20

    @pytest.mark.parametrize(
        "kw",
        [
            {"color_by": "faction"},
            {"label_by": "faction"},
            {"show_labels": False},
            {"edge_width": 3.0},
            {"theme": "dark"},
            {"legend": False},
        ],
    )
    def test_other_encodings_draw_on_it(self, calls, kw):
        g = ec.karate_club()
        g.plot(seed=1)
        drawn = g.plot(seed=1, **kw).svg
        assert calls == {"layout": 1, "spread": 1}
        assert drawn == ec.karate_club().plot(seed=1, **kw).svg

    def test_a_new_node_size_keeps_the_layout_but_not_the_spread(self, calls):
        g = ec.karate_club()
        g.plot(seed=1)
        drawn = g.plot(seed=1, node_size=20).svg
        assert calls == {"layout": 1, "spread": 2}
        g.plot(seed=1, node_overlap=6)
        assert calls == {"layout": 1, "spread": 3}
        assert drawn == ec.karate_club().plot(seed=1, node_size=20).svg

    @pytest.mark.parametrize(
        "kw",
        [
            {"seed": 2},
            {"width": 500},
            {"height": 400},
            {"forces": {"gravity": 0.2}},
            {"forces": {"cluster_by": "faction"}},
            {"forces": {"collision": 1.0}},
            {"forces": {"collision": 1.0}, "node_size": 30},
        ],
    )
    def test_its_arguments_lay_it_out_again(self, calls, kw):
        g = ec.karate_club()
        g.plot(seed=1, forces={"collision": 1.0} if "node_size" in kw else None)
        drawn = g.plot(**{"seed": 1, **kw}).svg
        assert calls["layout"] == 2
        assert drawn == ec.karate_club().plot(**{"seed": 1, **kw}).svg

    @pytest.mark.parametrize(
        "change",
        [
            lambda g: g.add_node(label="new"),
            lambda g: g.add_edge(1, 20),
            lambda g: g.delete_edge(1, 2),
            lambda g: g.delete_node(34),
            lambda g: g.delete_node(34).add_node(label="again"),
        ],
    )
    def test_a_change_to_the_graph_lays_it_out_again(self, calls, change):
        g = ec.karate_club()
        before = self._laid(g, seed=1)["positions"]
        change(g)
        after = self._laid(g, seed=1)["positions"]
        assert calls["layout"] == 2 and after != before
        assert after == self._laid(self._fresh(g), seed=1)["positions"]

    def test_new_groups_lay_it_out_again(self, calls):
        g = ec.karate_club()
        forces = {"cluster_by": "faction", "cluster_strength": 1.0}
        before = self._laid(g, seed=1, forces=forces)["positions"]
        g.set_node_attrs("faction", "Officer", nodes=[1, 2, 3])
        after = self._laid(g, seed=1, forces=forces)["positions"]
        assert calls["layout"] == 2 and after != before
        assert after == self._laid(self._fresh(g), seed=1, forces=forces)["positions"]

    def test_new_labels_draw_on_it(self, calls):
        g = ec.karate_club()
        before = self._laid(g, seed=1)["positions"]
        g.relabel_nodes({1: "first"})
        svg = g.plot(seed=1, label_by="label").svg
        assert calls["layout"] == 1 and ">first</text>" in svg
        assert self._laid(g, seed=1)["positions"] == before

    def test_a_layout_without_a_seed_is_not_kept(self, calls):
        g = ec.karate_club()
        g.plot()
        g.plot()
        assert calls["layout"] == 2 and "_layouts_kept" not in g.__dict__

    def test_other_layouts_are_not_kept(self, calls):
        g = ec.karate_club()
        g.plot(layout="random", seed=1)
        g.plot(layout="circular", seed=1)
        assert "_layouts_kept" not in g.__dict__

    def test_it_keeps_the_latest(self, calls):
        from edgecase.svg_renderer import LAYOUTS_KEPT

        g = ec.karate_club()
        for seed in range(1, 6):
            g.plot(seed=seed)
        # Each plot keeps a layout and its spread
        assert len(g.__dict__["_layouts_kept"]) == LAYOUTS_KEPT
        g.plot(seed=5)
        g.plot(seed=4)
        assert calls["layout"] == 5
        g.plot(seed=1)
        assert calls["layout"] == 6

    def test_each_graph_keeps_its_own(self, calls):
        a, b = ec.karate_club(), ec.karate_club()
        a.plot(seed=1)
        b.plot(seed=1)
        assert calls["layout"] == 2 and "_layouts_kept" in b.__dict__

    def test_the_key_follows_the_nodes_and_edges(self):
        from edgecase._core import SceneBuilder
        from edgecase.svg_renderer import _SCENE_COLORS

        def key(g):
            return SceneBuilder(g._graph, _SCENE_COLORS).layout_key

        g = ec.karate_club()
        first = key(g)
        assert key(g) == first and key(ec.karate_club()) == first
        g.set_node_attrs("faction", "Officer").relabel_nodes({1: "first"})
        assert key(g) == first
        g.add_edge(1, 20)
        assert key(g) != first
        g.delete_edge(1, 20)
        assert key(g) == first
        directed = ec.Graph(directed=True)
        directed.add_node(label="a").add_node(label="b").add_edge("a", "b")
        flipped = ec.Graph(directed=True)
        flipped.add_node(label="a").add_node(label="b").add_edge("b", "a")
        assert key(directed) != key(flipped)


class TestOverlapBudget:
    """`node_overlap="auto"` pushes the nodes apart, and `edge_routing="auto"` routes the edges
    around them, only while the nodes cover at most `OVERLAP_COVER_MAX` of the plot."""

    @pytest.fixture
    def spreads(self, monkeypatch):
        # How many times the overlap removal runs
        from edgecase import svg_renderer

        count = []
        run = svg_renderer._remove_overlaps

        def counted(*args, **kwargs):
            count.append(1)
            return run(*args, **kwargs)

        monkeypatch.setattr(svg_renderer, "_remove_overlaps", counted)
        return count

    @staticmethod
    def _spread(g, **kw):
        from edgecase.svg_renderer import build_scene

        keep = {}
        build_scene(g, keep=keep, seed=1, **kw)
        return keep["spread"]

    def test_the_cover_is_the_padded_circles_share_of_the_plot(self):
        from edgecase.svg_renderer import _overlap_cover

        assert _overlap_cover([1.0, 1.0], 2.0, 10, 10) == pytest.approx(8 * math.pi / 100)
        assert _overlap_cover([3.0], 0.0, 10, 10) == pytest.approx(9 * math.pi / 100)
        assert _overlap_cover([], 2.0, 10, 10) == 0.0

    def test_a_small_graph_is_pushed_apart(self, spreads):
        g = ec.karate_club()
        assert self._spread(g) and len(spreads) == 1
        assert g.plot(seed=1).svg == ec.karate_club().plot(seed=1, node_overlap="remove").svg

    def test_a_crowded_drawing_keeps_the_layouts_positions(self, spreads):
        g = ec.karate_club()
        assert not self._spread(g, node_size=40) and not spreads
        drawn = g.plot(seed=1, node_size=40).svg
        plain = g.plot(seed=1, node_size=40, node_overlap="allow", edge_routing="straight").svg
        assert drawn == plain and not spreads

    def test_a_crowded_drawing_is_still_pushed_apart_when_asked(self, spreads):
        g = ec.karate_club()
        assert self._spread(g, node_size=40, node_overlap="remove")
        assert self._spread(g, node_size=40, node_overlap=6)
        assert len(spreads) == 2
        assert not self._spread(g, node_overlap="allow")

    def test_its_edges_are_still_routed_when_asked(self):
        g = ec.karate_club()
        opts = {"seed": 1, "node_size": 40, "node_overlap": "allow"}
        straight = g.plot(**opts, edge_routing="straight").svg
        assert g.plot(**opts).svg == straight
        assert g.plot(**opts, edge_routing="around").svg != straight

    def test_the_rule_is_the_cover_against_its_most(self, monkeypatch):
        from edgecase import svg_renderer

        g = ec.karate_club()
        monkeypatch.setattr(svg_renderer, "OVERLAP_COVER_MAX", 0.0)
        assert not self._spread(g)
        monkeypatch.setattr(svg_renderer, "OVERLAP_COVER_MAX", math.inf)
        assert self._spread(g, node_size=40)

    def test_a_large_sparse_graph_keeps_its_shape(self):
        # The power grid's nodes cover most of the plot, so they're left where the layout put them
        assert not self._spread(ec.power_grid(), show_labels=False)

    def test_positions_given_and_the_circle_are_kept(self, spreads):
        g = ec.karate_club()
        assert not self._spread(g, layout="circular")
        pos = {i: (float(i), float(i % 5)) for i in g.get_node_ids(limit=None)}
        assert not self._spread(g, view={"positions": pos})
        assert not spreads

    def test_an_unknown_string_raises(self):
        with pytest.raises(ValueError, match="Unknown node_overlap 'none'"):
            ec.karate_club().plot(node_overlap="none")


def _crossings(g, pos):
    # Count pairs of edges with no shared end whose straight segments cross
    edges = [(s, t) for _, s, t in g.get_edges_as_tuples()]

    def turn(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])

    count = 0
    for i, (a, b) in enumerate(edges):
        for c, d in edges[i + 1 :]:
            if len({a, b, c, d}) < 4:
                continue
            A, B, C, D = pos[a], pos[b], pos[c], pos[d]
            if turn(A, B, C) * turn(A, B, D) < 0 and turn(C, D, A) * turn(C, D, B) < 0:
                count += 1
    return count


class TestDocstringScenarios:
    # Values quoted in the layout method docstrings

    def test_exams_by_slot(self):
        exams = ec.exams()
        slots = exams.greedy_color(strategy="dsatur")
        by_slot = sorted(exams.get_node_ids(), key=slots.get)
        assert [slots[n] for n in by_slot] == [0] * 3 + [1] * 7 + [2] * 3 + [3]
        # No two exams in a slot conflict, so no edge joins two nodes of one arc
        for _, s, t in exams.get_edges_as_tuples():
            assert slots[s] != slots[t]

    def test_karate_shells(self):
        core = ec.karate_club().coreness(return_dict=True)
        counts = {k: list(core.values()).count(k) for k in set(core.values())}
        assert counts == {1: 1, 2: 11, 3: 12, 4: 10}
        karate = ec.karate_club()
        assert [karate.get_label_from_id(n) for n, k in core.items() if k == 1] == ["11"]
        assert core[karate.get_id_from_label("0")] == 4
        assert core[karate.get_id_from_label("33")] == 4

    def test_davis_e8(self):
        davis = ec.davis_southern_women()
        assert len(davis.get_neighbors("E8")) == 14

    def test_courses_by_level_and_term(self):
        courses = ec.courses()
        assert len(courses.topological_generations()) == 6
        level = courses.get_node_attrs("level")
        name = courses.get_label_from_id
        within = [
            (name(s), name(t)) for _, s, t in courses.get_edges_as_tuples() if level[s] == level[t]
        ]
        assert len(within) == 3
        assert ("CS101", "CS102") in within

    def test_org_chart_from_the_intern(self):
        with pytest.raises(ValueError):
            ec.org_chart().layout_bfs(source="Noor")
        ties = ec.org_chart().to_undirected()
        pos = ties.layout_bfs(source="Noor", return_dict=True)
        columns = sorted({round(x, 9) for x, _ in pos.values()})
        assert len(columns) == 10
        far = [ties.get_label_from_id(n) for n, (x, _) in pos.items() if round(x, 9) == columns[-1]]
        assert far == ["Ada"]

    def test_spectral_splits_planted_groups(self):
        graph = ec.Graph().add_planted_partition_graph(2, 15, 0.4, 0.03, seed=1)
        pos = graph.layout_spectral(return_dict=True)
        group = graph.get_node_attrs("community")
        left = {group[n] for n, (x, y) in pos.items() if x < 0}
        right = {group[n] for n, (x, y) in pos.items() if x > 0}
        assert (left, right) == ({1}, {0})

    def test_icosahedron_flattened(self):
        icosa = ec.Graph().add_named_graph("icosahedral")
        assert (icosa.count_nodes(), icosa.count_edges()) == (12, 30)
        assert len(icosa.planar_faces()) == 20
        assert _crossings(icosa, icosa.layout_planar(return_dict=True)) == 0
        assert _crossings(icosa, icosa.layout_spring(seed=1, return_dict=True)) > 0

    def test_grid_unfolded(self):
        grid = ec.Graph().add_grid_graph([8, 8])
        assert _crossings(grid, grid.layout_kamada_kawai(return_dict=True)) == 0
        assert _crossings(grid, grid.layout_spring(seed=1, return_dict=True)) > 0

    def test_fixed_node_stays(self):
        graph = ec.Graph().add_lollipop_graph(6, 4)
        graph.layout_circular(attr_name="start")
        pos = graph.layout_spring(initial="start", fixed=[1], seed=2, return_dict=True)
        start = graph.get_node_attrs("start")
        assert (pos[1] == tuple(start[1]), pos[2] == tuple(start[2])) == (True, False)

    def test_floors_side_by_side(self):
        offices = ec.offices()
        pos = offices.get_node_attrs("pos")
        floor = offices.get_node_attrs("floor")

        def floor_plan(level, center):
            rooms = {n: p for n, p in pos.items() if floor[n] == level}
            return offices.rescale_layout(pos=rooms, center=center, return_dict=True)

        side = floor_plan(1, (-1.25, 0)) | floor_plan(2, (1.25, 0))
        assert all((x < 0) == (floor[n] == 1) for n, (x, _) in side.items())
        stairs = [side[offices.get_id_from_label(s)] for s in ("Stairs 1", "Stairs 2")]
        assert stairs[0][0] == max(x for n, (x, _) in side.items() if floor[n] == 1)
        assert stairs[1][0] == max(x for n, (x, _) in side.items() if floor[n] == 2)
