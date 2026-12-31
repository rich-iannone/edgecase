"""Temporal motifs: the counts of the 36 motifs of three edges (`motif_counts()`), the instances
of a pattern (`motifs()`), and cycles in order of time (`cycles()`)."""

import datetime as dt
import itertools
import random

import edgecase as ec
import networkx as nx
import polars as pl
import pytest
from networkx.algorithms.isomorphism import TimeRespectingDiGraphMatcher

STAGES = ["embryo", "larva", "pupa", "adult"]

SECOND = ("cb", "bc", "ca", "ac", "ba", "ab")
THIRD = ("ab", "ba", "ac", "ca", "bc", "cb")

# SNAP's example temporal graph (snap-stanford/snap, examples/temporalmotifs), and the counts
# its temporalmotifsmain gives for it, row by row of the 6 x 6 grid
SNAP_EXAMPLE = [
    (8, 0, 5), (8, 0, 10), (1, 0, 15), (0, 1, 20), (8, 1, 25), (8, 1, 30), (7, 0, 35),
    (0, 1, 40), (7, 1, 45), (5, 8, 50), (5, 8, 52), (5, 8, 54), (5, 9, 56), (5, 8, 58),
    (5, 9, 60), (8, 9, 65), (9, 8, 70), (9, 5, 75), (8, 5, 80), (8, 5, 85), (9, 5, 90),
    (5, 8, 99), (5, 9, 102), (8, 9, 150), (9, 8, 201),
]  # fmt: skip
SNAP_COUNTS = {
    10: [
        [0, 0, 0, 0, 2, 2], [0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0],
        [4, 0, 3, 0, 2, 1], [0, 0, 0, 1, 1, 0], [4, 0, 9, 0, 0, 3],
    ],
    30: [
        [4, 13, 4, 9, 9, 2], [0, 10, 9, 8, 3, 6], [1, 9, 0, 12, 0, 1],
        [4, 9, 7, 9, 14, 10], [0, 3, 2, 8, 4, 1], [4, 9, 11, 11, 10, 13],
    ],
    100: [
        [11, 18, 12, 16, 15, 4], [8, 16, 17, 18, 8, 10], [14, 15, 44, 47, 8, 6],
        [16, 18, 19, 32, 28, 15], [13, 7, 16, 19, 12, 6], [11, 16, 29, 27, 21, 16],
    ],
}  # fmt: skip


def graph(frm, to, directed=True, **columns):
    edges = pl.DataFrame({"source": frm, "target": to, **columns})
    return ec.Graph(edges_df=edges, directed=directed)


def timed(triples, directed=True):
    """A graph of `(source, target, t)` edges, timed by `t`."""
    frm, to, ts = zip(*triples)
    return graph(list(frm), list(to), directed=directed, t=list(ts)).set_time("t")


def random_triples(rng, nodes, edges, span):
    """Random edges between `nodes` nodes, at whole times below `span` (so many are tied)."""
    names = [f"n{i}" for i in range(nodes)]
    return [(*rng.sample(names, 2), rng.randrange(span)) for _ in range(edges)]


def edge_list(g):
    """The timed edges as `(id, source, target, t)`, by node ID."""
    frame = g.get_edge_df().select("id", "source", "target", "t")
    return [tuple(row) for row in frame.iter_rows()]


def canon(edges):
    """The pattern of a sequence of edges, its nodes named a, b, c, ... as they appear."""
    names: dict = {}
    for s, t in edges:
        for n in (s, t):
            names.setdefault(n, "abcdefgh"[len(names)])
    return tuple(names[s] + names[t] for s, t in edges)


def brute_counts(g, delta):
    """The 6 x 6 grid, from every triple of edges in order of time."""
    edges = sorted((e for e in edge_list(g) if e[1] != e[2]), key=lambda e: e[3])
    grid = [[0] * 6 for _ in range(6)]
    for a, b, c in itertools.combinations(edges, 3):
        if a[3] < b[3] < c[3] and c[3] - a[3] <= delta:
            p = canon([a[1:3], b[1:3], c[1:3]])
            if all(ch in "abc" for ch in "".join(p)):
                grid[SECOND.index(p[1])][THIRD.index(p[2])] += 1
    return grid


def grid_of(frame):
    counts = frame["count"].to_list()
    return [counts[i * 6 : i * 6 + 6] for i in range(6)]


def brute_motifs(g, pattern, delta):
    """The instances of `pattern` as `(nodes, edge IDs)`, from every sequence of edges."""
    edges = [e for e in edge_list(g) if e[1] != e[2]]
    names = list(dict.fromkeys(n for edge in pattern for n in edge))
    found = set()
    for chosen in itertools.permutations(edges, len(pattern)):
        ts = [e[3] for e in chosen]
        if any(a >= b for a, b in zip(ts, ts[1:])) or ts[-1] - ts[0] > delta:
            continue
        ways = [[(e[1], e[2])] if g.is_directed() else [(e[1], e[2]), (e[2], e[1])] for e in chosen]
        for ends in itertools.product(*ways):
            mapping: dict = {}
            ok = True
            for (x, y), (a, b) in zip(pattern, ends):
                for name, node in ((x, a), (y, b)):
                    if mapping.setdefault(name, node) != node:
                        ok = False
            if ok and len(set(mapping.values())) == len(mapping):
                found.add((tuple(mapping[n] for n in names), tuple(e[0] for e in chosen)))
    return found


def found_motifs(frame, names):
    return {
        (tuple(row[: len(names)]), tuple(row[len(names)]))
        for row in frame.select(*names, "edges").iter_rows()
    }


def brute_cycles(g, delta, max_length=None):
    """The cycles as `(nodes, edge IDs)`, by a search with no pruning."""
    edges = [e for e in edge_list(g) if e[1] != e[2]]
    directed = g.is_directed()
    least = 2 if directed else 3
    found = set()

    def search(path, chosen, t0, last):
        for eid, s, d, t in edges:
            if t <= last or t - t0 > delta:
                continue
            for a, b in [(s, d)] if directed else [(s, d), (d, s)]:
                if a != path[-1]:
                    continue
                if b == path[0]:
                    if len(chosen) + 1 >= least:
                        found.add((tuple(path), tuple(chosen + [eid])))
                elif b not in path and (max_length is None or len(chosen) + 1 < max_length):
                    search(path + [b], chosen + [eid], t0, t)

    for eid, s, d, t in edges:
        for a, b in [(s, d)] if directed else [(s, d), (d, s)]:
            search([a, b], [eid], t, t)
    return found


def found_cycles(frame):
    return {(tuple(n), tuple(e)) for n, e in frame.select("nodes", "edges").iter_rows()}


def email():
    """The docstring's messages, in minutes."""
    return timed(
        [
            ("ann", "bo", 0), ("bo", "cy", 4), ("cy", "ann", 9), ("ann", "bo", 30),
            ("bo", "ann", 31), ("ann", "bo", 33), ("ann", "cy", 34), ("ann", "bo", 50),
        ]
    )  # fmt: skip


class TestMotifCounts:
    def test_the_grid(self):
        frame = email().time.motif_counts(delta=10)
        assert frame.columns == ["motif", "nodes", "pattern", "count"]
        assert frame.schema["count"] == pl.Int64
        assert frame["motif"].to_list() == [f"M{i}{j}" for i in range(1, 7) for j in range(1, 7)]
        two = {"M51", "M52", "M61", "M62"}
        assert frame.filter(pl.col("nodes") == 2)["motif"].to_list() == sorted(two)
        patterns = dict(frame.select("motif", "pattern").iter_rows())
        assert patterns["M24"] == "a→b, b→c, c→a"
        assert patterns["M11"] == "a→b, c→b, a→b"
        assert patterns["M66"] == "a→b, a→b, c→b"

    def test_the_docstring_counts(self):
        counts = email().time.motif_counts(delta=10).filter(pl.col("count") > 0)
        assert dict(counts.select("motif", "count").iter_rows()) == {
            "M24": 1, "M51": 1, "M53": 1, "M55": 1, "M63": 1,
        }  # fmt: skip

    @pytest.mark.parametrize("delta", [10, 30, 100])
    def test_snap_example(self, delta):
        g = timed([(str(s), str(d), t) for s, d, t in SNAP_EXAMPLE])
        assert grid_of(g.time.motif_counts(delta=delta)) == SNAP_COUNTS[delta]

    @pytest.mark.parametrize("seed", range(12))
    def test_match_every_triple_with_ties(self, seed):
        rng = random.Random(seed)
        triples = random_triples(rng, rng.randint(3, 7), rng.randint(5, 45), rng.randint(3, 30))
        g = timed(triples)
        delta = rng.randint(0, 20)
        assert grid_of(g.time.motif_counts(delta=delta)) == brute_counts(g, delta)

    def test_edges_at_one_time_are_not_in_order(self):
        g = timed([("a", "b", 1), ("a", "b", 1), ("a", "b", 1)])
        assert g.time.motif_counts(delta=5)["count"].sum() == 0
        g = timed([("a", "b", 1), ("a", "b", 1), ("a", "b", 2), ("a", "b", 3)])
        counts = g.time.motif_counts(delta=5)
        assert counts.filter(pl.col("motif") == "M61")["count"].item() == 2

    def test_a_burst(self):
        g = timed([("a", "b", t) for t in range(5)])
        counts = g.time.motif_counts(delta=10)
        assert counts.filter(pl.col("motif") == "M61")["count"].item() == 10
        assert counts["count"].sum() == 10

    def test_delta_includes_its_end(self):
        g = timed([("a", "b", 0), ("b", "c", 1), ("c", "a", 5)])
        m24 = pl.col("motif") == "M24"
        assert g.time.motif_counts(delta=5).filter(m24)["count"].item() == 1
        assert g.time.motif_counts(delta=4).filter(m24)["count"].item() == 0

    def test_loops_and_untimed_edges_are_left_out(self):
        g = graph(
            ["a", "a", "b", "a", "c"], ["b", "a", "c", "c", "a"], t=[1, 2, None, 4, 5]
        ).set_time("t")
        counts = g.time.motif_counts(delta=10).filter(pl.col("count") > 0)
        assert dict(counts.select("motif", "count").iter_rows()) == {"M44": 1}

    def test_spans_count_at_their_start(self):
        g = graph(["a", "b", "c"], ["b", "c", "a"], s=[1, 2, 3], e=[10, 3, 9]).set_time(
            "s", end="e"
        )
        counts = g.time.motif_counts(delta=2)
        assert counts.filter(pl.col("motif") == "M24")["count"].item() == 1

    def test_datetimes(self):
        at = dt.datetime(2024, 3, 1, 9)
        g = timed(
            [("a", "b", at), ("b", "c", at + dt.timedelta(minutes=30)),
             ("c", "a", at + dt.timedelta(minutes=50))]
        )  # fmt: skip
        m24 = pl.col("motif") == "M24"
        assert g.time.motif_counts(delta="1h").filter(m24)["count"].item() == 1
        assert g.time.motif_counts(delta="50m").filter(m24)["count"].item() == 1
        assert g.time.motif_counts(delta=dt.timedelta(minutes=49)).filter(m24)["count"].item() == 0

    def test_dates(self):
        day = dt.date(2024, 3, 1)
        g = timed([("a", "b", day), ("b", "c", day + dt.timedelta(days=1)),
                   ("c", "a", day + dt.timedelta(days=2))])  # fmt: skip
        m24 = pl.col("motif") == "M24"
        assert g.time.motif_counts(delta="2d").filter(m24)["count"].item() == 1
        # A day and a half is a whole day, of dates
        assert g.time.motif_counts(delta="36h").filter(m24)["count"].item() == 0

    def test_floats(self):
        g = timed([("a", "b", 0.5), ("b", "c", 0.75), ("c", "a", 1.0)])
        m24 = pl.col("motif") == "M24"
        assert g.time.motif_counts(delta=0.5).filter(m24)["count"].item() == 1
        assert g.time.motif_counts(delta=0.49).filter(m24)["count"].item() == 0
        assert g.time.motif_counts(delta=float("inf")).filter(m24)["count"].item() == 1

    def test_ordinal_time_counts_stages(self):
        g = graph(["a", "b", "c"], ["b", "c", "a"], stage=["embryo", "larva", "pupa"])
        g = g.set_time("stage", order=STAGES)
        m24 = pl.col("motif") == "M24"
        assert g.time.motif_counts(delta=2).filter(m24)["count"].item() == 1
        assert g.time.motif_counts(delta=1).filter(m24)["count"].item() == 0
        with pytest.raises(TypeError, match="ordinal time has an order but no durations"):
            g.time.motif_counts(delta="1d")

    def test_errors(self):
        g = email()
        with pytest.raises(ValueError, match="can't be negative"):
            g.time.motif_counts(delta=-1)
        with pytest.raises(TypeError, match="must be a number"):
            g.time.motif_counts(delta="1h")
        with pytest.raises(ValueError, match="undirected"):
            timed([("a", "b", 1)], directed=False).time.motif_counts(delta=1)
        with pytest.raises(ValueError, match="no time is set"):
            graph(["a"], ["b"]).time.motif_counts(delta=1)

    def test_no_edges(self):
        g = timed([("a", "b", 1)]).time.window(5, 9)
        assert g.time.motif_counts(delta=1)["count"].sum() == 0


class TestMotifs:
    def test_a_motif_by_name(self):
        frame = email().time.motifs("M24", delta=10, labels=True)
        assert frame.columns == ["a", "b", "c", "edges", "start", "end"]
        assert frame.select("a", "b", "c").rows() == [("ann", "bo", "cy")]
        assert frame["edges"].to_list() == [[1, 2, 3]]
        assert frame.select("start", "end").rows() == [(0, 9)]
        assert frame.schema["edges"] == pl.List(pl.Int64)

    def test_ids_by_default(self):
        g = email()
        frame = g.time.motifs([("x", "y"), ("y", "x")], delta=5)
        assert frame.columns == ["x", "y", "edges", "start", "end"]
        assert frame.schema["x"] == pl.Int64
        ann, bo = g.get_id_from_label("ann"), g.get_id_from_label("bo")
        assert frame.select("x", "y").rows() == [(ann, bo), (bo, ann)]
        assert frame["edges"].to_list() == [[4, 5], [5, 6]]

    @pytest.mark.parametrize("seed", range(8))
    def test_the_counts_are_the_instances(self, seed):
        rng = random.Random(seed)
        g = timed(random_triples(rng, 5, 30, 12))
        delta = rng.randint(1, 8)
        counts = g.time.motif_counts(delta=delta)
        for name, count in counts.select("motif", "count").iter_rows():
            assert g.time.motifs(name, delta=delta).height == count, name

    PATTERNS = [
        [("a", "b"), ("b", "c")],
        [("a", "b"), ("c", "a"), ("b", "c")],
        [("a", "b"), ("b", "c"), ("c", "d")],
        [("a", "b"), ("c", "d")],
        [("hub", 1), ("hub", 2), (2, "hub"), (1, 3)],
    ]

    @pytest.mark.parametrize("directed", [True, False])
    @pytest.mark.parametrize("pattern", PATTERNS)
    def test_match_every_sequence(self, pattern, directed):
        rng = random.Random(len(pattern) * 10 + directed)
        g = timed(random_triples(rng, 5, 11, 8), directed=directed)
        names = [str(n) for n in dict.fromkeys(n for e in pattern for n in e)]
        frame = g.time.motifs(pattern, delta=5)
        assert frame.columns == [*names, "edges", "start", "end"]
        found, expected = found_motifs(frame, names), brute_motifs(g, pattern, 5)
        assert frame.height == len(found)
        if directed:
            assert found == expected
        else:
            # A sequence of edges can map the pattern more than one way round, but it's one
            # instance
            assert found <= expected
            assert sorted(e for _, e in found) == sorted({e for _, e in expected})

    def test_undirected_edges_match_either_way(self):
        g = timed([("a", "b", 1), ("c", "b", 2), ("a", "c", 3)], directed=False)
        frame = g.time.motifs([("x", "y"), ("y", "z"), ("z", "x")], delta=5, labels=True)
        assert frame.select("x", "y", "z").rows() == [("a", "b", "c")]
        # Two edges between a pair map either way round, but they're one instance
        g = timed([("a", "b", 1), ("b", "a", 2)], directed=False)
        assert g.time.motifs([("x", "y"), ("x", "y")], delta=5).height == 1

    def test_networkx_agrees_on_paths(self):
        # NetworkX's time-respecting matcher keeps the edges at each node in order (into it
        # before out of it) and within delta of each other, which on a path is our order and,
        # with a long delta, our window; on a tree, no other edges join a path's nodes. The
        # nodes are numbered from 1, since the matcher skips the checks at a node that's falsy
        rng = random.Random(7)
        g = nx.DiGraph()
        for child in range(2, 41):
            parent = rng.randrange(1, child)
            g.add_edge(*((parent, child) if rng.random() < 0.5 else (child, parent)))
        for (u, v), t in zip(g.edges, rng.sample(range(100), g.number_of_edges())):
            g.edges[u, v]["t"] = t
        ours = timed([(str(u), str(v), t) for u, v, t in g.edges(data="t")])
        for delta, length in [(10, 2), (30, 2), (1000, 3), (1000, 4)]:
            path = nx.path_graph(length + 1, create_using=nx.DiGraph)
            matcher = TimeRespectingDiGraphMatcher(g, path, "t", delta)
            theirs = sum(1 for _ in matcher.subgraph_monomorphisms_iter())
            pattern = [(i, i + 1) for i in range(length)]
            count = ours.time.motifs(pattern, delta=delta).height
            assert count == theirs
            assert count > 0

    def test_limit(self):
        g = timed([("a", "b", t) for t in range(6)])
        frame = g.time.motifs([("x", "y"), ("x", "y")], delta=10)
        assert frame.height == 15
        limited = g.time.motifs([("x", "y"), ("x", "y")], delta=10, limit=4)
        assert limited.rows() == frame.head(4).rows()
        assert g.time.motifs([("x", "y")], delta=10, limit=0).height == 0

    def test_in_order_of_time(self):
        g = timed([("c", "d", 5), ("a", "b", 1), ("b", "d", 6), ("b", "c", 3), ("d", "a", 8)])
        frame = g.time.motifs([("x", "y"), ("y", "z")], delta=10, labels=True)
        assert frame.select("x", "y", "z", "start", "end").rows() == [
            ("a", "b", "c", 1, 3),
            ("a", "b", "d", 1, 6),
            ("b", "c", "d", 3, 5),
            ("c", "d", "a", 5, 8),
            ("b", "d", "a", 6, 8),
        ]

    def test_datetimes(self):
        at = dt.datetime(2024, 3, 1, 9)
        g = timed([("a", "b", at), ("b", "c", at + dt.timedelta(minutes=30))])
        frame = g.time.motifs([("x", "y"), ("y", "z")], delta="1h")
        assert frame.select("start", "end").rows() == [(at, at + dt.timedelta(minutes=30))]
        assert frame.schema["start"] == pl.Datetime("us")

    def test_ordinal_time(self):
        g = graph(["a", "b"], ["b", "c"], stage=["embryo", "pupa"]).set_time("stage", order=STAGES)
        frame = g.time.motifs([("x", "y"), ("y", "z")], delta=2)
        assert frame.select("start", "end").rows() == [("embryo", "pupa")]
        assert g.time.motifs([("x", "y"), ("y", "z")], delta=1).height == 0

    def test_errors(self):
        g = email()
        with pytest.raises(ValueError, match="isn't a motif's name"):
            g.time.motifs("M77", delta=1)
        with pytest.raises(ValueError, match="joins 'a' to itself"):
            g.time.motifs([("a", "a")], delta=1)
        with pytest.raises(ValueError, match="no edges"):
            g.time.motifs([], delta=1)
        with pytest.raises(ValueError, match="a column of the result"):
            g.time.motifs([("a", "edges")], delta=1)
        with pytest.raises(TypeError, match="a pair of names"):
            g.time.motifs([("a", "b", "c")], delta=1)
        with pytest.raises(TypeError, match="a pair of names"):
            g.time.motifs(["ab"], delta=1)
        with pytest.raises(ValueError, match="look the same"):
            g.time.motifs([(1, "1")], delta=1)
        with pytest.raises(ValueError, match="can't be negative"):
            g.time.motifs("M24", delta=1, limit=-1)
        with pytest.raises(TypeError, match="labels="):
            g.time.motifs("M24", delta=1, labels="yes")


def ring():
    """The docstring's transfers between accounts, on days."""
    return timed(
        [
            ("A", "B", 1), ("B", "C", 2), ("C", "A", 4), ("B", "D", 3), ("D", "E", 5),
            ("E", "B", 6), ("C", "D", 7), ("E", "A", 12),
        ]
    )  # fmt: skip


class TestCycles:
    def test_the_cycles(self):
        frame = ring().time.cycles(delta=7, labels=True)
        assert frame.columns == ["nodes", "edges", "length", "start", "end"]
        assert frame.schema["nodes"] == pl.List(pl.String)
        assert frame.schema["edges"] == pl.List(pl.Int64)
        assert frame.select("nodes", "length", "start", "end").rows() == [
            (["A", "B", "C"], 3, 1, 4),
            (["B", "D", "E"], 3, 3, 6),
        ]

    def test_ids_by_default(self):
        g = ring()
        frame = g.time.cycles(delta=7)
        assert frame.schema["nodes"] == pl.List(pl.Int64)
        assert frame["nodes"][0].to_list() == [g.get_id_from_label(n) for n in "ABC"]

    @pytest.mark.parametrize("directed", [True, False])
    @pytest.mark.parametrize("seed", range(6))
    def test_match_a_search_without_pruning(self, seed, directed):
        rng = random.Random(seed)
        g = timed(random_triples(rng, rng.randint(3, 6), rng.randint(5, 25), 15), directed)
        delta = rng.randint(2, 15)
        assert found_cycles(g.time.cycles(delta=delta)) == brute_cycles(g, delta)
        assert found_cycles(g.time.cycles(delta=delta, max_length=3)) == brute_cycles(
            g, delta, max_length=3
        )

    def test_the_triangles_are_m24(self):
        rng = random.Random(3)
        g = timed(random_triples(rng, 6, 40, 20))
        cycles = g.time.cycles(delta=8, max_length=3)
        m24 = g.time.motifs("M24", delta=8)
        assert cycles.filter(pl.col("length") == 3).height == m24.height
        back = g.time.motifs([("a", "b"), ("b", "a")], delta=8)
        assert cycles.filter(pl.col("length") == 2).height == back.height

    def test_two_edges_make_a_cycle_only_when_directed(self):
        triples = [("a", "b", 1), ("b", "a", 2)]
        assert timed(triples).time.cycles(delta=5).height == 1
        assert timed(triples, directed=False).time.cycles(delta=5).height == 0
        triangle = [("a", "b", 1), ("c", "b", 2), ("a", "c", 3)]
        frame = timed(triangle, directed=False).time.cycles(delta=5, labels=True)
        assert frame["nodes"].to_list() == [["a", "b", "c"]]

    def test_edges_at_one_time_are_not_in_order(self):
        g = timed([("a", "b", 1), ("b", "a", 1), ("b", "a", 2)])
        frame = g.time.cycles(delta=5)
        assert frame["edges"].to_list() == [[1, 3]]

    def test_max_length_and_limit(self):
        g = ring()
        assert g.time.cycles(delta=11).height == 3
        assert g.time.cycles(delta=11, max_length=2).height == 0
        assert g.time.cycles(delta=11, max_length=3).height == 2
        assert g.time.cycles(delta=11, limit=1)["length"].to_list() == [3]
        assert g.time.cycles(delta=11, limit=0).height == 0

    def test_ordinal_time(self):
        g = graph(["a", "b"], ["b", "a"], stage=["embryo", "pupa"]).set_time("stage", order=STAGES)
        frame = g.time.cycles(delta=2)
        assert frame.select("start", "end").rows() == [("embryo", "pupa")]
        assert g.time.cycles(delta=1).height == 0

    def test_errors(self):
        g = ring()
        with pytest.raises(ValueError, match="at least 2"):
            g.time.cycles(delta=1, max_length=1)
        with pytest.raises(TypeError, match="whole number"):
            g.time.cycles(delta=1, max_length=True)
        with pytest.raises(TypeError, match="limit="):
            g.time.cycles(delta=1, limit=1.5)
        with pytest.raises(ValueError, match="no time is set"):
            graph(["a"], ["b"]).time.cycles(delta=1)
