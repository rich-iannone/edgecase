"""Analysis over a sequence of windows: node metrics, turnover, communities, and the windows'
graphs as a dict or as the layers of a multiplex graph."""

import datetime as dt
import itertools
import warnings

import edgecase as ec
import polars as pl
import pytest
from edgecase.errors import NodeNotFoundError
from edgecase.temporal import CommunityEvolution

STAGES = ["embryo", "larva", "pupa", "adult"]


def graph(frm, to, directed=True, **columns):
    edges = pl.DataFrame({"source": frm, "target": to, **columns})
    return ec.Graph(edges_df=edges, directed=directed)


def messages():
    """A triangle of A, B and C in the first ten days, then A and B with D in the next ten."""
    return graph(
        ["A", "B", "C", "A", "B", "A"], ["B", "C", "A", "D", "D", "B"], t=[1, 2, 3, 12, 14, 15]
    ).set_time("t")


def stages():
    return graph(
        ["P1", "P1", "P2", "P3"],
        ["P2", "P3", "P3", "P4"],
        directed=False,
        first=["embryo", "larva", "larva", "pupa"],
        last=["larva", "adult", "pupa", "adult"],
    ).set_time("first", end="last", order=STAGES)


def days(*groups, directed=False):
    """A graph with the edges of each group of pairs on its own day, from day 1."""
    rows = [(s, t, day) for day, pairs in enumerate(groups, 1) for s, t in pairs]
    edges = pl.DataFrame(rows, schema=["source", "target", "t"], orient="row")
    return ec.Graph(edges_df=edges, directed=directed).set_time("t")


TRIANGLES = [("A", "B"), ("B", "C"), ("C", "A"), ("D", "E"), ("E", "F"), ("F", "D")]
EVERYONE = list(itertools.combinations("ABCDEF", 2))


class TestNodeMetrics:
    def test_a_row_per_window_and_node(self):
        frame = messages().time.windows(every=10).node_metrics("degree_centrality")
        assert frame.columns == ["start", "end", "id", "label", "degree_centrality"]
        assert frame.schema["id"] == pl.Int64
        assert frame.select("start", "label").rows() == [
            (0, "A"), (0, "B"), (0, "C"), (10, "A"), (10, "B"), (10, "D")
        ]  # fmt: skip
        assert frame["degree_centrality"].to_list() == [1.0] * 6

    def test_each_window_computes_its_own(self):
        g = messages()
        frame = g.time.windows(every=10).node_metrics("pagerank")
        for start, sub in ((0, g.time.window(0, 10)), (10, g.time.window(10, 20))):
            ranks = sub.pagerank(return_dict=True)
            got = frame.filter(pl.col("start") == start)
            assert dict(zip(got["id"], got["pagerank"])) == pytest.approx(ranks)

    def test_functions_by_label_or_id(self):
        w = messages().time.windows(every=10)
        by_label = w.node_metrics(lambda sub: {"A": 1, "B": 2}, name="score")
        assert by_label.select("start", "label", "score").rows() == [
            (0, "A", 1), (0, "B", 2), (10, "A", 1), (10, "B", 2)
        ]  # fmt: skip

        def degree(sub):
            return {n: sub.get_degree(n) for n in sub.get_node_ids(limit=None)}

        frame = w.node_metrics(degree)
        assert frame.columns[-1] == "degree"
        assert frame.filter(pl.col("label") == "D")["degree"].to_list() == [2]

    def test_nodes_keeps_some(self):
        w = messages().time.windows(every=10)
        frame = w.node_metrics("degree_centrality", nodes=["C", 4])
        assert frame.select("start", "label").rows() == [(0, "C"), (10, "D")]
        assert w.node_metrics("degree_centrality", nodes="A").height == 2
        with pytest.raises(NodeNotFoundError):
            w.node_metrics("degree_centrality", nodes=["Z"])

    def test_options_of_the_column(self):
        w = messages().time.windows(every=10)
        frame = w.node_metrics("pagerank", name="rank")
        assert frame.columns[-1] == "rank"
        with pytest.raises(ValueError, match="give a lambda a column name"):
            w.node_metrics(lambda sub: {})
        for name in ("start", "end", "id", "label"):
            with pytest.raises(ValueError, match="used twice"):
                w.node_metrics("pagerank", name=name)
        with pytest.raises(ValueError, match="errors= must be"):
            w.node_metrics("pagerank", errors="ignore")

    def test_metric_names(self):
        w = messages().time.windows(every=10)
        with pytest.raises(ValueError, match="'no_such' isn't a Graph method"):
            w.node_metrics("no_such")
        with pytest.raises(ValueError, match=r"count_edges\(\) gives no value for each node"):
            w.node_metrics("count_edges")
        with pytest.raises(TypeError, match="must be a method name or a function"):
            w.node_metrics(3)

    def test_results_must_be_dicts_of_single_values(self):
        w = messages().time.windows(every=10)
        with pytest.raises(TypeError, match="'pair' gave a tuple, not a dict"):
            w.node_metrics(lambda sub: (1, 2), name="pair")
        with pytest.raises(TypeError, match="'many' gave a list for a node"):
            w.node_metrics(lambda sub: {"A": [1, 2]}, name="many")

    def test_a_failing_window_gives_nulls(self):
        w = graph(["A", "C"], ["B", "D"], t=[1, 12]).set_time("t").time.windows(every=10)

        def broken_later(sub):
            if 3 in sub.get_node_ids(limit=None):
                raise RuntimeError("C")
            return sub.degree_centrality(return_dict=True)

        with pytest.warns(UserWarning, match=r"'broken_later' raised RuntimeError\('C'\) on 1"):
            frame = w.node_metrics(broken_later)
        assert frame.select("start", "label", "broken_later").rows() == [
            (0, "A", 1.0), (0, "B", 1.0), (10, "C", None), (10, "D", None)
        ]  # fmt: skip
        with pytest.raises(RuntimeError, match="C"):
            w.node_metrics(broken_later, errors="raise")

    def test_a_method_failing_gives_nulls_without_a_warning(self):
        w = messages().time.windows(every=10)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            frame = w.node_metrics(
                lambda sub: {"A": sub.shortest_path_length("A", "C")}, name="to_c"
            )
        assert frame.filter(pl.col("start") == 10)["to_c"].null_count() == 3

    def test_empty_windows_have_no_rows(self):
        g = graph(["A", "B"], ["B", "C"], t=[1, 25]).set_time("t")
        frame = g.time.windows(every=10).node_metrics("degree_centrality")
        assert frame["start"].unique().sort().to_list() == [0, 20]

    def test_stages(self):
        frame = stages().time.windows(every=2).node_metrics("degree_centrality")
        assert frame.columns[:2] == ["first_stage", "last_stage"]
        assert frame.schema["first_stage"] == pl.Enum(STAGES)
        assert frame.filter(pl.col("label") == "P4")["first_stage"].to_list() == ["pupa"]

    def test_dates(self):
        g = graph(["A", "B"], ["B", "C"], t=[dt.date(2024, 1, 2), dt.date(2024, 2, 9)])
        frame = g.set_time("t").time.windows(every="1mo").node_metrics("pagerank")
        assert frame.schema["start"] == pl.Date
        assert frame["start"].unique().to_list() == [dt.date(2024, 1, 1), dt.date(2024, 2, 1)]


class TestTurnover:
    COLUMNS = [
        "start", "end", "nodes", "edges", "nodes_added", "nodes_removed", "edges_added",
        "edges_removed", "jaccard",
    ]  # fmt: skip

    def test_changes_from_window_to_window(self):
        frame = messages().time.windows(every=10).turnover()
        assert frame.columns == self.COLUMNS
        assert frame.schema["nodes_added"] == pl.Int64
        assert frame.row(0) == (0, 10, 3, 3, None, None, None, None, None)
        # D in and C out; of A-D, B-D and A-B, only A-B was there before
        assert frame.row(1) == (10, 20, 3, 3, 1, 1, 2, 2, 0.2)

    def test_pairs_count_once(self):
        g = graph(["A", "A", "A", "B"], ["B", "B", "B", "A"], t=[1, 2, 11, 12]).set_time("t")
        frame = g.time.windows(every=10).turnover()
        assert frame["edges"].to_list() == [2, 2]
        # A to B is kept, and B to A, on a directed graph, is new
        assert frame.row(1)[6:] == (1, 0, 0.5)

    def test_undirected_pairs_either_way_round(self):
        g = graph(["A", "B"], ["B", "A"], directed=False, t=[1, 11]).set_time("t")
        assert g.time.windows(every=10).turnover().row(1)[4:] == (0, 0, 0, 0, 1.0)

    def test_empty_windows(self):
        g = graph(["A", "B"], ["B", "C"], t=[1, 35]).set_time("t")
        frame = g.time.windows(every=10).turnover()
        assert frame["nodes"].to_list() == [2, 0, 0, 2]
        assert frame["jaccard"].to_list() == [None, 0.0, 1.0, 0.0]
        assert frame["nodes_removed"].to_list() == [None, 2, 0, 0]

    def test_cumulative_windows_remove_nothing(self):
        frame = messages().time.windows(every=10, cumulative=True).turnover()
        assert frame["start"].to_list() == [0, 0]
        assert frame.row(1)[4:] == (1, 0, 2, 0, 0.6)

    def test_lifetimes_give_arrivals_and_departures(self):
        members = pl.DataFrame(
            {
                "id": ["A", "B", "C", "D", "E"],
                "joined": [0, 0, 0, 11, 13],
                "left": [None, None, 10, None, None],
            }
        )
        edges = messages().get_edge_df(labels=True).select("source", "target", "t")
        g = ec.Graph(nodes_df=members, edges_df=edges, directed=True)
        g.set_time("t", node_time="joined", node_end="left")
        frame = g.time.windows(every=10, nodes="active").turnover()
        assert frame.columns == [*self.COLUMNS, "arrivals", "departures"]
        assert frame.select("nodes_added", "nodes_removed", "arrivals", "departures").rows() == [
            (None, None, 3, 0), (1, 1, 2, 1)
        ]  # fmt: skip
        existing = g.time.windows(every=10).turnover()
        assert existing["nodes"].to_list() == [3, 4]
        assert existing["arrivals"].to_list() == [3, 2]

    def test_inferred_starts_arent_arrivals(self):
        nodes = pl.DataFrame(
            {"id": ["A", "B", "C"], "joined": [0, None, 5], "left": [None, None, 12]}
        )
        edges = pl.DataFrame(
            {"source": ["A", "B", "A"], "target": ["B", "C", "C"], "t": [1, 6, 11]}
        )
        g = ec.Graph(nodes_df=nodes, edges_df=edges)
        g.set_time("t", node_time="joined", node_end="left")
        frame = g.time.windows(every=5).turnover()
        assert frame["arrivals"].to_list() == [1, 1, 0]
        assert frame["departures"].to_list() == [0, 0, 1]

    def test_lifetimes_on_dates(self):
        nodes = pl.DataFrame(
            {
                "id": ["A", "B", "C"],
                "opened": [dt.date(2024, 1, 5), dt.date(2024, 1, 9), dt.date(2024, 2, 3)],
                "closed": [None, dt.date(2024, 2, 20), None],
            }
        )
        edges = pl.DataFrame(
            {
                "source": ["A", "A"],
                "target": ["B", "C"],
                "t": [dt.date(2024, 1, 10), dt.date(2024, 2, 10)],
            }
        )
        g = ec.Graph(nodes_df=nodes, edges_df=edges)
        g.set_time("t", node_time="opened", node_end="closed")
        frame = g.time.windows(every="1mo").turnover()
        assert frame["start"].to_list() == [dt.date(2024, 1, 1), dt.date(2024, 2, 1)]
        assert frame["arrivals"].to_list() == [2, 1]
        assert frame["departures"].to_list() == [0, 1]

    def test_lifetimes_over_stages(self):
        nodes = pl.DataFrame(
            {
                "id": ["P1", "P2", "P3"],
                "from": ["embryo", "larva", "embryo"],
                "to": [None, None, "larva"],
            }
        )
        edges = pl.DataFrame(
            {"source": ["P1", "P1"], "target": ["P2", "P3"], "first": ["larva", "embryo"]}
        )
        g = ec.Graph(nodes_df=nodes, edges_df=edges)
        g.set_time("first", order=STAGES, node_time="from", node_end="to")
        frame = g.time.windows(every=1).turnover()
        assert frame["first_stage"].to_list() == STAGES
        assert frame["arrivals"].to_list() == [2, 1, 0, 0]
        # P3's last stage is the larva, so it's gone from the pupa on
        assert frame["departures"].to_list() == [0, 0, 1, 0]

    def test_without_lifetimes_no_arrivals(self):
        assert "arrivals" not in messages().time.windows(every=10).turnover().columns


class TestCommunities:
    def test_merge_and_split(self):
        g = days(TRIANGLES, EVERYONE, TRIANGLES)
        evo = g.time.windows(every=1).communities("cmty_louvain")
        assert isinstance(evo, CommunityEvolution)
        assert evo.events.columns == ["start", "end", "event", "before", "after", "jaccard"]
        assert evo.events.drop("end").rows() == [
            (1, "birth", None, 0, None),
            (1, "birth", None, 1, None),
            (2, "merge", 0, 0, 0.5),
            (2, "merge", 1, 0, 0.5),
            (3, "split", 0, 0, 0.5),
            (3, "split", 0, 2, 0.5),
        ]
        assert (
            repr(evo) == "communities over 3 windows: 3 communities; 2 births, 2 merges, 2 splits"
        )
        table = evo.membership.pivot("start", index="label", values="community").sort("label")
        assert table.rows() == [
            ("A", 0, 0, 0), ("B", 0, 0, 0), ("C", 0, 0, 0),
            ("D", 1, 0, 2), ("E", 1, 0, 2), ("F", 1, 0, 2),
        ]  # fmt: skip

    @staticmethod
    def given(*divisions):
        """A community method that gives each window the next of some divisions of the nodes."""
        found = iter(divisions)
        return lambda sub: {n: i for i, group in enumerate(next(found)) for n in group}

    def test_a_merge_keeps_the_largest(self):
        w = days(EVERYONE, EVERYONE).time.windows(every=1)
        evo = w.communities(self.given(["AB", "CDEF"], ["ABCDEF"]))
        assert evo.events.filter(pl.col("start") == 2).drop("start", "end").rows() == [
            ("merge", 0, 1, pytest.approx(1 / 3)),
            ("merge", 1, 1, pytest.approx(2 / 3)),
        ]

    def test_a_split_leaves_the_id_with_the_closest(self):
        w = days(EVERYONE, EVERYONE).time.windows(every=1)
        evo = w.communities(self.given(["ABCDEF"], ["AB", "CDEF"]))
        assert evo.events.filter(pl.col("start") == 2).drop("start", "end").rows() == [
            ("split", 0, 0, pytest.approx(2 / 3)),
            ("split", 0, 1, pytest.approx(1 / 3)),
        ]
        assert evo.membership.filter(pl.col("start") == 2)["community"].to_list() == [
            1, 1, 0, 0, 0, 0
        ]  # fmt: skip

    def test_merge_and_split_at_once(self):
        w = days(EVERYONE, EVERYONE).time.windows(every=1)
        evo = w.communities(self.given(["ABC", "DEF"], ["AB", "CDEF"]), threshold=0.15)
        # A, B and C split, and C merges with D, E and F
        assert evo.events.filter(pl.col("start") == 2).drop("start", "end").rows() == [
            ("split", 0, 0, pytest.approx(2 / 3)),
            ("merge", 0, 1, pytest.approx(1 / 6)),
            ("merge", 1, 1, pytest.approx(3 / 4)),
        ]

    def test_grow_shrink_and_continue(self):
        g = days(
            [("A", "B"), ("B", "C"), ("C", "A")],
            [("A", "B"), ("B", "C"), ("C", "A"), ("A", "D"), ("B", "D")],
            [("B", "C"), ("C", "D"), ("D", "B")],
            [("B", "C"), ("C", "D"), ("D", "B")],
        )
        evo = g.time.windows(every=1).communities("cmty_louvain")
        assert evo.events["event"].to_list() == ["birth", "grow", "shrink", "continue"]
        assert evo.events["after"].to_list() == [0, 0, 0, 0]
        assert (
            repr(evo)
            == "communities over 4 windows: 1 community; 1 birth, 1 continued, 1 grew, 1 shrank"
        )
        loose = g.time.windows(every=1).communities("cmty_louvain", size_change=0.4)
        assert loose.events["event"].to_list() == ["birth", "continue", "continue", "continue"]

    def test_deaths_come_in_the_window_after(self):
        g = days(TRIANGLES, TRIANGLES[:3], [], [("X", "Y")])
        evo = g.time.windows(every=1).communities("cmty_louvain")
        assert evo.events.select("start", "event", "before", "after").rows() == [
            (1, "birth", None, 0), (1, "birth", None, 1),
            (2, "continue", 0, 0), (2, "death", 1, None),
            (3, "death", 0, None),
            (4, "birth", None, 2),
        ]  # fmt: skip
        assert evo.membership["start"].unique().sort().to_list() == [1, 2, 4]

    def test_threshold(self):
        g = days(TRIANGLES, EVERYONE)
        strict = g.time.windows(every=1).communities("cmty_louvain", threshold=0.6)
        assert strict.events["event"].to_list() == ["birth", "birth", "birth", "death", "death"]
        assert strict.events.filter(pl.col("start") == 2)["after"].to_list() == [2, None, None]
        exact = g.time.windows(every=1).communities("cmty_louvain", threshold=0.5)
        assert exact.events.filter(pl.col("start") == 2)["event"].to_list() == ["merge", "merge"]

    def test_functions_and_options(self):
        g = days(TRIANGLES, TRIANGLES)
        evo = g.time.windows(every=1).communities(
            lambda sub: {label: label < "D" for label in "ABCDEF"}
        )
        assert evo.events["event"].to_list() == ["birth", "birth", "continue", "continue"]
        leiden = g.time.windows(every=1).communities("cmty_leiden", seed=1, resolution=1.0)
        assert leiden.membership.height == 12
        # A node with no community is left out
        partial = g.time.windows(every=1).communities(lambda sub: {"A": 0, "B": None})
        assert partial.membership["label"].to_list() == ["A", "A"]

    def test_argument_checks(self):
        w = days(TRIANGLES).time.windows(every=1)
        with pytest.raises(TypeError, match="seed= can't be given with a function"):
            w.communities(lambda sub: {}, seed=1)
        with pytest.raises(TypeError, match=r"cmty_louvain\(\) has no seed="):
            w.communities("cmty_louvain", seed=1)
        with pytest.raises(TypeError, match="return_dict= is always True"):
            w.communities("cmty_louvain", return_dict=False)
        with pytest.raises(ValueError, match=r"count_edges\(\) gives no value for each node"):
            w.communities("count_edges")
        with pytest.raises(TypeError, match="must be a method name or a function"):
            w.communities(None)
        for threshold in (0, 1.5, -0.1, float("nan")):
            with pytest.raises(ValueError, match="threshold= must be more than 0"):
                w.communities("cmty_louvain", threshold=threshold)
        for size_change in (-0.1, float("inf"), float("nan")):
            with pytest.raises(ValueError, match="size_change= must be 0 or more"):
                w.communities("cmty_louvain", size_change=size_change)
        with pytest.raises(TypeError, match="threshold= must be a number"):
            w.communities("cmty_louvain", threshold=True)
        with pytest.raises(TypeError, match="gave a list, not a dict"):
            w.communities(lambda sub: [1, 2])

    def test_stages(self):
        evo = stages().time.windows(every=2).communities("cmty_louvain")
        assert evo.events.columns[:2] == ["first_stage", "last_stage"]
        assert evo.membership.schema["first_stage"] == pl.Enum(STAGES)
        assert evo.events["first_stage"].to_list()[0] == "embryo"

    def test_no_windows(self):
        w = days(TRIANGLES).time.windows(every=1, start=3, end=3)
        evo = w.communities("cmty_louvain")
        assert evo.events.height == 0
        assert evo.membership.columns == ["start", "end", "id", "label", "community"]
        assert repr(evo) == "communities over 0 windows: 0 communities"


class TestGraphs:
    def test_keyed_by_start(self):
        graphs = messages().time.windows(every=10).graphs()
        assert list(graphs) == [0, 10]
        assert graphs[10].count_edges() == 3
        assert isinstance(graphs[0], ec.Graph)

    def test_cumulative_windows_by_end(self):
        graphs = messages().time.windows(every=10, cumulative=True).graphs()
        assert list(graphs) == [10, 20]
        assert graphs[20].count_edges() == 6

    def test_stages(self):
        assert list(stages().time.windows(every=2).graphs()) == ["embryo", "pupa"]
        cumulative = stages().time.windows(every=2, cumulative=True).graphs()
        assert list(cumulative) == ["larva", "adult"]

    def test_datetimes(self):
        times = [dt.datetime(2024, 1, 15), dt.datetime(2024, 2, 3)]
        g = graph(["A", "B"], ["B", "C"], t=times).set_time("t")
        assert list(g.time.windows(every="1mo").graphs()) == [
            dt.datetime(2024, 1, 1),
            dt.datetime(2024, 2, 1),
        ]

    def test_nodes_follow_the_windows(self):
        g = messages()
        assert g.time.windows(every=10).graphs()[0].count_nodes() == 3
        assert g.time.windows(every=10, nodes="all").graphs()[0].count_nodes() == 4


class TestToMultiplex:
    def test_a_layer_per_window(self):
        layers = messages().time.windows(every=10).to_multiplex()
        assert isinstance(layers, ec.MultiplexGraph)
        assert layers.layer_names == ["0", "10"]
        assert layers.node_labels() == {"A", "B", "C", "D"}
        assert layers.get_layer("0").count_edges() == 3
        assert layers.get_layer("0").count_nodes() == 4  # every node, in every layer

    def test_names(self):
        g = messages()
        assert g.time.windows(every=10, cumulative=True).to_multiplex().layer_names == ["10", "20"]
        assert stages().time.windows(every=2).to_multiplex().layer_names == ["embryo", "pupa"]
        d = graph(["A"], ["B"], t=[dt.date(2024, 3, 9)]).set_time("t")
        assert d.time.windows(every="1mo").to_multiplex().layer_names == ["2024-03-01"]

    def test_multiplex_methods(self):
        ranks = (
            messages().time.windows(every=10).to_multiplex().multiplex_pagerank(return_dict=True)
        )
        assert set(ranks) == {"A", "B", "C", "D"}
        assert ranks["A"] > ranks["C"]

    def test_no_windows(self):
        with pytest.raises(ValueError, match="no windows"):
            messages().time.windows(every=10, start=5, end=5).to_multiplex()
