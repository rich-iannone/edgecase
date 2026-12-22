"""Tests for time on graphs: set_time(), the g.time accessor, its views, windows and journeys."""

import datetime as dt
import warnings
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import edgecase as ec
from edgecase.errors import NodeNotFoundError
from edgecase.temporal import NO_TIME, TimeAccessor, TimeWindows

D = dt.date
UTC = dt.timezone.utc


def graph(frm, to, directed=True, **columns):
    """A graph from edge columns (`from`, `to` and attributes), with labels as node names."""
    return ec.Graph(edges_df=pl.DataFrame({"from": frm, "to": to, **columns}), directed=directed)


def calls():
    """B called C before A called B, so A can't reach C in time, though A reaches D."""
    return graph(
        ["A", "B", "B", "C"],
        ["B", "C", "D", "D"],
        day=[D(2024, 1, 2), D(2024, 1, 1), D(2024, 1, 3), D(2024, 1, 4)],
    ).set_time("day")


def labels(g):
    return sorted(g.get_node_df()["label"].to_list())


def edge_ids(g):
    return sorted(g.get_edge_ids(limit=None))


class TestSetTime:
    def test_returns_the_graph_and_records_no_step(self):
        g = graph(["A"], ["B"], t=[1])
        n_steps = len(g.steps)
        assert g.set_time("t") is g
        assert len(g.steps) == n_steps
        assert isinstance(g.time, TimeAccessor)

    def test_none_clears_it(self):
        g = graph(["A"], ["B"], t=[1]).set_time("t")
        g.set_time(None)
        with pytest.raises(ValueError, match="no time is set"):
            g.time.window(0, 2)

    def test_no_time_set(self):
        g = graph(["A"], ["B"], t=[1])
        assert NO_TIME in repr(g.time)
        for call in (
            lambda: g.time.window(0, 1),
            lambda: g.time.until(1),
            lambda: g.time.at(1),
            lambda: g.time.windows(every=1),
            lambda: g.time.earliest_arrival("A"),
            lambda: g.time.path("A", "B"),
            lambda: g.time.untimed(),
        ):
            with pytest.raises(ValueError, match=r"no time is set; call set_time\(\) first"):
                call()

    def test_attribute_on_no_edge(self):
        with pytest.raises(ValueError, match="no edge has the attribute 'ts'"):
            graph(["A"], ["B"], t=[1]).set_time("ts")

    def test_untimed_edges_warn_and_are_listed(self):
        g = graph(["A", "B", "C"], ["B", "C", "A"], t=[1, None, 3])
        with pytest.warns(UserWarning, match="1 edge has no 't'"):
            g.set_time("t")
        assert g.time.untimed() == [2]
        assert edge_ids(g.time.window()) == [1, 3]

    def test_no_end_attribute_warns(self):
        g = graph(["A"], ["B"], t=[1])
        with pytest.warns(UserWarning, match="every span is open"):
            g.set_time("t", end="t_end")

    def test_mixed_kinds_name_the_edge(self):
        g = ec.Graph(directed=True)
        g.add_node("A").add_node("B")
        g.add_edge("A", "B", t=D(2024, 1, 1))
        g.add_edge("B", "A", t=dt.datetime(2024, 1, 1))
        with pytest.raises(ValueError, match="edge 2's 't' is a datetime, but the times before"):
            g.set_time("t")

    def test_naive_and_aware_datetimes_dont_mix(self):
        g = ec.Graph(directed=True)
        g.add_node("A").add_node("B")
        g.add_edge("A", "B", t=dt.datetime(2024, 1, 1))
        g.add_edge("B", "A", t=dt.datetime(2024, 1, 1, tzinfo=UTC))
        with pytest.raises(ValueError, match="naive and time-zone-aware"):
            g.set_time("t")

    @pytest.mark.parametrize("value", ["2024-01-01", True, [1]])
    def test_values_that_arent_times(self, value):
        g = ec.Graph(directed=True)
        g.add_node("A").add_node("B")
        g.add_edge("A", "B", t=value)
        with pytest.raises(TypeError, match="isn't a time"):
            g.set_time("t")

    def test_nan(self):
        g = graph(["A"], ["B"], t=[float("nan")])
        with pytest.raises(ValueError, match="NaN"):
            g.set_time("t")

    def test_end_before_start(self):
        g = graph(["A", "B"], ["B", "C"], s=[1, 5], e=[2, 4])
        with pytest.raises(ValueError, match=r"edge 2 ends \(4\) before it starts \(5\)"):
            g.set_time("s", end="e")

    def test_transit_needs_end(self):
        g = graph(["A", "B"], ["B", "C"], s=[1, 5], e=[2, None])
        with pytest.raises(ValueError, match="span='transit' needs end="):
            g.set_time("s", span="transit")
        with pytest.raises(ValueError, match="edge 2 has no 'e'; a transit span needs an end"):
            g.set_time("s", end="e", span="transit")

    def test_argument_checks(self):
        g = graph(["A"], ["B"], t=[1])
        with pytest.raises(ValueError, match="span= must be"):
            g.set_time("t", span="trip")
        with pytest.raises(ValueError, match="node_end= needs node_time="):
            g.set_time("t", node_end="left")
        with pytest.raises(TypeError, match="start= must be an attribute name"):
            g.set_time(1)
        with pytest.raises(ValueError, match="needs start="):
            g.set_time(None, end="e")

    def test_node_time_must_match_edge_time(self):
        g = graph(["A"], ["B"], t=[1])
        g.set_node_attrs("joined", {g.get_id_from_label("A"): D(2024, 1, 1)})
        with pytest.raises(ValueError, match="node 1's 'joined' is a date"):
            g.set_time("t", node_time="joined")

    def test_summary(self):
        g = graph(["A", "B"], ["B", "C"], s=[1, 3], e=[2, None]).set_time("s", end="e")
        text = repr(g.time)
        assert "'s' to 'e', presence spans" in text
        assert "range:  1 to 3" in text
        assert "2 timed edges (1 open), 0 untimed" in text


class TestBounds:
    def aware(self):
        tz = ZoneInfo("America/Toronto")
        return graph(
            ["A", "B"],
            ["B", "C"],
            t=[dt.datetime(2024, 3, 1, 23, tzinfo=tz), dt.datetime(2024, 3, 2, 1, tzinfo=tz)],
        ).set_time("t")

    def test_strings_and_dates_are_read_in_the_graphs_zone(self):
        g = self.aware()
        assert edge_ids(g.time.window("2024-03-02", "2024-03-03")) == [2]
        assert edge_ids(g.time.window(D(2024, 3, 2), D(2024, 3, 3))) == [2]
        assert edge_ids(g.time.until("2024-03-01T23:00")) == [1]
        # 4:00 UTC on 2 March is 23:00 on 1 March in Toronto
        assert edge_ids(g.time.at("2024-03-02T04:00Z")) == [1]

    def test_naive_datetime_on_an_aware_graph(self):
        with pytest.raises(ValueError, match="has no time zone, but the graph's times do"):
            self.aware().time.until(dt.datetime(2024, 3, 2))

    def test_aware_datetime_on_a_naive_graph(self):
        g = graph(["A"], ["B"], t=[dt.datetime(2024, 1, 1)]).set_time("t")
        with pytest.raises(ValueError, match="has a time zone, but the graph's times don't"):
            g.time.until(dt.datetime(2024, 1, 1, tzinfo=UTC))

    def test_types_that_dont_fit(self):
        with pytest.raises(TypeError, match="is a datetime, but the graph's times are dates"):
            calls().time.until(dt.datetime(2024, 1, 2))
        with pytest.raises(TypeError, match="must be a date or a string"):
            calls().time.until(3)
        with pytest.raises(TypeError, match="must be a number"):
            graph(["A"], ["B"], t=[1]).set_time("t").time.until("2024-01-01")
        with pytest.raises(ValueError, match="isn't a date"):
            calls().time.until("soon")

    def test_durations(self):
        g = graph(
            ["A", "B"], ["B", "C"], t=[dt.timedelta(minutes=5), dt.timedelta(hours=2)]
        ).set_time("t")
        assert edge_ids(g.time.until("1h")) == [1]
        assert edge_ids(g.time.window(dt.timedelta(hours=1))) == [2]

    def test_end_before_start(self):
        with pytest.raises(ValueError, match="end= can't be before start="):
            calls().time.window("2024-01-03", "2024-01-02")


class TestViews:
    def spans(self):
        # [1, 3), [3, 5), an event at 5, and an open span from 2
        return graph(
            ["A", "B", "C", "D"], ["B", "C", "D", "A"], s=[1, 3, 5, 2], e=[3, 5, 5, None]
        ).set_time("s", end="e")

    @pytest.mark.parametrize(
        "closed, expected",
        [("left", [1, 2, 4]), ("both", [1, 2, 4]), ("right", [1, 2, 4]), ("none", [1, 2, 4])],
    )
    def test_spans_meet_a_window_by_overlapping_it(self, closed, expected):
        assert edge_ids(self.spans().time.window(2, 4, closed=closed)) == expected

    @pytest.mark.parametrize(
        "closed, expected",
        [("left", [2, 4]), ("both", [2, 3, 4]), ("right", [2, 3, 4]), ("none", [2, 4])],
    )
    def test_the_bounds_closed(self, closed, expected):
        # [3, 5): the window starts as [1, 3) ends; the event at 5 sits on its end
        assert edge_ids(self.spans().time.window(3, 5, closed=closed)) == expected

    def test_at_and_until(self):
        g = self.spans()
        assert edge_ids(g.time.at(3)) == [2, 4]  # [1, 3) has ended at 3
        assert edge_ids(g.time.at(5)) == [3, 4]  # the event at 5, not [3, 5)
        assert edge_ids(g.time.until(1)) == [1]
        assert edge_ids(g.time.until(2)) == [1, 4]
        assert edge_ids(g.time.window(10)) == [4]  # the open span

    def test_events(self):
        g = calls()
        assert edge_ids(g.time.window("2024-01-02", "2024-01-03")) == [1]
        assert edge_ids(g.time.window("2024-01-02", "2024-01-03", closed="both")) == [1, 3]
        assert edge_ids(g.time.window("2024-01-02", "2024-01-03", closed="right")) == [3]
        assert edge_ids(g.time.at("2024-01-04")) == [4]
        assert edge_ids(g.time.window()) == [1, 2, 3, 4]

    def test_views_keep_ids_labels_attributes_and_time(self):
        g = calls()
        g.set_node_attrs("team", {g.get_id_from_label("D"): "red"})
        view = g.time.window("2024-01-03")
        assert edge_ids(view) == [3, 4]
        assert labels(view) == ["B", "C", "D"]
        assert view.get_node_attrs("team") == {g.get_id_from_label("D"): "red"}
        assert view.get_edge_attrs("day") == {3: D(2024, 1, 3), 4: D(2024, 1, 4)}
        assert edge_ids(view.time.at("2024-01-04")) == [4]  # views nest
        assert len(view.steps) == 0

    def test_views_dont_change_the_graph_or_its_log(self):
        g = calls()
        steps = len(g.steps)
        g.time.window("2024-01-03", nodes="all")
        g.time.window("2024-01-03")
        assert len(g.steps) == steps
        assert g.count_edges() == 4

    def test_nodes_without_lifetimes(self):
        g = calls()
        assert labels(g.time.window("2024-01-03")) == ["B", "C", "D"]
        assert labels(g.time.window("2024-01-03", nodes="all")) == ["A", "B", "C", "D"]
        # A appears with its first edge, on the 2nd, and stays
        assert labels(g.time.window("2024-01-04", nodes="existing")) == ["A", "B", "C", "D"]
        assert labels(g.time.window(end="2024-01-02", nodes="existing")) == ["B", "C"]
        g.add_node("Z")  # no edges, so no first edge to start its lifetime
        assert "Z" not in labels(g.time.window(nodes="existing"))
        assert "Z" in labels(g.time.window(nodes="all"))
        with pytest.raises(ValueError, match="nodes= must be one of"):
            g.time.window(nodes="some")

    def test_nodes_with_lifetimes(self):
        g = graph(["A", "B"], ["B", "C"], t=[2, 6])
        ids = {name: g.get_id_from_label(name) for name in "ABC"}
        g.add_node("E")  # joins at 4 and has no edges
        ids["E"] = g.get_id_from_label("E")
        g.set_node_attrs("joined", {ids["A"]: 0, ids["E"]: 4})
        g.set_node_attrs("left", {ids["A"]: 3})
        g.set_time("t", node_time="joined", node_end="left")
        # existing is the default with lifetimes: A until 3, B from 2, C from 6, E from 4
        assert labels(g.time.at(1)) == ["A"]
        assert labels(g.time.at(5)) == ["B", "E"]
        assert labels(g.time.window(5, 7)) == ["B", "C", "E"]
        assert labels(g.time.window(5, 7, nodes="active")) == ["B", "C"]
        assert "2 declared, 2 inferred" in repr(g.time)
        g.add_node("F")  # no start declared and no edges: it never exists
        assert "F" not in labels(g.time.window())
        g.set_time("t", node_time="joined", node_end="left", node_start_default="beginning")
        assert labels(g.time.at(5)) == ["B", "C", "E", "F"]  # C and F from the beginning

    def test_a_view_keeps_its_edges_endpoints(self):
        # B "left" before its edge at 6, which the view still needs
        g = graph(["A", "B"], ["B", "C"], t=[2, 6])
        g.set_node_attrs("left", {g.get_id_from_label("B"): 3})
        g.set_node_attrs("joined", {g.get_id_from_label("B"): 0})
        g.set_time("t", node_time="joined", node_end="left")
        assert labels(g.time.at(6)) == ["A", "B", "C"]  # A's inferred lifetime is open
        assert labels(g.time.at(6, nodes="active")) == ["B", "C"]

    def test_undirected_and_weighted(self):
        g = ec.Graph(
            edges_df=pl.DataFrame({"from": ["A", "B"], "to": ["B", "C"], "t": [1, 2]}),
            weighted=True,
        ).set_time("t")
        view = g.time.until(1)
        assert not view.is_directed() and view.is_weighted()


def chain():
    """A -> B -> C -> D at 1, 2 and 3."""
    return graph(["A", "B", "C"], ["B", "C", "D"], t=[1, 2, 3]).set_time("t")


def has_time(g):
    return g._graph._time_config() is not None


class TestTimeAcrossMethods:
    def test_subsets_keep_it(self):
        g = chain()
        sub = g.subgraph([g.get_id_from_label(name) for name in "ABC"])
        assert edge_ids(sub.time.until(1)) == [1]
        assert edge_ids(g.k_core(1).time.at(3)) == [3]
        assert edge_ids(g.edge_subgraph([2, 3]).time.window(3)) == [3]

    def test_copies_keep_it(self):
        g = chain()
        assert edge_ids(g.reverse().time.at(2)) == [2]
        undirected = g.to_undirected()
        assert edge_ids(undirected.time.at(2)) == [2]
        # Both of an edge's arcs get its time
        directed = undirected.to_directed()
        assert sorted(directed.time.at(2).get_edge_attrs("t").values()) == [2, 2]
        # Journeys run on the reversed times: D reaches C at 3 but not B, left at 2
        arrivals = g.reverse().time.earliest_arrival("D")
        assert sorted(arrivals["label"].to_list()) == ["C", "D"]

    def test_views_of_copies_nest(self):
        view = chain().reverse().time.window(2)
        assert edge_ids(view.time.until(2)) == [2]

    def test_merges_keep_the_survivors_times(self):
        merged = chain().contract_nodes("B", "C")
        assert merged.get_edge_attrs("t") == {1: 1, 2: 2, 3: 3}
        assert edge_ids(merged.time.window(2)) == [2, 3]

    def test_edges_a_method_adds_are_untimed(self):
        closure = chain().transitive_closure()
        assert has_time(closure)
        assert closure.time.untimed() == [2, 3, 6]

    def test_graphs_of_new_edges_have_none(self):
        g = chain()
        assert not has_time(g.line_graph())
        assert not has_time(g.complement())

    def test_combining_graphs(self):
        g = chain()
        same = graph(["X"], ["A"], t=[10]).set_time("t")
        assert edge_ids(g.union(same).time.window(5)) == [4]
        # Times of different kinds can't be read as one, so the combination has none
        dates = graph(["X"], ["A"], t=[D(2024, 1, 1)]).set_time("t")
        with pytest.warns(UserWarning, match="has no time, since its times don't fit") as caught:
            combined = g.union(dates)
        assert len(caught) == 1
        assert "is a date, but the graph's times are numbers" in str(caught[0].message)
        assert caught[0].filename == __file__
        assert not has_time(combined)
        assert combined.count_edges() == 4
        assert has_time(g) and has_time(dates)
        # Or of a graph whose attribute of that name holds something else
        with pytest.warns(UserWarning, match="'soon', which isn't a time"):
            assert not has_time(g.union(graph(["X"], ["A"], t=["soon"])))


class TestWritesAfterSetTime:
    def test_edits_are_seen_by_views(self):
        g = chain()
        g.set_edge_attrs("t", {1: 50})
        assert edge_ids(g.time.window(10)) == [1]
        g.set_edge_attrs("t", {1: None})
        assert g.time.untimed() == [1]
        g.add_edge("D", "A", t=0)
        assert edge_ids(g.time.until(0)) == [4]
        g.delete_edge_by_id(2)
        assert edge_ids(g.time.window(0)) == [3, 4]
        g.add_edge("A", "D")
        assert g.time.untimed() == [1, 5]

    def test_bad_values_raise(self):
        g = chain()
        with pytest.raises(TypeError, match="edge 2's 't' is 'x', which isn't a time"):
            g.set_edge_attrs("t", {2: "x"})
        with pytest.raises(ValueError, match="edge 2's 't' is a date, but the graph's times"):
            g.set_edge_attrs("t", {2: D(2024, 1, 1)})
        spans = graph(["A"], ["B"], s=[1], e=[3]).set_time("s", end="e")
        with pytest.raises(ValueError, match=r"edge 1 ends \(3\) before it starts \(5\)"):
            spans.set_edge_attrs("s", {1: 5})

    def test_a_batch_with_a_bad_value_changes_nothing(self):
        g = chain()
        for call in (
            lambda: g.set_edge_attrs("t", {2: 7, 3: "x"}),
            # The float would make the times floats, but the batch fails first
            lambda: g.set_edge_attrs("t", {2: 2.5, 3: "x"}),
            lambda: g.set_edge_attrs("t", ["x", 2, 3]),
            lambda: g.select_edges(lambda e: True).set_edge_attrs_ws(t="x"),
            lambda: g.select_edges(lambda e: True).mutate_edge_attrs_ws(
                "t", lambda t: "x" if t == 3 else t + 10
            ),
        ):
            with pytest.raises(TypeError, match="isn't a time"):
                call()
        assert g.get_edge_attrs("t") == {1: 1, 2: 2, 3: 3}
        assert edge_ids(g.time.at(2)) == [2]
        assert "type:   number\n  range:  1 to 3" in repr(g.time)

    def test_batches_of_other_attributes_are_checked_first_too(self):
        g = chain()
        with pytest.raises(ValueError, match="NaN"):
            g.set_edge_attrs("weight", [1.0, float("nan"), 2.0])
        with pytest.raises(KeyError, match="999"):
            g.set_edge_attrs("tag", "x", edge_ids=[1, 999])
        assert g.get_edge_attrs("tag") == {}
        assert [g.get_edge(i).weight for i in (1, 2, 3)] == [None, None, None]

    def test_a_bad_new_edge_isnt_added(self):
        g = chain()
        with pytest.raises(TypeError, match="isn't a time"):
            g.add_edge("D", "A", t="x")
        with pytest.raises(TypeError, match="isn't a time"):
            g.add_edges([("D", "A"), ("D", "B")], t="x")
        assert g.count_edges() == 3

    def test_a_float_makes_the_times_floats(self):
        g = chain()
        g.set_edge_attrs("t", {2: 2.5})
        assert "range:  1.0 to 3.0" in repr(g.time)
        assert edge_ids(g.time.window(2.25, 2.75)) == [2]
        g.select_edges(lambda e: True).mutate_edge_attrs_ws("t", lambda t: t + 1)
        assert g.get_edge_attrs("t") == {1: 2, 2: 3.5, 3: 4}
        assert edge_ids(g.time.at(3.5)) == [2]

    def test_node_lifetimes(self):
        g = graph(["A", "B"], ["B", "C"], t=[2, 6])
        a, b = g.get_id_from_label("A"), g.get_id_from_label("B")
        g.set_node_attrs("joined", {a: 0})
        g.set_time("t", node_time="joined")
        assert labels(g.time.at(1)) == ["A"]
        g.set_node_attrs("joined", {b: 1})
        assert labels(g.time.at(1)) == ["A", "B"]
        assert "2 declared, 1 inferred" in repr(g.time)
        with pytest.raises(TypeError, match=f"node {a}'s 'joined' is 'x', which isn't a time"):
            g.set_node_attrs("joined", {b: 5, a: "x"})
        assert g.get_node_attrs("joined") == {a: 0, b: 1}


def papers(years, frm, to, **columns):
    """Papers P1, P2, ... published in `years` (`None` for unknown), and edges between them."""
    nodes = pl.DataFrame(
        {"id": [f"P{i}" for i in range(1, len(years) + 1)], "year": years},
        schema_overrides={"year": pl.Int64},
    )
    edges = pl.DataFrame({"from": frm, "to": to, **columns})
    return ec.Graph(nodes_df=nodes, edges_df=edges, directed=True)


def citations(**options):
    """P2, P3 and P4 citing earlier papers, each citation dated by the citing paper."""
    g = papers([2001, 2003, 2003, 2006], ["P2", "P3", "P3", "P4"], ["P1", "P1", "P2", "P3"])
    return g.set_time(node_time="year", edge_time_from="source", **options)


def ids(g, *names):
    return [g.get_id_from_label(name) for name in names]


class TestEdgeTimeFrom:
    def test_dates_each_edge_by_an_end(self):
        g = papers([2001, 2003, 2005], ["P2", "P3", "P3"], ["P1", "P1", "P2"])
        expected = {
            "source": {1: 2003, 2: 2005, 3: 2005},
            "target": {1: 2001, 2: 2001, 3: 2003},
            "later": {1: 2003, 2: 2005, 3: 2005},
        }
        for derive, years in expected.items():
            with warnings.catch_warnings():
                # Dating by the target puts each citation before its source was published
                warnings.simplefilter("ignore")
                g.set_time(node_time="year", edge_time_from=derive)
            assert g.get_edge_attrs("year") == years
            assert g.time._times().config.start == "year"
        assert edge_ids(g.time.at(2005)) == [2, 3]

    def test_start_names_the_attribute(self):
        g = papers([2001, 2003], ["P2"], ["P1"])
        g.set_time("cited", node_time="year", edge_time_from="source")
        assert g.get_edge_attrs("cited") == {1: 2003}
        assert g.get_edge_attrs("year") == {}
        assert "cited" in g.get_edge_df().columns
        config = g._graph._time_config()
        assert (config["start"], config["edge_time_from"]) == ("cited", "source")

    def test_an_edge_whose_dating_end_has_no_start_is_untimed(self):
        g = papers([2001, None, 2004], ["P2", "P3", "P2"], ["P1", "P2", "P3"])
        with pytest.warns(UserWarning, match="2 edges are untimed, since their sources have no"):
            g.set_time(node_time="year", edge_time_from="source")
        assert g.time.untimed() == [1, 3]
        assert g.get_edge_attrs("year") == {2: 2004}
        assert g.time.violations().height == 0
        with pytest.warns(UserWarning, match="1 edge is untimed, since its target has no"):
            g.set_time(node_time="year", edge_time_from="target")
        assert g.time.untimed() == [2]
        # Which is the later of the ends is unknown when one end's start is
        g = papers([2001, None, 2004], ["P3", "P3", "P2"], ["P1", "P2", "P1"])
        with pytest.warns(UserWarning, match="2 edges are untimed, since an end of each has no"):
            g.set_time(node_time="year", edge_time_from="later")
        assert g.get_edge_attrs("year") == {1: 2004}
        assert g.time.untimed() == [2, 3]
        # unless an end without one exists from the beginning
        g.set_time(node_time="year", edge_time_from="later", node_start_default="beginning")
        assert g.get_edge_attrs("year") == {1: 2004, 2: 2004, 3: 2001}
        lone = papers([2001, None], ["P1"], ["P2"])
        with pytest.raises(ValueError, match="no edge has both ends with the attribute 'year'"):
            lone.set_time(node_time="year", edge_time_from="later")
        lone = papers([None, None], ["P1"], ["P2"])
        with pytest.raises(ValueError, match="no edge has an end with the attribute 'year'"):
            lone.set_time(node_time="year", edge_time_from="later", node_start_default="beginning")

    def test_an_existing_attribute_must_be_the_dated_time(self):
        g = papers([2001, 2003], ["P2", "P2"], ["P1", "P1"], year=[2003, None])
        g.set_time(node_time="year", edge_time_from="source")
        assert g.get_edge_attrs("year") == {1: 2003, 2: 2003}
        wrong = papers([2001, 2003], ["P2"], ["P1"], year=[2001])
        with pytest.raises(
            ValueError,
            match="edge 1's 'year' is 2001, but edge_time_from='source' dates it by its "
            r"source's 'year' \(2003\)",
        ):
            wrong.set_time(node_time="year", edge_time_from="source")
        assert not has_time(wrong)
        untimed = papers([2001, None], ["P2"], ["P1"], year=[2001])
        with pytest.raises(ValueError, match="leaves it untimed, since its source has no 'year'"):
            untimed.set_time(node_time="year", edge_time_from="source")

    def test_bad_arguments(self):
        g = papers([2001, 2003], ["P2"], ["P1"])
        for options, message in (
            ({"edge_time_from": "first"}, "must be 'source', 'target' or 'later', not 'first'"),
            ({"edge_time_from": "source", "node_time": None}, "needs node_time="),
            ({"edge_time_from": "source", "end": "until"}, "can't take end="),
        ):
            with pytest.raises(ValueError, match=message):
                g.set_time(**{"node_time": "year", **options})
        assert not has_time(g)

    def test_times_follow_the_nodes(self):
        g = citations()
        p1, p2, p3 = ids(g, "P1", "P2", "P3")
        g.set_node_attrs("year", {p3: 2004})
        assert g.get_edge_attrs("year") == {1: 2003, 2: 2004, 3: 2004, 4: 2006}
        assert edge_ids(g.time.at(2004)) == [2, 3]
        g.set_node_attrs("year", {p2: None, p3: 2002})
        assert g.get_edge_attrs("year") == {2: 2002, 3: 2002, 4: 2006}
        assert g.time.untimed() == [1]
        # A target's start doesn't date a citation
        g.set_node_attrs("year", {p1: 1990})
        assert g.get_edge_attrs("year") == {2: 2002, 3: 2002, 4: 2006}

    def test_new_edges_are_dated(self):
        g = citations()
        g.add_edge("P4", "P1")
        g.add_edge("P4", "P2", year=2006)
        g.add_edges([("P3", "P1"), ("P2", "P1")])
        assert g.get_edge_attrs("year") == {
            1: 2003,
            2: 2003,
            3: 2003,
            4: 2006,
            5: 2006,
            6: 2006,
            7: 2003,
            8: 2003,
        }
        with pytest.raises(ValueError, match="edge 9's 'year' is 2000, but edge_time_from"):
            g.add_edge("P4", "P1", year=2000)
        with pytest.raises(ValueError, match="edge 10's 'year' is 2000"):
            g.add_edges([("P4", "P1", {"year": 2006}), ("P4", "P2", {"year": 2000})])
        assert g.count_edges() == 8
        g.add_node("P5")
        g.add_edge("P5", "P1")
        assert g.time.untimed() == [9]

    def test_the_attribute_is_the_graphs_to_write(self):
        g = citations()
        g.set_edge_attrs("year", {1: 2003})
        with pytest.raises(ValueError, match="edge 1's 'year' is 2010, but edge_time_from"):
            g.set_edge_attrs("year", {1: 2010})
        with pytest.raises(ValueError, match="edge 2's 'year' is None"):
            g.set_edge_attrs("year", {1: 2003, 2: None})
        with pytest.raises(ValueError, match="'year' is 2010, but edge_time_from"):
            g.select_edges(lambda e: True).set_edge_attrs_ws(year=2010)
        assert g.get_edge_attrs("year") == {1: 2003, 2: 2003, 3: 2003, 4: 2006}
        # Other attributes are written as ever
        g.set_edge_attrs("weight", {1: 2.0})
        g.set_edge_attrs("note", {1: "x"})
        assert g.get_edge(1).weight == 2.0

    def test_the_caller_dict_isnt_written(self):
        g = citations()
        attrs = {"note": "x"}
        g.add_edge("P4", "P1", **attrs)
        assert attrs == {"note": "x"}
        assert g.get_edge_attrs("year")[5] == 2006

    def test_reversing_an_edge_dates_it_again(self):
        g = citations()
        g.select_edges_by_id([1])
        g.rev_edge_dir_ws()
        assert g.get_edge_attrs("year")[1] == 2001

    def test_returned_graphs_keep_it(self):
        g = citations()
        assert g.subgraph(ids(g, "P1", "P2")).get_edge_attrs("year") == {1: 2003}
        # The reverse is dated by the new sources, the cited papers
        reverse = g.reverse()
        assert reverse.get_edge_attrs("year") == {1: 2001, 2: 2001, 3: 2003, 4: 2003}
        assert reverse._graph._time_config()["edge_time_from"] == "source"
        assert edge_ids(g.time.window(2003, 2004)) == [1, 2, 3]

    def test_readers_see_the_attribute(self):
        g = citations()
        assert g.get_edge_df()["year"].to_list() == [2003, 2003, 2003, 2006]
        pytest.importorskip("networkx")
        from edgecase.networkx import to_networkx

        assert sorted(d["year"] for *_, d in to_networkx(g).edges(data=True)) == [
            2003,
            2003,
            2003,
            2006,
        ]

    def test_none_leaves_the_attribute(self):
        g = citations()
        g.set_time(None)
        assert g.get_edge_attrs("year") == {1: 2003, 2: 2003, 3: 2003, 4: 2006}
        g.set_edge_attrs("year", {1: 1})
        assert g.get_edge_attrs("year")[1] == 1

    def test_repr(self):
        assert "  edges:  'year', events dated by their sources' 'year'" in repr(citations().time)
        g = papers([2001, 2003], ["P2"], ["P1"]).set_time(node_time="year", edge_time_from="later")
        assert "events dated by the later of their ends' 'year'" in repr(g.time)


class TestViolations:
    def lifetimes(self):
        """Edges at A, which lives from 2 until 6 (as spans from s to e)."""
        g = graph(
            ["A", "A", "A", "A", "A", "B"],
            ["B", "C", "D", "E", "F", "C"],
            s=[2, 1, 5, 3, 6, 0],
            e=[6, 3, None, 3, 6, 9],
        )
        g.set_node_attrs("born", {g.get_id_from_label("A"): 2})
        g.set_node_attrs("died", {g.get_id_from_label("A"): 6})
        return g

    def test_spans_must_lie_inside_both_lifetimes(self):
        g = self.lifetimes()
        with pytest.warns(UserWarning, match=r"3 edges are outside the lifetime of an end \("):
            g.set_time("s", end="e", node_time="born", node_end="died")
        frame = g.time.violations(labels=True)
        assert frame.columns == ["id", "source", "target", "s", "e", "outside"]
        # Edge 2 starts before A, edge 3 is open at a node that ends, and edge 5 is an event at
        # A's end; edge 4 is an event inside, and edge 6 doesn't touch A
        assert frame["id"].to_list() == [2, 3, 5]
        assert frame["outside"].to_list() == ["source"] * 3
        assert frame["source"].to_list() == ["A"] * 3
        assert "counts: 6 timed edges (1 open), 0 untimed, 3 violations" in repr(g.time)

    def test_events_and_both_ends(self):
        g = graph(["A", "B"], ["B", "A"], t=[1, 5])
        a, b = ids(g, "A", "B")
        g.set_node_attrs("born", {a: 3, b: 4})
        with pytest.warns(UserWarning, match="1 edge is outside"):
            g.set_time("t", node_time="born")
        frame = g.time.violations()
        assert frame.columns == ["id", "source", "target", "t", "outside"]
        assert frame.rows() == [(1, a, b, 1, "both")]

    def test_none_and_inferred_starts(self):
        # B and C have no declared start, so their edges can't be before it
        g = graph(["A", "B"], ["B", "C"], t=[3, 1])
        g.set_node_attrs("born", {g.get_id_from_label("A"): 2})
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            g.set_time("t", node_time="born")
        frame = g.time.violations()
        assert frame.height == 0
        assert frame.columns == ["id", "source", "target", "t", "outside"]
        assert "0 untimed, 0 violations" in repr(g.time)
        # Without node_time=, there are no lifetimes to violate
        assert "violation" not in repr(chain().time)
        assert chain().time.violations().height == 0

    def test_bad_value(self):
        with pytest.raises(ValueError, match="violations= must be 'allow' or 'raise', not 'warn'"):
            chain().set_time("t", violations="warn")

    def test_raise_on_set_time(self):
        g = graph(["A", "B", "A"], ["B", "C", "C"], t=[4, 2, 1])
        g.set_node_attrs("born", {g.get_id_from_label("C"): 3})
        g.set_time("t")
        with pytest.raises(
            ValueError,
            match=r"edge 2 \(at 2\) is outside the lifetime of its target, node 3 \(from 3 on\), "
            "and violations='raise' doesn't allow that",
        ):
            g.set_time("t", node_time="born", violations="raise")
        # The configuration before stays
        assert g._graph._time_config()["node_time"] is None
        g.set_time("t", node_time="born")
        assert g.time.violations()["id"].to_list() == [2, 3]

    def test_raise_on_new_edges(self):
        g = graph(["A"], ["B"], t=[5])
        g.set_node_attrs("born", {g.get_id_from_label("B"): 3})
        g.set_time("t", node_time="born", violations="raise")
        assert "violations raise" in repr(g.time)
        g.add_edge("A", "B", t=3)
        with pytest.raises(ValueError, match=r"edge 3 \(at 2\) is outside"):
            g.add_edge("A", "B", t=2)
        with pytest.raises(ValueError, match=r"edge 4 \(at 1\) is outside"):
            g.add_edges([("A", "B", {"t": 4}), ("A", "B", {"t": 1})])
        # A float that would make the times floats is checked first
        with pytest.raises(ValueError, match=r"edge 3 \(at 2.5\) is outside"):
            g.add_edge("A", "B", t=2.5)
        assert g.count_edges() == 2
        assert "type:   number\n  range:  3 to 5" in repr(g.time)
        assert g._graph._time_config()["kind"] == "int"
        # An untimed edge is never outside
        g.add_edge("B", "A")

    def test_raise_on_writes(self):
        g = graph(["A", "B"], ["B", "C"], s=[2, 4], e=[5, 6])
        a, b = ids(g, "A", "B")
        g.set_node_attrs("born", {b: 1})
        g.set_node_attrs("died", {b: 6})
        g.set_time("s", end="e", node_time="born", node_end="died", violations="raise")
        for call, message in (
            (lambda: g.set_edge_attrs("e", {2: 7}), r"edge 2 \(from 4 until 7\)"),
            (lambda: g.set_edge_attrs("e", {1: 5, 2: None}), r"edge 2 \(from 4 on\)"),
            (lambda: g.set_edge_attrs("s", {1: 0.5}), r"edge 1 \(from 0.5 until 5.0\)"),
            (lambda: g.set_node_attrs("born", {b: 3}), "edge 1 .* its target, node 2"),
            (lambda: g.set_node_attrs("died", {a: 6, b: 5}), "edge 2 .* its source, node 2"),
            (lambda: g.set_node_attrs("born", {a: 3}), "edge 1 .* its source, node 1"),
        ):
            with pytest.raises(ValueError, match=message):
                call()
        assert g.get_edge_attrs("e") == {1: 5, 2: 6}
        assert g.get_edge_attrs("s") == {1: 2, 2: 4}
        assert g.get_node_attrs("born") == {b: 1}
        assert g.get_node_attrs("died") == {b: 6}
        assert g._graph._time_config()["kind"] == "int"
        # Writes that keep the edges inside are made
        g.set_node_attrs("died", {b: 7})
        g.set_edge_attrs("e", {2: 7})

    def test_raise_with_edge_time_from(self):
        g = citations(violations="raise")
        p1, p2, p3, p4 = ids(g, "P1", "P2", "P3", "P4")
        with pytest.raises(ValueError, match=r"edge 5 \(at 2001\) is outside the lifetime of its"):
            g.add_edge("P1", "P4")
        # P1 published after P2 cited it, or P2 before P1, puts the citation outside
        with pytest.raises(ValueError, match=r"edge 1 \(at 2003\) .* its target, node 1"):
            g.set_node_attrs("year", {p1: 2004})
        with pytest.raises(ValueError, match=r"edge 1 \(at 2000\)"):
            g.set_node_attrs("year", {p2: 2000})
        # But both at once is fine, a batch being checked as a whole
        g.set_node_attrs("year", {p2: 2000, p1: 2000})
        assert g.get_edge_attrs("year")[1] == 2000
        # A citation reversed into one of a later paper is outside, and the edges reversed
        # before it are put back
        g.select_edges_by_id([1, 4])
        with pytest.raises(ValueError, match=r"edge 4 \(at 2003\) is outside"):
            g.rev_edge_dir_ws()
        assert [(e.source, e.target) for e in map(g.get_edge, (1, 4))] == [(p2, p1), (p4, p3)]
        assert g.get_edge_attrs("year") == {1: 2000, 2: 2003, 3: 2003, 4: 2006}

    def test_returned_graphs_keep_the_setting_unchecked(self):
        g = citations(violations="raise")
        reverse = g.reverse()
        assert reverse._graph._time_config()["violations"] == "raise"
        # Each reversed citation is dated by the cited paper, before the citing one (but P2 and
        # P3 were published in the same year)
        assert reverse.time.violations()["id"].to_list() == [1, 2, 4]
        sub = g.subgraph(ids(g, "P1", "P2"))
        with pytest.raises(ValueError, match="is outside"):
            sub.add_edge("P1", "P2")


class TestNodeStartDefault:
    def test_beginning(self):
        g = graph(["A", "B"], ["B", "C"], t=[3, 5])
        g.set_node_attrs("born", {g.get_id_from_label("A"): 1})
        g.set_time("t", node_time="born")
        assert labels(g.time.at(2)) == ["A"]
        assert "1 declared, 2 inferred" in repr(g.time)
        g.set_time("t", node_time="born", node_start_default="beginning")
        assert labels(g.time.at(2)) == ["A", "B", "C"]
        assert labels(g.time.at(0)) == ["B", "C"]
        assert "1 declared, 2 from the beginning" in repr(g.time)
        assert g._graph._time_config()["node_start_default"] == "beginning"

    def test_a_node_can_end_before_its_first_edge(self):
        g = graph(["A"], ["B"], t=[5])
        g.set_node_attrs("died", {g.get_id_from_label("B"): 2})
        with pytest.raises(ValueError, match=r"node 2 ends \(2\) before it starts \(5\)"):
            g.set_time("t", node_time="born", node_end="died")
        with pytest.warns(UserWarning, match="1 edge is outside"):
            g.set_time("t", node_time="born", node_end="died", node_start_default="beginning")
        assert g.time.violations()["outside"].to_list() == ["target"]

    def test_bad_arguments(self):
        g = chain()
        with pytest.raises(ValueError, match="must be 'unknown' or 'beginning', not 'first'"):
            g.set_time("t", node_time="born", node_start_default="first")
        with pytest.raises(ValueError, match="node_start_default='beginning' needs node_time="):
            g.set_time("t", node_start_default="beginning")


STAGES = ["embryo", "larva", "pupa", "adult"]


def development():
    """Interactions seen from a first stage to a last, both included."""
    return graph(
        ["P1", "P1", "P2", "P3"],
        ["P2", "P3", "P3", "P4"],
        first=["embryo", "larva", "larva", "pupa"],
        last=["larva", "adult", "pupa", "adult"],
    ).set_time("first", end="last", order=STAGES)


def rounds():
    """Events in rounds one to three: A -> B -> C in round one, C -> D in round two."""
    return graph(
        ["A", "B", "C", "B"], ["B", "C", "D", "D"], r=["one", "one", "two", "three"]
    ).set_time("r", order=["one", "two", "three"])


class TestOrdinalTime:
    def test_order_makes_labels_times(self):
        text = repr(development().time)
        assert "type:   ordinal, 4 stages (embryo, larva, pupa, adult)" in text
        assert "range:  embryo to adult" in text
        assert "journeys non-strict by default" in text
        assert "range:  one to three" in repr(rounds().time)
        # A tuple or an Enum gives the order as well as a list
        for order in (tuple(STAGES), pl.Enum(STAGES)):
            g = graph(["A"], ["B"], t=["pupa"]).set_time("t", order=order)
            assert edge_ids(g.time.at("pupa")) == [1]
        many = [f"s{i}" for i in range(10)]
        g = graph(["A"], ["B"], t=["s3"]).set_time("t", order=many)
        assert "10 stages (s0, s1, s2, ..., s8, s9)" in repr(g.time)

    def test_an_enum_column(self):
        stage = pl.Series(["larva", "embryo"], dtype=pl.Enum(STAGES))
        g = graph(["A", "B"], ["B", "C"], t=stage)
        with pytest.raises(TypeError, match=r"isn't a time .*give set_time\(\) their order"):
            g.set_time("t")
        g.set_time("t", order=stage.dtype)
        assert edge_ids(g.time.at("embryo")) == [2]

    def test_order_checks(self):
        g = graph(["A"], ["B"], t=["larva"])
        with pytest.raises(TypeError, match="order= must be a list of the stages' labels"):
            g.set_time("t", order="larva")
        with pytest.raises(ValueError, match="at least one stage"):
            g.set_time("t", order=[])
        with pytest.raises(TypeError, match="as strings, not 1"):
            g.set_time("t", order=["larva", 1])
        with pytest.raises(ValueError, match="has the stage 'larva' twice"):
            g.set_time("t", order=["larva", "pupa", "larva"])
        with pytest.raises(ValueError, match="needs start="):
            g.set_time(None, order=STAGES)

    def test_times_must_be_stages(self):
        g = graph(["A", "B"], ["B", "C"], t=["larva", "imago"])
        with pytest.raises(ValueError, match="edge 2's 't' is 'imago', which isn't one of the"):
            g.set_time("t", order=STAGES)
        with pytest.raises(ValueError, match="edge 1's 't' is a number, but the times are stages"):
            graph(["A"], ["B"], t=[1]).set_time("t", order=STAGES)
        g = graph(["A"], ["B"], t=[True])
        with pytest.raises(TypeError, match="True, which isn't a stage"):
            g.set_time("t", order=STAGES)

    def test_ends_are_inclusive(self):
        g = development()
        # The edge from embryo to larva is present at the larval stage, and the ones to adult
        # at the last stage
        assert edge_ids(g.time.at("larva")) == [1, 2, 3]
        assert edge_ids(g.time.at("adult")) == [2, 4]
        # One stage is a span of one stage, not an event
        one = graph(["A"], ["B"], s=["pupa"], e=["pupa"]).set_time("s", end="e", order=STAGES)
        assert edge_ids(one.time.at("pupa")) == [1]
        assert edge_ids(one.time.window("embryo", "larva")) == []
        with pytest.raises(ValueError, match=r"edge 2 ends \('embryo'\) before it starts"):
            graph(["A", "B"], ["B", "C"], s=["embryo", "larva"], e=["embryo", "embryo"]).set_time(
                "s", end="e", order=STAGES
            )

    def test_frames_give_the_stages_as_enums(self):
        df = development().get_edge_df()
        assert df.schema["first"] == pl.Enum(STAGES) and df.schema["last"] == pl.Enum(STAGES)
        assert df["last"].to_list() == ["larva", "adult", "pupa", "adult"]
        # in the order of the stages
        assert df.sort("first")["first"].to_list() == ["embryo", "larva", "larva", "pupa"]
        assert development().time.window("pupa").get_edge_df().schema["first"] == pl.Enum(STAGES)

    def test_windows_include_both_stages(self):
        g = rounds()
        assert edge_ids(g.time.window("one", "two")) == [1, 2, 3]
        assert edge_ids(g.time.window("one", "two", closed="left")) == [1, 2]
        assert edge_ids(g.time.until("two")) == [1, 2, 3]
        assert edge_ids(development().time.window("larva", "pupa")) == [1, 2, 3, 4]

    def test_bounds_are_labels(self):
        g = rounds()
        with pytest.raises(TypeError, match="start= must be a stage's label, since the graph's"):
            g.time.window(1)
        with pytest.raises(ValueError, match="end='four' isn't one of the stages"):
            g.time.window("one", "four")
        with pytest.raises(ValueError, match="end= can't be before start="):
            g.time.window("two", "one")

    def test_window_sequences_tile_the_stages(self):
        g = development()
        frame = g.time.windows(every=1).metrics("count_edges")
        assert frame.columns == ["first_stage", "last_stage", "count_edges"]
        assert frame.schema["first_stage"] == pl.Enum(STAGES)
        assert frame["first_stage"].to_list() == STAGES == frame["last_stage"].to_list()
        assert frame["count_edges"].to_list() == [1, 3, 3, 2]
        bounds = [(first, last) for first, last, _ in g.time.windows(every=3)]
        assert bounds == [("embryo", "pupa"), ("adult", "adult")]
        assert repr(g.time.windows(every=3)) == "<TimeWindows: 2 windows, embryo to adult>"
        # Overlapping windows, cut short at the last stage
        bounds = [(first, last) for first, last, _ in g.time.windows(every=1, period=2)]
        assert bounds[-2:] == [("pupa", "adult"), ("adult", "adult")]
        bounds = [(f, last) for f, last, _ in g.time.windows(every=1, start="larva", end="pupa")]
        assert bounds == [("larva", "larva"), ("pupa", "pupa")]
        cumulative = g.time.windows(every=1, cumulative=True).metrics("count_edges")
        assert cumulative["first_stage"].to_list() == ["embryo"] * 4
        assert cumulative["count_edges"].to_list() == [1, 3, 4, 4]
        with pytest.raises(ValueError, match="'first_stage' is used twice"):
            g.time.windows(every=1).metrics(first_stage="count_edges")

    def test_lengths_count_stages(self):
        g = development()
        no_durations = "ordinal time has an order but no durations; use integer time"
        for every in ("1d", dt.timedelta(days=1)):
            with pytest.raises(TypeError, match=no_durations):
                g.time.windows(every=every)
        with pytest.raises(TypeError, match="every= counts stages, so it must be a whole number"):
            g.time.windows(every=1.5)
        with pytest.raises(ValueError, match="every= must be positive"):
            g.time.windows(every=0)
        with pytest.raises(ValueError, match="offset= isn't used with ordinal time"):
            g.time.windows(every=1, offset=1)
        with pytest.raises(TypeError, match=no_durations):
            rounds().time.earliest_arrival("A", max_wait="1d")
        with pytest.raises(ValueError, match="min_wait= can't be negative"):
            rounds().time.earliest_arrival("A", min_wait=-1)
        with pytest.raises(
            ValueError, match=f"objective='fastest' needs durations: {no_durations}"
        ):
            rounds().time.path("A", "D", objective="fastest")

    def test_journeys(self):
        g = rounds()
        # Non-strict: A reaches C within round one, and D in round two
        arrivals = g.time.earliest_arrival("A")
        assert arrivals["label"].to_list() == ["A", "B", "C", "D"]
        assert arrivals["arrival"].to_list() == [None, "one", "one", "two"]
        assert arrivals.schema["arrival"] == pl.Enum(["one", "two", "three"])
        # max_wait=0 keeps a journey within one round, and strict=True takes a hop per round
        assert labels_of(g.time.earliest_arrival("A", max_wait=0)) == ["A", "B", "C"]
        strict = g.time.earliest_arrival("A", strict=True)
        assert dict(zip(strict["label"], strict["arrival"])) == {
            "A": None,
            "B": "one",
            "D": "three",
        }
        assert labels_of(g.time.earliest_arrival("A", start="two")) == ["A"]
        path = g.time.path("A", "D")
        assert path["edge"].to_list() == [1, 2, 3]
        assert path["departure"].to_list() == ["one", "one", "two"]

    def test_transit_spans_arrive_at_their_last_stage(self):
        g = graph(
            ["U", "V", "V"],
            ["V", "W", "W"],
            d=["embryo", "larva", "pupa"],
            a=["larva"] * 2 + ["adult"],
        ).set_time("d", end="a", span="transit", order=STAGES)
        arrivals = g.time.earliest_arrival("U")
        assert dict(zip(arrivals["label"], arrivals["arrival"])) == {
            "U": None,
            "V": "larva",
            "W": "larva",
        }
        path = g.time.path("U", "W", strict=True)
        assert path["arrival"].to_list() == ["larva", "adult"]

    def test_node_lifetimes(self):
        g = graph(["A", "B", "C"], ["B", "C", "D"], s=["embryo", "larva", "larva"])
        g.add_node("Z", born="pupa", gone="pupa")
        g.set_node_attrs("born", {"A": "embryo", "B": "larva"})
        g.set_node_attrs("gone", {"A": "larva"})
        g.set_time("s", node_time="born", node_end="gone", order=STAGES)
        assert labels(g.time.at("larva")) == ["A", "B", "C", "D"]
        assert labels(g.time.at("pupa")) == ["B", "C", "D", "Z"]
        assert g.get_node_df().schema["gone"] == pl.Enum(STAGES)
        # A node can't end before the stage it starts in, declared or inferred
        g.set_node_attrs("gone", {"B": "embryo"})
        with pytest.raises(ValueError, match=r"node 2 ends \('embryo'\) before it starts"):
            g.time.at("larva")
        g.set_node_attrs("gone", {"B": None})
        g.add_node("Q", born="adult", gone="pupa")
        with pytest.raises(ValueError, match=r"ends \('pupa'\) before it starts \('adult'\)"):
            g.set_time("s", node_time="born", node_end="gone", order=STAGES)

    def test_writes(self):
        g = rounds()
        g.set_edge_attrs("r", {3: "three"})
        assert edge_ids(g.time.at("three")) == [3, 4]
        with pytest.raises(ValueError, match="edge 1's 'r' is 'four', which isn't one of the"):
            g.set_edge_attrs("r", {2: "two", 1: "four"})
        with pytest.raises(ValueError, match="edge 1's 'r' is a number, but the graph's times"):
            g.set_edge_attrs("r", {1: 2})
        with pytest.raises(ValueError, match="isn't one of the stages"):
            g.add_edge("D", "A", r="four")
        assert g.get_edge_attrs("r") == {1: "one", 2: "one", 3: "three", 4: "three"}

    def test_combining_graphs(self):
        g = rounds()
        same = graph(["X"], ["A"], r=["two"]).set_time("r", order=["one", "two", "three"])
        assert edge_ids(g.union(same).time.at("two")) == [3, 5]
        numbers = graph(["X"], ["A"], r=[2]).set_time("r")
        with pytest.warns(UserWarning, match="is a number, but the graph's times are stages"):
            assert not has_time(g.union(numbers))
        assert edge_ids(g.subgraph([1, 2, 3]).time.at("one")) == [1, 2]


FAR = D(9999, 12, 31)


def contracts(**options):
    """Contracts through their last days, one of them still open (9999-12-31)."""
    return graph(
        ["Ana", "Ben", "Cy"],
        ["Acme", "Acme", "Bolt"],
        start=[D(2023, 1, 1), D(2024, 1, 1), D(2024, 3, 1)],
        end=[D(2023, 12, 31), FAR, D(2024, 3, 1)],
    ).set_time("start", end="end", **options)


def caught(call):
    """The warnings a call issues, recorded."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        call()
    return record


class TestEnds:
    def test_inclusive_dates(self):
        g = contracts(end_inclusive=True, open_end=FAR)
        assert edge_ids(g.time.at("2023-12-31")) == [1]
        assert edge_ids(g.time.at("2024-01-01")) == [2]
        # An end equal to the start is the span of that day, not an event
        assert edge_ids(g.time.at("2024-03-01")) == [2, 3]
        assert edge_ids(g.time.at("2024-03-02")) == [2]
        text = repr(g.time)
        assert "ends:   inclusive, open at 9999-12-31" in text
        assert "range:  2023-01-01 to 2024-03-01" in text
        assert "(1 open)" in text
        # The attributes keep the values given
        assert g.get_edge_attrs("end") == {1: D(2023, 12, 31), 2: FAR, 3: D(2024, 3, 1)}
        assert g._graph._time_config()["end_unit"] == 1

    def test_whole_days_for_dates(self):
        g = contracts(end_inclusive="2d", open_end=FAR)
        assert edge_ids(g.time.at("2024-01-01")) == [1, 2]
        assert "ends:   inclusive of the last 2d" in repr(g.time)
        with pytest.raises(ValueError, match="whole number of days for dates"):
            contracts(end_inclusive="12h", open_end=FAR)

    def test_inclusive_integers(self):
        g = graph(["A", "B"], ["B", "C"], s=[1, 5], e=[3, 5]).set_time(
            "s", end="e", end_inclusive=True
        )
        assert edge_ids(g.time.at(3)) == [1]
        assert edge_ids(g.time.at(4)) == []
        assert edge_ids(g.time.at(5)) == [2]
        assert "range:  1 to 5" in repr(g.time)
        with pytest.raises(ValueError, match="length of time only for datetimes and durations"):
            g.set_time("s", end="e", end_inclusive="1s")

    def test_datetimes_take_their_resolution(self):
        start, end = dt.datetime(2024, 1, 1, 9), dt.datetime(2024, 1, 1, 17, 59, 59)
        g = graph(["A"], ["B"], s=[start], e=[end])
        with pytest.raises(ValueError, match=r"no unit .* such as '1s' for ends like 23:59:59"):
            g.set_time("s", end="e", end_inclusive=True)
        for length in ("1s", dt.timedelta(seconds=1)):
            g.set_time("s", end="e", end_inclusive=length)
            assert edge_ids(g.time.at(dt.datetime(2024, 1, 1, 17, 59, 59, 500_000))) == [1]
            assert edge_ids(g.time.at(dt.datetime(2024, 1, 1, 18))) == []
            assert "ends:   inclusive of the last 1s" in repr(g.time)
            assert g.time._times().config.end_inclusive == dt.timedelta(seconds=1)

    def test_durations(self):
        hour = dt.timedelta(hours=1)
        g = graph(["A"], ["B"], s=[hour], e=[2 * hour]).set_time("s", end="e", end_inclusive="1h")
        assert edge_ids(g.time.at(2 * hour + dt.timedelta(minutes=30))) == [1]
        assert edge_ids(g.time.at(3 * hour)) == []

    def test_length_checks(self):
        g = graph(["A"], ["B"], s=[dt.datetime(2024, 1, 1)], e=[dt.datetime(2024, 1, 2)])
        for bad, error, match in (
            ("0s", ValueError, "positive length"),
            ("-1s", ValueError, "positive length"),
            ("1mo", ValueError, "calendar unit"),
            ("1ns", ValueError, "positive length"),
            ("soon", ValueError, "isn't a duration string"),
            (1, TypeError, "must be True, False, a duration string"),
        ):
            with pytest.raises(error, match=match):
                g.set_time("s", end="e", end_inclusive=bad)
        with pytest.raises(ValueError, match="end_inclusive= needs end= or node_end="):
            g.set_time("s", end_inclusive=True)

    def test_floats_cant_be_inclusive(self):
        g = graph(["A"], ["B"], s=[1.0], e=[2.5])
        with pytest.raises(ValueError, match="float times have no unit"):
            g.set_time("s", end="e", end_inclusive=True)
        assert NO_TIME in repr(g.time)
        # Nor can a float join integers with inclusive ends, which would make them floats
        g = graph(["A"], ["B"], s=[1], e=[2]).set_time("s", end="e", end_inclusive=True)
        with pytest.raises(ValueError, match="float times have no unit"):
            g.add_edge("B", "C", s=1.5, e=2.0, auto_create_nodes=True)
        with pytest.raises(ValueError, match="float times have no unit"):
            g.set_edge_attrs("e", {1: 2.5})
        assert g.count_edges() == 1
        assert g.get_edge_attrs("e") == {1: 2}
        assert edge_ids(g.time.at(2)) == [1]

    def test_stages_can_be_exclusive(self):
        g = graph(["A"], ["B"], s=["embryo"], e=["pupa"])
        g.set_time("s", end="e", order=STAGES, end_inclusive=False)
        assert edge_ids(g.time.at("larva")) == [1]
        assert edge_ids(g.time.at("pupa")) == []
        assert "ends:   exclusive" in repr(g.time)
        assert "ends:" not in repr(development().time)
        with pytest.raises(ValueError, match="give ordinal time end_inclusive=True"):
            g.set_time("s", end="e", order=STAGES, end_inclusive="1d")

    def test_transit_arrives_at_an_inclusive_end(self):
        g = graph(["A", "B"], ["B", "C"], s=[1, 3], e=[2, 4])
        g.set_time("s", end="e", span="transit", end_inclusive=True)
        assert g.time.earliest_arrival("A")["arrival"].to_list() == [None, 2, 4]

    def test_node_lifetimes(self):
        g = graph(["A"], ["B"], s=[D(2024, 1, 5)])
        g.set_node_attrs("born", {"A": D(2024, 1, 1), "B": D(2024, 1, 1)})
        g.set_node_attrs("gone", {"A": D(2024, 1, 10), "B": FAR})
        g.set_time("s", node_time="born", node_end="gone", end_inclusive=True, open_end=FAR)
        assert labels(g.time.at("2024-01-10")) == ["A", "B"]
        assert labels(g.time.at("2024-01-11")) == ["B"]
        assert labels(g.time.at("3000-01-01")) == ["B"]

    def test_open_end_on_later_writes(self):
        g = contracts(open_end=FAR)
        g.set_edge_attrs("end", {1: FAR})
        assert edge_ids(g.time.at("2030-01-01")) == [1, 2]
        assert "(2 open)" in repr(g.time)

    def test_open_end_checks(self):
        g = contracts()
        with pytest.raises(ValueError, match="open_end= is a datetime, but the graph's times are"):
            g.set_time("start", end="end", open_end=dt.datetime(9999, 12, 31))
        with pytest.raises(TypeError, match="open_end='never' isn't a time"):
            g.set_time("start", end="end", open_end="never")
        with pytest.raises(ValueError, match="open_end= needs end= or node_end="):
            g.set_time("start", open_end=FAR)
        with pytest.raises(ValueError, match=r"edge 2 has no 'end' \(it's open_end=\); a transit"):
            g.set_time("start", end="end", span="transit", open_end=FAR)
        stages = graph(["A"], ["B"], s=["embryo"], e=["adult"])
        with pytest.raises(ValueError, match="open_end="):
            stages.set_time("s", end="e", order=STAGES, open_end="never")
        stages.set_time("s", end="e", order=STAGES, open_end="adult")
        assert "(1 open)" in repr(stages.time)
        # A naive placeholder on aware times, and the other way round
        aware = dt.datetime(2024, 1, 1, tzinfo=UTC)
        g = graph(["A"], ["B"], s=[aware], e=[aware + dt.timedelta(days=1)])
        with pytest.raises(ValueError, match="open_end="):
            g.set_time("s", end="e", open_end=dt.datetime(9999, 12, 31))
        g.set_time("s", end="e", open_end=dt.datetime(9999, 12, 31, tzinfo=UTC))

    def test_an_inclusive_end_at_the_last_date(self):
        with pytest.raises(ValueError, match=r"edge 2's 'end' is datetime.date\(9999, 12, 31\), "):
            contracts(end_inclusive=True)
        g = graph(["A"], ["B"], s=[dt.datetime(2024, 1, 1)], e=[dt.datetime.max])
        with pytest.raises(ValueError, match="give set_time\\(\\) open_end="):
            g.set_time("s", end="e", end_inclusive="1us")


class TestTimeWarnings:
    def test_far_ends_warn_at_set_time(self):
        record = caught(lambda: contracts())
        assert [str(w.message) for w in record] == [
            "1 edge ends in the year 9000 or later (edge 2's 'end' is datetime.date(9999, 12, "
            "31)), which is almost never a real time; if such an end means that the span is "
            "still open, give set_time() open_end=datetime.date(9999, 12, 31)"
        ]
        assert record[0].filename == __file__
        assert caught(lambda: contracts(open_end=FAR)) == []

    def test_far_node_ends_warn(self):
        g = graph(["A", "B"], ["B", "C"], s=[D(2024, 1, 5), D(2024, 1, 6)])
        g.set_node_attrs("gone", {"A": FAR, "B": D(9000, 1, 1)})
        record = caught(lambda: g.set_time("s", node_time="born", node_end="gone"))
        (message,) = [str(w.message) for w in record if "9000" in str(w.message)]
        assert message.startswith("2 nodes' lifetimes end in the year 9000 or later (node 1's")
        assert "that the node still exists" in message

    def test_far_ends_warn_in_batches(self):
        later = {"start": D(2024, 6, 1), "end": FAR}
        g = contracts(open_end=D(9000, 1, 1))
        for call in (
            lambda: g.add_edge("Dee", "Bolt", auto_create_nodes=True, **later),
            lambda: g.add_edges([("Dee", "Acme")], auto_create_nodes=True, **later),
            lambda: g.upsert_edges(
                pl.DataFrame({"source": ["Eve"], "target": ["Bolt"], **later}),
                auto_create_nodes=True,
            ),
        ):
            n_edges = g.count_edges()
            record = caught(call)
            assert g.count_edges() == n_edges + 1
            assert len(record) == 1
            assert "1 edge ends in the year 9000 or later" in str(record[0].message)
            assert record[0].filename == __file__
        # Placeholders don't warn
        assert (
            caught(
                lambda: g.add_edge(
                    "Fay", "Bolt", start=D(2024, 1, 1), end=D(9000, 1, 1), auto_create_nodes=True
                )
            )
            == []
        )

    def test_numbers_in_another_unit(self):
        seconds = [1_700_000_000 + day * 86_400 for day in range(365)]
        g = graph(["A"] * 365, ["B"] * 365, t=seconds).set_time("t")
        record = caught(
            lambda: g.add_edges([("A", "C", {"t": 1_700_000_000_000})], auto_create_nodes=True)
        )
        assert len(record) == 1
        assert str(record[0].message).startswith(
            "the new edges' times (1700000000000 to 1700000000000) lie outside the range of the "
            "graph's (1700000000 to 1731449600) by more than 100 times its length"
        )
        assert record[0].filename == __file__
        # A backfill of the year before is fine, and so is a batch of one edge from add_edge()
        assert (
            caught(
                lambda: g.add_edges(
                    [("A", "D", {"t": 1_700_000_000 - 300 * 86_400})], auto_create_nodes=True
                )
            )
            == []
        )
        assert caught(lambda: g.add_edge("A", "E", t=10**15, auto_create_nodes=True)) == []
        # Floats are compared as numbers
        g = graph(["A", "B"], ["B", "C"], t=[0.5, 1.5]).set_time("t")
        record = caught(lambda: g.upsert_edges([("C", "D", {"t": 1000.0})], auto_create_nodes=True))
        assert "(1000.0 to 1000.0)" in str(record[0].message)

    def test_inner_calls_dont_warn(self):
        later = {"start": D(2024, 6, 1), "end": FAR}
        g = contracts(open_end=D(9000, 1, 1))
        record = caught(
            lambda: g.add_edges([("Dee", "Acme"), ("Eve", "Acme")], auto_create_nodes=True, **later)
        )
        assert [str(w.message)[:26] for w in record] == ["2 edges end in the year 90"]

    def test_nanoseconds_warn_when_read(self):
        ns = pl.Series([0, 1, 1500], dtype=pl.Int64)
        frame = pl.DataFrame(
            {
                "source": ["A", "B", "C"],
                "target": ["B", "C", "D"],
                "t": ns.cast(pl.Datetime("ns")),
                "d": ns.cast(pl.Duration("ns")),
            }
        )
        edges = frame.rename({"source": "from", "target": "to"})
        for call in (
            lambda: ec.Graph(edges_df=edges),
            lambda: ec.Graph().add_edges_from_df(frame),
            lambda: ec.Graph().add_edges_from_df(frame.to_pandas()),
            lambda: ec.Graph.from_events(frame.lazy(), "source", "target", time="t"),
        ):
            record = caught(call)
            assert [str(w.message)[:40] for w in record] == [
                "the 't' column has times finer than a mi",
                "the 'd' column has times finer than a mi",
            ]
            assert record[0].filename == __file__
        # Whole microseconds don't warn
        whole = edges.with_columns(
            t=(ns * 1000).cast(pl.Datetime("ns")), d=(ns * 1000).cast(pl.Duration("ns"))
        )
        assert caught(lambda: ec.Graph(edges_df=whole)) == []


class TestEndColumns:
    def test_upsert_edges_needs_the_end_column(self):
        g = contracts(open_end=FAR)
        frame = pl.DataFrame({"source": ["Dee"], "target": ["Acme"], "start": [D(2024, 5, 1)]})
        with pytest.raises(ValueError, match=r"no 'end' column; give it one, null for spans st"):
            g.upsert_edges(frame, auto_create_nodes=True)
        assert g.count_edges() == 3
        g.upsert_edges(frame.with_columns(end=pl.lit(None, pl.Date)), auto_create_nodes=True)
        assert edge_ids(g.time.at("2030-01-01")) == [2, 4]
        # A shared value gives every row one, and an edge given as a dict may leave it out
        g.upsert_edges(frame, end=D(2024, 6, 1), key=("source", "target", "start"))
        g.upsert_edges([("Eve", "Acme", {"start": D(2024, 5, 1)})], auto_create_nodes=True)
        assert edge_ids(g.time.at("2030-01-01")) == [2, 5]

    def test_upsert_nodes_needs_the_node_end_column(self):
        g = graph(["A"], ["B"], s=[D(2024, 1, 5)]).set_time(
            "s", node_time="born", node_end="gone", node_start_default="beginning"
        )
        frame = pl.DataFrame({"label": ["C"], "born": [D(2024, 1, 1)]})
        with pytest.raises(ValueError, match=r"nodes' lifetimes end at 'gone' .* no 'gone' col"):
            g.upsert_nodes(frame)
        g.upsert_nodes(frame.with_columns(gone=pl.lit(None, pl.Date)))
        assert "C" in labels(g)

    def test_no_end_configured(self):
        g = graph(["A"], ["B"], s=[1]).set_time("s")
        g.upsert_edges(
            pl.DataFrame({"source": ["B"], "target": ["C"], "s": [2]}), auto_create_nodes=True
        )
        assert g.count_edges() == 2


def labels_of(arrivals):
    return arrivals["label"].to_list()


class TestWindows:
    def month_edges(self):
        times = [
            dt.datetime(2024, 1, 15, 12),
            dt.datetime(2024, 1, 31, 23, 59, 59),
            dt.datetime(2024, 2, 1, 0, 0),  # midnight, the next month's first instant
            dt.datetime(2024, 4, 2),
        ]
        return graph(["A", "B", "C", "D"], ["B", "C", "D", "A"], t=times).set_time("t")

    def test_month_boundary_at_midnight(self):
        w = self.month_edges().time.windows(every="1mo")
        assert isinstance(w, TimeWindows)
        assert len(w) == 4  # March is empty but kept
        rows = [(ws, we, edge_ids(sub)) for ws, we, sub in w]
        assert rows == [
            (dt.datetime(2024, 1, 1), dt.datetime(2024, 2, 1), [1, 2]),
            (dt.datetime(2024, 2, 1), dt.datetime(2024, 3, 1), [3]),
            (dt.datetime(2024, 3, 1), dt.datetime(2024, 4, 1), []),
            (dt.datetime(2024, 4, 1), dt.datetime(2024, 5, 1), [4]),
        ]

    def test_metrics(self):
        frame = (
            self.month_edges()
            .time.windows(every="1mo")
            .metrics("count_edges", "count_nodes", density=lambda sub: sub.density())
        )
        assert frame.columns == ["start", "end", "count_edges", "count_nodes", "density"]
        assert frame.schema["start"] == pl.Datetime("us")
        assert frame["count_edges"].to_list() == [2, 1, 0, 1]
        assert frame["count_nodes"].to_list() == [3, 2, 0, 2]

    def test_a_failing_metric_gives_null_unless_raise(self):
        def broken(sub):
            if sub.count_edges() == 0:
                raise RuntimeError("empty")
            return 1

        w = self.month_edges().time.windows(every="1mo")
        with pytest.warns(UserWarning, match=r"'broken' raised RuntimeError\('empty'\) on 1 of 4"):
            assert w.metrics(broken)["broken"].to_list() == [1, 1, None, 1]
        with pytest.raises(RuntimeError, match="empty"):
            w.metrics(broken, errors="raise")

    def test_a_method_failing_gives_null_without_a_warning(self):
        w = self.month_edges().time.windows(every="1mo")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            frame = w.metrics(path=lambda sub: sub.shortest_path_length("A", "B"))
        assert frame["path"].null_count() > 0
        with pytest.raises(NodeNotFoundError):
            w.metrics(path=lambda sub: sub.shortest_path_length("A", "B"), errors="raise")

    def test_metric_names(self):
        w = self.month_edges().time.windows(every="1mo")
        with pytest.raises(ValueError, match="'no_such_metric' isn't a Graph method"):
            w.metrics("no_such_metric")
        with pytest.raises(ValueError, match="give a lambda a column name"):
            w.metrics(lambda sub: 1)
        with pytest.raises(ValueError, match="used twice"):
            w.metrics("count_edges", count_edges=lambda sub: 1)
        with pytest.raises(ValueError, match="used twice"):
            w.metrics(start=lambda sub: 1)
        with pytest.raises(ValueError, match="errors= must be"):
            w.metrics("count_edges", errors="ignore")
        with pytest.raises(ValueError, match=r"assortativity\(\) needs attribute=; give it as"):
            w.metrics("assortativity")

    def test_aware_windows_follow_the_zone(self):
        tz = ZoneInfo("America/Toronto")
        # DST starts on 10 March 2024 in Toronto; days still start at midnight
        times = [dt.datetime(2024, 3, 9, 12, tzinfo=tz), dt.datetime(2024, 3, 11, 12, tzinfo=tz)]
        g = graph(["A", "B"], ["B", "C"], t=times).set_time("t")
        frame = g.time.windows(every="1d").metrics("count_edges")
        assert frame["start"].to_list() == [dt.datetime(2024, 3, d, tzinfo=tz) for d in (9, 10, 11)]
        assert frame["count_edges"].to_list() == [1, 0, 1]
        assert frame.schema["start"] == pl.Datetime("us", "America/Toronto")

    def test_period_offset_and_cumulative(self):
        g = graph(["A", "B", "C", "D"], ["B", "C", "D", "A"], t=[0, 3, 5, 9]).set_time("t")
        sliding = g.time.windows(every=2, period=4).metrics("count_edges")
        assert sliding["start"].to_list() == [0, 2, 4, 6, 8]
        assert sliding["end"].to_list() == [4, 6, 8, 10, 12]
        assert sliding["count_edges"].to_list() == [2, 2, 1, 1, 1]
        shifted = g.time.windows(every=4, offset=1)
        assert [(ws, we) for ws, we, _ in shifted] == [(-3, 1), (1, 5), (5, 9), (9, 13)]
        growing = g.time.windows(every=4, cumulative=True).metrics("count_edges")
        assert growing["start"].to_list() == [0, 0, 0]
        assert growing["end"].to_list() == [4, 8, 12]
        assert growing["count_edges"].to_list() == [2, 3, 4]

    def test_start_and_end(self):
        g = calls()
        frame = g.time.windows(every="1d", start="2024-01-02", end="2024-01-04").metrics(
            "count_edges"
        )
        assert frame["start"].to_list() == [D(2024, 1, 2), D(2024, 1, 3)]
        assert frame["count_edges"].to_list() == [1, 1]

    def test_spans_extend_the_windows(self):
        g = graph(["A"], ["B"], s=[1], e=[25]).set_time("s", end="e")
        assert len(g.time.windows(every=10)) == 3

    def test_durations(self):
        g = graph(
            ["A", "B"], ["B", "C"], t=[dt.timedelta(minutes=5), dt.timedelta(minutes=50)]
        ).set_time("t")
        frame = g.time.windows(every="30m").metrics("count_edges")
        assert frame["start"].to_list() == [dt.timedelta(0), dt.timedelta(minutes=30)]
        assert frame.schema["start"] == pl.Duration("us")
        assert frame["count_edges"].to_list() == [1, 1]

    def test_length_checks(self):
        with pytest.raises(ValueError, match="isn't a whole number of days"):
            calls().time.windows(every="12h")
        with pytest.raises(TypeError, match="must be a timedelta or a duration string"):
            calls().time.windows(every=1)
        with pytest.raises(TypeError, match="must be a number"):
            graph(["A"], ["B"], t=[1]).set_time("t").time.windows(every="1mo")
        with pytest.raises(ValueError, match="must be positive"):
            graph(["A"], ["B"], t=[1]).set_time("t").time.windows(every=0)
        with pytest.raises(ValueError, match="must be positive"):
            calls().time.windows(every="-1d")
        with pytest.raises(ValueError, match="isn't a duration string"):
            calls().time.windows(every="1 day")
        g = graph(["A"], ["B"], t=[dt.timedelta(1)]).set_time("t")
        with pytest.raises(ValueError, match="calendar unit"):
            g.time.windows(every="1mo")
        with pytest.raises(ValueError, match="nodes= must be one of"):
            calls().time.windows(every="1d", nodes="some")

    def test_timedelta_lengths_on_datetimes(self):
        frame = self.month_edges().time.windows(every=dt.timedelta(days=30)).metrics("count_edges")
        assert frame["count_edges"].sum() == 4

    def test_too_many_windows(self):
        year = [dt.datetime(2024, 1, 1), dt.datetime(2025, 1, 1)]
        for g, every, options in (
            (graph(["A", "B"], ["B", "C"], t=[0, 10**12]).set_time("t"), 1, {}),
            (graph(["A"], ["B"], t=[0]).set_time("t"), 0.5, {"end": 10**9}),
            (graph(["A", "B"], ["B", "C"], t=year).set_time("t"), "1s", {}),
        ):
            with pytest.raises(ValueError, match=r"windows\(\) would give about [\d,]+ windows"):
                g.time.windows(every=every, **options)
        assert len(graph(["A"], ["B"], t=year[:1]).set_time("t").time.windows("1s")) == 1

    def test_windows_near_the_last_date(self):
        g = graph(["A", "B"], ["B", "C"], t=[D(1, 1, 1), D(9000, 1, 1)]).set_time("t")
        assert len(g.time.windows(every="1mo")) == 8999 * 12 + 1
        spans = graph(["A"], ["B"], s=[D(9990, 1, 1)], e=[D(9999, 12, 31)])
        caught(lambda: spans.set_time("s", end="e"))
        with pytest.raises(ValueError, match="would end after the year 9999"):
            spans.time.windows(every="1y")


class TestJourneys:
    def test_the_impossible_path(self):
        g = calls()
        frame = g.time.earliest_arrival("A")
        assert frame.columns == ["id", "label", "arrival", "hops", "via"]
        assert frame.select("label", "arrival", "hops", "via").rows() == [
            ("A", None, 0, None),
            ("B", D(2024, 1, 2), 1, 1),
            ("D", D(2024, 1, 3), 2, 3),
        ]
        assert g.shortest_path_length("A", "C") == 2
        assert g.time.path("A", "C").height == 0
        assert g.time.path("A", "D")["edge"].to_list() == [1, 3]

    def test_strict_by_default_for_events(self):
        g = graph(["A", "B"], ["B", "C"], t=[1, 1]).set_time("t")
        assert g.time.earliest_arrival("A")["label"].to_list() == ["A", "B"]
        assert g.time.earliest_arrival("A", strict=False)["label"].to_list() == ["A", "B", "C"]

    def test_transit_is_non_strict_and_waits(self):
        # a trip U -> V -> W with no dwell at V, and a later direct train
        g = graph(
            ["U", "V", "V", "U"], ["V", "W", "W", "W"], dep=[0, 10, 14, 5], arr=[10, 20, 22, 30]
        ).set_time("dep", end="arr", span="transit")
        assert g.time.path("U", "W")["edge"].to_list() == [1, 2]
        missed = g.time.path("U", "W", min_wait=3)
        assert missed.rows() == [(1, 1, 2, 0, 10), (3, 2, 3, 14, 22)]
        assert g.time.path("U", "W", strict=True)["arrival"].to_list() == [10, 22]
        assert g.time.path("U", "W", min_wait=5)["edge"].to_list() == [4]
        assert g.time.path("U", "W", min_wait=5, deadline=29).height == 0
        assert g.time.path("U", "W", start=1)["edge"].to_list() == [4]

    def test_max_wait(self):
        # A -> B at 1; B -> C at 5 and at 2; with max_wait=2 only the one at 2 is caught
        g = graph(["A", "B", "B"], ["B", "C", "C"], t=[1, 5, 2]).set_time("t")
        assert g.time.earliest_arrival("A", max_wait=2).filter(label="C")["via"].item() == 3
        g2 = graph(["A", "B"], ["B", "C"], t=[1, 5]).set_time("t")
        assert "C" not in g2.time.earliest_arrival("A", max_wait=2)["label"].to_list()
        assert "C" in g2.time.earliest_arrival("A", max_wait=4)["label"].to_list()
        with pytest.raises(ValueError, match="max_wait= can't be less than min_wait="):
            g2.time.earliest_arrival("A", min_wait=3, max_wait=2)
        with pytest.raises(ValueError, match="can't be negative"):
            g2.time.earliest_arrival("A", min_wait=-1)

    def test_a_deadline_before_the_start(self):
        g = graph(["A", "B"], ["B", "C"], t=[1, 5]).set_time("t")
        for search in (g.time.earliest_arrival, g.time.latest_departure):
            with pytest.raises(ValueError, match="deadline= can't be before start="):
                search("A", start=5, deadline=1)
        with pytest.raises(ValueError, match="deadline= can't be before start="):
            g.time.path("A", "C", start=5, deadline=1)
        assert g.time.earliest_arrival("A", start=5, deadline=5)["label"].to_list() == ["A"]
        days = graph(["A"], ["B"], t=[dt.date(2024, 1, 2)]).set_time("t")
        with pytest.raises(ValueError, match="deadline= can't be before start="):
            days.time.earliest_arrival("A", start=dt.date(2024, 1, 3), deadline=dt.date(2024, 1, 1))

    def test_a_later_arrival_can_be_what_max_wait_needs(self):
        # B is reached at 1 directly and at 4 through X; only the arrival at 4 is close enough
        # to B -> C at 6, so C's journey goes through X, though B's earliest arrival doesn't
        g = graph(["A", "A", "X", "B"], ["B", "X", "B", "C"], t=[1, 2, 4, 6]).set_time("t")
        frame = g.time.earliest_arrival("A", max_wait=3)
        assert frame.filter(label="B").select("arrival", "via").row(0) == (1, 1)
        assert frame.filter(label="C").select("arrival", "hops", "via").row(0) == (6, 3, 4)
        assert g.time.path("A", "C", max_wait=3)["edge"].to_list() == [2, 3, 4]

    def test_start_and_deadline(self):
        g = calls()
        assert g.time.earliest_arrival("B", start="2024-01-02")["label"].to_list() == ["B", "D"]
        first = g.time.earliest_arrival("B", start="2024-01-02").row(0, named=True)
        assert first["arrival"] == D(2024, 1, 2) and first["hops"] == 0
        assert g.time.earliest_arrival("A", deadline="2024-01-02")["label"].to_list() == [
            "A",
            "B",
        ]

    def test_undirected_edges_go_either_way(self):
        g = graph(["B", "C"], ["A", "B"], directed=False, t=[1, 2]).set_time("t")
        assert g.time.path("A", "C")["edge"].to_list() == [1, 2]
        assert g.time.path("C", "A").height == 0  # C - B at 2 comes after B - A at 1

    def test_ties_go_to_fewer_hops_then_the_smaller_edge(self):
        g = graph(["A", "A", "B", "A"], ["C", "B", "C", "C"], t=[3, 1, 3, 3]).set_time("t")
        assert g.time.earliest_arrival("A").filter(label="C")["via"].item() == 1
        assert g.time.path("A", "C")["edge"].to_list() == [1]

    def test_datetimes(self):
        tz = ZoneInfo("Europe/Paris")
        times = [dt.datetime(2024, 5, 1, 9, tzinfo=tz), dt.datetime(2024, 5, 1, 10, tzinfo=tz)]
        g = graph(["A", "B"], ["B", "C"], t=times).set_time("t")
        frame = g.time.earliest_arrival("A", start="2024-05-01", max_wait="2h")
        assert frame.schema["arrival"] == pl.Datetime("us", "Europe/Paris")
        assert frame["arrival"].to_list()[0] == dt.datetime(2024, 5, 1, tzinfo=tz)
        assert frame["arrival"].to_list()[-1] == times[1]
        assert g.time.earliest_arrival("A", max_wait="30m").height == 2
        with pytest.raises(ValueError, match="calendar unit"):
            g.time.earliest_arrival("A", max_wait="1mo")

    def test_errors(self):
        g = calls()
        with pytest.raises(NodeNotFoundError):
            g.time.earliest_arrival("Z")
        with pytest.raises(ValueError, match="objective= must be one of"):
            g.time.path("A", "D", objective="soonest")
        assert g.time.path("A", "A").height == 0
        assert g.time.path("A", "A").schema["departure"] == pl.Date
        spans = graph(["A"], ["B"], s=[1], e=[3]).set_time("s", end="e")
        with pytest.raises(NotImplementedError, match="presence spans"):
            spans.time.earliest_arrival("A", max_wait=1)
        assert spans.time.earliest_arrival("A").height == 2

    def test_open_spans_end_at_the_last_stage(self):
        # A -> B from a and B -> C from b, both open: with a wait of 3 stages, C can't be
        # reached, and with none, both can be left as late as c
        g = graph(["A", "B"], ["B", "C"], s=["a", "b"], e=[None, "c"])
        g.set_edge_attrs("e", {2: None})
        g.set_time("s", end="e", order=["a", "b", "c"])
        assert g.time.earliest_arrival("A", min_wait=3)["label"].to_list() == ["A", "B"]
        assert g.time.path("A", "C", min_wait=3).height == 0
        assert g.time.path("A", "C", objective="latest", min_wait=3).height == 0
        assert g.time.latest_departure("C", min_wait=3)["label"].to_list() == ["C", "B"]
        frame = g.time.latest_departure("C")
        assert frame.select("label", "departure").rows() == [("C", None), ("B", "c"), ("A", "c")]
        latest = g.time.path("A", "C", objective="latest")
        assert latest.select("departure", "arrival").rows() == [("c", "c"), ("c", "c")]


# --- Property tests ---------------------------------------------------------------------------
# (journeys are checked against a brute-force oracle in test_journeys.py)


@st.composite
def temporal_cases(draw):
    n = draw(st.integers(2, 5))
    nodes = [f"n{i}" for i in range(n)]
    m = draw(st.integers(1, 7))
    frm = draw(st.lists(st.sampled_from(nodes), min_size=m, max_size=m))
    to = draw(st.lists(st.sampled_from(nodes), min_size=m, max_size=m))
    starts = draw(st.lists(st.integers(0, 6), min_size=m, max_size=m))
    transit = draw(st.booleans())
    lengths = draw(st.lists(st.integers(0, 3), min_size=m, max_size=m)) if transit else None
    options = {
        "directed": draw(st.booleans()),
        "strict": draw(st.sampled_from([None, True, False])),
        "min_wait": draw(st.sampled_from([None, 0, 1, 2])),
        "max_wait": draw(st.sampled_from([None, None, 0, 1, 3])),
        "start": draw(st.sampled_from([None, 0, 2])),
        "deadline": draw(st.sampled_from([None, 4, 8])),
        "source": draw(st.sampled_from(sorted(set(frm) | set(to)))),
    }
    if options["min_wait"] is not None and options["max_wait"] is not None:
        if options["max_wait"] < options["min_wait"]:
            options["max_wait"] = options["min_wait"]
    return frm, to, starts, lengths, options


def build(frm, to, starts, lengths, directed):
    columns = {"t": starts}
    if lengths is not None:
        columns["end"] = [s + d for s, d in zip(starts, lengths)]
    g = graph(frm, to, directed=directed, **columns)
    if lengths is None:
        g.set_time("t")
    else:
        g.set_time("t", end="end", span="transit")
    return g


@settings(max_examples=150, deadline=None)
@given(
    st.lists(st.integers(0, 30), min_size=1, max_size=12),
    st.integers(1, 9),
    st.integers(-5, 5),
)
def test_tumbling_windows_partition_the_events(times, every, offset):
    n = len(times)
    g = graph([f"a{i}" for i in range(n)], [f"b{i}" for i in range(n)], t=times).set_time("t")
    seen = []
    previous_end = None
    for ws, we, sub in g.time.windows(every=every, offset=offset):
        assert we - ws == every
        assert previous_end is None or ws == previous_end
        previous_end = we
        seen += edge_ids(sub)
    assert sorted(seen) == edge_ids(g)


@settings(max_examples=100, deadline=None)
@given(
    st.lists(st.tuples(st.integers(0, 20), st.integers(0, 6)), min_size=1, max_size=10),
    st.integers(1, 7),
)
def test_windows_cover_every_span_and_until_grows(spans, every):
    n = len(spans)
    starts = [s for s, _ in spans]
    ends = [s + d for s, d in spans]
    g = graph([f"a{i}" for i in range(n)], [f"b{i}" for i in range(n)], s=starts, e=ends).set_time(
        "s", end="e"
    )
    covered = set()
    for _, _, sub in g.time.windows(every=every):
        covered.update(edge_ids(sub))
    assert covered == set(edge_ids(g))
    previous = set()
    for t in range(0, 28):
        now = set(edge_ids(g.time.until(t)))
        assert previous <= now
        previous = now
    assert previous == set(edge_ids(g))


def test_windows_metrics_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        calls().time.windows(every="1d").metrics("density", "diameter")


@settings(max_examples=150, deadline=None)
@given(
    st.lists(st.tuples(st.integers(0, 5), st.integers(0, 3)), min_size=1, max_size=8),
    st.integers(0, 8),
    st.integers(0, 8),
    st.sampled_from(["left", "right", "both", "none"]),
    st.integers(1, 4),
)
def test_stages_match_integer_time(spans, a, b, closed, every):
    # Stage i is integer time i, and a span's last stage L ends at L + 1
    stages = [f"stage{i}" for i in range(9)]
    n = len(spans)
    frm, to = [f"a{i}" for i in range(n)], [f"b{i}" for i in range(n)]
    starts = [s for s, _ in spans]
    lasts = [s + d for s, d in spans]
    ordinal = graph(frm, to, s=[stages[s] for s in starts], e=[stages[e] for e in lasts])
    ordinal.set_time("s", end="e", order=stages)
    integer = graph(frm, to, s=starts, e=[e + 1 for e in lasts]).set_time("s", end="e")
    lo, hi = min(a, b), max(a, b)
    view = ordinal.time.window(stages[lo], stages[hi], closed=closed)
    assert edge_ids(view) == edge_ids(integer.time.window(lo, hi, closed=closed))
    assert edge_ids(ordinal.time.at(stages[a])) == edge_ids(integer.time.at(a))
    # The windows tile the stages, each holding what the integer window over its stages does
    position = stages.index
    covered = []
    for first, last, sub in ordinal.time.windows(every=every):
        covered += range(position(first), position(last) + 1)
        expected = integer.time.window(position(first), position(last) + 1)
        assert edge_ids(sub) == edge_ids(expected)
    assert covered == list(range(9))


@settings(max_examples=150, deadline=None)
@given(
    st.lists(st.tuples(st.integers(0, 5), st.integers(0, 3)), min_size=1, max_size=8),
    st.integers(0, 9),
    st.sampled_from(["int", "date", "datetime"]),
)
def test_inclusive_ends_match_ends_one_unit_on(spans, t, kind):
    # An inclusive end L is the exclusive end L + 1 unit (a second, for datetimes)
    unit = {"int": 1, "date": dt.timedelta(days=1), "datetime": dt.timedelta(seconds=1)}[kind]
    origin = {"int": 0, "date": D(2024, 1, 1), "datetime": dt.datetime(2024, 1, 1)}[kind]
    n = len(spans)
    frm, to = [f"a{i}" for i in range(n)], [f"b{i}" for i in range(n)]
    starts = [origin + s * unit for s, _ in spans]
    lasts = [origin + (s + d) * unit for s, d in spans]
    inclusive = graph(frm, to, s=starts, e=lasts)
    inclusive.set_time("s", end="e", end_inclusive=True if kind != "datetime" else "1s")
    exclusive = graph(frm, to, s=starts, e=[e + unit for e in lasts]).set_time("s", end="e")
    at = origin + t * unit
    assert edge_ids(inclusive.time.at(at)) == edge_ids(exclusive.time.at(at))
    assert edge_ids(inclusive.time.until(at)) == edge_ids(exclusive.time.until(at))


@settings(max_examples=200, deadline=None)
@given(temporal_cases())
def test_journeys_over_stages_match_integer_time(case):
    # A transit span over stages arrives at its last stage, as an integer one at its end
    frm, to, starts, lengths, opts = case
    stages = [f"stage{i}" for i in range(10)]
    columns = {"t": [stages[s] for s in starts]}
    if lengths is not None:
        columns["end"] = [stages[s + d] for s, d in zip(starts, lengths)]
    ordinal = graph(frm, to, directed=opts["directed"], **columns)
    if lengths is None:
        ordinal.set_time("t", order=stages)
    else:
        ordinal.set_time("t", end="end", span="transit", order=stages)
    integer = build(frm, to, starts, lengths, opts["directed"])
    strict = bool(opts["strict"])  # stages are non-strict by default
    kwargs = {"strict": strict, "min_wait": opts["min_wait"], "max_wait": opts["max_wait"]}
    for name in ("start", "deadline"):
        if opts[name] is not None:
            kwargs[name] = opts[name]
    expected = integer.time.earliest_arrival(opts["source"], **kwargs)
    for name in ("start", "deadline"):
        if name in kwargs:
            kwargs[name] = stages[kwargs[name]]
    got = ordinal.time.earliest_arrival(opts["source"], **kwargs)
    arrivals = [None if s is None else stages.index(s) for s in got["arrival"]]
    assert arrivals == expected["arrival"].to_list()
    assert got.drop("arrival").equals(expected.drop("arrival"))


def outside_lifetime(start, end, born, died):
    """The brute-force test of a violation: an edge from start to end (end equal to start for
    an event, None for an open span) outside a node's lifetime from born to died."""
    if born is not None and start < born:
        return True
    if died is None:
        return False
    if end == start:
        return start >= died
    return end is None or end > died


@st.composite
def lifetime_cases(draw):
    n = draw(st.integers(2, 5))
    born = draw(st.lists(st.none() | st.integers(0, 8), min_size=n, max_size=n))
    died = [
        None if b is None or not draw(st.booleans()) else b + draw(st.integers(0, 6)) for b in born
    ]
    pairs = st.tuples(st.integers(0, n - 1), st.integers(0, n - 1))
    edges = draw(st.lists(pairs, min_size=1, max_size=8))
    starts = draw(st.lists(st.integers(0, 12), min_size=len(edges), max_size=len(edges)))
    ends = [draw(st.sampled_from([s, None, s + draw(st.integers(1, 4))])) for s in starts]
    return born, died, edges, starts, ends


def lifetime_graph(born, died, edges, **columns):
    """Nodes N0, N1, ... with `born` and `died`, and edges between them by position."""
    nodes = pl.DataFrame(
        {"id": [f"N{i}" for i in range(len(born))], "born": born, "died": died},
        schema_overrides={"born": pl.Int64, "died": pl.Int64},
    )
    frame = pl.DataFrame(
        {"from": [f"N{a}" for a, _ in edges], "to": [f"N{b}" for _, b in edges], **columns}
    )
    return ec.Graph(nodes_df=nodes, edges_df=frame, directed=True)


@settings(max_examples=200, deadline=None)
@given(lifetime_cases())
def test_violations_match_brute_force(case):
    born, died, edges, starts, ends = case
    g = lifetime_graph(born, died, edges, s=starts, e=ends)
    expected = {}
    for k, ((a, b), s, e) in enumerate(zip(edges, starts, ends), start=1):
        which = [
            name
            for name, node in (("source", a), ("target", b))
            if outside_lifetime(s, e, born[node], died[node])
        ]
        if which:
            expected[k] = "both" if len(which) == 2 else which[0]
    options = {"end": "e", "node_time": "born", "node_end": "died"}
    if expected:
        first = min(expected)
        with pytest.raises(ValueError, match=f"^edge {first} .* is outside the lifetime"):
            g.set_time("s", violations="raise", **options)
        assert not has_time(g)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            g.set_time("s", **options)
        except ValueError as err:
            # A node with an end must start (at its first edge, without a declared start)
            # before it
            assert "before it starts" in str(err)
            return
    frame = g.time.violations()
    assert dict(zip(frame["id"].to_list(), frame["outside"].to_list())) == expected
    if not expected:
        g.set_time("s", violations="raise", **options)


@settings(max_examples=150, deadline=None)
@given(
    lifetime_cases(),
    st.sampled_from(["source", "target", "later"]),
    st.lists(st.tuples(st.integers(0, 4), st.none() | st.integers(0, 12)), min_size=1, max_size=6),
)
def test_dated_times_follow_the_nodes(case, derive, writes):
    born, _, edges, _, _ = case
    born = list(born)
    g = lifetime_graph(born, [None] * len(born), edges)
    if all(b is None for b in born):
        born[0] = 0
        g.set_node_attrs("born", {"N0": 0})

    def dated():
        out = {}
        for k, (a, b) in enumerate(edges, start=1):
            ends = {"source": [born[a]], "target": [born[b]], "later": [born[a], born[b]]}
            if all(t is not None for t in ends[derive]):
                out[k] = max(ends[derive])
        return out

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            g.set_time(node_time="born", edge_time_from=derive)
        except ValueError as err:
            assert "no edge has" in str(err) and not dated()
            return
    assert g.get_edge_attrs("born") == dated()
    for node, year in writes:
        if node >= len(born):
            continue
        g.set_node_attrs("born", {f"N{node}": year})
        born[node] = year
        assert g.get_edge_attrs("born") == dated()
        assert set(g.time.untimed()) == set(range(1, len(edges) + 1)) - set(dated())
        frame = g.time.violations()
        expected = [
            k
            for k, t in dated().items()
            if any(outside_lifetime(t, t, born[n], None) for n in edges[k - 1])
        ]
        assert frame["id"].to_list() == expected


@settings(max_examples=150, deadline=None)
@given(
    lifetime_cases(),
    st.lists(
        st.tuples(
            st.sampled_from(["born", "died", "s", "e"]),
            st.integers(0, 7),
            st.none() | st.integers(0, 14),
        ),
        min_size=1,
        max_size=8,
    ),
)
def test_raise_keeps_the_graph_free_of_violations(case, writes):
    born, died, edges, starts, ends = case
    g = lifetime_graph(born, died, edges, s=starts, e=ends)
    options = {"end": "e", "node_time": "born", "node_end": "died", "violations": "raise"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            g.set_time("s", **options)
        except ValueError:
            return

    def state():
        return [
            g.get_node_attrs(k) if k in ("born", "died") else g.get_edge_attrs(k)
            for k in ("born", "died", "s", "e")
        ]

    for key, which, value in writes:
        before = state()
        try:
            if key in ("born", "died"):
                if which >= len(born):
                    continue
                g.set_node_attrs(key, {f"N{which}": value})
            else:
                if which >= len(edges) or (key == "s" and value is None):
                    continue
                g.set_edge_attrs(key, {which + 1: value})
        except ValueError as err:
            message = str(err)
            assert "is outside the lifetime" in message or "before it starts" in message
            assert state() == before
        assert g.time.violations().height == 0
