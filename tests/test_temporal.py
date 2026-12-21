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
        assert w.metrics(broken)["broken"].to_list() == [1, 1, None, 1]
        with pytest.raises(RuntimeError, match="empty"):
            w.metrics(broken, errors="raise")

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
        with pytest.raises(NotImplementedError, match="isn't available yet"):
            g.time.path("A", "D", objective="fastest")
        assert g.time.path("A", "A").height == 0
        assert g.time.path("A", "A").schema["departure"] == pl.Date
        spans = graph(["A"], ["B"], s=[1], e=[3]).set_time("s", end="e")
        with pytest.raises(NotImplementedError, match="presence spans"):
            spans.time.earliest_arrival("A")
        # zero-length spans are events, which journeys can use
        events = graph(["A"], ["B"], s=[1], e=[1]).set_time("s", end="e")
        assert events.time.earliest_arrival("A").height == 2


# --- The brute-force oracle -------------------------------------------------------------------


def all_hops(rows, directed):
    """(edge, tail, head, departure, arrival) for each way each edge can be crossed."""
    hops = []
    for eid, u, v, s, e in rows:
        hops.append((eid, u, v, s, e))
        if not directed and u != v:
            hops.append((eid, v, u, s, e))
    return hops


def can_leave(dep, arr, at, start, deadline, strict, min_wait, max_wait):
    if deadline is not None and arr > deadline:
        return False
    if at is None:  # the source
        return start is None or dep >= start
    if dep < at or (strict and dep == at):
        return False
    wait = dep - at
    return (min_wait is None or wait >= min_wait) and (max_wait is None or wait <= max_wait)


def brute_force(rows, directed, source, start, deadline, strict, min_wait, max_wait):
    """Each node's (arrival, hops, last edge), minimized in that order over every journey.

    Journeys that cross an edge twice the same way are left out: they repeat a (node, arrival)
    state, and cutting out the loop between them gives a journey that's no worse.
    """
    hops = all_hops(rows, directed)
    best = {}

    def extend(node, at, used, n):
        for hop in hops:
            eid, u, v, dep, arr = hop
            if u != node or hop in used:
                continue
            if not can_leave(dep, arr, at, start, deadline, strict, min_wait, max_wait):
                continue
            key = (arr, n + 1, eid)
            if v not in best or key < best[v]:
                best[v] = key
            extend(v, arr, used | {hop}, n + 1)

    extend(source, None, frozenset(), 0)
    best.pop(source, None)
    return best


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
    df = g.get_edge_df()
    ends = df["end"] if lengths is not None else df["t"]
    rows = list(zip(df["id"], df["source"], df["target"], df["t"], ends))
    return g, rows


def check_journey(path, rows, source, target, opts, strict):
    """The path is a journey from source to target that respects time and the options."""
    by_id = {r[0]: r for r in rows}
    at, node = None, source
    for edge, tail, head, dep, arr in path.rows():
        eid, u, v, s, e = by_id[edge]
        if opts["directed"]:
            assert (tail, head) == (u, v)
        else:
            assert {tail, head} == {u, v}
        assert (dep, arr) == (s, e)
        assert tail == node
        assert can_leave(
            dep,
            arr,
            at,
            opts["start"],
            opts["deadline"],
            strict,
            opts["min_wait"],
            opts["max_wait"],
        )
        at, node = arr, head
    assert node == target


@settings(max_examples=400, deadline=None)
@given(temporal_cases())
def test_earliest_arrival_matches_brute_force(case):
    frm, to, starts, lengths, opts = case
    g, rows = build(frm, to, starts, lengths, opts["directed"])
    source = g.get_id_from_label(opts["source"])
    strict = opts["strict"] if opts["strict"] is not None else lengths is None
    kwargs = {k: opts[k] for k in ("start", "deadline", "strict", "min_wait", "max_wait")}
    frame = g.time.earliest_arrival(opts["source"], **kwargs)
    got = {r["id"]: (r["arrival"], r["hops"], r["via"]) for r in frame.iter_rows(named=True)}
    assert got.pop(source) == (opts["start"], 0, None)
    expected = brute_force(
        rows,
        opts["directed"],
        source,
        opts["start"],
        opts["deadline"],
        strict,
        opts["min_wait"],
        opts["max_wait"],
    )
    assert {v: a for v, (a, _, _) in got.items()} == {v: a for v, (a, _, _) in expected.items()}

    if opts["max_wait"] is not None:
        # the fewest hops among the earliest journeys, then the smallest last edge
        assert got == expected
    else:
        # the via edges form a tree: each node's hops and via follow from its tail's
        arrival = {v: a for v, (a, _, _) in got.items()}
        hops = {v: h for v, (_, h, _) in got.items()}
        arrival[source], hops[source] = None, 0
        for v, (a, h, via) in got.items():
            candidates = []
            for eid, u, w, dep, arr in all_hops(rows, opts["directed"]):
                if w != v or u == v or u not in arrival or arr != a:
                    continue
                if can_leave(
                    dep,
                    arr,
                    arrival[u],
                    opts["start"],
                    opts["deadline"],
                    strict,
                    opts["min_wait"],
                    None,
                ):
                    candidates.append((hops[u] + 1, eid))
            assert (h, via) == min(candidates)

    for v, (a, h, via) in got.items():
        path = g.time.path(opts["source"], v, **kwargs)
        assert path.height == h
        assert path["arrival"].to_list()[-1] == a
        assert path["edge"].to_list()[-1] == via
        check_journey(path, rows, source, v, opts, strict)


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
