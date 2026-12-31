"""The times between events (`inter_event_times()`), how bursty they are (`burstiness()`), and
splits of the edges in order of time for training and testing (`split()`)."""

import datetime as dt
import math
import random
import statistics
import warnings

import edgecase as ec
import polars as pl
import pytest
from edgecase.temporal import TemporalSplit

STAGES = ["embryo", "larva", "pupa", "adult"]


def graph(frm, to, directed=True, nodes=None, **columns):
    edges = pl.DataFrame({"source": frm, "target": to, **columns})
    return ec.Graph(nodes_df=nodes, edges_df=edges, directed=directed)


def messages():
    """The docstring's messages: Ann busy early and late, Bo in between."""
    return graph(
        ["ann", "ann", "ann", "bo", "ann", "bo"],
        ["bo", "cy", "bo", "cy", "bo", "ann"],
        t=[1, 2, 3, 10, 20, 21],
    ).set_time("t")


def posts(times, who="ann"):
    """A graph of `who`'s posts to a chat at `times`."""
    return graph([who] * len(times), ["chat"] * len(times), t=times).set_time("t")


def by_label(frame, column):
    return {label: rows[column].to_list() for (label,), rows in frame.group_by("label")}


def kim_jo(gaps):
    """The burstiness of `gaps`, corrected for their number, from Kim and Jo (2016)."""
    n, r = len(gaps), statistics.pstdev(gaps) / statistics.mean(gaps)
    return (math.sqrt(n + 1) * r - math.sqrt(n - 1)) / (
        (math.sqrt(n + 1) - 2) * r + math.sqrt(n - 1)
    )


def ratings():
    """The split docstring's ratings: u4 rates nothing before day 6."""
    return graph(
        ["u1", "u2", "u1", "u3", "u2", "u4", "u3", "u4"],
        ["Alien", "Brazil", "Clue", "Alien", "Alien", "Alien", "Brazil", "Clue"],
        day=[1, 2, 3, 4, 5, 6, 7, 8],
    ).set_time("day")


def edge_days(part):
    return part.get_edge_df()["day"].to_list() if part.count_edges() else []


def nothing():
    """A view with time but no edges or nodes."""
    return graph(["A"], ["B"], t=[1]).set_time("t").time.window(5, 9)


class TestInterEventTimes:
    def test_the_gaps_of_each_node(self):
        g = messages()
        frame = g.time.inter_event_times()
        assert frame.columns == ["id", "label", "gap"]
        assert frame.schema["id"] == pl.Int64
        assert frame["label"].to_list() == ["ann"] * 4 + ["bo"] * 4 + ["cy"]
        assert frame["gap"].to_list() == [1, 1, 17, 1, 2, 7, 10, 1, 8]

    def test_a_loop_is_one_event(self):
        g = graph(["A", "A", "A"], ["A", "B", "A"], t=[1, 4, 9]).set_time("t")
        assert by_label(g.time.inter_event_times(), "gap") == {"A": [3, 5]}

    def test_pairs_are_directed_on_a_directed_graph(self):
        frame = messages().time.inter_event_times(by="pair", labels=True)
        assert frame.columns == ["source", "target", "gap"]
        assert frame.rows() == [("ann", "bo", 2), ("ann", "bo", 17)]

    def test_pairs_either_way_round_on_an_undirected_graph(self):
        g = graph(["A", "B", "A"], ["B", "A", "B"], directed=False, t=[1, 3, 8]).set_time("t")
        frame = g.time.inter_event_times(by="pair")
        a, b = g.get_id_from_label("A"), g.get_id_from_label("B")
        assert frame.rows() == [(min(a, b), max(a, b), 2), (min(a, b), max(a, b), 5)]

    def test_pairs_by_id(self):
        g = messages()
        frame = g.time.inter_event_times(by="pair")
        ann, bo = g.get_id_from_label("ann"), g.get_id_from_label("bo")
        assert frame.schema["source"] == pl.Int64
        assert frame.select("source", "target").unique().rows() == [(ann, bo)]

    def test_the_whole_graph(self):
        frame = messages().time.inter_event_times(by=None)
        assert frame.columns == ["gap"]
        assert frame["gap"].to_list() == [1, 1, 7, 10, 1]

    def test_events_at_once_give_a_zero_gap(self):
        g = graph(["A", "A", "A"], ["B", "C", "B"], t=[5, 5, 6]).set_time("t")
        assert by_label(g.time.inter_event_times(), "gap")["A"] == [0, 1]

    def test_datetimes_and_dates_give_durations(self):
        times = [dt.datetime(2024, 1, 1, 9), dt.datetime(2024, 1, 1, 11, 30)]
        g = graph(["A", "A"], ["B", "C"], t=times).set_time("t")
        frame = g.time.inter_event_times(by=None)
        assert frame.schema["gap"] == pl.Duration("us")
        assert frame["gap"].to_list() == [dt.timedelta(hours=2, minutes=30)]
        g = graph(["A", "A"], ["B", "C"], t=[dt.date(2024, 1, 1), dt.date(2024, 1, 8)])
        frame = g.set_time("t").time.inter_event_times(by=None)
        assert frame.schema["gap"] == pl.Duration("us")
        assert frame["gap"].to_list() == [dt.timedelta(days=7)]

    def test_zone_aware_datetimes(self):
        zone = dt.timezone(dt.timedelta(hours=2))
        times = [dt.datetime(2024, 1, 1, 9, tzinfo=zone), dt.datetime(2024, 1, 1, 10, tzinfo=zone)]
        g = graph(["A", "A"], ["B", "C"], t=times).set_time("t")
        assert g.time.inter_event_times(by=None)["gap"].to_list() == [dt.timedelta(hours=1)]

    def test_durations(self):
        times = [dt.timedelta(minutes=1), dt.timedelta(minutes=4)]
        g = graph(["A", "A"], ["B", "C"], t=times).set_time("t")
        frame = g.time.inter_event_times(by=None)
        assert frame["gap"].to_list() == [dt.timedelta(minutes=3)]

    def test_floats(self):
        g = graph(["A", "A"], ["B", "C"], t=[0.5, 2.0]).set_time("t")
        frame = g.time.inter_event_times(by=None)
        assert frame.schema["gap"] == pl.Float64
        assert frame["gap"].to_list() == [1.5]

    def test_stages_give_numbers_of_stages(self):
        g = graph(["A", "A", "A"], ["B", "C", "D"], t=["embryo", "pupa", "adult"]).set_time(
            "t", order=STAGES
        )
        frame = g.time.inter_event_times(by=None)
        assert frame.schema["gap"] == pl.Int64
        assert frame["gap"].to_list() == [2, 1]

    def test_spans_by_their_starts(self):
        g = graph(["A", "A"], ["B", "C"], start=[1, 4], end=[10, 5]).set_time("start", end="end")
        assert g.time.inter_event_times(by=None)["gap"].to_list() == [3]

    def test_untimed_edges_are_left_out(self):
        g = graph(["A", "A", "A"], ["B", "C", "D"], t=[1, None, 5])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g.set_time("t")
        assert g.time.inter_event_times(by=None)["gap"].to_list() == [4]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g.set_time("t", untimed="always")
        assert g.time.inter_event_times(by=None)["gap"].to_list() == [4]

    def test_no_edges(self):
        frame = nothing().time.inter_event_times()
        assert frame.columns == ["id", "label", "gap"]
        assert frame.height == 0
        frame = nothing().time.burstiness(by=None)
        assert frame.rows() == [(0, None, None)]

    def test_a_view(self):
        frame = messages().time.window(0, 10).time.inter_event_times(by=None)
        assert frame["gap"].to_list() == [1, 1]

    def test_bad_arguments(self):
        with pytest.raises(ValueError, match="by= must be 'node', 'pair' or None"):
            messages().time.inter_event_times(by="edge")
        with pytest.raises(TypeError, match="labels= must be True or False"):
            messages().time.inter_event_times(by="pair", labels="yes")
        with pytest.raises(ValueError, match="no time is set"):
            graph(["A"], ["B"], t=[1]).time.inter_event_times()


class TestBurstiness:
    def test_even_gaps_are_minus_one(self):
        for corrected in (True, False):
            frame = posts([0, 10, 20, 30, 40]).time.burstiness(corrected=corrected)
            row = frame.filter(pl.col("label") == "ann").row(0, named=True)
            assert row["events"] == 5
            assert row["burstiness"] == pytest.approx(-1)

    def test_the_most_bursty_gaps_are_one_corrected(self):
        frame = posts([0, 0, 0, 0, 100]).time.burstiness()
        assert by_label(frame, "burstiness")["ann"] == [pytest.approx(1)]
        # Uncorrected, the same gaps fall short of 1
        frame = posts([0, 0, 0, 0, 100]).time.burstiness(corrected=False)
        assert by_label(frame, "burstiness")["ann"][0] < 0.5

    def test_the_formulas(self):
        times = [0, 1, 3, 40, 41, 90, 92]
        gaps = [b - a for a, b in zip(times, times[1:])]
        mu, sigma = statistics.mean(gaps), statistics.pstdev(gaps)
        plain = posts(times).time.burstiness(by=None, corrected=False)
        assert plain["burstiness"][0] == pytest.approx((sigma - mu) / (sigma + mu))
        fixed = posts(times).time.burstiness(by=None)
        assert fixed["burstiness"][0] == pytest.approx(kim_jo(gaps))

    def test_random_times_are_about_zero_corrected(self):
        rng = random.Random(1)
        times = [rng.random() for _ in range(3000)]
        frame = posts(times).time.burstiness(by=None)
        assert abs(frame["burstiness"][0]) < 0.05

    def test_too_few_events_or_all_at_once_are_null(self):
        g = graph(["A", "A", "B", "B", "B"], ["C", "C", "C", "C", "C"],
                  t=[1, 5, 7, 7, 7]).set_time("t")  # fmt: skip
        frame = g.time.burstiness()
        assert dict(zip(frame["label"], frame["events"])) == {"A": 2, "C": 5, "B": 3}
        values = dict(zip(frame["label"], frame["burstiness"]))
        assert values["A"] is None and values["B"] is None and values["C"] is not None

    def test_memory_is_the_correlation_of_consecutive_gaps(self):
        alternating = posts([0, 1, 6, 7, 12, 13]).time.burstiness(by=None)
        assert alternating["memory"][0] == pytest.approx(-1)
        growing = posts([0, 1, 3, 6, 10, 15]).time.burstiness(by=None)
        assert growing["memory"][0] == pytest.approx(1)
        times = [0, 2, 3, 9, 10, 30, 31, 35]
        gaps = [b - a for a, b in zip(times, times[1:])]
        frame = posts(times).time.burstiness(by=None)
        assert frame["memory"][0] == pytest.approx(statistics.correlation(gaps[:-1], gaps[1:]))

    def test_memory_needs_four_events_and_gaps_that_vary(self):
        assert posts([0, 1, 5]).time.burstiness(by=None)["memory"][0] is None
        assert posts([0, 3, 6, 9, 12]).time.burstiness(by=None)["memory"][0] is None

    def test_a_row_for_every_node(self):
        nodes = pl.DataFrame({"id": ["ann", "chat", "quiet"]})
        g = graph(["ann"] * 3, ["chat"] * 3, nodes=nodes, t=[1, 2, 4]).set_time("t")
        frame = g.time.burstiness()
        assert frame.columns == ["id", "label", "events", "burstiness", "memory"]
        assert frame.schema["events"] == pl.Int64
        assert frame.select("label", "events").rows() == [("ann", 3), ("chat", 3), ("quiet", 0)]
        assert frame["burstiness"][2] is None

    def test_pairs_and_the_graph(self):
        g = messages()
        pairs = g.time.burstiness(by="pair", labels=True)
        assert pairs.columns == ["source", "target", "events", "burstiness", "memory"]
        assert pairs.select("source", "target", "events").rows() == [
            ("ann", "bo", 3), ("ann", "cy", 1), ("bo", "ann", 1), ("bo", "cy", 1)
        ]  # fmt: skip
        whole = g.time.burstiness(by=None)
        assert whole.columns == ["events", "burstiness", "memory"]
        assert whole["events"].to_list() == [6]
        gaps = [1, 1, 7, 10, 1]
        assert whole["burstiness"][0] == pytest.approx(kim_jo(gaps))

    def test_the_unit_of_time_doesnt_matter(self):
        minutes = [0, 2, 5, 240, 241, 245]
        start = dt.datetime(2024, 1, 1)
        stamps = [start + dt.timedelta(minutes=m) for m in minutes]
        a = posts(minutes).time.burstiness(by=None)
        b = posts(stamps).time.burstiness(by=None)
        assert b["burstiness"][0] == pytest.approx(a["burstiness"][0])
        assert b["memory"][0] == pytest.approx(a["memory"][0])

    def test_the_docstring_example(self):
        ann = [0, 2, 5, 240, 241, 245, 480, 484, 486]
        bo = [0, 120, 240, 360, 480, 600]
        g = graph(["ann"] * len(ann) + ["bo"] * len(bo), ["chat"] * 15, t=ann + bo).set_time("t")
        values = dict(zip(*g.time.burstiness().select("label", "burstiness")))
        assert values["bo"] == pytest.approx(-1)
        assert values["ann"] > 0.3
        assert values["bo"] < values["chat"] < values["ann"]

    def test_bad_arguments(self):
        with pytest.raises(TypeError, match="corrected= must be True or False"):
            messages().time.burstiness(corrected=1)
        with pytest.raises(ValueError, match="by= must be"):
            messages().time.burstiness(by="nodes")


class TestSplit:
    def test_three_parts_by_time(self):
        parts = ratings().time.split(train_end=5, val_end=7)
        assert isinstance(parts, TemporalSplit)
        assert [edge_days(p) for p in parts] == [[1, 2, 3, 4], [5, 6], [7, 8]]
        assert (parts.train_end, parts.val_end) == (5, 7)

    def test_every_part_has_every_node_and_keeps_ids(self):
        g = ratings()
        train, val, test = g.time.split(train_end=5, val_end=7)
        ids = g.get_edge_df()["id"].to_list()
        for part in (train, val, test):
            assert part.count_nodes() == g.count_nodes()
            assert part.time.untimed() == []
        assert train.get_edge_df()["id"].to_list() == ids[:4]
        assert test.get_edge_df()["id"].to_list() == ids[6:]

    def test_a_span_is_in_the_part_of_its_start(self):
        g = graph(["A", "B", "C"], ["B", "C", "A"], start=[1, 4, 6], end=[9, None, 7])
        parts = g.set_time("start", end="end").time.split(train_end=3, val_end=5)
        assert [p.get_edge_df()["start"].to_list() for p in parts] == [[1], [4], [6]]

    def test_without_a_validation_part(self):
        parts = ratings().time.split(train_end=5)
        assert [edge_days(p) for p in parts] == [[1, 2, 3, 4], [], [5, 6, 7, 8]]
        assert parts.val_end == 5
        assert repr(parts) == "split at 5: 4 training edges, 4 test; 1 new node"

    def test_the_summary(self):
        g = ratings()
        assert repr(g.time.split(train_end=5, val_end=7)) == (
            "split at 5 and 7: 4 training edges, 2 validation, 2 test; 1 new node"
        )
        assert repr(g.time.split(train_end=5, val_end=7, new_nodes="drop")) == (
            "split at 5 and 7: 4 training edges, 1 validation, 1 test; 1 new node "
            "(their 2 later edges dropped)"
        )
        assert repr(g.time.split(train_end=5, val_end=7, new_nodes="only")) == (
            "split at 5 and 7: 4 training edges, 1 validation, 1 test; 1 new node "
            "(2 later edges between known nodes dropped)"
        )
        # Nothing dropped, nothing said
        assert repr(g.time.split(train_end=7, new_nodes="drop")) == (
            "split at 7: 6 training edges, 2 test; 0 new nodes"
        )

    def test_new_nodes_have_no_training_edge(self):
        g = ratings()
        parts = g.time.split(train_end=5, val_end=7)
        assert parts.new_nodes == [g.get_id_from_label("u4")]
        dropped = g.time.split(train_end=5, val_end=7, new_nodes="drop")
        assert [edge_days(p) for p in dropped] == [[1, 2, 3, 4], [5], [7]]
        only = g.time.split(train_end=5, val_end=7, new_nodes="only")
        assert [edge_days(p) for p in only] == [[1, 2, 3, 4], [6], [8]]
        # Either way, every part has every node
        assert {p.count_nodes() for p in (*dropped, *only)} == {g.count_nodes()}

    def test_a_node_first_seen_in_validation_is_new_in_test(self):
        g = graph(["A", "B", "C", "C"], ["B", "A", "A", "B"], t=[1, 2, 3, 4]).set_time("t")
        parts = g.time.split(train_end=3, val_end=4, new_nodes="drop")
        assert parts.new_nodes == [g.get_id_from_label("C")]
        assert [p.count_edges() for p in parts] == [2, 0, 0]

    def test_declared_lifetimes_decide_who_is_new(self):
        members = pl.DataFrame({"id": ["a", "b", "c", "d"], "joined": [0, 0, 2, 6]})
        g = graph(["a", "c", "d", "c"], ["b", "a", "b", "b"], nodes=members, t=[1, 6, 7, 8])
        g.set_time("t", node_time="joined")
        # c joined before day 5 and was quiet; d joined after
        parts = g.time.split(train_end=5, new_nodes="drop")
        assert parts.new_nodes == [g.get_id_from_label("d")]
        assert parts.test.get_edge_df()["t"].to_list() == [6, 8]

    def test_nodes_from_the_beginning_are_known(self):
        members = pl.DataFrame({"id": ["a", "b", "c"], "joined": [0, None, None]})
        g = graph(["a", "c"], ["b", "a"], nodes=members, t=[1, 6])
        g.set_time("t", node_time="joined", node_start_default="beginning")
        assert g.time.split(train_end=5).new_nodes == []
        g.set_time("t", node_time="joined")
        assert g.time.split(train_end=5).new_nodes == [g.get_id_from_label("c")]

    def test_fractions(self):
        g = ratings()
        parts = g.time.split(fractions=(0.5, 0.25, 0.25))
        assert (parts.train_end, parts.val_end) == (5, 7)
        assert [edge_days(p) for p in parts] == [[1, 2, 3, 4], [5, 6], [7, 8]]
        parts = g.time.split(fractions=[0.75, 0, 0.25])
        assert [len(edge_days(p)) for p in parts] == [6, 0, 2]

    def test_fractions_keep_ties_together(self):
        g = graph(["A"] * 6, ["B"] * 6, t=[1, 2, 2, 2, 3, 4]).set_time("t")
        parts = g.time.split(fractions=(0.5, 0.25, 0.25))
        assert [p.get_edge_df()["t"].to_list() for p in parts] == [[1], [2, 2, 2, 3], [4]]

    def test_bad_fractions(self):
        g = ratings()
        with pytest.raises(ValueError, match="three numbers"):
            g.time.split(fractions=(0.8, 0.2))
        with pytest.raises(ValueError, match="add up to 1"):
            g.time.split(fractions=(0.5, 0.2, 0.2))
        with pytest.raises(ValueError, match="can't have -0.1"):
            g.time.split(fractions=(0.9, -0.1, 0.2))
        with pytest.raises(ValueError, match="must be positive"):
            g.time.split(fractions=(0.8, 0.2, 0))
        with pytest.raises(TypeError, match="must be numbers"):
            g.time.split(fractions=(True, 0, 0))
        with pytest.raises(TypeError, match="three numbers"):
            g.time.split(fractions="0.7")
        with pytest.raises(ValueError, match="leave the training or test part empty"):
            g.time.split(fractions=(0.9, 0.05, 0.05))
        with pytest.raises(ValueError, match="not both"):
            g.time.split(train_end=5, fractions=(0.5, 0.25, 0.25))
        with pytest.raises(ValueError, match="no timed edges"):
            nothing().time.split(fractions=(0.5, 0.25, 0.25))

    def test_bad_arguments(self):
        g = ratings()
        with pytest.raises(ValueError, match="needs train_end= or fractions="):
            g.time.split()
        with pytest.raises(ValueError, match="val_end= can't be before train_end="):
            g.time.split(train_end=5, val_end=3)
        with pytest.raises(ValueError, match="new_nodes= must be None, 'drop' or 'only'"):
            g.time.split(train_end=5, new_nodes="keep")
        with pytest.raises(TypeError, match="train_end= must be a number"):
            g.time.split(train_end="5")

    def test_untimed_edges(self):
        g = graph(["A", "B", "C"], ["B", "C", "A"], t=[1, None, 5])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g.set_time("t")
        assert [p.count_edges() for p in g.time.split(train_end=3)] == [1, 0, 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g.set_time("t", untimed="always")
        parts = g.time.split(train_end=3, new_nodes="drop")
        assert [p.count_edges() for p in parts] == [2, 0, 1]
        assert parts.new_nodes == []

    def test_dates_and_strings(self):
        days = [dt.date(2024, 1, d) for d in (1, 10, 20, 30)]
        g = graph(["A", "B", "C", "D"], ["B", "C", "D", "A"], t=days).set_time("t")
        parts = g.time.split(train_end="2024-01-15", val_end=dt.date(2024, 1, 25))
        assert [p.count_edges() for p in parts] == [2, 1, 1]
        assert parts.train_end == dt.date(2024, 1, 15)
        assert repr(parts).startswith("split at 2024-01-15 and 2024-01-25: 2 training edges")

    def test_stages(self):
        g = graph(
            ["A", "B", "C", "D"], ["B", "C", "D", "A"], t=["embryo", "larva", "pupa", "adult"]
        ).set_time("t", order=STAGES)
        parts = g.time.split(train_end="larva", val_end="adult")
        assert [p.get_edge_df()["t"].to_list() for p in parts] == [
            ["embryo"], ["larva", "pupa"], ["adult"]
        ]  # fmt: skip
        assert (parts.train_end, parts.val_end) == ("larva", "adult")
        parts = g.time.split(fractions=(0.5, 0.25, 0.25))
        assert (parts.train_end, parts.val_end) == ("pupa", "adult")

    def test_the_parts_are_temporal_graphs(self):
        g = ratings()
        train, _, test = g.time.split(train_end=5)
        assert test.time.window(7, 9).count_edges() == 2
        train.add_edge("u4", "Brazil", day=2)
        assert (train.count_edges(), g.count_edges()) == (5, 8)
