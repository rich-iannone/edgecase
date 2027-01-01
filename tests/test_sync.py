"""Tests for syncing graphs with time to tables of state and to change feeds: g.time.sync(),
apply_changes(), their node counterparts, end_edges(), end_nodes(), prune(), revert_last(),
node_lifetimes(), Graph.from_snapshots() and Graph.from_sequence()."""

import datetime as dt
import random
import warnings

import edgecase as ec
import polars as pl
import pytest
from edgecase.errors import NodeNotFoundError
from edgecase.temporal import Changes
from hypothesis import assume, given, settings
from hypothesis import strategies as st

D = dt.date


def table(pairs, **columns):
    """A table of edges from (source, target) pairs, with attribute columns."""
    return pl.DataFrame(
        {"source": [s for s, _ in pairs], "target": [t for _, t in pairs], **columns}
    )


def nodes(*labels, **columns):
    return pl.DataFrame({"label": list(labels), **columns})


def rows_of(df, names):
    """The frame's rows of these columns, sorted (`None` for a column it hasn't)."""
    for name in names:
        if name not in df.columns:
            df = df.with_columns(pl.lit(None).alias(name))
    return sorted(df.select(names).iter_rows(), key=repr)


def history(g, *extra):
    """The graph's edges as sorted rows of (source, target, start, end, *extra)."""
    return rows_of(
        g.get_edge_df(labels=True), ["source", "target", "valid_from", "valid_to", *extra]
    )


def state(g):
    """Everything a sync can change: edges, nodes, their types, the time configuration and the
    lifetimes."""
    config = g._graph._time_config()
    lifetimes = None
    if config is not None and config["node_time"] is not None:
        lifetimes = g.time.node_lifetimes().rows()
    return (
        g.get_edge_df(labels=True).rows(),
        g.get_edge_df(labels=True).schema,
        g.get_node_df().rows(),
        g.get_node_df().schema,
        config,
        lifetimes,
        g._graph._addition_mark(),
    )


class TestSync:
    def test_first_sync_sets_time(self):
        g = ec.Graph(directed=True)
        changes = g.time.sync(table([("a", "b"), ("b", "c")]), D(2024, 1, 1))
        assert isinstance(changes, Changes)
        assert changes.started == [1, 2]
        assert changes.nodes_added == [1, 2, 3]
        assert repr(changes) == "sync at 2024-01-01: 2 started, 3 nodes added"
        config = g._graph._time_config()
        assert (config["start"], config["end"], config["kind"]) == (
            "valid_from",
            "valid_to",
            "date",
        )
        assert history(g) == [
            ("a", "b", D(2024, 1, 1), None),
            ("b", "c", D(2024, 1, 1), None),
        ]

    def test_start_end_change_and_update(self):
        g = ec.Graph(directed=True)
        jan = table([("a", "b"), ("b", "c"), ("c", "a")], role=["x", "y", "z"], note=[1, 2, 3])
        g.time.sync(jan, D(2024, 1, 1), track="role")
        feb = table([("a", "b"), ("b", "c"), ("d", "a")], role=["x", "Y", "z"], note=[9, 2, 3])
        changes = g.time.sync(feb, D(2024, 2, 1), track="role")
        assert changes.started == [5]
        assert changes.ended == [3]
        assert changes.changed == [(2, 4)]
        assert changes.updated == [1]
        assert history(g, "role", "note") == sorted(
            [
                ("a", "b", D(2024, 1, 1), None, "x", 9),
                ("b", "c", D(2024, 1, 1), D(2024, 2, 1), "y", 2),
                ("c", "a", D(2024, 1, 1), D(2024, 2, 1), "z", 3),
                ("b", "c", D(2024, 2, 1), None, "Y", 2),
                ("d", "a", D(2024, 2, 1), None, "z", 3),
            ],
            key=repr,
        )

    def test_a_null_removes_the_attribute_from_a_version(self):
        g = ec.Graph()
        g.time.sync(table([("a", "b")], x=[1], y=["p"]), 1)
        g.time.sync(table([("a", "b")], x=[2], y=[None]), 2)
        df = g.get_edge_df(labels=True).sort("id")
        assert df["x"].to_list() == [1, 2]
        assert df["y"].to_list() == ["p", None]
        assert g.get_edge(2).attributes.get("y") is None

    def test_same_table_again_changes_nothing(self):
        g = ec.Graph()
        t = table([("a", "b"), ("b", "c")], w=[1.5, float("nan")])
        g.time.sync(t, 1)
        changes = g.time.sync(t, 2)
        assert not changes
        assert repr(changes) == "sync at 2: no changes"

    def test_sync_at_the_start_changes_in_place(self):
        g = ec.Graph()
        g.time.sync(table([("a", "b"), ("b", "c")], x=[1, 2]), 1)
        changes = g.time.sync(table([("a", "b")], x=[5]), 1, max_ended=None)
        assert changes.updated == [1]
        assert changes.deleted == [2]
        assert history(g, "x") == [("a", "b", 1, None, 5)]

    def test_undirected_keys_ignore_direction(self):
        g = ec.Graph(directed=False)
        g.time.sync(table([("a", "b")]), 1)
        assert not g.time.sync(table([("b", "a")]), 2)

    def test_key_and_endpoints_that_move(self):
        g = ec.Graph(directed=True)
        g.time.sync(table([("ana", "acme")], job=["j1"]), 1)
        changes = g.time.sync(table([("ana", "bolt")], job=["j1"]), 2, key="job")
        assert changes.changed == [(1, 2)]
        assert history(g, "job") == [
            ("ana", "acme", 1, 2, "j1"),
            ("ana", "bolt", 2, None, "j1"),
        ]

    def test_nothing_tracked(self):
        g = ec.Graph(directed=True)
        g.time.sync(table([("a", "b")], x=[1]), 1, track=())
        changes = g.time.sync(table([("a", "b")], x=[2]), 2, track=())
        assert changes.updated == [1] and not changes.changed
        assert history(g, "x") == [("a", "b", 1, None, 2)]

    def test_rel_joins_the_default_key(self):
        g = ec.Graph(directed=True)
        g.time.sync(table([("a", "b"), ("a", "b")], rel=["likes", "knows"]), 1)
        assert g.count_edges() == 2
        changes = g.time.sync(table([("a", "b")], rel=["knows"]), 2, max_ended=None)
        assert len(changes.ended) == 1

    def test_weight_column(self):
        g = ec.Graph(directed=True, weighted=True)
        g.time.sync(table([("a", "b")], w=[1.0]), 1, weight="w")
        g.time.sync(table([("a", "b")], w=[2.0]), 2, weight="w")
        assert sorted(e.weight for e in map(g.get_edge, g.get_edge_ids())) == [1.0, 2.0]

    def test_graph_key_without_start(self):
        g = ec.Graph(directed=True)
        g.time.sync(table([("a", "b")], acct=["x"]), 1)
        g.set_edge_key(("acct", "valid_from"))
        changes = g.time.sync(table([("a", "c")], acct=["x"]), 2)
        assert changes.changed == [(1, 2)]

    def test_inclusive_ends(self):
        edges = pl.DataFrame(
            {"source": ["a"], "target": ["b"], "s": [D(2024, 1, 1)], "e": [None]},
            schema_overrides={"e": pl.Date},
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g = ec.Graph(edges_df=edges).set_time("s", end="e", end_inclusive=True)
        g.time.sync(table([("c", "d")]), "2024-03-01", max_ended=None)
        df = g.get_edge_df(labels=True).sort("id")
        assert df["e"].to_list() == [D(2024, 2, 29), None]
        assert g.time.at("2024-02-29").count_edges() == 1
        assert g.time.at("2024-03-01").get_edge_df(labels=True)["source"].to_list() == ["c"]

    def test_stages(self):
        stages = ["egg", "larva", "pupa", "adult"]
        edges = pl.DataFrame(
            {"source": ["a"], "target": ["b"], "s": ["egg"], "e": [None]},
            schema_overrides={"e": pl.String},
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g = ec.Graph(edges_df=edges, directed=True).set_time("s", end="e", order=stages)
        g.time.sync(table([("a", "c")]), "pupa", max_ended=None)
        df = g.get_edge_df(labels=True).sort("id")
        assert df["e"].to_list() == ["larva", None]
        assert g.time.at("larva").count_edges() == 1
        with pytest.raises(ValueError, match="first stage"):
            g.time.end_edges(2, "egg")

    def test_time_zones(self):
        g = ec.Graph()
        g.time.sync(table([("a", "b")]), dt.datetime(2024, 1, 1, tzinfo=dt.timezone.utc))
        g.time.sync(table([("a", "c")]), "2024-01-02T00:00:00Z", max_ended=None)
        assert g.get_edge_df().schema["valid_from"] == pl.Datetime("us", "UTC")

    def test_steps_and_sync_times(self):
        g = ec.Graph()
        for day in (1, 2, 3):
            g.time.sync(table([("a", f"n{day}")]), day, max_ended=None)
        assert [s.method for s in g.steps] == ["sync", "sync", "sync"]
        assert g.steps[1].narration == "sync at 2: 1 started, 1 ended, 1 node added."
        assert g.time.sync_times() == [1, 2, 3]
        assert "  syncs:  3, every 1, 1 to 3" in repr(g.time)

    def test_cadence(self):
        g = ec.Graph()
        for month in (1, 2, 3):
            g.time.sync(table([("a", "b")]), D(2024, month, 1))
        assert "syncs:  3, monthly, 2024-01-01 to 2024-03-01" in repr(g.time)


class TestSyncChecks:
    def test_duplicate_and_null_keys(self):
        g = ec.Graph()
        with pytest.raises(ValueError, match=r"\(source, target\) = \('a', 'b'\) more than once"):
            g.time.sync(table([("a", "b"), ("a", "b")]), 1)
        with pytest.raises(ValueError, match="'k' column has missing values"):
            g.time.sync(table([("a", "b")], k=[None]), 1, key="k")
        assert g.count_nodes() == 0 and g._graph._time_config() is None

    def test_max_ended(self):
        g = ec.Graph()
        g.time.sync(table([("a", "b"), ("b", "c"), ("c", "d")]), 1)
        before = state(g)
        with pytest.raises(ValueError, match="end 2 of the graph's 3 current edges"):
            g.time.sync(table([("a", "b")]), 2)
        with pytest.raises(ValueError, match="end 3 of the graph's 3"):
            g.time.sync(table([]), 2)
        assert state(g) == before
        assert len(g.time.sync(table([("a", "b")]), 2, max_ended=0.7).ended) == 2

    def test_bad_max_ended(self):
        g = ec.Graph()
        with pytest.raises(ValueError, match="between 0 and 1"):
            g.time.sync(table([("a", "b")]), 1, max_ended=2)
        with pytest.raises(TypeError, match="max_ended"):
            g.time.sync(table([("a", "b")]), 1, max_ended="half")

    def test_the_past_cant_change(self):
        g = ec.Graph()
        g.time.sync(table([("a", "b"), ("x", "y")]), 5)
        with pytest.raises(ValueError, match="started after at=3"):
            g.time.sync(table([("a", "b"), ("x", "y")], z=[1, 1]), 3)
        with pytest.raises(ValueError, match="started after at=3, so the sync can't end it"):
            g.time.sync(table([]), 3, max_ended=None)
        g.time.sync(table([("x", "y")]), 7, max_ended=None)
        with pytest.raises(ValueError, match=r"\('a', 'b'\) had an edge until after at=6"):
            g.time.sync(table([("x", "y"), ("a", "b")]), 6)

    def test_event_and_transit_graphs(self):
        events = table([("a", "b")], t=[1])
        g = ec.Graph(edges_df=events).set_time("t")
        with pytest.raises(ValueError, match="events"):
            g.time.sync(table([("a", "b")]), 2)
        spans = table([("a", "b")], t=[1], u=[2])
        g = ec.Graph(edges_df=spans).set_time("t", end="u", span="transit")
        with pytest.raises(ValueError, match="transit"):
            g.time.sync(table([("a", "b")]), 2)

    def test_untimed_graph_with_edges(self):
        g = ec.Graph(edges_df=table([("a", "b")]))
        with pytest.raises(ValueError, match="set_time"):
            g.time.sync(table([("a", "b")]), 1)

    def test_time_columns_and_settings(self):
        g = ec.Graph()
        with pytest.raises(ValueError, match="'valid_from' column"):
            g.time.sync(table([("a", "b")], valid_from=[1]), 1)
        g.time.sync(table([("a", "b")]), 1)
        with pytest.raises(ValueError, match="start='s' isn't the graph's"):
            g.time.sync(table([("a", "b")]), 2, start="s")

    def test_graph_key_without_start_raises(self):
        g = ec.Graph()
        g.time.sync(table([("a", "b")]), 1)
        g.set_edge_key(("source", "target"))
        with pytest.raises(ValueError, match="set_edge_key"):
            g.time.sync(table([("a", "b")]), 2)

    def test_at_kinds(self):
        g = ec.Graph()
        with pytest.raises(TypeError, match="no time yet"):
            g.time.sync(table([("a", "b")]), "2024-01-01")
        g.time.sync(table([("a", "b")]), D(2024, 1, 1))
        with pytest.raises(TypeError):
            g.time.sync(table([("a", "b")]), 5)

    def test_auto_create_nodes(self):
        g = ec.Graph()
        g.time.sync(table([("a", "b")]), 1)
        with pytest.raises(NodeNotFoundError):
            g.time.sync(table([("a", "z")]), 2, auto_create_nodes=False)
        assert g.count_nodes() == 2

    def test_violations_raise(self):
        g = ec.Graph()
        g.time.sync(table([("a", "b")]), 1, nodes=nodes("a", "b"))
        config = g._graph._time_config()
        g.set_time(
            config["start"],
            end=config["end"],
            node_time=config["node_time"],
            node_end=config["node_end"],
            violations="raise",
        )
        before = state(g)
        with pytest.raises(ValueError, match="violation"):
            g.time.sync_nodes(nodes("a"), 3, max_ended=None)
        assert state(g) == before
        changes = g.time.sync_nodes(nodes("a"), 3, max_ended=None, end_edges=True)
        assert changes.ended == [1] and changes.violations == 0


class TestRevertAndDryRun:
    def test_revert_restores_everything(self):
        g = ec.Graph(directed=True)
        g.time.sync(table([("a", "b"), ("b", "c"), ("c", "d")], x=[1, 2, 3]), 1)
        g.time.sync(table([("a", "b"), ("b", "c"), ("c", "e")], x=[1, 5, 3]), 2)
        before = state(g)
        n_steps = len(g.steps)
        changes = g.time.sync(
            table([("a", "b"), ("b", "c"), ("f", "g")], x=[7, 5, 1]), 2, max_ended=None
        )
        assert changes.deleted  # an edge that started at 2 was taken out
        assert g.time.revert_last() is g
        assert state(g) == before
        assert g.steps[-1].method == "revert_last"
        assert len(g.steps) == n_steps + 2
        assert g.time.sync_times() == [1, 2]

    def test_revert_the_first_sync(self):
        g = ec.Graph()
        before = state(g)
        g.time.sync(table([("a", "b")]), 1, nodes=nodes("a", "b"))
        g.time.revert_last()
        assert state(g) == before
        assert g._graph._time_config() is None

    def test_revert_only_once_and_only_last(self):
        g = ec.Graph()
        with pytest.raises(ValueError, match="nothing to revert"):
            g.time.revert_last()
        g.time.sync(table([("a", "b")]), 1)
        g.time.revert_last()
        with pytest.raises(ValueError, match="nothing to revert"):
            g.time.revert_last()
        g.time.sync(table([("a", "b")]), 1)
        g.add_node("z")
        with pytest.raises(ValueError, match="has changed since"):
            g.time.revert_last()

    def test_dry_run_matches_and_leaves_the_graph(self):
        g = ec.Graph()
        g.time.sync(table([("a", "b"), ("b", "c")], x=[1, 2]), 1)
        before = state(g)
        new = table([("a", "b"), ("c", "d")], x=[3, 2])
        dry = g.time.sync(new, 2, dry_run=True)
        assert dry.dry_run and repr(dry).startswith("dry run of sync at 2:")
        assert state(g) == before
        assert g.time.sync_times() == [1]
        real = g.time.sync(new, 2)
        for name in ("started", "ended", "changed", "updated", "deleted", "nodes_added"):
            assert getattr(dry, name) == getattr(real, name)

    def test_a_failed_sync_leaves_the_graph(self):
        g = ec.Graph()
        g.time.sync(table([("a", "b")], x=[1]), 1, nodes=nodes("a", "b"))
        before = state(g)
        with pytest.raises(NodeNotFoundError):
            g.time.sync(table([("a", "b"), ("a", "q")], x=[2, 1]), 2, nodes=nodes("a", "b", "c"))
        assert state(g) == before


def random_snapshots(seed, n_times=6, n_nodes=6):
    rng = random.Random(seed)
    labels = [f"n{i}" for i in range(n_nodes)]
    snapshots = []
    for _ in range(n_times):
        pairs = {(rng.choice(labels), rng.choice(labels)) for _ in range(rng.randint(0, 10))}
        pairs = sorted(pairs)
        snapshots.append(table(pairs, x=[rng.randint(0, 2) for _ in pairs]))
    return snapshots


def feed_of(snapshots):
    """The change feed that takes each snapshot to the next."""
    rows = []
    before = {}
    for t, snap in enumerate(snapshots):
        now = {(s, d): x for s, d, x in snap.iter_rows()}
        for key in sorted(set(before) | set(now)):
            if key not in now:
                rows.append((t, "delete", *key, before[key]))
            elif key not in before:
                rows.append((t, "insert", *key, now[key]))
            elif now[key] != before[key]:
                rows.append((t, "update", *key, now[key]))
        before = now
    return pl.DataFrame(
        rows, schema=["at", "op", "source", "target", "x"], orient="row"
    ).with_columns(pl.col("x").cast(pl.Int64))


class TestRoundTrips:
    @settings(max_examples=40, deadline=None)
    @given(st.integers(0, 10_000))
    def test_views_give_back_each_snapshot(self, seed):
        snapshots = random_snapshots(seed)
        g = ec.Graph.from_sequence(snapshots)
        for t, snap in enumerate(snapshots):
            view = g.time.at(t).get_edge_df(labels=True)
            assert rows_of(view, ["source", "target", "x"]) == rows_of(snap, snap.columns)

    @settings(max_examples=40, deadline=None)
    @given(st.integers(0, 10_000))
    def test_a_feed_gives_the_history_syncs_give(self, seed):
        snapshots = random_snapshots(seed)
        synced = ec.Graph.from_sequence(snapshots)
        fed = ec.Graph(directed=True)
        feed = feed_of(snapshots)
        if not feed.height:
            return
        fed.time.apply_changes(feed)
        assert history(fed, "x") == history(synced, "x")

    def test_from_snapshots_matches_from_sequence(self):
        snapshots = [s for s in random_snapshots(3) if s.height]
        stacked = pl.concat([s.with_columns(pl.lit(t).alias("t")) for t, s in enumerate(snapshots)])
        a = ec.Graph.from_snapshots(stacked, at="t")
        b = ec.Graph.from_sequence(snapshots)
        assert history(a, "x") == history(b, "x")
        assert len(a.steps) == 1 and a.steps[0].method == "from_snapshots"
        assert a.time.sync_times() == list(range(len(snapshots)))

    def test_from_sequence_times_and_dicts(self):
        tables = [table([("a", "b")]), table([("b", "c")])]
        g = ec.Graph.from_sequence(tables, times=[D(2024, 1, 1), D(2024, 2, 1)])
        assert history(g) == [
            ("a", "b", D(2024, 1, 1), D(2024, 2, 1)),
            ("b", "c", D(2024, 2, 1), None),
        ]
        h = ec.Graph.from_sequence({D(2024, 1, 1): tables[0], D(2024, 2, 1): tables[1]})
        assert history(h) == history(g)
        with pytest.raises(ValueError, match="2 times for 1 table"):
            ec.Graph.from_sequence(tables[:1], times=[1, 2])
        with pytest.raises(TypeError, match="from_snapshots"):
            ec.Graph.from_sequence(tables[0])
        with pytest.raises(ValueError, match="no snapshots"):
            ec.Graph.from_sequence([])


class TestFeeds:
    def test_feed(self):
        feed = pl.DataFrame(
            {
                "at": [1, 1, 2, 3, 3],
                "op": ["insert", "I", "c", "delete", "u"],
                "source": ["ana", "ana", "cy", "ana", "cy"],
                "target": ["ben", "cy", "ana", "ben", "ana"],
                "muted": [False, False, False, False, True],
            }
        )
        g = ec.Graph(directed=True)
        changes = g.time.apply_changes(feed)
        assert repr(changes) == (
            "apply_changes from 1 to 3: 3 started, 1 ended, 1 changed, 3 nodes added"
        )
        assert history(g, "muted") == sorted(
            [
                ("ana", "ben", 1, 3, False),
                ("ana", "cy", 1, None, False),
                ("cy", "ana", 2, 3, False),
                ("cy", "ana", 3, None, True),
            ],
            key=repr,
        )
        assert g.time.sync_times() == [3]

    def test_changes_within_a_time(self):
        feed = pl.DataFrame(
            {
                "at": [1, 1, 1, 2, 2],
                "op": ["insert", "update", "update", "insert", "delete"],
                "source": ["a", "a", "a", "b", "b"],
                "target": ["b", "b", "b", "c", "c"],
                "x": [1, 2, 3, 1, 1],
            }
        )
        g = ec.Graph(directed=True)
        changes = g.time.apply_changes(feed)
        assert history(g, "x") == [("a", "b", 1, None, 3)]
        assert changes.started == [1]

    def test_feed_errors_leave_the_graph(self):
        g = ec.Graph(directed=True)
        g.time.sync(table([("a", "b")]), 1)
        before = state(g)
        bad = [
            ({"op": ["insert"], "source": ["a"], "target": ["b"]}, "has a current edge"),
            ({"op": ["delete"], "source": ["b"], "target": ["a"]}, "has no current edge"),
            ({"op": ["upsert"], "source": ["a"], "target": ["b"]}, "operation 'upsert'"),
        ]
        for columns, message in bad:
            with pytest.raises(ValueError, match=message):
                g.time.apply_changes(pl.DataFrame({"at": [2], **columns}))
            assert state(g) == before
        with pytest.raises(ValueError, match="starts after then"):
            g.time.apply_changes(
                pl.DataFrame({"at": [0], "op": ["delete"], "source": ["a"], "target": ["b"]})
            )

    def test_ops_map(self):
        feed = pl.DataFrame(
            {"at": [1, 2], "kind": ["new", "gone"], "source": ["a", "a"], "target": ["b", "b"]}
        )
        g = ec.Graph(directed=True)
        g.time.apply_changes(feed, op="kind", ops={"new": "insert", "gone": "delete"})
        assert history(g) == [("a", "b", 1, 2)]
        with pytest.raises(ValueError, match="'insert', 'update' or 'delete'"):
            g.time.apply_changes(feed, op="kind", ops={"new": "add"})

    def test_feed_revert_and_dry_run(self):
        g = ec.Graph(directed=True)
        g.time.sync(table([("a", "b"), ("b", "c")]), 1)
        before = state(g)
        feed = pl.DataFrame(
            {"at": [2, 3], "op": ["d", "i"], "source": ["a", "c"], "target": ["b", "a"]}
        )
        assert g.time.apply_changes(feed, dry_run=True).dry_run
        assert state(g) == before
        g.time.apply_changes(feed)
        g.time.revert_last()
        assert state(g) == before


class TestNodes:
    def test_lifetimes_with_a_gap(self):
        g = ec.Graph()
        assert repr(g.time.sync_nodes(nodes("a", "b", "c"), 1)) == "sync_nodes at 1: 3 nodes added"
        assert g.time.sync_nodes(nodes("a", "b"), 2).nodes_ended == [3]
        assert g.time.sync_nodes(nodes("a", "b", "c"), 4).nodes_returned == [3]
        lifetimes = g.time.node_lifetimes()
        assert lifetimes.columns == ["id", "label", "start", "end", "start_inferred"]
        assert lifetimes.rows() == [
            (1, "a", 1, None, False),
            (2, "b", 1, None, False),
            (3, "c", 1, 2, False),
            (3, "c", 4, None, False),
        ]
        assert "valid_to" not in g.get_node(3).attributes

    def test_gaps_make_violations_and_views(self):
        g = ec.Graph()
        g.time.sync(table([("a", "b")]), 1, nodes=nodes("a", "b", "c"))
        g.time.sync_nodes(nodes("a"), 3, max_ended=None)
        g.time.sync_nodes(nodes("a", "b", "c"), 5)
        g.time.sync(table([("a", "b")]), 6)
        # The edge stayed open while b was gone
        assert g.time.violations()["id"].to_list() == [1]
        # A view keeps its edges' ends, so b is in it, but c isn't
        assert g.time.at(4, nodes="existing").count_nodes() == 2
        assert g.time.at(5, nodes="existing").count_nodes() == 3
        with pytest.raises(NotImplementedError, match="came back"):
            g.time.earliest_arrival("a")
        assert g.time.earliest_arrival("a", respect_nodes=False).height >= 1

    def test_end_edges_with_nodes(self):
        g = ec.Graph()
        g.time.sync(table([("a", "b"), ("b", "c")]), 1, nodes=nodes("a", "b", "c"))
        changes = g.time.sync_nodes(nodes("a", "b"), 3, end_edges=True)
        assert changes.nodes_ended == [3] and changes.ended == [2]
        assert g.time.violations().height == 0
        assert history(g)[1] == ("b", "c", 1, 3)

    def test_attributes_update_in_place(self):
        g = ec.Graph()
        g.time.sync_nodes(nodes("a", "b", tier=[1, 2]), 1)
        changes = g.time.sync_nodes(nodes("a", "b", tier=[1, 3]), 2)
        assert changes.nodes_updated == [2]
        assert g.get_node(2).attributes["tier"] == 3

    def test_key_attribute(self):
        g = ec.Graph()
        accounts = pl.DataFrame({"acct": [10, 11], "label": ["Ana", "Ben"]})
        g.time.sync_nodes(accounts, 1, key="acct")
        assert sorted(g.get_node_df()["label"].to_list()) == ["Ana", "Ben"]
        changes = g.time.sync_nodes(pl.DataFrame({"acct": [10, 12]}), 2, key="acct")
        assert changes.nodes_added == [3] and changes.nodes_ended == [2]
        assert g.get_node(3).label == "12"

    def test_node_checks(self):
        g = ec.Graph()
        with pytest.raises(ValueError, match="more than once"):
            g.time.sync_nodes(nodes("a", "a"), 1)
        g.time.sync_nodes(nodes("a", "b", "c"), 5)
        with pytest.raises(ValueError, match="end 2 of the graph's 3 current nodes"):
            g.time.sync_nodes(nodes("a"), 6)
        with pytest.raises(ValueError, match="started at or after at=5"):
            g.time.sync_nodes(nodes("a"), 5, max_ended=None)
        with pytest.raises(ValueError, match="'valid_from' column"):
            g.time.sync_nodes(nodes("a", valid_from=[1]), 6)

    def test_together_equals_separately(self):
        jan_nodes, jan = nodes("a", "b", "c"), table([("a", "b"), ("b", "c")])
        feb_nodes, feb = nodes("a", "b", "d"), table([("a", "b"), ("b", "d")])
        together = ec.Graph()
        together.time.sync(jan, 1, nodes=jan_nodes)
        together.time.sync(feb, 2, nodes=feb_nodes)
        apart = ec.Graph()
        apart.time.sync_nodes(jan_nodes, 1)
        apart.time.sync(jan, 1, auto_create_nodes=False)
        apart.time.sync_nodes(feb_nodes, 2)
        apart.time.sync(feb, 2, auto_create_nodes=False)
        assert history(together) == history(apart)
        assert together.time.node_lifetimes().equals(apart.time.node_lifetimes())

    def test_nodes_need_to_be_in_the_table(self):
        g = ec.Graph()
        with pytest.raises(NodeNotFoundError):
            g.time.sync(table([("a", "z")]), 1, nodes=nodes("a"))
        assert g.count_nodes() == 0

    def test_node_feed(self):
        feed = pl.DataFrame(
            {
                "at": [1, 1, 4, 6, 7],
                "op": ["insert", "insert", "delete", "insert", "update"],
                "label": ["ana", "ben", "ben", "ben", "ana"],
                "tier": [1, 1, 1, 2, 5],
            }
        )
        g = ec.Graph()
        changes = g.time.apply_node_changes(feed)
        assert repr(changes) == (
            "apply_node_changes from 1 to 7: 2 nodes added, 1 node returned, 1 node ended, "
            "1 node updated"
        )
        assert g.time.node_lifetimes().rows() == [
            (1, "ana", 1, None, False),
            (2, "ben", 1, 4, False),
            (2, "ben", 6, None, False),
        ]
        assert g.get_node(2).attributes["tier"] == 2
        g.time.revert_last()
        assert g.count_nodes() == 0 and g._graph._time_config() is None

    def test_node_feed_errors(self):
        g = ec.Graph()
        g.time.sync_nodes(nodes("a"), 1)
        for op, label, message in [
            ("insert", "a", "is current"),
            ("delete", "b", "isn't current"),
            ("update", "b", "isn't current"),
        ]:
            with pytest.raises(ValueError, match=message):
                g.time.apply_node_changes(pl.DataFrame({"at": [2], "op": [op], "label": [label]}))

    def test_end_nodes_and_edges(self):
        g = ec.Graph()
        g.time.sync(table([("a", "b"), ("b", "c")]), 1)
        changes = g.time.end_nodes("c", 4, end_edges=True)
        assert repr(changes) == "end_nodes at 4: 1 ended, 1 node ended"
        assert g.time.node_lifetimes().filter(pl.col("label") == "c").rows() == [
            (3, "c", 1, 4, True)
        ]
        with pytest.raises(ValueError, match="already ended"):
            g.time.end_nodes("c", 5)
        with pytest.raises(ValueError, match="already ended"):
            g.time.end_edges(2, 5)
        with pytest.raises(ValueError, match="at or after"):
            g.time.end_edges(1, 1)
        with pytest.raises(ec.errors.EdgeNotFoundError, match="Edge with ID 99 does not exist"):
            g.time.end_edges(99, 6)
        g.time.end_edges([1], 6)
        assert history(g)[0] == ("a", "b", 1, 6)
        g.time.revert_last()
        assert history(g)[0] == ("a", "b", 1, None)

    def test_ends_need_time(self):
        g = ec.Graph(edges_df=table([("a", "b")]))
        with pytest.raises(ValueError, match="no time is set"):
            g.time.end_edges(1, 1)
        with pytest.raises(ValueError, match="no time is set"):
            g.time.end_nodes("a", 1)
        with pytest.raises(ValueError, match="no time is set"):
            g.time.node_lifetimes()


class TestFromEventsNodes:
    def test_nodes_table(self):
        events = table([("a", "b")], t=[3])
        people = pl.DataFrame({"name": ["a", "b"], "born": [1, 5]})
        g = ec.Graph.from_events(
            events, "source", "target", "t", nodes=people, node_key="name", node_time="born"
        )
        assert g.time.violations()["id"].to_list() == [1]
        assert g.get_node(1).attributes["born"] == 1
        with pytest.raises(NodeNotFoundError):
            ec.Graph.from_events(
                table([("a", "z")], t=[3]), "source", "target", "t", nodes=people, node_key="name"
            )
        g = ec.Graph.from_events(
            table([("a", "z")], t=[3]),
            "source",
            "target",
            "t",
            nodes=people,
            node_key="name",
            auto_create_nodes=True,
        )
        assert g.count_nodes() == 3
        with pytest.raises(ValueError, match="nodes="):
            ec.Graph.from_events(events, "source", "target", "t", node_time="born")


class TestUntimedAlways:
    def test_a_sync_keeps_the_setting_and_revert_restores_it(self):
        g = ec.Graph(
            edges_df=pl.DataFrame(
                {
                    "source": ["a", "b"],
                    "target": ["b", "c"],
                    "valid_from": [1, None],
                    "valid_to": [None, None],
                }
            ),
            directed=True,
        ).set_time("valid_from", end="valid_to", untimed="always")
        before = state(g)
        # Syncing nodes gives the graph lifetimes, so its time is set again
        g.time.sync(table([("a", "b")]), 2, nodes=nodes("a", "b", "c"))
        config = g._graph._time_config()
        assert (config["node_time"], config["untimed"]) == ("valid_from", "always")
        assert sorted(g.get_edge_ids(limit=None)) == [1, 2]
        assert sorted(g.time.at(3).get_edge_ids(limit=None)) == [1, 2]
        g.time.revert_last()
        assert state(g) == before


def spans_graph(rows, untimed="never"):
    """A directed graph of spans from (source, target, start, end) rows."""
    return ec.Graph(
        edges_df=pl.DataFrame(
            rows,
            schema={"source": pl.String, "target": pl.String, "s": pl.Int64, "e": pl.Int64},
            orient="row",
        ),
        directed=True,
    ).set_time("s", end="e", untimed=untimed)


def edge_rows(g):
    return rows_of(g.get_edge_df(labels=True), ["source", "target", "s", "e"])


class TestPrune:
    def test_events_before_go(self):
        g = ec.Graph(
            edges_df=table([("a", "b"), ("b", "c"), ("c", "d")], t=[1, 2, 3]), directed=True
        ).set_time("t")
        changes = g.time.prune(2)
        assert repr(changes) == "prune before 2: 1 deleted"
        assert changes.deleted == [1] and changes.nodes_deleted == []
        assert rows_of(g.get_edge_df(labels=True), ["source", "target", "t"]) == [
            ("b", "c", 2),
            ("c", "d", 3),
        ]
        # The node is kept, with no edges, unless drop_isolated=True
        assert g.count_nodes() == 4

    def test_spans_that_ended_go(self):
        # Ends are exclusive: the span to 4 is over before 4
        g = spans_graph([("a", "b", 1, 4), ("b", "c", 1, 5), ("c", "d", 2, None), ("d", "e", 5, 6)])
        assert g.time.prune(4).deleted == [1]
        assert edge_rows(g) == [("b", "c", 1, 5), ("c", "d", 2, None), ("d", "e", 5, 6)]

    def test_inclusive_ends(self):
        # An inclusive end of 3 is over before 4, but not before 3
        g = spans_graph([("a", "b", 1, 3), ("b", "c", 1, 2)])
        g = g.set_time("s", end="e", end_inclusive=True)
        assert g.time.prune(3).deleted == [2]
        assert g.time.prune(4).deleted == [1]

    def test_ordinal_stages(self):
        g = ec.Graph(
            edges_df=table([("a", "b"), ("b", "c")], s=["egg", "larva"], e=["egg", "adult"]),
            directed=True,
        ).set_time("s", end="e", order=["egg", "larva", "pupa", "adult"])
        changes = g.time.prune("larva")
        assert repr(changes) == "prune before larva: 1 deleted"
        assert "  pruned: before larva" in repr(g.time)

    def test_untimed_edges_stay(self):
        for untimed in ("never", "always"):
            g = spans_graph([("a", "b", None, None), ("b", "c", 1, 2)], untimed=untimed)
            assert g.time.prune(5).deleted == [2]
            assert edge_rows(g) == [("a", "b", None, None)]

    def test_nodes_that_ended_go_with_their_edges(self):
        g = ec.Graph()
        g.time.sync(table([("a", "b"), ("c", "d")]), 1, nodes=nodes("a", "b", "c", "d"))
        g.time.sync(table([("a", "b")]), 2, nodes=nodes("a", "b", "d"), max_ended=None)
        # c ended at 2: it and its edge go, though d stays, with no edges
        changes = g.time.prune(3)
        assert changes.nodes_deleted == [3] and changes.deleted == [2]
        assert sorted(g.get_node_df()["label"].to_list()) == ["a", "b", "d"]
        assert g.time.violations().height == 0

    def test_a_node_that_came_back_starts_again(self):
        g = ec.Graph()
        g.time.sync_nodes(nodes("a", "b"), 1)
        g.time.sync_nodes(nodes("a"), 3, max_ended=None)
        g.time.sync_nodes(nodes("a", "b"), 5)
        g.time.sync_nodes(nodes("a"), 7, max_ended=None)
        g.time.sync_nodes(nodes("a", "b"), 9)
        # Before 4, only b's first span is over
        changes = g.time.prune(4)
        assert changes.nodes_updated == [2]
        assert g.time.node_lifetimes().filter(pl.col("label") == "b").rows() == [
            (2, "b", 5, 7, False),
            (2, "b", 9, None, False),
        ]
        assert g.get_node(2).attributes["valid_from"] == 5
        # Before 9, its second is too
        g.time.prune(9)
        assert g.time.node_lifetimes().filter(pl.col("label") == "b").rows() == [
            (2, "b", 9, None, False)
        ]
        assert repr(g.time).count("pruned: before 9") == 1

    def test_drop_isolated(self):
        g = ec.Graph(edges_df=table([("a", "b"), ("b", "c")], t=[1, 3]), directed=True)
        g.add_node("z")
        g.set_time("t")
        changes = g.time.prune(2, drop_isolated=True)
        # a lost its only edge; z never had one, so it stays
        assert repr(changes) == "prune before 2: 1 deleted, 1 node deleted"
        assert sorted(g.get_node_df()["label"].to_list()) == ["b", "c", "z"]

    def test_drop_isolated_keeps_declared_lifetimes(self):
        g = ec.Graph()
        g.time.sync(table([("a", "b")]), 1, nodes=nodes("a", "b", "c"))
        g.time.sync(table([("b", "c")]), 2, max_ended=None)
        # a is still alive, so it stays though its edge ended
        assert g.time.prune(3, drop_isolated=True).nodes_deleted == []
        assert g.count_nodes() == 3

    def test_dry_run_and_revert(self):
        g = ec.Graph()
        g.time.sync(table([("a", "b"), ("b", "c")]), 1, nodes=nodes("a", "b", "c"))
        g.time.sync(table([("a", "b")]), 2, nodes=nodes("a", "b"), max_ended=None)
        g.time.sync(table([("a", "b")]), 4, nodes=nodes("a", "b", "c"))
        g.select_nodes_by_id([1])
        before = state(g)
        steps = len(g._steps)
        changes = g.time.prune(3, dry_run=True)
        assert repr(changes) == "dry run of prune before 3: 1 deleted, 1 node updated"
        assert state(g) == before and len(g._steps) == steps
        assert "pruned" not in repr(g.time)
        g.time.prune(3)
        assert state(g) != before
        assert g._steps[-1].method == "prune"
        assert g._steps[-1].delta.edges_removed == [("b", "c")]
        g.time.revert_last()
        assert state(g) == before
        assert g.get_selected_node_ids() == [1]
        assert "pruned" not in repr(g.time)
        assert g._steps[-1].delta.edges_added == [("b", "c")]

    def test_revert_puts_nodes_back(self):
        g = ec.Graph()
        g.time.sync(table([("a", "b"), ("c", "d"), ("d", "a")]), 1, nodes=nodes("a", "b", "c", "d"))
        g.time.sync(table([("a", "b")]), 2, nodes=nodes("a", "b", "d"), max_ended=None)
        before = state(g)
        neighbors = {n: sorted(g.get_neighbors(n)) for n in g.get_node_ids()}
        assert g.time.prune(3).nodes_deleted == [3]
        assert g._steps[-1].delta.nodes_removed == ["c"]
        g.time.revert_last()
        assert state(g) == before
        assert {n: sorted(g.get_neighbors(n)) for n in g.get_node_ids()} == neighbors
        assert g.get_id_from_label("c") == 3

    def test_the_latest_prune_is_shown(self):
        g = spans_graph([("a", "b", 1, 2)])
        g.time.prune(5)
        g.time.prune(3)
        assert "  pruned: before 5" in repr(g.time)
        g.time.revert_last()
        assert "  pruned: before 5" in repr(g.time)

    def test_checks(self):
        with pytest.raises(ValueError, match="no time is set"):
            ec.Graph(edges_df=table([("a", "b")])).time.prune(1)
        g = spans_graph([("a", "b", 1, 2)])
        with pytest.raises(TypeError, match="drop_isolated="):
            g.time.prune(1, drop_isolated=1)
        with pytest.raises(TypeError, match="dry_run="):
            g.time.prune(1, dry_run=None)


@st.composite
def prune_cases(draw):
    """A graph of spans or events on four nodes, as rows, and a time to prune before."""
    events = draw(st.booleans())
    rows = []
    for _ in range(draw(st.integers(0, 10))):
        s, t = draw(st.sampled_from("abcd")), draw(st.sampled_from("abcd"))
        if draw(st.integers(0, 5)) == 0:
            rows.append((s, t, None, None))
            continue
        start = draw(st.integers(0, 8))
        if events:
            end = start
        else:
            end = draw(st.one_of(st.none(), st.integers(start + 1, 10)))
        rows.append((s, t, start, end))
    return events, rows, draw(st.integers(0, 10)), draw(st.booleans())


@given(prune_cases())
@settings(max_examples=200, deadline=None)
def test_a_prune_keeps_the_graph_from_its_time_on(case):
    events, rows, before, drop_isolated = case
    assume(any(start is not None for *_, start, _ in rows))

    def make(rows):
        g = spans_graph(rows)
        return g.set_time("s") if events else g

    g, pruned = make(rows), make(rows)
    pruned.time.prune(before, drop_isolated=drop_isolated)

    def seen(view):
        return edge_rows(view)

    for t in range(before, 12):
        assert seen(g.time.at(t)) == seen(pruned.time.at(t))
        assert seen(g.time.window(t, 12)) == seen(pruned.time.window(t, 12))
    for label in pruned.get_node_df()["label"].to_list():
        assert g.time.earliest_arrival(label, start=before).rows() == (
            pruned.time.earliest_arrival(label, start=before).rows()
        )
    # And reverted, it's as it was
    kept = state(g)
    g.time.prune(before, drop_isolated=drop_isolated)
    g.time.revert_last()
    assert state(g) == kept
