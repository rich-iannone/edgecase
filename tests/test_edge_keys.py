"""Tests for edge keys (set_edge_key()) and add_edges_from_df()."""

import warnings

import edgecase as ec
import polars as pl
import pytest
from edgecase import NodeNotFoundError


def _rows(g):
    """(source label, target label, attributes) for every edge, in ID order."""
    out = []
    for edge_id in sorted(g.get_edge_ids()):
        e = g.get_edge(edge_id)
        out.append(
            (g.get_label_from_id(e.source), g.get_label_from_id(e.target), dict(e.attributes or {}))
        )
    return out


def ledger():
    """A directed graph of two transfers, keyed by their `tx`."""
    return (
        ec.Graph(directed=True)
        .set_edge_key("tx")
        .add_edges(
            [("ana", "ben", {"tx": 1, "amount": 50.0}), ("ben", "cy", {"tx": 2, "amount": 20.0})],
            auto_create_nodes=True,
        )
    )


def transfers(tx, sources, targets, amounts=None):
    columns = {"tx": tx, "source": sources, "target": targets}
    if amounts is not None:
        columns["amount"] = amounts
    return pl.DataFrame(columns)


class TestSetEdgeKey:
    def test_get_edge_key(self):
        g = ec.Graph()
        assert g.get_edge_key() is None
        assert g.set_edge_key("tx") is g
        assert g.get_edge_key() == ("tx",)
        g.set_edge_key(["source", "target", "rel"])
        assert g.get_edge_key() == ("source", "target", "rel")
        g.set_edge_key(None)
        assert g.get_edge_key() is None

    def test_existing_duplicates_raise(self):
        g = ec.Graph().add_edges(
            [("a", "b", {"tx": 1}), ("b", "c", {"tx": 1})], auto_create_nodes=True
        )
        with pytest.raises(ValueError, match="both have tx = 1"):
            g.set_edge_key("tx")
        assert g.get_edge_key() is None

    @pytest.mark.parametrize(
        ("columns", "error", "message"),
        [
            ([], ValueError, "at least one column"),
            (("source", "weight"), ValueError, "the weight can't be part"),
            (5, TypeError, "an attribute name or a tuple"),
            ({"tx": 1}, TypeError, "an attribute name or a tuple"),
        ],
    )
    def test_bad_keys(self, columns, error, message):
        with pytest.raises(error, match=message):
            ec.Graph().set_edge_key(columns)

    def test_unhashable_value_raises(self):
        g = ec.Graph().add_edges([("a", "b", {"tx": [1]})], auto_create_nodes=True)
        with pytest.raises(TypeError, match="isn't hashable"):
            g.set_edge_key("tx")

    def test_add_edge_with_a_taken_key_raises(self):
        g = ledger()
        with pytest.raises(ValueError, match="edge 2 already has the edge key tx = 2"):
            g.add_edge("cy", "ana", tx=2)
        assert g.count_edges() == 2

    def test_add_edges_is_all_or_nothing(self):
        g = ledger()
        with pytest.raises(ValueError, match="tx = 1"):
            g.add_edges([("cy", "ana", {"tx": 3}), ("cy", "ben", {"tx": 1})])
        assert g.count_edges() == 2

    def test_a_key_given_twice_in_one_call_raises(self):
        g = ledger()
        with pytest.raises(ValueError):
            g.add_edges([("cy", "ana", {"tx": 3}), ("cy", "ben", {"tx": 3})])
        assert g.count_edges() == 2

    def test_numbers_python_counts_as_equal_are_one_key(self):
        g = ledger()
        with pytest.raises(ValueError, match="tx"):
            g.add_edge("cy", "ana", tx=1.0)

    def test_a_missing_part_means_no_key(self):
        g = ledger()
        g.add_edge("cy", "ana")
        g.add_edge("cy", "ben")
        g.add_edge("cy", "ben", tx=None)
        assert g.count_edges() == 5

    def test_writing_a_taken_key_raises(self):
        g = ledger()
        second = sorted(g.get_edge_ids())[1]
        with pytest.raises(ValueError, match="edge 1 already has the edge key tx = 1"):
            g.set_edge_attrs("tx", {second: 1})
        assert [attrs["tx"] for _, _, attrs in _rows(g)] == [1, 2]

    def test_writing_a_free_key_moves_it(self):
        g = ledger()
        second = sorted(g.get_edge_ids())[1]
        g.set_edge_attrs("tx", {second: 7})
        g.add_edge("cy", "ana", tx=2)
        with pytest.raises(ValueError, match="tx = 7"):
            g.add_edge("cy", "ana", tx=7)

    def test_removing_an_edge_frees_its_key(self):
        g = ledger()
        g.delete_edge_by_id(sorted(g.get_edge_ids())[0])
        g.add_edge("cy", "ana", tx=1)
        assert g.count_edges() == 2

    def test_endpoints_in_a_directed_key(self):
        g = ec.Graph(directed=True).set_edge_key(("source", "target"))
        g.add_edges([("a", "b"), ("b", "a")], auto_create_nodes=True)
        with pytest.raises(ValueError, match=r"\(source, target\) = \('a', 'b'\)"):
            g.add_edge("a", "b")

    def test_endpoints_in_an_undirected_key_match_either_way(self):
        g = ec.Graph().set_edge_key(("source", "target")).add_nodes(["a", "b"])
        g.add_edge("a", "b")
        with pytest.raises(ValueError, match="already has the edge key"):
            g.add_edge("b", "a")
        assert g.count_edges() == 1

    def test_reversing_onto_a_taken_key_raises(self):
        g = ec.Graph(directed=True).set_edge_key(("source", "target"))
        g.add_edges([("a", "b"), ("b", "a"), ("b", "c")], auto_create_nodes=True)
        ids = sorted(g.get_edge_ids())
        with pytest.raises(ValueError, match="already has the edge key"):
            g.select_edges_by_id(ids[:1]).rev_edge_dir_ws()
        assert [(s, t) for s, t, _ in _rows(g)] == [("a", "b"), ("b", "a"), ("b", "c")]

    def test_reversing_onto_a_free_key(self):
        g = ec.Graph(directed=True).set_edge_key(("source", "target"))
        g.add_edges([("a", "b"), ("b", "c")], auto_create_nodes=True)
        g.select_edges_by_id(sorted(g.get_edge_ids())[1:]).rev_edge_dir_ws()
        with pytest.raises(ValueError, match="already has the edge key"):
            g.add_edge("c", "b")
        g.add_edge("b", "c")

    @pytest.mark.parametrize("method", ["reverse", "to_undirected", "copy_edges"])
    def test_derived_graphs_keep_the_key(self, method):
        g = ledger()
        if method == "copy_edges":
            derived = g.edge_subgraph(sorted(g.get_edge_ids())[:1])
        else:
            derived = getattr(g, method)()
        assert derived.get_edge_key() == ("tx",)
        with pytest.raises(ValueError, match="tx = 1"):
            derived.add_edge("ben", "ana", tx=1)

    def test_a_derived_graph_with_clashing_keys_has_none(self):
        g = ec.Graph().set_edge_key("tx")
        g.add_edges([("a", "b", {"tx": 1})], auto_create_nodes=True)
        with pytest.warns(UserWarning, match="has no edge key, since edges 1 and 2 both have"):
            directed = g.to_directed()
        assert directed.count_edges() == 2
        assert directed.get_edge_key() is None
        assert g.get_edge_key() == ("tx",)


class TestAddEdgesFromDf:
    def test_adds_a_row_per_edge(self):
        df = pl.DataFrame(
            {"who": ["ana", "ben", "ana"], "whom": ["ben", "cy", "cy"], "since": [1, 2, 3]}
        )
        g = ec.Graph(directed=True)
        assert g.add_edges_from_df(df, source="who", target="whom") is g
        assert _rows(g) == [
            ("ana", "ben", {"since": 1}),
            ("ben", "cy", {"since": 2}),
            ("ana", "cy", {"since": 3}),
        ]
        assert [g.get_label_from_id(i) for i in sorted(g.get_node_ids())] == ["ana", "ben", "cy"]

    def test_existing_nodes_are_used(self):
        g = ec.Graph(directed=True).add_nodes(["cy", "ana"])
        g.add_edges_from_df(transfers([1], ["ana"], ["ben"]))
        assert [g.get_label_from_id(i) for i in sorted(g.get_node_ids())] == ["cy", "ana", "ben"]

    def test_weight_rel_and_shared_attributes(self):
        df = pl.DataFrame(
            {"s": ["a", "b"], "t": ["b", "c"], "w": [1, 2], "kind": ["x", "y"], "n": [None, 5]}
        )
        g = ec.Graph(directed=True).add_edges_from_df(
            df, source="s", target="t", weight="w", rel="kind", n=0, src="file"
        )
        edges = [g.get_edge(i) for i in sorted(g.get_edge_ids())]
        assert [e.weight for e in edges] == [1.0, 2.0]
        assert [g.get_edge_df()["rel"].to_list()] == [["x", "y"]]
        assert [_rows(g)[i][2]["n"] for i in range(2)] == [0, 5]
        assert all(attrs["src"] == "file" for _, _, attrs in _rows(g))

    def test_lazyframe_and_pandas(self):
        df = transfers([1, 2], ["a", "b"], ["b", "c"])
        lazy = ec.Graph(directed=True).add_edges_from_df(df.lazy())
        assert _rows(lazy) == [("a", "b", {"tx": 1}), ("b", "c", {"tx": 2})]
        pd = pytest.importorskip("pandas")
        pytest.importorskip("pyarrow")
        frame = pd.DataFrame({"source": ["a", "b"], "target": ["b", "c"], "tx": [1, 2]})
        assert _rows(ec.Graph(directed=True).add_edges_from_df(frame)) == _rows(lazy)

    def test_numeric_labels_are_strings(self):
        df = pl.DataFrame({"source": [1, 2], "target": [2, 3]})
        g = ec.Graph(directed=True).add_edges_from_df(df)
        assert [(s, t) for s, t, _ in _rows(g)] == [("1", "2"), ("2", "3")]

    def test_round_trip_ignores_the_id_column(self):
        g = ec.payments()
        copy = ec.Graph(directed=True).add_edges_from_df(g.get_edge_df(labels=True))
        assert (copy.count_nodes(), copy.count_edges()) == (g.count_nodes(), g.count_edges())

    def test_not_a_table_raises(self):
        with pytest.raises(TypeError, match="must be a Polars DataFrame"):
            ec.Graph().add_edges_from_df([("a", "b")])

    def test_missing_column_raises(self):
        with pytest.raises(ValueError, match="who"):
            ec.Graph().add_edges_from_df(transfers([1], ["a"], ["b"]), source="who")

    def test_null_endpoint_raises(self):
        df = pl.DataFrame({"source": ["a", None], "target": ["b", "c"]})
        g = ec.Graph()
        with pytest.raises(ValueError, match="'source' column has missing values"):
            g.add_edges_from_df(df)
        assert (g.count_nodes(), g.count_edges()) == (0, 0)

    def test_auto_create_nodes_false(self):
        g = ec.Graph(directed=True).add_nodes(["a"])
        with pytest.raises(NodeNotFoundError, match="'b'"):
            g.add_edges_from_df(transfers([1], ["a"], ["b"]), auto_create_nodes=False)
        assert (g.count_nodes(), g.count_edges()) == (1, 0)

    def test_one_step(self):
        g = ec.Graph(directed=True).add_edges_from_df(
            transfers([1, 2], ["a", "b"], ["b", "c"]), weight=None, note="x"
        )
        assert len(g.steps) == 1
        assert g.steps[-1].code == "G.add_edges_from_df(<2 rows>, note='x')"

    def test_end_settings_without_time_raise(self):
        with pytest.raises(ValueError, match="the graph has no time"):
            ec.Graph().add_edges_from_df(transfers([1], ["a"], ["b"]), end_inclusive=True)


class TestOnDuplicate:
    def test_error_is_the_default(self):
        g = ledger()
        with pytest.raises(ValueError, match="edge 2 already has the edge key tx = 2"):
            g.add_edges_from_df(transfers([3, 2], ["cy", "ben"], ["ana", "cy"]))
        assert g.count_edges() == 2
        with pytest.raises(ValueError, match="tx = 2"):
            g.add_edges_from_df(
                transfers([3, 2], ["cy", "ben"], ["ana", "cy"]), on_duplicate="error"
            )

    def test_a_key_twice_in_the_table_raises(self):
        g = ledger()
        with pytest.raises(ValueError):
            g.add_edges_from_df(transfers([5, 5], ["cy", "ben"], ["ana", "cy"]))
        assert g.count_edges() == 2

    def test_skip(self):
        g = ledger()
        g.add_edges_from_df(
            transfers([2, 3, 3], ["ben", "cy", "cy"], ["cy", "ana", "ben"]), on_duplicate="skip"
        )
        assert [attrs["tx"] for _, _, attrs in _rows(g)] == [1, 2, 3]
        assert _rows(g)[2][:2] == ("cy", "ana")
        assert g.steps[-1].narration == "1 edge added and 2 rows skipped."

    def test_skipping_twice_changes_nothing(self):
        df = transfers([1, 2, 3], ["a", "b", "c"], ["b", "c", "d"], [1.0, 2.0, 3.0])
        g = ec.Graph(directed=True).set_edge_key("tx").add_edges_from_df(df)
        before = (_rows(g), g.count_nodes())
        g.add_edges_from_df(df, on_duplicate="skip")
        assert (_rows(g), g.count_nodes()) == before

    def test_skip_makes_no_nodes_for_skipped_rows(self):
        g = ledger()
        g.add_edges_from_df(transfers([1], ["ana"], ["zed"]), on_duplicate="skip")
        assert not g.has_node("zed")

    def test_rows_without_a_key_are_always_added(self):
        g = ledger()
        df = transfers([None, None, 1], ["cy", "cy", "ana"], ["ana", "ana", "ben"])
        g.add_edges_from_df(df, on_duplicate="skip")
        assert g.count_edges() == 4

    def test_update(self):
        g = ledger()
        df = transfers([2, 3], ["ben", "cy"], ["cy", "ana"], [25.0, 5.0])
        g.add_edges_from_df(df, on_duplicate="update")
        assert _rows(g) == [
            ("ana", "ben", {"tx": 1, "amount": 50.0}),
            ("ben", "cy", {"tx": 2, "amount": 25.0}),
            ("cy", "ana", {"tx": 3, "amount": 5.0}),
        ]
        assert g.steps[-1].code == "G.add_edges_from_df(<2 rows>, on_duplicate='update')"

    def test_update_keeps_values_a_null_leaves_out(self):
        g = ledger()
        df = transfers([1], ["ana"], ["ben"], pl.Series([None], dtype=pl.Float64))
        g.add_edges_from_df(df, on_duplicate="update")
        assert _rows(g)[0][2] == {"tx": 1, "amount": 50.0}

    def test_update_with_other_ends_raises(self):
        g = ledger()
        with pytest.raises(ValueError, match="row 0 gives the edge with the key tx = 1 the ends"):
            g.add_edges_from_df(transfers([1], ["ana"], ["cy"]), on_duplicate="update")
        assert _rows(g)[0][:2] == ("ana", "ben")

    def test_update_by_endpoint_key(self):
        g = ec.Graph(directed=True).set_edge_key(("source", "target"))
        g.add_edges([("a", "b", {"n": 1})], auto_create_nodes=True)
        df = pl.DataFrame({"source": ["a", "b"], "target": ["b", "a"], "n": [2, 3]})
        g.add_edges_from_df(df, on_duplicate="update")
        assert _rows(g) == [("a", "b", {"n": 2}), ("b", "a", {"n": 3})]

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError, match="on_duplicate= must be one of"):
            ledger().add_edges_from_df(transfers([3], ["a"], ["b"]), on_duplicate="bogus")

    def test_without_a_key_raises(self):
        with pytest.raises(ValueError, match="the graph has no edge key"):
            ec.Graph().add_edges_from_df(transfers([3], ["a"], ["b"]), on_duplicate="skip")

    def test_missing_key_column_raises(self):
        g = ledger()
        with pytest.raises(ValueError, match="the table has no 'tx' column"):
            g.add_edges_from_df(transfers([3], ["a"], ["b"]).drop("tx"))

    def test_a_shared_attribute_can_give_the_key(self):
        g = ledger()
        g.add_edges_from_df(transfers([3], ["a"], ["b"]).drop("tx"), tx=9)
        with pytest.raises(ValueError, match="tx = 9"):
            g.add_edge("a", "b", tx=9)

    def test_an_id_key_column_raises(self):
        g = ec.Graph(directed=True).set_edge_key("id")
        with pytest.raises(ValueError, match="'id' column is ignored"):
            g.add_edges_from_df(pl.DataFrame({"id": [1], "source": ["a"], "target": ["b"]}))

    def test_undirected_skip_matches_either_way(self):
        g = ec.Graph().set_edge_key(("source", "target"))
        g.add_edges_from_df(pl.DataFrame({"source": ["a"], "target": ["b"]}))
        g.add_edges_from_df(
            pl.DataFrame({"source": ["b", "b"], "target": ["a", "c"]}), on_duplicate="skip"
        )
        assert [(s, t) for s, t, _ in _rows(g)] == [("a", "b"), ("b", "c")]


class TestBatchEndSettings:
    def spans(self, **options):
        return (
            ec.Graph(directed=True)
            .add_edges([("a", "b", {"start": 1, "stop": 3})], auto_create_nodes=True)
            .set_time("start", end="stop", **options)
        )

    def test_matching_settings_pass(self):
        g = self.spans(end_inclusive=True)
        df = pl.DataFrame({"source": ["b"], "target": ["c"], "start": [2], "stop": [4]})
        g.add_edges_from_df(df, end_inclusive=True)
        assert g.count_edges() == 2

    def test_other_end_inclusive_raises(self):
        g = self.spans()
        df = pl.DataFrame({"source": ["b"], "target": ["c"], "start": [2], "stop": [4]})
        with pytest.raises(ValueError, match="isn't how the graph reads its ends"):
            g.add_edges_from_df(df, end_inclusive=True)
        assert g.count_edges() == 1

    def test_other_open_end_raises(self):
        g = self.spans()
        df = pl.DataFrame({"source": ["b"], "target": ["c"], "start": [2], "stop": [9999]})
        with pytest.raises(ValueError, match="open_end=9999 isn't the graph's"):
            g.add_edges_from_df(df, open_end=9999)

    def test_upserts_check_them_too(self):
        g = self.spans()
        with pytest.raises(ValueError, match="isn't how the graph reads its ends"):
            g.upsert_edges([("b", "c", {"start": 2, "stop": 4})], end_inclusive=True)
        with pytest.raises(ValueError, match="isn't the graph's"):
            g.upsert_nodes(["d"], open_end=0)

    def test_spans_need_the_end_column(self):
        g = self.spans()
        with pytest.raises(ValueError, match="stop"):
            g.add_edges_from_df(pl.DataFrame({"source": ["b"], "target": ["c"], "start": [2]}))

    def test_new_edges_are_timed(self):
        g = self.spans()
        df = pl.DataFrame({"source": ["b"], "target": ["c"], "start": [5], "stop": [None]})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            g.add_edges_from_df(df)
        assert g.time.at(10).count_edges() == 1
