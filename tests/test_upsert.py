"""Tests for upsert_nodes() and upsert_edges()."""

import math

import edgecase as ec
import polars as pl
import pytest
from edgecase import NodeNotFoundError
from hypothesis import given, settings
from hypothesis import strategies as st


def _nodes(g):
    """(label, attributes) for every node, in ID order."""
    return [
        (g.get_label_from_id(node_id), dict(g.get_node(node_id).attributes or {}))
        for node_id in sorted(g.get_node_ids())
    ]


def _edges(g):
    """(source label, target label, weight, attributes) for every edge, in ID order."""
    out = []
    for edge_id in sorted(g.get_edge_ids()):
        e = g.get_edge(edge_id)
        out.append(
            (
                g.get_label_from_id(e.source),
                g.get_label_from_id(e.target),
                e.weight,
                dict(e.attributes or {}),
            )
        )
    return out


def _attrs(g, label):
    attrs = dict(g.get_node(g.get_id_from_label(label)).attributes or {})
    attrs.pop("type", None)
    return attrs


class TestUpsertNodes:
    def test_adds_new_and_merges_existing(self):
        g = ec.Graph().add_nodes(["A", "B"], team="red")
        result = g.upsert_nodes(["B", "C"], team="blue")
        assert result is g
        assert [label for label, _ in _nodes(g)] == ["A", "B", "C"]
        assert [_attrs(g, label)["team"] for label in "ABC"] == ["red", "blue", "blue"]

    def test_keeps_the_node_id(self):
        g = ec.Graph().add_nodes(["A", "B"])
        before = g.get_id_from_label("B")
        g.upsert_nodes([("B", {"x": 1})])
        assert g.get_id_from_label("B") == before
        assert g.count_nodes() == 2

    def test_untouched_attributes_stay(self):
        g = ec.Graph().add_nodes([("A", {"x": 1, "y": 2})])
        g.upsert_nodes([("A", {"y": 3})])
        assert _attrs(g, "A") == {"x": 1, "y": 3}

    def test_keep(self):
        g = ec.Graph().add_nodes([("A", {"x": 1})])
        g.upsert_nodes([("A", {"x": 2, "y": 5})], combine="keep")
        assert _attrs(g, "A") == {"x": 1, "y": 5}

    def test_append(self):
        g = ec.Graph().add_nodes([("A", {"x": "old"})])
        g.upsert_nodes([("A", {"x": "new"}), ("A", {"x": ["more", "new"]})], combine="append")
        assert _attrs(g, "A") == {"x": ["old", "new", "more", "new"]}

    def test_append_and_union_start_a_list_on_a_new_node(self):
        g = ec.Graph().upsert_nodes(
            [("A", {"x": "a", "y": "b"})], combine={"x": "append", "y": "union"}
        )
        assert _attrs(g, "A") == {"x": ["a"], "y": ["b"]}

    def test_union(self):
        g = ec.Graph().upsert_nodes(
            [("A", {"x": "c1"}), ("A", {"x": "c2"}), ("A", {"x": ["c1", "c3"]})],
            combine="union",
        )
        assert _attrs(g, "A") == {"x": ["c1", "c2", "c3"]}

    def test_union_of_values_that_cant_be_hashed(self):
        g = ec.Graph().upsert_nodes(
            [("A", {"x": [1, 2]}), ("A", {"x": [2, [3]]}), ("A", {"x": [[3], 1.0, True, 4]})],
            combine="union",
        )
        assert _attrs(g, "A") == {"x": [1, 2, [3], 4]}

    @pytest.mark.parametrize("policy", ["append", "union"])
    def test_a_collected_list_is_a_plain_list_that_later_calls_leave_alone(self, policy):
        g = ec.Graph().upsert_nodes([("A", {"x": "c1"}), ("A", {"x": "c2"})], combine=policy)
        stored = g.get_node(g.get_id_from_label("A")).attributes["x"]
        assert type(stored) is list
        g.upsert_nodes([("A", {"x": "c3"}), ("A", {"x": "c4"})], combine=policy)
        assert stored == ["c1", "c2"]
        assert _attrs(g, "A") == {"x": ["c1", "c2", "c3", "c4"]}

    def test_an_error_leaves_a_collected_list_as_it_was(self):
        g = ec.Graph().upsert_nodes([("A", {"x": "c1"})], combine="union")
        with pytest.raises(ValueError):
            g.upsert_nodes([("A", {"x": "c2"}), ("A", {"x": "c3"}), (None, {})], combine="union")
        assert _attrs(g, "A") == {"x": ["c1"]}

    @pytest.mark.parametrize(("policy", "expected"), [("sum", 9), ("max", 5), ("min", 1)])
    def test_numeric_policies(self, policy, expected):
        items = [("A", {"n": 3}), ("A", {"n": 5}), ("A", {"n": 1})]
        g = ec.Graph().upsert_nodes(items, combine=policy)
        assert _attrs(g, "A") == {"n": expected}

    def test_function_policy_called_only_with_an_old_value(self):
        calls = []

        def longer(old, new):
            calls.append((old, new))
            return old if len(old) >= len(new) else new

        g = ec.Graph().upsert_nodes(
            [("A", {"d": "short"}), ("A", {"d": "much longer"}), ("A", {"d": "mid"})],
            combine={"d": longer},
        )
        assert _attrs(g, "A") == {"d": "much longer"}
        assert calls == [("short", "much longer"), ("much longer", "mid")]

    def test_policies_by_attribute_default_to_replace(self):
        g = ec.Graph().upsert_nodes(
            [("A", {"n": 1, "s": "x"}), ("A", {"n": 2, "s": "y"})], combine={"n": "sum"}
        )
        assert _attrs(g, "A") == {"n": 3, "s": "y"}

    def test_none_never_overwrites(self):
        g = ec.Graph().add_nodes([("A", {"x": 1})])
        g.upsert_nodes([("A", {"x": None, "y": None})])
        assert _attrs(g, "A") == {"x": 1}

    def test_dict_input(self):
        g = ec.Graph().add_nodes(["A"])
        g.upsert_nodes({"A": {"x": 1}, "B": {"x": 2}})
        assert [(label, attrs.get("x")) for label, attrs in _nodes(g)] == [("A", 1), ("B", 2)]

    def test_labels_become_strings(self):
        g = ec.Graph().upsert_nodes([1, 2, 1])
        assert [label for label, _ in _nodes(g)] == ["1", "2"]

    def test_type(self):
        g = ec.Graph().upsert_nodes(["A", ("B", {"type": "ORG"})], type="PERSON")
        types = {label: attrs.get("type") for label, attrs in _nodes(g)}
        assert types == {"A": "PERSON", "B": "ORG"}
        g.upsert_nodes(["A"])
        assert g.get_node(g.get_id_from_label("A")).attributes["type"] == "PERSON"

    def test_shared_attrs_give_way_to_the_item(self):
        g = ec.Graph().upsert_nodes(["A", ("B", {"src": "own"})], src="shared")
        assert [attrs["src"] for _, attrs in _nodes(g)] == ["shared", "own"]

    def test_dataframe(self):
        g = ec.Graph().add_nodes([("Bob", {"n": 1})])
        df = pl.DataFrame({"id": [7, 8], "label": ["Bob", "Dan"], "n": [2, None]})
        g.upsert_nodes(df, combine={"n": "sum"})
        assert _attrs(g, "Bob") == {"n": 3}
        assert _attrs(g, "Dan") == {}
        assert g.get_id_from_label("Dan") == 2

    def test_dataframe_round_trip_adds_up(self):
        g = ec.Graph().add_nodes([("A", {"n": 1}), ("B", {"n": 2})])
        g.upsert_nodes(g.get_node_df().drop("degree"), combine={"n": "sum"})
        assert [_attrs(g, label)["n"] for label in "AB"] == [2, 4]

    def test_dataframe_needs_a_label_column(self):
        with pytest.raises(ValueError, match="'label' column"):
            ec.Graph().upsert_nodes(pl.DataFrame({"name": ["A"]}))

    def test_label_none_raises(self):
        with pytest.raises(ValueError, match="needs a label"):
            ec.Graph().upsert_nodes(pl.DataFrame({"label": ["A", None]}))

    def test_label_attribute_raises(self):
        with pytest.raises(ValueError, match="'label' can't be an attribute"):
            ec.Graph().upsert_nodes([("A", {"label": "B"})])

    @pytest.mark.parametrize("combine", ["merge", {"x": "avg"}, 3])
    def test_unknown_policy_raises(self, combine):
        with pytest.raises(ValueError, match="must be one of"):
            ec.Graph().upsert_nodes(["A"], combine=combine)

    def test_bad_item_shape_raises(self):
        with pytest.raises(TypeError):
            ec.Graph().upsert_nodes([("A", "B", "C")])

    def test_error_leaves_the_graph_unchanged(self):
        g = ec.Graph().add_nodes([("A", {"n": 1})])
        before = _nodes(g)
        with pytest.raises(TypeError, match="needs numbers"):
            g.upsert_nodes([("A", {"n": 2}), ("B", {"n": 1}), ("A", {"n": "x"})], combine="sum")
        assert _nodes(g) == before
        assert len(g.steps) == 1

    def test_one_step_per_call(self):
        g = ec.Graph().add_nodes(["A"])
        g.upsert_nodes([("A", {"n": 1}), ("B", {"n": 1}), ("C", {}), ("B", {"n": 2})])
        assert len(g.steps) == 2
        step = g.steps[1]
        assert step.method == "upsert_nodes"
        assert step.kind == "build_nodes"
        assert step.narration == "2 nodes added and 1 node merged."
        assert step.delta.nodes_added == ["B", "C"]
        assert step.delta.nodes_mutated == ["A"]
        assert step.delta.attrs_changed == {"n": 1}
        assert step.code == "G.upsert_nodes(['A', 'B', 'C'])"

    def test_step_code_shows_functions_by_name(self):
        def pick(old, new):
            return old

        g = ec.Graph().upsert_nodes(["A"], combine={"x": pick, "n": "sum"})
        assert g.steps[0].code == "G.upsert_nodes(['A'], combine={'x': pick, 'n': 'sum'})"

    def test_empty(self):
        g = ec.Graph().upsert_nodes([])
        assert g.count_nodes() == 0
        assert g.steps[0].narration == "No nodes given."


class TestUpsertEdges:
    def test_merges_and_adds(self):
        g = ec.Graph(directed=True).add_edges([("A", "B", 1)], rel="knows", auto_create_nodes=True)
        result = g.upsert_edges(
            [("A", "B", 1), ("B", "C", 1)],
            rel="knows",
            combine={"weight": "sum"},
            auto_create_nodes=True,
        )
        assert result is g
        assert _edges(g) == [
            ("A", "B", 2.0, {"rel": "knows"}),
            ("B", "C", 1.0, {"rel": "knows"}),
        ]

    def test_default_key_tells_rels_apart(self):
        g = ec.Graph(directed=True).add_nodes(["A", "B"])
        g.upsert_edges([("A", "B", {"rel": "x"}), ("A", "B", {"rel": "y"}), ("A", "B")])
        assert [attrs.get("rel") for *_, attrs in _edges(g)] == ["x", "y", None]
        g.upsert_edges([("A", "B", {"rel": "y", "n": 1})])
        assert g.count_edges() == 3
        assert _edges(g)[1][3] == {"rel": "y", "n": 1}

    def test_key_of_endpoints_only(self):
        g = ec.Graph(directed=True).add_nodes(["A", "B"])
        g.upsert_edges(
            [("A", "B", {"rel": "x"}), ("A", "B", {"rel": "y"})],
            key=("source", "target"),
            combine={"rel": "union"},
        )
        assert _edges(g) == [("A", "B", None, {"rel": ["x", "y"]})]

    def test_key_with_another_attribute(self):
        g = ec.Graph(directed=True).add_nodes(["A", "B"])
        items = [("A", "B", {"kind": "a", "n": 1}), ("A", "B", {"kind": "b", "n": 1})] * 2
        g.upsert_edges(items, key=("source", "target", "kind"), combine={"n": "sum"})
        assert [attrs for *_, attrs in _edges(g)] == [
            {"kind": "a", "n": 2},
            {"kind": "b", "n": 2},
        ]

    def test_key_attributes_are_not_combined(self):
        g = ec.Graph(directed=True).add_nodes(["A", "B"])
        g.upsert_edges([("A", "B", {"rel": "x"})] * 3, combine="append")
        assert _edges(g) == [("A", "B", None, {"rel": "x"})]

    def test_undirected_matches_either_way_round(self):
        g = ec.Graph().add_nodes(["A", "B"]).add_edge("A", "B", weight=1)
        g.upsert_edges([("B", "A", 1), ("A", "B", 1), ("B", "A", 1)], combine="sum")
        assert _edges(g) == [("A", "B", 4.0, {})]

    def test_undirected_new_edges_match_either_way_round(self):
        g = ec.Graph().upsert_edges(
            [("A", "B", 1), ("B", "A", 1)], combine="sum", auto_create_nodes=True
        )
        assert _edges(g) == [("A", "B", 2.0, {})]

    def test_directed_keeps_directions_apart(self):
        g = ec.Graph(directed=True).upsert_edges(
            [("A", "B", 1), ("B", "A", 1)], combine="sum", auto_create_nodes=True
        )
        assert _edges(g) == [("A", "B", 1.0, {}), ("B", "A", 1.0, {})]

    def test_lowest_id_parallel_edge_takes_the_merge(self):
        g = ec.Graph(directed=True).add_edges(
            [("A", "B", 1), ("A", "C", 1), ("A", "B", 1)], auto_create_nodes=True
        )
        g.delete_edge_by_id(1)
        g.add_edge("A", "B", weight=1)
        g.upsert_edges([("A", "B", 5)], combine="sum")
        weights = {edge_id: g.get_edge(edge_id).weight for edge_id in g.get_edge_ids()}
        assert weights == {2: 1.0, 3: 6.0, 4: 1.0}

    def test_existing_weight_combines(self):
        g = ec.Graph(directed=True).add_edges([("A", "B", 3.0)], auto_create_nodes=True)
        g.upsert_edges([("A", "B", 1.0)], combine={"weight": "max"})
        assert _edges(g)[0][2] == 3.0
        g.upsert_edges([("A", "B", 7.0)], combine={"weight": "max"})
        assert _edges(g)[0][2] == 7.0

    def test_weight_fills_a_gap(self):
        g = ec.Graph(directed=True).add_edges([("A", "B")], auto_create_nodes=True)
        g.upsert_edges([("A", "B", 2)], combine="sum")
        assert _edges(g)[0][2] == 2.0

    def test_weight_must_stay_a_number(self):
        g = ec.Graph(directed=True).add_edges([("A", "B", 1.0)], auto_create_nodes=True)
        with pytest.raises(TypeError, match="weight must be a number"):
            g.upsert_edges([("A", "B", 2.0)], combine="append")
        with pytest.raises(TypeError, match="weight must be a number"):
            g.upsert_edges([("A", "C", {"weight": "heavy"})], auto_create_nodes=True)
        assert _edges(g) == [("A", "B", 1.0, {})]
        assert g.count_nodes() == 2

    def test_nan_weight_raises(self):
        g = ec.Graph(directed=True).add_nodes(["A", "B"])
        with pytest.raises(ValueError, match="NaN"):
            g.upsert_edges([("A", "B", math.nan)])
        assert g.count_edges() == 0

    def test_shared_rel_and_weight_give_way_to_the_item(self):
        g = ec.Graph(directed=True).add_nodes(["A", "B", "C"])
        g.upsert_edges([("A", "B"), ("B", "C", 2, {"rel": "own"})], rel="shared", weight=1)
        assert _edges(g) == [
            ("A", "B", 1.0, {"rel": "shared"}),
            ("B", "C", 2.0, {"rel": "own"}),
        ]

    def test_ids_and_labels_as_endpoints(self):
        g = ec.Graph(directed=True).add_nodes(["A", "B"])
        a, b = g.get_id_from_label("A"), g.get_id_from_label("B")
        g.upsert_edges([(a, b, 1), ("A", "B", 1)], combine="sum")
        assert _edges(g) == [("A", "B", 2.0, {})]

    def test_missing_node_raises_and_changes_nothing(self):
        g = ec.Graph(directed=True).add_nodes(["A", "B"])
        with pytest.raises(NodeNotFoundError, match="auto_create_nodes=True"):
            g.upsert_edges([("A", "B"), ("A", "Z")])
        with pytest.raises(NodeNotFoundError):
            g.upsert_edges([("A", "B"), (0, 99)])
        assert g.count_edges() == 0

    def test_auto_create_nodes(self):
        g = ec.Graph(directed=True).add_nodes(["A"])
        g.upsert_edges([("A", "B"), ("B", "C"), ("C", "C")], auto_create_nodes=True)
        assert [label for label, _ in _nodes(g)] == ["A", "B", "C"]
        assert [(s, t) for s, t, *_ in _edges(g)] == [("A", "B"), ("B", "C"), ("C", "C")]

    def test_error_leaves_auto_created_nodes_out(self):
        g = ec.Graph(directed=True).add_nodes(["A"])
        with pytest.raises(TypeError):
            g.upsert_edges(
                [("A", "B", {"n": 1}), ("A", "B", {"n": "x"})],
                combine="sum",
                auto_create_nodes=True,
            )
        assert g.count_nodes() == 1
        assert g.count_edges() == 0
        assert len(g.steps) == 1

    def test_dataframe_round_trip(self):
        g = ec.Graph(directed=True).add_edges(
            [("A", "B", 1, {"rel": "x"}), ("B", "C", 2, {"rel": "y"})], auto_create_nodes=True
        )
        g.upsert_edges(g.get_edge_df(labels=True), combine={"weight": "sum"})
        assert [w for *_, w, _ in _edges(g)] == [2.0, 4.0]

    def test_dataframe_nulls_are_not_given(self):
        g = ec.Graph(directed=True).add_edges([("A", "B", 1, {"n": 5})], auto_create_nodes=True)
        df = pl.DataFrame({"source": ["A"], "target": ["B"], "weight": [None], "n": [None]})
        g.upsert_edges(df.with_columns(pl.col("weight").cast(pl.Float64)))
        assert _edges(g) == [("A", "B", 1.0, {"n": 5})]

    def test_dataframe_needs_source_and_target(self):
        with pytest.raises(ValueError, match="'source' and 'target' columns"):
            ec.Graph().upsert_edges(pl.DataFrame({"source": ["A"]}))

    @pytest.mark.parametrize("key", [(), ("source", 1), 5])
    def test_bad_key_raises(self, key):
        g = ec.Graph().add_nodes(["A", "B"])
        with pytest.raises(ValueError, match="an edge key must be"):
            g.upsert_edges([("A", "B")], key=key)

    def test_reserved_attribute_raises(self):
        g = ec.Graph().add_nodes(["A", "B"])
        with pytest.raises(ValueError, match="'source' can't be an attribute"):
            g.upsert_edges([("A", "B", {"source": "doc1"})])

    def test_one_step_per_call(self):
        g = ec.Graph(directed=True).add_edges([("A", "B", 1)], auto_create_nodes=True)
        g.upsert_edges(
            [("A", "B", 1), ("B", "C", 1), ("A", "B", 1)],
            combine={"weight": "sum"},
            auto_create_nodes=True,
        )
        assert len(g.steps) == 2
        step = g.steps[1]
        assert step.method == "upsert_edges"
        assert step.kind == "build_edges"
        assert step.narration == "1 edge added and 1 edge merged."
        assert step.delta.nodes_added == ["C"]
        assert step.delta.edges_added == [("B", "C")]
        assert step.delta.edges_mutated == [("A", "B")]
        assert step.delta.attrs_changed == {"weight": 1}
        assert step.code == ("G.upsert_edges([('A', 'B'), ('B', 'C')], combine={'weight': 'sum'})")

    def test_step_code_shows_a_non_default_key(self):
        g = ec.Graph().add_nodes(["A", "B"])
        g.upsert_edges([("A", "B")], rel="x", key=("source", "target"))
        assert g.steps[1].code == "G.upsert_edges([('A', 'B')], rel='x', key=('source', 'target'))"


_LABELS = st.sampled_from(["A", "B", "C", "D"])
_NODE_ITEMS = st.lists(
    st.tuples(
        _LABELS,
        st.fixed_dictionaries(
            {},
            optional={
                "n": st.integers(-5, 5),
                "tag": st.sampled_from(["x", "y", "z"]),
                "note": st.sampled_from(["p", "q"]),
            },
        ),
    ),
    max_size=12,
)
_EDGE_ITEMS = st.lists(
    st.tuples(
        _LABELS,
        _LABELS,
        st.integers(1, 3),
        st.fixed_dictionaries(
            {},
            optional={"rel": st.sampled_from(["r", "s"]), "tag": st.sampled_from(["x", "y"])},
        ),
    ),
    max_size=12,
)
_COMBINE = {"n": "sum", "tag": "union", "note": "append", "weight": "sum"}


class TestBatchEqualsOneAtATime:
    """Upserting a batch gives the graph that upserting its items one call at a time gives."""

    @settings(max_examples=150, deadline=None)
    @given(start=_NODE_ITEMS, items=_NODE_ITEMS)
    def test_nodes(self, start, items):
        batch = ec.Graph().upsert_nodes(start, combine=_COMBINE)
        single = ec.Graph().upsert_nodes(start, combine=_COMBINE)
        batch.upsert_nodes(items, combine=_COMBINE)
        for item in items:
            single.upsert_nodes([item], combine=_COMBINE)
        assert _nodes(batch) == _nodes(single)

    @settings(max_examples=150, deadline=None)
    @given(directed=st.booleans(), start=_EDGE_ITEMS, items=_EDGE_ITEMS)
    def test_edges(self, directed, start, items):
        kwargs = {"combine": _COMBINE, "auto_create_nodes": True}
        batch = ec.Graph(directed=directed).upsert_edges(start, **kwargs)
        single = ec.Graph(directed=directed).upsert_edges(start, **kwargs)
        batch.upsert_edges(items, **kwargs)
        for item in items:
            single.upsert_edges([item], **kwargs)
        assert _nodes(batch) == _nodes(single)
        assert _edges(batch) == _edges(single)


class TestExamples:
    """The numbers quoted in the docstrings' examples on christmas_carol_extraction()."""

    def test_entities_from_the_text_units(self):
        found = ec.christmas_carol_extraction()["entities"]
        assert found.height == 328
        spirits = found.filter(title="SPIRITS")["type"].to_list()
        assert spirits == ["PERSON", "EVENT"]

        carol = ec.Graph().upsert_nodes(
            found.select(
                pl.col("title").alias("label"),
                "type",
                pl.col("description").alias("descriptions"),
                pl.col("text_unit_id").alias("text_unit_ids"),
                frequency=1,
            ),
            combine={
                "type": "keep",
                "frequency": "sum",
                "descriptions": "union",
                "text_unit_ids": "union",
            },
        )
        nodes = carol.get_node_df()
        top = (
            nodes.select(
                "label", "type", "frequency", pl.col("descriptions", "text_unit_ids").list.len()
            )
            .sort("frequency", "label", descending=[True, False])
            .head(5)
        )
        assert top.rows() == [
            ("SCROOGE", "PERSON", 41, 36, 36),
            ("CHRISTMAS", "EVENT", 12, 11, 10),
            ("JACOB MARLEY", "PERSON", 9, 7, 7),
            ("GHOST", "PERSON", 8, 7, 7),
            ("TINY TIM", "PERSON", 8, 8, 8),
        ]

        # The nodes of christmas_carol(), less their summaries
        columns = ["label", "type", "frequency", "descriptions", "text_unit_ids"]
        book = ec.christmas_carol().get_node_df().select(columns).sort("label")
        assert nodes.select(columns).sort("label").equals(book)

        # The drawing: the relationships added as edges, Scrooge joined to 115 of the others,
        # and four entities no relationship names
        rels = ec.christmas_carol_extraction()["relationships"]
        carol.upsert_edges(
            rels.select("source", "target", "weight"),
            key=("source", "target"),
            combine={"weight": "sum"},
        )
        assert (carol.count_nodes(), carol.count_edges()) == (179, 377)
        assert len(carol.get_neighbors("SCROOGE")) == 115
        alone = sorted(carol.get_label_from_id(node) for node in carol.isolates())
        assert alone == ["CRATCHIT'S WIFE", "FIRE", "SAINT DUNSTAN", "THE DEATH OF JACOB"]
        wife = found.filter(title="CRATCHIT'S WIFE")["description"].to_list()
        assert len(wife) == 1 and "Mrs. Cratchit" in wife[0]

    def test_relationships_from_the_text_units(self):
        found = ec.christmas_carol_extraction()["relationships"]
        assert found.height == 491
        assert found["weight"].max() <= 10
        pair = ["BOB CRATCHIT", "TINY TIM"]
        both = found.filter(pl.col("source").is_in(pair) & pl.col("target").is_in(pair))
        assert both.select("text_unit_id", "weight").rows() == [
            ("c21", 10),
            ("c22", 10),
            ("c23", 9),
            ("c33", 10),
            ("c36", 8),
            ("c38", 9),
        ]

        carol = ec.Graph().upsert_edges(
            found.select(
                "source",
                "target",
                "weight",
                pl.col("description").alias("descriptions"),
                pl.col("text_unit_id").alias("text_unit_ids"),
            ),
            key=("source", "target"),
            combine={"weight": "sum", "descriptions": "union", "text_unit_ids": "union"},
            auto_create_nodes=True,
        )
        assert (carol.count_nodes(), carol.count_edges()) == (175, 377)
        assert len(ec.christmas_carol().isolates()) == 179 - 175
        edges = carol.get_edge_df(labels=True)
        top = (
            edges.select("source", "target", "weight", pl.col("text_unit_ids").list.len())
            .sort("weight", "source", "target", descending=[True, False, False])
            .head(5)
        )
        assert top.rows() == [
            ("SCROOGE", "GHOST", 79, 7),
            ("SCROOGE", "JACOB MARLEY", 74, 7),
            ("SCROOGE", "CHRISTMAS", 57, 8),
            ("BOB CRATCHIT", "TINY TIM", 56, 6),
            ("SPIRIT", "SCROOGE", 45, 4),
        ]

        # The edges of christmas_carol()
        def pairs(g):
            return sorted(
                (tuple(sorted(r[:2])), r[2], sorted(r[3]), sorted(r[4]))
                for r in g.get_edge_df(labels=True)
                .select("source", "target", "weight", "descriptions", "text_unit_ids")
                .rows()
            )

        assert pairs(carol) == pairs(ec.christmas_carol())

        # The drawing: 13 edges of weight 30 or more, nine of them Scrooge's, and the rest the
        # Cratchits' triangle and Fred with his wife
        strong = edges.filter(pl.col("weight") >= 30).select("source", "target").rows()
        assert len(strong) == 13
        assert sum("SCROOGE" in edge for edge in strong) == 9
        others = sorted(tuple(sorted(edge)) for edge in strong if "SCROOGE" not in edge)
        assert others == [
            ("BOB CRATCHIT", "MRS. CRATCHIT"),
            ("BOB CRATCHIT", "TINY TIM"),
            ("FRED", "SCROOGE'S NIECE"),
            ("MRS. CRATCHIT", "TINY TIM"),
        ]
        drawn = carol.edge_subgraph(edges.filter(pl.col("weight") >= 30)["id"].to_list())
        assert {"JACOB MARLEY", "MARLEY"} <= set(drawn.get_node_df()["label"])


def _ledger():
    """A directed graph of two transfers, keyed by their `tx`."""
    return (
        ec.Graph(directed=True)
        .set_edge_key("tx")
        .add_edges(
            [("ana", "ben", {"tx": 1, "amount": 50}), ("ben", "cy", {"tx": 2, "amount": 20})],
            auto_create_nodes=True,
        )
    )


class TestUpsertEdgesByKey:
    def test_the_graph_key_is_the_default(self):
        g = _ledger()
        g.upsert_edges([("ben", "cy", {"tx": 2, "amount": 25}), ("cy", "ana", {"tx": 3})])
        assert _edges(g) == [
            ("ana", "ben", None, {"tx": 1, "amount": 50}),
            ("ben", "cy", None, {"tx": 2, "amount": 25}),
            ("cy", "ana", None, {"tx": 3}),
        ]

    def test_a_key_without_the_endpoints(self):
        g = ec.Graph(directed=True).add_edges(
            [("a", "b", {"tx": 1}), ("b", "c", {"tx": 2})], auto_create_nodes=True
        )
        g.upsert_edges([("b", "c", {"tx": 2, "n": 5})], key="tx")
        assert _edges(g)[1] == ("b", "c", None, {"tx": 2, "n": 5})

    def test_other_endpoints_raise(self):
        g = _ledger()
        with pytest.raises(ValueError, match="the ends 'ben' and 'ana', but edge 2 has them"):
            g.upsert_edges([("ben", "ana", {"tx": 2, "amount": 1})])
        assert _edges(g)[1] == ("ben", "cy", None, {"tx": 2, "amount": 20})

    def test_an_explicit_key_other_than_the_graphs(self):
        g = _ledger()
        g.upsert_edges([("ana", "ben", {"amount": 5})], key=("source", "target"), combine="sum")
        assert _edges(g)[0][3] == {"tx": 1, "amount": 55}

    def test_a_dataframe(self):
        g = _ledger()
        df = pl.DataFrame({"source": ["ben"], "target": ["cy"], "tx": [2], "amount": [30]})
        g.upsert_edges(df)
        assert _edges(g)[1][3] == {"tx": 2, "amount": 30}
        with pytest.raises(ValueError, match="no 'tx' column"):
            g.upsert_edges(df.drop("tx"))

    def test_a_lazyframe(self):
        g = _ledger()
        df = pl.DataFrame({"source": ["ben"], "target": ["cy"], "tx": [2], "amount": [30]})
        g.upsert_edges(df.lazy())
        assert _edges(g)[1][3] == {"tx": 2, "amount": 30}

    def test_new_endpoints_are_created(self):
        g = _ledger()
        g.upsert_edges([("dee", "ana", {"tx": 3})], auto_create_nodes=True)
        assert _edges(g)[2][:2] == ("dee", "ana")

    def test_insert_missing_false(self):
        g = _ledger()
        g.upsert_edges([("ben", "cy", {"tx": 2, "amount": 25})], insert_missing=False)
        assert _edges(g)[1][3]["amount"] == 25
        with pytest.raises(
            ValueError, match=r"no edge has the key tx = 9 \(item 1\), and insert_missing=False"
        ):
            g.upsert_edges(
                [("ben", "cy", {"tx": 2, "amount": 1}), ("cy", "ana", {"tx": 9})],
                insert_missing=False,
            )
        assert g.count_edges() == 2
        assert _edges(g)[1][3]["amount"] == 25

    def test_include_nulls(self):
        g = _ledger()
        g.upsert_edges([("ben", "cy", {"tx": 2, "amount": None})])
        assert _edges(g)[1][3] == {"tx": 2, "amount": 20}
        g.upsert_edges([("ben", "cy", {"tx": 2, "amount": None})], include_nulls=True)
        assert _edges(g)[1][3].get("amount") is None

    def test_include_nulls_from_a_dataframe(self):
        g = _ledger()
        df = pl.DataFrame(
            {"source": ["ben"], "target": ["cy"], "tx": [2], "amount": [None]},
            schema_overrides={"amount": pl.Int64},
        )
        g.upsert_edges(df, include_nulls=True)
        assert _edges(g)[1][3].get("amount") is None

    def test_a_key_moving_to_a_taken_value_raises(self):
        g = _ledger()
        with pytest.raises(ValueError, match="tx = 1"):
            g.upsert_edges([("ben", "cy", {"amount": 1, "tx": 1})], key=("source", "target"))
        assert _edges(g)[1][3] == {"tx": 2, "amount": 20}

    def test_undirected_ends_match_either_way(self):
        g = ec.Graph().set_edge_key(("source", "target"))
        g.add_edges([("a", "b", {"n": 1})], auto_create_nodes=True)
        g.upsert_edges([("b", "a", {"n": 2})])
        assert g.count_edges() == 1
        assert _edges(g)[0][3] == {"n": 2}

    def test_recorded_args(self):
        g = _ledger()
        g.upsert_edges([("ben", "cy", {"tx": 2})], key="tx", insert_missing=False)
        assert g.steps[-1].code.endswith("key='tx', insert_missing=False)")


class TestUpsertNodesByAttribute:
    def staff(self):
        return ec.Graph().add_nodes([("Ana", {"staff_id": 7}), ("Ben", {"staff_id": 8})])

    def test_matches_by_the_attribute(self):
        g = self.staff()
        df = pl.DataFrame({"staff_id": [8, 9], "team": ["red", "blue"]})
        g.upsert_nodes(df, key="staff_id")
        assert _nodes(g) == [
            ("Ana", {"staff_id": 7}),
            ("Ben", {"staff_id": 8, "team": "red"}),
            (None, {"staff_id": 9, "team": "blue"}),
        ]

    def test_a_new_node_can_have_a_label(self):
        g = self.staff()
        g.upsert_nodes(pl.DataFrame({"label": ["Cy"], "staff_id": [9]}), key="staff_id")
        assert _nodes(g)[-1] == ("Cy", {"staff_id": 9})

    def test_a_label_must_be_the_matched_nodes(self):
        g = self.staff()
        df = pl.DataFrame({"label": ["Ben"], "staff_id": [7]})
        with pytest.raises(ValueError, match="the staff_id 7 the label 'Ben', but its label is"):
            g.upsert_nodes(df, key="staff_id")

    def test_a_new_nodes_label_must_be_free(self):
        g = self.staff()
        df = pl.DataFrame({"label": ["Ben"], "staff_id": [10]})
        with pytest.raises(ValueError, match="adds a node with the label 'Ben', which another"):
            g.upsert_nodes(df, key="staff_id")
        assert g.count_nodes() == 2

    def test_the_lowest_id_wins(self):
        g = ec.Graph().add_nodes([("A", {"k": 1}), ("B", {"k": 1})])
        g.upsert_nodes(pl.DataFrame({"k": [1], "x": [5]}), key="k")
        assert _nodes(g) == [("A", {"k": 1, "x": 5}), ("B", {"k": 1})]

    def test_insert_missing_false(self):
        g = self.staff()
        with pytest.raises(ValueError, match=r"no node has the staff_id 11 \(row 0\)"):
            g.upsert_nodes(pl.DataFrame({"staff_id": [11]}), key="staff_id", insert_missing=False)
        with pytest.raises(ValueError, match="no node has the label 'Zed'"):
            g.upsert_nodes(["Zed"], insert_missing=False)
        assert g.count_nodes() == 2

    def test_include_nulls(self):
        g = ec.Graph().add_nodes([("Ana", {"team": "red"})])
        g.upsert_nodes([("Ana", {"team": None})])
        assert _attrs(g, "Ana") == {"team": "red"}
        g.upsert_nodes([("Ana", {"team": None})], include_nulls=True)
        assert _attrs(g, "Ana").get("team") is None
