"""Tests for merge_nodes()."""

import math

import edgecase as ec
import edgecase.svg_renderer as sr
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
    """(edge ID, source label, target label, weight, attributes) for every edge, in ID order."""
    out = []
    for edge_id in sorted(g.get_edge_ids()):
        e = g.get_edge(edge_id)
        out.append(
            (
                edge_id,
                g.get_label_from_id(e.source),
                g.get_label_from_id(e.target),
                e.weight,
                dict(e.attributes or {}),
            )
        )
    return out


def _attrs(g, label):
    return dict(g.get_node(g.get_id_from_label(label)).attributes or {})


def _labels(g):
    return [label for label, _ in _nodes(g)]


class TestSurvivor:
    def test_most_connected_survives(self):
        g = ec.Graph().add_edges([("A", "X"), ("B", "X"), ("B", "Y")], auto_create_nodes=True)
        result = g.merge_nodes(["A", "B"])
        assert result is g
        assert _labels(g) == ["X", "B", "Y"]

    def test_a_tie_goes_to_the_first_listed(self):
        g = ec.Graph().add_edges([("A", "X"), ("B", "Y")], auto_create_nodes=True)
        g.merge_nodes(["B", "A"])
        assert _labels(g) == ["X", "B", "Y"]

    def test_survivor_keeps_its_id(self):
        g = ec.Graph().add_edges([("A", "X"), ("B", "X"), ("B", "Y")], auto_create_nodes=True)
        before = g.get_id_from_label("B")
        g.merge_nodes(["A", "B"])
        assert g.get_id_from_label("B") == before
        assert not g.has_node("A")

    def test_into_by_label_and_by_id(self):
        g = ec.Graph().add_edges([("A", "X"), ("B", "X"), ("B", "Y")], auto_create_nodes=True)
        g.merge_nodes(["A", "B"], into="A")
        assert "A" in _labels(g) and "B" not in _labels(g)
        g = ec.Graph().add_edges([("A", "X"), ("B", "X"), ("B", "Y")], auto_create_nodes=True)
        g.merge_nodes(["A", "B"], into=g.get_id_from_label("A"))
        assert "A" in _labels(g) and "B" not in _labels(g)

    def test_into_joins_the_nodes(self):
        g = ec.Graph().add_nodes(["A", "B", "C"])
        g.merge_nodes(["A", "B"], into="C")
        assert _labels(g) == ["C"]

    def test_ids_and_labels_mix(self):
        g = ec.Graph().add_nodes(["A", "B", "C"])
        g.merge_nodes([g.get_id_from_label("A"), "B"])
        assert _labels(g) == ["A", "C"]

    def test_one_node_changes_nothing(self):
        g = ec.Graph().add_edges([("A", "X"), ("A", "X")], auto_create_nodes=True)
        before = (_nodes(g), _edges(g))
        g.merge_nodes(["A"], combine="sum")
        assert (_nodes(g), _edges(g)) == before
        assert g.steps[-1].narration == "Only 'A' given; nothing merged."


class TestNodeAttributes:
    def _pair(self):
        return ec.Graph().add_nodes(
            [("A", {"x": 1, "s": "a"}), ("B", {"x": 2, "t": "b"}), ("C", {"x": 4})]
        )

    def test_keep_is_the_default(self):
        g = self._pair().merge_nodes(["A", "B", "C"], into="A")
        assert _attrs(g, "A") == {"x": 1, "s": "a", "t": "b"}

    def test_replace_takes_the_last_listed(self):
        g = self._pair().merge_nodes(["A", "B", "C"], into="A", combine="replace")
        assert _attrs(g, "A") == {"x": 4, "s": "a", "t": "b"}

    def test_survivor_first_then_the_order_given(self):
        g = self._pair().merge_nodes(["C", "A", "B"], into="A", combine={"x": "append"})
        assert _attrs(g, "A")["x"] == [1, 4, 2]

    @pytest.mark.parametrize(("policy", "expected"), [("sum", 7), ("max", 4), ("min", 1)])
    def test_numeric_policies(self, policy, expected):
        g = self._pair().merge_nodes(["A", "B", "C"], combine={"x": policy})
        assert _attrs(g, "A")["x"] == expected

    def test_append_and_union_make_lists(self):
        g = ec.Graph().add_nodes([("A", {"c": "c1", "d": "x"}), ("B", {"c": ["c1", "c2"]})])
        g.merge_nodes(["A", "B"], combine={"c": "union", "d": "append"})
        assert _attrs(g, "A") == {"c": ["c1", "c2"], "d": ["x"]}

    def test_function_policy(self):
        def longer(old, new):
            return old if len(old) >= len(new) else new

        g = ec.Graph().add_nodes([("A", {"d": "short"}), ("B", {"d": "much longer"})])
        g.merge_nodes(["A", "B"], combine={"d": longer})
        assert _attrs(g, "A") == {"d": "much longer"}

    def test_type_is_an_attribute_like_any_other(self):
        g = ec.Graph().add_nodes(["A"], type="PERSON").add_nodes(["B"], type="ORG")
        g.merge_nodes(["A", "B"])
        assert _attrs(g, "A") == {"type": "PERSON"}


class TestEdges:
    def test_parallel_edges_merge_by_key(self):
        g = ec.Graph(directed=True).add_edges(
            [("A", "X", 1), ("B", "X", 2), ("B", "Y", 1)], auto_create_nodes=True
        )
        g.merge_nodes(["A", "B"], into="A", combine="sum")
        assert [(s, t, w) for _, s, t, w, _ in _edges(g)] == [
            ("A", "X", 3.0),
            ("A", "Y", 1.0),
        ]

    def test_default_key_keeps_rels_apart(self):
        g = ec.Graph(directed=True).add_nodes(["A", "B", "X"])
        g.add_edge("A", "X", rel="r").add_edge("B", "X", rel="s").add_edge("B", "X", rel="r")
        g.merge_nodes(["A", "B"], into="A")
        assert sorted(attrs["rel"] for *_, attrs in _edges(g)) == ["r", "s"]

    def test_key_of_endpoints_only(self):
        g = ec.Graph(directed=True).add_nodes(["A", "B", "X"])
        g.add_edge("A", "X", rel="r").add_edge("B", "X", rel="s")
        g.merge_nodes(["A", "B"], into="A", key=("source", "target"), combine="union")
        assert [attrs for *_, attrs in _edges(g)] == [{"rel": ["r", "s"]}]

    def test_key_attributes_are_not_combined(self):
        g = ec.Graph(directed=True).add_nodes(["A", "B", "X"])
        g.add_edge("A", "X", rel="r").add_edge("B", "X", rel="r")
        g.merge_nodes(["A", "B"], combine="append")
        assert [attrs for *_, attrs in _edges(g)] == [{"rel": "r"}]

    def test_undirected_matches_either_way_round(self):
        g = ec.Graph().add_edges([("A", "X", 1), ("X", "B", 1)], auto_create_nodes=True)
        g.merge_nodes(["A", "B"], into="A", combine="sum")
        assert [(s, t, w) for _, s, t, w, _ in _edges(g)] == [("A", "X", 2.0)]

    def test_directed_keeps_directions_apart(self):
        g = ec.Graph(directed=True).add_edges([("A", "X"), ("X", "B")], auto_create_nodes=True)
        g.merge_nodes(["A", "B"], into="A")
        assert [(s, t) for _, s, t, *_ in _edges(g)] == [("A", "X"), ("X", "A")]

    def test_the_survivors_edge_keeps_its_id(self):
        g = ec.Graph(directed=True).add_edges(
            [("B", "X", 1), ("A", "X", 2)], auto_create_nodes=True
        )
        kept = g.get_edge_ids()[1]
        g.merge_nodes(["A", "B"], into="A", combine="sum")
        assert _edges(g) == [(kept, "A", "X", 3.0, {})]

    def test_moved_edges_get_new_ids(self):
        g = ec.Graph(directed=True).add_edges(
            [("B", "X", 1), ("C", "X", 2), ("A", "Y")], auto_create_nodes=True
        )
        old = set(g.get_edge_ids())
        g.merge_nodes(["A", "B", "C"], into="A", combine="sum")
        edges = _edges(g)
        assert [(s, t, w) for _, s, t, w, _ in edges] == [("A", "Y", None), ("A", "X", 3.0)]
        assert edges[1][0] not in old

    def test_fold_starts_from_the_kept_edge(self):
        g = ec.Graph(directed=True).add_nodes(["A", "B", "X"])
        g.add_edge("B", "X", note="b").add_edge("A", "X", note="a")
        g.merge_nodes(["A", "B"], into="A", combine="append")
        assert [attrs for *_, attrs in _edges(g)] == [{"note": ["a", "b"]}]

    def test_survivors_own_parallel_edges_merge_too(self):
        g = ec.Graph(directed=True).add_edges(
            [("A", "X", 1), ("A", "X", 1), ("B", "Y", 1)], auto_create_nodes=True
        )
        g.merge_nodes(["A", "B"], into="A", combine="sum")
        assert [(s, t, w) for _, s, t, w, _ in _edges(g)] == [("A", "X", 2.0), ("A", "Y", 1.0)]

    def test_other_edges_are_untouched(self):
        g = ec.Graph(directed=True).add_edges(
            [("X", "Y", 1), ("X", "Y", 1), ("A", "X"), ("B", "X")], auto_create_nodes=True
        )
        g.merge_nodes(["A", "B"], combine="sum")
        assert [(s, t) for _, s, t, *_ in _edges(g)] == [("X", "Y"), ("X", "Y"), ("A", "X")]

    def test_weight_fills_a_gap(self):
        g = ec.Graph(directed=True).add_edges([("A", "X"), ("B", "X", 2)], auto_create_nodes=True)
        g.merge_nodes(["A", "B"], into="A")
        assert _edges(g)[0][3] == 2.0

    def test_weight_must_stay_a_number(self):
        g = ec.Graph(directed=True).add_edges(
            [("A", "X", 1), ("B", "X", 2)], auto_create_nodes=True
        )
        before = (_nodes(g), _edges(g))
        with pytest.raises(TypeError, match="weight must be a number"):
            g.merge_nodes(["A", "B"], combine="append")
        assert (_nodes(g), _edges(g)) == before

    def test_nan_weight_raises(self):
        g = ec.Graph(directed=True).add_edges(
            [("A", "X", 1), ("B", "X", 2)], auto_create_nodes=True
        )
        with pytest.raises(ValueError, match="NaN"):
            g.merge_nodes(["A", "B"], combine={"weight": lambda old, new: math.nan})
        assert g.count_edges() == 2


class TestSelfLoops:
    def _triangle(self, directed=False):
        return ec.Graph(directed=directed).add_edges(
            [("A", "B", 1), ("B", "C", 1), ("C", "A", 1), ("C", "X", 1)], auto_create_nodes=True
        )

    def test_dropped_by_default(self):
        g = self._triangle().merge_nodes(["A", "B", "C"], into="A")
        assert [(s, t) for _, s, t, *_ in _edges(g)] == [("A", "X")]
        assert g.steps[-1].narration == "3 nodes merged into 'A', with 3 self-loops dropped."

    def test_kept_and_merged_by_key(self):
        g = self._triangle(directed=True)
        g.merge_nodes(["A", "B", "C"], into="A", combine="sum", self_loops=True)
        assert sorted((s, t, w) for _, s, t, w, _ in _edges(g)) == [
            ("A", "A", 3.0),
            ("A", "X", 1.0),
        ]

    def test_an_existing_self_loop_is_kept(self):
        g = ec.Graph().add_edges([("B", "B", 2), ("A", "B", 1)], auto_create_nodes=True)
        g.merge_nodes(["A", "B"], into="A")
        assert [(s, t, w) for _, s, t, w, _ in _edges(g)] == [("A", "A", 2.0)]

    def test_an_existing_self_loop_merges_with_the_new_ones(self):
        g = ec.Graph().add_edges([("A", "A", 2), ("A", "B", 1)], auto_create_nodes=True)
        g.merge_nodes(["A", "B"], combine="sum", self_loops=True)
        assert [(s, t, w) for _, s, t, w, _ in _edges(g)] == [("A", "A", 3.0)]


class TestErrors:
    @pytest.mark.parametrize(
        ("kwargs", "error", "match"),
        [
            ({"nodes": []}, ValueError, "at least one node"),
            ({"nodes": ["A", "A"]}, ValueError, "'A' is listed twice"),
            ({"nodes": ["A", 1]}, ValueError, "'A' is listed twice"),
            ({"nodes": ["A", "Z"]}, NodeNotFoundError, "Z"),
            ({"nodes": ["A", 99]}, NodeNotFoundError, "99"),
            ({"nodes": ["A"], "into": "Z"}, NodeNotFoundError, "Z"),
            ({"nodes": "AB"}, TypeError, "must be a list"),
            ({"nodes": ["A", "B"], "key": ("source", "rel")}, ValueError, "key= must be"),
            ({"nodes": ["A", "B"], "combine": "merge"}, ValueError, "must be one of"),
        ],
    )
    def test_raises_and_changes_nothing(self, kwargs, error, match):
        g = ec.Graph().add_edges([("A", "B"), ("B", "C")], auto_create_nodes=True)
        before = (_nodes(g), _edges(g))
        with pytest.raises(error, match=match):
            g.merge_nodes(**kwargs)
        assert (_nodes(g), _edges(g)) == before
        assert len(g.steps) == 1

    def test_sum_needs_numbers(self):
        g = ec.Graph().add_nodes([("A", {"n": 1}), ("B", {"n": "x"})])
        with pytest.raises(TypeError, match="needs numbers"):
            g.merge_nodes(["A", "B"], combine="sum")
        assert _labels(g) == ["A", "B"]


class TestStep:
    def test_one_step(self):
        g = ec.Graph(directed=True).add_edges(
            [("A", "X", 1), ("B", "X", 1), ("B", "Y", 1), ("A", "B", 1)], auto_create_nodes=True
        )
        g.merge_nodes(["A", "B"], into="A", combine={"weight": "sum"})
        assert len(g.steps) == 2
        step = g.steps[1]
        assert step.method == "merge_nodes"
        assert step.kind == "mutate"
        assert step.code == "G.merge_nodes(['A', 'B'], into='A', combine={'weight': 'sum'})"
        assert step.narration == (
            "2 nodes merged into 'A', with 1 edge merged and 1 self-loop dropped."
        )
        assert step.delta.nodes_removed == ["B"]
        assert step.delta.nodes_mutated == ["A"]
        assert step.delta.edges_added == [("A", "Y")]
        assert step.delta.edges_mutated == [("A", "X")]
        assert step.delta.edges_removed == [("B", "X"), ("B", "Y"), ("A", "B")]
        assert step.delta.attrs_changed == {"weight": 1}

    def test_step_code_shows_a_non_default_key_and_self_loops(self):
        g = ec.Graph().add_nodes(["A", "B"])
        g.merge_nodes(["A", "B"], key=("source", "target"), self_loops=True)
        assert g.steps[1].code == (
            "G.merge_nodes(['A', 'B'], key=('source', 'target'), self_loops=True)"
        )

    def test_replay_ends_at_the_merged_graph(self):
        g = ec.Graph(directed=True).add_nodes(["A", "B", "X", "Y"])
        g.add_edges([("A", "X"), ("B", "X"), ("B", "Y"), ("A", "B")])
        g.merge_nodes(["A", "B"], into="A")
        last = sr._replay(g, list(g.steps)).step_states[-1]
        assert last["nodes"] == sorted(_labels(g))
        assert last["edges"] == sorted((s, t) for _, s, t, *_ in _edges(g))


class TestGroups:
    def _names(self, directed=False):
        return ec.Graph(directed=directed).add_edges(
            [("Bob", "Ann", 1), ("Robert", "Anne", 2), ("Anne", "Cy", 1)],
            auto_create_nodes=True,
        )

    def test_each_group_merges_into_its_own_survivor(self):
        g = self._names()
        result = g.merge_nodes([["Bob", "Robert"], ["Ann", "Anne"]], combine="sum")
        assert result is g
        assert _labels(g) == ["Bob", "Anne", "Cy"]
        assert [(s, t, w) for _, s, t, w, _ in _edges(g)] == [
            ("Anne", "Cy", 1.0),
            ("Bob", "Anne", 3.0),
        ]

    def test_an_edge_between_groups_maps_both_ends(self):
        g = ec.Graph(directed=True).add_edges(
            [("A", "C"), ("B", "D"), ("A", "B")], auto_create_nodes=True
        )
        g.merge_nodes([["A", "B"], ["C", "D"]], into=["A", "C"])
        assert [(s, t) for _, s, t, *_ in _edges(g)] == [("A", "C")]

    def test_into_list(self):
        g = self._names()
        g.merge_nodes([["Bob", "Robert"], ["Ann", "Anne"]], into=["Robert", None])
        assert _labels(g) == ["Robert", "Anne", "Cy"]

    def test_into_can_join_a_group(self):
        g = ec.Graph().add_nodes(["A", "B", "C", "D"])
        g.merge_nodes([["A"], ["B", "C"]], into=["D", None])
        assert _labels(g) == ["B", "D"]

    def test_tuples_are_groups_too(self):
        g = self._names()
        g.merge_nodes([("Bob", "Robert"), ("Ann", "Anne")])
        assert _labels(g) == ["Bob", "Anne", "Cy"]

    def test_groups_equal_one_call_each(self):
        g = self._names(directed=True)
        g.merge_nodes([["Bob", "Robert"], ["Ann", "Anne"]], combine="sum")
        h = self._names(directed=True)
        h.merge_nodes(["Bob", "Robert"], combine="sum").merge_nodes(["Ann", "Anne"], combine="sum")
        assert _nodes(g) == _nodes(h)
        assert _canonical(g, True) == _canonical(h, True)

    def test_groups_of_one_change_nothing(self):
        g = self._names()
        before = (_nodes(g), _edges(g))
        g.merge_nodes([["Bob"], ["Ann"]])
        assert (_nodes(g), _edges(g)) == before
        assert g.steps[-1].narration == "No group has more than one node; nothing merged."

    def test_one_step(self):
        g = self._names()
        g.merge_nodes([["Bob", "Robert"], ["Ann", "Anne"]], into=["Bob", None])
        assert len(g.steps) == 2
        step = g.steps[1]
        assert step.code == (
            "G.merge_nodes([['Bob', 'Robert'], ['Ann', 'Anne']], into=['Bob', None])"
        )
        assert step.narration == "4 nodes merged into 2, with 1 edge merged."
        assert step.delta.nodes_removed == ["Robert", "Ann"]
        assert step.delta.nodes_mutated == ["Bob", "Anne"]

    def test_replay_ends_at_the_merged_graph(self):
        g = ec.Graph().add_nodes(["Bob", "Robert", "Ann", "Anne", "Cy"])
        g.add_edges([("Bob", "Ann"), ("Robert", "Anne"), ("Anne", "Cy")])
        g.merge_nodes([["Bob", "Robert"], ["Ann", "Anne"]])
        last = sr._replay(g, list(g.steps)).step_states[-1]
        assert last["nodes"] == sorted(_labels(g))
        replayed = sorted(tuple(sorted(pair)) for pair in last["edges"])
        assert replayed == sorted(tuple(sorted((s, t))) for _, s, t, *_ in _edges(g))

    @pytest.mark.parametrize(
        ("kwargs", "error", "match"),
        [
            ({"nodes": [["A", "B"], []]}, ValueError, "at least one node in each group"),
            ({"nodes": [["A", "B"], ["B", "C"]]}, ValueError, "'B' is listed twice"),
            ({"nodes": [["A", "B"], "C"]}, TypeError, "not a mix"),
            ({"nodes": [["A"], ["B"]], "into": "A"}, ValueError, "for each group"),
            ({"nodes": [["A"], ["B"]], "into": ["A"]}, ValueError, "for each group"),
            ({"nodes": [["A"], ["B"]], "into": ["C", "C"]}, ValueError, "'C' is listed twice"),
        ],
    )
    def test_raises_and_changes_nothing(self, kwargs, error, match):
        g = ec.Graph().add_edges([("A", "B"), ("B", "C")], auto_create_nodes=True)
        before = (_nodes(g), _edges(g))
        with pytest.raises(error, match=match):
            g.merge_nodes(**kwargs)
        assert (_nodes(g), _edges(g)) == before
        assert len(g.steps) == 1


_LABELS = st.sampled_from(["A", "B", "C", "D", "E"])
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
    min_size=1,
    max_size=14,
)
_COMBINE = {"weight": "sum", "tag": "union"}


def _canonical(g, directed):
    """The edges as a sorted list of (ends, weight, rel, tags), ignoring IDs and order."""
    out = []
    for _, s, t, w, attrs in _edges(g):
        ends = (s, t) if directed else tuple(sorted((s, t)))
        tags = attrs.get("tag")
        tags = sorted(tags) if isinstance(tags, list) else tags
        out.append((ends, w, repr(attrs.get("rel")), repr(tags)))
    return sorted(out)


class TestProperties:
    @settings(max_examples=150, deadline=None)
    @given(
        directed=st.booleans(),
        items=_EDGE_ITEMS,
        members=st.lists(_LABELS, min_size=1, max_size=3, unique=True),
        self_loops=st.booleans(),
    )
    def test_sum_preserves_the_total_weight(self, directed, items, members, self_loops):
        g = ec.Graph(directed=directed).upsert_edges(
            items, combine=_COMBINE, auto_create_nodes=True
        )
        members = [m for m in members if g.has_node(m)]
        if not members:
            return
        group = set(members)
        total = sum(w for *_, w, _ in _edges(g))
        between = sum(w for _, s, t, w, _ in _edges(g) if s != t and {s, t} <= group)
        g.merge_nodes(members, combine=_COMBINE, self_loops=self_loops)
        expected = total if self_loops else total - between
        assert sum(w for *_, w, _ in _edges(g)) == pytest.approx(expected)

    @settings(max_examples=150, deadline=None)
    @given(
        directed=st.booleans(),
        items=_EDGE_ITEMS,
        members=st.lists(_LABELS, min_size=1, max_size=3, unique=True),
    )
    def test_merging_equals_upserting_under_one_name(self, directed, items, members):
        g = ec.Graph(directed=directed).upsert_edges(
            items, combine=_COMBINE, auto_create_nodes=True
        )
        members = [m for m in members if g.has_node(m)]
        if not members:
            return
        g.merge_nodes(members, into=members[0], combine=_COMBINE, self_loops=True)

        def rename(label):
            return members[0] if label in members else label

        renamed = [(rename(s), rename(t), w, attrs) for s, t, w, attrs in items]
        expected = ec.Graph(directed=directed).upsert_edges(
            renamed, combine=_COMBINE, auto_create_nodes=True
        )
        assert sorted(_labels(g)) == sorted(_labels(expected))
        assert _canonical(g, directed) == _canonical(expected, directed)

    @settings(max_examples=150, deadline=None)
    @given(
        directed=st.booleans(),
        items=_EDGE_ITEMS,
        group_of=st.fixed_dictionaries({label: st.sampled_from([None, 0, 1]) for label in "ABCDE"}),
        self_loops=st.booleans(),
    )
    def test_groups_equal_upserting_under_one_name_each(
        self, directed, items, group_of, self_loops
    ):
        g = ec.Graph(directed=directed).upsert_edges(
            items, combine=_COMBINE, auto_create_nodes=True
        )
        groups = [[m for m in "ABCDE" if group_of[m] == i and g.has_node(m)] for i in (0, 1)]
        groups = [group for group in groups if group]
        if not groups:
            return
        before = _labels(g)
        total = sum(w for *_, w, _ in _edges(g))
        g.merge_nodes(
            groups, into=[group[0] for group in groups], combine=_COMBINE, self_loops=self_loops
        )

        def rename(label):
            return next((group[0] for group in groups if label in group), label)

        renamed = [
            (rename(s), rename(t), w, attrs)
            for s, t, w, attrs in items
            if self_loops or s == t or rename(s) != rename(t)
        ]
        expected = ec.Graph(directed=directed).upsert_edges(
            renamed, combine=_COMBINE, auto_create_nodes=True
        )
        assert sorted(_labels(g)) == sorted({rename(label) for label in before})
        assert _canonical(g, directed) == _canonical(expected, directed)
        if self_loops:
            assert sum(w for *_, w, _ in _edges(g)) == pytest.approx(total)
