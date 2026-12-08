"""Tests for get_schema() and schema_text()."""

import datetime
import json
import math

import edgecase as ec
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st


def _shops():
    g = ec.Graph(directed=True)
    g.add_nodes(["Ana", "Ben"], type="Person").add_nodes(["Cafe", "Grocer"], type="Shop")
    g.add_edges(
        [
            ("Ana", "Cafe", {"rel": "PAYS", "amount": 4}),
            ("Ben", "Cafe", {"rel": "PAYS", "amount": 3}),
            ("Ben", "Grocer", {"rel": "PAYS", "amount": 20}),
            ("Grocer", "Ben", {"rel": "PAYS", "amount": 90}),
        ]
    )
    return g


def _prop(values, sample=3):
    """The schema entry of one node property holding `values` (one node each)."""
    g = ec.Graph()
    for value in values:
        g.add_node(type="T", p=value)
    return g.get_schema(sample=sample, label_key=None)["nodes"]["T"]["properties"]["p"]


def _state(g):
    nodes = [(g.get_node(i).label, g.get_node(i).attributes) for i in sorted(g.get_node_ids())]
    edges = [
        (e.source, e.target, e.weight, e.attributes)
        for e in map(g.get_edge, sorted(g.get_edge_ids()))
    ]
    return nodes, edges


class TestGetSchema:
    def test_shops(self):
        assert _shops().get_schema() == {
            "nodes": {
                "Person": {
                    "count": 2,
                    "properties": {
                        "name": {
                            "type": "STRING",
                            "count": 2,
                            "distinct": 2,
                            "sample": ["Ana", "Ben"],
                        }
                    },
                },
                "Shop": {
                    "count": 2,
                    "properties": {
                        "name": {
                            "type": "STRING",
                            "count": 2,
                            "distinct": 2,
                            "sample": ["Cafe", "Grocer"],
                        }
                    },
                },
            },
            "relationships": {
                "PAYS": {
                    "count": 4,
                    "properties": {
                        "amount": {
                            "type": "INTEGER",
                            "count": 4,
                            "distinct": 4,
                            "sample": [4, 3, 20],
                            "min": 3,
                            "max": 90,
                        }
                    },
                }
            },
            "patterns": [
                {"source": "Person", "rel": "PAYS", "target": "Shop", "count": 3},
                {"source": "Shop", "rel": "PAYS", "target": "Person", "count": 1},
            ],
            "totals": {"nodes": 4, "relationships": 4},
            "directed": True,
        }

    def test_json_ready(self):
        g = _shops().add_node("loose", score=1.5)
        g.add_edge("Ana", "loose")
        text = json.dumps(g.get_schema())
        assert json.loads(text)["nodes"]["null"]["properties"]["score"]["type"] == "FLOAT"

    def test_empty_graph(self):
        assert ec.Graph().get_schema() == {
            "nodes": {},
            "relationships": {},
            "patterns": [],
            "totals": {"nodes": 0, "relationships": 0},
            "directed": False,
        }

    def test_counts_and_missing_values(self):
        g = ec.Graph()
        g.add_node("a", type="T", x=1).add_node("b", type="T", x=None).add_node("c", type="T")
        entry = g.get_schema()["nodes"]["T"]
        assert entry["count"] == 3
        assert entry["properties"]["x"]["count"] == 1
        assert entry["properties"]["name"]["count"] == 3

    def test_groups_by_count_then_name_with_none_last(self):
        g = ec.Graph(directed=True)
        g.add_nodes(["u1", "u2", "u3"])
        g.add_nodes(["b1"], type="B").add_nodes(["a1"], type="A").add_nodes(["c1", "c2"], type="C")
        g.add_edges([("u1", "u2"), ("u2", "u3"), ("b1", "a1", {"rel": "Y"})])
        g.add_edges([("a1", "b1", {"rel": "X"})])
        schema = g.get_schema()
        assert list(schema["nodes"]) == ["C", "A", "B", None]
        assert list(schema["relationships"]) == ["X", "Y", None]
        assert [(p["source"], p["rel"], p["target"]) for p in schema["patterns"]] == [
            (None, None, None),
            ("A", "X", "B"),
            ("B", "Y", "A"),
        ]

    def test_properties_sorted_by_name(self):
        g = ec.Graph().add_node("a", type="T", zeta=1, alpha=2, mid=3)
        assert list(g.get_schema()["nodes"]["T"]["properties"]) == ["alpha", "mid", "name", "zeta"]

    def test_more_than_a_thousand_nodes_and_edges(self):
        g = ec.Graph(directed=True).add_nodes([f"n{i}" for i in range(1500)], type="N")
        g.add_edges([(f"n{i}", f"n{i + 1}", {"rel": "NEXT"}) for i in range(1499)])
        schema = g.get_schema()
        assert schema["totals"] == {"nodes": 1500, "relationships": 1499}
        assert schema["nodes"]["N"]["count"] == 1500
        assert schema["patterns"] == [{"source": "N", "rel": "NEXT", "target": "N", "count": 1499}]


class TestLabels:
    def test_several_labels(self):
        g = ec.Graph(directed=True)
        g.add_node("Marley", type=["Person", "Ghost", "Person"]).add_node("Scrooge", type="Person")
        g.add_edge("Marley", "Scrooge", rel="HAUNTS")
        schema = g.get_schema()
        assert {k: v["count"] for k, v in schema["nodes"].items()} == {"Person": 2, "Ghost": 1}
        assert schema["nodes"]["Ghost"]["properties"]["name"]["sample"] == ["Marley"]
        assert [(p["source"], p["target"], p["count"]) for p in schema["patterns"]] == [
            ("Ghost", "Person", 1),
            ("Person", "Person", 1),
        ]
        assert schema["totals"]["nodes"] == 2

    def test_a_type_that_isnt_labels_is_a_property(self):
        g = ec.Graph().add_node("a", type=3).add_node("b", type=[]).add_node("c", type=[1, "x"])
        unlabeled = g.get_schema()["nodes"]
        assert list(unlabeled) == [None]
        assert unlabeled[None]["count"] == 3
        assert unlabeled[None]["properties"]["type"]["type"] == "LIST|INTEGER"

    def test_label_types_are_removed_from_properties(self):
        g = ec.Graph().add_node("a", type="T")
        assert list(g.get_schema()["nodes"]["T"]["properties"]) == ["name"]

    def test_label_key_falls_back_to_the_node_label(self):
        g = ec.Graph().add_node("Scrooge", type="P").add_node("x", type="P", name="Fred")
        g.add_node(type="P")
        name = g.get_schema()["nodes"]["P"]["properties"]["name"]
        assert (name["count"], name["sample"]) == (2, ["Scrooge", "Fred"])

    def test_label_key_names_another_attribute(self):
        g = ec.Graph().add_node("Scrooge", type="P", title="Mr")
        props = g.get_schema(label_key="title")["nodes"]["P"]["properties"]
        assert list(props) == ["title"]
        assert props["title"]["sample"] == ["Mr"]
        props = g.get_schema(label_key="id")["nodes"]["P"]["properties"]
        assert props["id"]["sample"] == ["Scrooge"]

    def test_label_key_none(self):
        g = ec.Graph().add_node("Scrooge", type="P")
        assert g.get_schema(label_key=None)["nodes"] == {"P": {"count": 1, "properties": {}}}


class TestRelationships:
    def test_a_rel_that_isnt_a_string_is_a_property(self):
        g = ec.Graph(directed=True).add_edges([("a", "b", {"rel": 7})], auto_create_nodes=True)
        rels = g.get_schema()["relationships"]
        assert list(rels) == [None]
        assert rels[None]["properties"]["rel"]["type"] == "INTEGER"

    def test_weight_is_the_edge_weight(self):
        g = ec.Graph().add_nodes(["a", "b", "c"])
        g.add_edges([("a", "b", 2.5, {"rel": "R"}), ("b", "c", {"rel": "R"})])
        weight = g.get_schema()["relationships"]["R"]["properties"]["weight"]
        assert (weight["type"], weight["count"], weight["min"]) == ("FLOAT", 1, 2.5)

    def test_undirected_patterns_put_the_ends_in_order(self):
        g = ec.Graph().add_nodes(["a"], type="B").add_nodes(["b"], type="A").add_nodes(["u"])
        g.add_edges([("a", "b", {"rel": "R"}), ("b", "a", {"rel": "R"}), ("u", "a")])
        g.add_edges([("a", "u")])
        schema = g.get_schema()
        assert schema["directed"] is False
        assert [(p["source"], p["rel"], p["target"], p["count"]) for p in schema["patterns"]] == [
            ("A", "R", "B", 2),
            ("B", None, None, 2),
        ]

    def test_directed_patterns_keep_their_direction(self):
        g = ec.Graph(directed=True).add_nodes(["a"], type="B").add_nodes(["b"], type="A")
        g.add_edges([("a", "b", {"rel": "R"}), ("b", "a", {"rel": "R"}), ("a", "b", {"rel": "R"})])
        assert [(p["source"], p["target"], p["count"]) for p in g.get_schema()["patterns"]] == [
            ("B", "A", 2),
            ("A", "B", 1),
        ]


class TestPropertyEntries:
    @pytest.mark.parametrize(
        "value, kind",
        [
            (True, "BOOLEAN"),
            (3, "INTEGER"),
            (2.5, "FLOAT"),
            ("x", "STRING"),
            ([1, 2], "LIST"),
            ((1, 2), "LIST"),
            ({"a": 1}, "MAP"),
            (datetime.datetime(2026, 12, 8, 9, 30), "DATE_TIME"),
            (datetime.date(2026, 12, 8), "DATE"),
            (datetime.time(9, 30), "TIME"),
            (datetime.timedelta(days=2), "DURATION"),
            (b"raw", "bytes"),
        ],
    )
    def test_types(self, value, kind):
        assert _prop([value])["type"] == kind

    def test_integers_beside_floats_are_float(self):
        entry = _prop([1, 2.5, 3])
        assert (entry["type"], entry["min"], entry["max"]) == ("FLOAT", 1, 3)

    def test_other_mixes_list_each_type_most_common_first(self):
        assert _prop(["a", 1, "b"])["type"] == "STRING|INTEGER"
        assert _prop([1, "a"])["type"] == "INTEGER|STRING"
        assert _prop([True, 1, 1.5])["type"] == "BOOLEAN|FLOAT|INTEGER"

    def test_a_mix_has_no_range(self):
        assert "min" not in _prop(["a", 1])
        assert "min" not in _prop([True, 1])
        assert "min" not in _prop([datetime.date(2026, 1, 1), 3])

    def test_strings_and_booleans_have_no_range(self):
        assert "min" not in _prop(["a", "b"])
        assert "min" not in _prop([True, False])

    def test_distinct_and_sample(self):
        entry = _prop(["b", "a", "b", "c", "d", "a"])
        assert (entry["count"], entry["distinct"], entry["sample"]) == (6, 4, ["b", "a", "c"])
        assert _prop(["b", "a"], sample=0)["sample"] == []
        assert _prop(["b", "a"], sample=10)["sample"] == ["b", "a"]

    def test_equal_values_of_different_types_are_distinct(self):
        entry = _prop([1, 1.0, True])
        assert (entry["distinct"], entry["sample"]) == (3, [1, 1.0, True])

    def test_unhashable_values(self):
        entry = _prop([[1, 2], [1, 2], {"a": 1}, [3]])
        assert (entry["type"], entry["distinct"]) == ("LIST|MAP", 3)
        assert entry["sample"] == [[1, 2], {"a": 1}, [3]]

    def test_nan_is_left_out_of_the_range(self):
        entry = _prop([float("nan"), 2.0, -1.0])
        assert (entry["count"], entry["min"], entry["max"]) == (3, -1.0, 2.0)
        assert math.isnan(entry["sample"][0])
        assert "min" not in _prop([float("nan")])

    def test_dates(self):
        days = [datetime.date(2026, 3, 1), datetime.date(2025, 1, 9), datetime.date(2026, 12, 8)]
        entry = _prop(days)
        assert (entry["min"], entry["max"]) == (days[1], days[2])
        waits = _prop([datetime.timedelta(hours=5), datetime.timedelta(minutes=3)])
        assert waits["min"] == datetime.timedelta(minutes=3)

    def test_times_that_cannot_be_compared_have_no_range(self):
        aware = datetime.time(9, tzinfo=datetime.timezone.utc)
        entry = _prop([datetime.time(8), aware])
        assert entry["type"] == "TIME"
        assert "min" not in entry


class TestSchemaText:
    def test_shops(self):
        assert _shops().schema_text() == "\n".join(
            [
                "Node properties:",
                "Person {name: STRING}",
                "Shop {name: STRING}",
                "Relationship properties:",
                "PAYS {amount: INTEGER}",
                "The relationships:",
                "(:Person)-[:PAYS]->(:Shop)",
                "(:Shop)-[:PAYS]->(:Person)",
            ]
        )

    def test_samples(self):
        g = _shops()
        g.add_nodes([f"Stall {i}" for i in range(11)], type="Stall", note="  a  long\nnote " * 9)
        assert g.schema_text(samples=True) == "\n".join(
            [
                "Node properties:",
                "- **Stall**",
                '  - `name`: STRING Example: "Stall 0"',
                "  - `note`: STRING Available options: ['a long note a long note a long note a "
                "long note...']",
                "- **Person**",
                "  - `name`: STRING Available options: ['Ana', 'Ben']",
                "- **Shop**",
                "  - `name`: STRING Available options: ['Cafe', 'Grocer']",
                "Relationship properties:",
                "- **PAYS**",
                "  - `amount`: INTEGER Min: 3, Max: 90",
                "The relationships:",
                "(:Person)-[:PAYS]->(:Shop)",
                "(:Shop)-[:PAYS]->(:Person)",
            ]
        )

    def test_truncation_keeps_fifty_characters(self):
        g = ec.Graph().add_node(type="T", s="x" * 50).add_node(type="T", s="y" * 51)
        line = g.schema_text(samples=True, label_key=None).splitlines()[2]
        assert line == f"  - `s`: STRING Available options: ['{'x' * 50}', '{'y' * 47}...']"

    def test_properties_without_examples(self):
        g = ec.Graph().add_node(type="T", flag=True, tags=["a"])
        assert g.schema_text(samples=True, label_key=None).splitlines()[1:4] == [
            "- **T**",
            "  - `flag`: BOOLEAN",
            "  - `tags`: LIST",
        ]

    def test_unlabeled_and_untyped(self):
        g = ec.Graph(directed=True).add_node("a", x=1).add_node("b", x=2)
        g.add_edge("a", "b", since=3)
        assert g.schema_text() == "\n".join(
            [
                "Node properties:",
                "(no label) {name: STRING, x: INTEGER}",
                "Relationship properties:",
                "(no type) {since: INTEGER}",
                "The relationships:",
                "()-->()",
            ]
        )
        assert g.schema_text(samples=True).splitlines()[1] == "- **(no label)**"

    def test_undirected(self):
        g = ec.Graph().add_nodes(["a"], type="A").add_nodes(["b"])
        g.add_edges([("a", "b", {"rel": "R"}), ("b", "b")])
        assert g.schema_text().splitlines()[-2:] == ["(:A)-[:R]-()", "()--()"]

    def test_groups_without_properties_are_left_out(self):
        g = ec.Graph(directed=True).add_nodes(["a", "b"], type="A")
        g.add_edge("a", "b", rel="R")
        assert g.schema_text(label_key=None) == "\n".join(
            [
                "Node properties:",
                "Relationship properties:",
                "The relationships:",
                "(:A)-[:R]->(:A)",
            ]
        )

    def test_empty_graph(self):
        assert ec.Graph().schema_text() == (
            "Node properties:\nRelationship properties:\nThe relationships:"
        )

    def test_names_that_need_backticks(self):
        g = ec.Graph(directed=True).add_node("a", type="Big City", **{"zip code": 1})
        g.add_node("b", type="a`b")
        g.add_edge("a", "b", rel="LIES-IN")
        lines = g.schema_text().splitlines()
        assert lines[1] == "`Big City` {name: STRING, `zip code`: INTEGER}"
        assert lines[-1] == "(:`Big City`)-[:`LIES-IN`]->(:`a``b`)"
        assert g.count_matches("MATCH " + lines[-1]) == 1

    def test_patterns_run_in_match(self):
        g = _shops()
        g.add_node("Bob", type=["Person", "Clerk"]).add_edge("Bob", "Grocer", rel="WORKS AT")
        patterns = g.schema_text().split("The relationships:\n")[1].splitlines()
        assert len(patterns) == 4
        for pattern in patterns:
            assert g.count_matches(f"MATCH {pattern}") > 0


class TestErrors:
    @pytest.mark.parametrize("sample", [-1, 1.5, "3", True, None])
    def test_bad_sample(self, sample):
        with pytest.raises(ValueError, match="sample= must be a non-negative integer"):
            _shops().get_schema(sample=sample)

    def test_bad_label_key(self):
        with pytest.raises(
            TypeError, match="label_key= must be an attribute name or None; got int"
        ):
            _shops().get_schema(label_key=1)
        with pytest.raises(TypeError, match="label_key="):
            _shops().schema_text(label_key=["name"])


class TestReadOnly:
    def test_graph_is_unchanged_and_no_step_is_recorded(self):
        g = _shops()
        before, steps = _state(g), len(g.steps)
        g.get_schema(sample=10)
        g.schema_text(samples=True)
        assert _state(g) == before
        assert len(g.steps) == steps


LABELS = st.sampled_from([None, "A", "B", ["A", "B"], ["B"]])
RELS = st.sampled_from([None, "R", "S"])


def _labels(kind):
    if kind is None:
        return [None]
    return [kind] if isinstance(kind, str) else list(kind)


class TestAgainstBruteForce:
    @settings(max_examples=150, deadline=None)
    @given(
        kinds=st.lists(LABELS, min_size=1, max_size=8),
        data=st.data(),
        directed=st.booleans(),
    )
    def test_counts_and_patterns(self, kinds, data, directed):
        n = len(kinds)
        edges = data.draw(
            st.lists(st.tuples(st.integers(0, n - 1), st.integers(0, n - 1), RELS), max_size=12)
        )
        g = ec.Graph(directed=directed)
        for i, kind in enumerate(kinds):
            g.add_node(f"n{i}", **({} if kind is None else {"type": kind}))
        for a, b, rel in edges:
            g.add_edge(f"n{a}", f"n{b}", **({} if rel is None else {"rel": rel}))
        schema = g.get_schema()

        counts = {}
        for kind in kinds:
            for label in _labels(kind):
                counts[label] = counts.get(label, 0) + 1
        assert {k: v["count"] for k, v in schema["nodes"].items()} == counts

        order = {None: 2, "A": 0, "B": 1}
        expected = {}
        for a, b, rel in edges:
            for source in _labels(kinds[a]):
                for target in _labels(kinds[b]):
                    ends = (source, target)
                    if not directed and order[target] < order[source]:
                        ends = (target, source)
                    key = (ends[0], rel, ends[1])
                    expected[key] = expected.get(key, 0) + 1
        found = {(p["source"], p["rel"], p["target"]): p["count"] for p in schema["patterns"]}
        assert found == expected
        assert schema["totals"] == {"nodes": n, "relationships": len(edges)}

        if directed:
            for (source, rel, target), count in found.items():
                if None not in (source, rel, target):
                    query = f"MATCH (:{source})-[:{rel}]->(:{target})"
                    assert g.count_matches(query) == count
