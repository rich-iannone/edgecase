"""Tests for from_triples() and from_graph_documents()."""

import hashlib
from dataclasses import dataclass, field
from typing import Any, Optional

import edgecase as ec
import polars as pl
import pytest
from edgecase.steps import KIND_BUILD_EDGES
from hypothesis import given, settings
from hypothesis import strategies as st


def _state(g):
    nodes = [(g.get_node(i).label, g.get_node(i).attributes) for i in sorted(g.get_node_ids())]
    edges = [
        (g.get_label_from_id(e.source), g.get_label_from_id(e.target), e.weight, e.attributes)
        for e in map(g.get_edge, sorted(g.get_edge_ids()))
    ]
    return nodes, edges


def _edges(g):
    return _state(g)[1]


def _attrs(g, label):
    return g.get_node(label).attributes


# Stand-ins for LangChain's classes, with the same fields
@dataclass
class Node:
    id: Any
    type: Optional[str] = "Node"
    properties: dict = field(default_factory=dict)


@dataclass
class Relationship:
    source: Any
    target: Any
    type: str
    properties: dict = field(default_factory=dict)


@dataclass
class Document:
    page_content: str
    metadata: dict = field(default_factory=dict)
    id: Optional[str] = None


@dataclass
class GraphDocument:
    nodes: list
    relationships: list
    source: Optional[Document] = None


CAROL = [
    ("Scrooge", "EMPLOYS", "Bob"),
    ("Bob", "FATHER_OF", "Tim"),
    ("Marley", "HAUNTS", "Scrooge"),
]


class TestFromTriples:
    def test_triples(self):
        g = ec.from_triples(CAROL)
        assert g.is_directed()
        assert [label for label, _ in _state(g)[0]] == ["Scrooge", "Bob", "Tim", "Marley"]
        assert _edges(g) == [
            ("Scrooge", "Bob", None, {"rel": "EMPLOYS"}),
            ("Bob", "Tim", None, {"rel": "FATHER_OF"}),
            ("Marley", "Scrooge", None, {"rel": "HAUNTS"}),
        ]
        assert g.count_matches("MATCH ()-[:EMPLOYS]->()") == 1

    def test_attrs_and_weight(self):
        g = ec.from_triples([("a", "R", "b", {"weight": 2.5, "chunk": "c1", "x": None})])
        assert _edges(g) == [("a", "b", 2.5, {"rel": "R", "chunk": "c1"})]

    def test_lists_work_as_triples(self):
        g = ec.from_triples([["a", "R", "b"], ["b", "S", "c", {"k": 1}]])
        assert len(_edges(g)) == 2

    def test_names_become_strings(self):
        g = ec.from_triples([(1, "R", 2.5), (1, "R", "1")])
        assert [label for label, _ in _state(g)[0]] == ["1", "2.5"]
        assert _edges(g) == [("1", "2.5", None, {"rel": "R"}), ("1", "1", None, {"rel": "R"})]

    def test_repeats_merge_into_one_edge(self):
        g = ec.from_triples(
            [("a", "R", "b", {"n": 1}), ("a", "S", "b"), ("a", "R", "b", {"n": 2, "m": 0})]
        )
        assert _edges(g) == [
            ("a", "b", None, {"rel": "R", "n": 2, "m": 0}),
            ("a", "b", None, {"rel": "S"}),
        ]

    def test_combine(self):
        triples = [
            ("a", "R", "b", {"weight": 1, "c": "x"}),
            ("a", "R", "b", {"weight": 1, "c": "y"}),
        ]
        g = ec.from_triples(triples, combine={"weight": "sum", "c": "union"})
        assert _edges(g) == [("a", "b", 2.0, {"rel": "R", "c": ["x", "y"]})]
        assert _edges(ec.from_triples(triples, combine="keep"))[0][3]["c"] == "x"

    def test_undirected_repeats_match_either_way(self):
        g = ec.from_triples([("a", "R", "b"), ("b", "R", "a")], directed=False)
        assert not g.is_directed()
        assert len(_edges(g)) == 1

    def test_dataframe(self):
        df = pl.DataFrame(
            {
                "s": ["a", "b", "a"],
                "p": ["R", "R", "R"],
                "o": ["b", "c", "b"],
                "chunk": ["c1", None, "c2"],
            }
        )
        g = ec.from_triples(df, columns=("s", "p", "o"), combine={"chunk": "union"})
        assert _edges(g) == [
            ("a", "b", None, {"rel": "R", "chunk": ["c1", "c2"]}),
            ("b", "c", None, {"rel": "R"}),
        ]

    def test_dataframe_default_columns(self):
        df = pl.DataFrame({"subject": ["a"], "predicate": ["R"], "object": ["b"]})
        assert _edges(ec.from_triples(df)) == [("a", "b", None, {"rel": "R"})]

    def test_types(self):
        g = ec.from_triples(
            CAROL, types={"Scrooge": "Person", "Marley": ["Person", "Ghost"], "Fred": "X"}
        )
        assert _attrs(g, "Scrooge") == {"type": "Person"}
        assert _attrs(g, "Marley") == {"type": ["Person", "Ghost"]}
        assert _attrs(g, "Bob") is None
        assert not g.has_node("Fred")

    def test_type_clash_keeps_both(self):
        g = ec.from_triples([("a", "R", "b")], types={"a": "P", "b": "P"})
        ec.from_triples([("a", "S", "c")], types={"a": "Q", "c": "P"}, graph=g)
        ec.from_triples([("a", "S", "c")], types={"a": ["Q", "Z", "P"]}, graph=g)
        assert _attrs(g, "a") == {"type": ["P", "Q", "Z"]}
        assert _attrs(g, "b") == {"type": "P"}

    def test_a_type_that_isnt_labels_is_replaced(self):
        g = ec.Graph(directed=True).add_node("a", type=3)
        ec.from_triples([("a", "R", "b")], types={"a": "P"}, graph=g)
        assert _attrs(g, "a") == {"type": "P"}
        ec.from_triples([("a", "R", "b")], types={"a": []}, graph=g)
        assert _attrs(g, "a") == {"type": []}

    def test_combine_dict_can_name_type(self):
        g = ec.from_triples([("a", "R", "b")], types={"a": "P"})
        ec.from_triples([("a", "R", "b")], types={"a": "Q"}, combine={"type": "replace"}, graph=g)
        assert _attrs(g, "a") == {"type": "Q"}
        # A single policy doesn't reach type
        ec.from_triples([("a", "R", "b")], types={"a": "P"}, combine="keep", graph=g)
        assert _attrs(g, "a") == {"type": ["Q", "P"]}

    def test_graph_adds_to_an_existing_graph(self):
        g = ec.Graph(directed=True).add_node("Scrooge", type="Person", age=60)
        g.add_edge("Scrooge", "Bob", rel="EMPLOYS", since=1840, auto_create_nodes=True)
        out = ec.from_triples(CAROL, graph=g)
        assert out is g
        assert _attrs(g, "Scrooge") == {"type": "Person", "age": 60}
        assert _edges(g)[0] == ("Scrooge", "Bob", None, {"rel": "EMPLOYS", "since": 1840})
        assert g.count_edges() == 3

    def test_graph_name(self):
        assert ec.from_triples(CAROL, graph_name="carol").get_graph_name() == "carol"

    def test_empty(self):
        g = ec.from_triples([])
        assert (g.count_nodes(), g.count_edges()) == (0, 0)


class TestTripleErrors:
    @pytest.mark.parametrize(
        "item", [("a", "R"), "abc", ("a", "R", "b", "x"), ("a", "R", "b", {}, 1), 7]
    )
    def test_bad_shapes(self, item):
        with pytest.raises(TypeError, match="each triple must be"):
            ec.from_triples([item])

    @pytest.mark.parametrize("subject", [None, ""])
    def test_no_subject(self, subject):
        with pytest.raises(ValueError, match="the subject of triple 0 .* has no name"):
            ec.from_triples([(subject, "R", "b")])
        with pytest.raises(ValueError, match="the object of triple 0"):
            ec.from_triples([("b", "R", subject)])

    @pytest.mark.parametrize("predicate", [None, "", 3])
    def test_bad_predicate(self, predicate):
        with pytest.raises(ValueError, match="predicate of triple 0 .* non-empty string"):
            ec.from_triples([("a", predicate, "b")])

    def test_rel_attribute(self):
        with pytest.raises(ValueError, match="'rel' attribute"):
            ec.from_triples([("a", "R", "b", {"rel": "S"})])
        df = pl.DataFrame({"subject": ["a"], "predicate": ["R"], "object": ["b"], "rel": ["S"]})
        with pytest.raises(ValueError, match="'rel' attribute"):
            ec.from_triples(df)

    def test_source_and_target_attributes(self):
        with pytest.raises(ValueError, match="'source' can't be an attribute"):
            ec.from_triples([("a", "R", "b", {"source": "x"})])

    def test_dataframe_columns(self):
        df = pl.DataFrame({"subject": ["a"], "predicate": ["R"], "object": ["b"]})
        with pytest.raises(ValueError, match="no column 'o'"):
            ec.from_triples(df, columns=("subject", "predicate", "o"))
        with pytest.raises(ValueError, match="columns= must name"):
            ec.from_triples(df, columns=("subject", "predicate"))

    def test_bad_types(self):
        with pytest.raises(TypeError, match="types= must be a dict"):
            ec.from_triples(CAROL, types=["Person"])

    def test_bad_weight(self):
        with pytest.raises(TypeError):
            ec.from_triples([("a", "R", "b", {"weight": "heavy"})])

    def test_bad_combine(self):
        with pytest.raises(ValueError):
            ec.from_triples(CAROL, combine="average")

    def test_graph_errors(self):
        with pytest.raises(TypeError, match="graph= must be a Graph"):
            ec.from_triples(CAROL, graph={"nodes": []})
        with pytest.raises(
            ValueError, match="directed=False doesn't match graph=, which is directed"
        ):
            ec.from_triples(CAROL, graph=ec.Graph(directed=True), directed=False)
        with pytest.raises(ValueError, match="graph_name="):
            ec.from_triples(CAROL, graph=ec.Graph(), graph_name="x")
        ec.from_triples(CAROL, graph=ec.Graph(), directed=False)


class TestAtomic:
    def _graph(self):
        g = ec.Graph(directed=True).add_node("a", type="P", n=1)
        g.add_edge("a", "b", rel="R", n=1, auto_create_nodes=True)
        return g

    def test_an_error_leaves_the_graph_as_it_was(self):
        g = self._graph()
        before, steps = _state(g), len(g.steps)
        triples = [("a", "R", "b", {"n": 2}), ("c", "S", "d"), ("a", "R", "b", {"n": "x"})]
        with pytest.raises(TypeError, match="needs numbers"):
            ec.from_triples(triples, types={"a": "Q", "c": "P"}, combine={"n": "sum"}, graph=g)
        assert _state(g) == before
        assert len(g.steps) == steps

    def test_a_bad_weight_late_in_the_batch(self):
        g = self._graph()
        before = _state(g)
        with pytest.raises(TypeError):
            ec.from_triples(
                [("a", "S", "z"), ("z", "R", "a", {"weight": "x"})], types={"a": "Q"}, graph=g
            )
        assert _state(g) == before

    def test_a_bad_document_late_in_the_list(self):
        g = self._graph()
        before = _state(g)
        docs = [
            GraphDocument([Node("a", "Q")], [], Document("x")),
            GraphDocument([Node(None)], [], Document("y")),
        ]
        with pytest.raises(ValueError, match="node 0 of document 1 has no name"):
            ec.from_graph_documents(docs, graph=g)
        assert _state(g) == before


class TestSteps:
    def test_one_step(self):
        g = ec.from_triples(CAROL, types={"Scrooge": "Person"})
        step = g.steps[-1]
        assert (step.kind, step.method) == (KIND_BUILD_EDGES, "from_triples")
        assert step.code == "from_triples(<list>, types={'Scrooge': 'Person'})"
        assert step.narration == "4 nodes and 3 edges added."
        assert step.delta.nodes_added == ["Scrooge", "Bob", "Tim", "Marley"]
        assert step.delta.edges_added == [("Scrooge", "Bob"), ("Bob", "Tim"), ("Marley", "Scrooge")]

    def test_adding_to_a_graph(self):
        g = ec.from_triples(CAROL, types={"Scrooge": "Person"})
        n = len(g.steps)
        ec.from_triples(
            [
                ("Scrooge", "EMPLOYS", "Bob", {"wage": 15}),
                ("Scrooge", "HAUNTS", "Bob"),
                ("Bob", "FATHER_OF", "Tim"),
            ],
            types={"Scrooge": "Miser", "Bob": None},
            combine={"wage": "sum"},
            graph=g,
        )
        assert len(g.steps) == n + 1
        step = g.steps[-1]
        assert step.code == (
            "from_triples(<list>, types={'Scrooge': 'Miser', 'Bob': None}, "
            "combine={'wage': 'sum'}, graph=G)"
        )
        assert step.narration == "1 edge added, 1 node and 1 edge updated."
        assert step.delta.nodes_added == []
        assert step.delta.nodes_mutated == ["Scrooge"]
        assert step.delta.edges_mutated == [("Scrooge", "Bob")]
        assert step.delta.attrs_changed == {"type": 1, "wage": 1}

    def test_nothing_new(self):
        g = ec.from_triples(CAROL)
        ec.from_triples(CAROL[:1], graph=g)
        assert g.steps[-1].narration == "Nothing new."
        assert g.steps[-1].delta.edges_mutated == []

    def test_other_arguments_in_the_code(self):
        df = pl.DataFrame({"s": ["a"], "p": ["R"], "o": ["b"]})
        g = ec.from_triples(df, columns=["s", "p", "o"], directed=False, graph_name="g")
        assert g.steps[-1].code == (
            "from_triples(<DataFrame>, columns=('s', 'p', 'o'), directed=False, graph_name='g')"
        )
        g = ec.from_graph_documents([], include_source=True, source_ids=None)
        assert (
            g.steps[-1].code == "from_graph_documents(<list>, include_source=True, source_ids=None)"
        )
        assert g.steps[-1].method == "from_graph_documents"

    def test_play(self):
        g = ec.from_triples(CAROL)
        ec.from_triples([("Tim", "LOVES", "Bob")], graph=g)
        g.play()


def _doc(text, nodes, rels, **metadata):
    return GraphDocument(nodes, rels, Document(text, metadata))


class TestFromGraphDocuments:
    def test_objects(self):
        scrooge, bob = Node("Scrooge", "Person", {"age": 60}), Node("Bob", "Person")
        doc = _doc(
            "Scrooge employs Bob.",
            [scrooge, bob],
            [Relationship(scrooge, bob, "EMPLOYS", {"weight": 2, "wage": 15})],
            id="c1",
        )
        g = ec.from_graph_documents([doc])
        assert g.is_directed()
        assert _state(g) == (
            [
                ("Scrooge", {"type": "Person", "age": 60, "text_unit_ids": ["c1"]}),
                ("Bob", {"type": "Person", "text_unit_ids": ["c1"]}),
            ],
            [("Scrooge", "Bob", 2.0, {"rel": "EMPLOYS", "wage": 15, "text_unit_ids": ["c1"]})],
        )

    def test_a_single_document(self):
        doc = _doc("x", [Node("a")], [], id="c1")
        assert _state(ec.from_graph_documents(doc)) == _state(ec.from_graph_documents([doc]))
        d = {"nodes": [{"id": "a"}], "relationships": []}
        assert ec.from_graph_documents(d).count_nodes() == 1

    def test_dicts(self):
        doc = {
            "nodes": [{"id": "a", "type": "P", "properties": {"k": 1}}],
            "relationships": [
                {"source": {"id": "a", "type": "P"}, "target": {"id": "b"}, "type": "R"}
            ],
            "source": {"page_content": "text", "metadata": {"id": "c1"}},
        }
        g = ec.from_graph_documents([doc])
        assert _state(g) == (
            [
                ("a", {"type": "P", "k": 1, "text_unit_ids": ["c1"]}),
                ("b", {"text_unit_ids": ["c1"]}),
            ],
            [("a", "b", None, {"rel": "R", "text_unit_ids": ["c1"]})],
        )

    def test_plain_endpoints(self):
        doc = GraphDocument([], [Relationship("a", 7, "R")])
        g = ec.from_graph_documents(doc)
        assert _state(g) == ([("a", None), ("7", None)], [("a", "7", None, {"rel": "R"})])

    def test_ids_become_strings(self):
        g = ec.from_graph_documents(GraphDocument([Node(1), Node(2.0, None)], []))
        assert _state(g)[0] == [("1", {"type": "Node"}), ("2.0", None)]

    def test_document_ids(self):
        text = "Scrooge employs Bob."
        md5 = hashlib.md5(text.encode("utf-8")).hexdigest()
        cases = [
            (Document(text, {"id": "m"}, id="d"), "m"),
            (Document(text, {"id": 5}), "5"),
            (Document(text, {}, id="d"), "d"),
            (Document(text, {"id": ""}), md5),
            (Document(text), md5),
            ({"page_content": text}, md5),
        ]
        for source, expected in cases:
            g = ec.from_graph_documents(GraphDocument([Node("a")], [], source))
            assert _attrs(g, "a")["text_unit_ids"] == [expected]

    def test_no_source_means_no_ids(self):
        g = ec.from_graph_documents(GraphDocument([Node("a", "P")], [], None), include_source=True)
        assert _state(g) == ([("a", {"type": "P"})], [])

    def test_provenance_is_gathered(self):
        a, b = Node("a", "P"), Node("b", "P")
        docs = [
            _doc("1", [a, b], [Relationship(a, b, "R")], id="c1"),
            _doc("2", [a], [Relationship(a, b, "R"), Relationship(a, b, "S")], id="c2"),
            _doc("3", [a], [], id="c1"),
        ]
        g = ec.from_graph_documents(docs)
        assert _attrs(g, "a")["text_unit_ids"] == ["c1", "c2"]
        assert _attrs(g, "b")["text_unit_ids"] == ["c1", "c2"]
        assert [(e[3]["rel"], e[3]["text_unit_ids"]) for e in _edges(g)] == [
            ("R", ["c1", "c2"]),
            ("S", ["c2"]),
        ]

    def test_provenance_is_added_to_existing_ids(self):
        g = ec.Graph(directed=True).add_node("a", text_unit_ids=["old"])
        ec.from_graph_documents(_doc("x", [Node("a")], [], id="new"), graph=g)
        assert _attrs(g, "a")["text_unit_ids"] == ["old", "new"]

    def test_source_ids(self):
        doc = _doc("x", [Node("a")], [Relationship("a", "b", "R")], id="c1")
        g = ec.from_graph_documents(doc, source_ids="chunks")
        assert _attrs(g, "a") == {"type": "Node", "chunks": ["c1"]}
        assert _edges(g)[0][3] == {"rel": "R", "chunks": ["c1"]}
        g = ec.from_graph_documents(doc, source_ids=None)
        assert _attrs(g, "a") == {"type": "Node"}
        assert _edges(g)[0][3] == {"rel": "R"}

    def test_combine_dict_can_name_the_ids(self):
        docs = [_doc("x", [Node("a")], [], id="c1"), _doc("y", [Node("a")], [], id="c2")]
        g = ec.from_graph_documents(docs, combine={"text_unit_ids": "replace"})
        assert _attrs(g, "a")["text_unit_ids"] == ["c2"]

    def test_type_clash(self):
        docs = [
            GraphDocument([Node("Scrooge", "Person")], []),
            GraphDocument([Node("Scrooge", "Character"), Node("Scrooge", "Person")], []),
            GraphDocument([], [Relationship(Node("Scrooge", "Miser"), "x", "R")]),
        ]
        g = ec.from_graph_documents(docs)
        assert _attrs(g, "Scrooge") == {"type": ["Person", "Character", "Miser"]}

    def test_a_type_property_without_a_type(self):
        g = ec.from_graph_documents(GraphDocument([Node("a", None, {"type": "P"})], []))
        assert _attrs(g, "a") == {"type": "P"}

    def test_include_source(self):
        a, b, c = Node("a", "P"), Node("b", "P"), Node("c", "Q")
        docs = [
            _doc("first", [a, b], [Relationship(a, c, "R")], id="c1", page=3, type="ignored"),
            _doc("second", [b], [], id="c2"),
        ]
        g = ec.from_graph_documents(docs, include_source=True)
        nodes, edges = _state(g)
        assert nodes == [
            ("c1", {"page": 3, "text": "first", "type": "Document"}),
            ("a", {"type": "P", "text_unit_ids": ["c1"]}),
            ("b", {"type": "P", "text_unit_ids": ["c1", "c2"]}),
            ("c", {"type": "Q", "text_unit_ids": ["c1"]}),
            ("c2", {"text": "second", "type": "Document"}),
        ]
        mentions = [(s, t) for s, t, _, attrs in edges if attrs["rel"] == "MENTIONS"]
        assert mentions == [("c1", "a"), ("c1", "b"), ("c1", "c"), ("c2", "b")]
        assert g.count_matches("MATCH (:Document)-[:MENTIONS]->(:P)") == 3

    def test_include_source_twice_merges_documents(self):
        doc = _doc("text", [Node("a")], [], id="c1")
        g = ec.from_graph_documents([doc, doc], include_source=True)
        assert (g.count_nodes(), g.count_edges()) == (2, 1)

    def test_empty(self):
        g = ec.from_graph_documents([])
        assert (g.count_nodes(), g.count_edges()) == (0, 0)
        g = ec.from_graph_documents([GraphDocument([], [], Document("x"))], include_source=True)
        assert g.count_nodes() == 1

    def test_graph_and_directed(self):
        g = ec.Graph()
        ec.from_graph_documents(GraphDocument([], [Relationship("a", "b", "R")]), graph=g)
        ec.from_graph_documents(GraphDocument([], [Relationship("b", "a", "R")]), graph=g)
        assert g.count_edges() == 1
        g = ec.from_graph_documents([], directed=False)
        assert not g.is_directed()


class TestGraphDocumentErrors:
    @pytest.mark.parametrize("node_id", [None, ""])
    def test_no_id(self, node_id):
        with pytest.raises(ValueError, match="node 0 of document 0 has no name"):
            ec.from_graph_documents(GraphDocument([Node(node_id)], []))
        with pytest.raises(ValueError, match="the target of relationship 0 of document 0"):
            ec.from_graph_documents(GraphDocument([], [Relationship("a", Node(node_id), "R")]))

    @pytest.mark.parametrize("kind", [None, "", 3])
    def test_bad_relationship_type(self, kind):
        with pytest.raises(ValueError, match="type of relationship 0 of document 0"):
            ec.from_graph_documents(GraphDocument([], [Relationship("a", "b", kind)]))

    def test_type_twice(self):
        with pytest.raises(ValueError, match="both a type and a 'type' property"):
            ec.from_graph_documents(GraphDocument([Node("a", "P", {"type": "Q"})], []))

    def test_rel_property(self):
        with pytest.raises(ValueError, match="'rel' property"):
            ec.from_graph_documents(GraphDocument([], [Relationship("a", "b", "R", {"rel": "S"})]))

    def test_label_property(self):
        with pytest.raises(ValueError, match="'label' can't be an attribute"):
            ec.from_graph_documents(GraphDocument([Node("a", "P", {"label": "x"})], []))

    def test_bad_source_ids(self):
        with pytest.raises(TypeError, match="source_ids= must be an attribute name or None"):
            ec.from_graph_documents([], source_ids=1)

    def test_graph_errors(self):
        with pytest.raises(TypeError, match="graph= must be a Graph"):
            ec.from_graph_documents([], graph=[])
        with pytest.raises(ValueError, match="doesn't match graph="):
            ec.from_graph_documents([], graph=ec.Graph(), directed=True)


NAMES = st.sampled_from(["a", "b", "c", "d"])
PREDICATES = st.sampled_from(["R", "S"])
TYPES = st.sampled_from(["P", "Q", ["P", "Q"], ["Q"]])
TRIPLE = st.tuples(NAMES, PREDICATES, NAMES, st.integers(0, 3))
BATCH = st.tuples(st.lists(TRIPLE, max_size=5), st.dictionaries(NAMES, TYPES, max_size=3))


def _listed(kind):
    return [kind] if isinstance(kind, str) else list(kind)


class TestAgainstBruteForce:
    @settings(max_examples=150, deadline=None)
    @given(batches=st.lists(BATCH, min_size=1, max_size=4), directed=st.booleans())
    def test_batches(self, batches, directed):
        g = ec.Graph(directed=directed)
        for triples, types in batches:
            ec.from_triples(
                [(s, p, o, {"n": n, "seen": n}) for s, p, o, n in triples],
                types=types,
                combine={"n": "sum", "seen": "union"},
                graph=g,
            )

        order, kinds, edges = [], {}, {}
        for triples, types in batches:
            for s, p, o, n in triples:
                for name in (s, o):
                    if name not in order:
                        order.append(name)
                    if name in types and name not in kinds:
                        kinds[name] = types[name]  # as given, until there's a type to merge
                    elif name in types:
                        merged = list(dict.fromkeys(_listed(kinds[name]) + _listed(types[name])))
                        kinds[name] = merged[0] if len(merged) == 1 else merged
                key = (s, o, p) if directed else (*sorted((s, o)), p)
                if key in edges:
                    edges[key]["n"] += n
                    edges[key]["seen"] = list(dict.fromkeys(edges[key]["seen"] + [n]))
                else:
                    edges[key] = {"rel": p, "n": n, "seen": [n]}

        nodes, found = _state(g)
        assert [label for label, _ in nodes] == order
        for label, attrs in nodes:
            if label in kinds:
                assert attrs == {"type": kinds[label]}
            else:
                assert not attrs
        got = {}
        for s, t, _, attrs in found:
            key = (s, t, attrs["rel"]) if directed else (*sorted((s, t)), attrs["rel"])
            assert key not in got
            got[key] = attrs
        assert got == edges
