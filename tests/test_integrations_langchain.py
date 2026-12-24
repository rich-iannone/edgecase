"""The LangChain graph store, `edgecase.integrations.langchain.EdgeCaseGraph`.

The tests skip without `langchain-neo4j` (`pip install edgecase[test]` has it).
"""

import copy

import edgecase as ec
import pytest

pytest.importorskip("langchain_neo4j")

from langchain_core.documents import Document  # noqa: E402
from langchain_core.language_models import FakeListLLM  # noqa: E402
from langchain_neo4j import GraphCypherQAChain  # noqa: E402
from langchain_neo4j.graphs.graph_document import GraphDocument, Node, Relationship  # noqa: E402
from langchain_neo4j.graphs.graph_store import GraphStore  # noqa: E402

from edgecase.integrations.langchain import EdgeCaseGraph  # noqa: E402


def _carol():
    g = ec.Graph(directed=True).add_nodes(
        [
            ("Scrooge", {"type": "Person", "age": 60}),
            ("Bob Cratchit", {"type": "Person", "age": 35, "tags": ["clerk", "father"]}),
            ("Tiny Tim", {"type": "Person", "age": 6}),
            ("London", {"type": "Place"}),
            ("Fog", {}),
        ]
    )
    g.add_edges(
        [
            ("Bob Cratchit", "Scrooge", {"rel": "WORKS_FOR", "wage": 15}),
            ("Tiny Tim", "Bob Cratchit", {"rel": "SON_OF"}),
            ("Scrooge", "London", {"rel": "LIVES_IN"}),
            ("Fog", "London", {}),
        ]
    )
    return g


# An ontology of the people of _carol(), with a property that none of them has and a
# relationship to anything
_ONTOLOGY = """
version: 0.3.0.dev0
name: carol
concepts:
  - name: Person
    type: EntityType
    description: A character of the story
    relationships:
      - {name: age, roles: [{concept: Integer}], multiplicity: ManyToOne,
         verbalizes: ["{Person} has age- {Integer}"]}
      - {name: nickname, roles: [{concept: String}], multiplicity: ManyToOne,
         verbalizes: ["{Person} is called {String}"]}
      - {name: WORKS_FOR, roles: [{concept: Person, name: employer}],
         verbalizes: ["{Person} works for {Person:employer}"]}
      - {name: LIVES_IN, roles: [{concept: Place}], multiplicity: ManyToOne,
         verbalizes: ["{Person} lives in {Place}"]}
      - {name: HAUNTED_BY, roles: [{concept: Any}], verbalizes: ["{Person} is haunted by {Any}"]}
  - {name: Place, type: EntityType}
"""


def _haunting():
    marley = Node(id="Marley", type="Ghost", properties={"stave": 1})
    scrooge = Node(id="Scrooge", type="Person")
    return GraphDocument(
        nodes=[marley, scrooge],
        relationships=[
            Relationship(source=marley, target=scrooge, type="haunts", properties={"night": 1})
        ],
        source=Document(page_content="Marley's ghost haunts Scrooge.", metadata={"id": "c1"}),
    )


def test_it_is_a_graph_store():
    store = EdgeCaseGraph(_carol())
    assert isinstance(store, GraphStore)
    assert store.get_schema is store.schema
    assert store.get_structured_schema is store.structured_schema


def test_it_starts_a_directed_graph():
    store = EdgeCaseGraph()
    assert store.graph.is_directed() and store.graph.count_nodes() == 0
    assert store.get_structured_schema == {
        "node_props": {},
        "rel_props": {},
        "relationships": [],
        "metadata": {"constraint": [], "index": []},
    }


def test_its_arguments_are_checked():
    with pytest.raises(TypeError, match="graph= must be a Graph or None; got dict"):
        EdgeCaseGraph({})
    with pytest.raises(TypeError, match="label_key= must be an attribute name or None; got int"):
        EdgeCaseGraph(label_key=1)


def test_the_structured_schema_is_neo4js():
    schema = EdgeCaseGraph(_carol()).get_structured_schema
    assert schema["node_props"] == {
        "Person": [
            {"property": "age", "type": "INTEGER"},
            {"property": "name", "type": "STRING"},
            {"property": "tags", "type": "LIST"},
        ],
        "Place": [{"property": "name", "type": "STRING"}],
    }
    assert schema["rel_props"] == {"WORKS_FOR": [{"property": "wage", "type": "INTEGER"}]}
    # The unlabeled node and the untyped edge have no place in Neo4j's schema
    assert sorted(schema["relationships"], key=lambda r: r["type"]) == [
        {"start": "Person", "type": "LIVES_IN", "end": "Place"},
        {"start": "Person", "type": "SON_OF", "end": "Person"},
        {"start": "Person", "type": "WORKS_FOR", "end": "Person"},
    ]
    assert schema["metadata"] == {"constraint": [], "index": []}


def test_the_schema_text_is_neo4js():
    text = EdgeCaseGraph(_carol()).get_schema
    assert text.splitlines() == [
        "Node properties:",
        "Person {age: INTEGER, name: STRING, tags: LIST}",
        "Place {name: STRING}",
        "Relationship properties:",
        "WORKS_FOR {wage: INTEGER}",
        "The relationships:",
        "(:Person)-[:LIVES_IN]->(:Place)",
        "(:Person)-[:SON_OF]->(:Person)",
        "(:Person)-[:WORKS_FOR]->(:Person)",
    ]


def test_the_enhanced_schema_has_examples():
    g = _carol()
    g.add_nodes([(f"Clerk {i}", {"type": "Clerk", "desk": "x" * 60 + str(i)}) for i in range(12)])
    store = EdgeCaseGraph(g, enhanced_schema=True)
    assert store._enhanced_schema
    person = {p["property"]: p for p in store.get_structured_schema["node_props"]["Person"]}
    assert person["age"] == {
        "property": "age",
        "type": "INTEGER",
        "values": [60, 35, 6],
        "distinct_count": 3,
        "min": 6,
        "max": 60,
    }
    assert person["tags"]["min_size"] == person["tags"]["max_size"] == 2
    desk = store.get_structured_schema["node_props"]["Clerk"][0]
    assert desk["distinct_count"] == 12 and len(desk["values"]) == 10
    assert all(len(v) == 50 for v in desk["values"])
    text = store.get_schema
    assert "- **Person**" in text
    assert "  - `age`: INTEGER Min: 6, Max: 60" in text
    assert "  - `name`: STRING Available options: ['Scrooge', 'Bob Cratchit', 'Tiny Tim']" in text
    assert "  - `tags`: LIST Min Size: 2, Max Size: 2" in text
    # More than ten values give one example
    assert f'  - `desk`: STRING Example: "{"x" * 50}"' in text


def test_the_schema_an_ontology_declares():
    store = EdgeCaseGraph(_carol(), ontology=_ONTOLOGY)
    # The graph of the ontology, as from_ossie() makes it
    assert isinstance(store.ontology, ec.Graph)
    assert store.ontology.get_id_from_label("Person") is not None
    schema = store.get_structured_schema
    # The declared properties, without the tags, the wage and the name that it doesn't declare
    assert schema["node_props"] == {
        "Person": [
            {"property": "age", "type": "INTEGER"},
            {"property": "nickname", "type": "STRING"},
        ],
    }
    assert schema["rel_props"] == {}
    # The relationship to anything has no label at its end, and no place in Neo4j's schema
    assert schema["relationships"] == [
        {"start": "Person", "type": "WORKS_FOR", "end": "Person"},
        {"start": "Person", "type": "LIVES_IN", "end": "Place"},
    ]
    text = store.get_schema
    assert text == store.graph.schema_text(ontology=_ONTOLOGY)
    assert "(:Person)-[:HAUNTED_BY]->()" in text
    assert "Person: A character of the story" in text
    assert "Each Person lives in at most one Place." in text


def test_the_enhanced_schema_an_ontology_declares():
    store = EdgeCaseGraph(_carol(), enhanced_schema=True, ontology=_ONTOLOGY)
    person = {p["property"]: p for p in store.get_structured_schema["node_props"]["Person"]}
    assert person["age"] == {
        "property": "age",
        "type": "INTEGER",
        "values": [60, 35, 6],
        "distinct_count": 3,
        "min": 6,
        "max": 60,
    }
    # A declared property that no node has, with no examples
    assert person["nickname"] == {
        "property": "nickname",
        "type": "STRING",
        "values": [],
        "distinct_count": 0,
    }
    text = store.get_schema
    assert text == store.graph.schema_text(samples=True, ontology=_ONTOLOGY)
    assert "  - `age`: INTEGER Min: 6, Max: 60" in text


def test_the_ontology_can_be_its_graph_or_its_file(tmp_path):
    schema = EdgeCaseGraph(_carol(), ontology=_ONTOLOGY).get_schema
    ontology = ec.from_ossie(_ONTOLOGY)
    store = EdgeCaseGraph(_carol(), ontology=ontology)
    assert store.ontology is ontology and store.get_schema == schema
    path = tmp_path / "carol.yaml"
    path.write_text(_ONTOLOGY)
    for source in (path, str(path), ec.read_ossie(_ONTOLOGY)):
        assert EdgeCaseGraph(_carol(), ontology=source).get_schema == schema


def test_the_ontology_is_checked():
    with pytest.raises(TypeError, match="ontology= must be an ontology"):
        EdgeCaseGraph(_carol(), ontology=1)
    with pytest.raises(ec.OssieError, match="needs verbalizes"):
        EdgeCaseGraph(_carol(), ontology=_ONTOLOGY.replace("verbalizes", "verbalize"))
    with pytest.raises(ValueError, match="no concepts"):
        EdgeCaseGraph(_carol(), ontology=_carol())


def test_the_declared_schema_is_read_again_by_refresh_schema():
    store = EdgeCaseGraph(_carol(), enhanced_schema=True, ontology=_ONTOLOGY)
    store.graph.add_nodes([("Fezziwig", {"type": "Person", "nickname": "Old Fezziwig"})])
    store.refresh_schema()
    nickname = store.get_structured_schema["node_props"]["Person"][1]
    assert nickname["values"] == ["Old Fezziwig"]
    assert "  - `nickname`: STRING Available options: ['Old Fezziwig']" in store.get_schema


def test_the_chain_reads_the_declared_schema():
    store = EdgeCaseGraph(_carol(), ontology=_ONTOLOGY)
    cypher = "MATCH (p:Person)-[:WORKS_FOR]->(:Person {name: 'Scrooge'}) RETURN p.name AS clerk"
    llm = FakeListLLM(responses=[cypher, "Bob Cratchit works for Scrooge."])
    chain = GraphCypherQAChain.from_llm(llm, graph=store, allow_dangerous_requests=True)
    assert "nickname" in chain.graph_schema and "tags" not in chain.graph_schema
    assert chain.invoke({"query": "Who works for Scrooge?"})["result"] == (
        "Bob Cratchit works for Scrooge."
    )


def test_a_query_gives_the_rows_as_the_driver_does():
    store = EdgeCaseGraph(_carol())
    rows = store.query("MATCH (p:Person)-[r:WORKS_FOR]->(boss) RETURN p.name AS clerk, boss, r")
    bob = {"name": "Bob Cratchit", "age": 35, "tags": ["clerk", "father"]}
    scrooge = {"name": "Scrooge", "age": 60}
    assert rows == [{"clerk": "Bob Cratchit", "boss": scrooge, "r": (bob, "WORKS_FOR", scrooge)}]
    path = store.query("MATCH p = (:Person {name: 'Tiny Tim'})-->()-->() RETURN p")
    assert path == [{"p": [{"name": "Tiny Tim", "age": 6}, "SON_OF", bob, "WORKS_FOR", scrooge]}]
    assert store.query("MATCH (p:Person) WHERE p.age > $age RETURN p.name", {"age": 30}) == [
        {"p.name": "Scrooge"},
        {"p.name": "Bob Cratchit"},
    ]
    assert store.query("MATCH (p:Person) RETURN count(*) AS n") == [{"n": 3}]


def test_a_query_gives_lists_maps_and_variable_lengths_value_by_value():
    store = EdgeCaseGraph(_carol())
    rows = store.query(
        "MATCH (t {name: 'Tiny Tim'})-[rs:SON_OF|WORKS_FOR*2]->(top) "
        "RETURN [r IN rs | type(r)] AS types, rs, {top: top} AS m, collect(top) AS tops"
    )
    assert len(rows) == 1
    row = rows[0]
    assert row["types"] == ["SON_OF", "WORKS_FOR"]
    assert [r[1] for r in row["rs"]] == ["SON_OF", "WORKS_FOR"]
    assert row["m"] == {"top": {"name": "Scrooge", "age": 60}}
    assert row["tops"] == [{"name": "Scrooge", "age": 60}]


def test_a_union_query():
    store = EdgeCaseGraph(_carol())
    rows = store.query(
        "MATCH (p:Person {name: 'Scrooge'}) RETURN p AS x "
        "UNION MATCH (p:Place) RETURN p AS x "
        "UNION MATCH (p:Person {name: 'Scrooge'}) RETURN p AS x"
    )
    assert rows == [{"x": {"name": "Scrooge", "age": 60}}, {"x": {"name": "London"}}]


def test_a_query_gives_vectors_as_lists():
    g = ec.Graph(directed=True).add_nodes(
        [("a", {"type": "Chunk", "embedding": ec.Vector([0.5, 1.0])})]
    )
    rows = EdgeCaseGraph(g).query("MATCH (c:Chunk) RETURN c, c.embedding AS e")
    assert rows == [{"c": {"name": "a", "embedding": [0.5, 1.0]}, "e": [0.5, 1.0]}]
    assert type(rows[0]["e"]) is list and type(rows[0]["c"]["embedding"]) is list


def test_sanitize_leaves_out_long_lists():
    g = ec.Graph(directed=True).add_nodes(
        [("a", {"type": "Chunk", "embedding": [0.0] * 128, "short": [1, 2]}), ("b", {})]
    )
    g.add_edge("a", "b", rel="NEXT")
    query = (
        "MATCH (c:Chunk)-[r]->() "
        "RETURN c, c.embedding AS e, [c.embedding, [1]] AS l, r, c.short AS s"
    )
    full = EdgeCaseGraph(g).query(query)
    assert len(full[0]["e"]) == 128
    rows = EdgeCaseGraph(g, sanitize=True).query(query)
    assert rows == [
        {
            "c": {"name": "a", "short": [1, 2]},
            "l": [[1]],
            "r": ({"name": "a", "short": [1, 2]}, "NEXT", {"name": "b"}),
            "s": [1, 2],
        }
    ]


def test_a_query_records_no_step_and_reads_only():
    g = _carol()
    steps = len(g.steps)
    store = EdgeCaseGraph(g)
    store.query("MATCH (n) RETURN n")
    assert len(g.steps) == steps
    with pytest.raises(Exception):
        store.query("CREATE (n:Person {name: 'Fred'}) RETURN n")
    assert g.count_nodes() == 5


def test_a_query_with_no_columns_raises():
    with pytest.raises(ValueError, match="names no variables"):
        EdgeCaseGraph(_carol()).query("MATCH ()-->()")


def test_the_label_key():
    store = EdgeCaseGraph(_carol(), label_key="id")
    assert store.query("MATCH (p:Place) RETURN p.id AS id, p") == [
        {"id": "London", "p": {"id": "London"}}
    ]
    assert "Place {id: STRING}" in store.get_schema
    store = EdgeCaseGraph(_carol(), label_key=None)
    assert "Place" not in store.get_structured_schema["node_props"]


def test_add_graph_documents_writes_them_as_neo4j_does():
    doc = _haunting()
    before = copy.deepcopy(doc)
    store = EdgeCaseGraph()
    steps = len(store.graph.steps)
    store.add_graph_documents([doc])
    # The documents aren't changed, and are added in one step
    assert doc == before
    assert len(store.graph.steps) == steps + 1
    assert store.query("MATCH (g:Ghost)-[r:HAUNTS]->(p:Person) RETURN g, r.night AS night, p") == [
        {"g": {"name": "Marley", "stave": 1}, "night": 1, "p": {"name": "Scrooge"}}
    ]
    assert store.query("MATCH (d:Document) RETURN d") == []


def test_the_schema_is_read_again_by_refresh_schema():
    store = EdgeCaseGraph()
    store.add_graph_documents([_haunting()])
    assert store.get_structured_schema["node_props"] == {}
    store.refresh_schema()
    assert store.get_structured_schema["relationships"] == [
        {"start": "Ghost", "type": "HAUNTS", "end": "Person"}
    ]


def test_add_graph_documents_with_their_source():
    store = EdgeCaseGraph()
    store.add_graph_documents([_haunting()], include_source=True)
    rows = store.query(
        "MATCH (d:Document)-[:MENTIONS]->(e) RETURN d.text AS text, e.name AS e ORDER BY e"
    )
    assert rows == [
        {"text": "Marley's ghost haunts Scrooge.", "e": "Marley"},
        {"text": "Marley's ghost haunts Scrooge.", "e": "Scrooge"},
    ]
    # Without an id in its metadata, a document's id is the MD5 hash of its text
    doc = _haunting()
    doc.source.metadata = {}
    store = EdgeCaseGraph()
    store.add_graph_documents([doc], include_source=True)
    ids = [r["d"] for r in store.query("MATCH (d:Document) RETURN d.name AS d")]
    assert len(ids) == 1 and len(ids[0]) == 32


def test_include_source_needs_a_source():
    doc = _haunting()
    doc.source = None
    store = EdgeCaseGraph()
    with pytest.raises(TypeError, match="at least one document has no `source`"):
        store.add_graph_documents([_haunting(), doc], include_source=True)
    assert store.graph.count_nodes() == 0


def test_types_are_written_as_neo4j_writes_them():
    a = Node(id="a", type="`Odd` Label")
    b = Node(id="b", type="Thing")
    doc = GraphDocument(
        nodes=[a, b],
        relationships=[Relationship(source=a, target=b, type="is `part` of")],
        source=Document(page_content="a is part of b"),
    )
    store = EdgeCaseGraph()
    store.add_graph_documents([doc])
    store.refresh_schema()
    assert store.get_structured_schema["relationships"] == [
        {"start": "Odd Label", "type": "IS_PART_OF", "end": "Thing"}
    ]
    assert a.type == "`Odd` Label"


def test_the_base_entity_label():
    store = EdgeCaseGraph()
    store.add_graph_documents([_haunting()], baseEntityLabel=True)
    store.refresh_schema()
    schema = store.get_structured_schema
    assert "__Entity__" not in schema["node_props"]
    assert schema["relationships"] == [{"start": "Ghost", "type": "HAUNTS", "end": "Person"}]
    rows = store.query("MATCH (e:__Entity__) RETURN e.name AS name ORDER BY name")
    assert rows == [{"name": "Marley"}, {"name": "Scrooge"}]


def test_documents_as_dicts():
    store = EdgeCaseGraph()
    marley = {"id": "Marley", "type": "Ghost"}
    store.add_graph_documents(
        [
            {
                "nodes": [marley],
                "relationships": [
                    {
                        "source": marley,
                        "target": {"id": "Scrooge", "type": "Person"},
                        "type": "haunts",
                    }
                ],
            }
        ]
    )
    assert store.query("MATCH (:Ghost)-[r:HAUNTS]->(p:Person) RETURN p.name AS p") == [
        {"p": "Scrooge"}
    ]


def test_graph_cypher_qa_chain_runs_on_it():
    store = EdgeCaseGraph(_carol())
    cypher = "MATCH (p:Person)-[:WORKS_FOR]->(:Person {name: 'Scrooge'}) RETURN p.name AS clerk"
    llm = FakeListLLM(responses=[cypher, "Bob Cratchit works for Scrooge."])
    chain = GraphCypherQAChain.from_llm(
        llm, graph=store, allow_dangerous_requests=True, return_intermediate_steps=True
    )
    result = chain.invoke({"query": "Who works for Scrooge?"})
    assert result["result"] == "Bob Cratchit works for Scrooge."
    assert result["intermediate_steps"] == [
        {"query": cypher},
        {"context": [{"clerk": "Bob Cratchit"}]},
    ]


def test_the_chain_corrects_a_relationships_direction():
    # `validate_cypher=True` turns a pattern against the schema's relationships around
    store = EdgeCaseGraph(_carol())
    llm = FakeListLLM(
        responses=[
            "MATCH (c:Place)-[:LIVES_IN]->(p:Person) RETURN p.name AS p",
            "Scrooge.",
        ]
    )
    chain = GraphCypherQAChain.from_llm(
        llm,
        graph=store,
        allow_dangerous_requests=True,
        validate_cypher=True,
        return_intermediate_steps=True,
    )
    result = chain.invoke({"query": "Who lives in London?"})
    assert result["intermediate_steps"] == [
        {"query": "MATCH (c:Place)<-[:LIVES_IN]-(p:Person) RETURN p.name AS p"},
        {"context": [{"p": "Scrooge"}]},
    ]
