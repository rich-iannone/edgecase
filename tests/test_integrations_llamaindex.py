"""The LlamaIndex graph store, `edgecase.integrations.llamaindex.EdgeCaseGraphStore`.

The tests skip without `llama-index-core` (`pip install edgecase[test]` has it, on Python 3.11
and later).
"""

import asyncio

import edgecase as ec
import pytest

pytest.importorskip("llama_index.core")

from llama_index.core import PropertyGraphIndex, QueryBundle  # noqa: E402
from llama_index.core.base.embeddings.base import BaseEmbedding  # noqa: E402
from llama_index.core.graph_stores.types import (  # noqa: E402
    ChunkNode,
    EntityNode,
    LabelledNode,
    PropertyGraphStore,
    Relation,
)
from llama_index.core.indices.property_graph import (  # noqa: E402
    ImplicitPathExtractor,
    LLMSynonymRetriever,
    SimpleLLMPathExtractor,
    TextToCypherRetriever,
    VectorContextRetriever,
)
from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata  # noqa: E402
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode  # noqa: E402
from llama_index.core.vector_stores.types import (  # noqa: E402
    FilterCondition,
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
)

from edgecase.integrations.llamaindex import EdgeCaseGraphStore  # noqa: E402


class ScriptedLLM(CustomLLM):
    """A stand-in for a language model: the reply to a prompt is the one whose key is in it."""

    replies: dict[str, str]
    prompts: list[str] = []

    @property
    def metadata(self):
        return LLMMetadata()

    def complete(self, prompt, formatted=False, **kwargs):
        self.prompts.append(prompt)
        for key, reply in self.replies.items():
            if key in prompt:
                return CompletionResponse(text=reply)
        return CompletionResponse(text="")

    def stream_complete(self, prompt, formatted=False, **kwargs):
        yield self.complete(prompt)


NAMES = ["scrooge", "marley", "fred", "london"]


class NameEmbedding(BaseEmbedding):
    """Embeds a text by which of a few names are in it, with a little of a fifth value so that
    no embedding is zero."""

    def _embed(self, text):
        text = text.lower()
        return [1.0 if name in text else 0.0 for name in NAMES] + [0.25]

    def _get_text_embedding(self, text):
        return self._embed(text)

    def _get_query_embedding(self, query):
        return self._embed(query)

    async def _aget_query_embedding(self, query):
        return self._embed(query)


def _carol():
    g = ec.Graph(directed=True).add_nodes(
        [
            ("Scrooge", {"type": "PERSON", "age": 60}),
            ("Bob Cratchit", {"type": "PERSON", "age": 35}),
            ("Tiny Tim", {"type": "PERSON", "age": 6}),
            ("London", {"type": "PLACE"}),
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


# An ontology of the people and places of _carol(), with a property that none of them has
_ONTOLOGY = """
version: 0.3.0.dev0
name: carol
concepts:
  - name: PERSON
    type: EntityType
    description: A character of the story
    relationships:
      - {name: age, roles: [{concept: Integer}], multiplicity: ManyToOne,
         verbalizes: ["{PERSON} has age- {Integer}"]}
      - {name: WORKS_FOR, roles: [{concept: PERSON, name: employer}],
         verbalizes: ["{PERSON} works for {PERSON:employer}"]}
      - {name: LIVES_IN, roles: [{concept: PLACE}], multiplicity: ManyToOne,
         verbalizes: ["{PERSON} lives in {PLACE}"]}
  - name: PLACE
    type: EntityType
    description: Where someone lives
    relationships:
      - {name: population, roles: [{concept: Integer}], multiplicity: ManyToOne,
         verbalizes: ["{PLACE} has population- {Integer}"]}
"""


def _text(triplets):
    return [f"{s.id} -> {r.label} -> {t.id}" for s, r, t in triplets]


def _haunting():
    """A store with a chunk, the two entities found in it and the relation between them, as a
    `PropertyGraphIndex` upserts them."""
    store = EdgeCaseGraphStore()
    store.upsert_nodes([ChunkNode(text="Marley haunts Scrooge.", id_="c1", properties={"n": 1})])
    source = {"triplet_source_id": "c1"}
    store.upsert_nodes(
        [
            EntityNode(name="Marley", label="GHOST", properties=source),
            EntityNode(name="Scrooge", label="PERSON", properties=source),
        ]
    )
    store.upsert_relations(
        [Relation(label="HAUNTS", source_id="Marley", target_id="Scrooge", properties=source)]
    )
    return store


# The store


def test_it_is_a_property_graph_store():
    store = EdgeCaseGraphStore(_carol())
    assert isinstance(store, PropertyGraphStore)
    assert store.supports_structured_queries and store.supports_vector_queries
    assert store.client is store.graph
    assert store.sanitize_query_output


def test_it_starts_a_directed_graph():
    store = EdgeCaseGraphStore()
    assert store.graph.is_directed() and store.graph.count_nodes() == 0
    assert store.get_schema() == {
        "node_props": {},
        "rel_props": {},
        "relationships": [],
        "metadata": {"constraint": [], "index": []},
    }


def test_its_graph_is_checked():
    with pytest.raises(TypeError, match="graph= must be a Graph or None; got dict"):
        EdgeCaseGraphStore({})


def test_the_schema_can_wait():
    store = EdgeCaseGraphStore(_carol(), refresh_schema=False)
    assert store.structured_schema == {}
    # get_schema() reads a schema that was never read
    assert "PERSON" in store.get_schema()["node_props"]


# Upserting


def test_nodes_are_stored_as_neo4j_stores_them():
    store = _haunting()
    g = store.graph
    assert g.get_node(g._graph.id_from_label("c1")).attributes == {
        "type": "Chunk",
        "text": "Marley haunts Scrooge.",
        "n": 1,
    }
    marley = g.get_node(g._graph.id_from_label("Marley")).attributes
    assert marley == {"type": "GHOST", "triplet_source_id": "c1"}
    assert sorted(_text(store.get_triplets(relation_names=["MENTIONS"]))) == [
        "c1 -> MENTIONS -> Marley",
        "c1 -> MENTIONS -> Scrooge",
    ]
    assert _text(store.get_triplets()) == ["Marley -> HAUNTS -> Scrooge"]


def test_each_upsert_is_a_step():
    store = EdgeCaseGraphStore()
    store.upsert_nodes(
        [
            ChunkNode(text="Marley haunts Scrooge.", id_="c1"),
            EntityNode(name="Marley", properties={"triplet_source_id": "c1"}),
        ]
    )
    assert len(store.graph.steps) == 1
    # The chunk in the same call gets its MENTIONS edge
    assert _text(store.get_triplets(relation_names=["MENTIONS"])) == ["c1 -> MENTIONS -> Marley"]
    store.upsert_relations([Relation(label="HAUNTS", source_id="Marley", target_id="Scrooge")])
    assert len(store.graph.steps) == 2
    step = store.graph.steps[-1]
    assert step.code == "store.upsert_relations(<list>)"
    # Nothing to upsert is no step
    store.upsert_nodes([])
    store.upsert_relations([])
    assert len(store.graph.steps) == 2


def test_an_entity_without_its_chunk_has_no_mentions():
    store = EdgeCaseGraphStore()
    store.upsert_nodes([EntityNode(name="Marley", properties={"triplet_source_id": "c9"})])
    assert store.graph.count_nodes() == 1 and store.graph.count_edges() == 0


def test_embeddings_are_vectors():
    store = EdgeCaseGraphStore()
    store.upsert_nodes(
        [
            EntityNode(name="Marley", embedding=[0.5, 0.25]),
            ChunkNode(text="Marley was dead.", id_="c1", embedding=[1.0, 0.0]),
        ]
    )
    vectors = store.graph.get_node_attrs("embedding")
    assert all(isinstance(v, ec.Vector) for v in vectors.values())
    marley, chunk = store.get(ids=["Marley", "c1"])
    assert marley.embedding == [0.5, 0.25] and chunk.embedding == [1.0, 0.0]
    assert "embedding" not in marley.properties


def test_an_upsert_updates_a_node():
    store = _haunting()
    store.upsert_nodes(
        [EntityNode(name="Marley", label="PARTNER", properties={"dead": True, "stave": 1})]
    )
    (marley,) = store.get(ids=["Marley"])
    # The label adds to the types, as a Neo4j label does, and the label read back is the first
    assert store.graph.get_node(store.graph._graph.id_from_label("Marley")).attributes["type"] == [
        "GHOST",
        "PARTNER",
    ]
    assert marley.label == "GHOST"
    assert marley.properties == {"triplet_source_id": "c1", "dead": True, "stave": 1}
    assert store.graph.count_nodes() == 3


def test_a_name_with_quotes_is_kept():
    store = EdgeCaseGraphStore()
    store.upsert_nodes([EntityNode(name='The "Ghost"', label="GHOST")])
    (ghost,) = store.get()
    assert ghost.id == "The  Ghost " and ghost.name == 'The "Ghost"'
    assert ghost.properties == {}
    assert store.graph.get_node(1).label == "The  Ghost "


def test_only_entities_and_chunks_are_upserted():
    class Other(LabelledNode):
        def __str__(self):
            return "other"

        @property
        def id(self):
            return "other"

    with pytest.raises(TypeError, match="takes EntityNodes and ChunkNodes; got Other"):
        EdgeCaseGraphStore().upsert_nodes([Other()])


def test_relations_are_edges():
    store = EdgeCaseGraphStore()
    store.upsert_relations(
        [
            Relation(label="EMPLOYS", source_id="Scrooge", target_id="Bob", properties={"w": 15}),
            Relation(label="EMPLOYS", source_id="Scrooge", target_id="Bob", properties={"x": 1}),
            Relation(label="PAYS", source_id="Scrooge", target_id="Bob", properties={"weight": 2}),
        ]
    )
    g = store.graph
    # The ends are added, without types
    assert g.count_nodes() == 2 and g.get_node(1).attributes is None
    # The same ends and label are one edge, which takes the new properties
    assert g.count_edges() == 2
    employs, pays = (triplet[1] for triplet in store.get_triplets())
    assert employs.label == "EMPLOYS" and employs.properties == {"w": 15, "x": 1}
    assert pays.properties == {"weight": 2.0}
    assert g.get_edge(2).weight == 2.0
    (scrooge,) = store.get(ids=["Scrooge"])
    assert isinstance(scrooge, EntityNode) and scrooge.label == "entity"


# Reading


def test_get_finds_nodes_by_id_and_property():
    store = EdgeCaseGraphStore(_carol())
    assert [n.id for n in store.get()] == ["Scrooge", "Bob Cratchit", "Tiny Tim", "London", "Fog"]
    # In the order of the ids, without those not in the graph
    assert [n.id for n in store.get(ids=["London", "Nobody", "Scrooge", "London"])] == [
        "London",
        "Scrooge",
    ]
    assert [n.id for n in store.get(properties={"age": 35})] == ["Bob Cratchit"]
    # Every property must match
    assert store.get(properties={"age": 35, "type": "PERSON"}) == []
    assert [n.id for n in store.get(properties={"age": 6}, ids=["Tiny Tim", "Scrooge"])] == [
        "Tiny Tim"
    ]


def test_nodes_read_back_as_llamaindex_nodes():
    g = _carol()
    g.add_nodes([("c1", {"type": ["Chunk", "Page"], "text": "Fog everywhere.", "page": 1})])
    g.add_nodes([("n7", {"name": "Fred", "type": 3})])
    store = EdgeCaseGraphStore(g)
    scrooge, fog, chunk, fred = store.get(ids=["Scrooge", "Fog", "c1", "n7"])
    assert isinstance(scrooge, EntityNode)
    assert (scrooge.name, scrooge.label, scrooge.properties) == ("Scrooge", "PERSON", {"age": 60})
    assert (fog.name, fog.label, fog.properties) == ("Fog", "entity", {})
    assert isinstance(chunk, ChunkNode)
    assert (chunk.id, chunk.text, chunk.properties) == ("c1", "Fog everywhere.", {"page": 1})
    # A name that isn't the label is a property, and so is a type that isn't labels
    assert (fred.name, fred.label, fred.properties) == ("n7", "entity", {"name": "Fred", "type": 3})


def test_get_triplets_filters():
    store = EdgeCaseGraphStore(_carol())
    assert _text(store.get_triplets()) == [
        "Bob Cratchit -> WORKS_FOR -> Scrooge",
        "Tiny Tim -> SON_OF -> Bob Cratchit",
        "Scrooge -> LIVES_IN -> London",
        "Fog ->  -> London",
    ]
    assert _text(store.get_triplets(entity_names=["Scrooge"])) == [
        "Bob Cratchit -> WORKS_FOR -> Scrooge",
        "Scrooge -> LIVES_IN -> London",
    ]
    assert _text(store.get_triplets(ids=["Tiny Tim", "London"])) == [
        "Tiny Tim -> SON_OF -> Bob Cratchit",
        "Scrooge -> LIVES_IN -> London",
        "Fog ->  -> London",
    ]
    assert _text(store.get_triplets(relation_names=["SON_OF", "LIVES_IN"])) == [
        "Tiny Tim -> SON_OF -> Bob Cratchit",
        "Scrooge -> LIVES_IN -> London",
    ]
    # The source, the relation or the target has the properties
    assert _text(store.get_triplets(properties={"wage": 15})) == [
        "Bob Cratchit -> WORKS_FOR -> Scrooge"
    ]
    assert _text(store.get_triplets(properties={"age": 6})) == [
        "Tiny Tim -> SON_OF -> Bob Cratchit"
    ]
    # Every filter given must match
    assert _text(store.get_triplets(entity_names=["Scrooge"], relation_names=["LIVES_IN"])) == [
        "Scrooge -> LIVES_IN -> London"
    ]
    assert store.get_triplets(entity_names=["Scrooge"], ids=["Tiny Tim"]) == []
    assert store.get_triplets(entity_names=["Nobody"]) == []


def test_get_triplets_matches_a_name_attribute():
    g = ec.Graph(directed=True).add_nodes([("n1", {"name": "Fred"}), ("n2", {"name": "Scrooge"})])
    g.add_edges([("n1", "n2", {"rel": "NEPHEW_OF"})])
    store = EdgeCaseGraphStore(g)
    assert _text(store.get_triplets(entity_names=["Fred"])) == ["n1 -> NEPHEW_OF -> n2"]


def test_triplets_have_their_ends_and_properties():
    store = EdgeCaseGraphStore(_carol())
    source, relation, target = store.get_triplets(relation_names=["WORKS_FOR"])[0]
    assert (source.id, target.id) == ("Bob Cratchit", "Scrooge")
    assert relation.source_id == "Bob Cratchit" and relation.target_id == "Scrooge"
    assert relation.properties == {"wage": 15}
    assert source.properties == {"age": 35}


def test_get_rel_map_follows_relations_out():
    store = EdgeCaseGraphStore(_carol())
    scrooge = store.get(ids=["Scrooge"])
    assert _text(store.get_rel_map(scrooge, depth=1)) == [
        "Bob Cratchit -> WORKS_FOR -> Scrooge",
        "Scrooge -> LIVES_IN -> London",
    ]
    # The nearest first, then by edge ID
    assert _text(store.get_rel_map(scrooge, depth=2)) == [
        "Bob Cratchit -> WORKS_FOR -> Scrooge",
        "Scrooge -> LIVES_IN -> London",
        "Tiny Tim -> SON_OF -> Bob Cratchit",
        "Fog ->  -> London",
    ]
    assert len(store.get_rel_map(scrooge, depth=2, limit=3)) == 3
    assert store.get_rel_map(scrooge, limit=0) == []
    assert _text(store.get_rel_map(scrooge, depth=2, ignore_rels=["WORKS_FOR"])) == [
        "Scrooge -> LIVES_IN -> London",
        "Fog ->  -> London",
    ]


def test_get_rel_map_gives_each_triplet_once():
    store = EdgeCaseGraphStore(_carol())
    nodes = store.get(ids=["Scrooge", "London", "Scrooge"]) + [EntityNode(name="Nobody")]
    assert _text(store.get_rel_map(nodes, depth=1)) == [
        "Bob Cratchit -> WORKS_FOR -> Scrooge",
        "Scrooge -> LIVES_IN -> London",
        "Fog ->  -> London",
    ]


def test_get_rel_map_does_not_follow_mentions():
    store = _haunting()
    store.upsert_nodes(
        [
            ChunkNode(text="Fred visits Scrooge.", id_="c2"),
            EntityNode(name="Fred", properties={"triplet_source_id": "c2"}),
            EntityNode(name="Scrooge", label="PERSON", properties={"triplet_source_id": "c2"}),
        ]
    )
    marley = store.get(ids=["Marley"])
    # Scrooge's chunks don't lead on to Fred
    assert _text(store.get_rel_map(marley, depth=3)) == ["Marley -> HAUNTS -> Scrooge"]


# Querying


def test_structured_query_reads_cypher():
    store = EdgeCaseGraphStore(_carol())
    rows = store.structured_query(
        "MATCH (p:PERSON {name: $name})-[r]->(q) RETURN p, type(r) AS rel, q.name AS other",
        param_map={"name": "Tiny Tim"},
    )
    assert rows == [{"p": {"name": "Tiny Tim", "age": 6}, "rel": "SON_OF", "other": "Bob Cratchit"}]
    with pytest.raises(ValueError, match="CREATE isn.t supported"):
        store.structured_query("CREATE (n:PERSON {name: 'Fred'})")
    assert store.graph.count_nodes() == 5


def test_structured_query_sanitizes_long_lists():
    g = ec.Graph(directed=True).add_nodes([("Scrooge", {"coins": list(range(200)), "age": 60})])
    query = "MATCH (n) RETURN n, n.coins AS coins"
    assert EdgeCaseGraphStore(g).structured_query(query) == [{"n": {"name": "Scrooge", "age": 60}}]
    rows = EdgeCaseGraphStore(g, sanitize_query_output=False).structured_query(query)
    assert len(rows[0]["coins"]) == 200


def test_vector_query_finds_the_nearest_entities():
    g = _carol()
    g.set_node_vectors(
        "embedding",
        [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [0.6, 0.8], [0.5, 0.5]],
    )
    g.add_nodes([("c1", {"type": "Chunk", "text": "x", "embedding": ec.Vector([1.0, 0.0])})])
    g.add_nodes([("Fred", {"type": "PERSON", "embedding": ec.Vector([1.0, 0.0, 0.0])})])
    store = EdgeCaseGraphStore(g)
    nodes, scores = store.vector_query(
        VectorStoreQuery(query_embedding=[1.0, 0.0], similarity_top_k=2)
    )
    # Not the chunk, nor Fred, whose embedding is another length
    assert [n.id for n in nodes] == ["Scrooge", "Bob Cratchit"]
    assert scores == pytest.approx([1.0, 0.8])
    assert all(isinstance(n, EntityNode) for n in nodes)
    nodes, _ = store.vector_query(
        VectorStoreQuery(
            query_embedding=[1.0, 0.0], similarity_top_k=5, node_ids=["Tiny Tim", "London"]
        )
    )
    assert [n.id for n in nodes] == ["London", "Tiny Tim"]


def test_vector_query_filters_by_property():
    g = _carol()
    g.set_node_vectors("embedding", [[1.0, 0.0], [0.8, 0.6], [0.0, 1.0], [0.6, 0.8], [0.5, 0.5]])
    store = EdgeCaseGraphStore(g)
    young = MetadataFilters(
        filters=[MetadataFilter(key="age", value=40, operator=FilterOperator.LT)]
    )
    nodes, _ = store.vector_query(
        VectorStoreQuery(query_embedding=[1.0, 0.0], similarity_top_k=5, filters=young)
    )
    assert [n.id for n in nodes] == ["Bob Cratchit", "Tiny Tim"]
    either = MetadataFilters(
        filters=[
            MetadataFilter(key="age", value=60),
            MetadataFilter(key="age", value=6),
        ],
        condition=FilterCondition.OR,
    )
    nodes, _ = store.vector_query(
        VectorStoreQuery(query_embedding=[1.0, 0.0], similarity_top_k=5, filters=either)
    )
    assert [n.id for n in nodes] == ["Scrooge", "Tiny Tim"]
    nobody = MetadataFilters(filters=[MetadataFilter(key="age", value=99)])
    assert store.vector_query(VectorStoreQuery(query_embedding=[1.0, 0.0], filters=nobody)) == (
        [],
        [],
    )


def test_vector_query_without_vectors_finds_nothing():
    store = EdgeCaseGraphStore(_carol())
    assert store.vector_query(VectorStoreQuery(query_embedding=[1.0, 0.0])) == ([], [])
    with pytest.raises(ValueError, match="needs a query with a query_embedding"):
        store.vector_query(VectorStoreQuery())


# Deleting


def test_delete_by_each_filter():
    store = EdgeCaseGraphStore(_carol())
    steps = len(store.graph.steps)
    store.delete(entity_names=["Fog"])
    assert [n.id for n in store.get()] == ["Scrooge", "Bob Cratchit", "Tiny Tim", "London"]
    store.delete(ids=["London"])
    assert store.graph.count_edges() == 2
    store.delete(relation_names=["SON_OF"])
    assert _text(store.get_triplets()) == ["Bob Cratchit -> WORKS_FOR -> Scrooge"]
    assert store.graph.count_nodes() == 3
    # Every property must match, and nothing to delete is no step
    store.delete(properties={"age": 35, "type": "PERSON"})
    assert store.graph.count_nodes() == 3
    assert len(store.graph.steps) == steps + 3
    store.delete(properties={"age": 35})
    assert [n.id for n in store.get()] == ["Scrooge", "Tiny Tim"]
    store.delete(entity_names=["Nobody"], ids=["Nobody"], relation_names=["NONE"])
    store.delete()
    assert len(store.graph.steps) == steps + 4


def test_delete_is_one_step():
    store = EdgeCaseGraphStore(_carol())
    store.delete(entity_names=["Fog"], ids=["Tiny Tim"], relation_names=["LIVES_IN", "WORKS_FOR"])
    g = store.graph
    assert [n.id for n in store.get()] == ["Scrooge", "Bob Cratchit", "London"]
    assert g.count_edges() == 0
    step = g.steps[-1]
    assert step.kind == "remove" and step.method == "store.delete"
    assert step.code == (
        "G.delete_edge_by_id(1); G.delete_edge_by_id(3); "
        "G.delete_node('Tiny Tim'); G.delete_node('Fog')"
    )
    assert step.delta.nodes_removed == ["Tiny Tim", "Fog"]
    assert step.delta.edges_removed == [("Bob Cratchit", "Scrooge"), ("Scrooge", "London")]


def test_llama_nodes_round_trip_and_delete():
    store = EdgeCaseGraphStore()
    chunk = TextNode(
        text="Marley was dead.",
        id_="c1",
        metadata={"stave": 1},
        relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="d1")},
    )
    store.upsert_llama_nodes([chunk])
    store.upsert_nodes([EntityNode(name="Marley", properties={"triplet_source_id": "c1"})])
    (back,) = store.get_llama_nodes(["c1", "Marley"])
    assert back.id_ == "c1" and back.text == "Marley was dead." and back.metadata == {"stave": 1}
    assert back.ref_doc_id == "d1"
    # By the chunk's id, its entities go too
    store.delete_llama_nodes(node_ids=["c1"])
    assert store.graph.count_nodes() == 0
    store.upsert_llama_nodes([chunk])
    store.delete_llama_nodes(ref_doc_ids=["d1"])
    assert store.graph.count_nodes() == 0


# The schema


def test_the_schema_is_neo4js():
    store = _haunting()
    # The schema read when the store was made, before the upserts, is kept until a refresh
    assert store.get_schema()["node_props"] == {}
    schema = store.get_schema(refresh=True)
    assert schema["node_props"] == {
        "Chunk": [
            {"property": "n", "type": "INTEGER"},
            {"property": "name", "type": "STRING"},
            {"property": "text", "type": "STRING"},
        ],
        "GHOST": [
            {"property": "name", "type": "STRING"},
            {"property": "triplet_source_id", "type": "STRING"},
        ],
        "PERSON": [
            {"property": "name", "type": "STRING"},
            {"property": "triplet_source_id", "type": "STRING"},
        ],
    }
    assert schema["rel_props"] == {"HAUNTS": [{"property": "triplet_source_id", "type": "STRING"}]}
    assert sorted(schema["relationships"], key=lambda r: (r["type"], r["end"])) == [
        {"start": "GHOST", "type": "HAUNTS", "end": "PERSON"},
        {"start": "Chunk", "type": "MENTIONS", "end": "GHOST"},
        {"start": "Chunk", "type": "MENTIONS", "end": "PERSON"},
    ]
    assert schema["metadata"] == {"constraint": [], "index": []}


def test_the_schema_text_is_neo4js():
    store = EdgeCaseGraphStore(_carol())
    assert store.get_schema_str().splitlines() == [
        "Node properties:",
        "PERSON {age: INTEGER, name: STRING}",
        "PLACE {name: STRING}",
        "Relationship properties:",
        "WORKS_FOR {wage: INTEGER}",
        "The relationships:",
        "(:PERSON)-[:LIVES_IN]->(:PLACE)",
        "(:PERSON)-[:SON_OF]->(:PERSON)",
        "(:PERSON)-[:WORKS_FOR]->(:PERSON)",
    ]
    assert store.get_schema_str(exclude_types=["PLACE", "SON_OF"]).splitlines() == [
        "Node properties:",
        "PERSON {age: INTEGER, name: STRING}",
        "Relationship properties:",
        "WORKS_FOR {wage: INTEGER}",
        "The relationships:",
        "(:PERSON)-[:WORKS_FOR]->(:PERSON)",
    ]
    assert store.get_schema_str(include_types=["PLACE"]) == (
        "Node properties:\nPLACE {name: STRING}\nRelationship properties:\n\nThe relationships:\n"
    )


def test_the_schema_an_ontology_declares():
    store = EdgeCaseGraphStore(_carol(), ontology=_ONTOLOGY)
    assert isinstance(store.ontology, ec.Graph)
    schema = store.get_schema()
    # The declared properties, without the wage and the name that it doesn't declare
    assert schema["node_props"] == {
        "PERSON": [{"property": "age", "type": "INTEGER"}],
        "PLACE": [{"property": "population", "type": "INTEGER"}],
    }
    assert schema["rel_props"] == {}
    assert schema["relationships"] == [
        {"start": "PERSON", "type": "WORKS_FOR", "end": "PERSON"},
        {"start": "PERSON", "type": "LIVES_IN", "end": "PLACE"},
    ]
    assert store.get_schema_str().splitlines() == [
        "Node properties:",
        "PERSON {age: INTEGER}",
        "PLACE {population: INTEGER}",
        "Relationship properties:",
        "",
        "The relationships:",
        "(:PERSON)-[:WORKS_FOR]->(:PERSON)",
        "(:PERSON)-[:LIVES_IN]->(:PLACE)",
        "The concepts:",
        "PERSON: A character of the story",
        "PLACE: Where someone lives",
        "The ontology, in sentences:",
        "PERSON has age Integer.",
        "Each PERSON has at most one age Integer.",
        "PERSON works for employer PERSON.",
        "PERSON lives in PLACE.",
        "Each PERSON lives in at most one PLACE.",
        "PLACE has population Integer.",
        "Each PLACE has at most one population Integer.",
    ]


def test_the_concepts_and_sentences_are_filtered_by_their_concept():
    store = EdgeCaseGraphStore(_carol(), ontology=_ONTOLOGY)
    lines = store.get_schema_str(exclude_types=["PERSON"]).splitlines()
    assert lines == [
        "Node properties:",
        "PLACE {population: INTEGER}",
        "Relationship properties:",
        "",
        "The relationships:",
        "",
        "The concepts:",
        "PLACE: Where someone lives",
        "The ontology, in sentences:",
        "PLACE has population Integer.",
        "Each PLACE has at most one population Integer.",
    ]
    assert store.get_schema_str(include_types=["PERSON", "LIVES_IN", "PLACE"]).count("\n") == (
        store.get_schema_str().count("\n") - 1
    )
    # Without a concept to show, the sections are left out
    text = store.get_schema_str(include_types=["WORKS_FOR"])
    assert "The concepts:" not in text and "The ontology, in sentences:" not in text


def test_the_declared_schema_stays_on_refresh():
    store = EdgeCaseGraphStore(_carol(), ontology=_ONTOLOGY)
    declared = store.get_schema()
    store.graph.add_nodes([("Fezziwig", {"type": "MERCHANT", "trade": "wool"})])
    assert store.get_schema(refresh=True) == declared
    assert "MERCHANT" not in store.get_schema_str(refresh=True)
    # The ontology's graph and a dict of it are the same ontology
    ontology = ec.from_ossie(_ONTOLOGY)
    assert EdgeCaseGraphStore(_carol(), ontology=ontology).ontology is ontology
    text = EdgeCaseGraphStore(_carol(), ontology=ec.read_ossie(_ONTOLOGY)).get_schema_str()
    assert text == EdgeCaseGraphStore(_carol(), ontology=_ONTOLOGY).get_schema_str()


def test_the_ontology_is_checked():
    with pytest.raises(TypeError, match="ontology= must be an ontology"):
        EdgeCaseGraphStore(_carol(), ontology=1)
    with pytest.raises(ec.OssieError, match="needs verbalizes"):
        EdgeCaseGraphStore(_carol(), ontology=_ONTOLOGY.replace("verbalizes", "verbalize"))
    with pytest.raises(ValueError, match="no concepts"):
        EdgeCaseGraphStore(_carol(), ontology=_carol())


def test_the_schema_is_read_again_on_refresh():
    store = EdgeCaseGraphStore(_carol())
    store.graph.add_nodes([("Fezziwig", {"type": "MERCHANT"})])
    assert "MERCHANT" not in store.get_schema()["node_props"]
    assert "MERCHANT" in store.get_schema(refresh=True)["node_props"]
    store.graph.add_nodes([("Belle", {"type": "FIANCEE"})])
    assert "FIANCEE {name: STRING}" in store.get_schema_str(refresh=True)


def test_the_async_methods_answer_as_the_others_do():
    store = EdgeCaseGraphStore(_carol())

    async def run():
        return (
            await store.aget(ids=["Scrooge"]),
            await store.aget_triplets(entity_names=["Scrooge"]),
            await store.aget_rel_map(store.get(ids=["Scrooge"]), depth=1),
            await store.astructured_query("MATCH (n:PLACE) RETURN n.name AS place"),
            await store.aget_schema_str(),
        )

    nodes, triplets, rel_map, rows, schema = asyncio.run(run())
    assert [n.id for n in nodes] == ["Scrooge"]
    assert _text(triplets) == _text(store.get_triplets(entity_names=["Scrooge"]))
    assert _text(rel_map) == _text(store.get_rel_map(store.get(ids=["Scrooge"]), depth=1))
    assert rows == [{"place": "London"}]
    # Text, as get_schema_str() writes it, not the dict
    assert schema == store.get_schema_str()


# With LlamaIndex


def _index(use_async):
    llm = ScriptedLLM(
        replies={
            "Marley haunts Scrooge": "(Marley, haunts, Scrooge)",
            "Fred visits Scrooge": "(Fred, visits, Scrooge)\n(Scrooge, lives in, London)",
        }
    )
    chunks = [
        TextNode(
            text="Marley haunts Scrooge.",
            id_="c1",
            relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="d1")},
        ),
        TextNode(
            text="Fred visits Scrooge in London.",
            id_="c2",
            relationships={NodeRelationship.SOURCE: RelatedNodeInfo(node_id="d1")},
        ),
    ]
    store = EdgeCaseGraphStore()
    index = PropertyGraphIndex(
        nodes=chunks,
        llm=llm,
        kg_extractors=[SimpleLLMPathExtractor(llm=llm), ImplicitPathExtractor()],
        property_graph_store=store,
        embed_model=NameEmbedding(),
        use_async=use_async,
    )
    return index, store, llm


@pytest.mark.parametrize("use_async", [False, True])
def test_an_index_extracts_into_the_store(use_async):
    index, store, _ = _index(use_async)
    assert index.property_graph_store is store
    assert _text(store.get_triplets(relation_names=["Haunts", "Visits", "Lives in"])) == [
        "Marley -> Haunts -> Scrooge",
        "Fred -> Visits -> Scrooge",
        "Scrooge -> Lives in -> London",
    ]
    # The chunks mention their entities, and come from the document
    assert sorted(_text(store.get_triplets(relation_names=["MENTIONS"]))) == [
        "c1 -> MENTIONS -> Marley",
        "c1 -> MENTIONS -> Scrooge",
        "c2 -> MENTIONS -> Fred",
        "c2 -> MENTIONS -> London",
        "c2 -> MENTIONS -> Scrooge",
    ]
    assert _text(store.get_triplets(relation_names=["SOURCE"])) == [
        "c1 -> SOURCE -> d1",
        "c2 -> SOURCE -> d1",
    ]
    # The entities and chunks have embeddings
    (scrooge,) = store.get(ids=["Scrooge"])
    assert scrooge.embedding == [1.0, 0.0, 0.0, 0.0, 0.25]
    (c2,) = store.get(ids=["c2"])
    assert isinstance(c2, ChunkNode) and c2.embedding == [1.0, 0.0, 1.0, 1.0, 0.25]
    # The schema was read after the insert
    assert "Visits" in {r["type"] for r in store.get_schema()["relationships"]}


def test_an_index_does_not_add_what_it_has():
    index, store, llm = _index(False)
    nodes, edges = store.graph.count_nodes(), store.graph.count_edges()
    prompts = len(llm.prompts)
    index.insert_nodes([TextNode(text="Marley haunts Scrooge.", id_="c1")])
    # The chunk is extracted again, but nothing new is stored
    assert len(llm.prompts) == prompts + 1
    assert (store.graph.count_nodes(), store.graph.count_edges()) == (nodes, edges)


def test_the_index_retrieves_from_the_store():
    index, store, llm = _index(False)
    llm.replies["KEYWORDS"] = "Marley"
    retriever = index.as_retriever(include_text=False)
    found = retriever.retrieve("Who haunts?")
    texts = {n.text for n in found}
    # The synonyms find Marley; the embedding of the question, which names no one, finds the
    # entities equally, and the triplets near them
    assert "Marley -> Haunts -> Scrooge" in texts
    assert {"Fred -> Visits -> Scrooge", "Scrooge -> Lives in -> London"} <= texts


def test_the_sub_retrievers_run_on_the_store():
    index, store, llm = _index(False)
    llm.replies["KEYWORDS"] = "Fred"
    found = LLMSynonymRetriever(store, llm=llm, include_text=False).retrieve("Fred?")
    assert [n.text for n in found] == ["Fred -> Visits -> Scrooge"]

    vector = VectorContextRetriever(
        store, embed_model=NameEmbedding(), include_text=False, similarity_top_k=1
    )
    found = vector.retrieve("Tell me about London")
    assert [n.text for n in found] == ["Scrooge -> Lives in -> London"]
    # An entity's embedding is of its name
    assert found[0].score == pytest.approx(1.0)

    # With the source text, the chunk the triplet came from
    vector = VectorContextRetriever(store, embed_model=NameEmbedding(), similarity_top_k=1)
    (found,) = vector.retrieve("Tell me about London")
    assert "Scrooge -> Lives in -> London" in found.text
    assert "Fred visits Scrooge in London." in found.text

    llm.replies["The question is:\nWho visits Scrooge?"] = (
        "MATCH (f)-[:Visits]->({name: 'Scrooge'}) RETURN f.name AS visitor"
    )
    (found,) = TextToCypherRetriever(store, llm=llm).retrieve("Who visits Scrooge?")
    assert "[{'visitor': 'Fred'}]" in found.text
    # The prompt had the schema
    assert "(:entity)-[:Visits]->(:entity)" in llm.prompts[-1]


def test_an_index_reads_an_existing_store():
    store = EdgeCaseGraphStore(_carol())
    # The synonyms are capitalized, as LlamaIndex extracts names: "Tiny Tim" would be "Tiny tim"
    llm = ScriptedLLM(replies={"KEYWORDS": "Scrooge"})
    index = PropertyGraphIndex.from_existing(store, llm=llm, embed_model=NameEmbedding())
    assert store.graph.count_nodes() == 5
    retriever = index.as_retriever(
        sub_retrievers=[LLMSynonymRetriever(store, llm=llm, include_text=False)]
    )
    found = retriever.retrieve("Who works for Scrooge?")
    assert [n.text for n in found] == [
        "Bob Cratchit -> WORKS_FOR -> Scrooge",
        "Scrooge -> LIVES_IN -> London",
    ]
    # An index deletes a node from the store by its id
    index.delete_nodes(["Fog"])
    assert not store.graph.has_node("Fog")


def test_a_retriever_finds_nothing_in_an_empty_store():
    store = EdgeCaseGraphStore()
    vector = VectorContextRetriever(store, embed_model=NameEmbedding(), include_text=False)
    assert vector.retrieve(QueryBundle("Scrooge", embedding=[1.0, 0.0, 0.0, 0.0, 0.25])) == []
