"""A LlamaIndex property graph store over an EdgeCase graph.

`EdgeCaseGraphStore` is a `PropertyGraphStore` of LlamaIndex's, as its `Neo4jPropertyGraphStore`
is, that keeps the graph in memory as an EdgeCase graph: it stores the entities and relations
that a `PropertyGraphIndex` extracts from text, with the text chunks they came from, finds
entities by their embeddings with `vector_search()`, and answers Cypher queries with `match()`.
So the index's retrievers, from following an entity's relations to having a language model write
a Cypher query, run on an EdgeCase graph without a database. This module needs
`llama-index-core` (`pip install edgecase[llamaindex]`).

```python
import edgecase as ec
from edgecase.integrations.llamaindex import EdgeCaseGraphStore

store = EdgeCaseGraphStore(ec.from_triples([("Bob Cratchit", "WORKS_FOR", "Scrooge")]))
[f"{s.id} -> {r.label} -> {t.id}" for s, r, t in store.get_triplets(entity_names=["Scrooge"])]

# With a language model `llm` and an embedding model `embed_model`, an index extracts a
# knowledge graph from documents into the store, and retrieves from it:
# index = PropertyGraphIndex.from_documents(
#     documents, llm=llm, embed_model=embed_model, property_graph_store=store
# )
# index.as_retriever().retrieve("Who works for Scrooge?")
```
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

from edgecase import vectors as _vectors
from edgecase._extras import needs_extra
from edgecase.cypher import labels_of
from edgecase.graph import Graph, _cypher_name
from edgecase.integrations._common import _declared_schema, _ontology_graph, _sanitized
from edgecase.io import _merge_types, _upsert_knowledge
from edgecase.steps import KIND_REMOVE, StepDelta

with needs_extra("edgecase.integrations.llamaindex", "llamaindex"):
    from llama_index.core.graph_stores.types import (
        TRIPLET_SOURCE_KEY,
        ChunkNode,
        EntityNode,
        LabelledNode,
        PropertyGraphStore,
        Relation,
        Triplet,
    )
    from llama_index.core.vector_stores.types import VectorStoreQuery
    from llama_index.core.vector_stores.utils import build_metadata_filter_fn

__all__ = ["EdgeCaseGraphStore"]

# The type of a text chunk's node, and of the edges from a chunk to the entities in it, as
# `Neo4jPropertyGraphStore` names them
_CHUNK = "Chunk"
_MENTIONS = "MENTIONS"

# The attribute that holds a node's embedding
_EMBEDDING = "embedding"


class EdgeCaseGraphStore(PropertyGraphStore):
    """
    A LlamaIndex property graph store over an EdgeCase graph.

    LlamaIndex's `PropertyGraphIndex` works with any `PropertyGraphStore`: an object that
    upserts and deletes the entities, relations and text chunks of a knowledge graph, gets them
    back by their ids, names and properties, follows the relations out from entities, and, if it
    can, finds entities by embedding and runs Cypher queries. `EdgeCaseGraphStore` is one over an
    EdgeCase graph in memory, which stands in for `Neo4jPropertyGraphStore` without a database:

    - `upsert_nodes()` and `upsert_relations()` add what the index's extractors find in text:
      each entity a node labeled with its name, with its label (`PERSON`, say) in the `type`
      attribute; each text chunk a node labeled with its id, of type `Chunk`, with its text in
      `text` and a `MENTIONS` edge to each entity found in it; and each relation an edge, with
      its label in `rel`. An embedding is a `Vector` in the `embedding` attribute.
    - `get()`, `get_triplets()` and `get_rel_map()` read them back, as the index's retrievers
      ask for them: nodes by id and property, relations as `(source, relation, target)`
      triplets, and the triplets near some entities.
    - `vector_query()` finds the entities nearest a query's embedding with
      `Graph.vector_search()`, for `VectorContextRetriever`.
    - `structured_query()` runs a Cypher query with `Graph.match()`, for
      `TextToCypherRetriever`, and `get_schema_str()` describes the graph for its prompt, as
      `Neo4jPropertyGraphStore` does.

    The graph is the `graph` attribute (and `client`, as LlamaIndex names it), and stays an
    EdgeCase graph to work with: anything done to it shows up in what the store reads, and in
    the schema once `get_schema(refresh=True)` reads it again. Any graph works, not only one the
    store filled: a node is an entity unless its type is `Chunk`, and an edge's relation is its
    `rel` attribute. Each upsert and delete is a step in the graph's step log. Queries only
    read the graph, since `match()` reads Cypher's read clauses only, so a query that a
    language model writes can't change it.

    Parameters
    ----------
    graph
        The graph to wrap. Default is `None`, which starts a new directed graph, for an index
        to fill.
    sanitize_query_output
        If `True` (the default), `structured_query()` leaves lists of 128 items or more out of
        its results, such as embeddings, which take up a prompt to no use, as
        `Neo4jPropertyGraphStore` does.
    refresh_schema
        If `True`, read the schema now. Default is `True`.
    ontology
        An Apache Ossie ontology, whose declared schema to give instead of the one the graph
        has (see the Notes): a dict, YAML or JSON text, or the path to a file, as `from_ossie()`
        reads, or the graph `from_ossie()` makes of one. Default is `None`, for the graph's own
        schema.

    Attributes
    ----------
    graph
        The EdgeCase graph.
    ontology
        The graph of the ontology's concepts, as `from_ossie()` makes it, or `None`.
    structured_schema
        The schema as a dict, which `get_schema()` gives.

    Raises
    ------
    TypeError
        If `graph=` isn't a `Graph` or `None`, or `ontology=` is neither a document nor a graph.
    OssieError
        If `ontology=` is a document that isn't a valid ontology.
    ValueError
        If `ontology=` is YAML or JSON that can't be parsed, or a graph with no nodes labeled
        `Concept`.

    See Also
    --------
    Graph.vector_search : Find the nodes whose vectors are nearest a query.
    Graph.match : Find the matches of a Cypher `MATCH` pattern, as a table.
    Graph.schema_text : Write the graph's schema as text for a text-to-Cypher prompt.
    from_ossie : Read an ontology into a graph of its concepts, checking it first.

    Notes
    -----
    A node is read back as LlamaIndex's `ChunkNode` if `Chunk` is among its types, with its
    label as its id, and as an `EntityNode` otherwise, with its label as its name (or its `name`
    attribute, for a name with a `"` in it, which an entity's id leaves out) and its first type
    as its label (`"entity"` if it has none). The other attributes are its properties. A
    relation's label is the edge's `rel` attribute (`""` if it has none), and its properties
    are the edge's other attributes, with its weight as `weight`.

    The store matches nodes as `Neo4jPropertyGraphStore` does: `properties=` matches the nodes
    that have all the properties given, and an entity's label adds to the types it already has
    when it's upserted again, as a Neo4j label does. An upserted node or relation that's
    already in the graph (by id, or by its ends and label) takes the new values of its
    properties and keeps the others. `MENTIONS` edges are left out of the triplets unless
    `relation_names=` names them, and `get_rel_map()` doesn't follow them, so text chunks don't
    come up as entities' neighbors. Unlike Neo4j's store, an entity whose chunk isn't in the
    graph has no `MENTIONS` edge, rather than a new, empty chunk.

    With `ontology=`, the schema is the one the ontology declares, as
    `Graph.schema_text(ontology=)` describes it: the labels, relationship types and properties
    of a graph of the ontology's objects, as `materialize()` builds one, whether or not the
    graph has any of them yet. `get_schema_str()` adds the ontology's concepts and its
    sentences, so a language model sees what the data means, and what it may hold beyond what
    it does. A pattern that leads to `Any`, which has no label, is left out.

    `persist()` does nothing, as with `Neo4jPropertyGraphStore`, since `StorageContext` would
    write the graph where it reads LlamaIndex's own store. Save the graph with
    `Graph.to_parquet()`, say, and read it back into a new store for
    `PropertyGraphIndex.from_existing()`.

    Examples
    --------
    A few people from *A Christmas Carol*, with their labels in `type` and the relations in
    `rel`. A retriever reads the relations near an entity as triplets, written out as text:

    ```{python}
    import edgecase as ec
    from edgecase.integrations.llamaindex import EdgeCaseGraphStore

    carol = ec.Graph(directed=True).add_nodes(
        [
            ("Scrooge", {"type": "PERSON"}),
            ("Bob Cratchit", {"type": "PERSON"}),
            ("Tiny Tim", {"type": "PERSON"}),
            ("London", {"type": "PLACE"}),
        ]
    )
    carol.add_edges(
        [
            ("Bob Cratchit", "Scrooge", {"rel": "WORKS_FOR", "wage": 15}),
            ("Tiny Tim", "Bob Cratchit", {"rel": "SON_OF"}),
            ("Scrooge", "London", {"rel": "LIVES_IN"}),
        ]
    )
    store = EdgeCaseGraphStore(carol)
    scrooge = store.get(ids=["Scrooge"])
    [f"{s.id} -> {r.label} -> {t.id}" for s, r, t in store.get_rel_map(scrooge, depth=2)]
    ```

    The schema is what a language model is shown to write a Cypher query from, and
    `structured_query()` runs the query:

    ```{python}
    print(store.get_schema_str())
    ```

    ```{python}
    store.structured_query(
        "MATCH (p:PERSON)-[w:WORKS_FOR]->(boss) RETURN p.name AS clerk, w.wage AS wage"
    )
    ```

    ### The schema an ontology declares

    An ontology of the story's people says what the graph means. The schema is the one it
    declares, with the names of people, and without the wages and sons that it doesn't
    declare, and its concepts and sentences follow:

    ```{python}
    carol_ontology = '''
    version: 0.3.0.dev0
    name: carol
    concepts:
      - name: PERSON
        type: EntityType
        description: A character of the story
        relationships:
          - {name: name, roles: [{concept: String}], multiplicity: ManyToOne,
             verbalizes: ["{PERSON} has name- {String}"]}
          - {name: WORKS_FOR, roles: [{concept: PERSON, name: employer}],
             verbalizes: ["{PERSON} works for {PERSON:employer}"]}
          - {name: LIVES_IN, roles: [{concept: PLACE}], multiplicity: ManyToOne,
             verbalizes: ["{PERSON} lives in {PLACE}"]}
      - {name: PLACE, type: EntityType}
    '''
    print(EdgeCaseGraphStore(carol, ontology=carol_ontology).get_schema_str())
    ```

    ### Finding entities by embedding

    Made-up embeddings, with three values: how much each entity is about money, about family
    and about places. `vector_query()` finds the entities nearest a query's embedding, and
    `VectorContextRetriever` does that and then follows their relations. The query's embedding
    is given here, so `MockEmbedding` stands in for the model that would embed the question:

    ```{python}
    from llama_index.core import QueryBundle
    from llama_index.core.embeddings import MockEmbedding
    from llama_index.core.indices.property_graph import VectorContextRetriever
    from llama_index.core.vector_stores.types import VectorStoreQuery

    carol.set_node_vectors(
        "embedding",
        [[0.9, 0.1, 0.1], [0.5, 0.8, 0.0], [0.1, 1.0, 0.0], [0.1, 0.0, 1.0]],
    )
    about_money = [1.0, 0.2, 0.0]
    nodes, scores = store.vector_query(
        VectorStoreQuery(query_embedding=about_money, similarity_top_k=2)
    )
    [(node.id, round(score, 3)) for node, score in zip(nodes, scores)]
    ```

    ```{python}
    retriever = VectorContextRetriever(
        store, embed_model=MockEmbedding(embed_dim=3), include_text=False, similarity_top_k=1
    )
    found = retriever.retrieve(QueryBundle("Who is the miser?", embedding=about_money))
    [(n.text, round(n.score, 3)) for n in found]
    ```

    ### Answering with Cypher

    `TextToCypherRetriever` asks a language model for a Cypher query that answers a question,
    with the schema in its prompt, and runs it. Here a small `CustomLLM` stands in for the
    model, with the reply a model might give, so that the retriever runs as it would with a
    real one:

    ```{python}
    from llama_index.core.indices.property_graph import TextToCypherRetriever
    from llama_index.core.llms import CompletionResponse, CustomLLM, LLMMetadata


    class ScriptedLLM(CustomLLM):
        replies: list[str]

        @property
        def metadata(self):
            return LLMMetadata()

        def complete(self, prompt, formatted=False, **kwargs):
            return CompletionResponse(text=self.replies.pop(0))

        def stream_complete(self, prompt, formatted=False, **kwargs):
            yield self.complete(prompt)


    llm = ScriptedLLM(replies=["MATCH (p)-[:WORKS_FOR]->({name: 'Scrooge'}) RETURN p.name"])
    found = TextToCypherRetriever(store, llm=llm).retrieve("Who works for Scrooge?")
    print(found[0].text)
    ```

    ### Building the graph from text

    `PropertyGraphIndex` splits documents into text chunks and has its extractors find the
    entities and relations in each, which it upserts with their chunk's id in
    `triplet_source_id`. Here is what it upserts for one chunk, written by hand:

    ```{python}
    from llama_index.core.graph_stores.types import ChunkNode, EntityNode, Relation

    source = {"triplet_source_id": "c1"}
    store = EdgeCaseGraphStore()
    store.upsert_nodes([ChunkNode(text="Marley's ghost haunts Scrooge.", id_="c1")])
    store.upsert_nodes(
        [
            EntityNode(name="Marley", label="GHOST", properties=source),
            EntityNode(name="Scrooge", label="PERSON", properties=source),
        ]
    )
    store.upsert_relations(
        [Relation(label="HAUNTS", source_id="Marley", target_id="Scrooge", properties=source)]
    )
    store.graph.get_edge_df(labels=True)
    ```

    The chunk mentions both entities, and the relation is an edge between them, in an EdgeCase
    graph all along:

    ```{python}
    store.graph.get_node_df()
    ```
    """

    supports_structured_queries: bool = True
    supports_vector_queries: bool = True

    def __init__(
        self,
        graph: Optional[Graph] = None,
        *,
        sanitize_query_output: bool = True,
        refresh_schema: bool = True,
        ontology: Any = None,
    ) -> None:
        if graph is None:
            graph = Graph(directed=True)
        elif not isinstance(graph, Graph):
            raise TypeError(f"graph= must be a Graph or None; got {type(graph).__name__}")
        self.graph = graph
        self.sanitize_query_output = bool(sanitize_query_output)
        self.ontology = None if ontology is None else _ontology_graph(ontology)
        self.structured_schema: dict[str, Any] = {}
        # The concepts and sentences of the ontology, each with its concept, for the text
        self._described: list[tuple[str, str]] = []
        self._sentences: list[tuple[str, str]] = []
        if refresh_schema:
            self.refresh_schema()

    @property
    def client(self) -> Graph:
        """The EdgeCase graph, as LlamaIndex names a graph store's database."""
        return self.graph

    def get(
        self,
        properties: Optional[dict] = None,
        ids: Optional[list[str]] = None,
    ) -> list[LabelledNode]:
        """
        Get the nodes with some ids or properties.

        Parameters
        ----------
        properties
            Only get the nodes with all of these properties, by name. Default is `None`.
        ids
            Only get the nodes with these ids (their labels in the graph). Default is `None`.

        Returns
        -------
        list[LabelledNode]
            The nodes, as `EntityNode`s and `ChunkNode`s (see the Notes of `EdgeCaseGraphStore`),
            in the order of `ids=`, or else of their IDs in the graph. With neither filter,
            every node.
        """
        reader = _Reader(self.graph)
        if ids:
            node_ids = list(dict.fromkeys(self._ids(ids)))
        else:
            node_ids = sorted(self.graph.get_node_ids(limit=None))
        found = [reader.node(node_id) for node_id in node_ids]
        if properties:
            found = [node for node in found if _has(node.properties, properties)]
        return found

    def get_triplets(
        self,
        entity_names: Optional[list[str]] = None,
        relation_names: Optional[list[str]] = None,
        properties: Optional[dict] = None,
        ids: Optional[list[str]] = None,
    ) -> list[Triplet]:
        """
        Get the relations that match some names, types, properties or ids, as triplets.

        Every filter given must match, and with none, every relation is a triplet.

        Parameters
        ----------
        entity_names
            Only get the relations with an end of one of these names. Default is `None`.
        relation_names
            Only get the relations with one of these labels (`rel` attributes). Default is
            `None`, for every label but `MENTIONS`.
        properties
            Only get the relations whose source, target or self has all of these properties.
            Default is `None`.
        ids
            Only get the relations with an end of one of these ids. Default is `None`.

        Returns
        -------
        list[Triplet]
            The `(source, relation, target)` triplets, in the order of the edges' IDs.
        """
        graph = self.graph
        named = self._named(entity_names) if entity_names else None
        with_ids = set(self._ids(ids)) if ids else None
        ends = with_ids if with_ids is not None else named
        if ends is not None:
            edge_ids = sorted(
                {edge_id for n in ends for edge_id, _ in graph._graph._incident_edges(n, "both")}
            )
        else:
            edge_ids = sorted(graph.get_edge_ids(limit=None))
        relations = set(relation_names) if relation_names else None
        reader = _Reader(graph)
        found = []
        for edge_id in edge_ids:
            source, target, rel = reader.ends(edge_id)
            if rel not in relations if relations is not None else rel == _MENTIONS:
                continue
            if named is not None and source not in named and target not in named:
                continue
            if with_ids is not None and source not in with_ids and target not in with_ids:
                continue
            triplet = reader.triplet(edge_id)
            if properties and not any(_has(part.properties, properties) for part in triplet):
                continue
            found.append(triplet)
        return found

    def get_rel_map(
        self,
        graph_nodes: list[LabelledNode],
        depth: int = 2,
        limit: int = 30,
        ignore_rels: Optional[list[str]] = None,
    ) -> list[Triplet]:
        """
        Get the relations within some steps of some nodes, as triplets.

        From each node in turn, the relations are followed out both ways, a step at a time, and
        each one reached is a triplet. `MENTIONS` edges, from a text chunk to its entities,
        aren't followed, and neither are the edges of `ignore_rels=`.

        Parameters
        ----------
        graph_nodes
            The nodes to start from (those not in the graph are skipped).
        depth
            How many steps to follow out from each node. Default is `2`.
        limit
            The most triplets to return. Default is `30`.
        ignore_rels
            The relation labels not to follow. Default is `None`.

        Returns
        -------
        list[Triplet]
            The `(source, relation, target)` triplets, each once: those of the first node
            first, the nearest first, and then in the order of the edges' IDs.
        """
        graph = self.graph
        skipped = {_MENTIONS, *(ignore_rels or [])}
        reader = _Reader(graph)
        found: list[Triplet] = []
        seen: set[int] = set()
        starts = self._ids([node.id for node in graph_nodes])
        for start in dict.fromkeys(starts):
            visited = {start}
            frontier = [start]
            for _ in range(depth):
                reached = []
                for node_id in frontier:
                    for edge_id, other in sorted(graph._graph._incident_edges(node_id, "both")):
                        if reader.ends(edge_id)[2] in skipped:
                            continue
                        if edge_id not in seen:
                            if limit is not None and len(found) >= limit:
                                return found
                            seen.add(edge_id)
                            found.append(reader.triplet(edge_id))
                        if other not in visited:
                            visited.add(other)
                            reached.append(other)
                frontier = reached
        return found

    def upsert_nodes(self, nodes: Sequence[LabelledNode]) -> None:
        """
        Add entities and text chunks to the graph, or update them.

        Each `EntityNode` is a node labeled with its id (its name), with its label in the `type`
        attribute, and each `ChunkNode` a node labeled with its id, of type `Chunk`, with its
        text in `text`. Their properties are attributes, and an embedding is a `Vector` in
        `embedding`. An entity whose `triplet_source_id` property is the id of a node in the
        graph (the chunk it was found in) gets a `MENTIONS` edge from it. A node already in the
        graph takes the new values of its properties, and an entity adds its label to its
        types. The nodes are added in one step of the graph's step log.

        Parameters
        ----------
        nodes
            The `EntityNode`s and `ChunkNode`s.

        Raises
        ------
        TypeError
            If a node isn't an `EntityNode` or a `ChunkNode`.
        ValueError
            If a node has a property named `label`, which an EdgeCase node can't have.
        """
        entries = [_entry(node) for node in nodes]
        if not entries:
            return
        labels = {label for label, _ in entries}
        has_label = self.graph._graph.has_node_label
        mentions = []
        for node in nodes:
            source = node.properties.get(TRIPLET_SOURCE_KEY)
            if (
                isinstance(node, EntityNode)
                and isinstance(source, str)
                and source != node.id
                and (source in labels or has_label(source))
            ):
                mentions.append((source, node.id, None, {"rel": _MENTIONS}))
        _upsert_knowledge(
            self.graph,
            entries,
            mentions,
            None,
            {"type": _merge_types},
            "store.upsert_nodes(<list>)",
        )

    def upsert_relations(self, relations: list[Relation]) -> None:
        """
        Add relations to the graph, or update them.

        Each `Relation` is an edge from its source to its target, with its label in the `rel`
        attribute and its properties as attributes (a `weight` property is the edge's weight).
        An end that isn't in the graph is added, without a type. A relation already in the
        graph, with the same ends and label, takes the new values of its properties. The
        relations are added in one step of the graph's step log.

        Parameters
        ----------
        relations
            The `Relation`s.

        Raises
        ------
        ValueError
            If a relation has a property named `source` or `target`, which an EdgeCase edge
            can't have, or a `weight` that isn't a number.
        """
        edges = [
            (relation.source_id, relation.target_id, None, {**relation.properties})
            for relation in relations
        ]
        for edge, relation in zip(edges, relations):
            edge[3]["rel"] = relation.label
        if edges:
            _upsert_knowledge(self.graph, [], edges, None, {}, "store.upsert_relations(<list>)")

    def delete(
        self,
        entity_names: Optional[list[str]] = None,
        relation_names: Optional[list[str]] = None,
        properties: Optional[dict] = None,
        ids: Optional[list[str]] = None,
    ) -> None:
        """
        Delete the nodes and relations that match some names, types, properties or ids.

        Each filter deletes what it matches, as `Neo4jPropertyGraphStore.delete()` does: the
        nodes of `entity_names=`, `ids=` and `properties=`, with their edges, and the edges of
        `relation_names=`. Everything is deleted in one step of the graph's step log.

        Parameters
        ----------
        entity_names
            Delete the nodes of these names (labels or `name` attributes). Default is `None`.
        relation_names
            Delete the relations with these labels (`rel` attributes). Default is `None`.
        properties
            Delete the nodes with all of these properties. Default is `None`.
        ids
            Delete the nodes with these ids (their labels in the graph). Default is `None`.
        """
        graph = self.graph
        doomed: set[int] = set()
        if entity_names:
            doomed |= self._named(entity_names)
        if ids:
            doomed |= set(self._ids(ids))
        if properties:
            doomed |= {
                node_id for node_id, node in self._nodes() if _has(node.properties, properties)
            }
        cut = []
        if relation_names:
            reader = _Reader(graph)
            wanted = set(relation_names)
            for edge_id in sorted(graph.get_edge_ids(limit=None)):
                source, target, rel = reader.ends(edge_id)
                if rel in wanted and source not in doomed and target not in doomed:
                    cut.append(edge_id)
        if not doomed and not cut:
            return
        edges_removed = [graph._edge_ends(edge_id) for edge_id in cut]
        nodes = sorted(doomed)
        labels = [graph._node_label(node_id) for node_id in nodes]
        with graph._no_recording():
            for edge_id in cut:
                graph.delete_edge_by_id(edge_id)
            for node_id in nodes:
                graph.delete_node(node_id)
        if graph._recording_depth == 0:
            code = "; ".join(
                [f"G.delete_edge_by_id({edge_id})" for edge_id in cut]
                + [f"G.delete_node({label!r})" for label in labels]
            )
            graph._record_step(
                KIND_REMOVE,
                "store.delete",
                code,
                delta=StepDelta(nodes_removed=labels, edges_removed=edges_removed),
            )

    def structured_query(self, query: str, param_map: Optional[dict[str, Any]] = None) -> Any:
        """
        Run a Cypher query on the graph.

        The query runs in `Graph.match()`, which reads the graph without changing it and
        without a step in its step log. Each row is a dict from the name of each column to its
        value, as the Neo4j driver gives them: a node is the dict of its properties (with its
        label as `name`), a relationship the tuple `(start, type, end)`, a path a list, and a
        `Vector` a list of its floats.

        Parameters
        ----------
        query
            The Cypher query, which can be anything `Graph.match()` reads.
        param_map
            Values for the query's parameters (`$name`), by name. Default is `None`.

        Returns
        -------
        list[dict[str, Any]]
            The rows. With `sanitize_query_output=True`, lists of 128 items or more are left
            out.

        Raises
        ------
        CypherSyntaxError
            If the query isn't Cypher that `Graph.match()` reads.
        ValueError
            If the query names no variables, so it has no columns.
        """
        records = self.graph._records(query, param_map, "name")
        if self.sanitize_query_output:
            records = [_sanitized(record) for record in records]
        return records

    def vector_query(
        self, query: VectorStoreQuery, **kwargs: Any
    ) -> tuple[list[LabelledNode], list[float]]:
        """
        Find the entities whose embeddings are nearest a query's.

        The entities with an embedding (a `Vector` in `embedding`) as long as the query's are
        ranked by cosine similarity with `Graph.vector_search()`. Text chunks aren't searched,
        as `Neo4jPropertyGraphStore` doesn't search them.

        Parameters
        ----------
        query
            The query, with its `query_embedding` and `similarity_top_k`, and optionally the
            `node_ids` to search among and the `filters` the entities' properties must match.
        **kwargs
            Not used.

        Returns
        -------
        tuple[list[LabelledNode], list[float]]
            The nearest entities, nearest first, and their scores.

        Raises
        ------
        ValueError
            If the query has no `query_embedding`.
        """
        if query.query_embedding is None:
            raise ValueError("vector_query() needs a query with a query_embedding")
        size = len(query.query_embedding)
        wanted = set(query.node_ids) if query.node_ids else None
        reader = _Reader(self.graph)
        candidates = {}
        for node_id, vector in self.graph.get_node_attrs(_EMBEDDING).items():
            if not isinstance(vector, _vectors.Vector) or len(vector) != size:
                continue
            node = reader.node(node_id)
            if isinstance(node, ChunkNode) or (wanted is not None and node.id not in wanted):
                continue
            candidates[node_id] = node
        keep = build_metadata_filter_fn(lambda i: candidates[i].properties, query.filters)
        searched = [node_id for node_id in candidates if keep(node_id)]
        if not searched:
            return [], []
        nearest = self.graph.vector_search(
            _vectors.as_vector(query.query_embedding),
            _EMBEDDING,
            k=query.similarity_top_k,
            nodes=searched,
        )
        return (
            [candidates[node_id] for node_id in nearest["id"]],
            [float(score) for score in nearest["score"]],
        )

    def refresh_schema(self) -> None:
        """
        Read the graph's schema again.

        The schema is read when the graph store is made, and again by `refresh_schema()` or
        `get_schema(refresh=True)`, as `PropertyGraphIndex` reads it after an insert, so that
        a change to the graph shows up in it.
        """
        if self.ontology is None:
            schema = self.graph.get_schema(sample=0, label_key="name")
        else:
            schema = _declared_schema(self.graph, self.ontology, 0, "name")
            self._described, self._sentences = schema["described"], schema["sentences"]
        self.structured_schema = {
            "node_props": _properties(schema["nodes"]),
            "rel_props": _properties(schema["relationships"]),
            "relationships": [
                {"start": p["source"], "type": p["rel"], "end": p["target"]}
                for p in schema["patterns"]
                if None not in (p["rel"], p["source"], p["target"])
            ],
            "metadata": {"constraint": [], "index": []},
        }

    def get_schema(self, refresh: bool = False) -> dict[str, Any]:
        """
        The graph's schema as a dict.

        The dict has Neo4j's keys, as `Neo4jPropertyGraphStore.get_schema()` gives it:
        `"node_props"` and `"rel_props"`, the properties of each label and relationship type
        as `{"property": ..., "type": ...}` dicts, `"relationships"`, each pair of labels a
        type connects as a `{"start": ..., "type": ..., "end": ...}` dict, and `"metadata"`,
        with no constraints or indexes, which an EdgeCase graph doesn't have. Nodes without
        labels and edges without a type are left out, as they are in Neo4j's schema.

        Parameters
        ----------
        refresh
            If `True`, read the schema again first (see `refresh_schema()`). Default is
            `False`.

        Returns
        -------
        dict[str, Any]
            The schema.
        """
        if refresh or not self.structured_schema:
            self.refresh_schema()
        return self.structured_schema

    def get_schema_str(
        self,
        refresh: bool = False,
        exclude_types: Optional[list[str]] = None,
        include_types: Optional[list[str]] = None,
    ) -> str:
        """
        The graph's schema as text, for a text-to-Cypher prompt.

        The text lists the properties of each label, then of each relationship type, then the
        pairs of labels that each relationship type connects, as
        `Neo4jPropertyGraphStore.get_schema_str()` writes them, with names that aren't plain
        identifiers in backticks, as Cypher needs them. With an ontology, two sections follow,
        as in `Graph.schema_text(ontology=)`: "The concepts:", with the supertypes and
        descriptions of its concepts, and "The ontology, in sentences:", with the sentences of
        `Graph.verbalize()`.

        Parameters
        ----------
        refresh
            If `True`, read the schema again first (see `refresh_schema()`). Default is
            `False`.
        exclude_types
            Labels and relationship types to leave out. Default is `None`.
        include_types
            The only labels and relationship types to write, if given (`exclude_types=` is then
            ignored). Default is `None`. Both apply to the concepts and sentences too, by the
            concept each is about.

        Returns
        -------
        str
            The schema.
        """
        schema = self.get_schema(refresh=refresh)

        def shown(name: str) -> bool:
            return name in include_types if include_types else name not in (exclude_types or [])

        def props(groups: dict) -> list[str]:
            lines = []
            for name, found in groups.items():
                if shown(name):
                    listed = ", ".join(f"{_cypher_name(p['property'])}: {p['type']}" for p in found)
                    lines.append(f"{_cypher_name(name)} {{{listed}}}")
            return lines

        rels = [
            f"(:{_cypher_name(r['start'])})-[:{_cypher_name(r['type'])}]->"
            f"(:{_cypher_name(r['end'])})"
            for r in schema["relationships"]
            if all(shown(r[key]) for key in ("start", "end", "type"))
        ]
        sections = [
            "Node properties:",
            "\n".join(props(schema["node_props"])),
            "Relationship properties:",
            "\n".join(props(schema["rel_props"])),
            "The relationships:",
            "\n".join(rels),
        ]
        if self.ontology is not None:
            for title, lines in (
                ("The concepts:", self._described),
                ("The ontology, in sentences:", self._sentences),
            ):
                kept = [line for concept, line in lines if shown(concept)]
                if kept:
                    sections += [title, "\n".join(kept)]
        return "\n".join(sections)

    async def aget_schema_str(
        self,
        refresh: bool = False,
        exclude_types: Optional[list[str]] = None,
        include_types: Optional[list[str]] = None,
    ) -> str:
        """The graph's schema as text, as `get_schema_str()` gives it (for async retrievers)."""
        return self.get_schema_str(refresh, exclude_types, include_types)

    def _ids(self, ids: Sequence[str]) -> list[int]:
        """The IDs in the graph of the nodes labeled with `ids`, in order, without those that
        aren't in it."""
        has_label = self.graph._graph.has_node_label
        id_from_label = self.graph._graph.id_from_label
        return [id_from_label(i) for i in ids if isinstance(i, str) and has_label(i)]

    def _named(self, names: Sequence[str]) -> set[int]:
        """The IDs of the nodes with one of `names` as their label or `name` attribute."""
        wanted = set(names)
        found = set(self._ids(list(wanted)))
        found |= {i for i, name in self.graph.get_node_attrs("name").items() if name in wanted}
        return found

    def _nodes(self):
        """Every node, as `(ID, LabelledNode)`, in the order of the IDs."""
        reader = _Reader(self.graph)
        for node_id in sorted(self.graph.get_node_ids(limit=None)):
            yield node_id, reader.node(node_id)


class _Reader:
    """Reads a graph's nodes and edges as LlamaIndex's nodes, relations and triplets, reading
    each one once."""

    def __init__(self, graph: Graph) -> None:
        self.graph = graph
        self._nodes: dict[int, LabelledNode] = {}
        self._edges: dict[int, Any] = {}

    def node(self, node_id: int) -> LabelledNode:
        """A node as an `EntityNode`, or a `ChunkNode` if `Chunk` is among its types."""
        if node_id not in self._nodes:
            self._nodes[node_id] = _labelled(self.graph, node_id)
        return self._nodes[node_id]

    def _edge(self, edge_id: int) -> Any:
        if edge_id not in self._edges:
            self._edges[edge_id] = self.graph.get_edge(edge_id)
        return self._edges[edge_id]

    def ends(self, edge_id: int) -> tuple[int, int, str]:
        """An edge's source and target IDs, and its relation label."""
        edge = self._edge(edge_id)
        return edge.source, edge.target, _rel(edge.attributes or {})

    def triplet(self, edge_id: int) -> Triplet:
        """An edge as a `(source, relation, target)` triplet."""
        edge = self._edge(edge_id)
        attrs = dict(edge.attributes or {})
        label = _rel(attrs)
        attrs.pop("rel", None)
        if edge.weight is not None:
            attrs["weight"] = edge.weight
        source, target = self.node(edge.source), self.node(edge.target)
        relation = Relation(label=label, source_id=source.id, target_id=target.id, properties=attrs)
        return source, relation, target


def _rel(attrs: dict) -> str:
    """An edge's relation label: its `rel` attribute, or `""` if it has none."""
    rel = attrs.get("rel")
    return "" if rel is None else str(rel)


def _labelled(graph: Graph, node_id: int) -> LabelledNode:
    """A node of the graph as LlamaIndex's `ChunkNode` or `EntityNode` (see the Notes of
    `EdgeCaseGraphStore`)."""
    node = graph.get_node(node_id)
    attrs = dict(node.attributes or {})
    label = str(node_id) if node.label is None else str(node.label)
    types = labels_of(attrs.get("type"))
    if types is not None:
        del attrs["type"]
    embedding = attrs.get(_EMBEDDING)
    if isinstance(embedding, _vectors.Vector):
        embedding = [float(x) for x in attrs.pop(_EMBEDDING)]
    else:
        embedding = None
    if types and _CHUNK in types:
        text = attrs.pop("text", "")
        return ChunkNode(
            text=text if isinstance(text, str) else str(text),
            id_=label,
            properties=attrs,
            embedding=embedding,
        )
    name = attrs.get("name")
    if isinstance(name, str) and name.replace('"', " ") == label:
        del attrs["name"]
    else:
        name = label
    return EntityNode(
        name=name,
        label=types[0] if types else "entity",
        properties=attrs,
        embedding=embedding,
    )


def _entry(node: LabelledNode) -> tuple[str, dict]:
    """A LlamaIndex node as the `(label, attributes)` of a node to upsert."""
    if isinstance(node, ChunkNode):
        attrs = {**node.properties, "type": _CHUNK, "text": node.text}
    elif isinstance(node, EntityNode):
        attrs = {**node.properties, "type": node.label}
        attrs.pop("name", None)
        # An entity's id leaves out the `"`s of its name, which `name` keeps
        if node.name != node.id:
            attrs["name"] = node.name
    else:
        raise TypeError(
            f"upsert_nodes() takes EntityNodes and ChunkNodes; got {type(node).__name__}"
        )
    if node.embedding is not None:
        attrs[_EMBEDDING] = _vectors.as_vector(node.embedding)
    return node.id, attrs


def _has(found: dict, wanted: dict) -> bool:
    """Whether `found` has every property of `wanted`, with its value."""
    return all(key in found and found[key] == value for key, value in wanted.items())


def _properties(groups: dict) -> dict:
    """The `"node_props"` or `"rel_props"` of the structured schema, from the `"nodes"` or
    `"relationships"` of `Graph.get_schema()`: for each label or type with properties, a list of
    `{"property": ..., "type": ...}` dicts."""
    return {
        name: [
            {"property": key, "type": entry["type"]} for key, entry in info["properties"].items()
        ]
        for name, info in groups.items()
        if name is not None and info["properties"]
    }
