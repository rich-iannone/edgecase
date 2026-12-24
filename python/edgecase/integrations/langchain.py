"""A LangChain graph store over an EdgeCase graph.

`EdgeCaseGraph` is a `GraphStore` of LangChain's, as its `Neo4jGraph` is, that keeps the graph
in memory as an EdgeCase graph: it gives the graph's schema in Neo4j's layout, answers Cypher
queries with `match()`, and adds the `GraphDocument`s that `LLMGraphTransformer` extracts from
text with `from_graph_documents()`. So `GraphCypherQAChain`, which has a language model write a
Cypher query for a question and answer from its results, runs on an EdgeCase graph without a
database. This module needs `langchain-neo4j` (`pip install edgecase[langchain]`).

```python
import edgecase as ec
from edgecase.integrations.langchain import EdgeCaseGraph

store = EdgeCaseGraph(ec.from_triples([("Bob Cratchit", "WORKS_FOR", "Scrooge")]))
store.query("MATCH (a)-[:WORKS_FOR]->(b) RETURN a.name AS clerk, b.name AS employer")

# With a chat model `llm`, a chain answers questions from the graph:
# chain = GraphCypherQAChain.from_llm(llm, graph=store, allow_dangerous_requests=True)
# chain.invoke({"query": "Who works for Scrooge?"})
```
"""

from __future__ import annotations

from typing import Any, Optional

from edgecase._extras import needs_extra
from edgecase.cypher import labels_of
from edgecase.graph import Graph
from edgecase.integrations._common import _declared_schema, _ontology_graph, _sanitized
from edgecase.io import _field, from_graph_documents

with needs_extra("edgecase.integrations.langchain", "langchain"):
    from langchain_neo4j.graphs.graph_document import GraphDocument
    from langchain_neo4j.graphs.graph_store import GraphStore
    from neo4j_graphrag.schema import format_schema

__all__ = ["EdgeCaseGraph"]

# The label `add_graph_documents(baseEntityLabel=True)` gives every entity, which Neo4j's schema
# leaves out
_BASE_ENTITY_LABEL = "__Entity__"


class EdgeCaseGraph(GraphStore):
    """
    A LangChain graph store over an EdgeCase graph.

    LangChain's graph chains work with any `GraphStore`: an object with a schema, as text and
    as a dict, a `query()` method that runs Cypher, and an `add_graph_documents()` method that
    adds what `LLMGraphTransformer` extracts from text. `EdgeCaseGraph` is one over an EdgeCase
    graph in memory, which stands in for `Neo4jGraph` without a database:

    - `get_schema` and `get_structured_schema` describe the graph as `Neo4jGraph` does (with
      the labels, relationship types and properties of `Graph.get_schema()`, or those an
      ontology declares), and `GraphCypherQAChain` puts them in its prompt.
    - `query()` runs a query with `Graph.match()` and returns its rows as the Neo4j driver
      gives them: a list of dicts, with a node as the dict of its properties and a
      relationship as a tuple `(start, type, end)`.
    - `add_graph_documents()` adds the entities and relationships of LangChain's
      `GraphDocument`s with `from_graph_documents()`, as `Neo4jGraph.add_graph_documents()`
      writes them to Neo4j.

    The graph is the `graph` attribute, and stays an EdgeCase graph to work with: anything
    done to it shows up in the queries, and in the schema once `refresh_schema()` reads it
    again. Queries only read the graph, since `match()` reads Cypher's read clauses only, so
    a query that a language model writes can't change it.

    Parameters
    ----------
    graph
        The graph to wrap. Default is `None`, which starts a new directed graph, for
        `add_graph_documents()` to fill.
    enhanced_schema
        If `True`, the schema gives examples of each property's values (every value of a string
        property with at most 10 of them, or else one, and the range of numbers and dates), as
        `Neo4jGraph(enhanced_schema=True)` does. Default is `False`.
    sanitize
        If `True`, query results leave out lists of 128 items or more, such as embeddings, which
        take up a prompt to no use, as `Neo4jGraph(sanitize=True)` does. Default is `False`.
    refresh_schema
        If `True`, read the schema now. Default is `True`.
    label_key
        The property that reads a node's label in queries and the schema when the node has no
        attribute of that name (`"name"` by default, as in `match()`), or `None` to leave the
        label out. `label_key="id"` reads it as `Neo4jGraph` stores an entity's id.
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
    schema
        The schema as text, which `get_schema` gives.
    structured_schema
        The schema as a dict, which `get_structured_schema` gives.

    Raises
    ------
    TypeError
        If `graph=` isn't a `Graph` or `None`, `label_key=` isn't a string or `None`, or
        `ontology=` is neither a document nor a graph.
    OssieError
        If `ontology=` is a document that isn't a valid ontology.
    ValueError
        If `ontology=` is YAML or JSON that can't be parsed, or a graph with no nodes labeled
        `Concept`.

    See Also
    --------
    Graph.match : Find the matches of a Cypher `MATCH` pattern, as a table.
    Graph.schema_text : Write the graph's schema as text for a text-to-Cypher prompt.
    from_graph_documents : Create a graph from LangChain `GraphDocument` objects.
    from_ossie : Read an ontology into a graph of its concepts, checking it first.

    Notes
    -----
    The structured schema has Neo4j's keys: `"node_props"` and `"rel_props"`, the properties of
    each label and relationship type as `{"property": ..., "type": ...}` dicts, and
    `"relationships"`, each pair of labels a type connects as a `{"start": ..., "type": ...,
    "end": ...}` dict. `"metadata"` has no constraints or indexes, which an EdgeCase graph
    doesn't have. Nodes without labels and edges without a type are left out, as they are in
    Neo4j's schema, which has no place for them, and so is the `__Entity__` label of
    `add_graph_documents(baseEntityLabel=True)`. The text is the structured schema written as
    `Neo4jGraph` writes it, with `->` in every pattern: in an undirected graph, a query's `->`
    matches an edge either way.

    With `ontology=`, the schema is the one the ontology declares, as
    `Graph.schema_text(ontology=)` writes it: the labels, relationship types and properties of
    a graph of the ontology's objects, as `materialize()` builds one, with the examples of
    `enhanced_schema=True` taken from the values the graph has, and then the ontology's
    concepts and its sentences. So a language model sees what the data means, and what it may
    hold beyond what it does. The structured schema has the same labels, types and properties,
    with no pattern that leads to `Any`, which has no label. `GraphCypherQAChain` writes the
    schema in its prompt from the structured schema, so the concepts and sentences are only in
    `get_schema`, for a prompt of one's own.

    Examples
    --------
    A few people from *A Christmas Carol*, with their labels in `type` and the relationship
    types in `rel`, as `match()` reads them. The graph store's schema is what a language model
    is shown to write a query from:

    ```{python}
    import edgecase as ec
    from edgecase.integrations.langchain import EdgeCaseGraph

    carol = ec.Graph(directed=True).add_nodes(
        [
            ("Scrooge", {"type": "Person", "age": 60}),
            ("Bob Cratchit", {"type": "Person", "age": 35}),
            ("Tiny Tim", {"type": "Person", "age": 6}),
            ("London", {"type": "Place"}),
        ]
    )
    carol.add_edges(
        [
            ("Bob Cratchit", "Scrooge", {"rel": "WORKS_FOR", "wage": 15}),
            ("Tiny Tim", "Bob Cratchit", {"rel": "SON_OF"}),
            ("Scrooge", "London", {"rel": "LIVES_IN"}),
        ]
    )
    store = EdgeCaseGraph(carol)
    print(store.get_schema)
    ```

    A query's rows come back as the Neo4j driver gives them, with a node as its properties:

    ```{python}
    store.query("MATCH (p:Person)-[:WORKS_FOR]->(boss) RETURN p.name AS clerk, boss")
    ```

    ### The schema an ontology declares

    An ontology of the story's people says what the graph means: their ages, who works for
    whom and where they live, with sentences that read each relationship. The schema is the
    one it declares, without the wages and sons that it doesn't, and with the examples from
    the graph:

    ```{python}
    carol_ontology = '''
    version: 0.3.0.dev0
    name: carol
    concepts:
      - name: Person
        type: EntityType
        description: A character of the story
        relationships:
          - {name: age, roles: [{concept: Integer}], multiplicity: ManyToOne,
             verbalizes: ["{Person} has age- {Integer}"]}
          - {name: WORKS_FOR, roles: [{concept: Person, name: employer}],
             verbalizes: ["{Person} works for {Person:employer}"]}
          - {name: LIVES_IN, roles: [{concept: Place}], multiplicity: ManyToOne,
             verbalizes: ["{Person} lives in {Place}"]}
      - {name: Place, type: EntityType}
    '''
    store = EdgeCaseGraph(carol, enhanced_schema=True, ontology=carol_ontology)
    print(store.get_schema)
    ```

    ### Answering a question

    `GraphCypherQAChain` asks a language model for a query that answers a question, runs it,
    and asks the model again for an answer from the rows. Here a `FakeListLLM` of LangChain's
    stands in for the model, with the two replies a model might give, so that the chain runs
    as it would with a real one. The chain asks for `allow_dangerous_requests=True`, since a
    query the model writes could change a database; `match()` only reads the graph:

    ```{python}
    from langchain_core.language_models import FakeListLLM
    from langchain_neo4j import GraphCypherQAChain

    llm = FakeListLLM(
        responses=[
            "MATCH (p:Person)-[:WORKS_FOR]->(:Person {name: 'Scrooge'}) "
            "RETURN p.name AS clerk",
            "Bob Cratchit works for Scrooge.",
        ]
    )
    chain = GraphCypherQAChain.from_llm(
        llm, graph=store, allow_dangerous_requests=True, return_intermediate_steps=True
    )
    result = chain.invoke({"query": "Who works for Scrooge?"})
    result["intermediate_steps"], result["result"]
    ```

    ### Building the graph from text

    `LLMGraphTransformer` has a language model read documents and write a `GraphDocument` of
    the entities and relationships in each, which `add_graph_documents()` adds to the graph.
    Here is one, written by hand, added to a new graph store, and the schema read again:

    ```{python}
    from langchain_core.documents import Document
    from langchain_neo4j.graphs.graph_document import GraphDocument, Node, Relationship

    marley = Node(id="Marley", type="Ghost")
    scrooge = Node(id="Scrooge", type="Person")
    doc = GraphDocument(
        nodes=[marley, scrooge],
        relationships=[Relationship(source=marley, target=scrooge, type="haunts")],
        source=Document(page_content="Marley's ghost haunts Scrooge.", metadata={"id": "c1"}),
    )
    store = EdgeCaseGraph()
    store.add_graph_documents([doc], include_source=True)
    store.refresh_schema()
    print(store.get_schema)
    ```

    The relationship type is written as Neo4j writes it, `HAUNTS`, and with
    `include_source=True` the document is a `Document` node that mentions both. The graph is an
    EdgeCase graph all along:

    ```{python}
    store.graph.get_edge_df(labels=True)
    ```
    """

    def __init__(
        self,
        graph: Optional[Graph] = None,
        *,
        enhanced_schema: bool = False,
        sanitize: bool = False,
        refresh_schema: bool = True,
        label_key: Optional[str] = "name",
        ontology: Any = None,
    ) -> None:
        if graph is None:
            graph = Graph(directed=True)
        elif not isinstance(graph, Graph):
            raise TypeError(f"graph= must be a Graph or None; got {type(graph).__name__}")
        if label_key is not None and not isinstance(label_key, str):
            raise TypeError(
                f"label_key= must be an attribute name or None; got {type(label_key).__name__}"
            )
        self.graph = graph
        self.sanitize = bool(sanitize)
        self.label_key = label_key
        self.ontology = None if ontology is None else _ontology_graph(ontology)
        # the name `GraphCypherQAChain` reads to write the schema as enhanced
        self._enhanced_schema = bool(enhanced_schema)
        self.schema: str = ""
        self.structured_schema: dict[str, Any] = {}
        if refresh_schema:
            self.refresh_schema()

    @property
    def get_schema(self) -> str:
        """
        The graph's schema as text, as `refresh_schema()` last read it.

        The text lists the properties of each label, then of each relationship type, then the
        pairs of labels that each relationship type connects, as `Neo4jGraph.get_schema` does.
        With an ontology, they're the ones it declares, and its concepts and sentences follow.
        """
        return self.schema

    @property
    def get_structured_schema(self) -> dict[str, Any]:
        """
        The graph's schema as a dict, as `refresh_schema()` last read it.

        The dict has Neo4j's keys, `"node_props"`, `"rel_props"`, `"relationships"` and
        `"metadata"`, as `Neo4jGraph.get_structured_schema` does (see the Notes of
        `EdgeCaseGraph`).
        """
        return self.structured_schema

    def query(self, query: str, params: Optional[dict] = None) -> list[dict[str, Any]]:
        """
        Run a Cypher query on the graph.

        The query runs in `Graph.match()`, which reads the graph without changing it and
        without a step in its step log. Each row is a dict from the name of each column to its
        value, as the Neo4j driver gives them: a node is the dict of its properties, a
        relationship the tuple `(start, type, end)` with the properties of its ends, a path a
        list of the properties of its nodes with the types of its relationships between them,
        and a `Vector` a list of its floats.

        Parameters
        ----------
        query
            The Cypher query, which can be anything `Graph.match()` reads.
        params
            Values for the query's parameters (`$name`), by name. Default is `None`.

        Returns
        -------
        list[dict[str, Any]]
            The rows. With `sanitize=True`, lists of 128 items or more are left out.

        Raises
        ------
        CypherSyntaxError
            If the query isn't Cypher that `Graph.match()` reads.
        ValueError
            If the query names no variables, so it has no columns.
        """
        records = self.graph._records(query, params, self.label_key)
        if self.sanitize:
            records = [_sanitized(record) for record in records]
        return records

    def refresh_schema(self) -> None:
        """
        Read the graph's schema again.

        The schema is read when the graph store is made, and again by `refresh_schema()`, so
        that a chain made after a change to the graph (by `add_graph_documents()` or any other
        way) sees the change, as with `Neo4jGraph`.
        """
        enhanced = self._enhanced_schema
        sample = 10 if enhanced else 0
        if self.ontology is None:
            schema = self.graph.get_schema(sample=sample, label_key=self.label_key)
        else:
            schema = _declared_schema(self.graph, self.ontology, sample, self.label_key)
        sizes = _list_sizes(self.graph, schema) if enhanced else {}
        self.structured_schema = {
            "node_props": _properties(schema["nodes"], "node", enhanced, sizes),
            "rel_props": _properties(schema["relationships"], "rel", enhanced, sizes),
            "relationships": [
                {"start": p["source"], "type": p["rel"], "end": p["target"]}
                for p in schema["patterns"]
                if p["rel"] is not None
                and p["source"] not in (None, _BASE_ENTITY_LABEL)
                and p["target"] not in (None, _BASE_ENTITY_LABEL)
            ],
            "metadata": {"constraint": [], "index": []},
        }
        if self.ontology is None:
            self.schema = format_schema(self.structured_schema, enhanced)
        else:
            self.schema = self.graph.schema_text(
                samples=enhanced, label_key=self.label_key, ontology=self.ontology
            )

    def add_graph_documents(
        self,
        graph_documents: list[GraphDocument],
        include_source: bool = False,
        baseEntityLabel: bool = False,
    ) -> None:
        """
        Add the entities and relationships of LangChain `GraphDocument`s to the graph.

        Each entity becomes a node, labeled with its `id` and with its `type` in the `type`
        attribute, and each relationship an edge, with its `type` in the `rel` attribute, as
        `from_graph_documents()` reads them. Relationship types are written as
        `Neo4jGraph.add_graph_documents()` writes them, in upper case with `_` for spaces
        (`"works for"` becomes `WORKS_FOR`), and backticks are dropped from types. An entity or
        relationship already in the graph merges into its node or edge, with the new values of
        its properties. The documents are added in one step of the graph's step log.

        Call `refresh_schema()` afterwards for the schema to show what was added.

        Parameters
        ----------
        graph_documents
            The `GraphDocument`s, as `LLMGraphTransformer` returns them (or dicts with the same
            keys).
        include_source
            If `True`, add each document a `GraphDocument` was read from as a `Document` node,
            with its text and metadata, and a `MENTIONS` edge to each entity in it. Its id is
            the `id` in its metadata, or else the MD5 hash of its text. Default is `False`.
        baseEntityLabel
            If `True`, give every entity the label `__Entity__` too, as `Neo4jGraph` does,
            which the schema leaves out. Default is `False`. Entities match by `id` alone
            either way (see the Notes).

        Raises
        ------
        TypeError
            If `include_source=True` and a `GraphDocument` has no source document.
        ValueError
            If an entity has no id, or a relationship's type isn't a non-empty string.

        Notes
        -----
        `Neo4jGraph` matches entities by `id` and type, unless `baseEntityLabel=True`, so the
        same id with two types makes two nodes there. In an EdgeCase graph a label names one
        node, so it's one node with both types, as `from_graph_documents()` makes it.
        """
        documents = list(graph_documents)
        if include_source and any(_field(doc, "source") is None for doc in documents):
            raise TypeError(
                "include_source is set to True, but at least one document has no `source`."
            )

        def entity(node: Any) -> Any:
            if not (isinstance(node, dict) or hasattr(node, "id")):
                return node
            kind = _field(node, "type")
            if isinstance(kind, str):
                kind = kind.replace("`", "")
                if baseEntityLabel:
                    kind = [kind, _BASE_ENTITY_LABEL]
            return {
                "id": _field(node, "id"),
                "type": kind,
                "properties": _field(node, "properties"),
            }

        def relationship(rel: Any) -> dict:
            kind = _field(rel, "type")
            if isinstance(kind, str):
                kind = kind.replace(" ", "_").upper().replace("`", "")
            return {
                "source": entity(_field(rel, "source")),
                "target": entity(_field(rel, "target")),
                "type": kind,
                "properties": _field(rel, "properties"),
            }

        from_graph_documents(
            [
                {
                    "nodes": [entity(node) for node in _field(doc, "nodes") or []],
                    "relationships": [relationship(r) for r in _field(doc, "relationships") or []],
                    "source": _field(doc, "source"),
                }
                for doc in documents
            ],
            include_source=include_source,
            source_ids=None,
            graph=self.graph,
        )


def _properties(groups: dict, what: str, enhanced: bool, sizes: dict) -> dict:
    """The `"node_props"` or `"rel_props"` of the structured schema, from the `"nodes"` or
    `"relationships"` of `Graph.get_schema()`: for each label or type with properties (other
    than `__Entity__`), a list of `{"property": ..., "type": ...}` dicts, and in the enhanced
    schema, the values, ranges and list sizes that `format_schema()` writes."""
    found = {}
    for name, info in groups.items():
        if name is None or name == _BASE_ENTITY_LABEL or not info["properties"]:
            continue
        props = []
        for key, entry in info["properties"].items():
            prop = {"property": key, "type": entry["type"]}
            if enhanced:
                # strings cut to 50 characters, as Neo4j's enhanced schema cuts them
                prop["values"] = [v[:50] if isinstance(v, str) else v for v in entry["sample"]]
                prop["distinct_count"] = entry["distinct"]
                if "min" in entry:
                    prop["min"], prop["max"] = entry["min"], entry["max"]
                if (what, name, key) in sizes:
                    prop["min_size"], prop["max_size"] = sizes[(what, name, key)]
            props.append(prop)
        found[name] = props
    return found


def _list_sizes(graph: Graph, schema: dict) -> dict:
    """The smallest and largest sizes of each list property, by `(what, name, key)`, with
    `what` `"node"` or `"rel"` and `name` the label or relationship type, for the enhanced
    schema."""
    lists = {
        (what, name, key)
        for what, groups in (("node", schema["nodes"]), ("rel", schema["relationships"]))
        for name, info in groups.items()
        for key, entry in info["properties"].items()
        if entry["type"] == "LIST"
    }
    sizes: dict = {}
    if not lists:
        return sizes

    def note(what: str, names: list, attrs: dict) -> None:
        for key, value in attrs.items():
            if isinstance(value, (list, tuple)):
                for name in names:
                    if (what, name, key) in lists:
                        low, high = sizes.get((what, name, key), (len(value), len(value)))
                        sizes[(what, name, key)] = (min(low, len(value)), max(high, len(value)))

    for node_id in graph.get_node_ids(limit=None):
        attrs = graph.get_node(node_id).attributes or {}
        note("node", labels_of(attrs.get("type")) or [None], attrs)
    for edge_id in graph.get_edge_ids(limit=None):
        attrs = graph.get_edge(edge_id).attributes or {}
        rel = attrs.get("rel")
        note("rel", [rel if isinstance(rel, str) else None], attrs)
    return sizes
