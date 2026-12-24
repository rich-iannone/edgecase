"""An MCP server over an EdgeCase graph.

The Model Context Protocol (MCP) is how AI assistants and agents call tools that live outside
them: an MCP client, such as Claude Desktop, Claude Code, an IDE or an agent framework, starts
an MCP server, asks it which tools it has, and lets a language model call them. `make_server()`
makes a server whose tools read an EdgeCase graph in memory, so that a model can answer
questions from a knowledge graph: describe its schema, run Cypher queries, find the nodes a
question names, gather the part of the graph around them as text, and look at shortest paths,
the most central nodes and the communities. Given the Apache Ossie ontology that the graph
follows, the schema is the one the ontology declares, and more tools describe the ontology and
check the graph against it; given a semantic model, a tool finds how to join its datasets. The
tools only read the graph. This module needs the official MCP SDK (`pip install edgecase[mcp]`).

```python
import edgecase as ec
from edgecase.integrations.mcp import make_server

server = make_server(ec.from_triples([("Bob Cratchit", "WORKS_FOR", "Scrooge")]))
# server.run() serves the graph over stdio, until the client that started it stops it
```

A client can also start the server itself, with a graph from Parquet files or a dataset, by
running the module (see `main()`):

```
python -m edgecase.integrations.mcp --nodes nodes.parquet --edges edges.parquet
python -m edgecase.integrations.mcp --dataset christmas_carol
```
"""

from __future__ import annotations

import argparse
import datetime
import difflib
import inspect
import json
import math
import threading
from functools import wraps
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, Sequence, Union

import polars as pl

from edgecase import datasets
from edgecase._extras import needs_extra
from edgecase.graph import Graph, _report_texts
from edgecase.integrations._common import _ontology_graph, _sanitized
from edgecase.io import from_parquet, load_kg
from edgecase.ossie import _graph_concepts, from_ossie, read_ossie

with needs_extra("edgecase.integrations.mcp", "mcp"):
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.types import CallToolResult, TextContent, ToolAnnotations
    from pydantic import Field

__all__ = ["make_server", "main"]

# The errors a tool's arguments can cause (a query that isn't Cypher, a node that isn't in the
# graph, a parameter out of range), whose messages go back to the model so it can try again.
# Anything else is a crash, which the SDK reports to the model without its message.
_ANTICIPATED = (ValueError, TypeError, KeyError, NotImplementedError)

# The seed of the communities that the communities tool finds, so that their numbers stay the
# same from one call to the next
_SEED = 1

_INSTRUCTIONS = """\
These tools read a graph held in memory by EdgeCase: {about}. The tools only read the graph.

- get_schema describes the node labels, relationship types and properties{declared}. Read it \
before writing Cypher.
- match runs a read-only Cypher query and returns its rows; count_matches counts the matches \
of a pattern.
- find_nodes finds the nodes a question names, by their labels (case and extra spaces don't \
matter), and gives their IDs.
- retrieve gathers the part of the graph around some nodes (by ID or exact label) as text for \
answering a question.
- shortest_path, centrality and communities describe how the graph is connected.
{more}
A good start for a question about something named in it: find_nodes, then retrieve from the \
nodes found."""

# What the instructions add for an ontology and for a semantic model
_DECLARED = ", as the ontology the graph follows declares them, with what its concepts mean"
_ONTOLOGY_TOOLS = """\
- describe_concept, concept_hierarchy and verbalize describe that ontology: what a concept \
is, its relationships, supertypes and subtypes, the hierarchy of the concepts, and what the \
ontology says, in sentences. validate checks the graph against it.
"""
_MODEL_TOOLS = """\
- join_path gives the one way to join a dataset of the semantic model to another, for writing \
SQL over its tables. The datasets are {datasets}.
"""

_READ_ONLY = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)

Node = Annotated[
    Union[int, str],
    Field(description="A node: its integer ID, or its label exactly as the graph has it."),
]

Concept = Annotated[
    str, Field(description="A concept of the ontology, by name, as concept_hierarchy gives.")
]


def make_server(
    graph: Graph,
    name: Optional[str] = None,
    instructions: Optional[str] = None,
    reports: Any = None,
    max_rows: int = 100,
    ontology: Any = None,
    model: Any = None,
) -> MCPServer:
    """
    Make an MCP server whose tools read a graph.

    An MCP client gives a language model the tools of the servers it's connected to, and runs
    the calls the model makes. The server that `make_server()` returns has eight tools, each a
    method of the graph:

    - `get_schema`: the graph's node labels, relationship types and properties, with examples
      of their values, from `Graph.schema_text()`, after a line with the numbers of nodes and
      edges. The model reads it to write Cypher.
    - `match`: the rows of a Cypher query, as `Graph.match()` reads it, as a list of objects,
      at most `max_rows=` of them. A node is the object of its properties and a relationship
      the list `[start, type, end]`.
    - `count_matches`: the number of matches of a pattern, from `Graph.count_matches()`.
    - `find_nodes`: the nodes whose labels (or another text attribute) match some text, with
      their IDs and scores, from `Graph.find_nodes()`.
    - `retrieve`: the part of the graph around some nodes, written as text for the model's
      prompt, from `Graph.retrieve()` and `Retrieval.to_context()`. The text has each node's
      `type` and each edge's `rel` when the graph has them, and keeps to a budget of tokens.
    - `shortest_path`: the nodes on a shortest path between two nodes, by the number of edges,
      and the relationship types along it, from `Graph.shortest_path()`.
    - `centrality`: the nodes ranked highest by degree, PageRank, betweenness or closeness.
    - `communities`: the communities of the graph and their best-connected members, or the
      communities of one node.

    Given an Apache Ossie ontology that the graph follows, with `ontology=` (as the graph that
    `materialize()` builds does), `get_schema` describes the graph as `Graph.schema_text()` does
    with the ontology: the labels, relationship types and properties that the ontology declares,
    with their types and examples of their values in the graph, then the concepts' supertypes
    and descriptions and what the ontology says, in sentences. Four more tools describe the
    ontology and check the graph against it:

    - `describe_concept`: a concept, with its type, description, supertypes and subtypes, what
      identifies its objects, its relationships and those it inherits, its constraints, its
      sentences and, for an entity type, the number of its nodes in the graph.
    - `concept_hierarchy`: the concepts, with the depth of each and the concepts it extends and
      that extend it, from `Graph.concept_hierarchy()`.
    - `verbalize`: what the ontology says, in sentences, from `Graph.verbalize()`, about every
      concept or one.
    - `validate`: the violations of the ontology in the graph, from `Graph.validate()`, at most
      `max_rows=` of them, with the number of each rule's.

    Given a semantic model, with `model=`, a tool more, `join_path`, gives the one way to join
    one of the model's datasets to another, from `Graph.join_path()`, for a language model
    writing SQL over its tables. It returns the error when no path joins the two, or two paths
    do, with the specification's code for the case, `E_NO_PATH` or `E_AMBIGUOUS_PATH`.

    The tools tell the client that they only read the graph, and they do: none adds a step to
    the graph's step log either. They read the graph as it is at each call, so a change made to
    it in the server's process shows up in the next call. A tool given a query that isn't
    Cypher, a node that isn't in the graph or an argument out of range returns the error's
    message, so the model can try again.

    The communities are the ones in the nodes' `communities` attribute, which
    `Graph.cmty_leiden_hierarchical()` and `from_graphrag()` leave there, and which
    `retrieve(method="community")` reads too. A graph without them is clustered by
    `cmty_leiden_hierarchical()` at each call, on a copy, so that the graph isn't changed; run
    it on the graph before serving it to keep the communities and to let `retrieve` use them.

    Parameters
    ----------
    graph
        The graph that the tools read.
    name
        The server's name, which the client shows. Default is `None`, for the graph's name
        (see `Graph.get_graph_name()`), or `"edgecase"` if it has none.
    instructions
        What the client tells the model about the server. Default is `None`, which describes
        the graph (directed or not, with its name, if it has one) and the tools, and suggests
        `find_nodes` and then `retrieve` for a question about something the graph names.
    reports
        Reports on the communities, as `Graph.retrieve()` takes them: the table that
        `Graph.summarize_communities()` returns, `from_graphrag()`'s `community_reports`, or a
        dict from community to text. `communities` then gives each community's title, and
        `retrieve` with `method="community"` puts the reports in its text, as GraphRAG's local
        search does. Default is `None`, for no reports.
    max_rows
        The most rows `match` returns, and the most nodes `find_nodes` returns, which keep a
        tool's result to a size a prompt can take. A result that has more says how many there
        were. Default is `100`.
    ontology
        The Apache Ossie ontology that the graph follows: a path to its YAML or JSON file, its
        text, a dict of it as `read_ossie()` gives, or the graph that `from_ossie()` makes of
        it. `get_schema` then describes the graph as the ontology declares it, and the server
        has the four tools that describe the ontology and check the graph against it. The graph
        of an ontology doesn't keep the constraints of the ontology as a whole, which `validate`
        doesn't check then. Default is `None`, for no ontology.
    model
        An Apache Ossie semantic model, for the `join_path` tool: a path to its YAML or JSON
        file, its text, a dict of it, or the graph that `from_ossie()` makes of it. Default is
        `None`, for no model and no `join_path`.

    Returns
    -------
    MCPServer
        The server, from the official MCP SDK. `run()` serves it over stdio (and
        `run("streamable-http")` over HTTP), and `MCPServer`'s other methods add tools,
        resources and prompts of one's own.

    Raises
    ------
    TypeError
        If `graph=` isn't a `Graph`, `reports=` isn't a table or a dict of community numbers to
        text, or `ontology=` or `model=` is neither a document nor a graph.
    OssieError
        If `ontology=` is a document that isn't a valid ontology, or `model=` one that isn't a
        valid semantic model.
    ValueError
        If `max_rows=` isn't a positive integer, `reports=` lacks a `community` or
        `full_content` column or has two reports on a community, `ontology=` or `model=` is YAML
        or JSON that can't be parsed, `ontology=` is a graph with no nodes labeled `Concept`, or
        `model=` is an undirected graph.

    See Also
    --------
    Graph.match : Find the matches of a Cypher `MATCH` pattern, as a table.
    Graph.retrieve : Gather the part of the graph around some nodes, for a language model.
    Graph.find_nodes : Find the nodes whose label or text attribute matches some text.
    Graph.to_context : Write the graph as text for a language model's prompt.
    Graph.validate : Check a graph against an ontology, with a row for each violation of it.

    Examples
    --------
    A few people of *A Christmas Carol* and how they're related, as a knowledge graph:

    ```{python}
    import edgecase as ec
    from edgecase.integrations.mcp import make_server

    carol = ec.from_triples(
        [
            ("Bob Cratchit", "WORKS_FOR", "Scrooge"),
            ("Tiny Tim", "SON_OF", "Bob Cratchit"),
            ("Fred", "NEPHEW_OF", "Scrooge"),
            ("Marley", "PARTNER_OF", "Scrooge"),
            ("Marley", "HAUNTS", "Scrooge"),
            ("Scrooge", "LIVES_IN", "London"),
        ],
        types={"London": "Place"},
    )
    server = make_server(carol)
    [tool.name for tool in await server.list_tools()]
    ```

    A client calls the tools for the model. Here they're called directly, as the client would,
    and each returns its result as text for the model:

    ```{python}
    result = await server.call_tool("find_nodes", {"text": "cratchit"})
    print(result.content[0].text)
    ```

    ```{python}
    result = await server.call_tool("retrieve", {"seeds": [1], "max_nodes": 3})
    print(result.content[0].text)
    ```

    ```{python}
    query = "MATCH (a)-[r]->(b {name: 'Scrooge'}) RETURN a.name AS who, type(r) AS how"
    result = await server.call_tool("match", {"query": query})
    print(result.content[0].text)
    ```

    ### The ontology a graph follows

    The graph that `materialize()` builds of the tables of Apache Ossie's flights example
    follows the example's ontology, and given that ontology, the server has four more tools:

    ```{python}
    flights = ec.materialize(ec.ossie_example("flights.mapping"), ec.flights_tables(20))
    server = make_server(flights, ontology=ec.ossie_example("flights.ontology"))
    [tool.name for tool in await server.list_tools()]
    ```

    What the ontology says of runways, in sentences:

    ```{python}
    result = await server.call_tool("verbalize", {"concept": "Runway"})
    for sentence in result.structured_content["sentences"]:
        print(sentence)
    ```

    A runway belongs to one airport, so a second one is a violation, which `validate` reports
    with a message the model can act on:

    ```{python}
    flights.add_edge("Runway:(13L/31R, ATL)", "Airport:BOS", rel="airport")
    result = await server.call_tool("validate", {})
    print(result.content[0].text)
    ```

    ### Serving the graph

    `server.run()` serves the graph over stdio, as an MCP client expects of the local servers
    it starts, until the client stops it, and `server.run("streamable-http")` serves it over
    HTTP, at `http://127.0.0.1:8000/mcp`, for clients elsewhere. `main()` does the first from
    the command line.
    """
    if not isinstance(graph, Graph):
        raise TypeError(f"graph= must be a Graph; got {type(graph).__name__}")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 1:
        raise ValueError(f"max_rows= must be a positive integer; got {max_rows!r}")
    report_texts = _report_texts(reports)
    document = ontology
    if isinstance(ontology, (dict, str, Path)):
        # validate checks the document, as the graph of it doesn't keep its own constraints
        document = read_ossie(ontology, kind="ontology")
    concepts = None if ontology is None else _ontology_graph(document)
    if isinstance(model, (dict, str, Path)):
        model = from_ossie(read_ossie(model, kind="model"))
    elif model is not None and not isinstance(model, Graph):
        raise TypeError(
            "model= must be a semantic model (a dict, YAML or JSON text, or a path) or the graph "
            f"from_ossie() makes of one; got {type(model).__name__}"
        )
    if model is not None and not model.is_directed():
        raise ValueError(
            "model= must be directed, with an edge for each relationship of the model, as "
            "from_ossie() gives"
        )
    if name is None:
        name = graph.get_graph_name() or "edgecase"
    if instructions is None:
        more = "" if concepts is None else _ONTOLOGY_TOOLS
        if model is not None:
            names = [model.get_label_from_id(n) for n in sorted(model.get_node_ids(limit=None))]
            more += _MODEL_TOOLS.format(datasets=", ".join(map(str, names)))
        instructions = _INSTRUCTIONS.format(
            about=_about(graph), declared="" if concepts is None else _DECLARED, more=more
        )
    server = MCPServer(name=name, instructions=instructions)
    # The SDK runs each call of a tool in a thread of its own, and the graph is read by one at
    # a time
    lock = threading.Lock()

    def tool(fn):
        @wraps(fn)
        def call(*args, **kwargs):
            with lock, graph._no_recording():
                try:
                    result = fn(*args, **kwargs)
                except _ANTICIPATED as error:
                    raise ToolError(str(error)) from error
            if isinstance(result, dict):
                # The SDK would write the text indented, which takes twice the tokens
                text = TextContent(type="text", text=json.dumps(result, ensure_ascii=False))
                return CallToolResult(content=[text], structured_content=result)
            return result

        server.add_tool(call, annotations=_READ_ONLY)
        return fn

    def head() -> str:
        nodes, edges = graph.count_nodes(), graph.count_edges()
        kind = "A directed graph" if graph.is_directed() else "An undirected graph"
        return f"{kind} of {_count(nodes, 'node')} and {_count(edges, 'relationship')}."

    if concepts is None:

        @tool
        def get_schema() -> str:
            """Describe the graph for writing Cypher: its node labels (a node's `type`), the
            relationship types (an edge's `rel`) and the properties of each, with examples of
            their values, and the patterns of labels each relationship type connects. A node's
            `name` is its label."""
            return f"{head()}\n\n{graph.schema_text(samples=True)}"

    else:

        @tool
        def get_schema() -> str:
            """Describe the graph for writing Cypher, as the ontology it follows declares it:
            the node labels (a node's `type`, a concept of the ontology), the relationship types
            (an edge's `rel`) and the properties of each, with their types and examples of
            their values in the graph, the patterns of labels each relationship type connects,
            the concepts' supertypes and descriptions, and what the ontology says, in
            sentences. A node's `name` is its label."""
            return f"{head()}\n\n{graph.schema_text(samples=True, ontology=concepts)}"

    @tool
    def match(
        query: Annotated[
            str,
            Field(
                description="A Cypher query that reads the graph: MATCH, OPTIONAL MATCH, "
                "WHERE, WITH, UNWIND, RETURN, ORDER BY, SKIP, LIMIT and UNION, with "
                "Cypher's functions and aggregations. It can't change the graph."
            ),
        ],
        params: Annotated[
            Optional[dict[str, Any]],
            Field(description="Values for the query's parameters ($name), by name."),
        ] = None,
    ) -> dict[str, Any]:
        """Run a read-only Cypher query on the graph and return its rows, each an object from
        the name of each column to its value: a node as the object of its properties (with
        its label as `name`), a relationship as [start, type, end]. Read get_schema first for
        the labels, relationship types and properties. A query with many rows is cut short,
        so aggregate or add LIMIT for large results."""
        rows = [_sanitized(_jsonable(row)) for row in graph._records(query, params)]
        return _capped("rows", rows, max_rows, "add LIMIT, or aggregate")

    @tool
    def count_matches(
        query: Annotated[
            str,
            Field(
                description="A Cypher pattern, as in MATCH (a:Person)-[:KNOWS]->(b) WHERE "
                "a.age > 30, with or without RETURN."
            ),
        ],
        params: Annotated[
            Optional[dict[str, Any]],
            Field(description="Values for the query's parameters ($name), by name."),
        ] = None,
    ) -> int:
        """Count the matches of a Cypher pattern in the graph, without returning them."""
        return graph.count_matches(query, params)

    @tool
    def find_nodes(
        text: Annotated[str, Field(description="The text to find, such as a name.")],
        method: Annotated[
            Literal["contains", "exact", "fuzzy"],
            Field(
                description="contains: the label contains the text (scored by how much of "
                "it the text covers); exact: the label is the text; fuzzy: the label is "
                "within a few typos of the text."
            ),
        ] = "contains",
        by: Annotated[
            str,
            Field(description="What to match: label, or the name of a node property with text."),
        ] = "label",
        k: Annotated[int, Field(description="How many nodes to return, best first.", ge=1)] = 10,
        types: Annotated[
            Optional[list[str]],
            Field(description="Only search the nodes of these types (labels in Cypher)."),
        ] = None,
    ) -> dict[str, Any]:
        """Find the nodes whose label matches some text, ignoring case and extra spaces, and
        return them best first, with their IDs, labels and scores. Use it to find the nodes a
        question names, then pass their IDs to retrieve or the other tools."""
        found = graph.find_nodes(text, by=by, method=method, k=min(k, max_rows), types=types)
        return {"nodes": _jsonable(found.to_dicts())}

    @tool
    def retrieve(
        seeds: Annotated[
            list[Union[int, str]],
            Field(description="The nodes to start from, by ID or exact label.", min_length=1),
        ],
        method: Annotated[
            Literal["khop", "ppr", "pcst", "paths", "community"],
            Field(
                description="khop: the nodes nearest the seeds; ppr: the nodes a random walk "
                "from the seeds visits most (personalized PageRank); pcst: a tree joining "
                "the seeds that are near each other; paths: shortest paths between the seeds, "
                "for how they're connected; community: the members of the seeds' communities."
            ),
        ] = "khop",
        max_nodes: Annotated[
            int, Field(description="The most nodes to gather, best first.", ge=1)
        ] = 50,
        max_tokens: Annotated[
            int, Field(description="The most tokens the text can take.", ge=1)
        ] = 4000,
        hops: Annotated[
            Optional[int],
            Field(
                description="With khop, how many edges from the seeds to go (2 by default).", ge=1
            ),
        ] = None,
        rels: Annotated[
            Optional[list[str]],
            Field(description="Only follow the relationships of these types."),
        ] = None,
        format: Annotated[
            Literal["tables", "markdown", "json", "triples"],
            Field(
                description="tables: GraphRAG's tables of entities and relationships; "
                "markdown or json: the same tables; triples: a line (source, rel, target) for "
                "each relationship, which takes fewer tokens."
            ),
        ] = "tables",
    ) -> str:
        """Gather the part of the graph around some nodes (the seeds, which find_nodes finds)
        and write it as text for answering a question: the nodes, with their IDs, labels,
        types and descriptions, and the relationships among them, the most relevant first.
        Answer from what it says."""
        found = graph.retrieve(
            [_node(graph, seed) for seed in seeds],
            method=method,
            max_nodes=max_nodes,
            hops=hops,
            rels=rels,
            reports=reports if method == "community" else None,
        )
        node_attrs = edge_attrs = None
        if format != "triples":
            node_attrs = "type" if found.graph.get_node_attrs("type") else None
            edge_attrs = "rel" if found.graph.get_edge_attrs("rel") else None
        context = found.to_context(format, max_tokens, node_attrs, edge_attrs)
        if not context:
            return "Nothing fits in max_tokens; raise it."
        return str(context)

    @tool
    def shortest_path(
        source: Node,
        target: Node,
    ) -> dict[str, Any]:
        """Find a shortest path between two nodes, by the number of relationships, and return
        its nodes in order with the relationship types between them. On a directed graph the
        path follows the relationships' directions; retrieve with method=paths finds paths
        either way."""
        source, target = _node(graph, source), _node(graph, target)
        path = graph.shortest_path(source, target, return_list=True, weighted=False)
        if path is None:
            return {"found": False, "length": None, "nodes": [], "relationships": []}
        steps = []
        for u, v in zip(path, path[1:]):
            edge = graph.get_edge(graph.find_edge_ids(u, v)[0])
            rel = (edge.attributes or {}).get("rel")
            steps.append(
                {
                    "source": graph.get_label_from_id(u),
                    "rel": _jsonable(rel),
                    "target": graph.get_label_from_id(v),
                }
            )
        return {
            "found": True,
            "length": len(path) - 1,
            "nodes": [{"id": n, "label": graph.get_label_from_id(n)} for n in path],
            "relationships": steps,
        }

    @tool
    def centrality(
        measure: Annotated[
            Literal["degree", "pagerank", "betweenness", "closeness"],
            Field(
                description="degree: the most relationships; pagerank: the most important, "
                "by the importance of their neighbors; betweenness: on the most shortest paths "
                "between other nodes; closeness: the nearest to every other node."
            ),
        ] = "pagerank",
        k: Annotated[int, Field(description="How many nodes to return.", ge=1)] = 10,
        types: Annotated[
            Optional[list[str]],
            Field(description="Only rank the nodes of these types (labels in Cypher)."),
        ] = None,
    ) -> dict[str, Any]:
        """Rank the nodes of the graph by a centrality measure and return the top ones, with
        their IDs, labels and scores. Use it to find the most important or best-connected
        things in the graph."""
        if measure == "degree":
            scores = graph.degree_centrality(return_dict=True)
        elif measure == "pagerank":
            scores = graph.pagerank(return_dict=True)
        elif measure == "betweenness":
            scores = graph.betweenness_centrality(weighted=False, return_dict=True)
        else:
            scores = graph.closeness_centrality(weighted=False, return_dict=True)
        if types is not None:
            scores = {n: s for n, s in scores.items() if n in _of_types(graph, types)}
        top = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:k]
        return {
            "measure": measure,
            "nodes": [
                {"id": n, "label": graph.get_label_from_id(n), "score": _jsonable(s)}
                for n, s in top
            ],
        }

    @tool
    def communities(
        node: Annotated[
            Optional[Union[int, str]],
            Field(
                description="A node, by ID or exact label, to give its communities at each "
                "level instead, from the coarsest to the finest."
            ),
        ] = None,
        community: Annotated[
            Optional[int],
            Field(description="A community's number, to give that community only."),
        ] = None,
        level: Annotated[
            int, Field(description="The level of the communities to list, 0 the coarsest.", ge=0)
        ] = 0,
        max_communities: Annotated[
            int, Field(description="The most communities to list, the largest first.", ge=1)
        ] = 10,
        max_members: Annotated[
            int, Field(description="The most members to give for each community.", ge=1)
        ] = 10,
    ) -> dict[str, Any]:
        """List the graph's communities (groups of nodes more connected to each other than
        to the rest, in a hierarchy whose communities split into smaller ones level by
        level), the largest first, each with its size, best-connected members, title (when
        it has a report) and the communities it splits into. Or give the communities of one
        node, or one community. The members can go to retrieve with method=community."""
        tree, clustered = _communities_of(graph)
        if community is not None:
            if community not in tree:
                raise ValueError(f"there's no community {community}")
            chosen = [community]
        elif node is not None:
            node_id = graph.get_node(_node(graph, node)).id
            attributes = clustered.get_node(node_id).attributes or {}
            chosen = list(attributes.get("communities") or [])
        else:
            at_level = [c for c, info in tree.items() if info[0] == level]
            if not at_level:
                deepest = max(info[0] for info in tree.values())
                raise ValueError(f"there's no level {level}; the deepest is {deepest}")
            chosen = sorted(at_level, key=lambda c: (-len(tree[c][2]), c))
        degree = graph.degrees(return_dict=True)
        listed = []
        for c in chosen[:max_communities]:
            c_level, parent, members, children = tree[c]
            best = sorted(members, key=lambda n: (-degree.get(n, 0), n))[:max_members]
            entry = {
                "community": c,
                "level": c_level,
                "parent": parent,
                "size": len(members),
                "members": [graph.get_label_from_id(n) for n in best],
                "children": children,
            }
            if c in report_texts:
                entry["title"] = report_texts[c].title
            listed.append(entry)
        result = {"communities": listed}
        if len(chosen) > max_communities:
            result["note"] = f"{len(chosen)} communities; showing the {max_communities} largest"
        return result

    if concepts is not None:
        _ontology_tools(tool, graph, concepts, document, max_rows)
    if model is not None:

        @tool
        def join_path(
            source: Annotated[str, Field(description="The dataset to join from, by name.")],
            target: Annotated[str, Field(description="The dataset to join to, by name.")],
        ) -> dict[str, Any]:
            """Find the one way to join a dataset of the semantic model to another, for
            writing SQL: the steps from source to target, each the relationship to join along,
            with the columns of each side that it joins on. A pair of datasets that no path
            joins, or that two paths do, is an error, which says which."""
            steps = model.join_path(source, target).drop("edge")
            return {"source": source, "target": target, "steps": _jsonable(steps.to_dicts())}

    return server


def _ontology_tools(tool, graph: Graph, concepts: Graph, document: Any, max_rows: int) -> None:
    """Add the tools that describe an ontology (`concepts`, its graph) and check `graph`
    against it (`document`, or the graph if it was given as one)."""

    def known() -> dict[str, dict]:
        return {c["name"]: c for c in _graph_concepts(concepts)}

    def concept_named(concept: str, found: dict[str, dict]) -> dict:
        if concept in found:
            return found[concept]
        close = difflib.get_close_matches(concept, list(found), n=3)
        if close:
            named = [repr(name) for name in close]
            listed = named[0] if len(named) == 1 else f"{', '.join(named[:-1])} or {named[-1]}"
            hint = f"did you mean {listed}?"
        else:
            hint = "concept_hierarchy lists its concepts"
        raise ValueError(f"there's no concept {concept!r} in the ontology; {hint}")

    def sentences(concept: Optional[str]) -> list[str]:
        rows = concepts.verbalize().select("concept", "sentence").rows()
        return [sentence for about, sentence in rows if concept is None or about == concept]

    @tool
    def describe_concept(concept: Concept) -> dict[str, Any]:
        """Describe a concept of the ontology: whether it's an entity type (its objects are
        nodes, of that type) or a value type (its values are properties), its description,
        supertypes and subtypes, what identifies its objects, its relationships (and those it
        inherits), its constraints, what the ontology says of it in sentences, and how many
        nodes of it the graph has."""
        every = known()
        found = concept_named(concept, every)
        name = found["name"]
        supertypes, subtypes = concepts.supertypes(name), concepts.subtypes(name)
        result: dict[str, Any] = {"concept": name, "type": found["type"]}
        if found["built_in"]:
            result["built_in"] = True
        if found.get("description"):
            result["description"] = found["description"]
        result.update(extends=found["extends"], supertypes=supertypes, subtypes=subtypes)
        if found["identify_by"]:
            result["identify_by"] = found["identify_by"]
        result["relationships"] = _jsonable(found["relationships"])
        own = {r["name"] for r in found["relationships"]}
        inherited = []
        for supertype in supertypes:
            for relationship in every[supertype]["relationships"]:
                written = f"{supertype}.{relationship['name']}"
                if relationship["name"] not in own and written not in inherited:
                    inherited.append(written)
        if inherited:
            result["inherited"] = inherited
        for key in ("requires", "derived_by"):
            if found.get(key):
                result[key] = _jsonable(found[key])
        result["sentences"] = sentences(name)
        if found["type"] == "EntityType":
            result["nodes"] = len(_of_types(graph, [name, *subtypes]))
        return result

    @tool
    def concept_hierarchy() -> dict[str, Any]:
        """List the concepts of the ontology, each with its type (EntityType or ValueType),
        its depth in the hierarchy (0 for a concept that extends none), the concepts it
        extends (parents) and those that extend it (children), the shallowest first."""
        rows = _jsonable(concepts.concept_hierarchy().to_dicts())
        return _capped("concepts", rows, max_rows, "describe_concept gives one")

    @tool
    def verbalize(
        concept: Annotated[
            Optional[str],
            Field(description="Only the sentences about this concept, by name."),
        ] = None,
    ) -> dict[str, Any]:
        """Say what the ontology declares, in sentences: what each concept is, what
        identifies its objects, and what each relationship says, with how many values it can
        have. Use it to understand what the graph means, or to explain it."""
        if concept is not None:
            concept = concept_named(concept, known())["name"]
        return _capped("sentences", sentences(concept), max_rows, "give a concept")

    @tool
    def validate(
        closed: Annotated[
            bool,
            Field(
                description="Also report what the ontology doesn't declare: nodes of no "
                "concept, and properties and relationships that no concept has."
            ),
        ] = False,
    ) -> dict[str, Any]:
        """Check the graph against the ontology and list what violates it, each with its
        rule (endpoint, multiplicity, identifier, datatype, requires, unsupported or
        undeclared), the node or the relationship at fault, and a message saying what's
        wrong, with the number of violations of each rule."""
        found = graph.validate(document, closed=closed).to_dicts()
        totals: dict[str, int] = {}
        for row in found:
            totals[row["rule"]] = totals.get(row["rule"], 0) + 1
        rows = [{k: v for k, v in row.items() if v is not None} for row in found]
        return {"totals": totals, **_capped("violations", rows, max_rows, "fix these first")}


def _node(graph: Graph, node: Union[int, str]) -> Union[int, str]:
    """A tool's node: an ID or a label, as given, or the ID that a string of digits names when
    no node has it as its label, since models often write an ID they were given as a string."""
    if (
        isinstance(node, str)
        and node.isascii()
        and node.isdigit()
        and graph.get_id_from_label(node) is None
        and graph.has_node(int(node))
    ):
        return int(node)
    return node


def _communities_of(graph: Graph) -> tuple[dict, Graph]:
    """The community tree of `graph` (see `Graph._community_tree()`), from its nodes'
    `communities` attribute, or else from `cmty_leiden_hierarchical()` on a copy of it, and the
    graph whose nodes have the communities: `graph`, or the copy."""
    paths = graph.get_node_attrs("communities").values()
    if not any(isinstance(path, (list, tuple)) for path in paths):
        if graph.count_nodes() == 0:
            raise ValueError("the graph has no nodes, so it has no communities")
        graph = graph.subgraph(graph.get_node_ids(limit=None))
        graph.cmty_leiden_hierarchical(seed=_SEED)
    return graph._community_tree(), graph


def _of_types(graph: Graph, types: list[str]) -> set[int]:
    """The IDs of the nodes whose `type` is one of `types` (or, for a list, includes one)."""
    wanted = set(types)
    found = set()
    for node_id, value in graph.get_node_attrs("type").items():
        values = value if isinstance(value, (list, tuple)) else [value]
        if wanted.intersection(v for v in values if isinstance(v, str)):
            found.add(node_id)
    return found


def _capped(key: str, items: list, limit: int, advice: str) -> dict[str, Any]:
    """`{key: items}`, with at most `limit` of the items, and a note of how many there were
    when that's more."""
    result: dict[str, Any] = {key: items[:limit]}
    if len(items) > limit:
        result["note"] = f"{len(items)} {key}; showing the first {limit} ({advice})"
    return result


def _jsonable(value: Any) -> Any:
    """`value` as JSON's types: a dict with string keys, a list, a string, a number, a boolean
    or `None`, with dates and times as ISO strings, and a float that isn't finite as `None`."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    return str(value)


def _count(n: int, what: str) -> str:
    return f"{n:,} {what}{'' if n == 1 else 's'}"


def _about(graph: Graph) -> str:
    kind = "a directed graph" if graph.is_directed() else "an undirected graph"
    name = graph.get_graph_name()
    return f"{kind} named {name!r}" if name else kind


def _dataset_names() -> list[str]:
    """The datasets that `--dataset` loads: the functions of `edgecase.datasets` that make a
    graph with no arguments."""
    names = []
    for name, fn in vars(datasets).items():
        if name.startswith("_") or not inspect.isfunction(fn) or fn.__module__ != datasets.__name__:
            continue
        signature = inspect.signature(fn)
        if signature.return_annotation not in (Graph, "Graph"):
            continue
        if all(p.default is not p.empty for p in signature.parameters.values()):
            names.append(name)
    return sorted(names)


def main(argv: Optional[Sequence[str]] = None) -> None:
    """
    Serve a graph from Parquet files or a dataset over stdio, from the command line.

    This is what `python -m edgecase.integrations.mcp` runs, so that an MCP client can start the
    server itself. It reads a graph, from a directory that `save_kg()` wrote (with `--kg`), from
    the Parquet files that `to_parquet()` writes (with `--nodes` and `--edges`) or from one of
    EdgeCase's datasets (with `--dataset`), makes a server with `make_server()` and serves it
    over stdio until the client stops it. `--name` names the server and `--reports` gives a
    Parquet file of community reports, as `make_server()`'s `name=` and `reports=` do. With
    `--kg`, the reports saved with the graph are used, unless `--reports` gives others.
    `--ontology` gives the YAML or JSON file of the Apache Ossie ontology that the graph
    follows, and `--model` that of a semantic model, as `ontology=` and `model=` do, for the
    tools that describe the ontology and for `join_path`.

    An MCP client's configuration names the command that starts a server. For Claude Desktop,
    say, it's an entry of `"mcpServers"` in `claude_desktop_config.json`:

    ```json
    {
      "mcpServers": {
        "christmas-carol": {
          "command": "python",
          "args": [
            "-m", "edgecase.integrations.mcp",
            "--dataset", "christmas_carol"
          ]
        }
      }
    }
    ```

    with the `python` that has `edgecase[mcp]` installed (the full path to it, if it's in a
    virtual environment).

    Parameters
    ----------
    argv
        The command-line arguments, without the program's name. Default is `None`, for
        `sys.argv[1:]`.

    See Also
    --------
    make_server : Make an MCP server whose tools read a graph.
    load_kg : Load a knowledge graph saved with `save_kg()`.
    from_parquet : Create a graph from Parquet files of a node table and an edge table.

    Examples
    --------
    An MCP client starts the server as the configuration above tells it to, and talks to it
    over the server's stdin and stdout. The SDK's own client can do the same, which shows what
    a model would see:

    ```{python}
    import json
    import sys

    from mcp import Client, StdioServerParameters

    server = StdioServerParameters(
        command=sys.executable,
        args=[
            "-m", "edgecase.integrations.mcp",
            "--dataset", "christmas_carol",
        ],
    )
    async with Client(server) as client:
        tools = await client.list_tools()
        result = await client.call_tool("find_nodes", {"text": "marley"})

    [tool.name for tool in tools.tools]
    ```

    The server has the eight tools that `make_server()` gives every graph, over the 179
    entities of `christmas_carol()`. Asked for Marley, `find_nodes` gives every entity whose
    name has his, best first:

    ```{python}
    for node in json.loads(result.content[0].text)["nodes"]:
        print(node["id"], node["label"], round(node["score"], 2))
    ```

    The server stops when the client does, at the end of the `async with` block.
    """
    parser = argparse.ArgumentParser(
        prog="python -m edgecase.integrations.mcp",
        description="Serve an EdgeCase graph to MCP clients over stdio.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--kg", help="a graph and its reports, in a directory save_kg() wrote")
    source.add_argument("--edges", help="a Parquet file of edges, as to_parquet() writes")
    names = _dataset_names()
    source.add_argument(
        "--dataset",
        choices=names,
        metavar="NAME",
        help=f"an EdgeCase dataset: {', '.join(names)}",
    )
    parser.add_argument("--nodes", help="a Parquet file of nodes, to go with --edges")
    parser.add_argument("--reports", help="a Parquet file of community reports")
    parser.add_argument("--name", help="the server's name")
    parser.add_argument(
        "--ontology", type=Path, help="an Ossie ontology the graph follows, as YAML or JSON"
    )
    parser.add_argument(
        "--model", type=Path, help="an Ossie semantic model, as YAML or JSON, for join_path"
    )
    args = parser.parse_args(argv)
    if args.nodes is not None and args.edges is None:
        parser.error("--nodes needs --edges")
    reports = None
    if args.kg is not None:
        graph, tables = load_kg(args.kg)
        reports = tables.get("reports")
    elif args.dataset is not None:
        graph = getattr(datasets, args.dataset)()
    else:
        graph = from_parquet(args.nodes, args.edges)
    if args.reports is not None:
        reports = pl.read_parquet(args.reports)
    make_server(
        graph, name=args.name, reports=reports, ontology=args.ontology, model=args.model
    ).run()


if __name__ == "__main__":
    main()
