"""The MCP server, `edgecase.integrations.mcp.make_server`.

The tests skip without the MCP SDK (`pip install edgecase[test]` has it). They call the tools
through the SDK's own client, connected to the server in memory, and compare each tool's result
with the graph method it reads, and one test serves a graph over stdio from the command line.
"""

import asyncio
import datetime
import json
import sys

import edgecase as ec
import polars as pl
import pytest

pytest.importorskip("mcp")

from edgecase.integrations.mcp import main, make_server  # noqa: E402
from edgecase.ossie import _graph_concepts  # noqa: E402
from mcp import Client, StdioServerParameters  # noqa: E402
from mcp.server.mcpserver import MCPServer  # noqa: E402

TOOLS = [
    "get_schema",
    "match",
    "count_matches",
    "find_nodes",
    "retrieve",
    "shortest_path",
    "centrality",
    "communities",
]
ONTOLOGY_TOOLS = ["describe_concept", "concept_hierarchy", "verbalize", "validate"]

# An ontology that the graph of carol() follows, but for its own constraint, which the graph
# of it doesn't keep
ONTOLOGY = {
    "version": "0.3.0.dev0",
    "name": "carol",
    "requires": ["COUNT[Place] >= 2"],
    "concepts": [
        {
            "name": "Party",
            "type": "EntityType",
            "description": "Someone in the story",
            "relationships": [
                {
                    "name": "LIVES_IN",
                    "roles": [{"concept": "Place"}],
                    "multiplicity": "ManyToOne",
                    "verbalizes": ["{Party} lives in {Place}"],
                }
            ],
        },
        {
            "name": "Person",
            "type": "EntityType",
            "extends": ["Party"],
            "requires": ["Person.age >= 0"],
            "relationships": [
                {
                    "name": "age",
                    "roles": [{"concept": "Age"}],
                    "multiplicity": "ManyToOne",
                    "verbalizes": ["{Person} is {Age} years old"],
                },
                {
                    "name": "APPRENTICED_TO",
                    "roles": [{"concept": "Person", "name": "master"}],
                    "verbalizes": ["{Person} was apprenticed to {Person:master}"],
                },
            ],
        },
        {"name": "Place", "type": "EntityType"},
        {"name": "Age", "type": "ValueType", "extends": ["Integer"]},
    ],
}


def carol():
    """A few of the people of *A Christmas Carol* and a place, as a knowledge graph."""
    return ec.from_triples(
        [
            ("Bob Cratchit", "WORKS_FOR", "Scrooge"),
            ("Tiny Tim", "SON_OF", "Bob Cratchit"),
            ("Mrs. Cratchit", "MARRIED_TO", "Bob Cratchit"),
            ("Fred", "NEPHEW_OF", "Scrooge"),
            ("Marley", "PARTNER_OF", "Scrooge"),
            ("Marley", "HAUNTS", "Scrooge"),
            ("Scrooge", "LIVES_IN", "London"),
            ("Fezziwig", "LIVES_IN", "London"),
            ("Scrooge", "APPRENTICED_TO", "Fezziwig"),
        ],
        types={"London": "Place", "Fezziwig": "Person", "Scrooge": "Person"},
    )


def stores():
    """A semantic model of a chain of stores: a sale joins to its date and its store, and a
    store to the date it closed and its region, so a sale reaches a date by two paths."""

    def dataset(name, *fields):
        return {
            "name": name,
            "source": name,
            "primary_key": [fields[0]],
            "fields": [{"name": f, "expression": {"sql": f}} for f in fields],
        }

    def relationship(name, source, target, column, key):
        return {
            "name": name,
            "from": source,
            "to": target,
            "from_columns": [column],
            "to_columns": [key],
        }

    return {
        "version": "0.3.0.dev0",
        "name": "stores",
        "datasets": [
            dataset("store_sales", "sale_id", "sale_date_id", "store_id"),
            dataset("store", "store_id", "closing_date_id", "region_id"),
            dataset("date_dim", "date_id"),
            dataset("region", "region_id"),
        ],
        "relationships": [
            relationship("sale_date", "store_sales", "date_dim", "sale_date_id", "date_id"),
            relationship("sale_store", "store_sales", "store", "store_id", "store_id"),
            relationship("closing_date", "store", "date_dim", "closing_date_id", "date_id"),
            relationship("store_region", "store", "region", "region_id", "region_id"),
        ],
    }


def call(server, name, arguments=None):
    """The result of calling a tool, through a client connected to the server in memory."""

    async def go():
        async with Client(server) as client:
            return await client.call_tool(name, arguments or {})

    return asyncio.run(go())


def text(result):
    assert not result.is_error, result.content[0].text
    return result.content[0].text


def data(result):
    """A tool's result as JSON, which is its text and its structured content both."""
    found = json.loads(text(result))
    assert found == result.structured_content
    return found


def error(result):
    assert result.is_error
    return result.content[0].text


def test_lists_the_tools_as_read_only():
    async def go():
        async with Client(make_server(carol())) as client:
            return (await client.list_tools()).tools

    tools = asyncio.run(go())
    assert [tool.name for tool in tools] == TOOLS
    for tool in tools:
        assert tool.description
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.idempotent_hint is True
        assert tool.annotations.open_world_hint is False


def test_lists_the_tools_of_an_ontology_and_a_model():
    async def go(**kwargs):
        async with Client(make_server(carol(), **kwargs)) as client:
            return (await client.list_tools()).tools

    tools = asyncio.run(go(ontology=ONTOLOGY))
    assert [tool.name for tool in tools] == TOOLS + ONTOLOGY_TOOLS
    assert [tool.name for tool in asyncio.run(go(model=stores()))] == [*TOOLS, "join_path"]
    tools = asyncio.run(go(ontology=ONTOLOGY, model=stores()))
    assert [tool.name for tool in tools] == [*TOOLS, *ONTOLOGY_TOOLS, "join_path"]
    for tool in tools:
        assert tool.description
        assert tool.annotations.read_only_hint is True
    schema = next(tool for tool in tools if tool.name == "get_schema").description
    assert "as the ontology it follows declares it" in schema


def test_the_tool_parameters_are_described():
    async def go():
        return await make_server(carol(), ontology=ONTOLOGY, model=stores()).list_tools()

    for tool in asyncio.run(go()):
        for name, schema in tool.input_schema.get("properties", {}).items():
            assert schema.get("description"), (tool.name, name)


def test_returns_an_mcp_server_with_a_name_and_instructions():
    graph = carol()
    server = make_server(graph)
    assert isinstance(server, MCPServer)
    assert server.name == "edgecase"
    assert "a directed graph" in server.instructions
    assert "find_nodes" in server.instructions
    graph = ec.Graph(graph_name="A Christmas Carol").add_nodes(["Scrooge"])
    server = make_server(graph)
    assert server.name == "A Christmas Carol"
    assert "named 'A Christmas Carol'" in server.instructions
    server = make_server(graph, name="carol", instructions="Ask about Scrooge.")
    assert (server.name, server.instructions) == ("carol", "Ask about Scrooge.")


def test_the_instructions_tell_of_the_ontology_and_the_model():
    plain = make_server(carol()).instructions
    assert "ontology" not in plain and "join_path" not in plain
    instructions = make_server(carol(), ontology=ONTOLOGY).instructions
    assert "as the ontology the graph follows declares them" in instructions
    assert "- describe_concept, concept_hierarchy and verbalize" in instructions
    assert "join_path" not in instructions
    instructions = make_server(carol(), model=stores()).instructions
    assert "describe_concept" not in instructions
    assert "The datasets are store_sales, store, date_dim, region." in instructions
    # The lines of the tools come before the advice, as without them
    assert instructions.index("join_path") < instructions.index("A good start")


def test_the_client_sees_the_instructions():
    async def go():
        async with Client(make_server(carol(), instructions="Ask about Scrooge.")) as client:
            return client.instructions

    assert asyncio.run(go()) == "Ask about Scrooge."


@pytest.mark.parametrize(
    "kwargs, kind, message",
    [
        ({"graph": None}, TypeError, "must be a Graph"),
        ({"max_rows": 0}, ValueError, "positive integer"),
        ({"max_rows": True}, ValueError, "positive integer"),
        ({"reports": "reports"}, TypeError, "reports="),
        ({"reports": pl.DataFrame({"community": [0]})}, ValueError, "full_content"),
        ({"ontology": 1}, TypeError, "ontology= must be an ontology"),
        ({"ontology": {"version": "0.3.0.dev0", "name": "x"}}, ec.OssieError, "concepts"),
        ({"ontology": stores()}, ec.OssieError, "ontology"),
        ({"ontology": "name: carol\nconcepts: [\n"}, ValueError, ""),
        ({"ontology": ec.from_triples([("a", "R", "b")])}, ValueError, "no concepts"),
        ({"model": 1}, TypeError, "model= must be a semantic model"),
        ({"model": ONTOLOGY}, ec.OssieError, "model"),
        ({"model": ec.Graph(directed=False)}, ValueError, "model= must be directed"),
    ],
)
def test_rejects_bad_arguments(kwargs, kind, message):
    kwargs = {"graph": carol(), **kwargs}
    with pytest.raises(kind, match=message):
        make_server(**kwargs)


def test_get_schema():
    graph = carol()
    schema = text(call(make_server(graph), "get_schema"))
    head, rest = schema.split("\n\n", 1)
    assert head == "A directed graph of 8 nodes and 9 relationships."
    assert rest == graph.schema_text(samples=True)
    undirected = ec.from_triples([("a", "R", "b")], directed=False)
    schema = text(call(make_server(undirected), "get_schema"))
    assert schema.startswith("An undirected graph of 2 nodes and 1 relationship.")


def test_get_schema_of_an_ontology():
    graph = carol()
    schema = text(call(make_server(graph, ontology=ONTOLOGY), "get_schema"))
    head, rest = schema.split("\n\n", 1)
    assert head == "A directed graph of 8 nodes and 9 relationships."
    assert rest == graph.schema_text(samples=True, ontology=ONTOLOGY)
    assert "Each Party lives in at most one Place." in rest
    # The graph of the ontology gives the same schema
    server = make_server(graph, ontology=ec.from_ossie(ONTOLOGY))
    assert text(call(server, "get_schema")) == schema


def test_match_returns_the_rows():
    graph = carol()
    query = "MATCH (a)-[r]->(b {name: 'Scrooge'}) RETURN a, r, b.name AS b ORDER BY a.name"
    found = data(call(make_server(graph), "match", {"query": query}))
    rows = json.loads(json.dumps(graph._records(query)))
    assert found == {"rows": rows}
    assert found["rows"][0] == {
        "a": {"name": "Bob Cratchit"},
        "r": [{"name": "Bob Cratchit"}, "WORKS_FOR", {"name": "Scrooge"}],
        "b": "Scrooge",
    }


def test_match_takes_parameters():
    query = "MATCH (a)-[:LIVES_IN]->(b {name: $place}) RETURN a.name AS who ORDER BY who"
    found = data(
        call(make_server(carol()), "match", {"query": query, "params": {"place": "London"}})
    )
    assert found == {"rows": [{"who": "Fezziwig"}, {"who": "Scrooge"}]}


def test_match_cuts_a_long_result_short():
    server = make_server(carol(), max_rows=3)
    found = data(call(server, "match", {"query": "MATCH (n) RETURN n.name AS name"}))
    assert len(found["rows"]) == 3
    assert found["note"] == "8 rows; showing the first 3 (add LIMIT, or aggregate)"
    found = data(call(server, "match", {"query": "MATCH (n) RETURN n.name AS name LIMIT 3"}))
    assert "note" not in found


def test_match_writes_values_as_json():
    graph = ec.Graph().add_nodes(
        [
            (
                "Scrooge",
                {
                    "born": datetime.date(1780, 1, 1),
                    "embedding": [0.5] * 200,
                    "wealth": float("nan"),
                    "names": ("Ebenezer", "Scrooge"),
                },
            )
        ]
    )
    query = "MATCH (n) RETURN n.born AS born, n.embedding AS embedding, n.wealth AS wealth, n"
    (row,) = data(call(make_server(graph), "match", {"query": query}))["rows"]
    # A list of 128 items or more, such as an embedding, takes up a prompt to no use
    assert row["born"] == "1780-01-01"
    assert "embedding" not in row
    assert row["wealth"] is None
    assert "embedding" not in row["n"]
    assert row["n"]["names"] == ["Ebenezer", "Scrooge"]


@pytest.mark.parametrize(
    "query, message",
    [
        ("MATCH (a RETURN a", "expected ')'"),
        ("CREATE (a) RETURN a", "only reads the graph"),
        ("MATCH (a) WHERE a.name = $who RETURN a", "who"),
    ],
)
def test_match_gives_the_error_to_the_model(query, message):
    found = error(call(make_server(carol()), "match", {"query": query}))
    assert found.startswith("Error executing tool match: ")
    assert message in found


def test_count_matches():
    graph = carol()
    server = make_server(graph)
    for query in ["MATCH (a)-->(b)", "MATCH (a:Person)", "MATCH (a)-[:LIVES_IN]->(b) RETURN a"]:
        result = call(server, "count_matches", {"query": query})
        assert int(text(result)) == graph.count_matches(query)
        assert result.structured_content == {"result": graph.count_matches(query)}
    assert "expected" in error(call(server, "count_matches", {"query": "MATCH (a"}))


def test_find_nodes():
    graph = carol()
    server = make_server(graph)
    found = data(call(server, "find_nodes", {"text": "cratchit"}))
    assert found == {"nodes": graph.find_nodes("cratchit").to_dicts()}
    assert [n["label"] for n in found["nodes"]] == ["Bob Cratchit", "Mrs. Cratchit"]
    found = data(call(server, "find_nodes", {"text": "Scroge", "method": "fuzzy", "k": 1}))
    assert [n["label"] for n in found["nodes"]] == ["Scrooge"]
    found = data(call(server, "find_nodes", {"text": "o", "types": ["Place"]}))
    assert [n["label"] for n in found["nodes"]] == ["London"]


def test_find_nodes_returns_at_most_max_rows():
    found = data(call(make_server(carol(), max_rows=2), "find_nodes", {"text": "e", "k": 10}))
    assert len(found["nodes"]) == 2


def test_find_nodes_gives_the_error_to_the_model():
    assert "needs text to find" in error(call(make_server(carol()), "find_nodes", {"text": "  "}))
    found = error(call(make_server(carol()), "find_nodes", {"text": "a", "method": "regex"}))
    assert "method" in found


def test_retrieve_writes_the_context():
    graph = carol()
    server = make_server(graph)
    found = text(call(server, "retrieve", {"seeds": ["Bob Cratchit"], "max_nodes": 4}))
    expected = graph.retrieve("Bob Cratchit", max_nodes=4).to_context("tables", 4000, "type", "rel")
    assert found == expected
    # The relationship types and the node types are in it
    assert "|WORKS_FOR" in found
    assert "|Person" in found


def test_retrieve_takes_ids_and_the_methods_parameters():
    graph = carol()
    server = make_server(graph)
    tim, london = graph.get_id_from_label("Tiny Tim"), graph.get_id_from_label("London")
    arguments = {"seeds": [tim, london], "method": "paths", "format": "triples"}
    found = text(call(server, "retrieve", arguments))
    assert found == graph.retrieve([tim, london], method="paths").to_context("triples", 4000)
    assert "(Scrooge, LIVES_IN, London)" in found
    found = text(call(server, "retrieve", {"seeds": ["Scrooge"], "hops": 1, "rels": ["LIVES_IN"]}))
    expected = graph.retrieve("Scrooge", hops=1, rels="LIVES_IN").to_context(
        "tables", 4000, "type", "rel"
    )
    assert found == expected
    assert "Fezziwig" not in found


def test_retrieve_keeps_to_max_tokens():
    graph = carol()
    server = make_server(graph)
    found = text(call(server, "retrieve", {"seeds": ["Scrooge"], "max_tokens": 60}))
    assert found == graph.retrieve("Scrooge").to_context("tables", 60, "type", "rel")
    assert found.count("\n") < text(call(server, "retrieve", {"seeds": ["Scrooge"]})).count("\n")
    found = text(call(server, "retrieve", {"seeds": ["Scrooge"], "max_tokens": 1}))
    assert found == "Nothing fits in max_tokens; raise it."


def test_retrieve_leaves_out_columns_the_graph_lacks():
    graph = ec.Graph().add_edges([("a", "b"), ("b", "c")], auto_create_nodes=True)
    found = text(call(make_server(graph), "retrieve", {"seeds": ["a"]}))
    assert found == graph.retrieve("a").to_context()


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"seeds": ["Nobody"]}, "Nobody"),
        ({"seeds": ["Scrooge"], "method": "community"}, "needs the communities"),
        ({"seeds": ["Scrooge"], "method": "ppr", "hops": 2}, "hops"),
        ({"seeds": []}, "seeds"),
    ],
)
def test_retrieve_gives_the_error_to_the_model(arguments, message):
    assert message in error(call(make_server(carol()), "retrieve", arguments))


def test_retrieve_with_communities_and_reports():
    graph = carol()
    graph.cmty_leiden_hierarchical(seed=1)
    communities = sorted({c for path in graph.get_node_attrs("communities").values() for c in path})
    reports = pl.DataFrame(
        {
            "community": communities,
            "title": [f"Group {c}" for c in communities],
            "full_content": [f"The report on group {c}." for c in communities],
        }
    )
    server = make_server(graph, reports=reports)
    arguments = {"seeds": ["Tiny Tim"], "method": "community"}
    found = text(call(server, "retrieve", arguments))
    # The nodes of Tiny Tim's community have no type
    expected = graph.retrieve("Tiny Tim", method="community", reports=reports).to_context(
        "tables", 4000, None, "rel"
    )
    assert found == expected
    assert found.startswith("-----Reports-----")
    # Without reports there are none, and the other methods don't take them
    assert "Reports" not in text(call(make_server(graph), "retrieve", arguments))
    assert "Reports" not in text(call(server, "retrieve", {"seeds": ["Tiny Tim"]}))


def test_shortest_path():
    graph = carol()
    found = data(
        call(make_server(graph), "shortest_path", {"source": "Tiny Tim", "target": "London"})
    )
    path = graph.shortest_path("Tiny Tim", "London", return_list=True)
    assert found == {
        "found": True,
        "length": 3,
        "nodes": [{"id": n, "label": graph.get_label_from_id(n)} for n in path],
        "relationships": [
            {"source": "Tiny Tim", "rel": "SON_OF", "target": "Bob Cratchit"},
            {"source": "Bob Cratchit", "rel": "WORKS_FOR", "target": "Scrooge"},
            {"source": "Scrooge", "rel": "LIVES_IN", "target": "London"},
        ],
    }


def test_shortest_path_follows_the_directions():
    graph = carol()
    server = make_server(graph)
    found = data(call(server, "shortest_path", {"source": "London", "target": "Tiny Tim"}))
    assert found == {"found": False, "length": None, "nodes": [], "relationships": []}
    tim = graph.get_id_from_label("Tiny Tim")
    found = data(call(server, "shortest_path", {"source": tim, "target": tim}))
    assert found == {
        "found": True,
        "length": 0,
        "nodes": [{"id": tim, "label": "Tiny Tim"}],
        "relationships": [],
    }


def test_shortest_path_counts_edges_not_weights():
    graph = ec.Graph(weighted=True).add_edges(
        [("a", "b", 1.0), ("b", "c", 1.0), ("a", "c", 10.0)], auto_create_nodes=True
    )
    found = data(call(make_server(graph), "shortest_path", {"source": "a", "target": "c"}))
    assert [n["label"] for n in found["nodes"]] == ["a", "c"]
    # An undirected graph's path goes either way, and an edge without a rel has none
    found = data(call(make_server(graph), "shortest_path", {"source": "c", "target": "b"}))
    assert found["relationships"] == [{"source": "c", "rel": None, "target": "b"}]


def test_shortest_path_gives_the_error_to_the_model():
    arguments = {"source": "Scrooge", "target": "Nobody"}
    assert "Nobody" in error(call(make_server(carol()), "shortest_path", arguments))


def test_the_tools_take_an_id_written_as_a_string():
    graph = carol()
    graph.cmty_leiden_hierarchical(seed=1)
    server = make_server(graph)
    tim, london = graph.get_id_from_label("Tiny Tim"), graph.get_id_from_label("London")
    found = data(call(server, "shortest_path", {"source": str(tim), "target": str(london)}))
    assert found == data(call(server, "shortest_path", {"source": tim, "target": london}))
    assert found["length"] == 3
    found = text(call(server, "retrieve", {"seeds": [str(tim), "London"]}))
    assert found == text(call(server, "retrieve", {"seeds": [tim, "London"]}))
    found = data(call(server, "communities", {"node": str(tim)}))
    assert found == data(call(server, "communities", {"node": "Tiny Tim"}))


def test_a_label_of_digits_wins_over_the_id():
    graph = ec.Graph(directed=True).add_edges(
        [("a", "b", {"rel": "R"}), ("b", "1", {"rel": "R"})], auto_create_nodes=True
    )
    a, b, one = (graph.get_id_from_label(x) for x in ("a", "b", "1"))
    assert one != 1 and graph.has_node(1)
    server = make_server(graph)
    found = data(call(server, "shortest_path", {"source": "a", "target": "1"}))
    assert [n["id"] for n in found["nodes"]] == [a, b, one]
    # A string of digits that is neither a label nor an ID is still an error
    found = error(call(server, "shortest_path", {"source": "a", "target": "99"}))
    assert "99" in found


@pytest.mark.parametrize(
    "measure, method",
    [
        ("degree", lambda g: g.degree_centrality(return_dict=True)),
        ("pagerank", lambda g: g.pagerank(return_dict=True)),
        ("betweenness", lambda g: g.betweenness_centrality(weighted=False, return_dict=True)),
        ("closeness", lambda g: g.closeness_centrality(weighted=False, return_dict=True)),
    ],
)
def test_centrality(measure, method):
    graph = carol()
    found = data(call(make_server(graph), "centrality", {"measure": measure, "k": 3}))
    scores = method(graph)
    top = sorted(scores, key=lambda n: (-scores[n], n))[:3]
    assert found == {
        "measure": measure,
        "nodes": [{"id": n, "label": graph.get_label_from_id(n), "score": scores[n]} for n in top],
    }


def test_centrality_ranks_the_nodes_of_some_types():
    graph = carol()
    found = data(call(make_server(graph), "centrality", {"measure": "degree", "types": ["Person"]}))
    assert [n["label"] for n in found["nodes"]] == ["Scrooge", "Fezziwig"]
    assert data(call(make_server(graph), "centrality", {}))["measure"] == "pagerank"


def test_centrality_gives_the_error_to_the_model():
    found = error(call(make_server(carol()), "centrality", {"measure": "katz"}))
    assert "measure" in found


def test_communities_clusters_a_copy():
    graph = carol()
    found = data(call(make_server(graph), "communities", {}))
    # The graph isn't changed
    assert "communities" not in graph.get_node_df().columns
    assert len(graph.steps) == 1
    clustered = graph.subgraph(graph.get_node_ids(limit=None))
    table = clustered.cmty_leiden_hierarchical(seed=1).filter(pl.col("level") == 0)
    degree = graph.degrees(return_dict=True)
    expected = [
        {
            "community": row["community"],
            "level": 0,
            "parent": None,
            "size": row["size"],
            "members": [
                graph.get_label_from_id(n)
                for n in sorted(row["node_ids"], key=lambda n: (-degree[n], n))[:10]
            ],
            "children": row["children"],
        }
        for row in table.sort(["size", "community"], descending=[True, False]).to_dicts()
    ]
    assert found == {"communities": expected}


def test_communities_reads_the_graphs_own():
    graph = carol()
    for node_id in graph.get_node_ids(limit=None):
        label = graph.get_label_from_id(node_id)
        path = [0, 1] if label in ("Tiny Tim", "Bob Cratchit", "Mrs. Cratchit") else [2]
        graph.set_node_attrs("communities", {node_id: path})
    reports = {0: "The Cratchits and Scrooge.", 1: "The Cratchits.", 2: "The others."}
    server = make_server(graph, reports=reports)
    found = data(call(server, "communities", {}))
    assert [(c["community"], c["size"], c["children"]) for c in found["communities"]] == [
        (2, 5, []),
        (0, 3, [1]),
    ]
    assert found["communities"][1]["members"] == ["Bob Cratchit", "Tiny Tim", "Mrs. Cratchit"]
    assert found["communities"][1]["title"] == "Community 0"
    found = data(call(server, "communities", {"level": 1}))
    assert [(c["community"], c["parent"]) for c in found["communities"]] == [(1, 0)]
    found = data(call(server, "communities", {"node": "Tiny Tim"}))
    assert [(c["community"], c["level"]) for c in found["communities"]] == [(0, 0), (1, 1)]
    found = data(call(server, "communities", {"community": 2, "max_members": 2}))
    assert found["communities"] == [
        {
            "community": 2,
            "level": 0,
            "parent": None,
            "size": 5,
            "members": ["Scrooge", "Marley"],
            "children": [],
            "title": "Community 2",
        }
    ]


def test_communities_gives_the_titles_of_the_reports():
    graph = carol()
    graph.cmty_leiden_hierarchical(seed=1)
    communities = sorted({c for path in graph.get_node_attrs("communities").values() for c in path})
    reports = pl.DataFrame(
        {
            "community": communities,
            "title": [f"Group {c}" for c in communities],
            "full_content": ["..."] * len(communities),
        }
    )
    found = data(call(make_server(graph, reports=reports), "communities", {}))
    assert all(c["title"] == f"Group {c['community']}" for c in found["communities"])
    assert all(
        "title" not in c for c in data(call(make_server(graph), "communities", {}))["communities"]
    )


def test_communities_lists_the_largest():
    graph = ec.Graph().add_edges(
        [(f"{c}{i}", f"{c}{j}") for c in "abcd" for i in range(3) for j in range(i + 1, 3)],
        auto_create_nodes=True,
    )
    found = data(call(make_server(graph), "communities", {"max_communities": 2}))
    assert len(found["communities"]) == 2
    assert found["note"] == "4 communities; showing the 2 largest"


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"community": 99}, "there's no community 99"),
        ({"level": 5}, "there's no level 5; the deepest is"),
        ({"node": "Nobody"}, "Nobody"),
    ],
)
def test_communities_gives_the_error_to_the_model(arguments, message):
    assert message in error(call(make_server(carol()), "communities", arguments))


def test_communities_of_an_empty_graph():
    found = error(call(make_server(ec.Graph()), "communities", {}))
    assert "the graph has no nodes" in found


def test_describe_concept():
    graph = carol()
    ontology = ec.from_ossie(ONTOLOGY)
    concepts = {c["name"]: c for c in _graph_concepts(ontology)}
    server = make_server(graph, ontology=ONTOLOGY)
    person = data(call(server, "describe_concept", {"concept": "Person"}))
    assert person == {
        "concept": "Person",
        "type": "EntityType",
        "extends": ["Party"],
        "supertypes": ["Party"],
        "subtypes": [],
        "relationships": concepts["Person"]["relationships"],
        "inherited": ["Party.LIVES_IN"],
        "requires": ["Person.age >= 0"],
        "sentences": [
            "Each Person is a Party.",
            "Person is Age years old.",
            "Each Person is at most one Age years old.",
            "Person was apprenticed to master Person.",
        ],
        "nodes": 2,
    }
    assert [r["name"] for r in person["relationships"]] == ["age", "APPRENTICED_TO"]
    party = data(call(server, "describe_concept", {"concept": "Party"}))
    assert party["description"] == "Someone in the story"
    assert (party["subtypes"], party["nodes"]) == (["Person"], 2)
    assert "inherited" not in party and "requires" not in party
    age = data(call(server, "describe_concept", {"concept": "Age"}))
    assert age == {
        "concept": "Age",
        "type": "ValueType",
        "extends": ["Integer"],
        "supertypes": ["Integer"],
        "subtypes": [],
        "relationships": [],
        "sentences": ["Each Age is an Integer."],
    }
    integer = data(call(server, "describe_concept", {"concept": "Integer"}))
    assert integer["built_in"] is True and integer["subtypes"] == ["Age"]


@pytest.mark.parametrize(
    "concept, message",
    [
        ("Persn", "no concept 'Persn' in the ontology; did you mean 'Person'?"),
        ("Persy", "did you mean 'Person' or 'Party'?"),
        ("Ghost", "no concept 'Ghost' in the ontology; concept_hierarchy lists its concepts"),
    ],
)
def test_describe_concept_gives_the_error_to_the_model(concept, message):
    server = make_server(carol(), ontology=ONTOLOGY)
    assert message in error(call(server, "describe_concept", {"concept": concept}))
    assert message in error(call(server, "verbalize", {"concept": concept}))


def test_concept_hierarchy():
    hierarchy = ec.from_ossie(ONTOLOGY).concept_hierarchy().to_dicts()
    server = make_server(carol(), ontology=ONTOLOGY)
    assert data(call(server, "concept_hierarchy")) == {"concepts": hierarchy}
    server = make_server(carol(), ontology=ONTOLOGY, max_rows=2)
    found = data(call(server, "concept_hierarchy"))
    assert found["concepts"] == hierarchy[:2]
    assert found["note"].startswith(f"{len(hierarchy)} concepts; showing the first 2")


def test_verbalize():
    sentences = ec.from_ossie(ONTOLOGY).verbalize()["sentence"].to_list()
    server = make_server(carol(), ontology=ONTOLOGY)
    assert data(call(server, "verbalize")) == {"sentences": sentences}
    assert data(call(server, "verbalize", {"concept": "Party"})) == {
        "sentences": ["Party lives in Place.", "Each Party lives in at most one Place."]
    }
    assert data(call(server, "verbalize", {"concept": "Place"})) == {"sentences": []}
    found = data(call(make_server(carol(), ontology=ONTOLOGY, max_rows=1), "verbalize"))
    assert found["sentences"] == sentences[:1] and "give a concept" in found["note"]


def test_validate():
    graph = carol()
    server = make_server(graph, ontology=ONTOLOGY)
    found = data(call(server, "validate"))
    assert found == {
        "totals": {"requires": 1},
        "violations": [
            {
                "rule": "requires",
                "constraint": "COUNT[Place] >= 2",
                "message": graph.validate(ONTOLOGY)["message"][0],
            }
        ],
    }
    # The graph of the ontology doesn't keep the ontology's own constraint
    server_of_graph = make_server(graph, ontology=ec.from_ossie(ONTOLOGY))
    assert data(call(server_of_graph, "validate")) == {"totals": {}, "violations": []}
    closed = data(call(server, "validate", {"closed": True}))
    assert closed["totals"] == {"requires": 1, "undeclared": 7}
    assert len(closed["violations"]) == 8
    capped = data(
        call(make_server(graph, ontology=ONTOLOGY, max_rows=2), "validate", {"closed": True})
    )
    assert capped["totals"] == closed["totals"]
    assert capped["violations"] == closed["violations"][:2]
    assert capped["note"].startswith("8 violations; showing the first 2")
    # The tool reads the graph as it is at each call
    graph.add_node("Paris", type="Place")
    graph.add_edge("Scrooge", "Paris", rel="LIVES_IN")
    found = data(call(server, "validate"))
    assert found["totals"] == {"multiplicity": 1}
    assert found["violations"][0]["node"] == "Scrooge"


def test_join_path():
    model = ec.from_ossie(stores())
    server = make_server(carol(), model=stores())
    assert data(call(server, "join_path", {"source": "store_sales", "target": "region"})) == {
        "source": "store_sales",
        "target": "region",
        "steps": model.join_path("store_sales", "region").drop("edge").to_dicts(),
    }
    found = data(call(server, "join_path", {"source": "store_sales", "target": "region"}))
    assert [step["relationship"] for step in found["steps"]] == ["sale_store", "store_region"]
    assert found["steps"][0]["source_columns"] == ["store_id"]
    found = data(call(server, "join_path", {"source": "store", "target": "store"}))
    assert found["steps"] == []
    # The model can be the graph of one
    server = make_server(carol(), model=model)
    assert data(call(server, "join_path", {"source": "store", "target": "region"}))["steps"]


@pytest.mark.parametrize(
    "source, target, message",
    [
        ("store_sales", "date_dim", "E_AMBIGUOUS_PATH"),
        ("region", "store_sales", "E_NO_PATH"),
        ("store_sales", "nowhere", "'nowhere' not found"),
    ],
)
def test_join_path_gives_the_error_to_the_model(source, target, message):
    server = make_server(carol(), model=stores())
    assert message in error(call(server, "join_path", {"source": source, "target": target}))


def test_the_tools_neither_change_the_graph_nor_record_steps():
    graph = carol()
    nodes, edges = graph.get_node_df(), graph.get_edge_df()
    ontology, model = ec.from_ossie(ONTOLOGY), ec.from_ossie(stores())
    server = make_server(graph, ontology=ontology, model=model)
    for name, arguments in [
        ("get_schema", {}),
        ("match", {"query": "MATCH (a)-->(b) RETURN a, b"}),
        ("count_matches", {"query": "MATCH (a)-->(b)"}),
        ("find_nodes", {"text": "scrooge"}),
        ("retrieve", {"seeds": ["Scrooge"]}),
        ("shortest_path", {"source": "Tiny Tim", "target": "London"}),
        ("centrality", {"measure": "betweenness"}),
        ("communities", {"node": "Scrooge"}),
        ("describe_concept", {"concept": "Person"}),
        ("concept_hierarchy", {}),
        ("verbalize", {}),
        ("validate", {"closed": True}),
        ("join_path", {"source": "store_sales", "target": "region"}),
    ]:
        assert not call(server, name, arguments).is_error
    assert graph.get_node_df().equals(nodes)
    assert graph.get_edge_df().equals(edges)
    for each in (graph, ontology, model):
        assert [step.code for step in each.steps] == [each.steps[0].code]


def test_the_tools_read_the_graph_as_it_is():
    graph = carol()
    server = make_server(graph)
    assert int(text(call(server, "count_matches", {"query": "MATCH (n)"}))) == 8
    graph.add_nodes(["Belle"])
    assert int(text(call(server, "count_matches", {"query": "MATCH (n)"}))) == 9


def test_concurrent_calls():
    graph = carol()
    server = make_server(graph)

    async def go():
        async with Client(server) as client:
            calls = [
                client.call_tool("retrieve", {"seeds": [name]})
                for name in ["Scrooge", "Tiny Tim", "Fred", "Marley"] * 5
            ] + [client.call_tool("centrality", {"measure": "betweenness"})] * 5
            return await asyncio.gather(*calls)

    results = asyncio.run(go())
    assert not any(result.is_error for result in results)
    assert text(results[0]) == text(results[4])
    assert len(graph.steps) == 1


def test_main_rejects_bad_arguments(capsys):
    with pytest.raises(SystemExit):
        main([])
    with pytest.raises(SystemExit):
        main(["--nodes", "nodes.parquet"])
    with pytest.raises(SystemExit):
        main(["--dataset", "nonsense"])
    with pytest.raises(SystemExit):
        main(["--dataset", "karate_club", "--edges", "edges.parquet"])
    with pytest.raises(SystemExit):
        main(["--kg", "carol", "--dataset", "karate_club"])
    assert "karate_club" in capsys.readouterr().err


def stdio(args, name, arguments=None):
    """The server's name and the result of calling a tool, through a client that starts the
    server with `python -m edgecase.integrations.mcp` and talks to it over stdio."""
    parameters = StdioServerParameters(
        command=sys.executable, args=["-m", "edgecase.integrations.mcp", *args]
    )

    async def go():
        async with Client(parameters) as client:
            return client.server_info.name, await client.call_tool(name, arguments or {})

    return asyncio.run(go())


def test_main_serves_parquet_files_over_stdio(tmp_path):
    graph = carol()
    nodes, edges = tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
    ec.to_parquet(graph, nodes, edges)
    graph.cmty_leiden_hierarchical(seed=1)
    reports = tmp_path / "reports.parquet"
    pl.DataFrame({"community": [0], "title": ["Group 0"], "full_content": ["..."]}).write_parquet(
        reports
    )
    args = ["--nodes", str(nodes), "--edges", str(edges), "--name", "carol"]
    name, result = stdio(args, "get_schema")
    assert name == "carol"
    assert text(result).startswith("A directed graph of 8 nodes and 9 relationships.")
    name, result = stdio([*args, "--reports", str(reports)], "communities", {"community": 0})
    assert data(result)["communities"][0]["title"] == "Group 0"


def test_main_serves_a_saved_graph_over_stdio(tmp_path):
    graph = carol()
    graph.cmty_leiden_hierarchical(seed=1)
    ec.save_kg(graph, tmp_path / "carol", reports={0: "The first group."})
    name, result = stdio(["--kg", str(tmp_path / "carol")], "communities", {"community": 0})
    assert data(result)["communities"][0]["title"] == "Community 0"
    reports = tmp_path / "reports.parquet"
    pl.DataFrame({"community": [0], "title": ["Group 0"], "full_content": ["..."]}).write_parquet(
        reports
    )
    args = ["--kg", str(tmp_path / "carol"), "--reports", str(reports)]
    name, result = stdio(args, "communities", {"community": 0})
    assert data(result)["communities"][0]["title"] == "Group 0"


def test_main_serves_an_ontology_and_a_model_over_stdio(tmp_path):
    nodes, edges = tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
    ec.to_parquet(carol(), nodes, edges)
    ec.write_ossie(ONTOLOGY, tmp_path / "carol.yaml")
    ec.write_ossie(stores(), tmp_path / "stores.json")
    args = [
        "--nodes",
        str(nodes),
        "--edges",
        str(edges),
        "--ontology",
        str(tmp_path / "carol.yaml"),
    ]
    name, result = stdio(args, "describe_concept", {"concept": "Party"})
    assert (data(result)["subtypes"], data(result)["nodes"]) == (["Person"], 2)
    args += ["--model", str(tmp_path / "stores.json")]
    name, result = stdio(args, "join_path", {"source": "store_sales", "target": "region"})
    assert len(data(result)["steps"]) == 2


def test_main_serves_a_dataset_over_stdio():
    name, result = stdio(["--dataset", "karate_club"], "count_matches", {"query": "MATCH ()--()"})
    assert name == "Zachary's Karate Club"
    assert int(text(result)) == ec.karate_club().count_matches("MATCH ()--()")
