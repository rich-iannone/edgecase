"""The LightRAG graph storage, `edgecase.integrations.lightrag.EdgeCaseGraphStorage`.

The tests skip without `lightrag-hku` (`pip install edgecase[test]` has it, on Python 3.11 and
later). Most compare the storage with LightRAG's own `NetworkXStorage`, which it stands in for.
"""

import asyncio
import os
import random

import edgecase as ec
import numpy as np
import pytest

pytest.importorskip("lightrag")

from edgecase.integrations.lightrag import EdgeCaseGraphStorage, register  # noqa: E402
from lightrag import LightRAG, QueryParam  # noqa: E402
from lightrag.kg import (  # noqa: E402
    STORAGE_IMPLEMENTATIONS,
    STORAGES,
    verify_storage_implementation,
)
from lightrag.kg.networkx_impl import NetworkXStorage  # noqa: E402
from lightrag.kg.shared_storage import initialize_share_data  # noqa: E402
from lightrag.prompt import PROMPTS  # noqa: E402
from lightrag.utils import EmbeddingFunc  # noqa: E402

NAMESPACE = "chunk_entity_relation"


def run(awaitable):
    return asyncio.run(awaitable)


def make(cls, folder, workspace="", **config):
    return cls(
        namespace=NAMESPACE,
        workspace=workspace,
        global_config={"working_dir": str(folder), **config},
        embedding_func=None,
    )


async def collect(iterator):
    return [batch async for batch in iterator]


def carol(folder, **config):
    """A storage with a few of the people of *A Christmas Carol*."""
    storage = make(EdgeCaseGraphStorage, folder, **config)

    async def fill():
        await storage.upsert_nodes_batch(
            [
                (name, {"entity_id": name, "entity_type": "person", "description": name.lower()})
                for name in ["Scrooge", "Bob Cratchit", "Marley", "Tiny Tim"]
            ]
        )
        await storage.upsert_edges_batch(
            [
                ("Bob Cratchit", "Scrooge", {"weight": 2.0, "keywords": "employment"}),
                ("Marley", "Scrooge", {"weight": 1.0, "keywords": "partnership"}),
                ("Tiny Tim", "Bob Cratchit", {"weight": 1.0, "keywords": "family"}),
            ]
        )

    run(fill())
    return storage


# Registering


def test_register_adds_the_storage_to_lightrags_names():
    register()
    register()
    implementations = STORAGE_IMPLEMENTATIONS["GRAPH_STORAGE"]["implementations"]
    assert implementations.count("EdgeCaseGraphStorage") == 1
    assert STORAGES["EdgeCaseGraphStorage"] == "edgecase.integrations.lightrag"
    verify_storage_implementation("GRAPH_STORAGE", "EdgeCaseGraphStorage")


def test_every_abstract_method_is_implemented():
    assert not getattr(EdgeCaseGraphStorage, "__abstractmethods__", set())


# The same answers as NetworkXStorage


def normalized_edges(edges):
    return sorted(
        (
            *sorted((e["source"], e["target"])),
            sorted((k, v) for k, v in e.items() if k not in ("source", "target")),
        )
        for e in edges
    )


def view(knowledge_graph):
    return (
        sorted((n.id, n.labels, sorted(n.properties.items())) for n in knowledge_graph.nodes),
        sorted(
            (e.id, e.source, e.target, sorted(e.properties.items())) for e in knowledge_graph.edges
        ),
        knowledge_graph.is_truncated,
    )


async def changes(storage, seed):
    """Upserts and deletes, the same for each storage, with self-loops, relations upserted the
    other way round, and missing entities."""
    draw = random.Random(seed)
    names = [f"N{i}" for i in range(14)] + ["tim", "Tiny Tim", "big_tim", "Tim"]
    await storage.upsert_nodes_batch(
        [
            (n, {"entity_id": n, "entity_type": draw.choice("ab"), "description": n.lower()})
            for n in names[:5]
        ]
    )
    for n in names[5:]:
        await storage.upsert_node(n, {"entity_id": n, "entity_type": "c", "rank": len(n)})
    for _ in range(30):
        a, b = draw.choice(names), draw.choice(names)
        data = {"weight": float(draw.randint(1, 3)), "keywords": draw.choice(["k", "j"])}
        await storage.upsert_edge(a, b, data)
    await storage.upsert_edges_batch(
        [("N1", "N2", {"weight": 5.0, "keywords": "x"}), ("N2", "N1", {"weight": 6.0})]
    )
    await storage.upsert_node("N3", {"entity_id": "N3", "description": "again"})
    await storage.remove_edges([("N3", "N4"), ("N4", "N3"), ("missing", "N1")])
    await storage.delete_node("N5")
    await storage.delete_node("missing")
    await storage.remove_nodes(["N6", "nope", "N6"])
    return names


async def answers(storage, names):
    """Everything a storage reads back, a name for each answer."""
    got = {
        "labels": await storage.get_all_labels(),
        "popular": await storage.get_popular_labels(5),
        "all nodes": sorted(sorted(n.items()) for n in await storage.get_all_nodes()),
        "all edges": normalized_edges(await storage.get_all_edges()),
        "iter labels": sorted(sum(await collect(storage.iter_labels(4)), [])),
        "iter edges": normalized_edges(sum(await collect(storage.iter_edges(4)), [])),
        "nodes batch": await storage.get_nodes_batch(names + ["missing"]),
        "degrees batch": await storage.node_degrees_batch(names + ["missing"]),
        "has batch": await storage.has_nodes_batch(names + ["missing"]),
        "edges batch": await storage.get_edges_batch(
            [{"src": a, "tgt": b} for a in names[:8] for b in names[:8]]
        ),
        "edge degrees": await storage.edge_degrees_batch([("N1", "N2"), ("N1", "missing")]),
        "node edges batch": {
            k: sorted(v) for k, v in (await storage.get_nodes_edges_batch(names)).items()
        },
    }
    for query in ["tim", "TIM ", "N1", "n", "", "x"]:
        got[f"search {query!r}"] = await storage.search_labels(query)
        got[f"search {query!r} 2"] = await storage.search_labels(query, limit=2)
    for n in names + ["missing"]:
        got[f"node {n}"] = await storage.get_node(n)
        got[f"has {n}"] = await storage.has_node(n)
        got[f"degree {n}"] = await storage.node_degree(n)
        edges = await storage.get_node_edges(n)
        got[f"node edges {n}"] = None if edges is None else sorted(edges)
        for m in names[:7] + ["missing"]:
            got[f"edge {n} {m}"] = await storage.get_edge(n, m)
            got[f"has edge {n} {m}"] = await storage.has_edge(n, m)
            got[f"edge degree {n} {m}"] = await storage.edge_degree(n, m)
    for label in ["*", "missing"] + names[:9]:
        for depth in (0, 1, 2, 3):
            for most in (1, 3, 5, None):
                got[f"view {label} {depth} {most}"] = view(
                    await storage.get_knowledge_graph(label, depth, most)
                )
    return got


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_answers_as_networkx_storage_does(tmp_path, seed):
    initialize_share_data()
    networkx = make(NetworkXStorage, tmp_path / "nx", max_graph_nodes=7)
    edgecase = make(EdgeCaseGraphStorage, tmp_path / "ec", max_graph_nodes=7)

    async def both():
        await networkx.initialize()
        names = await changes(networkx, seed)
        await changes(edgecase, seed)
        return await answers(networkx, names), await answers(edgecase, names)

    expected, got = run(both())
    assert expected.keys() == got.keys()
    assert [key for key in expected if expected[key] != got[key]] == []


def test_entity_types_are_the_nodes_types(tmp_path):
    storage = carol(tmp_path)
    assert storage.graph.get_node(storage.graph._graph.id_from_label("Marley")).attributes == {
        "description": "marley",
        "type": "person",
    }
    assert run(storage.get_node("Marley")) == {
        "entity_id": "Marley",
        "description": "marley",
        "entity_type": "person",
    }
    found = storage.graph.match("MATCH (p:person {name: 'Tiny Tim'}) RETURN p.description")
    assert found["p.description"].to_list() == ["tiny tim"]


def test_relations_are_undirected_weighted_edges(tmp_path):
    storage = carol(tmp_path)
    graph = storage.graph
    assert not graph.is_directed()
    assert graph.is_weighted()
    assert run(storage.get_edge("Scrooge", "Bob Cratchit")) == {
        "keywords": "employment",
        "weight": 2.0,
    }
    run(storage.upsert_edge("Scrooge", "Bob Cratchit", {"weight": 3.0}))
    assert graph.count_edges() == 3
    assert run(storage.get_edge("Bob Cratchit", "Scrooge")) == {
        "keywords": "employment",
        "weight": 3.0,
    }


def test_an_edge_upserted_alone_adds_its_ends(tmp_path):
    storage = make(EdgeCaseGraphStorage, tmp_path)
    run(storage.upsert_edge("Fred", "Scrooge", {"weight": 1.0}))
    assert run(storage.get_all_labels()) == ["Fred", "Scrooge"]
    assert run(storage.get_node("Fred")) == {"entity_id": "Fred"}


def test_parallel_edges_read_as_the_lowest_id(tmp_path):
    graph = ec.Graph(directed=False, weighted=True)
    graph.add_edges([("A", "B"), ("B", "A"), ("A", "C")], auto_create_nodes=True)
    first, second = sorted(graph._graph.find_edge_ids(1, 2))
    graph.set_edge_attrs("keywords", {first: "first", second: "second"})
    ec.to_parquet(graph, *paths(tmp_path))
    storage = make(EdgeCaseGraphStorage, tmp_path)
    assert run(storage.get_edge("B", "A"))["keywords"] == "first"
    assert run(storage.get_node_edges("A")) == [("A", "B"), ("A", "C")]
    assert run(storage.node_degree("A")) == 3
    run(storage.remove_edges([("B", "A")]))
    assert storage.graph.count_edges() == 1


# Reading in batches


def test_iterating_skips_what_is_deleted_between_batches(tmp_path):
    storage = carol(tmp_path)

    async def go():
        labels, edges = storage.iter_labels(2), storage.iter_edges(2)
        first = [await anext(labels), await anext(edges)]
        await storage.delete_node("Tiny Tim")
        return first, [batch async for batch in labels], [batch async for batch in edges]

    (labels, edges), more_labels, more_edges = run(go())
    assert labels == ["Scrooge", "Bob Cratchit"]
    assert more_labels == [["Marley"]]
    assert [(e["source"], e["target"]) for e in edges] == [
        ("Bob Cratchit", "Scrooge"),
        ("Marley", "Scrooge"),
    ]
    assert more_edges == []


@pytest.mark.parametrize("method", ["iter_labels", "iter_edges"])
def test_a_batch_size_has_to_be_positive(tmp_path, method):
    storage = carol(tmp_path)
    with pytest.raises(ValueError, match="batch_size must be positive"):
        run(collect(getattr(storage, method)(0)))


def test_the_knowledge_graph_is_in_id_order(tmp_path):
    storage = carol(tmp_path)
    whole = run(storage.get_knowledge_graph("*"))
    assert [n.id for n in whole.nodes] == ["Scrooge", "Bob Cratchit", "Marley", "Tiny Tim"]
    assert [e.id for e in whole.edges] == [
        "Bob Cratchit-Scrooge",
        "Marley-Scrooge",
        "Bob Cratchit-Tiny Tim",
    ]
    assert whole.nodes[0].labels == ["Scrooge"]
    assert whole.nodes[0].properties["entity_type"] == "person"
    assert whole.edges[0].properties == {"keywords": "employment", "weight": 2.0}
    assert not whole.is_truncated
    assert run(storage.get_knowledge_graph("*", max_nodes=2)).is_truncated
    assert run(storage.get_knowledge_graph("missing")).nodes == []


# Changing the graph


def test_each_call_is_a_step(tmp_path):
    storage = carol(tmp_path)
    run(storage.upsert_node("Fred", {"entity_id": "Fred", "entity_type": "person"}))
    run(storage.upsert_edge("Fred", "Scrooge", {"weight": 1.0, "keywords": "family"}))
    run(storage.delete_node("Bob Cratchit"))
    run(storage.remove_nodes(["Fred"]))
    run(storage.remove_edges([("Marley", "Scrooge")]))
    steps = storage.graph.steps
    assert [step.code for step in steps] == [
        "storage.upsert_nodes_batch(<list>)",
        "storage.upsert_edges_batch(<list>)",
        "storage.upsert_node('Fred', <dict>)",
        "storage.upsert_edge('Fred', 'Scrooge', <dict>)",
        "G.delete_edge_by_id(1); G.delete_edge_by_id(3); G.delete_node('Bob Cratchit')",
        "G.delete_edge_by_id(4); G.delete_node('Fred')",
        "G.delete_edge_by_id(2)",
    ]
    assert steps[4].delta.nodes_removed == ["Bob Cratchit"]
    assert steps[4].delta.edges_removed == [
        ("Bob Cratchit", "Scrooge"),
        ("Tiny Tim", "Bob Cratchit"),
    ]
    assert steps[6].delta.edges_removed == [("Marley", "Scrooge")]


def test_deleting_nothing_records_nothing(tmp_path):
    storage = carol(tmp_path)
    before = len(storage.graph.steps)
    run(storage.delete_node("missing"))
    run(storage.remove_nodes(["missing"]))
    run(storage.remove_edges([("Marley", "Tiny Tim"), ("missing", "Scrooge")]))
    run(storage.upsert_nodes_batch([]))
    run(storage.upsert_edges_batch([]))
    assert len(storage.graph.steps) == before


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"type": "person"}, "`type` attribute holds its `entity_type`"),
        ({"entity_id": "Ebenezer"}, "`entity_id` has to be its name"),
        ({"label": "x"}, "'label' can't be an attribute"),
        ({"description": None}, "must be a string, a number or a boolean; got NoneType"),
        ({"aliases": ["Ebenezer"]}, "got list"),
        ({"count": 2**64}, "too large an integer"),
    ],
)
def test_a_node_lightrag_couldnt_read_back_raises(tmp_path, data, message):
    storage = carol(tmp_path)
    before = storage.graph.get_node_df()
    with pytest.raises(ValueError, match=message):
        run(storage.upsert_nodes_batch([("Fred", {}), ("Scrooge", data)]))
    assert storage.graph.get_node_df().equals(before)


@pytest.mark.parametrize(
    ("data", "error", "message"),
    [
        ({"source": "x"}, ValueError, "'source' can't be an attribute"),
        ({"keywords": {"a": 1}}, ValueError, "got dict"),
        ({"weight": "2"}, TypeError, "weight must be a number"),
    ],
)
def test_an_edge_lightrag_couldnt_read_back_raises(tmp_path, data, error, message):
    storage = carol(tmp_path)
    with pytest.raises(error, match=message):
        run(storage.upsert_edges_batch([("Fred", "Scrooge", {}), ("Marley", "Scrooge", data)]))
    assert run(storage.get_all_labels()) == ["Bob Cratchit", "Marley", "Scrooge", "Tiny Tim"]
    assert storage.graph.count_edges() == 3


# Saving the graph


def paths(folder, workspace=""):
    stem = os.path.join(folder, workspace, f"graph_{NAMESPACE}")
    return f"{stem}_nodes.parquet", f"{stem}_edges.parquet"


def test_the_graph_is_saved_and_read_back(tmp_path):
    storage = carol(tmp_path)
    assert (storage.nodes_file, storage.edges_file) == paths(tmp_path)
    assert not os.path.exists(storage.nodes_file)
    assert run(storage.index_done_callback()) is True
    assert sorted(os.listdir(tmp_path)) == sorted(os.path.basename(p) for p in paths(tmp_path))
    again = make(EdgeCaseGraphStorage, tmp_path)
    assert run(again.get_all_nodes()) == run(storage.get_all_nodes())
    assert run(again.get_all_edges()) == run(storage.get_all_edges())
    assert again.graph.is_directed() is False and again.graph.is_weighted()


def test_a_workspace_is_a_folder(tmp_path):
    storage = make(EdgeCaseGraphStorage, tmp_path, workspace="carol")
    run(storage.upsert_node("Scrooge", {"entity_type": "person"}))
    run(storage.index_done_callback())
    assert (storage.nodes_file, storage.edges_file) == paths(tmp_path, "carol")
    assert os.path.exists(storage.edges_file)
    assert run(make(EdgeCaseGraphStorage, tmp_path).get_all_labels()) == []
    assert run(make(EdgeCaseGraphStorage, tmp_path, "carol").get_all_labels()) == ["Scrooge"]
    with pytest.raises(ValueError, match="Invalid workspace"):
        make(EdgeCaseGraphStorage, tmp_path, workspace="../carol")


def test_an_empty_graph_is_saved_and_read_back(tmp_path):
    run(make(EdgeCaseGraphStorage, tmp_path).index_done_callback())
    again = make(EdgeCaseGraphStorage, tmp_path)
    assert again.graph.count_nodes() == 0
    assert again.graph.is_directed() is False


def test_any_graph_saved_as_parquet_is_read(tmp_path):
    graph = ec.from_triples(
        [("Scrooge", "EMPLOYS", "Bob Cratchit"), ("Marley", "HAUNTS", "Scrooge")],
        types={"Scrooge": "Person", "Bob Cratchit": "Person", "Marley": "Ghost"},
        directed=False,
    )
    ec.to_parquet(graph, *paths(tmp_path))
    storage = make(EdgeCaseGraphStorage, tmp_path)
    assert run(storage.get_node("Marley")) == {"entity_id": "Marley", "entity_type": "Ghost"}
    assert run(storage.get_edge("Scrooge", "Marley")) == {"rel": "HAUNTS"}


def test_a_failed_save_leaves_the_files(tmp_path, monkeypatch):
    storage = carol(tmp_path)
    run(storage.index_done_callback())
    saved = [open(p, "rb").read() for p in paths(tmp_path)]
    run(storage.upsert_node("Fred", {}))

    def fail(*paths):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        run(storage.index_done_callback())
    assert [open(p, "rb").read() for p in paths(tmp_path)] == saved
    assert sorted(os.listdir(tmp_path)) == sorted(os.path.basename(p) for p in paths(tmp_path))


def test_drop_deletes_the_graph(tmp_path):
    storage = carol(tmp_path)
    run(storage.index_done_callback())
    old = storage.graph
    assert run(storage.drop()) == {"status": "success", "message": "data dropped"}
    assert os.listdir(tmp_path) == []
    assert storage.graph is not old
    assert storage.graph.count_nodes() == 0
    assert run(make(EdgeCaseGraphStorage, tmp_path).get_all_labels()) == []


def test_drop_reports_an_error(tmp_path, monkeypatch):
    storage = carol(tmp_path)
    run(storage.index_done_callback())

    def fail(path):
        raise PermissionError("read-only")

    monkeypatch.setattr(os, "remove", fail)
    assert run(storage.drop()) == {"status": "error", "message": "read-only"}
    assert storage.graph.count_nodes() == 4


# In LightRAG

DELIMITER = PROMPTS["DEFAULT_TUPLE_DELIMITER"]
EXTRACTED = "\n".join(
    [
        DELIMITER.join(["entity", "Marley", "person", "Marley is a ghost who haunts Scrooge."]),
        DELIMITER.join(["entity", "Scrooge", "person", "Scrooge is a miser."]),
        DELIMITER.join(["relation", "Marley", "Scrooge", "haunting", "Marley haunts Scrooge."]),
        PROMPTS["DEFAULT_COMPLETION_DELIMITER"],
    ]
)
WORDS = ["marley", "scrooge", "ghost", "haunt"]


async def scripted_llm(prompt, system_prompt=None, history_messages=None, **kwargs):
    """A stand-in for a language model, which extracts Marley and Scrooge from any text."""
    if "high_level_keywords" in (system_prompt or "") + prompt:
        return '{"high_level_keywords": ["haunting"], "low_level_keywords": ["Marley"]}'
    if "Extract entities" in prompt:
        return EXTRACTED
    return "Marley haunts Scrooge."


async def embed(texts):
    return np.array([[text.lower().count(w) + 0.01 for w in WORDS] for text in texts])


def lightrag(folder):
    register()
    return LightRAG(
        working_dir=str(folder),
        graph_storage="EdgeCaseGraphStorage",
        llm_model_func=scripted_llm,
        embedding_func=EmbeddingFunc(embedding_dim=len(WORDS), max_token_size=8192, func=embed),
        entity_extract_max_gleaning=0,
    )


def test_lightrag_builds_and_queries_the_graph(tmp_path):
    async def go():
        rag = lightrag(tmp_path)
        await rag.initialize_storages()
        await rag.ainsert("Marley was dead, to begin with. Marley haunts Scrooge.")
        storage = rag.chunk_entity_relation_graph
        found = await rag.aquery_data(
            "Who haunts Scrooge?", param=QueryParam(mode="local", enable_rerank=False)
        )
        await rag.finalize_storages()
        return storage, found

    storage, found = run(go())
    assert isinstance(storage, EdgeCaseGraphStorage)
    graph = storage.graph
    assert graph.match(
        "MATCH (a:person)-[r]-(b:person) WHERE a.name < b.name RETURN a.name, b.name, r.keywords"
    ).rows() == [("Marley", "Scrooge", "haunting")]
    assert graph.steps[0].code.startswith("storage.upsert_")
    assert [e["entity_name"] for e in found["data"]["entities"]] == ["Marley"]
    assert [(r["src_id"], r["tgt_id"]) for r in found["data"]["relationships"]] == [
        ("Marley", "Scrooge")
    ]
    assert all(os.path.exists(p) for p in paths(tmp_path))

    async def again():
        rag = lightrag(tmp_path)
        await rag.initialize_storages()
        labels = await rag.chunk_entity_relation_graph.get_all_labels()
        await rag.adelete_by_entity("Marley")
        after = await rag.chunk_entity_relation_graph.get_all_labels()
        await rag.finalize_storages()
        return labels, after

    assert run(again()) == (["Marley", "Scrooge"], ["Scrooge"])
    assert run(make(EdgeCaseGraphStorage, tmp_path).get_all_labels()) == ["Scrooge"]


def test_lightrag_inserts_a_custom_knowledge_graph(tmp_path):
    async def go():
        rag = lightrag(tmp_path)
        await rag.initialize_storages()
        await rag.ainsert_custom_kg(
            {
                "chunks": [{"content": "Bob is Scrooge's clerk.", "source_id": "stave-1"}],
                "entities": [
                    {"entity_name": name, "entity_type": "person", "description": name}
                    for name in ["Scrooge", "Bob Cratchit"]
                ],
                "relationships": [
                    {
                        "src_id": "Bob Cratchit",
                        "tgt_id": "Scrooge",
                        "description": "Bob is Scrooge's clerk.",
                        "keywords": "clerk",
                        "weight": 1.0,
                        "source_id": "stave-1",
                    }
                ],
            }
        )
        view = await rag.get_knowledge_graph("Scrooge", max_depth=1)
        await rag.finalize_storages()
        return rag.chunk_entity_relation_graph, view

    storage, found = run(go())
    assert [step.code for step in storage.graph.steps] == [
        "storage.upsert_nodes_batch(<list>)",
        "storage.upsert_edges_batch(<list>)",
    ]
    assert [n.id for n in found.nodes] == ["Scrooge", "Bob Cratchit"]
    assert [e.id for e in found.edges] == ["Bob Cratchit-Scrooge"]
