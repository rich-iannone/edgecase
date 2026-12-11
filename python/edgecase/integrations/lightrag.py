"""A LightRAG graph storage over an EdgeCase graph.

`EdgeCaseGraphStorage` is a graph storage of LightRAG's, as its `NetworkXStorage` is, that keeps
the knowledge graph LightRAG extracts from documents in an EdgeCase graph: each entity is a
node, each relation an edge, and LightRAG's queries read them from the graph. LightRAG picks its
storages by name, so `register()` adds this one to the names it knows, and then
`LightRAG(graph_storage="EdgeCaseGraphStorage")` uses it. The graph is saved in LightRAG's
working directory as Parquet. This module needs `lightrag-hku` (`pip install
edgecase[lightrag]`), which needs Python 3.11 or later.

```python
from edgecase.integrations.lightrag import register

register()

# With a language model function `llm` and an embedding function `embed`, LightRAG extracts a
# knowledge graph from a document into the storage, and answers questions from it:
# rag = LightRAG(
#     working_dir="carol",
#     graph_storage="EdgeCaseGraphStorage",
#     llm_model_func=llm,
#     embedding_func=embed,
# )
# await rag.initialize_storages()
# await rag.ainsert(text)
# await rag.aquery("Who is Marley?")
# rag.chunk_entity_relation_graph.graph  # the EdgeCase graph
```
"""

from __future__ import annotations

import os
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Optional

from lightrag.base import BaseGraphStorage
from lightrag.kg import STORAGE_ENV_REQUIREMENTS, STORAGE_IMPLEMENTATIONS, STORAGES
from lightrag.types import KnowledgeGraph, KnowledgeGraphEdge, KnowledgeGraphNode
from lightrag.utils import logger, validate_workspace

from edgecase.graph import Graph
from edgecase.io import _upsert_knowledge, from_parquet, to_parquet
from edgecase.steps import KIND_REMOVE, StepDelta

__all__ = ["EdgeCaseGraphStorage", "register"]

# The name LightRAG knows the storage by
_NAME = "EdgeCaseGraphStorage"

# LightRAG's names for an entity's id and type, and the attribute the type is kept in, which is
# a node's label in Cypher
_ENTITY_ID = "entity_id"
_ENTITY_TYPE = "entity_type"
_TYPE = "type"


def register() -> None:
    """
    Make `EdgeCaseGraphStorage` one of LightRAG's graph storages.

    LightRAG makes its storages from their names, such as `graph_storage="NetworkXStorage"`,
    and checks each name against the storages it knows. `register()` adds
    `"EdgeCaseGraphStorage"` to them, so that `LightRAG(graph_storage="EdgeCaseGraphStorage")`
    keeps its knowledge graph in an EdgeCase graph. Call it once before making a `LightRAG`;
    calling it again changes nothing.

    Examples
    --------
    ```{python}
    from lightrag.kg import STORAGES
    from edgecase.integrations.lightrag import register

    register()
    STORAGES["EdgeCaseGraphStorage"]
    ```
    """
    STORAGES[_NAME] = __name__
    implementations = STORAGE_IMPLEMENTATIONS["GRAPH_STORAGE"]["implementations"]
    if _NAME not in implementations:
        implementations.append(_NAME)
    STORAGE_ENV_REQUIREMENTS.setdefault(_NAME, [])


@dataclass
class EdgeCaseGraphStorage(BaseGraphStorage):
    """
    A LightRAG graph storage over an EdgeCase graph.

    LightRAG keeps the knowledge graph it extracts from documents in a graph storage: an
    object that upserts and deletes entities and the relations between them, reads them back
    by name with their degrees and neighbors, and gives the subgraph around an entity for
    LightRAG's graph view. `EdgeCaseGraphStorage` is one over an EdgeCase graph in memory, which
    stands in for the default `NetworkXStorage` and answers every call as it does:

    - Each entity is a node labeled with its name, with its attributes as LightRAG gives them
      (`description`, `source_id`, `file_path` and the rest), except that its `entity_type` is
      the node's `type` attribute, which is its label in Cypher, as in the graphs that
      `from_triples()` and `from_graph_documents()` make.
    - Each relation is an edge of an undirected, weighted graph, as LightRAG's relations have
      no direction, with its `weight` as the edge's weight and its `description`, `keywords`
      and the rest as attributes. A relation upserted again, either way round, updates its
      edge.
    - Each upsert and delete is a step in the graph's step log, so the step log shows how
      LightRAG built the graph.
    - `index_done_callback()`, which LightRAG calls once it has inserted a batch of documents,
      saves the graph as two Parquet files in the working directory (see `nodes_file` and
      `edges_file`), and a storage made later reads them back. `drop()` deletes them.

    LightRAG makes the storage itself, from its name, once `register()` has added it to the
    names it knows: `LightRAG(graph_storage="EdgeCaseGraphStorage")`. The graph is then
    `rag.chunk_entity_relation_graph.graph`, an EdgeCase graph to work with, and anything done
    to it shows up in what LightRAG reads. A change made to the graph directly doesn't reach
    LightRAG's vector stores of entities and relations, though, which its queries search
    first, so an entity added that way isn't found by a query until LightRAG upserts it too
    (with `rag.acreate_entity()`, say); deleting one with `rag.adelete_by_entity()` removes it
    from both.

    The graph is in the memory of one process, as `NetworkXStorage`'s is, so only that process
    should write to the working directory: LightRAG's server with several workers would give
    each worker a graph of its own.

    Parameters
    ----------
    namespace
        The storage's namespace, which LightRAG gives (`"chunk_entity_relation"`), and which
        names its files.
    workspace
        The workspace, a folder of the working directory for the files, or `""` (LightRAG's
        default) for the working directory itself.
    global_config
        LightRAG's configuration, as a dict, which gives the `working_dir` and the
        `max_graph_nodes` of `get_knowledge_graph()`.
    embedding_func
        LightRAG's embedding function, which the storage doesn't use.

    Attributes
    ----------
    graph
        The EdgeCase graph.
    nodes_file
        The Parquet file of the nodes:
        `<working_dir>/[<workspace>/]graph_<namespace>_nodes.parquet`.
    edges_file
        The Parquet file of the edges, named as `nodes_file` is with `_edges`.

    Raises
    ------
    ValueError
        If `workspace=` isn't a single folder name.

    See Also
    --------
    from_parquet : Create a graph from Parquet files of a node table and an edge table.
    Graph.match : Find the matches of a Cypher `MATCH` pattern, as a table.
    Graph.retrieve : Find the part of a graph that answers a question, for a language model.

    Notes
    -----
    A node is read back with its label as its `entity_id`, its `type` as its `entity_type` and
    its other attributes as they are, and an edge with its weight as `weight` (when it has one)
    and its attributes. So an entity upserted with an `entity_id` other than its name, or with
    a `type` attribute, raises an error rather than reading back differently, and so do the
    names an EdgeCase graph keeps for itself: `label` for an entity and `source` and `target`
    for a relation. A value has to be a string, a number or a boolean, as LightRAG's
    attributes are.

    Any undirected graph works, not only one the storage filled, and a graph LightRAG didn't
    make can be read as LightRAG's by writing it with `to_parquet()` to `nodes_file` and
    `edges_file` before LightRAG starts. Where the graph has more than one edge between two
    nodes, LightRAG reads the one with the lowest ID, and lists each neighbor once.

    Examples
    --------
    LightRAG makes the storage itself, but one can be made directly, with the configuration
    LightRAG would give it. Here are a few entities and relations from *A Christmas Carol*, as
    LightRAG would upsert them after reading a chunk of the story:

    ```{python}
    import tempfile

    from edgecase.integrations.lightrag import EdgeCaseGraphStorage

    storage = EdgeCaseGraphStorage(
        namespace="chunk_entity_relation",
        workspace="",
        global_config={"working_dir": tempfile.mkdtemp()},
        embedding_func=None,
    )
    for name, kind, description in [
        ("Scrooge", "person", "A miser who keeps a counting-house."),
        ("Bob Cratchit", "person", "Scrooge's clerk."),
        ("Marley", "person", "Scrooge's late partner, who comes back as a ghost."),
        ("Tiny Tim", "person", "Bob Cratchit's son."),
    ]:
        await storage.upsert_node(
            name,
            {"entity_id": name, "entity_type": kind, "description": description},
        )
    for source, target, weight, keywords in [
        ("Bob Cratchit", "Scrooge", 2.0, "employment"),
        ("Marley", "Scrooge", 1.0, "partnership, haunting"),
        ("Tiny Tim", "Bob Cratchit", 1.0, "family"),
    ]:
        await storage.upsert_edge(source, target, {"weight": weight, "keywords": keywords})

    await storage.get_node("Marley")
    ```

    The relations have no direction, so one reads back either way round, and the degrees and
    neighbors are what LightRAG ranks its entities and relations by:

    ```{python}
    print(await storage.get_edge("Scrooge", "Bob Cratchit"))
    print(await storage.node_degree("Scrooge"))
    print(await storage.get_node_edges("Bob Cratchit"))
    ```

    `get_knowledge_graph()` gives the subgraph around an entity, for LightRAG's graph view, and
    `search_labels()` finds entities by name:

    ```{python}
    view = await storage.get_knowledge_graph("Tiny Tim", max_depth=1)
    print([node.id for node in view.nodes], [edge.id for edge in view.edges])
    print(await storage.search_labels("tim"))
    ```

    ### The graph

    The knowledge graph is an EdgeCase graph all along, with the entities' types in `type`:

    ```{python}
    storage.graph.get_node_df()
    ```

    So Cypher reads the types as labels, and the rest of EdgeCase works on it:

    ```{python}
    storage.graph.match(
        "MATCH (p:person)-[r]-(:person {name: 'Scrooge'}) RETURN p.name, r.keywords"
    )
    ```

    `index_done_callback()` saves the graph as Parquet, and a storage made with the same
    configuration later, as LightRAG makes one when it starts again, reads it back:

    ```{python}
    await storage.index_done_callback()
    again = EdgeCaseGraphStorage(
        namespace="chunk_entity_relation",
        workspace="",
        global_config=storage.global_config,
        embedding_func=None,
    )
    await again.get_all_labels()
    ```

    ### In LightRAG

    LightRAG makes the storage itself once `register()` has added it to the storages it knows.
    It fills the graph from documents with a language model, or `ainsert_custom_kg()` gives it a
    knowledge graph directly, as here, where the language model isn't needed (so `llm` only
    raises an error) and a toy embedding that counts a few words stands in for an embedding
    model:

    ```{python}
    import logging

    import numpy as np
    from lightrag import LightRAG, QueryParam
    from lightrag.utils import EmbeddingFunc

    from edgecase.integrations.lightrag import register

    for name in ("lightrag", "nano-vectordb"):
        logging.getLogger(name).setLevel(logging.ERROR)
    register()

    async def llm(prompt, **kwargs):
        raise RuntimeError("no language model in this example")

    words = ["scrooge", "marley", "ghost", "partner", "clerk"]

    async def embed(texts):
        return np.array([[text.lower().count(w) + 0.01 for w in words] for text in texts])

    rag = LightRAG(
        working_dir=tempfile.mkdtemp(),
        graph_storage="EdgeCaseGraphStorage",
        llm_model_func=llm,
        embedding_func=EmbeddingFunc(embedding_dim=len(words), max_token_size=8192, func=embed),
    )
    await rag.initialize_storages()
    await rag.ainsert_custom_kg(
        {
            "chunks": [
                {
                    "content": "Marley was dead. Scrooge was his partner. Bob is Scrooge's clerk.",
                    "source_id": "stave-1",
                }
            ],
            "entities": [
                {"entity_name": name, "entity_type": "person", "description": description,
                 "source_id": "stave-1"}
                for name, description in [
                    ("Scrooge", "A miser."),
                    ("Marley", "Scrooge's late partner, now a ghost."),
                    ("Bob Cratchit", "Scrooge's clerk."),
                ]
            ],
            "relationships": [
                {"src_id": source, "tgt_id": "Scrooge", "keywords": keywords,
                 "description": description, "weight": 1.0, "source_id": "stave-1"}
                for source, keywords, description in [
                    ("Marley", "partner", "Marley was Scrooge's partner."),
                    ("Bob Cratchit", "clerk", "Bob Cratchit is Scrooge's clerk."),
                ]
            ],
        }
    )
    carol = rag.chunk_entity_relation_graph.graph
    [step.code for step in carol.steps]
    ```

    LightRAG upserted the entities and then the relations, each batch a step of the graph's
    step log, and the graph is there to query:

    ```{python}
    carol.match("MATCH (p:person)-[r]-(:person {name: 'Scrooge'}) RETURN p.name, r.keywords")
    ```

    A query finds the entities whose embeddings are nearest its keywords (given here, where a
    language model would pick them from the question) and reads their relations from the
    graph:

    ```{python}
    found = await rag.aquery_data(
        "Who was Marley's partner?",
        param=QueryParam(mode="local", ll_keywords=["Marley"], enable_rerank=False),
    )
    print([entity["entity_name"] for entity in found["data"]["entities"]])
    print([(r["src_id"], r["tgt_id"]) for r in found["data"]["relationships"]])
    await rag.finalize_storages()
    ```
    """

    def __post_init__(self) -> None:
        # A workspace is a folder of the working directory, as NetworkXStorage has it
        validate_workspace(self.workspace)
        folder = self.global_config["working_dir"]
        if self.workspace:
            folder = os.path.join(folder, self.workspace)
        else:
            self.workspace = ""
        os.makedirs(folder, exist_ok=True)
        stem = os.path.join(folder, f"graph_{self.namespace}")
        self.nodes_file = f"{stem}_nodes.parquet"
        self.edges_file = f"{stem}_edges.parquet"
        self._graph = self._load()

    @property
    def graph(self) -> Graph:
        """The EdgeCase graph."""
        return self._graph

    # Reading the graph

    async def has_node(self, node_id: str) -> bool:
        """
        Whether there's an entity of this name.

        Parameters
        ----------
        node_id
            The entity's name.

        Returns
        -------
        bool
            `True` if a node has the label `node_id`.
        """
        return self._id(node_id) is not None

    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool:
        """
        Whether two entities are related, either way round.

        Parameters
        ----------
        source_node_id, target_node_id
            The entities' names.

        Returns
        -------
        bool
            `True` if an edge joins the two nodes.
        """
        return self._edge_id(source_node_id, target_node_id) is not None

    async def node_degree(self, node_id: str) -> int:
        """
        The number of relations an entity has.

        Parameters
        ----------
        node_id
            The entity's name.

        Returns
        -------
        int
            The node's degree, or `0` if there's no such node.
        """
        found = self._id(node_id)
        return 0 if found is None else self._graph._graph.degree(found)

    async def edge_degree(self, src_id: str, tgt_id: str) -> int:
        """
        The number of relations two entities have between them, which LightRAG ranks a
        relation by.

        Parameters
        ----------
        src_id, tgt_id
            The entities' names.

        Returns
        -------
        int
            The sum of the two nodes' degrees, with `0` for a node that isn't in the graph.
        """
        return await self.node_degree(src_id) + await self.node_degree(tgt_id)

    async def get_node(self, node_id: str) -> Optional[dict[str, Any]]:
        """
        An entity's attributes.

        Parameters
        ----------
        node_id
            The entity's name.

        Returns
        -------
        dict or None
            The node's attributes, with its label as `entity_id` and its `type` as
            `entity_type`, or `None` if there's no such node. The dict is a copy.
        """
        found = self._id(node_id)
        return None if found is None else self._node_data(found)

    async def get_edge(self, source_node_id: str, target_node_id: str) -> Optional[dict]:
        """
        A relation's attributes, either way round.

        Parameters
        ----------
        source_node_id, target_node_id
            The entities' names.

        Returns
        -------
        dict or None
            The edge's attributes, with its weight as `weight`, or `None` if no edge joins the
            two nodes. The dict is a copy.
        """
        edge_id = self._edge_id(source_node_id, target_node_id)
        return None if edge_id is None else self._edge_data(edge_id)

    async def get_node_edges(self, source_node_id: str) -> Optional[list[tuple[str, str]]]:
        """
        The relations of an entity.

        Parameters
        ----------
        source_node_id
            The entity's name.

        Returns
        -------
        list[tuple[str, str]] or None
            A `(source_node_id, neighbor)` pair for each of the node's neighbors (itself once,
            for a self-loop), in the order of the edges' IDs, or `None` if there's no such
            node.
        """
        found = self._id(source_node_id)
        if found is None:
            return None
        return [(source_node_id, label) for label in self._neighbor_labels(found)]

    async def get_nodes_batch(self, node_ids: list[str]) -> dict[str, dict]:
        """
        The attributes of several entities, as `get_node()` gives them.

        Parameters
        ----------
        node_ids
            The entities' names.

        Returns
        -------
        dict[str, dict]
            Each name's attributes, leaving out the names of no node.
        """
        found = {}
        for node_id in node_ids:
            data = await self.get_node(node_id)
            if data is not None:
                found[node_id] = data
        return found

    async def node_degrees_batch(self, node_ids: list[str]) -> dict[str, int]:
        """
        The degrees of several entities, as `node_degree()` gives them.

        Parameters
        ----------
        node_ids
            The entities' names.

        Returns
        -------
        dict[str, int]
            Each name's degree, with `0` for the names of no node.
        """
        return {node_id: await self.node_degree(node_id) for node_id in node_ids}

    async def edge_degrees_batch(
        self, edge_pairs: list[tuple[str, str]]
    ) -> dict[tuple[str, str], int]:
        """
        The degrees of several relations, as `edge_degree()` gives them.

        Parameters
        ----------
        edge_pairs
            The relations, as pairs of entities' names.

        Returns
        -------
        dict[tuple[str, str], int]
            Each pair's degree.
        """
        degrees = await self.node_degrees_batch(list({n for pair in edge_pairs for n in pair}))
        return {
            (source, target): degrees[source] + degrees[target] for source, target in edge_pairs
        }

    async def get_edges_batch(self, pairs: list[dict[str, str]]) -> dict[tuple[str, str], dict]:
        """
        The attributes of several relations, as `get_edge()` gives them.

        Parameters
        ----------
        pairs
            The relations, as dicts with the names of their ends in `"src"` and `"tgt"`.

        Returns
        -------
        dict[tuple[str, str], dict]
            Each `(src, tgt)` pair's attributes, leaving out the pairs no edge joins.
        """
        found = {}
        for pair in pairs:
            data = await self.get_edge(pair["src"], pair["tgt"])
            if data is not None:
                found[(pair["src"], pair["tgt"])] = data
        return found

    async def get_nodes_edges_batch(self, node_ids: list[str]) -> dict[str, list[tuple[str, str]]]:
        """
        The relations of several entities, as `get_node_edges()` gives them.

        Parameters
        ----------
        node_ids
            The entities' names.

        Returns
        -------
        dict[str, list[tuple[str, str]]]
            Each name's relations, with `[]` for the names of no node.
        """
        return {node_id: await self.get_node_edges(node_id) or [] for node_id in node_ids}

    async def has_nodes_batch(self, node_ids: list[str]) -> set[str]:
        """
        Which of several entities there are.

        Parameters
        ----------
        node_ids
            The entities' names.

        Returns
        -------
        set[str]
            The names of nodes in the graph.
        """
        return {node_id for node_id in node_ids if self._id(node_id) is not None}

    async def get_all_labels(self) -> list[str]:
        """
        The names of all the entities.

        Returns
        -------
        list[str]
            The labels of the nodes, sorted.
        """
        return sorted(self._graph._graph.get_all_labels().values())

    async def iter_labels(self, batch_size: int) -> AsyncIterator[list[str]]:
        """
        The names of all the entities, a batch at a time.

        Parameters
        ----------
        batch_size
            The most names in a batch.

        Yields
        ------
        list[str]
            The labels of the nodes, in the order of their IDs. The nodes are those in the
            graph when the iteration starts, less any deleted before their batch.

        Raises
        ------
        ValueError
            If `batch_size=` isn't positive.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        node_ids = sorted(self._graph.get_node_ids(limit=None))
        has_node_id = self._graph._graph.has_node_id
        for start in range(0, len(node_ids), batch_size):
            batch = [
                self._graph._node_label(n)
                for n in node_ids[start : start + batch_size]
                if has_node_id(n)
            ]
            if batch:
                yield batch

    async def get_popular_labels(self, limit: int = 300) -> list[str]:
        """
        The names of the entities with the most relations.

        Parameters
        ----------
        limit
            The most names to give. Default is `300`.

        Returns
        -------
        list[str]
            The labels of the nodes of highest degree, highest first, with ties in the order of
            the labels.
        """
        return [label for label, _ in self._ranked()[:limit]]

    async def search_labels(self, query: str, limit: int = 50) -> list[str]:
        """
        Find entities by name.

        A name matches when it has the query in it, ignoring case, and the matches are ranked
        as `NetworkXStorage` ranks them: the name itself first, then the names that start with
        the query, then the shorter names, with a name in which the query starts a word ahead
        of one of its length.

        Parameters
        ----------
        query
            The text to find.
        limit
            The most names to give. Default is `50`.

        Returns
        -------
        list[str]
            The matching labels, best first, and `[]` for a blank query.
        """
        wanted = query.lower().strip()
        if not wanted:
            return []
        matches = []
        for label in self._graph._graph.get_all_labels().values():
            lowered = label.lower()
            if wanted not in lowered:
                continue
            if lowered == wanted:
                score = 1000
            elif lowered.startswith(wanted):
                score = 500
            else:
                score = 100 - len(label)
                if f" {wanted}" in lowered or f"_{wanted}" in lowered:
                    score += 50
            matches.append((label, score))
        matches.sort(key=lambda match: (-match[1], match[0]))
        return [label for label, _ in matches[:limit]]

    async def get_knowledge_graph(
        self, node_label: str, max_depth: int = 3, max_nodes: Optional[int] = None
    ) -> KnowledgeGraph:
        """
        The subgraph around an entity, or of the most related entities, for LightRAG's graph
        view.

        From `node_label`, the subgraph takes the nodes within `max_depth` steps, a step at a
        time and the nodes of highest degree first, until it has `max_nodes`. With `"*"`, it
        takes the `max_nodes` nodes of highest degree. Either way, ties go in the order of the
        labels, as `NetworkXStorage` breaks them.

        Parameters
        ----------
        node_label
            The entity to start from, or `"*"` for the whole graph.
        max_depth
            The most steps from `node_label`. Default is `3`.
        max_nodes
            The most nodes, which is at most the `max_graph_nodes` of LightRAG's configuration
            (1,000 by default). Default is `None`, for `max_graph_nodes`.

        Returns
        -------
        KnowledgeGraph
            The nodes and the edges between them, as LightRAG's `KnowledgeGraphNode`s (each
            with its label as its id and its attributes, as `get_node()` gives them, as its
            properties) and `KnowledgeGraphEdge`s (each with the id `"<source>-<target>"`, the
            two labels in order, and its attributes as its properties), and `is_truncated`
            `True` if `max_nodes` left some out. An entity that isn't in the graph gives an
            empty one.
        """
        limit = self.global_config.get("max_graph_nodes", 1000)
        max_nodes = limit if max_nodes is None else min(max_nodes, limit)
        result = KnowledgeGraph()
        if node_label == "*":
            ranked = self._ranked()
            result.is_truncated = len(ranked) > max_nodes
            id_from_label = self._graph._graph.id_from_label
            kept = [id_from_label(label) for label, _ in ranked[:max_nodes]]
        else:
            start = self._id(node_label)
            if start is None:
                logger.warning(f"[{self.workspace}] Node {node_label} not found in the graph")
                return result
            kept, result.is_truncated = self._bfs(start, max_depth, max_nodes)
        graph = self._graph
        kept_set = set(kept)
        for node_id in sorted(kept):
            label = graph._node_label(node_id)
            result.nodes.append(
                KnowledgeGraphNode(id=label, labels=[label], properties=self._node_data(node_id))
            )
        seen = set()
        incident = graph._graph._incident_edges
        for edge_id in sorted(
            {e for n in kept for e, other in incident(n, "both") if other in kept_set}
        ):
            source, target = sorted(graph._edge_ends(edge_id))
            if f"{source}-{target}" in seen:
                continue
            seen.add(f"{source}-{target}")
            result.edges.append(
                KnowledgeGraphEdge(
                    id=f"{source}-{target}",
                    type="DIRECTED",
                    source=source,
                    target=target,
                    properties=self._edge_data(edge_id),
                )
            )
        return result

    async def get_all_nodes(self) -> list[dict]:
        """
        All the entities.

        Returns
        -------
        list[dict]
            The attributes of each node, as `get_node()` gives them, with its label as `id`, in
            the order of the nodes' IDs.
        """
        return [
            {**self._node_data(node_id), "id": self._graph._node_label(node_id)}
            for node_id in sorted(self._graph.get_node_ids(limit=None))
        ]

    async def get_all_edges(self) -> list[dict]:
        """
        All the relations.

        Returns
        -------
        list[dict]
            The attributes of each edge, as `get_edge()` gives them, with the labels of its ends
            as `source` and `target`, in the order of the edges' IDs.
        """
        return [self._edge_row(edge_id) for edge_id in sorted(self._graph.get_edge_ids(limit=None))]

    async def iter_edges(self, batch_size: int) -> AsyncIterator[list[dict]]:
        """
        All the relations, a batch at a time.

        Parameters
        ----------
        batch_size
            The most relations in a batch.

        Yields
        ------
        list[dict]
            The edges, as `get_all_edges()` gives them. The edges are those in the graph when
            the iteration starts, less any deleted before their batch.

        Raises
        ------
        ValueError
            If `batch_size=` isn't positive.
        """
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        edge_ids = sorted(self._graph.get_edge_ids(limit=None))
        has_edge_id = self._graph._graph.has_edge_id
        for start in range(0, len(edge_ids), batch_size):
            batch = [
                self._edge_row(e) for e in edge_ids[start : start + batch_size] if has_edge_id(e)
            ]
            if batch:
                yield batch

    # Changing the graph

    async def upsert_node(self, node_id: str, node_data: dict[str, Any]) -> None:
        """
        Add an entity, or update one.

        The entity is a node labeled `node_id`, with its `entity_type` as `type` and its other
        attributes as they are. A node already in the graph takes the new values and keeps its
        other attributes. The change is a step in the graph's step log.

        Parameters
        ----------
        node_id
            The entity's name.
        node_data
            Its attributes, as LightRAG gives them.

        Raises
        ------
        ValueError
            If an attribute's value isn't a string, a number or a boolean, `entity_id` isn't
            `node_id`, or there's a `type` or `label` attribute.
        """
        _upsert_knowledge(
            self._graph,
            [self._node_entry(node_id, node_data)],
            [],
            None,
            {},
            f"storage.upsert_node({node_id!r}, <dict>)",
        )

    async def upsert_nodes_batch(self, nodes: list[tuple[str, dict[str, Any]]]) -> None:
        """
        Add several entities, or update them, as `upsert_node()` does, in one step of the
        graph's step log.

        Parameters
        ----------
        nodes
            `(node_id, node_data)` pairs.
        """
        if nodes:
            _upsert_knowledge(
                self._graph,
                [self._node_entry(node_id, data) for node_id, data in nodes],
                [],
                None,
                {},
                "storage.upsert_nodes_batch(<list>)",
            )

    async def upsert_edge(
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, Any]
    ) -> None:
        """
        Add a relation, or update one.

        The relation is an edge between the two entities, which are added (without attributes)
        if they aren't in the graph, with its `weight` as the edge's weight and its other
        attributes as they are. An edge already between them, either way round, takes the new
        values and keeps its other attributes. The change is a step in the graph's step log.

        Parameters
        ----------
        source_node_id, target_node_id
            The entities' names.
        edge_data
            Its attributes, as LightRAG gives them.

        Raises
        ------
        ValueError
            If an attribute's value isn't a string, a number or a boolean, or there's a
            `source` or `target` attribute.
        TypeError
            If the weight isn't a number.
        """
        _upsert_knowledge(
            self._graph,
            [],
            [self._edge_entry(source_node_id, target_node_id, edge_data)],
            None,
            {},
            f"storage.upsert_edge({source_node_id!r}, {target_node_id!r}, <dict>)",
            key=(),
        )

    async def upsert_edges_batch(self, edges: list[tuple[str, str, dict[str, Any]]]) -> None:
        """
        Add several relations, or update them, as `upsert_edge()` does, in one step of the
        graph's step log.

        Parameters
        ----------
        edges
            `(source_node_id, target_node_id, edge_data)` triples.
        """
        if edges:
            _upsert_knowledge(
                self._graph,
                [],
                [self._edge_entry(source, target, data) for source, target, data in edges],
                None,
                {},
                "storage.upsert_edges_batch(<list>)",
                key=(),
            )

    async def delete_node(self, node_id: str) -> None:
        """
        Delete an entity, with its relations, in a step of the graph's step log.

        An entity that isn't in the graph is logged as a warning, as `NetworkXStorage` logs
        it.

        Parameters
        ----------
        node_id
            The entity's name.
        """
        found = self._id(node_id)
        if found is None:
            logger.warning(f"[{self.workspace}] Node {node_id} not found in the graph for deletion")
            return
        self._delete("storage.delete_node", [found], [])

    async def remove_nodes(self, nodes: list[str]) -> None:
        """
        Delete several entities, with their relations, in one step of the graph's step log.

        Parameters
        ----------
        nodes
            The entities' names. Those that aren't in the graph are skipped.
        """
        found = [self._id(node_id) for node_id in dict.fromkeys(nodes)]
        self._delete("storage.remove_nodes", [n for n in found if n is not None], [])

    async def remove_edges(self, edges: list[tuple[str, str]]) -> None:
        """
        Delete several relations, in one step of the graph's step log.

        Parameters
        ----------
        edges
            The relations, as pairs of entities' names, either way round. Every edge between
            two nodes is deleted, and pairs no edge joins are skipped.
        """
        cut: dict[int, None] = {}
        for source, target in edges:
            ends = self._id(source), self._id(target)
            if None not in ends:
                cut.update(dict.fromkeys(sorted(self._graph._graph.find_edge_ids(*ends))))
        self._delete("storage.remove_edges", [], list(cut))

    # Saving the graph

    async def index_done_callback(self) -> bool:
        """
        Save the graph, as LightRAG asks once it has inserted a batch of documents.

        The graph is written with `to_parquet()` to `nodes_file` and `edges_file`, each first
        to a file beside it, which then takes its place, so that a write that fails doesn't
        leave a file half written.

        Returns
        -------
        bool
            `True`, as the graph is saved.
        """
        written = [f"{self.nodes_file}.tmp", f"{self.edges_file}.tmp"]
        try:
            to_parquet(self._graph, *written)
            for temporary, final in zip(written, [self.nodes_file, self.edges_file]):
                os.replace(temporary, final)
        finally:
            for temporary in written:
                if os.path.exists(temporary):
                    os.remove(temporary)
        logger.debug(
            f"[{self.workspace}] Saved the graph, with {self._graph.count_nodes()} nodes and "
            f"{self._graph.count_edges()} edges, to {self.nodes_file} and {self.edges_file}"
        )
        return True

    async def drop(self) -> dict[str, str]:
        """
        Delete the graph: its files, and everything in it.

        `graph` is then a new, empty graph.

        Returns
        -------
        dict[str, str]
            `{"status": "success", "message": "data dropped"}`, or `{"status": "error",
            "message": ...}` with the error if a file couldn't be deleted.
        """
        try:
            for path in (self.nodes_file, self.edges_file):
                if os.path.exists(path):
                    os.remove(path)
        except OSError as error:
            logger.error(f"[{self.workspace}] Error dropping the graph's files: {error}")
            return {"status": "error", "message": str(error)}
        self._graph = Graph(directed=False, weighted=True)
        return {"status": "success", "message": "data dropped"}

    # Helpers

    def _load(self) -> Graph:
        """The graph saved in the working directory, or a new one."""
        nodes, edges = (
            p if os.path.exists(p) else None for p in (self.nodes_file, self.edges_file)
        )
        if nodes is None and edges is None:
            return Graph(directed=False, weighted=True)
        graph = from_parquet(nodes, edges, directed=False, weighted=True)
        logger.debug(
            f"[{self.workspace}] Loaded a graph with {graph.count_nodes()} nodes and "
            f"{graph.count_edges()} edges from {self.nodes_file}"
        )
        return graph

    def _id(self, label: str) -> Optional[int]:
        """The ID of the node labeled `label`, or `None`."""
        core = self._graph._graph
        return core.id_from_label(label) if core.has_node_label(label) else None

    def _edge_id(self, source: str, target: str) -> Optional[int]:
        """The lowest ID of an edge between the nodes labeled `source` and `target`, or
        `None`."""
        ends = self._id(source), self._id(target)
        if None in ends:
            return None
        return min(self._graph._graph.find_edge_ids(*ends), default=None)

    def _neighbor_labels(self, node_id: int) -> list[str]:
        """The labels of a node's neighbors, each once, in the order of the edges' IDs."""
        others = dict.fromkeys(
            other for _, other in sorted(self._graph._graph._incident_edges(node_id, "both"))
        )
        return [self._graph._node_label(other) for other in others]

    def _node_data(self, node_id: int) -> dict[str, Any]:
        """A node's attributes as LightRAG reads them."""
        data: dict[str, Any] = {_ENTITY_ID: self._graph._node_label(node_id)}
        for key, value in (self._graph.get_node(node_id).attributes or {}).items():
            data[_ENTITY_TYPE if key == _TYPE else key] = value
        return data

    def _edge_data(self, edge_id: int) -> dict[str, Any]:
        """An edge's attributes as LightRAG reads them."""
        edge = self._graph.get_edge(edge_id)
        data = dict(edge.attributes or {})
        if edge.weight is not None:
            data["weight"] = edge.weight
        return data

    def _edge_row(self, edge_id: int) -> dict[str, Any]:
        """An edge as `get_all_edges()` gives it."""
        source, target = self._graph._edge_ends(edge_id)
        return {**self._edge_data(edge_id), "source": source, "target": target}

    def _ranked(self) -> list[tuple[str, int]]:
        """Every node's label and degree, by degree (highest first) and then label."""
        degree = self._graph._graph.degree
        ranked = [
            (label, degree(node_id))
            for node_id, label in self._graph._graph.get_all_labels().items()
        ]
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked

    def _bfs(self, start: int, max_depth: int, max_nodes: int) -> tuple[list[int], bool]:
        """
        The nodes within `max_depth` steps of `start`, a step at a time and the nodes of
        highest degree first (then by label), up to `max_nodes`, and whether `max_nodes` left
        some out, as `NetworkXStorage.get_knowledge_graph()` finds them.
        """
        core = self._graph._graph
        label = self._graph._node_label

        def neighbors(node_id: int) -> list[int]:
            return list(
                dict.fromkeys(other for _, other in sorted(core._incident_edges(node_id, "both")))
            )

        found: list[int] = []
        visited: set[int] = set()
        queue = deque([(start, 0, core.degree(start))])
        # Whether a node at `max_depth` had a neighbor not yet visited, and whether `max_nodes`
        # stopped the search partway through a level
        beyond_depth = False
        level_left_over = False
        while queue and len(found) < max_nodes:
            depth = queue[0][1]
            level = []
            while queue and queue[0][1] == depth:
                level.append(queue.popleft())
            level.sort(key=lambda item: (-item[2], label(item[0])))
            for index, (node_id, node_depth, _) in enumerate(level):
                if node_id not in visited:
                    visited.add(node_id)
                    found.append(node_id)
                    unvisited = [n for n in neighbors(node_id) if n not in visited]
                    if node_depth < max_depth:
                        queue.extend((n, node_depth + 1, core.degree(n)) for n in unvisited)
                    elif unvisited:
                        beyond_depth = True
                if len(found) >= max_nodes:
                    level_left_over = any(n not in visited for n, _, _ in level[index + 1 :])
                    break
        truncated = len(found) >= max_nodes and (
            level_left_over or beyond_depth or any(n not in visited for n, _, _ in queue)
        )
        return found, truncated

    def _node_entry(self, node_id: str, node_data: dict[str, Any]) -> tuple[str, dict]:
        """A node to upsert, as `(label, attributes)`, with `entity_type` as `type`."""
        context = f"[{self.workspace}] node `{node_id}`"
        _check_values(node_data, context)
        attrs = dict(node_data)
        if _TYPE in attrs:
            raise ValueError(
                f"{context}: a node's `type` attribute holds its `entity_type`, so it can't "
                "have one of its own"
            )
        if _ENTITY_ID in attrs:
            if attrs.pop(_ENTITY_ID) != node_id:
                raise ValueError(f"{context}: its `entity_id` has to be its name")
        if _ENTITY_TYPE in attrs:
            attrs[_TYPE] = attrs.pop(_ENTITY_TYPE)
        return node_id, attrs

    def _edge_entry(self, source: str, target: str, edge_data: dict[str, Any]) -> tuple:
        """An edge to upsert, as `_upsert_knowledge()` takes it."""
        _check_values(edge_data, f"[{self.workspace}] edge `{source}`~`{target}`")
        return source, target, None, dict(edge_data)

    def _delete(self, method: str, node_ids: list[int], edge_ids: list[int]) -> None:
        """Delete edges and nodes by ID, in one step of the step log, which lists the nodes'
        edges too."""
        if not node_ids and not edge_ids:
            return
        graph = self._graph
        incident = graph._graph._incident_edges
        edge_ids = list(
            dict.fromkeys(
                [*edge_ids, *sorted({e for n in node_ids for e, _ in incident(n, "both")})]
            )
        )
        edges_removed = [graph._edge_ends(edge_id) for edge_id in edge_ids]
        labels = [graph._node_label(node_id) for node_id in node_ids]
        with graph._no_recording():
            for edge_id in edge_ids:
                graph.delete_edge_by_id(edge_id)
            for node_id in node_ids:
                graph.delete_node(node_id)
        if graph._recording_depth == 0:
            code = "; ".join(
                [f"G.delete_edge_by_id({edge_id})" for edge_id in edge_ids]
                + [f"G.delete_node({label!r})" for label in labels]
            )
            graph._record_step(
                KIND_REMOVE,
                method,
                code,
                delta=StepDelta(nodes_removed=labels, edges_removed=edges_removed),
            )


def _check_values(data: dict[str, Any], context: str) -> None:
    """Raise a `ValueError` for an attribute whose value isn't a string, a number or a
    boolean, as LightRAG's are, or is an integer too large for Parquet's 64 bits."""
    for key, value in data.items():
        if not isinstance(value, (str, int, float, bool)):
            raise ValueError(
                f"{context}: attribute {key!r} must be a string, a number or a boolean; got "
                f"{type(value).__name__}"
            )
        if isinstance(value, int) and not -(2**63) <= value < 2**63:
            raise ValueError(f"{context}: attribute {key!r} is too large an integer to save")
