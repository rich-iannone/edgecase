"""The part of a graph that a question is about: the `Retrieval` that `Graph.retrieve()`
returns."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional, Union

import polars as pl

from edgecase.context import Context

if TYPE_CHECKING:
    from edgecase.graph import Graph

__all__ = ["Retrieval"]


class Retrieval:
    """
    The part of a graph that `Graph.retrieve()` gathered for a question, ranked.

    `retrieve()` starts from the nodes a question is about (the seeds) and gathers the nodes and
    edges around them, within its budget of `max_nodes=` and `max_edges=`. A `Retrieval` holds
    what it gathered, best first, and what the budget left out:

    - `graph`: the nodes and edges gathered, as a new `Graph`, each keeping its ID, label,
      weight and attributes.
    - `nodes`: a table of the nodes, ranked, with their `id`, `label`, `score` and the `reason`
      each is there: `"seed"`, `"1 hop"`, `"2 hops"`, `"pagerank"`, `"connects"`,
      `"on a path"` or `"community 3"`, say.
    - `edges`: a table of the edges, ranked, with their `id`, `source` and `target` (node IDs)
      and `score`.
    - `method`: the method that gathered them, and `seeds`, the IDs of the seeds.
    - `dropped_nodes` and `dropped_edges`: the IDs of the nodes and edges the budget left out,
      best first, and `truncated`, whether it left out any.

    `to_context()` writes the retrieval as text for a language model's prompt, in the order of
    its ranking, so a token budget leaves out the nodes ranked last.

    Examples
    --------
    ```{python}
    import edgecase as ec

    carol = ec.Graph(directed=True).add_edges(
        [
            ("Bob Cratchit", "Scrooge", {"rel": "WORKS_FOR"}),
            ("Tiny Tim", "Bob Cratchit", {"rel": "SON_OF"}),
            ("Fred", "Scrooge", {"rel": "NEPHEW_OF"}),
            ("Marley", "Scrooge", {"rel": "PARTNER_OF"}),
        ],
        auto_create_nodes=True,
    )
    found = carol.retrieve("Bob Cratchit", max_nodes=3)
    found
    ```

    The nodes, ranked, and the text they make for a prompt:

    ```{python}
    found.nodes
    ```

    ```{python}
    print(found.to_context("triples"))
    ```

    The budget of three nodes left out the two that are two hops from Bob Cratchit:

    ```{python}
    [carol.get_label_from_id(n) for n in found.dropped_nodes]
    ```
    """

    graph: "Graph"
    nodes: pl.DataFrame
    edges: pl.DataFrame
    method: str
    seeds: list[int]
    dropped_nodes: list[int]
    dropped_edges: list[int]

    def __init__(
        self,
        graph: "Graph",
        nodes: pl.DataFrame,
        edges: pl.DataFrame,
        method: str,
        seeds: list[int],
        dropped_nodes: list[int],
        dropped_edges: list[int],
    ) -> None:
        self.graph = graph
        self.nodes = nodes
        self.edges = edges
        self.method = method
        self.seeds = list(seeds)
        self.dropped_nodes = list(dropped_nodes)
        self.dropped_edges = list(dropped_edges)

    @property
    def truncated(self) -> bool:
        """Whether `max_nodes=` or `max_edges=` left out any nodes or edges."""
        return bool(self.dropped_nodes or self.dropped_edges)

    def to_context(
        self,
        format: str = "tables",
        max_tokens: Optional[int] = None,
        node_attrs: Union[str, list[str], None] = None,
        edge_attrs: Union[str, list[str], None] = None,
        count_tokens: Optional[Callable[[str], int]] = None,
    ) -> Context:
        """
        Write the retrieval as text for a language model's prompt.

        This is `Graph.to_context()` on the retrieval's graph, with its nodes and edges in the
        retrieval's order (best first) instead of by degree, so `max_tokens=` leaves out the
        nodes ranked last. The rank column is still each node's number of relationships in the
        retrieval's graph. The parameters are `to_context()`'s.
        """
        return self.graph._write_context(
            format,
            max_tokens,
            node_attrs,
            edge_attrs,
            "degree",
            count_tokens,
            order=(self.nodes["id"].to_list(), self.edges["id"].to_list()),
        )

    def __repr__(self) -> str:
        def count(n: int, what: str) -> str:
            return f"{n} {what}{'' if n == 1 else 's'}"

        parts = [
            f"method={self.method!r}",
            count(len(self.seeds), "seed"),
            count(self.nodes.height, "node"),
            count(self.edges.height, "edge"),
        ]
        dropped = []
        if self.dropped_nodes:
            dropped.append(count(len(self.dropped_nodes), "node"))
        if self.dropped_edges:
            dropped.append(count(len(self.dropped_edges), "edge"))
        if dropped:
            parts.append(f"dropped {' and '.join(dropped)}")
        return f"Retrieval({', '.join(parts)})"
