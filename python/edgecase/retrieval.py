"""The part of a graph that a question is about: the `Retrieval` that `Graph.retrieve()`
returns."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional, Union

import polars as pl

from edgecase import context as _context
from edgecase._arguments import check_arguments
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
    - `reports`: with `method="community"` and `reports=`, a table of the reports on the seeds'
      communities, with their `community`, `title`, `full_content` and `score` (the
      community's share of the seed scores), best first. Otherwise `None`.

    `to_context()` writes the retrieval as text for a language model's prompt, in the order of
    its ranking, so a token budget leaves out the nodes ranked last. The reports, if any, come
    first, as GraphRAG's local search writes them.

    See Also
    --------
    Graph.retrieve : Gather the part of the graph around some nodes, as a `Retrieval`.
    Graph.find_nodes : Find the nodes a question names, to start from.
    Context : The text that `to_context()` returns, with the nodes and edges it holds.

    Examples
    --------
    Bob Cratchit's part of a few people of *A Christmas Carol*, with a budget of three nodes:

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

    The nodes, ranked. Bob Cratchit is the seed, and Scrooge, his employer, and Tiny Tim, his
    son, are a hop from him, scored lower:

    ```{python}
    found.nodes
    ```

    The text they make for a prompt has each edge's `rel`:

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
    reports: Optional[pl.DataFrame]

    def __init__(
        self,
        graph: "Graph",
        nodes: pl.DataFrame,
        edges: pl.DataFrame,
        method: str,
        seeds: list[int],
        dropped_nodes: list[int],
        dropped_edges: list[int],
        reports: Optional[pl.DataFrame] = None,
    ) -> None:
        self.graph = graph
        self.nodes = nodes
        self.edges = edges
        self.method = method
        self.seeds = list(seeds)
        self.dropped_nodes = list(dropped_nodes)
        self.dropped_edges = list(dropped_edges)
        self.reports = reports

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

        The `reports`, if any, come first, best first, as a `-----Reports-----` table of `id`
        (the community), `title` and `content`, as GraphRAG's local search writes them (and in
        the other formats as `Graph.community_context()` writes them). Within `max_tokens=`,
        they go in before any node, so a budget too small for them all keeps the best and no
        nodes.
        """
        reports = []
        if self.reports is not None:
            reports = [
                _context.Report(community, title, content)
                for community, title, content in self.reports.select(
                    "community", "title", "full_content"
                ).iter_rows()
            ]
        return self.graph._write_context(
            format,
            max_tokens,
            node_attrs,
            edge_attrs,
            "degree",
            count_tokens,
            order=(self.nodes["id"].to_list(), self.edges["id"].to_list()),
            reports=reports,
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
        if self.reports is not None:
            parts.append(count(self.reports.height, "report"))
        dropped = []
        if self.dropped_nodes:
            dropped.append(count(len(self.dropped_nodes), "node"))
        if self.dropped_edges:
            dropped.append(count(len(self.dropped_edges), "edge"))
        if dropped:
            parts.append(f"dropped {' and '.join(dropped)}")
        return f"Retrieval({', '.join(parts)})"


check_arguments(Retrieval)
