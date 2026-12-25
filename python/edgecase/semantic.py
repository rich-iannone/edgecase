"""
The semantic similarity of the terms of an ontology, and of the items annotated to them.

`Graph.term_similarity()` measures how alike two terms are by what they have above them in
common: by the information content of their most informative common ancestor (the measures of
Resnik, Lin, Jiang and Conrath, and Schlicker), by the depth of their deepest common ancestor
(Wu and Palmer's) or by the weighted edges up to their common ancestors (Wang's).
`Graph.item_similarity()` combines those of two items' terms, such as two genes', into one. The
information content is `Graph.information_content()`'s.
"""

from __future__ import annotations

import heapq
import math
from typing import Any, Iterable, Optional, Union

import polars as pl

from edgecase._arguments import check_module
from edgecase.annotations import _alternates, _closure, _contents, _pairs, _parents, _rels

__all__: list[str] = []

_METHODS = ("resnik", "lin", "jiang_conrath", "schlicker", "wu_palmer", "wang")

# The measures by information content, which need annotations
_BY_CONTENT = {"resnik", "lin", "jiang_conrath", "schlicker"}

_COMBINES = ("bma", "max", "avg", "rcmax")

# Wang's weights of the edges, as GOSemSim has them, and that of any other relationship
_WEIGHTS = {"EXTENDS": 0.8, "part_of": 0.6}
_OTHER_WEIGHT = 0.7

_Rel = Union[str, Iterable[str], None]


def _choice(name: str, value: Any, choices: tuple) -> None:
    if not isinstance(value, str) or value not in choices:
        listed = ", ".join(repr(c) for c in choices)
        raise ValueError(f"{name}= should be one of {listed}, not {value!r}")


def _listed(values: Any) -> list:
    """A term or an item, or a list of them, as a list."""
    if isinstance(values, (str, int)):
        return [values]
    return list(values)


def _content(graph: Any, annotations: Any, rel: _Rel) -> dict[int, Optional[float]]:
    """Each node's information content, from annotations or from the table that
    `information_content()` gives."""
    if (
        isinstance(annotations, pl.DataFrame)
        and "information_content" in annotations.columns
        and "item" not in annotations.columns
    ):
        if "term" not in annotations.columns:
            raise ValueError(
                "The table of information content has no 'term' column; it needs the term and "
                "information_content columns that information_content() gives"
            )
        found: dict[int, Optional[float]] = {}
        alternates = None
        for term, value in annotations.select("term", "information_content").iter_rows():
            if term is None:
                continue
            node, alternates = _node(graph, term, alternates)
            if node is not None:
                found[node] = value
        return found
    return {node: content for node, _, _, content in _contents(graph, annotations, rel)}


def _node(graph: Any, term: Any, alternates: Optional[dict]) -> tuple[Optional[int], Any]:
    """The node ID of a term (a label, an `alt_id` or a node ID), or `None`, with the
    `alt_id`s once they're looked up."""
    if isinstance(term, bool) or not isinstance(term, (str, int)):
        raise TypeError(f"A term should be a string label or an integer node ID, not {term!r}")
    if isinstance(term, int):
        return (term if graph._graph.has_node_id(term) else None), alternates
    try:
        return graph._graph.id_from_label(term), alternates
    except Exception:
        if alternates is None:
            alternates = _alternates(graph)
        return alternates.get(term), alternates


def _nodes(graph: Any, terms: list) -> list[int]:
    nodes, alternates = [], None
    for term in terms:
        node, alternates = _node(graph, term, alternates)
        if node is None:
            raise ValueError(f"The graph has no term {term!r}")
        nodes.append(node)
    return nodes


def _weights(weights: Optional[dict]) -> dict:
    if weights is None:
        return dict(_WEIGHTS)
    if not isinstance(weights, dict):
        raise TypeError(
            f"weights= should be a dict of each relationship's weight, not {type(weights).__name__}"
        )
    for rel, weight in weights.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0 < weight <= 1:
            raise ValueError(
                f"weights= should give each relationship a weight above 0 and at most 1, not "
                f"{weight!r} for {rel!r}"
            )
    return {**_WEIGHTS, **weights}


def _weighted(graph: Any, rels: Optional[set], weights: dict) -> dict[int, dict[int, float]]:
    """The terms above each term, by the edges whose `rel` is in `rels`, each with the weight of
    its edge (the greatest, for two edges)."""
    edges = graph.get_edge_df()
    if edges.height == 0:
        return {}
    if "rel" not in edges.columns:
        if rels is not None:
            return {}
        edges = edges.with_columns(rel=pl.lit(None, dtype=pl.String))
    elif rels is not None:
        edges = edges.filter(pl.col("rel").is_in(sorted(rels)))
    found: dict[int, dict[int, float]] = {}
    for source, target, rel in edges.select("source", "target", "rel").iter_rows():
        if source != target:
            weight = weights.get(rel, _OTHER_WEIGHT)
            above = found.setdefault(source, {})
            above[target] = max(above.get(target, 0.0), weight)
    return found


class _Measure:
    """A measure of the similarity of two terms, by their node IDs, over a graph."""

    def __init__(
        self,
        graph: Any,
        method: str,
        annotations: Any,
        rel: _Rel,
        weights: Optional[dict],
    ) -> None:
        _choice("method", method, _METHODS)
        if weights is not None and method != "wang":
            raise ValueError(f"weights= are the edges' weights of method='wang', not {method!r}")
        rels = _rels(rel)
        self.method = method
        self.parents = _parents(graph, rels)
        self.cache: dict[int, set[int]] = {}
        self.scores: dict[tuple[int, int], Optional[float]] = {}
        if method in _BY_CONTENT:
            if annotations is None:
                raise ValueError(
                    f"method={method!r} measures by information content, from annotations= (or "
                    "the table that information_content() gives)"
                )
            self.content = _content(graph, annotations, rel)
            if method == "jiang_conrath":
                # The largest information content of the terms under each set of roots
                self.largest: dict[frozenset, float] = {}
                for node, value in self.content.items():
                    if value is not None:
                        roots = self._roots(node)
                        self.largest[roots] = max(self.largest.get(roots, 0.0), value)
        elif method == "wu_palmer":
            self.depths: dict[int, int] = {}
        else:
            self.weighted = _weighted(graph, rels, _weights(weights))
            self.values: dict[int, dict[int, float]] = {}

    def __call__(self, a: int, b: int) -> Optional[float]:
        key = (a, b) if a <= b else (b, a)
        if key not in self.scores:
            self.scores[key] = self._score(*key)
        return self.scores[key]

    def _roots(self, node: int) -> frozenset:
        parents = self.parents
        return frozenset(t for t in _closure(node, parents, self.cache) if not parents.get(t))

    def _score(self, a: int, b: int) -> Optional[float]:
        if self.method == "wang":
            return self._wang(a, b)
        common = _closure(a, self.parents, self.cache) & _closure(b, self.parents, self.cache)
        if not common:
            return None
        if self.method == "wu_palmer":
            depth_a, depth_b = self._depth(a), self._depth(b)
            # Around a cycle a term can be deeper than one below it, and no deeper counts
            deepest = min(max(self._depth(t) for t in common), depth_a, depth_b)
            return 2 * deepest / (depth_a + depth_b)
        content = self.content
        ic_a, ic_b = content.get(a), content.get(b)
        if ic_a is None or ic_b is None:
            return None
        known = [(content[t], t) for t in common if content.get(t) is not None]
        if not known:
            return None
        mica, ancestor = max(known)
        if self.method == "resnik":
            return mica
        if self.method == "jiang_conrath":
            if a == b:
                return 1.0
            largest = self.largest.get(self._roots(ancestor), 0.0)
            distance = max(ic_a + ic_b - 2 * mica, 0.0)
            return 1 - min(1.0, distance / largest) if largest > 0 else 1.0
        if a == b:
            lin = 1.0
        else:
            lin = 2 * mica / (ic_a + ic_b) if ic_a + ic_b > 0 else 0.0
        if self.method == "lin":
            return lin
        # Schlicker's: Lin's, by one less the frequency of the common ancestor
        return lin * (1 - math.exp(-mica))

    def _depth(self, term: int) -> int:
        """The terms on the longest path from `term` up to a root, the two included."""
        depths, parents = self.depths, self.parents
        if term in depths:
            return depths[term]
        stack = [(term, iter(parents.get(term, ())))]
        visiting = {term}
        while stack:
            node, above = stack[-1]
            for parent in above:
                if parent not in depths and parent not in visiting:
                    visiting.add(parent)
                    stack.append((parent, iter(parents.get(parent, ()))))
                    break
            else:
                stack.pop()
                visiting.discard(node)
                # A parent still being visited is around a cycle, and left out
                depths[node] = 1 + max(
                    (depths[p] for p in parents.get(node, ()) if p in depths), default=0
                )
        return depths[term]

    def _semantic_values(self, term: int) -> dict[int, float]:
        """Wang's S-values of the term and the terms above it: the greatest product of the
        weights of the edges along a path up to each."""
        if term in self.values:
            return self.values[term]
        values = {term: 1.0}
        heap = [(-1.0, term)]
        done: set[int] = set()
        while heap:
            negative, node = heapq.heappop(heap)
            if node in done:
                continue
            done.add(node)
            for parent, weight in self.weighted.get(node, {}).items():
                value = -negative * weight
                if parent not in done and value > values.get(parent, 0.0):
                    values[parent] = value
                    heapq.heappush(heap, (-value, parent))
        self.values[term] = values
        return values

    def _wang(self, a: int, b: int) -> Optional[float]:
        values_a, values_b = self._semantic_values(a), self._semantic_values(b)
        common = values_a.keys() & values_b.keys()
        if not common:
            return None
        if a == b:
            return 1.0
        shared = sum(values_a[t] + values_b[t] for t in common)
        return shared / (sum(values_a.values()) + sum(values_b.values()))


def _term_similarity(
    graph: Any,
    terms: Any,
    others: Any,
    annotations: Any,
    method: str,
    rel: _Rel,
    weights: Optional[dict],
) -> pl.DataFrame:
    measure = _Measure(graph, method, annotations, rel, weights)
    firsts = _nodes(graph, _listed(terms))
    seconds = firsts if others is None else _nodes(graph, _listed(others))
    labels = {node: graph.get_label_from_id(node) for node in {*firsts, *seconds}}
    rows = [(labels[a], labels[b], measure(a, b)) for a in firsts for b in seconds]
    return pl.DataFrame(
        rows,
        schema={"term1": pl.String, "term2": pl.String, "similarity": pl.Float64},
        orient="row",
    )


def _combine(scores: list[list[Optional[float]]], combine: str) -> Optional[float]:
    """Two items' similarity, from that of each term of the one (a row) to each of the other's
    (a column), leaving out the nulls."""
    rows = [[v for v in row if v is not None] for row in scores]
    columns = [[v for v in column if v is not None] for column in zip(*scores)]
    row_best = [max(row) for row in rows if row]
    column_best = [max(column) for column in columns if column]
    if not row_best:
        return None
    if combine == "max":
        return max(row_best)
    if combine == "avg":
        values = [v for row in rows for v in row]
        return sum(values) / len(values)
    if combine == "rcmax":
        return max(sum(row_best) / len(row_best), sum(column_best) / len(column_best))
    # The best-match average
    return (sum(row_best) + sum(column_best)) / (len(row_best) + len(column_best))


def _item_similarity(
    graph: Any,
    items: Any,
    annotations: Any,
    others: Any,
    method: str,
    combine: str,
    rel: _Rel,
    weights: Optional[dict],
) -> pl.DataFrame:
    _choice("method", method, _METHODS)
    _choice("combine", combine, _COMBINES)
    pairs, nodes, dtype = _pairs(graph, annotations)
    own: dict[Any, dict[int, None]] = {}
    for item, node in zip(pairs, nodes):
        own.setdefault(item, {})[node] = None
    # The annotations again, by node ID, so that a term the graph lacks isn't warned of twice
    by_node = {item: list(terms) for item, terms in own.items()}
    measure = _Measure(graph, method, by_node if method in _BY_CONTENT else None, rel, weights)
    firsts = _listed(items)
    seconds = firsts if others is None else _listed(others)
    rows = []
    for a in firsts:
        for b in seconds:
            terms_a, terms_b = own.get(a), own.get(b)
            if not terms_a or not terms_b:
                rows.append((a, b, None))
                continue
            scores = [[measure(s, t) for t in terms_b] for s in terms_a]
            rows.append((a, b, _combine(scores, combine)))
    if dtype is None or dtype == pl.Null:
        dtype = pl.Series([a for a, _, _ in rows], strict=False).dtype
        if dtype == pl.Null:
            dtype = pl.String
    return pl.DataFrame(
        rows,
        schema={"item1": dtype, "item2": dtype, "similarity": pl.Float64},
        orient="row",
    )


check_module(__name__)
