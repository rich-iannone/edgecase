"""
Term enrichment over an ontology's annotations, and the mapping of annotations to a slim.

`Graph.term_enrichment()` asks which terms a study set of items, such as the genes a screen
finds, is annotated to more often than a population of items would be by chance: for each term,
a hypergeometric test of the study's items under it, after the true-path rule, with a correction
for the many terms tested. `Graph.map_to_slim()` maps annotations to the terms of a slim, a
small set of broad terms (such as the generic GO slim that `go_slim()` gives), for a summary of
what a set of items is about.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Iterable, Optional, Union

import polars as pl

from edgecase._arguments import check_module, user_stacklevel
from edgecase.annotations import _closure, _labels, _pairs, _parents, _propagated, _rels
from edgecase.semantic import _choice, _listed, _node

__all__: list[str] = []

_ALTERNATIVES = ("greater", "less", "two-sided")
_CORRECTIONS = ("fdr", "bonferroni", "holm")

# A probability within this of the observed one counts as equal in the two-sided test, as R's
# fisher.test() has it
_TIES = 1e-7

_Rel = Union[str, Iterable[str], None]


def _log_choose(a: int, b: int) -> float:
    return math.lgamma(a + 1) - math.lgamma(b + 1) - math.lgamma(a - b + 1)


def _log_pmf(i: int, K: int, n: int, N: int) -> float:
    """The log of the hypergeometric probability of `i` of the `n` drawn being of the `K`."""
    return _log_choose(K, i) + _log_choose(N - K, n - i) - _log_choose(N, n)


def _tail(k: int, K: int, n: int, N: int, up: bool) -> float:
    """P(X ≥ k) if `up`, else P(X ≤ k), for `k` past the mode in that direction, where the
    probabilities only fall: each from the one before, until the rest are too small to count."""
    low, high = max(0, n - (N - K)), min(K, n)
    if k < low or k > high:
        return 0.0
    term = total = 1.0
    i = k
    while i < high if up else i > low:
        if up:
            term *= (K - i) * (n - i) / ((i + 1) * (N - K - n + i + 1))
            i += 1
        else:
            term *= i * (N - K - n + i) / ((K - i + 1) * (n - i + 1))
            i -= 1
        total += term
        if term < total * 1e-17:
            break
    return math.exp(_log_pmf(k, K, n, N)) * total


def _p_value(k: int, K: int, n: int, N: int, alternative: str) -> float:
    """The hypergeometric test of `k` of the `n` study items being among the `K` of `N`."""
    low, high = max(0, n - (N - K)), min(K, n)
    mode = (n + 1) * (K + 1) // (N + 2)
    if alternative == "greater":
        if k <= low:
            return 1.0
        p = _tail(k, K, n, N, True) if k > mode else 1 - _tail(k - 1, K, n, N, False)
    elif alternative == "less":
        if k >= high:
            return 1.0
        p = _tail(k, K, n, N, False) if k < mode else 1 - _tail(k + 1, K, n, N, True)
    else:
        # Fisher's: the probability of every count no more likely than the one observed
        observed = _log_pmf(k, K, n, N)
        bound = observed + math.log1p(_TIES)
        if _log_pmf(mode, K, n, N) <= bound:
            return 1.0
        if k < mode:
            near, far, up = _tail(k, K, n, N, False), (mode, high), True
        else:
            near, far, up = _tail(k, K, n, N, True), (low, mode), False
        # The first count past the mode, the other way, as unlikely as the observed one
        start, stop = far
        if up:
            if _log_pmf(high, K, n, N) > bound:
                return min(near, 1.0)
            while start < stop:
                middle = (start + stop) // 2
                if _log_pmf(middle, K, n, N) <= bound:
                    stop = middle
                else:
                    start = middle + 1
        else:
            if _log_pmf(low, K, n, N) > bound:
                return min(near, 1.0)
            while start < stop:
                middle = (start + stop + 1) // 2
                if _log_pmf(middle, K, n, N) <= bound:
                    start = middle
                else:
                    stop = middle - 1
        p = near + _tail(start, K, n, N, up)
    return min(max(p, 0.0), 1.0)


def _adjusted(values: list[float], correction: Optional[str]) -> list[float]:
    """The p-values, corrected for testing them all."""
    m = len(values)
    if correction is None or m == 0:
        return list(values)
    if correction == "bonferroni":
        return [min(1.0, p * m) for p in values]
    order = sorted(range(m), key=lambda i: values[i])
    found = [0.0] * m
    if correction == "holm":
        best = 0.0
        for rank, i in enumerate(order):
            best = max(best, min(1.0, (m - rank) * values[i]))
            found[i] = best
        return found
    # Benjamini and Hochberg's, from the largest p-value down
    best = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        best = min(best, values[i] * m / (rank + 1))
        found[i] = best
    return found


def _term_enrichment(
    graph: Any,
    study: Any,
    annotations: Any,
    population: Any,
    alternative: str,
    correction: Optional[str],
    rel: _Rel,
) -> pl.DataFrame:
    _choice("alternative", alternative, _ALTERNATIVES)
    if correction is not None:
        _choice("correction", correction, _CORRECTIONS)
    table, parents, cache = _propagated(graph, annotations, rel)
    annotated = set(table["item"].to_list())
    if population is None:
        members = annotated
    else:
        members = set(_listed(population))
        table = table.filter(pl.col("item").is_in(list(members)))
        members &= annotated
    studied = list(dict.fromkeys(_listed(study)))
    outside = [item for item in studied if item not in members]
    if outside:
        count = len(outside)
        where = "annotations" if population is None else "population"
        warnings.warn(
            f"{count} study item{'s' if count != 1 else ''} (such as {outside[0]!r}) "
            f"{'aren' if count != 1 else 'isn'}'t in the {where}, and "
            f"{'are' if count != 1 else 'is'} left out",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    chosen = set(studied) & members
    table = table.with_columns(studied=pl.col("item").is_in(list(chosen)))
    counts = {
        node: (whole, part)
        for node, whole, part in table.group_by("node")
        .agg(pl.len(), pl.col("studied").sum())
        .iter_rows()
    }
    # Each term is tested among the items under its roots, and corrected among their terms
    sizes: dict[frozenset, tuple[int, int]] = {}
    groups: dict[frozenset, list[int]] = {}
    for node in sorted(counts):
        roots = frozenset(t for t in _closure(node, parents, cache) if not parents.get(t))
        if roots not in sizes:
            if len(roots) == 1:
                sizes[roots] = counts.get(next(iter(roots)), (0, 0))
            else:
                under = table.filter(pl.col("node").is_in(list(roots)))
                sizes[roots] = (
                    under["item"].n_unique(),
                    under.filter(pl.col("studied"))["item"].n_unique(),
                )
        groups.setdefault(roots, []).append(node)
    rows = []
    for roots, nodes in groups.items():
        N, n = sizes[roots]
        values = []
        for node in nodes:
            K, k = counts[node]
            values.append(_p_value(k, K, n, N, alternative))
        for node, p, adjusted in zip(nodes, values, _adjusted(values, correction)):
            K, k = counts[node]
            expected = K * n / N
            rows.append((node, k, n, K, N, k / expected if expected else 0.0, p, adjusted))
    rows.sort(key=lambda row: (row[6], row[0]))
    labels = _labels(graph, [row[0] for row in rows])
    return pl.DataFrame(
        [(labels[row[0]], *row[1:]) for row in rows],
        schema={
            "term": pl.String,
            "study_count": pl.Int64,
            "study_size": pl.Int64,
            "population_count": pl.Int64,
            "population_size": pl.Int64,
            "fold_enrichment": pl.Float64,
            "p_value": pl.Float64,
            "p_adjusted": pl.Float64,
        },
        orient="row",
    )


def _slim_nodes(graph: Any, slim: Any) -> set[int]:
    """The node IDs of a slim's terms: a subset's name, a list of terms or a graph of them."""
    if isinstance(slim, str):
        found = set()
        for node, value in graph.get_node_attrs("subset").items():
            if slim == value or (isinstance(value, (list, tuple)) and slim in value):
                found.add(node)
        if not found:
            raise ValueError(
                f"No term of the graph is in the subset {slim!r}; slim= takes the name of a "
                "subset, as a term's subset tags give it, a list of terms or a graph of them"
            )
        return found
    if hasattr(slim, "get_node_df") and hasattr(slim, "_graph"):
        terms = [t for t in slim.get_node_df()["label"].to_list() if t is not None]
    elif isinstance(slim, int) or not isinstance(slim, Iterable):
        raise TypeError(
            "slim= should be the name of a subset, a list of terms or a graph of them, not "
            f"{type(slim).__name__}"
        )
    else:
        terms = list(slim)
    found, unknown, alternates = set(), [], None
    for term in terms:
        node, alternates = _node(graph, term, alternates)
        if node is None:
            unknown.append(term)
        else:
            found.add(node)
    if unknown:
        count = len(unknown)
        warnings.warn(
            f"{count} slim term{'s' if count != 1 else ''} that the graph doesn't have (such as "
            f"{unknown[0]!r}) {'are' if count != 1 else 'is'} left out",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    return found


def _map_to_slim(graph: Any, annotations: Any, slim: Any, all: bool, rel: _Rel) -> pl.DataFrame:
    if not isinstance(all, bool):
        raise TypeError(f"all= should be True or False, not {all!r}")
    parents = _parents(graph, _rels(rel))
    slims = _slim_nodes(graph, slim)
    items, terms, dtype = _pairs(graph, annotations)
    cache: dict[int, set[int]] = {}
    mapped: dict[int, list[int]] = {}
    for term in dict.fromkeys(terms):
        above = _closure(term, parents, cache) & slims
        if not all:
            # The most specific: those with no other slim term between them and the term
            above = {
                s
                for s in above
                if not any(
                    t != s
                    and s in _closure(t, parents, cache)
                    and t not in _closure(s, parents, cache)
                    for t in above
                )
            }
        mapped[term] = sorted(above)
    # The items in the order they first come, and each item's slim terms in the graph's
    order = {item: n for n, item in enumerate(dict.fromkeys(items))}
    rows = sorted(
        {(item, s) for item, term in zip(items, terms) for s in mapped[term]},
        key=lambda row: (order[row[0]], row[1]),
    )
    labels = _labels(graph, {s for _, s in rows})
    item = pl.Series("item", [i for i, _ in rows], dtype=dtype, strict=False)
    if item.dtype == pl.Null:
        item = item.cast(pl.String)
    return pl.DataFrame([item, pl.Series("term", [labels[s] for _, s in rows], dtype=pl.String)])


check_module(__name__)
