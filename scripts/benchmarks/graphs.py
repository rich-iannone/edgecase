"""Synthetic graph families for the scan, each with n nodes labelled "0" to str(n - 1).

Every family is connected and simple (no self-loops, no repeated pairs, and in the directed ones
no pair joined both ways), and in the directed ones the path 0 -> 1 -> ... -> n - 1 is present,
so that node "0" reaches every other node. The edge lists are seeded, so a family at a size is
the same graph every time.
"""

from __future__ import annotations

import random
from functools import lru_cache

import edgecase as ec
import polars as pl

FAMILIES = ("sparse", "directed", "dag", "bipartite", "tree", "weighted")


@lru_cache(maxsize=32)
def edge_list(family: str, n: int) -> tuple[bool, tuple[tuple[int, int], ...]]:
    """Return (directed, pairs) for a family at n nodes."""
    rng = random.Random(n)
    pairs = []
    if family in ("sparse", "directed", "weighted"):
        pairs = [(i, i + 1) for i in range(n - 1)]
        pairs += [(rng.randrange(n), rng.randrange(n)) for _ in range(n)]
    elif family == "dag":
        pairs = [(i, i + 1) for i in range(n - 1)]
        for _ in range(n):
            a, b = sorted(rng.sample(range(n), 2))
            pairs.append((a, b))
    elif family == "bipartite":
        # Even nodes on one side and odd nodes on the other.
        pairs = [(i, i + 1) for i in range(n - 1)]
        for _ in range(n):
            a = rng.randrange(0, n, 2)
            b = rng.randrange(1, n, 2) if n > 1 else 0
            pairs.append((a, b))
    elif family == "tree":
        pairs = [(rng.randrange(i), i) for i in range(1, n)]
    else:
        raise ValueError(f"unknown family {family!r}")
    seen = set()
    simple = []
    for a, b in pairs:
        key = (min(a, b), max(a, b))
        if a != b and key not in seen:
            seen.add(key)
            simple.append((a, b))
    return family in ("directed", "dag"), tuple(simple)


def build(family: str, n: int) -> ec.Graph:
    """Build a fresh graph of the family.

    The nodes have the attributes `group` and `community` (the node number mod 5), `score` (a
    random number in [0, 1)) and `side` (the node number mod 2).
    """
    if family == "empty":
        return ec.Graph()
    directed, pairs = edge_list(family, n)
    rng = random.Random(n + 1)
    columns = {"source": [str(a) for a, _ in pairs], "target": [str(b) for _, b in pairs]}
    weighted = family == "weighted"
    if weighted:
        columns["weight"] = [float(rng.randint(1, 10)) for _ in pairs]
    nodes = pl.DataFrame(
        {
            "id": [str(i) for i in range(n)],
            "group": [i % 5 for i in range(n)],
            "community": [i % 5 for i in range(n)],
            "score": [rng.random() for _ in range(n)],
            "side": [i % 2 for i in range(n)],
        }
    )
    return ec.Graph(
        directed=directed, weighted=weighted, nodes_df=nodes, edges_df=pl.DataFrame(columns)
    )
