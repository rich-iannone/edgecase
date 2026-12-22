"""Searches that follow a path node by node don't overflow the stack on very long paths.

Each call runs in a thread with a 256 KiB stack, where a search that recursed once per node would
crash after a few thousand levels; the graphs here are 4,000 to 20,000 nodes deep, many times
that, while staying small enough to be fast. (On the main thread's 8 MiB stack the same searches
crashed at 100,000 to 200,000 nodes.)
"""

import threading

import polars as pl

import edgecase as ec

N = 20_000


def chain(n, directed, closed=False):
    """Nodes "0" to str(n - 1) joined in a path, or in a cycle if `closed`."""
    ends = [*range(1, n), *([0] if closed else [])]
    edges = pl.DataFrame({"source": range(len(ends)), "target": ends})
    return ec.Graph(directed=directed, edges_df=edges)


def on_small_stack(fn):
    """`fn()`, called in a thread with a 256 KiB stack."""
    out = {}

    def run():
        try:
            out["value"] = fn()
        except BaseException as e:  # noqa: BLE001
            out["error"] = e

    previous = threading.stack_size(256 * 1024)
    try:
        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
    finally:
        threading.stack_size(previous)
    if "error" in out:
        raise out["error"]
    return out["value"]


def test_is_dag():
    assert on_small_stack(chain(N, directed=True).is_dag) is True
    assert on_small_stack(chain(N, directed=True, closed=True).is_dag) is False


def test_has_cycles():
    assert on_small_stack(chain(N, directed=True).has_cycles) is False
    assert on_small_stack(chain(N, directed=True, closed=True).has_cycles) is True


def test_all_simple_paths():
    g = chain(N, directed=True)
    paths = on_small_stack(lambda: g.all_simple_paths("0", str(N - 1)))
    assert [len(p) for p in paths] == [N]

    g = chain(N, directed=False, closed=True)
    paths = on_small_stack(lambda: g.all_simple_paths("0", str(N // 2)))
    assert sorted(len(p) for p in paths) == [N // 2 + 1, N - N // 2 + 1]


def test_articulation_points():
    assert len(on_small_stack(chain(N, directed=False).articulation_points)) == N - 2
    assert on_small_stack(chain(N, directed=False, closed=True).articulation_points) == []


def test_simple_cycles():
    g = chain(N, directed=False, closed=True)
    assert [len(c) for c in on_small_stack(g.simple_cycles)] == [N]

    g = chain(N, directed=True, closed=True)
    assert [len(c) for c in on_small_stack(g.simple_cycles)] == [N]
    assert [len(c) for c in on_small_stack(lambda: g.simple_cycles(length_bound=N))] == [N]


def test_lowest_common_ancestors():
    g = chain(N, directed=True)
    expected = g.lowest_common_ancestor("5", "7")
    pairs = on_small_stack(lambda: g.all_pairs_lowest_common_ancestor(pairs=[("5", "7")]))
    assert list(pairs.values()) == [expected]


def test_is_isomorphic():
    g = chain(N, directed=False, closed=True)
    h = chain(N, directed=False, closed=True)
    assert on_small_stack(lambda: g.is_isomorphic(h)) is True


def test_node_connectivity_flow():
    # One max flow whose augmenting paths run half-way round the cycle
    g = chain(N, directed=False, closed=True)
    result = on_small_stack(lambda: g.all_pairs_node_connectivity(nodes=["0", str(N // 2)]))
    assert [k for inner in result.values() for k in inner.values()] == [2, 2]


def test_maximal_extendability():
    # Augmenting paths of the bipartite matching run the length of the path
    assert on_small_stack(chain(N, directed=False).maximal_extendability) == 0
