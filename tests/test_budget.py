"""The budget tests of VISUALIZATION_PLAN.md (§8, W9): a plot at the top of M, and the docs' pages.

A sparse random graph of 20,000 nodes is plotted with the defaults, as a notebook would show it,
and its time, bytes and elements are held to ceilings: a docs figure's 1 MB gzipped and 20,000
elements, a notebook output's 10 MB raw, and twice the notebook's 5 s, for slower CI runners. The
tests are `serial`, which CI runs on their own after the parallel run, as the time of a plot with
other tests beside it is theirs as much as its own. `scripts/check_page_sizes.py` is run on a
made-up site.
"""

import gzip
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import edgecase as ec
import pytest

pytestmark = pytest.mark.serial

NODES = 20_000
EDGES = 50_000
SECONDS_MAX = 10.0
GZIPPED_MAX = 1_000_000
RAW_MAX = 10_000_000
ELEMENTS_MAX = 20_000


def random_graph(n: int, m: int) -> ec.Graph:
    """A graph of `m` distinct edges between random pairs of `n` node IDs, with no self-loops."""
    rng = random.Random(1)
    pairs = set()
    while len(pairs) < m:
        a, b = rng.randrange(n), rng.randrange(n)
        if a != b:
            pairs.add((min(a, b), max(a, b)))
    return ec.Graph.from_edges(sorted(pairs))


@pytest.fixture(scope="module")
def shown():
    """The graph, its plot's HTML as a notebook gets it, and the seconds that took."""
    graph = random_graph(NODES, EDGES)
    start = time.perf_counter()
    html = graph.plot()._repr_html_()
    return graph, html, time.perf_counter() - start


def test_graph(shown):
    graph, _, _ = shown
    assert graph.count_edges() == EDGES
    # the nodes that no edge reaches aren't in the graph
    assert graph.count_nodes() > 0.99 * NODES


def test_time(shown):
    *_, seconds = shown
    assert seconds <= SECONDS_MAX, f"plot() took {seconds:.1f} s"


def test_bytes(shown):
    _, html, _ = shown
    raw = len(html.encode())
    gzipped = len(gzip.compress(html.encode()))
    assert raw <= RAW_MAX, f"{raw / 1e6:.2f} MB raw"
    assert gzipped <= GZIPPED_MAX, f"{gzipped / 1e6:.2f} MB gzipped"


def test_elements(shown):
    _, html, _ = shown
    elements = len(re.findall(r"<[a-zA-Z]", html))
    assert elements <= ELEMENTS_MAX, f"{elements:,} elements"


CHECK = Path(__file__).resolve().parent.parent / "scripts" / "check_page_sizes.py"


def check(*args):
    return subprocess.run([sys.executable, CHECK, *map(str, args)], capture_output=True, text=True)


def test_page_check(tmp_path):
    (tmp_path / "reference").mkdir()
    (tmp_path / "index.html").write_text("<p>hi</p>")
    # 5 MB raw that gzip takes to almost nothing passes; the limit is on the wire
    (tmp_path / "reference" / "long.html").write_text("<p>a</p>" * 625_000)
    assert check(tmp_path).returncode == 0

    # random bytes don't compress, so 2.1 MB of them pass 2 MB gzipped
    (tmp_path / "reference" / "big.html").write_bytes(random.Random(1).randbytes(2_100_000))
    (tmp_path / "notes.txt").write_bytes(random.Random(2).randbytes(3_000_000))
    result = check(tmp_path, "--top", 2)
    assert result.returncode == 1
    lines = result.stdout.splitlines()
    assert lines[0] == "The largest of 3 pages (limit 2 MB gzipped):"
    assert lines[2].endswith("reference/big.html  (over)")
    assert lines[3].endswith("reference/long.html")
    assert lines[-1] == "1 past 2 MB gzipped: reference/big.html"
    assert check(tmp_path, "--max-mb", 3).returncode == 0


def test_page_check_without_a_site(tmp_path):
    assert check(tmp_path / "none").returncode == 2
    assert check(tmp_path).returncode == 2
