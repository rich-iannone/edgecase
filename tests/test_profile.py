"""`Graph.plot_profile()` (VISUALIZATION_PLAN.md, W10): the counts that it charts, its charts and
their tooltips, its themes, the graphs with nothing to chart, and its size on a large graph."""

import collections
import gzip
import html
import json
import random
import re
import time

import edgecase as ec
import networkx as nx
import pytest
from edgecase.profile import profile_counts
from edgecase.reduction import reduced
from edgecase.svg_renderer import StepPlayer


def texts(svg: str) -> list:
    return [html.unescape(t) for t in re.findall(r"<text [^>]*>([^<]*)</text>", svg)]


def tips(svg: str) -> list:
    """Each mark's tooltip, as the page's hover script shows it."""
    found = re.findall(r'data-mark="" data-attrs="([^"]*)"', svg)
    return [{k: html.unescape(v) for k, v in json.loads(html.unescape(t)).items()} for t in found]


def cliques(sizes) -> ec.Graph:
    """A clique of each size, apart, whose nodes have the core number of the size less one."""
    edges, start = [], 0
    for size in sizes:
        edges += [(start + i, start + j) for i in range(size) for j in range(i + 1, size)]
        start += size
    return ec.Graph.from_edges(edges)


def from_nx(G: nx.Graph) -> ec.Graph:
    g = ec.Graph.from_edges(list(G.edges), directed=G.is_directed())
    g.add_nodes([str(v) for v in G.nodes if G.degree(v) == 0])
    return g


class TestCounts:
    @pytest.mark.parametrize("seed", range(5))
    def test_those_of_the_graph(self, seed):
        G = nx.gnp_random_graph(80, 0.03, seed=seed)
        g = from_nx(G)
        degrees, components, cores = profile_counts(g)
        assert degrees == [
            g.degree_distribution().get(d, 0) for d in range(max(g.degree_distribution()) + 1)
        ]
        sizes = collections.Counter(len(c) for c in g.weakly_connected_components())
        assert components == sorted(sizes.items())
        core_counts = collections.Counter(g.coreness(return_dict=True).values())
        assert cores == [core_counts.get(c, 0) for c in range(max(core_counts) + 1)]

    @pytest.mark.parametrize("seed", range(5))
    def test_a_directed_graph_as_undirected(self, seed):
        """Each edge counts, whichever way it runs, so an edge both ways counts twice."""
        G = nx.gnp_random_graph(50, 0.06, seed=seed, directed=True)
        both = ec.Graph.from_edges(list(G.edges))
        assert profile_counts(from_nx(G)) == profile_counts(both)

    def test_self_loops_left_out_and_parallel_edges_counted(self):
        g = ec.Graph.from_edges([(0, 0), (0, 1), (0, 1), (1, 2)])
        degrees, components, cores = profile_counts(g)
        assert degrees == [0, 1, 1, 1]
        assert components == [(3, 1)]
        # 0 and 1 have two edges to each other, and 2 one
        assert cores == [0, 1, 2]

    @pytest.mark.parametrize("directed", [False, True])
    def test_the_cores_that_reduce_draws(self, directed):
        G = nx.gnp_random_graph(200, 0.06, seed=7, directed=directed)
        g = from_nx(G)
        _, _, cores = profile_counts(g)
        for k in range(1, len(cores)):
            _, note = reduced(g, {"to": "core", "k": k})
            assert note["shown_nodes"] == sum(cores[k:])

    def test_empty(self):
        assert profile_counts(ec.Graph()) == ([], [], [])


@pytest.fixture(scope="module")
def karate():
    return ec.karate_club().plot_profile(theme="light")


class TestCharts:
    def test_a_step_player(self, karate):
        assert isinstance(karate, StepPlayer)
        assert karate.svg.startswith('<svg xmlns="http://www.w3.org/2000/svg" width="720"')
        assert 'role="img"' in karate.svg

    def test_titles_and_headlines(self, karate):
        shown = texts(karate.svg)
        for text in [
            "Nodes of degree ≥ k",
            "mean 4.59 · max 17",
            "Components by size",
            "1 component · all 34 nodes",
            "The graph is connected",
            "Nodes by core number",
            "the 4-core has 10 nodes",
            "degree k",
            "core number",
        ]:
            assert text in shown

    def test_tooltips(self, karate):
        found = tips(karate.svg)
        assert {"degree": "≥ 1", "nodes": "34 (100%)"} in found
        assert {"degree": "17, the most", "nodes": "1 (2.9%)"} in found
        assert {"core number": "4", "nodes": "10 (29%)", "in the 4-core": "10"} in found
        assert {"core number": "2", "nodes": "11 (32%)", "in the 2-core": "33"} in found

    def test_the_hover_script_finds_the_marks(self, karate):
        page = karate._repr_html_()
        assert "[data-mark]" in page
        assert page.count("data-mark=") == karate.svg.count("data-mark=")

    def test_the_accent_marks_the_most(self, karate):
        accent = "#c2410c"
        # The node of the largest degree, and the deepest core's bar
        assert karate.svg.count(f'fill="{accent}"') == 2

    def test_components(self):
        g = ec.Graph.from_edges([(0, 1), (1, 2), (3, 4), (5, 6), (7, 8)])
        svg = g.plot_profile(theme="light").svg
        assert "4 components · largest 33%" in texts(svg)
        found = tips(svg)
        assert {"size": "2 nodes", "components": "3", "nodes": "6 (67%)"} in found
        assert {"size": "3 nodes, the largest", "components": "1", "nodes": "3 (33%)"} in found

    def test_isolated_nodes(self):
        g = ec.Graph.from_edges([(0, 1), (1, 2)])
        g.add_nodes(["a", "b"])
        assert "mean 0.8 · max 2 · 2 isolated" in texts(g.plot_profile().svg)

    def test_directed(self):
        g = ec.Graph.from_edges([(0, 1), (2, 1)], directed=True)
        shown = texts(g.plot_profile().svg)
        assert "Weak components by size" in shown
        assert "The graph is weakly connected" in shown

    def test_a_small_share(self):
        g = cliques([2] * 1_001)
        found = tips(g.plot_profile().svg)
        assert {"degree": "1, the most", "nodes": "2,002 (100%)"} in found
        g = ec.Graph.from_edges([(0, i) for i in range(1, 2_000)])
        assert {"degree": "1,999, the most", "nodes": "1 (<0.1%)"} in tips(g.plot_profile().svg)

    def test_a_large_share(self):
        """A part of the graph never reads as all of it."""
        g = ec.Graph.from_edges([(i, i + 1) for i in range(2_000)] + [("a", "b")])
        assert "2 components · largest >99.9%" in texts(g.plot_profile().svg)
        g = ec.Graph.from_edges([(i, i + 1) for i in range(500)] + [("a", "b")])
        assert "2 components · largest 99.6%" in texts(g.plot_profile().svg)
        g = ec.Graph.from_edges([(i, i + 1) for i in range(300)] + [("a", "b")])
        assert "2 components · largest 99%" in texts(g.plot_profile().svg)

    def test_cores_binned_where_too_many(self):
        """A bar each for the core numbers 0 to 120 would be under 3 pixels wide, and one for
        each two still is, so threes share one."""
        svg = cliques(range(2, 122)).plot_profile().svg
        bars = [tip for tip in tips(svg) if "core number" in tip]
        assert len(bars) == svg.count('class="ec-pf-col"') == 41
        assert bars[1] == {"core number": "3–5", "nodes": "15 (0.2%)", "in the 3-core": "7,375"}
        assert bars[-1] == {"core number": "120", "nodes": "121 (1.6%)", "in the 120-core": "121"}

    def test_a_short_deepest_core_is_labeled(self):
        g = cliques([3] * 400 + [6])
        shown = texts(g.plot_profile().svg)
        assert "the 5-core has 6 nodes" in shown
        assert "6" in shown

    def test_the_headlines_fit(self):
        g = ec.Graph.from_edges([(0, 1), (2, 3)])
        g.add_nodes(["a", "b"])
        # Too narrow for the isolated nodes and the largest share
        shown = texts(g.plot_profile(width=480).svg)
        assert "mean 0.667 · max 1" in shown
        assert "4 components" in shown


class TestThemes:
    def test_light_and_dark(self):
        g = ec.karate_club()
        light, dark = (g.plot_profile(theme=t).svg for t in ("light", "dark"))
        assert 'fill="#fafafa"' in light and "var(" not in light
        assert 'fill="#0d1117"' in dark and 'fill="#f97316"' in dark

    def test_auto_on_screen_and_light_in_files(self, tmp_path):
        out = ec.karate_club().plot_profile()
        assert "var(--ect-" in out._repr_html_()
        out.save(tmp_path / "p.svg")
        out.save(tmp_path / "p.html")
        saved = (tmp_path / "p.svg").read_text()
        assert "var(" not in saved and 'fill="#fafafa"' in saved
        assert "var(" not in (tmp_path / "p.html").read_text()

    def test_output(self, tmp_path):
        ec.karate_club().plot_profile(output=str(tmp_path / "p.html"))
        assert "Nodes by core number" in (tmp_path / "p.html").read_text()


class TestNothingToChart:
    def test_empty(self):
        out = ec.Graph().plot_profile(theme="light")
        assert texts(out.svg) == ["Empty graph"]
        assert "data-mark" not in out._repr_html_()

    def test_no_edges(self):
        g = ec.Graph()
        g.add_nodes(["a", "b", "c"])
        shown = texts(g.plot_profile().svg)
        assert "all 3 isolated" in shown
        assert "No edges" in shown
        assert "all of core number 0" in shown

    def test_one_node(self):
        g = ec.Graph()
        g.add_nodes(["a"])
        assert "The graph is connected" in texts(g.plot_profile().svg)


class TestArguments:
    @pytest.mark.parametrize(
        "given, error",
        [
            ({"width": 479}, ValueError),
            ({"height": 159}, ValueError),
            ({"width": 720.0}, TypeError),
            ({"height": True}, TypeError),
            ({"theme": "blue"}, ValueError),
        ],
    )
    def test_bad(self, given, error):
        with pytest.raises(error):
            ec.karate_club().plot_profile(**given)

    def test_no_png(self, tmp_path):
        with pytest.raises(ValueError, match=r"\.html or \.svg"):
            ec.karate_club().plot_profile(output=str(tmp_path / "p.png"))

    def test_size(self):
        svg = ec.karate_club().plot_profile(width=500, height=200).svg
        assert 'width="500" height="200" viewBox="0 0 500 200"' in svg


# The datasets' pages (their docstrings' Examples): how each is profiled, the three headlines, and
# the other counts that the page quotes: the nodes of degree 1 (`"one"`) and of 100 or more
# (`"hundred"`), the components of 2 nodes (`"pairs"`), and the nodes of core number up to the
# given one (`"shallow"`)
PAGES = [
    (
        "power_grid",
        lambda g: g,
        ["mean 2.67 · max 19", "1 component · all 4,941 nodes", "the 5-core has 12 nodes"],
        {"one": 1_226, "shallow": (2, 4_710)},
    ),
    (
        "ca_grqc",
        lambda g: g.simplify(),
        [
            "mean 5.53 · max 81 · 1 isolated",
            "355 components · largest 79%",
            "the 43-core has 44 nodes",
        ],
        {"pairs": 177},
    ),
    (
        "internet",
        lambda g: g,
        ["mean 3.88 · max 1,458", "1 component · all 6,474 nodes", "the 12-core has 21 nodes"],
        {"one": 2_384},
    ),
    (
        "gnutella",
        lambda g: g,
        ["mean 6.59 · max 97", "2 components · largest >99.9%", "the 10-core has 268 nodes"],
        {"shallow": (9, 6_301 - 268), "pairs": 1},
    ),
    (
        "wiki_vote",
        lambda g: g,
        ["mean 29.1 · max 1,167", "24 components · largest 99%", "the 56-core has 313 nodes"],
        {"one": 2_315, "hundred": 561, "pairs": 20, "shallow": (1, 2_329)},
    ),
    (
        "pgp",
        lambda g: g,
        ["mean 4.56 · max 206", "1 component · all 10,680 nodes", "the 31-core has 41 nodes"],
        {"one": 4_229, "hundred": 6, "shallow": (1, 5_246)},
    ),
    (
        "physics",
        lambda g: g.simplify(),
        [
            "mean 19.7 · max 491 · 2 isolated",
            "278 components · largest 93%",
            "the 238-core has 239 nodes",
        ],
        {"hundred": 428, "shallow": (98, 12_008 - 239)},
    ),
    (
        "condmat",
        lambda g: g.simplify(),
        ["mean 8.08 · max 279", "567 components · largest 92%", "the 25-core has 26 nodes"],
        {"pairs": 287},
    ),
    (
        "enron",
        lambda g: g.to_undirected(),
        ["mean 10 · max 1,383", "1,065 components · largest 92%", "the 43-core has 275 nodes"],
        {"pairs": 727},
    ),
]


@pytest.mark.parametrize("name, prepare, headlines, quoted", PAGES, ids=[p[0] for p in PAGES])
def test_the_dataset_pages(name, prepare, headlines, quoted):
    g = prepare(getattr(ec, name)())
    shown = texts(g.plot_profile().svg)
    assert [shown[shown.index(title) + 1] for title in TITLES if title in shown] == headlines
    degrees, components, cores = profile_counts(g)
    found = {
        "one": degrees[1],
        "hundred": sum(degrees[100:]),
        "pairs": dict(components).get(2, 0),
    }
    for fact, value in quoted.items():
        if fact == "shallow":
            k, value = value
            assert sum(cores[: k + 1]) == value
        else:
            assert found[fact] == value, fact


TITLES = [
    "Nodes of degree ≥ k",
    "Components by size",
    "Weak components by size",
    "Nodes by core number",
]


def test_a_large_graph_is_small():
    """The figure keeps a mark to a pixel or so: a graph of 100,000 nodes, with a heavy tail of
    degrees, gives a figure of a few hundred elements, in well under a second."""
    rng = random.Random(1)
    n = 100_000
    hubs = [int(n * rng.random() ** 3) for _ in range(400_000)]
    g = ec.Graph.from_edges([(h, rng.randrange(n)) for h in hubs])
    start = time.perf_counter()
    page = g.plot_profile()._repr_html_()
    assert time.perf_counter() - start < 2
    assert len(re.findall(r"<[a-zA-Z]", page)) < 1_500
    assert len(gzip.compress(page.encode())) < 50_000
