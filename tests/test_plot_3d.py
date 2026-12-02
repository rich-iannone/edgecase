"""Tests for `plot(dim=3)`: the 3D layouts, their projection in SVG and PNG, and the viewer's payload.

The projection itself is tested in Rust (`src/scene/space.rs`), as is the rule for labels that
nearer nodes cover (`src/scene/labels.rs`); these check what `plot()` makes of them: the layouts in
3D, the depth order and fade, the view's turn, the labels, arrowheads and loops at depth, what the
viewer is given to draw them itself, and what a 3D plot raises.
"""

import math
import re
import struct

import edgecase as ec
import pytest
from edgecase import svg_renderer
from edgecase.svg_renderer import build_scene

from tests.test_viewer import _html_payload, _options

CIRCLE = re.compile(
    r'<circle cx="([-\d.]+)" cy="([-\d.]+)" r="([\d.]+)" fill="([^"]+)"[^>]*data-node'
)
OPACITY = re.compile(r'<line [^>]*stroke-opacity="([\d.]+)"')
LABEL = re.compile(r'<text [^>]*fill="([^"]+)"[^>]*pointer-events="none">([^<]*)</text>')
POLYGON = re.compile(
    r'<polygon points="([-\d.]+),([-\d.]+) ([-\d.]+),([-\d.]+) ([-\d.]+),([-\d.]+)"'
)
LOOP = re.compile(r'<path d="(M [^"]* C [^"]*)"')
FLAT = {"yaw": 0, "pitch": 0}


def circles(svg):
    """The nodes' circles in the order drawn: (x, y, r, fill)."""
    return [(float(x), float(y), float(r), fill) for x, y, r, fill in CIRCLE.findall(svg)]


def svg(g, **kw):
    kw.setdefault("seed", 1)
    kw.setdefault("show_labels", False)
    return g.plot(backend="svg", **kw).svg


def labels(svg):
    """The node labels drawn: {text: fill}."""
    return {text: fill for fill, text in LABEL.findall(svg)}


def at_view(g, at, **kw):
    """`g` drawn from straight above, at the positions `at`, in the plot's own units."""
    kw.setdefault("show_labels", True)
    return svg(g, view={"positions": at, **FLAT, **kw.pop("view", {})}, **kw)


def kept(g, **kw):
    """The positions that `build_scene()` draws, by node ID."""
    keep = {}
    build_scene(g, keep=keep, **kw)
    return keep["positions"]


def spread(positions, axis):
    values = [p[axis] for p in positions.values()]
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / len(values)


class TestDim:
    def test_a_3d_scene(self):
        g = ec.karate_club()
        assert build_scene(g, seed=1).dim == 2
        assert build_scene(g, seed=1, dim=3).dim == 3
        assert build_scene(g, seed=1, dim=2).dim == 2

    @pytest.mark.parametrize("dim", [1, 4, "3", 3.0, True])
    def test_dim_is_2_or_3(self, dim):
        with pytest.raises(ValueError, match="dim must be 2 or 3"):
            ec.karate_club().plot(dim=dim)

    def test_every_static_backend(self):
        g = ec.karate_club()
        for backend in ("svg", "png", "auto"):
            p = g.plot(dim=3, seed=1, backend=backend)
            assert p.svg.startswith("<svg")
        png, _ = g.plot(dim=3, seed=1, backend="png")._repr_png_()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        assert struct.unpack(">II", png[16:24]) == (1400, 1000)

    def test_an_empty_graph_and_a_lone_node(self):
        assert ec.Graph().plot(dim=3).svg.startswith("<svg")
        assert len(circles(svg(ec.Graph().add_node(), dim=3))) == 1

    def test_the_3d_layouts(self):
        g = ec.les_miserables()
        force = kept(g, dim=3, seed=1)
        rand = kept(g, dim=3, layout="random", seed=1)
        assert all(len(p) == 3 for p in [*force.values(), *rand.values()])
        # The random layout scatters through the cube on the canvas's shorter side
        assert all(abs(p[2]) <= (500 - 120) / 2 for p in rand.values())
        assert max(p[2] for p in rand.values()) > 100
        # The force layout spreads least in depth
        assert spread(force, 2) < min(spread(force, 0), spread(force, 1))
        assert max(abs(p[2]) for p in force.values()) > 20

    def test_the_force_layout_is_reproducible_and_kept(self, monkeypatch):
        g = ec.les_miserables()
        a = kept(g, dim=3, seed=4)
        calls = []
        run = svg_renderer._force_directed_layout
        monkeypatch.setattr(
            svg_renderer, "_force_directed_layout", lambda *a, **k: calls.append(1) or run(*a, **k)
        )
        assert kept(g, dim=3, seed=4) == a
        assert not calls
        # The 2D layout is kept apart from the 3D one
        assert all(len(p) == 2 for p in kept(g, seed=4).values())
        assert calls
        assert kept(ec.les_miserables(), dim=3, seed=4) == a

    def test_pieces_are_packed_in_a_ball(self):
        # Not on a sheet: the pieces reach as deep as they reach across
        g = ec.Graph()
        for _ in range(12):
            g.add_cycle_graph(8)
        g.add_nodes([f"n{i}" for i in range(60)])
        at = kept(g, dim=3, seed=1)
        assert len(at) == 156 and all(len(p) == 3 for p in at.values())
        assert spread(at, 2) > 0.5 * max(spread(at, 0), spread(at, 1))

    def test_no_overlap_removal_or_routing(self, monkeypatch):
        def fail(*a, **k):
            raise AssertionError("not in 3D")

        monkeypatch.setattr(svg_renderer, "_remove_overlaps", fail)
        g = ec.karate_club()
        g.plot(dim=3, seed=1, node_overlap="auto", edge_routing="auto")
        g.plot(dim=3, seed=1, node_overlap="allow", edge_routing="straight")
        assert "<path" not in svg(g, dim=3)


class TestStored:
    def test_triples_are_drawn_in_3d(self):
        g = ec.les_miserables().layout_force(dim=3, seed=1, attr_name="p3")
        assert build_scene(g, layout="p3").dim == 3
        at = kept(g, layout="p3")
        assert all(len(p) == 3 for p in at.values())
        # From above with dim=2, by x and y, unshaded
        flat = kept(g, layout="p3", dim=2)
        assert all(len(p) == 2 for p in flat.values())
        assert "radialGradient" not in svg(g, layout="p3", dim=2)
        assert "radialGradient" in svg(g, layout="p3")

    def test_axes_are_kept(self):
        g = ec.Graph().add_nodes([1, 2, 3])
        for nid, p in {1: (0, 0, 0), 2: (1, 1, 0), 3: (0, 0, 1)}.items():
            g._graph.set_node_attr(nid, "p3", list(p))
        at = kept(g, layout="p3", node_overlap="allow")
        # y up, z toward the viewer, scaled as x and y are, from its middle
        assert at[2][1] < at[1][1]
        assert at[3][2] > 0 > at[1][2]
        assert at[3][2] - at[1][2] == pytest.approx(at[2][0] - at[1][0])

    def test_an_embedding_of_three(self):
        g = ec.karate_club().betweenness_centrality().pagerank()
        for nid in g.get_node_ids():
            g._graph.set_node_attr(nid, "vec", [nid % 3, nid % 5, nid % 7])
        g.layout_embedding("vec", dim=3, attr_name="emb")
        assert build_scene(g, layout="emb").dim == 3

    def test_pairs_with_dim_3_raise(self):
        g = ec.karate_club().layout_circular(attr_name="pos")
        with pytest.raises(ValueError, match="holds \\(x, y\\) pairs"):
            g.plot(layout="pos", dim=3)

    def test_pairs_and_triples_raise(self):
        g = ec.Graph().add_path_graph(3)
        g._graph.set_node_attr(1, "p", [0.0, 0.0])
        g._graph.set_node_attr(2, "p", [1.0, 0.0, 1.0])
        g._graph.set_node_attr(3, "p", [2.0, 0.0, 1.0])
        with pytest.raises(ValueError, match="or an \\(x, y, z\\) triple on every node; 1 of 3"):
            g.plot(layout="p")


class TestProjection:
    def test_drawn_far_to_near(self):
        # At one size, nearer nodes are drawn larger, and later
        radii = [c[2] for c in circles(svg(ec.les_miserables(), dim=3, node_size=6))]
        assert radii == sorted(radii) and radii[0] < 6 < radii[-1]

    def test_far_nodes_and_edges_fade(self):
        g = ec.les_miserables()
        drawn = circles(svg(g, dim=3, node_size=6, shade=False))
        # Behind the target, mixed toward the background, as colors of the theme's
        assert drawn[0][3].startswith("var(") and drawn[-1][3] == "#4e79a7"
        opacities = {float(o) for o in OPACITY.findall(svg(g, dim=3, edge_opacity=0.5))}
        assert max(opacities) == 0.5 and min(opacities) < 0.45
        assert len(opacities) <= 17

    def test_shaded_by_default_in_3d(self):
        g = ec.karate_club()
        assert "radialGradient" in svg(g, dim=3)
        assert "radialGradient" not in svg(g, dim=3, shade=False)
        assert "radialGradient" not in svg(g)
        assert "radialGradient" in svg(g, shade=True)

    def test_a_turn(self):
        g = ec.karate_club()
        home = svg(g, dim=3, view={"yaw": 15})
        assert svg(g, dim=3, view={"pitch": 20}) == home
        assert svg(g, dim=3, view={"yaw": 15, "pitch": 20, "zoom": 1}) == home
        turned = svg(g, dim=3, view={"yaw": 105})
        assert turned != home
        # A turn is taken modulo 360
        assert svg(g, dim=3, view={"yaw": 465}) == turned
        # A turn keeps the frame
        assert re.search(r'viewBox="[^"]+"', turned)[0] == re.search(r'viewBox="[^"]+"', home)[0]

    def test_a_pitch_from_above_draws_the_plane(self):
        g = ec.Graph().add_path_graph(3)
        for nid, x in ((1, 0.0), (2, 1.0), (3, 2.0)):
            g._graph.set_node_attr(nid, "p", [x, 0.0, 0.0])
        drawn = circles(svg(g, layout="p", view={"yaw": 0, "pitch": 0}, node_size=8))
        assert len({c[1] for c in drawn}) == 1 and {c[2] for c in drawn} == {8.0}
        tilted = circles(svg(g, layout="p", view={"yaw": 40, "pitch": 0}, node_size=8))
        assert len({c[2] for c in tilted}) == 3

    def test_zoomed_past_a_node_leaves_it_out(self):
        # Three nodes on the line of sight, the nearest 290 from the target, and two either side
        g = ec.Graph().add_nodes([1, 2, 3, 4, 5]).add_edges([(1, 2), (2, 3), (4, 2), (2, 5)])
        at = {1: (0, 0, -10), 2: (0, 0, 0), 3: (0, 0, 10), 4: (-10, 0, 0), 5: (10, 0, 0)}
        for nid, p in at.items():
            g._graph.set_node_attr(nid, "p", list(p))

        def drawn(zoom):
            out = svg(g, layout="p", view={"yaw": 0, "pitch": 0, "zoom": zoom})
            return sorted(int(i) for i in re.findall(r'data-node="(\d+)"', out))

        assert drawn(1) == [1, 2, 3, 4, 5]
        # The eye 280 from the target, past the nearest node, and the nodes either side out
        # of sight
        assert drawn(4) == [1, 2]

    def test_the_view_has_triples(self):
        g = ec.Graph().add_path_graph(3)
        at = {1: (100, 100, -50), 2: (300, 200, 0), 3: (500, 300, 50)}
        assert build_scene(g, view={"positions": at}).dim == 3
        assert build_scene(g, view={"positions": at}, dim=2).dim == 2
        with pytest.raises(ValueError, match="not some of each"):
            build_scene(g, view={"positions": {**at, 1: (100, 100)}})
        with pytest.raises(ValueError, match="view\\['positions'\\] holds \\(x, y\\) pairs"):
            build_scene(g, dim=3, view={"positions": {k: v[:2] for k, v in at.items()}})

    def test_a_summary_in_3d(self):
        p = ec.les_miserables().plot(reduce="communities", dim=3, seed=1)
        assert "radialGradient" in p.svg


class TestLabels:
    # Node 2 stands on node 1's label, nearer than it or farther away; 3 and 4 frame them
    AT = {1: (350, 250, 0), 2: (350, 262, 60), 3: (100, 100, 0), 4: (600, 400, 0)}

    def graph(self):
        return ec.Graph().add_nodes([1, 2, 3, 4]).add_edges([(1, 3), (2, 4)])

    def test_a_nearer_node_hides_a_label(self):
        g = self.graph()
        assert "1" not in labels(at_view(g, self.AT, node_size=8))
        assert "2" in labels(at_view(g, self.AT, node_size=8))
        behind = {**self.AT, 2: (350, 262, -60)}
        assert "1" in labels(at_view(g, behind, node_size=8))
        # In 2D, every label is drawn, and a turn takes the depths the other way
        flat = {k: p[:2] for k, p in self.AT.items()}
        assert "1" in labels(svg(g, view={"positions": flat}, show_labels=True, node_size=8))
        assert "1" in labels(at_view(g, self.AT, node_size=8, view={"yaw": 180}))

    def test_labels_fade_with_their_nodes(self):
        g = ec.les_miserables()
        drawn = svg(g, dim=3, show_labels=True, max_labels=100, node_size=6)
        flat = svg(g, show_labels=True, max_labels=100, node_size=6)
        assert len(set(labels(flat).values())) == 1
        fills = labels(drawn)
        assert len(set(fills.values())) > 1
        # The nearest node's label is as in 2D
        nearest = re.findall(r'data-node="(\d+)"', drawn)[-1]
        assert fills[nearest] == next(iter(labels(flat).values()))

    def test_nearer_first(self):
        g = ec.les_miserables()
        for kw in ({}, {"view": {"yaw": 120, "pitch": -30}}):
            drawn = svg(g, dim=3, show_labels=True, max_labels=1, node_size=6, **kw)
            nearest = re.findall(r'data-node="(\d+)"', drawn)[-1]
            assert list(labels(drawn)) == [nearest]
        # After the highlight
        farthest = re.findall(r'data-node="(\d+)"', drawn)[0]
        drawn = svg(g, dim=3, show_labels=True, max_labels=1, node_size=6, highlight=int(farthest))
        assert list(labels(drawn)) == [farthest]


class TestDepth:
    # Node 2 is nearer than 1, and 3 farther away
    AT = {1: (350, 250, 0), 2: (250, 250, 150), 3: (450, 250, -150)}

    def test_arrowheads(self):
        g = ec.Graph(directed=True).add_nodes([1, 2, 3]).add_edges([(1, 2), (1, 3)])

        def heads(out):
            """Each arrowhead's length, by the side of the middle that it points to."""
            found = {}
            for p in POLYGON.findall(out):
                x0, y0, x1, y1, x2, y2 = map(float, p)
                found[x0 < 350] = math.dist((x0, y0), ((x1 + x2) / 2, (y1 + y2) / 2))
            return found[True], found[False]

        near, far = heads(at_view(g, self.AT, node_size=8))
        flat = {k: p[:2] for k, p in self.AT.items()}
        plain = heads(svg(g, view={"positions": flat}, node_size=8))
        assert near > plain[0] and far < plain[1]
        # Zoomed in, they grow, though no more than three times
        close = heads(at_view(g, self.AT, node_size=8, view={"zoom": 4}))
        assert close[0] > near and close[1] > far
        assert max(close) <= 3 * max(plain) + 0.2

    def test_loops(self):
        g = ec.Graph(directed=True).add_nodes([1, 2, 3]).add_edges([(2, 2), (3, 3)])
        out = at_view(g, self.AT, node_size=8)
        heights = []
        for d in LOOP.findall(out):
            ys = [float(v) for v in re.findall(r"[-\d.]+", d)[1::2]]
            heights.append(max(ys) - min(ys))
        # The far loop first, smaller by its node's perspective
        far, near = [c[2] for c in circles(out) if c[0] != 350]
        assert len(heights) == 2 and heights[0] < heights[1]
        assert heights[1] / heights[0] == pytest.approx(near / far, rel=0.05)


class TestViewer:
    def test_the_payload_has_the_depths_and_the_space(self):
        g = ec.karate_club()
        header, columns = _html_payload(g.plot(dim=3, seed=1, backend="viewer")._repr_html_())
        at = kept(g, dim=3, seed=1)
        assert columns["z"] == pytest.approx([at[n][2] for n in columns["node_id"]], abs=1e-4)
        # The middle of the layout's box, the sphere about it that holds every node, the turn
        space = header["space"]
        assert space["center"] == [350.0, 250.0, 0.0]
        assert (space["yaw"], space["pitch"]) == (15.0, 20.0)
        far = max(math.dist(space["center"], p) for p in at.values())
        assert far == pytest.approx(space["radius"], rel=1e-5)
        # The viewer orders the marks by depth itself
        assert "order" not in columns
        header, columns = _html_payload(g.plot(seed=1, backend="viewer")._repr_html_())
        assert header["space"] is None and "z" not in columns

    def test_a_view_starts_the_camera(self):
        def start(**view):
            plot = ec.karate_club().plot(dim=3, seed=1, backend="viewer", view=view or None)
            return _options(plot._repr_html_())["state"]["view"]

        assert start() is None
        assert start(yaw=40, pitch=-10, zoom=2, z=5) == {
            "x": 350.0, "y": 250.0, "zoom": 2.0, "z": 5.0, "yaw": 40.0, "pitch": -10.0,
        }  # fmt: skip
        # A turn is taken modulo 360, and one in range kept as it is
        assert start(yaw=400)["yaw"] == 40.0
        assert start(yaw=-180)["yaw"] == -180.0
        assert start(yaw=40.123456)["yaw"] == 40.123456

    def test_explore(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        p = ec.karate_club().plot(dim=3, seed=1, explore=True)
        assert "radialGradient" in p.svg and "Explore</a>" in p._repr_html_()
        (file,) = tmp_path.glob("ec-explore-*.html")
        header, columns = _html_payload(file.read_text(encoding="utf-8"))
        assert header["space"] is not None and len(columns["z"]) == 34


class TestRaises:
    @pytest.mark.parametrize(
        ("kw", "match"),
        [
            ({"layout": "circular"}, "circular layout is a 2D one"),
            ({"node_overlap": "remove"}, "node_overlap='remove' is for a 2D plot"),
            ({"node_overlap": 4}, "node_overlap=4 is for a 2D plot"),
            ({"edge_routing": "around"}, "edge_routing='around' is for a 2D plot"),
            ({"edge_routing": 2.0}, "edge_routing=2.0 is for a 2D plot"),
            ({"reduce": {"to": "core", "backdrop": True}}, "'backdrop' draws the graph"),
        ],
    )
    def test_what_3d_doesnt_draw(self, kw, match, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match=match):
            ec.karate_club().plot(dim=3, seed=1, **kw)
        assert not list(tmp_path.iterdir())

    @pytest.mark.parametrize("key", ["z", "yaw", "pitch"])
    def test_a_turn_in_2d(self, key):
        with pytest.raises(ValueError, match="are a 3D plot's"):
            ec.karate_club().plot(view={key: 1.0})

    @pytest.mark.parametrize("key", ["z", "yaw", "pitch"])
    def test_a_turn_is_a_number(self, key):
        with pytest.raises(TypeError):
            ec.karate_club().plot(dim=3, view={key: "up"})
        with pytest.raises((TypeError, ValueError)):
            ec.karate_club().plot(dim=3, view={key: float("nan")})
