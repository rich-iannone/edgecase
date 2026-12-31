"""Tests for the viewer: `Scene.payload()`, the scene as the bytes that `static/viewer.js` draws
with WebGL, and `plot(backend="viewer")`, the HTML that holds both.

The viewer itself runs in a browser, so these tests read what it's given, and not what it draws.
"""

import base64
import gzip
import hashlib
import html as html_mod
import json
import math
import random
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import edgecase as ec
import edgecase.reduction as reduction
import edgecase.svg_renderer as svg_renderer
import pytest
from edgecase._core import Scene

PAIRS = [("#3366cc", "#88aaee"), ("#cc3333", "#cc3333"), ("#22aa55", "#66dd99")]


def _payload(data):
    """The header and columns of a payload, each column as a tuple of its entries."""
    assert data[:4] == b"ECV1"
    (length,) = struct.unpack("<I", data[4:8])
    assert length % 4 == 0
    header = json.loads(data[8 : 8 + length])
    columns = {}
    for name, column in header["columns"].items():
        offset, count = column["offset"], column["length"]
        assert offset % 4 == 0 and offset >= 8 + length
        kind = {"f32": "f", "u32": "I"}[column["type"]]
        columns[name] = struct.unpack(f"<{count}{kind}", data[offset : offset + 4 * count])
    return header, columns


def _scene(curved=False, node_order=(0, 1, 2), edge_order=(0, 1, 2), bow=0.0):
    scene = Scene(200, 100, curved=curved, viewbox=(0.0, 0.0, 200.0, 100.0), colors=PAIRS)
    scene.set_nodes(
        ["a", "b", "c"], [20.0, 180.0, 100.0], [50.0, 50.0, 85.0], [10.0, 10.0, 5.0], [1] * 3,
        [1] * 3, [0.0] * 3, [1.0] * 3, list(node_order), ["{}"] * 3,
    )  # fmt: skip
    scene.set_edges(
        [0, 2, 2], [1, 0, 1], [0, 2, 0], [4.0, 1.0, 2.0], [0.6] * 3, [bow] * 3, [1.0] * 3,
        [None] * 3, list(edge_order), ["{}"] * 3,
    )  # fmt: skip
    return scene


def test_the_payload_holds_the_scenes_columns():
    data = _scene().payload()
    header, columns = _payload(data)
    assert (header["version"], header["nodes"], header["edges"]) == (1, 3, 3)
    assert (header["width"], header["height"], header["viewbox"]) == (200, 100, [0, 0, 200, 100])
    assert header["directed"] is False
    assert columns["x"] == (20.0, 180.0, 100.0) and columns["y"] == (50.0, 50.0, 85.0)
    assert columns["r"] == (10.0, 10.0, 5.0)
    assert columns["src"] == (0, 2, 2) and columns["tgt"] == (1, 0, 1)
    assert columns["color"] == (0, 2, 0) and columns["width"] == (4.0, 1.0, 2.0)
    # The columns whose entries are all the same are constants, and the order is left out when
    # it's the nodes' own
    assert header["constants"] == {
        "fill": 1, "border": 1, "border_width": 0.0, "border_opacity": 1.0,
        "opacity": pytest.approx(0.6), "bow": 0.0, "loop_size": 1.0,
    }  # fmt: skip
    assert set(columns) == {"x", "y", "r", "src", "tgt", "color", "width"}
    # The columns follow one another, from the end of the header to the end of the payload
    ends = sorted((c["offset"], c["offset"] + 4 * c["length"]) for c in header["columns"].values())
    assert ends[0][0] == 8 + struct.unpack("<I", data[4:8])[0] and ends[-1][1] == len(data)
    assert all(a[1] == b[0] for a, b in zip(ends, ends[1:]))
    # The colors in each theme, from 0 to 1
    assert header["colors"]["light"][0] == pytest.approx([0x33 / 255, 0x66 / 255, 0xCC / 255, 1])
    assert header["colors"]["dark"][0] == pytest.approx([0x88 / 255, 0xAA / 255, 0xEE / 255, 1])


def test_the_payload_is_in_drawing_order():
    header, columns = _payload(_scene(node_order=(2, 0, 1), edge_order=(1, 2, 0)).payload())
    # The nodes' order, which the viewer draws them in
    assert columns["order"] == (2, 0, 1)
    # The edges as they are drawn, highlighted ones last
    assert columns["src"] == (2, 2, 0) and columns["tgt"] == (0, 1, 1)
    assert columns["width"] == (1.0, 2.0, 4.0) and columns["color"] == (2, 0, 0)


def test_curved_edges_bow_out():
    header, _ = _payload(_scene(curved=True).payload())
    assert header["constants"]["bow"] == pytest.approx(0.2)
    # Parallel edges bow out further, from the curve's own
    header, _ = _payload(_scene(curved=True, bow=0.1).payload())
    assert header["constants"]["bow"] == pytest.approx(0.3)
    scene = _scene()
    scene.set_edges(
        [0, 2, 2], [1, 0, 1], [0] * 3, [1.0] * 3, [1.0] * 3, [0.0, 0.1, -0.1], [1.0] * 3,
        [None] * 3, [0, 1, 2], ["{}"] * 3,
    )  # fmt: skip
    _, columns = _payload(scene.payload())
    assert columns["bow"] == pytest.approx((0.0, 0.1, -0.1))


def _html_payload(html):
    encoded = re.search(
        r'<script type="application/octet-stream" class="ec-payload">([^<]+)<', html
    )
    return _payload(base64.b64decode(encoded.group(1)))


def _options(html):
    return json.loads(
        re.search(r'<script type="application/json" class="ec-options">([^<]+)<', html).group(1)
    )


def test_the_viewer_backend_holds_the_viewer_and_the_payload():
    g = ec.karate_club().cmty_louvain(attr_name="c")
    html = g.plot(backend="viewer", seed=1, color_by="c")._repr_html_()
    header, columns = _html_payload(html)
    assert (header["nodes"], header["edges"]) == (34, 78) and len(columns["x"]) == 34
    # The viewer's code, the runtime that defines the element, and the legend over it, as SVG
    assert html.count('<script type="module">') == 1 and svg_renderer._runtime_js() in html
    assert 'customElements.define("ec-graph"' in html
    assert 'class="ec-legend-layer"' in html and 'class="ec-legend"' in html
    # Not the SVG's nodes and edges, whose tooltips are in a table of their own
    drawing = html.split('class="ec-legend"')[0]
    assert "<circle" not in drawing and "<line" not in drawing and "data-attrs" not in html
    assert 'class="ec-tips"' in html
    # Each plot's root is its own
    ids = re.findall(r'<ec-graph id="([^"]+)"', html)
    again = g.plot(backend="viewer", seed=1, color_by="c")._repr_html_()
    assert len(ids) == 1 and ids != re.findall(r'<ec-graph id="([^"]+)"', again)
    with pytest.raises(ValueError, match="use one of 'auto', 'svg', 'png', 'viewer'"):
        g.plot(backend="webgl")


def _tips(html):
    """The viewer's tooltips: a dict for each node, in the nodes' order, and for each edge, in the
    order drawn."""
    packed = re.search(r'<script type="application/octet-stream" class="ec-tips">([^<]+)<', html)
    tables = json.loads(gzip.decompress(base64.b64decode(packed.group(1))))

    def rows(table):
        count = max((len(c) for c in table["c"] if isinstance(c, list)), default=0)
        return [
            {k: c[i] if isinstance(c, list) else c[str(i)] for k, c in zip(table["k"], table["c"])
             if isinstance(c, list) or str(i) in c}
            for i in range(count)
        ]  # fmt: skip

    return rows(tables["nodes"]), rows(tables["edges"])


def _svg_tips(svg, kind):
    found = re.findall(rf" data-{kind}=\"[^\"]*\" data-attrs='([^']*)'", svg)
    return [json.loads(html_mod.unescape(attrs)) for attrs in found]


def test_the_viewer_has_the_svgs_tooltips(monkeypatch):
    g = ec.karate_club().cmty_louvain(attr_name="c")
    g.set_edge_attrs("kind", "tie", edge_ids=[1, 2])
    opts = {"seed": 1, "theme": "light", "edge_routing": "straight", "color_by": "c"}
    html = g.plot(backend="viewer", **opts)._repr_html_()
    nodes, edges = _tips(html)
    svg = g.plot(backend="svg", **opts).svg
    by_id = {tip["id"]: tip for tip in nodes}
    assert len(by_id) == 34 and by_id == {tip["id"]: tip for tip in _svg_tips(svg, "node")}
    in_svg = _svg_tips(svg, "edge")
    assert sorted(edges, key=lambda tip: tip["id"]) == sorted(in_svg, key=lambda tip: tip["id"])
    assert by_id["1"] == {"id": "1", "label": "0", "faction": 1, "role": "Instructor", "c": 0}
    assert {"id": 2, "edge": "1 — 3", "kind": "tie"} in edges
    # The edges' rows are in the order they're drawn, which puts highlighted edges last
    html = g.plot(backend="viewer", seed=1, highlight=[30, 34])._repr_html_()
    nodes, edges = _tips(html)
    _, columns = _html_payload(html)
    # (whose ends the tooltip names in the order stored)
    ends = [{nodes[a]["id"], nodes[b]["id"]} for a, b in zip(columns["src"], columns["tgt"])]
    assert [set(tip["edge"].split(" — ")) for tip in edges] == ends
    assert ends[-1] == {"30", "34"}
    # A lean plot's too, whose SVG keeps the edges' tooltips in a table of its own
    full = _tips(g.plot(backend="viewer", **opts)._repr_html_())
    monkeypatch.setattr(svg_renderer, "LEAN_MIN", 10)
    plot = g.plot(backend="viewer", **opts)
    assert _tips(plot._repr_html_()) == full and ' data-e="' in plot.svg
    # (and is the static SVG, but for the legend's place)
    plain = {**opts, "color_by": None}
    assert g.plot(backend="viewer", **plain).svg == g.plot(backend="svg", **plain).svg


def test_the_viewers_tooltips_are_text():
    g = ec.Graph().add_nodes(["a", "b"]).add_edges([("a", "b")])
    g.set_node_attrs("note", {"a": "</script><img src=x onerror=alert(1)>"})
    html = g.plot(backend="viewer", seed=1)._repr_html_()
    # Gzipped in the page, so no markup of the graph's can end the script
    notes = [tip.get("note") for tip in _tips(html)[0]]
    assert "<img" not in html and "</script><img src=x onerror=alert(1)>" in notes
    # And shown as text
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    hover = js[js.index("function hover(") : js.index("// Pointers")]
    # (`el()` sets an element's text, and `append()` takes a string as text)
    assert 'line.append(el("b", undefined, k))' in hover and "innerHTML" not in hover


def test_the_viewer_follows_the_theme(tmp_path):
    g = ec.karate_club()
    # In the automatic theme, the viewer reads it from a variable that the page's scheme sets
    plot = g.plot(backend="viewer", seed=1)
    theme = _options(plot._repr_html_())["theme"]
    assert theme.startswith("var(--ect-")
    assert f"{theme[4:-1]}:light" in plot._repr_html_()
    # A saved file is in the light theme
    plot.save(tmp_path / "plot.html")
    assert _options((tmp_path / "plot.html").read_text())["theme"] == "light"
    for given in ("light", "dark"):
        html = g.plot(backend="viewer", seed=1, theme=given)._repr_html_()
        assert _options(html)["theme"] == given
        # The box's colors are variables of its own, in the plot's theme unless the theme control
        # gives it another
        bg = svg_renderer.LIGHT.bg if given == "light" else svg_renderer.DARK.bg
        root = re.search(r'<ec-graph id="([^"]+)"', html).group(1)
        base = re.search(rf"<style>#{root}\{{([^}}]+)\}}", html).group(1)
        assert re.search(r"background:var\(--ecv-\w+\);", _box(html))
        assert f":{bg};" in base and "var(--ect-" not in base


def test_the_viewer_has_the_svg_and_png_of_its_plot(tmp_path):
    g = ec.karate_club()
    # Edges aren't routed around nodes in the viewer, so its SVG is the straight-edged one
    opts = {"seed": 1, "theme": "light", "edge_routing": "straight"}
    viewer, vector = g.plot(backend="viewer", **opts), g.plot(backend="svg", **opts)
    assert viewer._svg.startswith("<svg") and "<circle" not in viewer._svg
    assert viewer.svg == vector.svg
    viewer.save(tmp_path / "plot.svg")
    assert (tmp_path / "plot.svg").read_text() == vector.svg
    assert viewer._repr_png_() == vector._repr_png_()
    routed = g.plot(backend="viewer", seed=1, theme="light").svg
    assert routed == viewer.svg and "<path" not in routed.split('class="ec-legend"')[0]


def test_an_empty_viewer_plot_is_an_svg():
    html = ec.Graph().plot(backend="viewer")._repr_html_()
    assert "ec-graph" not in html and "<svg" in html


def test_the_viewer_has_smaller_nodes(monkeypatch):
    g = ec.Graph().add_nodes(list(range(3000)))
    scene = svg_renderer.build_scene(g, layout="random", seed=1, backend="viewer")
    header, _ = _payload(scene.payload())
    assert header["constants"]["r"] < 2.5
    # And no limit to its size, but a warning past what a notebook should hold
    monkeypatch.setattr(svg_renderer, "PLOT_BYTES_MAX", 1000)
    monkeypatch.setattr(svg_renderer, "NOTEBOOK_BYTES_MAX", 1000)
    smaller = "backend='png' makes it smaller, as does plotting less of the graph with reduce="
    with pytest.warns(UserWarning, match=smaller) as caught:
        plot = ec.karate_club().plot(seed=1, backend="viewer")
    assert caught[0].filename == __file__
    # Its SVG is too large for it
    with pytest.raises(ValueError, match=r"The plot's SVG would take at least \d MB"):
        plot.svg


def test_the_svg_of_a_large_viewer_plot_warns(monkeypatch):
    plot = ec.karate_club().plot(seed=1, backend="viewer")
    monkeypatch.setattr(svg_renderer, "NOTEBOOK_BYTES_MAX", 1000)
    with pytest.warns(UserWarning, match="which the viewer shows more readily"):
        plot.svg


def _box(html):
    return re.search(r'<ec-graph id="[^"]+" style="([^"]+)"', html).group(1)


def test_the_viewer_can_fill_its_container():
    g = ec.karate_club()
    # By default it's the plot's size, or scaled down to fit, keeping its shape
    box = _box(g.plot(backend="viewer", seed=1)._repr_html_())
    assert "width:700px;aspect-ratio:700/500;max-width:100%" in box
    # A CSS width keeps the height, and the layout keeps the default canvas's shape
    plot = g.plot(backend="viewer", seed=1, width="100%", height=400)
    box = _box(plot._repr_html_())
    assert "width:100%;height:400px;max-width:100%" in box and "aspect-ratio" not in box
    header, _ = _html_payload(plot._repr_html_())
    assert (header["width"], header["height"]) == (560, 400)
    assert 'width="560" height="400"' in plot.svg
    assert "width:40em;" in _box(g.plot(backend="viewer", seed=1, width="40em")._repr_html_())
    with pytest.raises(ValueError, match="width='100%' needs backend='viewer'"):
        g.plot(width="100%")
    for bad in ("wide", "100", "-5px", "100%; color:red"):
        with pytest.raises(ValueError, match="isn't a CSS length"):
            g.plot(backend="viewer", width=bad)


def test_the_viewers_legend_keeps_its_size():
    g = ec.karate_club().cmty_louvain(attr_name="c")
    pad = svg_renderer._LEGEND_PAD

    def layer_size(html):
        layer = re.search(r'<div class="ec-legend-layer"([^>]*)><svg [^>]*>', html)
        # At the bottom left
        assert "left:0;bottom:0" in layer.group(1)
        # In pixels, the same whatever the plot's size, for the viewer to fold when it's small
        size = re.search(r'width="(\d+)" height="(\d+)" viewBox="0 0 (\d+) (\d+)"', layer.group(0))
        lw, lh = int(size.group(1)), int(size.group(2))
        assert (size.group(3), size.group(4)) == (str(lw), str(lh))
        return lw, lh

    for width in (700, "100%"):
        html = g.plot(backend="viewer", seed=1, color_by="c", width=width)._repr_html_()
        # The title and the communities after it, in a row
        lw, lh = layer_size(html)
        swatches = html.split("ec-legend-layer")[1].count("<circle")
        assert swatches > 2 and swatches * 40 < lw < 700 and lh == 2 * pad
    # A narrow plot's wraps
    lw, lh = layer_size(g.plot(backend="viewer", seed=1, color_by="c", width=120)._repr_html_())
    assert lw <= 120 and lh >= 2 * pad + svg_renderer._LEGEND_ROW
    # Without a legend there's no layer
    html = ec.karate_club().plot(backend="viewer", seed=1)._repr_html_()
    assert 'class="ec-legend-layer"' not in html


def _legend_place(svg):
    vb = [float(v) for v in re.search(r'viewBox="([^"]+)"', svg).group(1).split()]
    move = re.search(r'class="ec-legend" transform="translate\(([-\d.]+) ([-\d.]+)\) scale', svg)
    drawing = svg.split('class="ec-legend"')[0]
    bottom = max(
        float(cy) + float(r)
        for cy, r in re.findall(r'<circle cx="[-\d.]+" cy="([-\d.]+)" r="([\d.]+)"', drawing)
    )
    return vb, float(move.group(1)), float(move.group(2)), bottom


def test_the_viewers_legend_is_a_band_below_the_drawing():
    g = ec.karate_club()
    viewer = g.plot(backend="viewer", seed=1, color_by="faction")
    vb, x, y, bottom = _legend_place(viewer.svg)
    unit = vb[3] / 500
    pad = svg_renderer._LEGEND_PAD
    # At the bottom left of the viewer's SVG, as the viewer has it, below the nodes
    assert x == pytest.approx(vb[0] + pad * unit, abs=0.1)
    assert y == pytest.approx(vb[1] + vb[3] - 2 * pad * unit, abs=0.1)
    assert bottom < y
    # and the home view frames the drawing above it
    assert viewer.view == viewer._home and viewer.view["zoom"] == 1
    # The static SVG keeps it at the top right
    vb, x, y, _ = _legend_place(g.plot(backend="svg", seed=1, color_by="faction").svg)
    assert y == pytest.approx(vb[1], abs=0.1) and x > vb[0] + vb[2] / 2


def test_the_legend_row_wraps():
    items = [
        ("node", ("#111111", "#eeeeee"), "business"),
        ("node", ("#222222", "#dddddd"), "private person"),
    ]
    swatches = {"kind": "swatches", "title": "kind", "items": items}
    ramp = {"kind": "ramp", "title": "degree", "scale": "diverging", "ends": (1, 17, 8)}
    ramp["missing"] = True
    pad = svg_renderer._LEGEND_PAD
    marks, w, h = svg_renderer._legend_row([swatches, ramp], 1000)
    # A row, the ramp's values in order along it: low, its two halves split by the midpoint, high
    assert h == 2 * pad and w < 1000 and {m[2] for m in marks if m[0] == "text"} == {pad}
    texts = [m[3] for m in marks if m[0] == "text"]
    assert texts == ["kind", "business", "private person", "degree", "1", "8", "17", "no value"]
    bars = [m for m in marks if m[0] == "bar"]
    x = {m[3]: m[1] for m in marks if m[0] == "text"}
    assert x["1"] < bars[0][1] < bars[0][2] < x["8"] < bars[1][1] < bars[1][2] < x["17"]
    # (which share one gradient from the first's start to the second's end)
    assert bars[0][5:] == bars[1][5:] == (bars[0][1], bars[1][2])
    colors = svg_renderer._Colors("light")
    svg = svg_renderer._svg_legend(marks, colors, colors.theme)
    assert svg.count("<linearGradient") == 1 and svg.count('fill="url(#ec-ramp-') == 2
    # Narrow, a block's items wrap to go on under its first
    marks, w, h = svg_renderer._legend_row([swatches, ramp], 230)
    assert w <= 230 and h > 2 * pad + svg_renderer._LEGEND_ROW
    business, person = [m for m in marks if m[0] == "node"]
    assert business[3] == person[3] > 0 and person[1] == business[1] + svg_renderer._LEGEND_ROW
    # As keys, each swatch's box is around it
    keys = svg_renderer._svg_legend(marks, colors, colors.theme, keys=True)
    assert f'<rect x="{business[3] - 4:g}"' in keys and keys.count('class="ec-key"') == 2


def test_the_viewers_look():
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    style = js[js.index("const STYLE") :]
    # A light border, controls of glass over the drawing until the plot is hovered, and the
    # panel's tabs marked as changed without growing
    assert ".ec-viewer::after" in style and "--ec-glass" in style and "backdrop-filter" in style
    assert ":is(:hover, :focus-within) .ec-controls button" in style
    assert "[role=tab].ec-changed::after" in style and "position: absolute" in style
    # The legend's folding and the hint over it
    assert "LEGEND_SHARE * canvas.clientHeight" in js and "--ec-legend-h" in js
    # Zoomed in, the arrowheads grow and darken, no longer than their nodes are across, and a
    # border is at most half its node's radius
    shader = js[js.index("const LINK_VS") : js.index("const LINK_FS")]
    assert "HEAD_GROW" in shader and "HEAD_GAIN" in shader and "rb / (4.0 * base)" in shader
    points = js[js.index("const POINT_VS") : js.index("const POINT_FS")]
    assert "min(st.y * u_line, 0.5 * nd.z * u_unit)" in points


def test_the_viewer_shows_full_screen():
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    # The plot's box, or an overlay over the window where the page doesn't allow that
    assert "requestFullscreen" in js and "ec-expanded" in js and "ec-legend-folded" in js


def test_the_viewers_code_is_ascii():
    # It is inlined in pages that may not say how they are encoded
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_bytes()
    assert js.isascii() and b"export function mount(" in js and b"export function parse(" in js
    small = (Path(svg_renderer.__file__).parent / "static" / "viewer.min.js").read_bytes()
    assert small.isascii() and b" as mount," in small and b" as parse}" in small


def test_the_minified_runtime_is_up_to_date():
    # `scripts/minify_viewer.py` writes it, after changing `viewer.js`, with the hash of what it
    # minified on its first line
    static = Path(svg_renderer.__file__).parent / "static"
    digest = hashlib.sha256((static / "viewer.js").read_bytes()).hexdigest()
    head = (static / "viewer.min.js").read_text().split("\n", 1)[0]
    assert head == f"// edgecase's viewer.js, minified by scripts/minify_viewer.py, sha256 {digest}"
    assert svg_renderer._runtime_file() == static / "viewer.min.js"
    assert len(svg_renderer._runtime_js()) < 0.6 * (static / "viewer.js").stat().st_size


def test_the_runtime_is_the_viewers_code_while_the_minified_one_is_out_of_date(
    tmp_path, monkeypatch
):
    (tmp_path / "static").mkdir()
    source, small = tmp_path / "static" / "viewer.js", tmp_path / "static" / "viewer.min.js"
    source.write_text("export function mount() {}\n")
    monkeypatch.setattr(svg_renderer, "__file__", str(tmp_path / "svg_renderer.py"))
    # None, one of another `viewer.js`, and one of this one
    assert svg_renderer._runtime_file() == source
    small.write_text(f"// sha256 {hashlib.sha256(b'other').hexdigest()}\nexport{{}};\n")
    assert svg_renderer._runtime_file() == source
    small.write_text(f"// sha256 {hashlib.sha256(source.read_bytes()).hexdigest()}\nexport{{}};\n")
    assert svg_renderer._runtime_file() == small


def test_a_page_can_carry_the_runtime_once(tmp_path, monkeypatch):
    monkeypatch.setattr(svg_renderer, "_runtime", "inline")
    js = svg_renderer._runtime_js()
    plot = ec.karate_club().plot(backend="viewer", seed=1)
    # The element alone, which holds no code, and with the runtime after it, by default
    alone = plot.as_raw_html(runtime="none")
    assert alone.endswith("</ec-graph></div>") and '<script type="module"' not in alone
    assert plot.as_raw_html() == plot._repr_html_() == f"{alone}\n{ec.runtime_tags()}"
    assert ec.runtime_tags() == f'<script type="module">\n{js}</script>'
    # With a nonce for the page's policy, or from a file
    assert ec.runtime_tags(nonce="r4nd0m").startswith('<script type="module" nonce="r4nd0m">\n')
    tag = ec.runtime_tags(nonce='a"b', src="/assets/ec-graph.js?v=1&x=2")
    assert tag == (
        '<script type="module" src="/assets/ec-graph.js?v=1&amp;x=2" nonce="a&quot;b"></script>'
    )
    ec.write_runtime(tmp_path / "ec-graph.js")
    assert (tmp_path / "ec-graph.js").read_text() == js
    # For the plots of a notebook, or of a page rendered from one, until set again; a file
    # always has it
    ec.set_runtime("none")
    assert plot._repr_html_() == plot.as_raw_html() == alone
    assert plot.as_raw_html(runtime="inline").endswith(f"{js}</script>")
    plot.save(tmp_path / "plot.html")
    assert (tmp_path / "plot.html").read_text().count(js) == 1
    ec.set_runtime("inline")
    assert plot._repr_html_().endswith(f"{js}</script>")
    # The other renderings hold their own code
    svg = ec.karate_club().plot(seed=1)
    assert svg.as_raw_html(runtime="none") == svg.as_raw_html() == svg._repr_html_()
    for bad in (lambda: ec.set_runtime("cdn"), lambda: plot.as_raw_html(runtime="once")):
        with pytest.raises(ValueError, match="use one of 'inline', 'none'"):
            bad()


def test_the_viewers_options_stay_in_their_script():
    # An argument's source can hold what would end the script
    name = "</script><b>"
    g = ec.karate_club()
    ids = g.get_node_ids(limit=None)
    g.set_node_attrs(name, {v: str(v % 3) for v in ids}, nodes=ids)
    html = g.plot(backend="viewer", seed=1, color_by=name)._repr_html_()
    raw = re.search(r'class="ec-options">([^<]+)<', html).group(1)
    assert "\\u003c/script>" in raw
    assert dict(_options(html)["call"]["args"])["color_by"] == json.dumps(name)


def test_the_payload_has_what_the_controls_start_from():
    g = ec.karate_club()
    header, _ = _html_payload(g.plot(backend="viewer", seed=1)._repr_html_())
    style = header["style"]
    assert set(style) == {"node_size", "edge_width", "edge_opacity", "own_opacity", "curved"}
    assert style["curved"] is False and style["edge_opacity"] == pytest.approx(0.4)
    assert style["own_opacity"] is False
    # The nodes' radii and the edges' widths are the style's, where nothing encodes them
    assert header["constants"]["r"] == pytest.approx(style["node_size"])
    assert header["constants"]["width"] == pytest.approx(style["edge_width"])
    html = g.plot(backend="viewer", seed=1, curved_edges=True, node_size=9, edge_width=2)
    style = _html_payload(html._repr_html_())[0]["style"]
    assert style["curved"] is True and (style["node_size"], style["edge_width"]) == (9, 2)
    # A scene that isn't a plot's has none
    assert _payload(_scene().payload())[0]["style"] is None


def test_the_payload_has_the_highlighted_edges_levels():
    g = ec.karate_club()
    header, columns = _html_payload(
        g.plot(backend="viewer", seed=1, highlight=[1, 2, 3])._repr_html_()
    )
    level = columns.get("level") or (header["constants"]["level"],) * header["edges"]
    assert {0, 2} <= set(level) <= {0, 1, 2}
    base = columns.get("base_width") or (header["constants"]["base_width"],) * header["edges"]
    width = columns["width"]
    w = header["style"]["edge_width"]
    for lv, b, wd in zip(level, base, width):
        want = b if lv == 0 else max(1.3 * b, 1.0) if lv == 1 else max(2 * b, 1.5)
        assert wd == pytest.approx(want, rel=1e-6)
    assert all(b == pytest.approx(w) for b in base)
    # Without highlighting there are no levels
    header, columns = _html_payload(g.plot(backend="viewer", seed=1)._repr_html_())
    assert "level" not in columns and "level" not in header["constants"]


def test_the_viewer_has_the_call_for_its_code():
    g = ec.karate_club().cmty_louvain(attr_name="c")
    html = g.plot(backend="viewer", seed=1, color_by="c", width=700, highlight=[1, 2])._repr_html_()
    call = _options(html)["call"]
    # The parameters in order, and the arguments that aren't the defaults, as Python source
    assert call["params"][:3] == ["layout", "dim", "color_by"] and "self" not in call["params"]
    assert dict(call["args"]) == {
        "color_by": '"c"', "seed": "1", "highlight": "[1, 2]", "backend": '"viewer"',
    }  # fmt: skip
    # Not the file it was written to
    plot = g.plot(backend="viewer", seed=1, output=None)
    assert "output" not in dict(_options(plot._repr_html_())["call"]["args"])
    assert svg_renderer._source(("a", 1)) == '("a", 1)' and svg_renderer._source(("a",)) == '("a",)'
    assert svg_renderer._source({"x": [1.5, None]}) == '{"x": [1.5, None]}'


def test_the_viewer_knows_whether_the_nodes_size_moves_them():
    g = ec.karate_club()
    assert _options(g.plot(backend="viewer", seed=1)._repr_html_())["moves"] is True
    for opts in ({"node_overlap": "allow"}, {"layout": "circular"}):
        assert _options(g.plot(backend="viewer", seed=1, **opts)._repr_html_())["moves"] is False


def test_the_viewer_can_change_its_theme():
    html = ec.karate_club().plot(backend="viewer", seed=1, theme="light")._repr_html_()
    root = re.search(r'<ec-graph id="([^"]+)"', html).group(1)
    # Its variables in each theme the control can choose, the automatic one following the page
    for name in ("ec-light", "ec-dark", "ec-auto"):
        assert f"#{root}.{name}{{" in html
    assert f"@media (prefers-color-scheme: dark){{#{root}.ec-auto{{" in html
    assert svg_renderer.DARK.bg in html


def test_the_viewer_has_its_controls():
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    # A panel behind a button, of tabs, that docks in a wide box, and writes the call
    for part in ('"Settings"', '"tablist"', '"Copy as code"', "aria-expanded", "ec-docked"):
        assert part in js


def _label_texts(html):
    packed = re.search(r'<script type="application/octet-stream" class="ec-labels">([^<]+)<', html)
    return packed and json.loads(gzip.decompress(base64.b64decode(packed.group(1))))


def test_the_viewer_has_the_labels():
    g = ec.les_miserables()
    html = g.plot(backend="viewer", seed=1, label_by="label")._repr_html_()
    header, columns = _html_payload(html)
    # What the plot draws at most, and the order in which the viewer chooses again for the view
    labels = header["labels"]
    assert (labels["show"], labels["limit"], labels["auto"]) == (True, 30, 30)
    assert labels["font_size"] > 0
    assert sorted(columns["label_order"]) == list(range(77))
    color = columns.get("label_color") or (header["constants"]["label_color"],) * 77
    assert len(color) == 77
    # The texts, out of the payload, as the tooltips are
    texts = _label_texts(html)
    assert len(texts["nodes"]) == 77 and "Valjean" in texts["nodes"] and texts["edges"] is None
    # Which the viewer has without show_labels= too, for its control to show them
    html = g.plot(backend="viewer", seed=1, show_labels=False, max_labels=5)._repr_html_()
    labels = _html_payload(html)[0]["labels"]
    assert (labels["show"], labels["limit"], labels["auto"]) == (False, 5, 30)
    assert len(_label_texts(html)["nodes"]) == 77
    assert dict(_options(html)["call"]["args"])["max_labels"] == "5"
    # A small graph's are all drawn
    labels = _html_payload(ec.karate_club().plot(backend="viewer", seed=1)._repr_html_())[0]
    assert (labels["labels"]["limit"], labels["labels"]["auto"]) == (None, None)
    # The scene that isn't a plot's has none
    assert _payload(_scene().payload())[0]["labels"] is None


def test_the_viewer_has_the_edges_labels_in_drawing_order():
    g = ec.karate_club()
    g.set_edge_attrs("tag", {i: f"e{i}" for i in g.get_edge_ids()})
    html = g.plot(backend="viewer", seed=1, edge_label_by="tag", highlight=[30, 34])._repr_html_()
    # As the tooltips are, highlighted edges last
    edges = _label_texts(html)["edges"]
    assert edges == [f"e{tip['id']}" for tip in _tips(html)[1]]
    assert len(edges) == 78 and len(set(edges)) == 78


def test_the_viewer_has_a_labels_tab():
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    assert 'tab: "Labels"' in js and "function labelLayer(" in js and 'name: "max_labels"' in js


def test_the_payload_has_the_self_loops_sizes():
    scene = _scene()
    scene.set_edges(
        [0, 0, 1], [0, 0, 2], [0] * 3, [1.0] * 3, [1.0] * 3, [0.0] * 3, [1.0, 1.6, 1.0],
        [None] * 3, [0, 1, 2], ["{}"] * 3,
    )  # fmt: skip
    _, columns = _payload(scene.payload())
    assert columns["loop_size"] == pytest.approx((1.0, 1.6, 1.0))
    # A multigraph's, as the SVG draws them
    g = ec.Graph(directed=True).add_nodes(["a", "b"])
    g.add_edges([("a", "a"), ("a", "a"), ("a", "b")])
    header, columns = _html_payload(g.plot(backend="viewer", seed=1)._repr_html_())
    assert header["directed"] is True

    def col(name):
        return columns.get(name) or (header["constants"][name],) * header["edges"]

    loops = sorted(k for s, t, k in zip(col("src"), col("tgt"), col("loop_size")) if s == t)
    assert len(loops) == 2 and loops[0] == 1.0 and loops[1] > 1.0


def test_the_viewer_has_the_edges_tone_and_the_shading(monkeypatch):
    g = ec.karate_club()
    options = _options(g.plot(backend="viewer", seed=1)._repr_html_())
    # "auto" is what backend="auto" would draw: SVG here, so "over"
    assert options["tone"] == {"value": "auto", "auto": "over"} and options["shade"] is False
    html = g.plot(backend="viewer", seed=1, edge_tone="log", shade=True)._repr_html_()
    options = _options(html)
    assert options["tone"] == {"value": "log", "auto": "over"} and options["shade"] is True
    assert dict(options["call"]["args"])["edge_tone"] == '"log"'
    # And "log" where it would draw images
    monkeypatch.setattr(svg_renderer, "SVG_ELEMENTS_MAX", 50)
    assert _options(g.plot(backend="viewer", seed=1)._repr_html_())["tone"]["auto"] == "log"


def test_a_3d_plot_in_the_viewer_spins_until_touched():
    g = ec.karate_club()
    assert "spin" not in _options(g.plot(backend="viewer", dim=3, seed=1)._repr_html_())
    options = _options(g.plot(backend="viewer", dim=3, seed=1, spin=-7.5)._repr_html_())
    assert options["spin"] == -7.5 and dict(options["call"]["args"])["spin"] == "-7.5"
    # 0 keeps the camera still
    assert "spin" not in _options(g.plot(backend="viewer", dim=3, seed=1, spin=0)._repr_html_())
    with pytest.raises(ValueError, match="backend='viewer'"):
        g.plot(dim=3, seed=1, spin=8)
    with pytest.raises(ValueError, match="use dim=3"):
        g.plot(backend="viewer", seed=1, spin=8)
    for bad in ["fast", True, math.inf]:
        with pytest.raises(TypeError, match="spin takes a finite number"):
            g.plot(backend="viewer", dim=3, seed=1, spin=bad)
    # The viewer turns the yaw, pausing under a mouse and out of sight, and stops once pressed
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    assert "cam.yaw = wrapYaw(cam.yaw + (options.spin * Math.min(now - last, 50)) / 1000)" in js
    assert 'root.addEventListener("pointerdown", stop, { capture: true })' in js
    assert "new IntersectionObserver(" in js and "if (done || over || !seen || !space)" in js


def test_the_viewer_draws_arrowheads_self_loops_and_the_log_tone():
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    shader = js[js.index("const LINK_VS") : js.index("const LINK_FS")]
    # The arrowhead's corners after the strip, a self-loop's two cubic curves, and the edges
    # trimmed at the nodes' borders
    assert "u_directed" in shader and "a_loop_size" in shader and "cubic(" in shader
    assert "Self-loops aren't drawn" not in js and "[1, 1, 2, 0, 2, 0, 2, 1, 2, 2]" in js
    # The log tone, opaque at the view's densest pixel, and the spheres' gradient
    assert "u_lone" in js and "PEAK_FS" in js and "function loneAt(" in js
    assert "vec2(-0.35, 0.35)" in js and "1.5 * v_r" in js
    # Their controls, and the picker takes self-loops
    assert 'name: "edge_tone"' in js and 'name: "shade"' in js and "function loopPoints(" in js


def test_the_payload_has_what_the_selection_draws():
    g = ec.karate_club()
    html = g.plot(backend="viewer", seed=1)._repr_html_()
    header, columns = _html_payload(html)
    select = header["select"]
    assert set(select) == {
        "accent", "accent_border", "muted", "muted_border", "label", "muted_label", "edge",
        "node_colors", "edge_colors",
    }  # fmt: skip
    assert (select["node_colors"], select["edge_colors"]) == (False, False)
    # Its colors are in the table, after the scene's, which the SVG has
    light = header["colors"]["light"]
    assert all(select[k] < len(light) for k in select if k not in ("node_colors", "edge_colors"))
    assert len(header["colors"]["dark"]) == len(light)
    # The nodes' IDs, in two halves
    hi = columns.get("node_id_hi") or (header["constants"]["node_id_hi"],) * 34
    assert sorted(columns["node_id"]) == list(range(1, 35)) and set(hi) == {0}
    assert [int(tip["id"]) for tip in _tips(html)[0]] == list(columns["node_id"])
    # The columns without highlighting are the plot's own where it has none
    assert not any(name.startswith("base_") and name != "base_width" for name in columns)
    html = g.plot(backend="viewer", seed=1, color_by="faction", highlight=[1, 2, 3])._repr_html_()
    header, columns = _html_payload(html)
    assert header["select"]["node_colors"] is True
    assert sorted(columns["base_label_order"]) == list(range(34))
    fill = columns.get("base_fill") or (header["constants"]["base_fill"],) * 34
    assert len(set(fill)) == 2 and set(fill) != set(columns.get("fill") or ())
    assert len(columns.get("base_color") or (header["constants"]["base_color"],) * 78) == 78
    # A scene that isn't a plot's has no selection
    assert _payload(_scene().payload())[0]["select"] is None


def test_the_payload_has_the_legends_keys():
    g = ec.karate_club()
    for e in g.get_edge_ids(limit=None):
        g.set_edge_attrs("kind", "strong" if e % 3 else "weak", edge_ids=[e])
    html = g.plot(backend="viewer", seed=1, color_by="faction", edge_color_by="kind")._repr_html_()
    header, columns = _html_payload(html)
    # The swatches' places, plus 1, in the order the legend draws them
    assert set(columns["node_key"]) == {1, 2} and set(columns["edge_key"]) == {3, 4}
    key = r'<g class="ec-key" data-key="(\d+)" data-block="(\d+)"[^>]*aria-label="([^"]+)"'
    keys = re.findall(key, html)
    assert keys == [("0", "0", "1"), ("1", "0", "2"), ("2", "1", "strong"), ("3", "1", "weak")]
    # The edges by their kind, in drawing order, as the tooltips have them
    kinds = [tip["kind"] for tip in _tips(html)[1]]
    assert [{"strong": 3, "weak": 4}[k] for k in kinds] == list(columns["edge_key"])
    # Edges colored by their nodes' groups: those within each, and those between
    html = g.plot(backend="viewer", seed=1, edge_color_by="faction")._repr_html_()
    header, columns = _html_payload(html)
    assert set(columns["edge_key"]) == {1, 2, 3} and header["constants"]["node_key"] == 0
    assert html.count('class="ec-key"') == 3
    # Not in the SVG, nor without a legend
    svg = g.plot(backend="svg", seed=1, color_by="faction", edge_color_by="kind").svg
    assert "ec-key" not in svg
    html = g.plot(backend="viewer", seed=1, color_by="faction", legend=False)._repr_html_()
    header, columns = _html_payload(html)
    assert "node_key" not in columns and "node_key" not in header["constants"]


def test_an_edge_colored_as_an_end_has_its_key():
    # An edge colored as its source or target is of that node's swatch, which hides it
    g = ec.karate_club().to_directed()
    for end, side in [("source", "src"), ("target", "tgt")]:
        html = g.plot(backend="viewer", seed=1, color_by="faction", edge_color_by=end)._repr_html_()
        header, columns = _html_payload(html)
        assert set(columns["node_key"]) == {1, 2}
        assert list(columns["edge_key"]) == [columns["node_key"][i] for i in columns[side]]
        assert html.count('class="ec-key"') == 2
        # The edges' colors are the nodes' own, and a selected edge keeps its
        assert header["select"]["edge_colors"] is True
        assert list(columns["base_color" if "base_color" in columns else "color"]) == [
            columns["fill"][i] for i in columns[side]
        ]


def test_the_groups_past_the_legend_have_their_places():
    # More groups than colors: the legend lists the 10 largest and the nodes without a value,
    # and the line of how many more stands for the rest, by their places after those
    g = ec.karate_club()
    ids = sorted(g.get_node_ids())
    kinds = ["z"] * 10 + ["m"] * 6 + ["a"] * 3 + [f"s{k:02}" for k in range(14)]
    g.set_node_attrs("kind", dict(zip(ids, kinds)))
    html = g.plot(backend="viewer", seed=1, color_by="kind")._repr_html_()
    header, columns = _html_payload(html)
    key = r'<g class="ec-key" (data-\w+="[\d ]+") data-block="0"[^>]*aria-label="([^"]+)"'
    keys = re.findall(key, html)
    assert len(keys) == 12 and keys[0] == ('data-key="0"', "z")
    assert keys[-2:] == [('data-rest="11 18"', "and 7 more"), ('data-key="10"', "no value")]
    # Each node of the rest has its own place, after the swatches' 11
    kind = dict(zip(ids, kinds))
    place = {kind.get(i): k for i, k in zip(columns["node_id"], columns["node_key"])}
    assert [place[f"s{k:02}"] for k in range(7, 14)] == list(range(12, 19))
    assert place["z"] == 1 and place[None] == 11
    # Their values, for filters of values, after the swatches'
    options = _options(html)
    assert len(options["keys"]) == 11 and options["keys"][-1]["value"] is None
    values = [f"s{k:02}" for k in range(7, 14)]
    assert options["rest"] == [{"attr": "kind", "of": "nodes", "values": values}]
    # With their sources, unless they are all strings
    g.set_node_attrs("kind", dict(zip(ids, range(34))))
    rest = _options(g.plot(backend="viewer", seed=1, color_by="kind")._repr_html_())["rest"]
    assert rest[0]["values"] == list(range(10, 34)) == [int(s) for s in rest[0]["sources"]]
    # And none without more groups than colors
    html = g.plot(backend="viewer", seed=1, color_by="faction")._repr_html_()
    assert "rest" not in _options(html) and "data-rest" not in html


def _filters(header, columns):
    """The payload's filters by name, each with its values, NaN for none."""
    out = {}
    for f in header["filters"]:
        count = header[f["of"]]
        values = columns.get(f["column"]) or (header["constants"][f["column"]],) * count
        out[f["name"]] = {**f, "values": [v + f["min"] for v in values]}
    return out


def test_the_payload_has_the_numeric_attributes_to_filter_by():
    g = ec.karate_club()
    ids = g.get_node_ids(limit=None)
    for i in ids:
        if i % 7:
            g.set_node_attrs("age", 18 + i, nodes=[i])
        g.set_node_attrs("score", 0.5 * i, nodes=[i])
        g.set_node_attrs("vip", i % 2 == 0, nodes=[i])
        g.set_node_attrs("group", "a" if i % 2 else "b", nodes=[i])
        g.set_node_attrs("mixed", i if i > 1 else "one", nodes=[i])
        g.set_node_attrs("huge", 10**400 if i == 1 else i, nodes=[i])
        g.set_node_attrs(
            "odd", float("nan") if i == 1 else float("inf") if i == 2 else 1.0 * i, nodes=[i]
        )
    for e in g.get_edge_ids(limit=None):
        g.set_edge_attrs("eid", e, edge_ids=[e])
        g.set_edge_attrs("same", 3, edge_ids=[e])
    header, columns = _html_payload(g.plot(backend="viewer", seed=1)._repr_html_())
    found = _filters(header, columns)
    # The nodes' degree, then their attributes and the edges' in the order they first appear,
    # those of ints or floats (not bools) with two values or more
    assert list(found) == ["degree", "faction", "age", "score", "odd", "eid"]
    assert [found[k]["of"] for k in found] == ["nodes"] * 5 + ["edges"]
    assert [f["column"] for f in header["filters"]] == [f"filter_{k}" for k in range(6)]
    assert [found[k]["integer"] for k in found] == [True, True, True, False, False, True]
    # Each node's value, in the nodes' order, none for a value that is missing or not finite
    order = columns["node_id"]
    age = found["age"]
    assert (age["min"], age["max"], age["missing"]) == (19, 52, 4)
    assert [None if v != v else v for v in age["values"]] == [
        None if i % 7 == 0 else 18 + i for i in order
    ]
    assert found["score"]["values"] == [0.5 * i for i in order]
    assert found["odd"]["missing"] == 2 and found["odd"]["min"] == 3
    assert found["degree"]["values"] == [g.get_degree(i) for i in order]
    # The edges' in the order drawn, as their tooltips are
    assert found["eid"]["values"] == [
        tip["id"] for tip in _tips(g.plot(backend="viewer", seed=1)._repr_html_())[1]
    ]
    # A float far from 0 keeps its precision, as the column holds it less the least
    g = ec.Graph().add_nodes(["a", "b", "c"]).add_edges([("a", "b"), ("b", "c")])
    g.set_node_attrs("t", [1e9 + 0.25, 1e9 + 0.5, 1e9 + 0.75], nodes=["a", "b", "c"])
    found = _filters(*_html_payload(g.plot(backend="viewer", seed=1)._repr_html_()))
    assert sorted(found["t"]["values"]) == [1e9 + 0.25, 1e9 + 0.5, 1e9 + 0.75]
    # A directed graph's degree counts the edges in and out
    g = ec.Graph(directed=True).add_nodes(["a", "b", "c"])
    g.add_edges([("a", "b"), ("a", "c"), ("b", "a")])
    header, columns = _html_payload(g.plot(backend="viewer", seed=1)._repr_html_())
    degree = dict(zip(columns["node_id"], _filters(header, columns)["degree"]["values"]))
    assert sorted(degree.values()) == [1, 2, 3]
    assert degree == {
        i: g.get_in_degree(i) + g.get_out_degree(i) for i in g.get_node_ids(limit=None)
    }


def test_the_payload_filters_by_degree_and_weight_unless_attributes_have_their_names():
    g = ec.les_miserables()
    found = _filters(*_html_payload(g.plot(backend="viewer", seed=1)._repr_html_()))
    assert list(found) == ["degree", "weight"]
    # Whole weights are ints
    assert (found["weight"]["of"], found["weight"]["integer"]) == ("edges", True)
    assert (found["weight"]["min"], found["weight"]["max"]) == (1, 31)
    g = ec.Graph().add_nodes(["a", "b", "c"]).add_edges([("a", "b"), ("b", "c"), ("c", "a")])
    g.set_edge_attrs("weight", [0.5, 1.5, 2.0], edge_ids=g.get_edge_ids(limit=None))
    found = _filters(*_html_payload(g.plot(backend="viewer", seed=1)._repr_html_()))
    # Every node's degree is 2, which leaves nothing to filter by
    assert list(found) == ["weight"] and found["weight"]["integer"] is False
    # An attribute named for them takes their place, here as one that isn't a number
    g.add_nodes(["d"]).add_edges([("a", "d")])
    g.set_node_attrs("degree", ["low", "high", "low", "low"], nodes=["a", "b", "c", "d"])
    found = _filters(*_html_payload(g.plot(backend="viewer", seed=1)._repr_html_()))
    assert "degree" not in found
    # None for a scene that isn't a plot's, and none at all for a graph without numbers
    assert _payload(_scene().payload())[0]["filters"] is None
    g = ec.Graph().add_nodes(["a", "b", "c", "d"])
    g.add_edges([("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")])
    assert _html_payload(g.plot(backend="viewer", seed=1)._repr_html_())[0]["filters"] == []


def test_the_viewer_has_a_filter_tab():
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    # Each filter is a column, a range and a histogram that brushes it, and hides what is out
    # of it, as the legend's swatches do; both are in the copied code, as filters=
    assert "function filterTab(" in js and "ec-hist" in js and "ec-brush" in js
    assert "Add a filter" in js and "hidden while filtered" in js
    assert 'args.set("filters"' in js and "The filters aren't in the code" not in js


def test_the_viewer_captures_the_view():
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    # "Capture view" by the zoom buttons, by the C key and in the View tab, which writes the call
    # with view=; "Copy as code" leaves the camera out
    assert "ICONS.camera" in js and "Capture view, as code (C)" in js and "C: () => capture()" in js
    assert 'if (name === "View") page.append(cameraField())' in js and "capture(true)" in js
    assert 'args.delete("view");\n      if (withView) args.set("view", viewSource());' in js
    # Where the buttons would reach the legend, the camera leaves them
    assert "function fitButtons(" in js
    # With the nodes' positions and their frame once the simulation has moved them or plot()
    # placed them; the state has them as they were when it last paused or settled, and takes
    # them unless they are where it has them
    assert '`"positions": ${positions}`, `"frame": ${frame}`' in js and "function nodePlaces(" in js
    assert "const placedNow = () => sim.moved || placedGiven;" in js
    assert js.count("keepNodes();") == 4 and "function placeNodes(positions)" in js
    # The call's parameters have view=, for the code's order
    html = ec.karate_club().plot(backend="viewer", seed=1)._repr_html_()
    params = _options(html)["call"]["params"]
    assert params.index("highlight_edges") < params.index("view") < params.index("backend")


def test_the_viewer_selects_searches_and_filters():
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    # A click or a lasso selects, drawn as highlight= draws it, and written as it
    assert "function clickAt(" in js and "function lassoEnd(" in js and "ec-lasso" in js
    assert "function relook(" in js and 'args.set("highlight_edges"' in js
    # The search pill, and the legend's swatches as checkboxes
    assert "function searchPill(" in js and '"combobox"' in js and "function flyTo(" in js
    assert ".ec-key" in js and "function keyFilters(" in js


def test_the_payload_has_the_groups_of_the_cluster_force():
    g = ec.karate_club()
    html = g.plot(backend="viewer", seed=1, color_by="faction")._repr_html_()
    header, columns = _html_payload(html)
    # Each node's group of a categorical `color_by=`: its value's place among them, plus 1, and
    # the values as text in that order
    faction = g.get_node_attrs("faction")
    values = sorted(set(faction.values()))
    assert header["cluster"] == {"name": "faction", "count": 2, "names": list(map(str, values))}
    places = {v: k + 1 for k, v in enumerate(values)}
    assert list(columns["cluster"]) == [places[faction[i]] for i in columns["node_id"]]
    # And the legend's band, which the viewer fits a moved layout above
    assert header["legend_h"] > 0
    html = g.plot(backend="viewer", seed=1, color_by="faction", legend=False)._repr_html_()
    header, _ = _html_payload(html)
    assert header["legend_h"] == 0 and header["cluster"]["count"] == 2
    # None for a ramp, nor without `color_by=`, nor for a scene that isn't a plot's
    ids = g.get_node_ids(limit=None)
    g.set_node_attrs("score", [0.37 * i for i in ids], nodes=ids)
    for kwargs in [{"color_by": "score"}, {}]:
        header, columns = _html_payload(g.plot(backend="viewer", seed=1, **kwargs)._repr_html_())
        assert header["cluster"] is None and "cluster" not in columns
        assert "cluster" not in header["constants"]
    assert _payload(_scene().payload())[0]["cluster"] is None
    # The groups of forces={"cluster_by": ...} in place of color_by='s, numbered from 1 in node
    # order, a node without a value in none
    g.set_node_attrs("side", dict(zip(ids[:3], "bab")))
    for kwargs in [{}, {"color_by": "faction"}]:
        html = g.plot(backend="viewer", seed=1, forces={"cluster_by": "side"}, **kwargs)
        header, columns = _html_payload(html._repr_html_())
        assert header["cluster"] == {"name": "side", "count": 2, "names": ["b", "a"]}
        assert list(columns["cluster"]) == [1, 2, 1] + [0] * (len(ids) - 3)


def _group_members(groups):
    """Each group's nodes, by each node's group and the groups' parents."""
    members = [[] for _ in groups["parent"]]
    for k, g in enumerate(groups["of"]):
        while g:
            members[g - 1].append(k)
            g = groups["parent"][g - 1]
    return members


def _check_groups(scene, cluster=None):
    """That `scene`'s groups make a tree of the nodes, as `src/scene/groups.rs` makes it, under
    `cluster` (each node's cluster, 0 for none), and that their stats are of their nodes."""
    groups = scene.groups
    header, columns = _payload(scene.payload())
    n = header["nodes"]
    parent, count = groups["parent"], groups["count"]
    members = _group_members(groups)
    children = [[] for _ in parent]
    for g, p in enumerate(parent):
        if p:
            # In preorder: a group's parent before it, and the groups between them in the parent
            assert p - 1 < g and all(set(members[k]) <= set(members[p - 1]) for k in range(p, g))
            children[p - 1].append(g)
    for g, nodes in enumerate(members):
        # Of 2 nodes at least, none the same nodes as the one it's in, and a group not split of
        # at most `GROUP_LEAF`
        assert count[g] == len(nodes) >= 2
        assert not parent[g] or len(nodes) < count[parent[g] - 1]
        assert children[g] or len(nodes) <= header["groups"]["leaf"] == 16
    # The roots, each a cluster's nodes, those in none last
    roots = [g for g, p in enumerate(parent) if not p]
    assert header["groups"] == {"count": len(parent), "roots": groups["roots"], "leaf": 16}
    cluster = cluster or [0] * n
    for g, c in zip(roots, groups["roots"]):
        assert members[g] == [k for k in range(n) if cluster[k] == c]
    clusters = [c for c in sorted(set(cluster)) if cluster.count(c) >= 2]
    assert groups["roots"] == [c for c in clusters if c] + [0] * (0 in clusters)
    # The middles and spreads of the payload's positions
    at = [columns[a] if a in columns else [header["constants"].get(a, 0.0)] * n for a in "xyz"]
    for g, nodes in enumerate(members):
        middle = [sum(at[a][k] for k in nodes) / len(nodes) for a in range(3)]
        spread = math.sqrt(
            sum(sum((at[a][k] - middle[a]) ** 2 for a in range(3)) for k in nodes) / len(nodes)
        )
        assert groups["middle"][g] == pytest.approx(middle, rel=1e-5, abs=1e-3)
        assert groups["spread"][g] == pytest.approx(spread, rel=1e-5, abs=1e-3)
    # In the payload as the scene has them
    assert (
        list(columns.get("group_parent") or [header["constants"]["group_parent"]] * len(parent))
        == parent
    )
    assert (
        list(columns.get("node_group") or [header["constants"]["node_group"]] * n) == groups["of"]
    )
    return groups


def test_a_large_graphs_viewer_has_the_groups_of_its_stand_ins(monkeypatch):
    g = ec.football()
    n = g.count_nodes()
    for dim in (2, 3):
        scene = svg_renderer.build_scene(g, backend="viewer", seed=1, dim=dim, stand_ins=True)
        groups = _check_groups(scene)
        assert scene.dim == dim and len(groups["parent"]) > 4
        # The same each time
        again = svg_renderer.build_scene(g, backend="viewer", seed=1, dim=dim, stand_ins=True)
        assert again.payload() == scene.payload()
    # Under the clusters of a categorical color_by=, in their order, or of the cluster force
    conference = g.get_node_attrs("conference")
    names = sorted(set(conference.values()))
    for kwargs in [{"color_by": "conference"}, {"forces": {"cluster_by": "conference"}}]:
        scene = svg_renderer.build_scene(g, backend="viewer", seed=1, stand_ins=True, **kwargs)
        header, columns = _payload(scene.payload())
        cluster = list(columns["cluster"])
        _check_groups(scene, cluster)
        if "color_by" in kwargs:
            assert header["cluster"]["names"] == names
    # Some nodes in none, and a cluster of one node, which is in no group
    ids = g.get_node_ids(limit=None)
    g.set_node_attrs("side", {ids[k]: "ab"[k % 2] for k in range(60)} | {ids[60]: "c"})
    scene = svg_renderer.build_scene(
        g, backend="viewer", seed=1, forces={"cluster_by": "side"}, stand_ins=True
    )
    groups = _check_groups(scene, list(_payload(scene.payload())[1]["cluster"]))
    assert groups["roots"] == [1, 2, 0] and groups["of"][60] == 0
    # By default past STAND_MIN nodes, in the viewer's payload only (a figure draws its own from
    # its camera), and not without stand-ins; and only where at home they draw at most half of
    # the nodes and of the edges, as for towns, but not for the teams, whose games go everywhere
    towns, pos = _towns(3), dict(layout="pos", seed=1)
    monkeypatch.setattr(svg_renderer, "STAND_MIN", towns.count_nodes() - 1)
    html = towns.plot(backend="viewer", **pos)._repr_html_()
    header, columns = _html_payload(html)
    assert header["groups"]["count"] > 0 and "node_group" in columns
    assert svg_renderer.build_scene(towns, backend="png", **pos).groups is None
    scene = svg_renderer.build_scene(towns, backend="viewer", stand_ins=False, **pos)
    assert scene.groups is None and _payload(scene.payload())[0]["groups"] is None
    html = towns.plot(backend="viewer", stand_ins=False, **pos)._repr_html_()
    assert _html_payload(html)[0]["groups"] is None
    monkeypatch.setattr(svg_renderer, "STAND_MIN", towns.count_nodes())
    header, columns = _html_payload(towns.plot(backend="viewer", **pos)._repr_html_())
    assert header["groups"] is None and "node_group" not in columns
    assert "node_group" not in header["constants"] and "group_parent" not in header["constants"]
    monkeypatch.setattr(svg_renderer, "STAND_MIN", n - 1)
    header, columns = _html_payload(g.plot(backend="viewer", seed=1)._repr_html_())
    assert header["groups"] is None and "node_group" not in columns
    assert "stand_ins" not in dict(_options(g.plot(backend="viewer")._repr_html_())["call"]["args"])
    # And as plot(stand_ins=) has them, which the copied code writes where it isn't the default
    for given in (True, False):
        html = g.plot(backend="viewer", seed=1, dim=3, stand_ins=given)._repr_html_()
        assert (_html_payload(html)[0]["groups"] is not None) == given
        assert dict(_options(html)["call"]["args"])["stand_ins"] == str(given)
    with pytest.raises(ValueError, match="stand_ins must be None, True or False"):
        g.plot(backend="viewer", stand_ins=1)
    # Nor for a step player, nor for a summary that opens, whose levels draw it
    monkeypatch.setattr(svg_renderer, "STAND_MIN", 0)
    towns.bfs(towns.get_node_ids(limit=None)[0])
    header, _ = _html_payload(towns.play(backend="viewer", layout="pos").as_raw_html())
    assert header["groups"] is None
    for given in (None, True):
        html = (
            ec.les_miserables()
            .plot(reduce={"to": "communities", "open": True}, backend="viewer", stand_ins=given)
            ._repr_html_()
        )
        assert _html_payload(html)[0]["groups"] is None
    with pytest.raises(ValueError, match="stand_ins must be None, True or False"):
        svg_renderer.build_scene(g, backend="viewer", stand_ins="yes")


def _towns(dim, towns=24, size=30):
    """Towns of `size` people each, tight blobs on a grid far apart, with edges within each and a
    few between them, placed in `dim` dimensions by a stored `pos`."""
    rnd = random.Random(3)
    g = ec.Graph()
    names = [f"p{i}" for i in range(towns * size)]
    for i, name in enumerate(names):
        c = i // size
        at = [(c % 6) * 100 + rnd.gauss(0, 2), (c // 6) * 100 + rnd.gauss(0, 2)]
        g.add_node(name, town=f"T{c:02d}", pos=at + [rnd.gauss(0, 2)] * (dim == 3))
    for c in range(towns):
        members = names[c * size : (c + 1) * size]
        for _ in range(2 * size):
            g.add_edge(*rnd.sample(members, 2))
    for _ in range(200):
        g.add_edge(*rnd.sample(names, 2))
    return g


def _stand_ins(svg):
    """An SVG's stand-ins, as (name, attributes); its links between them, as a count by the pair
    of their names; and its edges between nodes, by their labels."""
    stands = [
        (name, json.loads(a))
        for name, a in re.findall(r"<g data-node=\"([^\"]*)\" data-attrs='([^']*)'>", svg)
    ]
    links, edges = {}, []
    for a in re.findall(r"<line [^>]*data-attrs='([^']*)'", svg):
        a = json.loads(a)
        if "links" in a:
            pair = tuple(sorted(a["edge"].split(" — ")))
            links[pair] = links.get(pair, 0) + a["links"]
        else:
            edges.append(a["edge"])
    return stands, links, edges


def test_a_figure_draws_stand_ins_from_its_camera(monkeypatch):
    g = _towns(3)
    town = g.get_node_attrs("town")
    names = sorted(set(town.values()))
    plot = dict(seed=1, layout="pos", color_by="town", show_labels=False)

    def between(kept):
        count = {}
        for e in g.get_edge_df().iter_rows(named=True):
            pair = tuple(sorted((town[e["source"]], town[e["target"]])))
            if pair[0] != pair[1] and set(pair) <= set(kept):
                count[pair] = count.get(pair, 0) + 1
        return count

    # At the fit in 3D each town is small enough to be one stand-in, whole, with its count, and
    # every edge between two towns is drawn once, in the count of the one edge between them, and
    # none within a town
    svg = g.plot(backend="svg", dim=3, stand_ins=True, **plot).svg
    stands, links, edges = _stand_ins(svg)
    assert sorted(name for name, _ in stands) == names
    assert all(a == {"town": name, "nodes": 30} for name, a in stands)
    assert svg.count("data-node=") == len(names) and 'mask="url(#ec-stand)"' in svg
    assert links == between(names) and edges == []
    # Only what the filters leave in
    kept = names[::2]
    svg = g.plot(
        backend="svg", dim=3, stand_ins=True, filters=[{"attr": "town", "values": kept}], **plot
    ).svg
    stands, links, edges = _stand_ins(svg)
    assert sorted(name for name, _ in stands) == kept and links == between(kept) and edges == []
    # From the camera: turned and nearer, some towns are parts of themselves, as many nodes as
    # they have, and some nodes are their own; nearer still, they are all their own, and their
    # edges to the towns out of sight go to those towns' stand-ins, which aren't drawn
    svg = g.plot(
        backend="svg", dim=3, stand_ins=True, view={"zoom": 4, "yaw": 60, "pitch": 20}, **plot
    ).svg
    stands, links, edges = _stand_ins(svg)
    assert {a["nodes"] for _, a in stands} - {30} and all(
        a["nodes"] == 30 or re.fullmatch(r"\d+ of 30", a["nodes"]) for _, a in stands
    )
    assert edges and links
    svg = g.plot(backend="svg", dim=3, stand_ins=True, view={"zoom": 8}, **plot).svg
    stands, links, edges = _stand_ins(svg)
    assert stands == [] and edges and links
    # In 2D as well, here with groups in the band where their stand-ins fade in over their nodes
    g2 = _towns(2)
    svg = g2.plot(backend="svg", stand_ins=True, **plot).svg
    stands, links, edges = _stand_ins(svg)
    assert stands and 'mask="url(#ec-stand)"' in svg and "fill-opacity" in svg
    assert svg != g2.plot(backend="svg", stand_ins=False, **plot).svg
    # A PNG draws them too, and by default past STAND_MIN nodes; without them, or by default
    # below it, every node is drawn as before
    for graph, dim in ((g2, 2), (g, 3)):
        png = {
            s: graph.plot(backend="png", dim=dim, stand_ins=s, **plot)._png_bytes()
            for s in (True, False)
        }
        assert png[True] != png[False]
        assert graph.plot(backend="png", dim=dim, **plot)._png_bytes() == png[False]
        svg = graph.plot(backend="svg", dim=dim, stand_ins=False, **plot).svg
        assert svg == graph.plot(backend="svg", dim=dim, **plot).svg
        assert "ec-stand" not in svg and svg.count("data-node=") == graph.count_nodes()
    monkeypatch.setattr(svg_renderer, "STAND_MIN", g.count_nodes() - 1)
    # (`png` being the 3D graph's)
    assert g.plot(backend="png", dim=3, **plot)._png_bytes() == png[True]
    svg = g.plot(backend="svg", dim=3, **plot).svg
    assert svg == g.plot(backend="svg", dim=3, stand_ins=True, **plot).svg
    assert "ec-stand" in svg


def test_the_viewer_has_a_layout_tab():
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    # The forces by the names of plot(forces=), starting from the plot's, which the copied code
    # writes as forces= where they differ from plot()'s (see test_parity.py)
    for name in ["gravity", "repulsion", "link_strength", "link_distance", "friction", "collision"]:
        assert f'force("{name}"' in js
    assert 'name: "cluster_by"' in js and 'force("cluster_strength"' in js
    assert "const forcesAt = { ...FORCES, ...options.forces?.start };" in js
    assert "if (c.value === c.start || c.force) continue;" in js
    assert 'args.set("forces", `{${forced.join(", ")}}`);' in js
    # The viewer's defaults are PLOT_FORCES, and its simulation takes up the layout's unit
    defaults = re.search(r"const FORCES = \{(.*?)\};", js, re.S).group(1)
    pairs = dict(re.findall(r'(\w+): ("\w+"|[\w.]+)', defaults))
    assert {k: json.loads(v) for k, v in pairs.items()} == svg_renderer.PLOT_FORCES
    # The strings of those without a control, as "pieces", are written as strings
    assert 'typeof v === "string" ? JSON.stringify(v) : pyNumber(v)' in js
    assert "const scale = init.unit > 0 ? 1 / init.unit" in js
    assert "Capture view's code keeps the nodes where they are" in js
    # Run, pause and restore; a node dragged while it runs; a worker, or the page where none
    assert "function runBar(" in js and "Restore positions" in js and "function grab(" in js
    assert "function simulation(init)" in js and "function engine(init, got)" in js
    assert "new Worker(" in js and "function workerMain(" in js
    # The switch between 2D and 3D, which runs the simulation in the dimensions switched to and
    # writes dim=, leaving out what dim=3 refuses (see test_parity.py)
    assert 'name: "dim", tab: "Layout"' in js and 'c.name === "dim"' in js
    assert "function setDim(three)" in js and "function setSpace(s, to)" in js
    assert "z: space ? own(data.z) : null" in js
    assert 'if (byName.dim.value === "3" && byName.dim.start === "2")' in js


NODE = shutil.which("node")
# A ring of 40 with chords, in two groups, from a circle, with nodes on one point, run as it is,
# again, with collisions and the cluster force, and with a node pinned and held
_RING = """
const n = 40, src = [], tgt = [];
for (let i = 0; i < n; i++) { src.push(i); tgt.push((i + 1) % n); if (i % 5 === 0) { src.push(i); tgt.push((i + 13) % n); } }
src.push(3); tgt.push(3);
const x = Float32Array.from({ length: n }, (_, i) => 300 + 200 * Math.cos(i / 6));
const y = Float32Array.from({ length: n }, (_, i) => 200 + 150 * Math.sin(i / 6));
x[7] = x[8]; y[7] = y[8];
const cluster = Uint32Array.from({ length: n }, (_, i) => 1 + (i % 2));
const init = (forces) => ({ n, m: src.length, frame: [0, 0, 600, 400], x, y, r: 6, src: Uint32Array.from(src),
  tgt: Uint32Array.from(tgt), cluster, groups: 2, forces, alpha: 0.1 });
function run(forces, pin) {
  const sim = simulation(init(forces));
  if (pin) { sim.pin(0, 100, 50); sim.hold(true); }
  let out, ticks = 0;
  do { out = sim.step(1); ticks++; } while (!out.settled && ticks < 400);
  if (pin) { sim.hold(false); out = sim.step(1); }
  return { ticks, settled: out.settled, x: Array.from(out.x), y: Array.from(out.y) };
}
const spread = (r) => { const m = (k) => r.x.filter((_, i) => i % 2 === k); return Math.max(...m(0)) - Math.min(...m(0)); };
const a = run({}), b = run({}), c = run({ collision: 1, cluster: true, cluster_strength: 0.5 }), p = run({}, true);
console.log(JSON.stringify({ a: [a.ticks, a.settled], same: JSON.stringify(a) === JSON.stringify(b),
  finite: [a, c, p].every((r) => r.x.concat(r.y).every(Number.isFinite)), clustered: spread(c) < spread(a),
  pinned: [p.x[0], p.y[0], p.ticks, p.settled] }));
"""  # noqa: E501


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_simulation_settles_alike_each_time(tmp_path):
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    start = js.index("function simulation(init) {")
    body = js[start : js.index("\n}\n", start) + 2]
    (tmp_path / "sim.mjs").write_text(body + _RING)
    run = subprocess.run([NODE, tmp_path / "sim.mjs"], capture_output=True, text=True, check=True)
    out = json.loads(run.stdout)
    # About 200 ticks from the warm start, the same each time
    assert out["a"] == [200, True] and out["same"] and out["finite"]
    # The cluster force draws each group together
    assert out["clustered"]
    # A node pinned stays put, and the drag's heat keeps it running until let go
    assert out["pinned"] == [pytest.approx(100, abs=1e-3), pytest.approx(50, abs=1e-3), 400, False]


# A GPU that draws `fit` edges in each of the display's frames: frames that take as long as their
# edges take, or as many whole frames, from a budget of 150,000 between 20,000 and 600,000
_FRAMES = """
const TICK = 1000 / 60;
function run(fit, frames, whole) {
  const b = frameBudget(150000, 20000, 600000), seen = [];
  for (let k = 0; k < frames; k++) {
    const t = TICK * Math.max(1, b.value / fit);
    seen.push([b.value, whole ? TICK * Math.ceil(t / TICK - 1e-9) : t]);
    b.frame(seen[k][1]);
  }
  const late = seen.slice(frames / 2);
  return { value: b.value, values: new Set(late.map((s) => s[0])).size,
    mean: late.reduce((a, s) => a + s[1], 0) / late.length, least: Math.min(...late.map((s) => s[0])) };
}
const slow = frameBudget(150000, 20000, 600000), steps = [];
for (let k = 0; k < 3; k++) steps.push(slow.frame(1000));
const few = frameBudget(150000, 20000, 5000), budgets = [few.value];
for (let k = 0; k < 50; k++) budgets.push(few.frame(k < 25 ? 5 : 1000));
console.log(JSON.stringify({ fast: run(1e9, 400, false), even: run(90000, 4000, false),
  whole: run(100000, 4000, true), slow: steps, few: Array.from(new Set(budgets)) }));
"""  # noqa: E501


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_viewers_budget_follows_its_frames_times(tmp_path):
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    start = js.index("function frameBudget(start, least, most) {")
    body = js[start : js.index("\n}\n", start) + 2]
    (script := tmp_path / "budget.mjs").write_text(body + _FRAMES)
    run = subprocess.run([NODE, script], capture_output=True, text=True, check=True)
    out = json.loads(run.stdout)
    tick = 1000 / 60
    # Frames in time bring it up to all the edges
    assert out["fast"]["value"] == 600_000
    # Frames that take as long as their edges do bring it down to about what fits, and it stays
    assert out["even"]["values"] == 1 and 90_000 <= out["even"]["value"] < 1.5 * 90_000
    assert out["even"]["mean"] < 1.5 * tick
    # Frames of whole frames, which a step up past what fits doubles, seldom miss one
    assert out["whole"]["mean"] < 1.02 * tick and out["whole"]["least"] > 40_000
    # Frames of a second each bring it down to the least at once, and fewer edges than that are
    # all drawn
    assert out["slow"] == [37_500, 20_000, 20_000] and out["few"] == [5_000]
    # It is used: the frames are timed, and the shaders compile without waiting where they can
    assert "frameBudget(BUDGET, BUDGET_MIN, levels ?" in js and "budget.frame(" in js
    assert '"KHR_parallel_shader_compile"' in js and "COMPLETION_STATUS_KHR" in js


# Sorts in slices, against the typed arrays' own, as numbers and by a comparator with ties broken
# by the index (as the labels' priority is); steps shared by two that wait for them; and a grid
# made in steps, against the one made at once
_SLICES = """
let s = 7;
const rand = () => (s = (s * 1103515245 + 12345) % 2 ** 31) / 2 ** 31;
const steps = (g) => { let k = 0; while (!g.next().done) k++; return k; };
const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
const sorts = [0, 1, 5, 4096, 4097, 20000, 50001].map((n) => {
  const keys = Float64Array.from({ length: n }, (_, i) => Math.floor(rand() * 1000) * 2 ** 17 + i);
  const r = Float32Array.from({ length: n }, () => Math.floor(rand() * 20));
  const cmp = (a, b) => r[b] - r[a] || a - b;
  const a = keys.slice(), byNumber = steps(sorting(a));
  const ids = Uint32Array.from({ length: n }, (_, i) => n - 1 - i), byCmp = steps(sorting(ids, cmp));
  return [n, same(a, keys.slice().sort()), same(ids, Uint32Array.from({ length: n }, (_, i) => i).sort(cmp)), byNumber, byCmp];
});
let runs = 0;
const wait = sharedSteps((function* () { for (let k = 0; k < 3; k++) { runs++; yield; } return "made"; })());
const one = wait(), two = wait();
one.next(); two.next(); one.next();
const shared = [finished(two), finished(one), runs];
const boxes = Array.from({ length: 10000 }, () => { const x = rand() * 100, y = rand() * 100; return [x, y, x + rand() * 5, y + rand() * 5]; });
const visit = (i, add) => add(...boxes[i]);
const whole = finished(grid([0, 0, 100, 100], 20, 20, boxes.length, visit));
const sliced = grid([0, 0, 100, 100], 20, 20, boxes.length, visit);
let k = 0, step;
while (!(step = sliced.next()).done) k++;
const found = (g) => { const out = []; g(10, 10, 30, 40, (i) => out.push(i)); return out; };
console.log(JSON.stringify({ sorts, shared, grid: [k, same(found(whole), found(step.value)), found(whole).length] }));
"""  # noqa: E501


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_viewer_makes_what_a_still_camera_waits_for_in_slices(tmp_path):
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    parts = [
        ("const SLICE_WORK = ", ";\n"),
        ("function finished(steps) {", "\n}\n"),
        ("function sharedSteps(steps) {", "\n}\n"),
        ("function* sorting(a, cmp) {", "\n}\n"),
        ("function* grid(frame, cols, rows, count, visit) {", "\n}\n"),
    ]
    (script := tmp_path / "slices.mjs").write_text(_viewer_parts(parts) + _SLICES)
    run = subprocess.run([NODE, script], capture_output=True, text=True, check=True)
    out = json.loads(run.stdout)
    # Sorted as at once, a run of `SLICE_WORK` a step and then that many merged a step
    for n, by_number, by_cmp, number_steps, cmp_steps in out["sorts"]:
        assert by_number and by_cmp, n
        runs = -(-n // 4096)
        assert number_steps == cmp_steps >= runs and (n <= 4096 or number_steps > runs)
    # Two that wait for the same steps take them on, which run once, and both have what they make
    assert out["shared"] == ["made", "made", 3]
    # A grid of 10,000 in steps, as at once
    k, same, found = out["grid"]
    assert k >= 4 and same and found > 0
    # In 3D, past `PRIORITY_EVERY` nodes, the hover's picker and the settled order are made a
    # slice at a time, `STILL_MS` each, a task each (not a frame each), and dropped as the camera
    # moves
    assert 'slice("hover", steps, () => hover(true));' in js
    assert 'slice("settle", seenSlices(), () => {' in js
    assert "slicing.clear();" in js and "const STILL_MS = 8;" in js
    run_slices = js[js.index("function sliceSoon()") : js.index("// In 3D, past `PRIORITY_EVERY`")]
    assert "slices.port2.postMessage(0);" in run_slices
    assert "requestAnimationFrame" not in run_slices


# The chunks of a summary that opens, read by the viewer: each block's header and columns, each
# chunk decoded once, when first asked for, and the page's script read once
_CHUNKS = """
const { index, at, text, members: membersAt, tipIndex, tipText } = JSON.parse(process.argv[2]);
let reads = 0;
const script = { dataset: { index: at, members: membersAt }, get textContent() { reads++; return `  ${text}\n`; } };
const levels = levelChunks(index, script);
const before = reads, out = [];
for (let b = 0; b < index.blocks; b++) {
  const c = levels.chunk(b);
  out.push(c && { header: c.header, columns: Object.fromEntries(Object.entries(c).filter(([k]) => k !== "header")
    .map(([k, v]) => [k, [v.constructor.name, Array.from(v)]])) });
}
// The members' table, and each block's tooltips, read from their own script when first asked
// for, once; none without that script
const read = reads, tipScript = { dataset: { index: tipIndex }, textContent: ` ${tipText}\n` };
const withTips = levelChunks(index, script, tipScript), table = withTips.members();
const members = table && Object.fromEntries(Object.entries(table).map(([k, v]) => [k, ArrayBuffer.isView(v) ? Array.from(v) : v]));
const tips = await Promise.all(Array.from({ length: index.blocks }, (_, b) => withTips.tips(b)));
console.log(JSON.stringify({ before, reads: read, same: levels.chunk(1) === levels.chunk(1), out,
  none: levelChunks(null, script), blocks: levels.blocks, members, tips,
  has: Array.from({ length: index.blocks }, (_, b) => levels.has(b)),
  again: withTips.tips(0) === withTips.tips(0), noTips: await levels.tips(0) }));
"""  # noqa: E501

# The parts of the viewer that read a summary's levels
_LEVEL_PARTS = [
    ("function ecv1(buffer) {", "\n}\n"),
    ("const CHUNK_COLUMNS = {", "\n};\n"),
    ("function parseChunk(buffer) {", "\n}\n"),
    ("function levelChunks(index, script, tipScript, host = null) {", "\n}\n"),
    ("const LEVELS_ASKED = ", ";\n"),
    ("const fromBase64 = (text) => {", "\n};\n"),
]


def _viewer_parts(parts):
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    out = []
    for start, end in parts:
        at = js.index(start)
        out.append(js[at : js.index(end, at) + len(end)])
    return "".join(out)


# The groups' stats and mean colors as the viewer works them out from the payload, in each theme
_GROUPS = """
import { readFileSync } from "node:fs";
const data = parse(fromBase64(readFileSync(process.argv[2], "utf8")).buffer);
const tree = groupTree(data), s = groupStats(tree, data.x, data.y, data.z);
const colors = (col, theme) => Array.from(groupColors(tree, col, data.header.colors[theme], s.count));
console.log(JSON.stringify({ count: Array.from(s.count), middle: Array.from(s.middle), spread: Array.from(s.spread),
  fill: ["light", "dark"].map((t) => colors(data.fill, t)), border: ["light", "dark"].map((t) => colors(data.border, t)),
  none: groupTree(parse(fromBase64(readFileSync(process.argv[3], "utf8")).buffer)) }));
"""  # noqa: E501


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_viewer_works_out_the_groups_as_the_scene_does(tmp_path):
    parts = [
        ("function ecv1(buffer) {", "\n}\n"),
        ("function parse(buffer) {", "\n}\n"),
        ("const fromBase64 = (text) => {", "\n};\n"),
        ("const at = (col, i) =>", ";\n"),
        ("const linear = (c) =>", ";\n"),
        ("function oklab(rgb) {", "\n}\n"),
        ("function groupTree(d) {", "\n}\n"),
        ("function groupStats(tree, x, y, z, hidden = 0) {", "\n}\n"),
        ("function groupColors(tree, colors, table, count, hidden = 0) {", "\n}\n"),
    ]
    (script := tmp_path / "groups.mjs").write_text(_viewer_parts(parts) + _GROUPS)
    g = ec.football()
    none = svg_renderer.build_scene(g, backend="viewer", seed=1)
    (tmp_path / "none.txt").write_text(base64.b64encode(none.payload()).decode())
    for dim, kwargs in [(2, {}), (3, {"color_by": "conference"}), (3, {"highlight": [1, 2]})]:
        scene = svg_renderer.build_scene(
            g, backend="viewer", seed=1, dim=dim, stand_ins=True, **kwargs
        )
        (path := tmp_path / "payload.txt").write_text(base64.b64encode(scene.payload()).decode())
        run = subprocess.run(
            [NODE, script, path, tmp_path / "none.txt"], capture_output=True, text=True, check=True
        )
        out, groups = json.loads(run.stdout), scene.groups
        assert out["count"] == groups["count"] and out["none"] is None
        assert out["middle"] == pytest.approx(sum(groups["middle"], []), rel=1e-5, abs=1e-3)
        assert out["spread"] == pytest.approx(groups["spread"], rel=1e-5, abs=1e-3)
        for name in ("fill", "border"):
            for theme, mean in zip(("light", "dark"), out[name]):
                assert mean == pytest.approx(sum(groups[name][theme], []), abs=1e-6)
        # One color for all, or with color_by= and highlighting, the groups' own
        fills = {tuple(round(v, 3) for v in c) for c in groups["fill"]["light"]}
        assert (len(fills) > 1) == bool(kwargs)


# The stand-ins of the payload's groups, with some nodes hidden, cut at sizes on screen made up
# from the groups' spreads, from all of them large to all of them small: the cut as the rule has
# it, each node shown drawn once whole (its stand-in's weight and its own adding up to 1), and
# each edge whose ends are shown drawn once in each drawing of its ends that isn't inside a
# stand-in, as itself between two nodes and else counted with those like it; and labels for the
# nodes drawn and the stand-ins of the clusters, in the groups' label colors. The nodes are listed
# in the order that the payload draws them, after the stand-ins; and in 2D, the labels are taken
# in the payload's priority with the stand-ins among them by radius (`flatLabels()`). With the
# nodes moved, the scene moved in place draws what one made where they are now would
_STANDS = """
import { readFileSync } from "node:fs";
const data = parse(fromBase64(readFileSync(process.argv[2], "utf8")).buffer);
const n = data.header.nodes, m = data.header.edges, directed = data.header.directed;
data.hidden = Float32Array.from({ length: n }, (_, i) => (i % 17 === 5 ? 1 : 0));
const tree = groupTree(data), G = tree.count, end = groupEnds(tree);
const s = groupStats(tree, data.x, data.y, data.z, data.hidden);
const roots = groupRoots(tree, data.header.groups.roots);
const named = Uint8Array.from({ length: G }, (_, g) => roots.root[g] === g && roots.cluster[g] >= 0);
const look = { fill: 100, border: 100 + G, width: new Float64Array(G).fill(2), opacity: new Float64Array(G).fill(0.5),
  named, label: Uint32Array.from({ length: G }, (_, g) => 200 + g) };
const spreads = Array.from(s.spread).filter((v, g) => s.count[g] && v > 0).sort((a, b) => a - b);
const typical = spreads[Math.floor(spreads.length / 2)], out = [];
for (const scale of [0.01, 0.6, 1.1, 1.4, 3, 1000]) {
  const size = (g) => (s.count[g] ? (s.spread[g] / typical) * scale * STAND_PX : 0);
  const cut = standCut(tree, end, size);
  // The cut by the rule, each group's state going down: free, in one fading, or in one drawn
  let cutRight = true;
  const state = new Array(G);
  for (let g = 0; g < G; g++) {
    const p = tree.parent[g] - 1, st = p < 0 ? "free" : state[p], z = size(g);
    let want = 0;
    if (st === "free" && z < STAND_BAND * STAND_PX) want = z < STAND_PX ? 2 : 1;
    else if (st === "in" && z < STAND_PX) want = 2;
    state[g] = want === 2 || st === "done" ? "done" : want === 1 || st === "in" ? "in" : "free";
    cutRight &&= cut[g] === want;
  }
  const scene = standScene(data, tree, s, cut, look);
  const grown = placeStands(scene, (g) => standFade(size(g)), (g) => g + 1);
  // What draws node i whole, and what it is drawn as in the group fading in that holds it
  const holder = (i, c) => { for (let g = tree.of[i] - 1; g >= 0; g = tree.parent[g] - 1) if (cut[g] === c) return g; return -1; };
  const inner = (i) => (holder(i, 2) >= 0 ? n + holder(i, 2) : i);
  const outer = (i) => (holder(i, 1) >= 0 ? n + holder(i, 1) : inner(i));
  const listed = new Set(scene.list);
  let weightsRight = true, hiddenRight = true;
  for (let i = 0; i < n; i++) {
    if (data.hidden[i] >= 1) { weightsRight &&= !listed.has(i); continue; }
    const a = inner(i), b = outer(i), w = scene.weight[a] + (b !== a ? scene.weight[b] : 0);
    weightsRight &&= listed.has(a) && (b === a || listed.has(b)) && Math.abs(w - 1) < 1e-6;
  }
  for (let k = 0; k < n + G; k++) hiddenRight &&= listed.has(k) ? Math.abs(scene.hidden[k] - (1 - scene.weight[k])) < 1e-6 : scene.hidden[k] === 1;
  // Each edge's drawings, and the counted ones by their ends
  const counted = new Map(), own = new Map();
  for (let j = 0; j < m; j++) {
    const u = data.src[j], v = data.tgt[j];
    if (data.hidden[u] >= 1 || data.hidden[v] >= 1) continue;
    const pairs = [[inner(u), inner(v)]];
    if (outer(u) !== inner(u) || outer(v) !== inner(v)) pairs.push([outer(u), outer(v)]);
    for (let [a, b] of pairs) {
      if (a < n && b < n) { own.set(j, (own.get(j) ?? 0) + 1); continue; }
      if (a === b) continue;
      if (!directed && a > b) [a, b] = [b, a];
      counted.set(`${a} ${b}`, (counted.get(`${a} ${b}`) ?? 0) + 1);
    }
  }
  const M = scene.header.edges, seenOwn = new Map(), seenCounted = new Map();
  let edgesRight = true;
  for (let q = 0; q < M; q++) {
    const j = scene.edgeBase[q], a = scene.src[q], b = scene.tgt[q];
    if (j >= 0) {
      edgesRight &&= a === data.src[j] && b === data.tgt[j] && scene.links[q] === 1;
      seenOwn.set(j, (seenOwn.get(j) ?? 0) + 1);
    } else {
      edgesRight &&= a !== b && (a >= n || b >= n) && !seenCounted.has(`${a} ${b}`);
      seenCounted.set(`${a} ${b}`, scene.links[q]);
    }
  }
  const same = (x, y) => x.size === y.size && [...x].every(([k, v]) => y.get(k) === v);
  edgesRight &&= same(own, seenOwn) && same(counted, seenCounted);
  const stands = scene.list.filter((k) => k >= n);
  // Labels for the nodes drawn and the clusters' stand-ins, in the order drawn, in the groups' colors
  const labelled = scene.list.filter((k) => k < n || named[k - n]);
  const labelsRight = labelled.length === scene.label_order.length && labelled.every((k, q) => scene.label_order[q] === k)
    && (typeof data.label_color === "number" ? scene.label_color === data.label_color
      : Array.from({ length: n + G }, (_, k) => k < n ? scene.label_color[k] === at(data.label_color, k) : scene.label_color[k] === 200 + k - n).every(Boolean));
  const drawOrder = data.order ? Array.from(data.order) : Array.from({ length: n }, (_, i) => i), rank = new Int32Array(n);
  drawOrder.forEach((i, q) => (rank[i] = q));
  const nodesListed = scene.list.filter((k) => k < n);
  const orderRight = scene.list.slice(0, stands.length).every((k) => k >= n) && nodesListed.every((i, q) => q === 0 || rank[nodesListed[q - 1]] < rank[i]);
  // By level (none for a stand-in), radius as drawn, then a stand-in before a node, and in their own order
  let flatRight = null;
  if (data.z == null) {
    const level = data.node_level ?? null, lv = (k) => (k >= n || level == null ? 0 : at(level, k)), priority = new Int32Array(n);
    for (let q = 0; q < n; q++) priority[data.label_order == null ? q : at(data.label_order, q)] = q;
    const key = (k) => [-lv(k), -scene.r[k], k >= n ? 0 : 1, k >= n ? k : priority[k]];
    const want = Array.from(scene.label_order).sort((a, b) => { const x = key(a), y = key(b); return x[0] - y[0] || x[1] - y[1] || x[2] - y[2] || x[3] - y[3]; });
    const flat = Array.from(flatLabels(scene, level, data.label_order));
    flatRight = flat.length === want.length && flat.every((k, q) => k === want[q]);
  }
  const middles = stands.every((k) => scene.x[k] === s.middle[3 * (k - n)]);
  // The nodes moved, unevenly, and the scene moved in place with them (`placeNodes()`): as one
  // made where they are now, with the same cut, draws them, its stand-ins at the new middles
  const moved = { ...data, x: Float32Array.from({ length: n }, (_, i) => at(data.x, i) + 3 * Math.sin(i)),
    y: Float32Array.from({ length: n }, (_, i) => 1.5 * at(data.y, i) - 0.2 * at(data.x, i)),
    z: data.z == null ? null : Float32Array.from({ length: n }, (_, i) => at(data.z, i) + 2 * Math.cos(i)) };
  const after = groupStats(tree, moved.x, moved.y, moved.z, data.hidden), again = standScene(moved, tree, after, cut, look);
  const before = Float64Array.from(stands, (k) => scene.x[k]);
  placeNodes(scene, moved, after.middle);
  const placedRight = (scene.z == null) === (again.z == null) && Array.from(scene.list).every((k) =>
    ["x", "y", "z"].every((c) => scene[c] == null || scene[c][k] === again[c][k]) && (k >= n || scene.r[k] === again.r[k]));
  const placedMoved = !stands.length || stands.some((k, q) => scene.x[k] !== before[q]);
  out.push({ scale, cutRight, weightsRight, hiddenRight, edgesRight, labelsRight, orderRight, flatRight, grown, placedRight, placedMoved,
    named: stands.filter((k) => named[k - n]).length, labelColumn: typeof data.label_color !== "number",
    cut: [0, 1, 2].map((c) => cut.filter((v) => v === c).length), drawn: scene.list.length, edges: M,
    radii: stands.every((k) => scene.r[k] === k - n + 1), middles,
    looks: stands.every((k) => scene.fill[k] === 100 + k - n && scene.border[k] === 100 + G + k - n),
    roots: stands.every((k) => tree.parent[k - n] === 0), shown: data.hidden.filter((h) => h < 1).length,
    shownEdges: Array.from({ length: m }, (_, j) => data.hidden[data.src[j]] < 1 && data.hidden[data.tgt[j]] < 1).filter(Boolean).length });
}
console.log(JSON.stringify(out));
"""  # noqa: E501


_STAND_PARTS = [
    ("function ecv1(buffer) {", "\n}\n"),
    ("function parse(buffer) {", "\n}\n"),
    ("const fromBase64 = (text) => {", "\n};\n"),
    ("const at = (col, i) =>", ";\n"),
    ("const SLICE_WORK = ", ";\n"),
    ("function groupTree(d) {", "\n}\n"),
    ("function groupStats(tree, x, y, z, hidden = 0) {", "\n}\n"),
    ("function groupMean(tree, value, count, hidden = 0) {", "\n}\n"),
    ("function groupEnds(tree) {", "\n}\n"),
    ("function groupRoots(tree, roots) {", "\n}\n"),
    ("const STAND_PX = ", ";\n"),
    ("function standCut(tree, end, size) {", "\n}\n"),
    ("const standFade = (size) =>", ";\n"),
    ("function standScene(base, tree, stats, cut, look) {", "\n}\n"),
    ("function* standSteps(base, tree, stats, cut, look) {", "\n}\n"),
    ("function placeStands(s, fade, radius) {", "\n}\n"),
    ("function placeNodes(s, base, middle) {", "\n}\n"),
    ("function flatLabels(s, level, order) {", "\n}\n"),
]


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_viewers_stand_ins_draw_each_node_and_edge_once(tmp_path):
    (script := tmp_path / "stands.mjs").write_text(_viewer_parts(_STAND_PARTS) + _STANDS)
    g = ec.football()
    named = []
    cluster = {"forces": {"cluster_by": "conference"}}
    for h, kwargs in [
        (g, {}),
        (g.to_directed(), {}),
        (g, {"color_by": "conference"}),
        (g, cluster | {"highlight": [1, 2]}),
        (g, cluster | {"highlight": [1, 2], "dim": 2}),
        (g.to_directed(), {"dim": 2}),
    ]:
        scene = svg_renderer.build_scene(
            h, backend="viewer", seed=1, stand_ins=True, **({"dim": 3} | kwargs)
        )
        (path := tmp_path / "payload.txt").write_text(base64.b64encode(scene.payload()).decode())
        run = subprocess.run([NODE, script, path], capture_output=True, text=True, check=True)
        out = json.loads(run.stdout)
        for at in out:
            assert at["cutRight"] and at["weightsRight"] and at["hiddenRight"] and at["edgesRight"]
            assert at["radii"] and at["middles"] and at["looks"] and at["labelsRight"]
            assert at["orderRight"] and at["placedRight"] and at["placedMoved"]
            assert at["flatRight"] is (True if kwargs.get("dim") == 2 else None)
        named.append((max(at["named"] for at in out), out[0]["labelColumn"]))
        # All small: the roots, drawn whole, and the few nodes in none
        small, large = out[0], out[-1]
        assert small["cut"][1] == 0 and small["roots"] and small["drawn"] < small["shown"] / 5
        # All large: everything drawn as itself
        assert large["cut"][1] == 0 and large["drawn"] == large["shown"]
        assert large["edges"] == large["shownEdges"]
        # Between, some fading (drawn both ways) and fewer drawn
        assert any(at["cut"][1] > 0 for at in out)
        assert all(at["drawn"] < at["shown"] and at["edges"] < at["shownEdges"] for at in out[:2])
    # With clusters, their roots' stand-ins labelled, and in their own colors where the nodes' differ
    assert named == [(0, False), (0, False), (12, False), (12, True), (12, True), (0, False)]


# The stand-ins' scene made a slice at a time, as the viewer makes it over frames, with the base
# given another order between the slices (as in 3D a frame sorts it afresh by depth): the nodes
# drawn, each once, as the scene made at once draws them, at each cut from all large to all small
_STANDS_SLICED = """
import { readFileSync } from "node:fs";
const data = parse(fromBase64(readFileSync(process.argv[2], "utf8")).buffer);
const n = data.header.nodes, tree = groupTree(data), G = tree.count, end = groupEnds(tree);
data.hidden = new Float32Array(n);
const s = groupStats(tree, data.x, data.y, data.z, data.hidden);
const look = { fill: 100, border: 100 + G, width: new Float64Array(G).fill(2), opacity: new Float64Array(G).fill(0.5),
  named: new Uint8Array(G), label: new Uint32Array(G) };
const spreads = Array.from(s.spread).filter((v, g) => s.count[g] && v > 0).sort((a, b) => a - b);
const typical = spreads[Math.floor(spreads.length / 2)], out = [];
for (const scale of [0.01, 0.6, 1.1, 1.4, 3, 1000]) {
  const cut = standCut(tree, end, (g) => (s.count[g] ? (s.spread[g] / typical) * scale * STAND_PX : 0));
  data.order = null;
  const whole = Array.from(standScene(data, tree, s, cut, look).list);
  const steps = standSteps(data, tree, s, cut, look);
  let step, slices = 0;
  data.order = null;
  while (!(step = steps.next()).done) {
    slices++;
    data.order = Uint32Array.from({ length: n }, (_, q) => (q * 37 + slices) % n);
  }
  const list = Array.from(step.value.list);
  out.push({ slices, same: list.length === whole.length && [...list].sort().every((k, q) => k === [...whole].sort()[q]),
    once: new Set(list).size === list.length, nodes: list.filter((k) => k < n).length });
}
console.log(JSON.stringify(out));
"""  # noqa: E501


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_viewers_stand_ins_made_over_frames_draw_each_node_once(tmp_path):
    # Slices of 8 nodes or edges, for the 115 nodes of the graph to take several
    js = _viewer_parts(_STAND_PARTS).replace("const SLICE_WORK = 4096,", "const SLICE_WORK = 8,")
    (script := tmp_path / "sliced.mjs").write_text(js + _STANDS_SLICED)
    scene = svg_renderer.build_scene(ec.football(), backend="viewer", seed=1, stand_ins=True, dim=3)
    (path := tmp_path / "payload.txt").write_text(base64.b64encode(scene.payload()).decode())
    run = subprocess.run([NODE, script, path], capture_output=True, text=True, check=True)
    out = json.loads(run.stdout)
    assert all(at["slices"] > 20 and at["same"] and at["once"] for at in out)
    # All large, every node drawn as itself, and the order swapped among them
    assert out[-1]["nodes"] == 115


# The root and cluster of each of the payload's groups, what each one's stand-in says of it, and
# the zoom at which a stand-in is a size asked for on screen, by the radius that the viewer gives it
# in 3D and in 2D
_NAMES = """
import { readFileSync } from "node:fs";
const data = parse(fromBase64(readFileSync(process.argv[2], "utf8")).buffer);
const tree = groupTree(data), s = groupStats(tree, data.x, data.y, data.z);
const roots = groupRoots(tree, data.header.groups.roots);
const tips = Array.from({ length: tree.count }, (_, g) => standTip(s.count, roots, data.header.cluster, g));
const zooms = [];
for (const across of [2 / 3, 1]) {
  for (const [spread, size, want, unit] of [[0.3, 2, 80, 100], [0.01, 5, 120, 300], [0, 4, 50, 100], [2, 0, 60, 50]]) {
    const z = standZoom(spread, size, want, unit, across);
    zooms.push(unit * Math.sqrt(across * spread ** 2 * z * z + size ** 2 * z) / want);
  }
}
console.log(JSON.stringify({ root: Array.from(roots.root), cluster: Array.from(roots.cluster), tips, zooms, count: Array.from(s.count) }));
"""  # noqa: E501


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_viewer_names_its_stand_ins_by_their_clusters(tmp_path):
    parts = [
        ("function ecv1(buffer) {", "\n}\n"),
        ("function parse(buffer) {", "\n}\n"),
        ("const fromBase64 = (text) => {", "\n};\n"),
        ("const at = (col, i) =>", ";\n"),
        ("function groupTree(d) {", "\n}\n"),
        ("function groupStats(tree, x, y, z, hidden = 0) {", "\n}\n"),
        ("function groupRoots(tree, roots) {", "\n}\n"),
        ("function standTip(count, roots, cluster, g) {", "\n}\n"),
        ("function standZoom(spread, size, want, unit, across) {", "\n}\n"),
    ]
    (script := tmp_path / "names.mjs").write_text(_viewer_parts(parts) + _NAMES)
    # Two clusters large enough to be split, one of a single node (in no group), and the rest in none
    g = ec.football()
    ids = g.get_node_ids(limit=None)
    g.set_node_attrs("side", {ids[k]: "ab"[k % 2] for k in range(60)} | {ids[60]: "c"})
    scene = svg_renderer.build_scene(
        g, backend="viewer", seed=1, dim=3, forces={"cluster_by": "side"}, stand_ins=True
    )
    header = _payload(scene.payload())[0]
    (path := tmp_path / "payload.txt").write_text(base64.b64encode(scene.payload()).decode())
    run = subprocess.run([NODE, script, path], capture_output=True, text=True, check=True)
    out, groups = json.loads(run.stdout), scene.groups
    parent, roots, count = groups["parent"], groups["roots"], out["count"]
    tops = [g for g, p in enumerate(parent) if p == 0]
    assert len(tops) == len(roots) == 3 and len(parent) > 3
    names, kind = header["cluster"]["names"], header["cluster"]["name"]
    seen = set()
    for g in range(len(parent)):
        root = g
        while parent[root]:
            root = parent[root] - 1
        c = roots[tops.index(root)] - 1
        assert out["root"][g] == root and out["cluster"][g] == c
        tip = out["tips"][g]
        seen.add("none" if c < 0 else "root" if root == g else "part")
        if c < 0:
            assert tip == {"rows": [["nodes", str(count[g])]], "name": f"{count[g]} nodes"}
        elif root == g:
            assert tip == {"rows": [[kind, names[c]], ["nodes", str(count[g])]], "name": names[c]}
        else:
            of = f"{count[g]} of {count[root]}"
            name = f"{count[g]} nodes of {names[c]}"
            assert tip == {"rows": [[kind, names[c]], ["nodes", of]], "name": name}
    assert seen == {"none", "root", "part"}
    # The zoom found gives the radius asked for, with and without a spread
    assert out["zooms"] == pytest.approx([1] * 8, rel=1e-9)


def _page_levels(html):
    """The scripts of a summary's levels in a page: the chunks' `data-index`, `data-members` and
    base64, and the tooltips' `data-index` and base64."""
    chunks = r'class="ec-chunks" data-index="([^"]*)" data-members="([^"]*)">([^<]*)<'
    tips = r'class="ec-level-tips" data-index="([^"]*)">([^<]*)<'
    return re.search(chunks, html).groups(), re.search(tips, html).groups()


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_viewer_reads_a_summarys_levels(tmp_path):
    (script := tmp_path / "chunks.mjs").write_text(_viewer_parts(_LEVEL_PARTS) + _CHUNKS)
    reduce = {"to": "communities", "open": True}
    graph = ec.les_miserables()
    graph.set_node_attrs("score", {v: v / 2 for v in graph.get_node_ids()})
    html = graph.plot(reduce=reduce, backend="viewer", seed=1)._repr_html_()
    header, _ = _html_payload(html)
    (at, members_at, text), (tip_index, tip_text) = _page_levels(html)
    data = base64.b64decode(text)
    arg = {"index": header["levels"], "at": at, "members": members_at, "text": text}
    arg = json.dumps({**arg, "tipIndex": tip_index, "tipText": tip_text})
    run = subprocess.run([NODE, script, arg], capture_output=True, text=True, check=True)
    out = json.loads(run.stdout)
    # The script is read when a chunk is first wanted, and once
    assert (out["before"], out["reads"], out["same"]) == (0, 1, True)
    assert out["none"] is None and out["blocks"] == header["levels"]["blocks"]
    where = {b: (start, size) for b, start, size in json.loads(at)}
    drawn = header["levels"]["drawn"]
    assert sorted(where) == [b for b, d in enumerate(drawn) if d] and out["has"] == drawn
    for b, chunk in enumerate(out["out"]):
        assert (chunk is None) == (b not in where)
        if chunk is None:
            continue
        start, size = where[b]
        want, columns = _payload(data[start : start + size])
        assert chunk["header"] == want
        # Each column of its count, a constant filled in
        for name, (kind, values) in chunk["columns"].items():
            assert kind == ("Float32Array" if name in "xyr" else "Uint32Array")
            if name in columns:
                assert values == pytest.approx(columns[name])
            else:
                assert set(values) <= {want["constants"][name]}
        counts = [want[k] for k in ("children", "blocks", "nodes", "edges", "outside")]
        firsts = ("x", "block", "node_id", "src", "out_child")
        lengths = [len(chunk["columns"][k][1]) for k in firsts]
        assert lengths == counts
    # The members' table, its swatches none, and their scores as the chunks' are, its header in
    # the index
    start, size = json.loads(members_at)
    want, columns = _payload(data[start : start + size])
    members = out["members"]
    assert members["header"] == header["levels"]["members"]
    assert members["header"] == {"members": want["members"], "filters": want["filters"]}
    assert members["key"] == 0 and members["ready"]
    assert members["member_0"] == pytest.approx(columns["member_0"])
    # Each member's finest block, the one whose chunk lists it
    homes = {}
    for b, chunk in enumerate(out["out"]):
        if chunk:
            for m in chunk["columns"]["member"][1]:
                homes[m] = b
    assert homes and all(members["home"][m] == b for m, b in homes.items())
    # Each block's tooltips, as the page has them gzipped, the same promise each time
    runs = base64.b64decode(tip_text)
    tips_at = {b: (start, size) for b, start, size in json.loads(tip_index)}
    for b, tips in enumerate(out["tips"]):
        start, size = tips_at.get(b, (0, 0))
        assert tips == (size and json.loads(gzip.decompress(runs[start : start + size])) or None)
    assert any(out["tips"]) and out["again"] and out["noTips"] is None
    # The viewer keeps them, as it mounts, with the host of those that the page doesn't have
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    assert 'levelChunks(header.levels, root.querySelector?.("script.ec-chunks") ?? null,' in js
    assert 'root.querySelector?.("script.ec-level-tips") ?? null, levelHost(root));' in js


# The levels of a summary that opens, past what its page holds, from a host that answers as it is
# asked (`release`), or fails a block's (`fails`): the blocks asked for, a few at a time, those
# wanted most first; what each one's coming calls; each chunk as the host gave it; each block's
# tooltips, which come with its chunk; and the members' table, which comes on its own
_ASKED = """
import { readFileSync } from "node:fs";
const { index, chunks, tips, members: table, fails } = JSON.parse(readFileSync(process.argv[2], "utf8"));
const asked = [], waiting = new Map(), loads = [];
const bytes = (text) => (text == null ? null : fromBase64(text).buffer);
const host = { ask: (key) => new Promise((resolve, reject) => { asked.push(key); waiting.set(key, { resolve, reject }); }) };
const release = (key) => {
  const w = waiting.get(key);
  waiting.delete(key);
  if (fails.includes(key)) w.reject(new Error("no"));
  else w.resolve(key === "members" ? [bytes(table)] : [bytes(chunks[key]), bytes(tips[key])]);
};
const settle = () => new Promise((r) => setTimeout(r, 0));
const levels = levelChunks(index, null, null, host);
levels.onload = (what) => loads.push(what);
const drawn = Object.keys(chunks).map(Number);
const before = drawn.map((b) => [levels.has(b), levels.chunk(b), levels.loading(b)]);
// Wanted, each by its key, the larger first, with a block wanted twice by the larger
drawn.forEach((b, i) => levels.want(b, i));
levels.want(drawn[0], 100);
levels.want(index.drawn.indexOf(false), 1e9);
await settle();
const first = [...asked], loading = drawn.map((b) => levels.loading(b));
// Those not asked for are forgotten, and wanted again
drawn.forEach((b, i) => levels.want(b, i));
await settle();
const still = [...asked];
for (const key of [...waiting.keys()]) release(key);
await settle();
const next = [...asked];
// Every block, as it is wanted again at each frame, the next 3 wanted most
drawn.forEach((b, i) => levels.want(b, i));
await settle();
const then = [...asked];
for (let k = 0; k < drawn.length; k++) {
  drawn.forEach((b, i) => levels.want(b, i));
  await settle();
  for (const key of [...waiting.keys()]) release(key);
  await settle();
}
const parsed = (c) => c && Object.fromEntries(Object.entries(c).map(([k, v]) => [k, ArrayBuffer.isView(v) ? Array.from(v) : v]));
const got = Object.fromEntries(drawn.map((b) => [b, parsed(levels.chunk(b))]));
const has = drawn.map((b) => levels.has(b));
// Each block's tooltips, those of one whose chunk is here without asking again
const n = asked.length;
const tipTables = await Promise.all(drawn.map((b) => levels.tips(b)));
const tipAsks = asked.length - n;
// The members' table: its header at once, its columns as it comes
const m = levels.members(), early = { ...m };
await settle();
release("members");
await settle();
console.log(JSON.stringify({ before, first, loading, still, next, then, got, has, tipTables, tipAsks, loads,
  early, members: parsed(m), again: levels.members() === m, all: asked.length }));
"""  # noqa: E501


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_viewer_asks_the_host_for_the_levels_past_the_page(tmp_path, monkeypatch):
    monkeypatch.setattr(reduction, "LEVEL_MAX", 5)
    (script := tmp_path / "asked.mjs").write_text(_viewer_parts(_LEVEL_PARTS) + _ASKED)
    graph = ec.les_miserables()
    graph.set_node_attrs("score", {v: v / 2 for v in graph.get_node_ids()})
    plot = graph.plot(reduce={"to": "communities", "open": True}, backend="viewer", seed=1)
    header, _ = _html_payload(plot._repr_html_())
    index, host = header["levels"], plot._levels._host
    drawn = [b for b, d in enumerate(index["drawn"]) if d]
    assert len(drawn) > 6
    chunks = {b: host.chunk(b) for b in drawn}
    fails = [drawn[-1]]

    def b64(data):
        return base64.b64encode(data).decode("ascii")

    arg = {
        "index": index,
        "chunks": {b: b64(chunk) for b, (chunk, _) in chunks.items()},
        "tips": {b: b64(gzip.compress(tips.encode())) for b, (_, tips) in chunks.items()},
        "members": b64(host.members()),
        "fails": fails,
    }
    (tmp_path / "arg.json").write_text(json.dumps(arg))
    run = subprocess.run(
        [NODE, script, tmp_path / "arg.json"],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(run.stdout)
    # Before any is asked for, each is had of the host, and none is here
    assert out["before"] == [[True, None, False]] * len(drawn)
    # The 3 wanted most, the block wanted twice first, none not drawn; and those wanted but not
    # asked for forgotten, none asked for again
    order = [drawn[0], *reversed(drawn[1:])]
    assert out["first"] == order[:3]
    assert out["loading"] == [b in order[:3] for b in drawn]
    assert out["still"] == out["first"]
    # As they come, none more until they are wanted again, at the frame that their coming draws
    assert out["next"] == out["first"]
    assert out["then"] == order[:3] + [b for b in reversed(drawn) if b not in order[:3]][:3]
    # Each block asked for once, the members' table once
    assert out["all"] == len(drawn) + 1 and sorted(out["loads"][:-1]) == drawn
    assert out["loads"][-1] == "members"
    # Each chunk as the host built it, and one the host failed not had
    for b in drawn:
        got = out["got"][str(b)]
        if b in fails:
            assert got is None
            continue
        want, columns = _payload(chunks[b][0])
        assert got["header"] == want
        for name, values in columns.items():
            assert got[name] == pytest.approx(values)
    assert out["has"] == [b not in fails for b in drawn]
    # The tooltips came with each chunk
    assert out["tipAsks"] == 0
    for b, table in zip(drawn, out["tipTables"]):
        assert table == (None if b in fails else json.loads(chunks[b][1]))
    # The members' table, its header at once and its columns once it came
    want, columns = _payload(host.members())
    early = {"header": index["members"], "home": None, "key": 0, "ready": False}
    assert out["early"] == early and index["members"]["members"] == want["members"]
    assert out["members"]["ready"] and out["again"]
    assert out["members"]["member_0"] == pytest.approx(columns["member_0"])


# A widget's kernel as the viewer asks it for the levels: each ask one message, however often it
# is made; each reply's buffers, as views of more than they hold, copied; and an error a refusal
_KERNEL = """
const sent = [], handlers = [];
const model = { send: (m) => sent.push(m), on: (name, f) => handlers.push([name, f]) };
const host = kernelLevels(model), same = kernelLevels(model) === host;
const a = host.ask(3), b = host.ask(3), m = host.ask("members"), e = host.ask(4);
const big = new Uint8Array([9, 1, 2, 3, 4, 9]);
const reply = (msg, buffers) => handlers.forEach(([, f]) => f(msg, buffers));
reply({ type: "other", block: 3 }, []);
reply({ type: "levels", block: 3 }, [new DataView(big.buffer, 1, 4), new DataView(big.buffer, 5, 1)]);
reply({ type: "levels", members: true }, [new DataView(big.buffer, 0, 2)]);
reply({ type: "levels", block: 4, error: "no such block" }, []);
const parts = await a, error = await e.then(() => null, (err) => err.message);
console.log(JSON.stringify({ same, sent, names: handlers.map(([n]) => n), shared: a === b,
  parts: parts.map((p) => [p instanceof ArrayBuffer, Array.from(new Uint8Array(p))]),
  members: (await m).map((p) => Array.from(new Uint8Array(p))), error,
  again: host.ask(3) !== a, sentAgain: sent.length }));
"""  # noqa: E501


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_the_viewer_asks_a_widgets_kernel_for_the_levels(tmp_path):
    parts = [("const kernelHosts = new WeakMap();", "\n}\n")]
    (script := tmp_path / "kernel.mjs").write_text(_viewer_parts(parts) + _KERNEL)
    run = subprocess.run([NODE, script], capture_output=True, text=True, check=True)
    out = json.loads(run.stdout)
    assert out["same"] and out["shared"] and out["names"] == ["msg:custom"]
    assert out["sent"][:3] == [
        {"type": "levels", "block": 3},
        {"type": "levels", "members": True},
        {"type": "levels", "block": 4},
    ]
    assert out["parts"] == [[True, [1, 2, 3, 4]], [True, [9]]]
    assert out["members"] == [[9, 1]] and out["error"] == "no such block"
    # Answered, a block asked for again is asked of the kernel again
    assert out["again"] and out["sentAgain"] == 4


# A summary's scene with blocks open, for each case of them (how far each is open): each edge's
# ends (a block, a node of the graph by its ID, or a node of the scene), links, edge of the scene,
# kinds, opacity and opacity in full, and the nodes' places and fades; and the blocks wanted for
# each view, with those closed by a click that are left so
_OPEN = """
import { readFileSync } from "node:fs";
const { payload, index, text, cases, views } = JSON.parse(readFileSync(process.argv[2], "utf8"));
const data = parse(fromBase64(payload).buffer);
data.hidden = 0;
const script = { dataset: { index: text.at, members: text.members }, textContent: text.text };
const levels = levelChunks(index, script), tree = levelTree(levels);
const n = data.header.nodes;
function who(s, k) {
  if (s.block[k] >= 0) return ["b", s.block[k]];
  if (k < n) return ["s", k];
  const b = s.block[s.up[k]], c = levels.chunk(b);
  return ["n", c.node_id[k - s.first.get(b) - c.header.blocks]];
}
const out = cases.map((open) => {
  const look = { width: 2, color: 0, opacity: 0.5, bow: 0 };
  const s = levelScene(data, levels, tree, new Map(open), look);
  placeLevels(s, new Map(open));
  const edges = Array.from(s.src, (a, q) => [who(s, a), who(s, s.tgt[q]), s.links[q], s.edgeBase[q], s.kinds[q],
    s.opacity[q], s.gain[q], s.src[q], s.tgt[q]]);
  const col = (c) => Array.from(c);
  // Made a slice at a time, the same, though the blocks open change as it is made
  const live = new Map(open), steps = levelSteps(data, levels, tree, live, look);
  let step = steps.next(), slices = 1;
  live.clear();
  for (; !step.done; slices++) step = steps.next();
  const t = step.value;
  placeLevels(t, new Map(open));
  const same = ["src", "tgt", "links", "edgeBase", "kinds", "gain", "opacity", "up", "block", "x", "y", "r", "rel", "hidden"]
    .every((k) => String(col(s[k])) === String(col(t[k])));
  return { edges, n: s.header.nodes, up: col(s.up), block: col(s.block), x: col(s.x), y: col(s.y), r: col(s.r),
    rel: col(s.rel), hidden: col(s.hidden), same, slices, blocks: [...s.blocks], moving: [...s.moving] };
});
const wants = views.map(([v, pinned, shut, open]) => {
  const closed = new Set(shut), want = levelWant(data, levels, v, new Set(pinned), closed, new Map(open));
  return [[...want], [...closed]];
});
// The members hidden, each one at an odd place among the tree's nodes, with every block open
const all = new Map(cases[1]), hide = Uint8Array.from({ length: 1 << 16 }, (_, m) => m % 2);
const s = levelScene(data, levels, tree, all, { width: 2, color: 0, opacity: 0.5, bow: 0, hide });
placeLevels(s, all);
const member = Array.from(s.hidden, (_, k) => {
  if (k < n || s.block[k] >= 0) return -1;
  const b = s.block[s.up[k]], c = levels.chunk(b);
  return c.member[k - s.first.get(b) - c.header.blocks];
});
const hides = { member, hidden: Array.from(s.hidden), edges: Array.from(s.src, (a, q) => [a, s.tgt[q], s.edgeBase[q], s.gain[q]]) };
// The blocks with none of their members shown, each one at a place of 1 in 3: every block
// drawn pinned, and every one open
const empty = Uint8Array.from({ length: levels.blocks }, (_, b) => (b % 3 === 1 ? 1 : 0));
const drawable = [...Array(levels.blocks).keys()].filter((b) => levels.chunk(b));
const want = levelWant(data, levels, views[0][0], new Set(drawable), new Set(), new Map(), empty);
const e = levelScene(data, levels, tree, all, { width: 2, color: 0, opacity: 0.5, bow: 0, empty, muted: [7, 8] });
const empties = { want: [...want], drawable, block: Array.from(e.block), fill: Array.from(e.fill), border: Array.from(e.border),
  edges: Array.from(e.src, (a, q) => [a, e.tgt[q], e.edgeBase[q], e.gain[q]]) };
// How near to opening a block is asked for ahead, by its size
const ahead = [0, 2000, 2000 * 10 ** 0.5, 20000, 1e6].map(aheadAt);
const pieces = drawable.map((b) => [pieceSize(levels, b), levels.chunk(b).header.children]);
console.log(JSON.stringify({ out, wants, hides, empties, ahead, pieces }));
"""  # noqa: E501


def _chunks_of(html):
    """A summary's payload header and columns, and each block's chunk (or None), with the
    payload and the chunks' script."""
    payload = re.search(r'class="ec-payload">([^<]+)<', html).group(1)
    (at, members_at, text), _ = _page_levels(html)
    header, columns = _payload(base64.b64decode(payload))
    for name, value in header["constants"].items():
        columns.setdefault(name, (value,) * header["nodes"])
    where = {b: (start, size) for b, start, size in json.loads(at)}
    chunks = []
    for b in range(header["levels"]["blocks"]):
        if b not in where:
            chunks.append(None)
            continue
        start, size = where[b]
        chunk, part = _payload(base64.b64decode(text)[start : start + size])
        for name, value in chunk["constants"].items():
            count = "nodes" if name.startswith("node_id") or name == "member" else "children"
            part.setdefault(name, (value,) * chunk[count])
        chunks.append((chunk, part))
    return payload, {"at": at, "members": members_at, "text": text}, header, columns, chunks


def _drawn_between(graph, index, chunks, open_):
    """The edges drawn with the blocks of `open_` open, as the graph's edges between what is drawn
    of their ends: the outermost block closed that holds one, or else the node."""
    home = {}
    for b, chunk in enumerate(chunks):
        if chunk:
            home.update(dict.fromkeys(chunk[1]["node_id"][: chunk[0]["nodes"]], b))

    def rep(v):
        chain, b = [], home[v]
        while b is not None:
            chain.append(b)
            b = index["parent"][b]
        return next((("b", b) for b in reversed(chain) if b not in open_), ("n", v))

    drawn = {}
    for _, u, v in graph.get_edges_as_tuples():
        if u in home and v in home and rep(u) != rep(v):
            pair = (rep(u), rep(v))
            pair = pair if graph.is_directed() else tuple(sorted(pair))
            drawn[pair] = drawn.get(pair, 0) + 1
    return drawn


def _levels_graphs():
    """Graphs whose summaries open: Les Miserables' communities, split down to the characters,
    and a known hierarchy of 4 groups of 4 subgroups, undirected and directed, most edges
    within a subgroup and fewer across a group and across the graph."""
    yield ec.les_miserables(), {}
    for directed in (False, True):
        rng = random.Random(3)
        graph = ec.Graph(directed=directed).add_nodes(range(240))
        ids = list(range(1, 241))
        graph.set_node_attrs("group", {v: (v - 1) // 60 for v in ids})
        graph.set_node_attrs("subgroup", {v: (v - 1) // 15 for v in ids})
        pairs = set()
        while len(pairs) < 900:
            a, u = rng.choice(ids), rng.random()
            span = 240 if u < 0.15 else 60 if u < 0.4 else 15
            lo = (a - 1) // span * span
            b = rng.randint(lo + 1, lo + span)
            if a != b:
                pairs.add((a, b))
        graph.add_edges(sorted(pairs))
        yield graph, {"by": ["group", "subgroup"]}


def _open_script(path, tail):
    """A script at `path` of the viewer's opening of blocks, from parsing the chunks to
    `placeLevels()`, then `tail`."""
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    parts = []
    for start, end in [
        ("const NEAR = ", ";\n"),
        ("const BUDGET_MIN = ", ";\n"),
        ("const at = (col, i) =>", ";\n"),
        ("function ecv1(buffer) {", "\n}\n"),
        ("export function parse(buffer) {", "\n}\n"),
        ("const CHUNK_COLUMNS = {", "\n};\n"),
        ("function parseChunk(buffer) {", "\n}\n"),
        ("function levelChunks(index, script, tipScript, host = null) {", "\n}\n"),
        ("const LEVELS_ASKED = ", ";\n"),
        ("const fromBase64 = (text) => {", "\n};\n"),
        ("function shuffled(m) {", "\n}\n"),
        ("function* shuffling(m) {", "\n}\n"),
    ]:
        at = js.index(start)
        parts.append(js[at : js.index(end, at) + len(end)])
    # From the constants of opening to `placeLevels()`, the scenes made in slices of a few nodes
    # or edges
    at = js.index("const OPEN_PX = ")
    opening = js[at : js.index("\n}\n", js.index("function placeLevels(")) + 3]
    assert "SLICE_WORK = 4096," in opening
    parts.append(opening.replace("SLICE_WORK = 4096,", "SLICE_WORK = 7,"))
    path.write_text("".join(parts).replace("export ", "") + tail)
    return path


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_a_summarys_blocks_open_with_each_edge_drawn_once(tmp_path, monkeypatch):
    monkeypatch.setattr(reduction, "LEVEL_MAX", 5)
    script = _open_script(tmp_path / "open.mjs", _OPEN)
    rng = random.Random(1)
    for graph, reduce in _levels_graphs():
        reduce = {"to": "communities", "open": True, **reduce}
        html = graph.plot(reduce=reduce, backend="viewer", seed=1)
        payload, text, header, columns, chunks = _chunks_of(html._repr_html_())
        index, n = header["levels"], header["nodes"]
        parent = index["parent"]
        tops = [b for b in index["top"] if b is not None and chunks[b]]
        drawable = [b for b, chunk in enumerate(chunks) if chunk]
        assert len(drawable) > len(tops) > 1
        # Its parent before it, as the blocks are numbered
        assert all(p is None or p < b for b, p in enumerate(parent))
        # The top blocks, all of them, some at random (each with its parent), and some half open
        cases = [{b: 1 for b in tops}, {b: 1 for b in drawable}]
        for _ in range(3):
            some = {}
            for b in drawable:
                if (parent[b] is None or parent[b] in some) and rng.random() < 0.6:
                    some[b] = 1
            cases.append(some)
        cases.append({b: rng.choice([0.3, 1]) for b in drawable})
        cases.append({b: 0.5 if parent[b] is None else 1 for b in drawable})
        # Views of the largest top block's disc, as large as (its radius) 100, 50 or 20 pixels,
        # and away from it
        big = max(range(n), key=lambda i: columns["r"][i] if index["top"][i] is not None else -1)
        b0 = index["top"][big]
        x, y, r = (columns[c][big] for c in "xyr")

        def view(size, dx=0.0):
            return {"cx": x + dx, "cy": y, "px": size / r, "cw": 800, "ch": 600}

        views = [
            [view(100), [], [], []], [view(50), [], [], []], [view(50), [], [], [[b0, 1]]],
            [view(20), [], [], [[b0, 1]]], [view(1), [b0], [], []], [view(100), [], [b0], []],
            [view(20), [], [b0], []], [view(100, 1000 * r), [], [], []],
        ]  # fmt: skip
        arg = {"payload": payload, "index": index, "text": text, "views": views}
        arg["cases"] = [list(c.items()) for c in cases]
        (tmp_path / "arg.json").write_text(json.dumps(arg))
        run = subprocess.run(
            [NODE, script, tmp_path / "arg.json"], capture_output=True, text=True, check=True
        )
        out = json.loads(run.stdout)
        for case, got in zip(cases, out["out"]):
            steady = set()
            for b in sorted(case):
                if case[b] >= 1 and (parent[b] is None or parent[b] in steady):
                    steady.add(b)
            edges = []
            for a, b, links, own, kind, opacity, gain, s, t in got["edges"]:
                pair = (tuple(a), tuple(b))
                ends = pair if graph.is_directed() else tuple(sorted(pair))
                edges.append((ends, links, own, kind))
            # Each edge between two ends once, and kinds of both only while some blocks move
            assert len({e[0] for e in edges}) == len(edges)
            assert {e[3] for e in edges} <= ({1} if steady == set(case) else {1, 2, 3})
            for tag, held in ((1, set(case)), (2, steady)):
                want = _drawn_between(graph, index, chunks, held)
                if tag == 2 and steady == set(case):
                    continue
                mine = [e for e in edges if e[3] & tag]
                assert {e[0] for e in mine} == set(want)
                # The graph's edges between the summary's blocks closed are the summary's own,
                # and the others are each counted once
                for pair, links, own, kind in mine:
                    top = all(p[0] == "b" and parent[p[1]] is None for p in pair)
                    assert (own >= 0) == top
                    if not top and (kind == tag or kind == 3):
                        assert links == want[pair]
            # The same made in slices, and with the blocks moving that aren't open all the way,
            # or are in one that isn't
            assert got["same"] and got["slices"] > 1
            assert sorted(got["blocks"]) == sorted(case)
            assert set(got["moving"]) == set(case) - steady
            # The children where their parents' discs open, and the discs open faded
            up, block, xs, ys, rs, rel = (got[k] for k in ("up", "block", "x", "y", "r", "rel"))
            grown = [1.0] * got["n"]
            for k in range(n, got["n"]):
                u, p = up[k], case[block[up[k]]]
                assert xs[k] == pytest.approx(xs[u] + rs[u] * rel[4 * k] * p, abs=1e-6)
                assert ys[k] == pytest.approx(ys[u] + rs[u] * rel[4 * k + 1] * p, abs=1e-6)
                assert rs[k] == pytest.approx(rs[u] * rel[4 * k + 3] * p, abs=1e-6)
                grown[k] = grown[u] * p
            for k, b in enumerate(block):
                if b in case:
                    assert got["hidden"][k] == pytest.approx(0.92 * case[b])
            # The edges drawn open fade in with their ends, and those drawn closed fade out
            closing = [1 - case[b] if b in case else 1 for b in block]
            for _, _, _, _, kind, opacity, gain, s, t in got["edges"]:
                fade = {1: min(grown[s], grown[t]), 2: min(closing[s], closing[t]), 3: 1}[kind]
                assert opacity == pytest.approx(gain * fade, abs=1e-6)
        # A block opens drawn past 64 pixels, and closes below 32; one opened by a click opens
        # at any size, and one closed by one stays so until drawn below 32 pixels; none opens
        # out of view
        wants = out["wants"]
        (big100, _), (big50, _), (open50, _), (open20, _) = wants[:4]
        (pinned, _), (shut100, left100), (shut20, left20), (away, _) = wants[4:]
        assert b0 in big100 and b0 not in big50 and b0 in open50 and b0 not in open20
        assert b0 in pinned and set(pinned) == {b0}
        assert b0 not in shut100 and left100 == [b0] and left20 == [] and b0 not in shut20
        assert b0 not in away
        # Asked for ahead at half of 64 pixels, and a block whose piece has more than 2,000
        # children further ahead, at a quarter for 20,000 and more, its children told from the
        # sizes
        assert out["ahead"] == pytest.approx([32, 32, 32 / 2**0.5, 16, 16])
        assert all(size == children for size, children in out["pieces"])
        # The members that the filters hide are hidden, and the edges to them drawn clear
        hides = out["hides"]
        member, hidden = hides["member"], hides["hidden"]
        assert {m % 2 for m in member if m >= 0} == {0, 1}
        for m, h in zip(member, hidden):
            if m >= 0:
                assert h == m % 2
        for a, b, own, gain in hides["edges"]:
            if own < 0:
                assert gain == (0 if hidden[a] == 1 or hidden[b] == 1 else 0.5)
        # A block with none of its members shown doesn't open, nor what it holds; drawn in an
        # open block, it is muted, and its edges clear
        empties = out["empties"]
        want, block = set(empties["want"]), empties["block"]

        def kept(b):
            return b is None or (b % 3 != 1 and kept(parent[b]))

        assert want == {b for b in empties["drawable"] if kept(b)} and want
        for k, b in enumerate(block):
            if k >= n and b >= 0:
                muted = (empties["fill"][k], empties["border"][k]) == (7, 8)
                assert muted == (b % 3 == 1)
        gone = [b >= 0 and b % 3 == 1 for b in block]
        assert any(gone)
        for a, b, own, gain in empties["edges"]:
            if own < 0:
                assert gain == (0 if gone[a] or gone[b] else 0.5)
        # Each wanted with its parent, and its parent first
        for want, _ in out["wants"]:
            assert all(parent[b] is None or parent[b] in want[: want.index(b)] for b in want)


# A 3D summary's scene with blocks open, for each case of them: its nodes' places and their
# parents; and the blocks wanted for each view, each with an eye
_OPEN_3D = """
import { readFileSync } from "node:fs";
const { payload, index, text, cases, views } = JSON.parse(readFileSync(process.argv[2], "utf8"));
const data = parse(fromBase64(payload).buffer);
data.hidden = 0;
const script = { dataset: { index: text.at, members: text.members }, textContent: text.text };
const levels = levelChunks(index, script), tree = levelTree(levels);
const col = (c) => Array.from(c);
const out = cases.map((open) => {
  const s = levelScene(data, levels, tree, new Map(open), { width: 2, color: 0, opacity: 0.5, bow: 0 });
  placeLevels(s, new Map(open));
  return { n: s.header.nodes, up: col(s.up), block: col(s.block), x: col(s.x), y: col(s.y), z: col(s.z),
    r: col(s.r), rel: col(s.rel), origin: s.origin };
});
const wants = views.map(([v, pinned]) => [...levelWant(data, levels, v, new Set(pinned), new Set(), new Map())]);
console.log(JSON.stringify({ out, wants, z: col(data.z) }));
"""  # noqa: E501


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_a_3d_summarys_blocks_open_by_their_size_as_seen(tmp_path, monkeypatch):
    monkeypatch.setattr(reduction, "LEVEL_MAX", 5)
    script = _open_script(tmp_path / "open.mjs", _OPEN_3D)
    graph = ec.les_miserables()
    html = graph.plot(reduce={"to": "communities", "open": True}, backend="viewer", seed=1, dim=3)
    payload, text, header, columns, chunks = _chunks_of(html._repr_html_())
    index, n = header["levels"], header["nodes"]
    tops = [b for b in index["top"] if b is not None and chunks[b]]
    drawable = [b for b, chunk in enumerate(chunks) if chunk]
    big = max(range(n), key=lambda i: columns["r"][i] if index["top"][i] is not None else -1)
    b0 = index["top"][big]
    x, y, z, r = (columns[c][big] for c in "xyzr")
    # The child block of the largest top block's that is largest of those well toward the eye
    head, part = chunks[b0]
    j = max((j for j in range(head["blocks"]) if part["z"][j] > 0.1), key=lambda j: part["r"][j])
    c0, rc, cz = part["block"][j], r * part["r"][j], part["z"][j]
    child = [x + r * part["x"][j], y + r * part["y"][j], z + r * cz]

    def view(target, size, dist, yaw=0.0):
        # The eye `dist` from `target`, toward +z turned by `yaw`, and the target drawn in the
        # middle, `size` pixels to a unit
        turn = [math.sin(math.radians(yaw)), math.cos(math.radians(yaw)), 0.0, 1.0]
        eye = {"target": target, "turn": turn, "eye": [0, 0, dist, dist], "root": 1}
        return {"cx": 0, "cy": 0, "px": size, "cw": 800, "ch": 600, "eye": eye}

    d = 4 * r
    views = [
        [view([x, y, z], 100 / r, d), []],
        [view([x, y, z + d], 100 / r, d), []],
        [view([x, y, z - d / 2], 40 / r, d), []],
        [view([x, y, z - d / 2], 40 / r, d, yaw=180), []],
        [view([x, y, z - 2 * d], 1000 / r, d), []],
        [view([x, y, z - 2 * d], 1000 / r, d), [b0]],
        [view(child, 80 / rc, 2 * r * cz), []],
        [view([*child[:2], child[2] + r * cz], 80 / rc, 2 * r * cz), []],
    ]
    cases = [{b: 1 for b in tops}, {b: 0.5 if index["parent"][b] is None else 1 for b in drawable}]
    arg = {"payload": payload, "index": index, "text": text, "views": views}
    arg["cases"] = [list(c.items()) for c in cases]
    (tmp_path / "arg.json").write_text(json.dumps(arg))
    run = subprocess.run(
        [NODE, script, tmp_path / "arg.json"], capture_output=True, text=True, check=True
    )
    out = json.loads(run.stdout)
    # A block drawn 100 pixels across opens, and twice as far from the eye, behind the target,
    # it is drawn 50 and stays closed; half as far, toward the eye, it is drawn 80 and opens, but
    # not with the eye turned around, past it
    at, far, near, turned, behind, pinned, kid, past = (set(w) for w in out["wants"])
    assert b0 in at and b0 not in far and b0 in near and b0 not in turned
    # Behind the eye, none opens, but for one opened by a click
    assert not behind and pinned == {b0}
    # A child opens by its own depth in its parent's sphere: drawn 80 there, and 53 a little
    # behind it, as it would be there too were it at its parent's depth
    assert {b0, c0} <= kid and b0 in past and c0 not in past
    # The children at their places in their parents' spheres, as far as each is open
    for case, got in zip(cases, out["out"]):
        assert got["origin"] == [0, 0, 0]
        assert got["z"][:n] == pytest.approx(out["z"], abs=1e-4)
        up, block, xs, ys, zs, rs, rel = (
            got[k] for k in ("up", "block", "x", "y", "z", "r", "rel")
        )
        assert got["n"] > n
        for k in range(n, got["n"]):
            u, p = up[k], case[block[up[k]]]
            assert xs[k] == pytest.approx(xs[u] + rs[u] * rel[4 * k] * p, abs=1e-4)
            assert ys[k] == pytest.approx(ys[u] + rs[u] * rel[4 * k + 1] * p, abs=1e-4)
            assert zs[k] == pytest.approx(zs[u] + rs[u] * rel[4 * k + 2] * p, abs=1e-4)
            assert rs[k] == pytest.approx(rs[u] * rel[4 * k + 3] * p, abs=1e-4)
        assert any(rel[4 * k + 2] for k in range(n, got["n"]))


def test_the_rest_of_the_viewer_knows_the_open_blocks():
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    # A member's hover shows its own tooltip, and the selection stays on the summary's nodes
    assert "function sceneTip(hit) {" in js and "function summaryOf(hit) {" in js
    # The search finds the children open, and flies to the one chosen and rings it
    assert "function childSpot({ block, j }) {" in js and "let foundChild = null;" in js
    assert "if (foundChild) drawFound();" in js
    # A block wanted opens once its parent is open all the way
    assert "opened.get(levels.parent[b]) >= 1) moving = true;" in js
    # The simulation is off while blocks are open
    assert "if (opened.size) return;" in js and '"Off while blocks are open"' in js
    # The view has the blocks open, and takes them back
    assert "const paths = openNames();" in js and "...open].join" in js
    assert "if (v?.open !== undefined) openTo(v.open ?? []);" in js
    # A block with none of its members shown is muted, its edges hidden, and doesn't open on a
    # click, the pointer over it saying so; its tooltip, and any block's with some hidden,
    # counts its members shown
    assert "emptyAt(i) ? sel.muted : at(styled.fill, i)" in js and "emptyAt(a) || emptyAt(z)" in js
    assert "if (styled.empty?.[block]) return true;" in js
    assert ".ec-viewer canvas.ec-grab.ec-empty { cursor: not-allowed; }" in js
    assert 'canvas.classList.toggle("ec-empty", disc >= 0 && styled.empty?.[disc] === 1);' in js
    assert '["shown", `${shownIn[disc]} of ${levels.sizes[disc]}`]' in js


def _kernel(monkeypatch, kernel=True):
    """IPython, as a notebook's kernel has it, or as a terminal's (without a kernel)."""
    shell = type("Shell", (), {"kernel": object()})() if kernel else object()
    fake = type(sys)("IPython")
    fake.get_ipython = lambda: shell
    monkeypatch.setitem(sys.modules, "IPython", fake)
    monkeypatch.delenv("QUARTO_FIG_FORMAT", raising=False)


def test_a_viewer_plot_is_a_widget_in_a_notebooks_kernel(monkeypatch):
    js = svg_renderer._runtime_js()
    plot = ec.karate_club().plot(backend="viewer", seed=1)
    svg = ec.karate_club().plot(seed=1)
    # A kernel, but not one that Quarto runs to render a page, nor IPython in a terminal
    with monkeypatch.context() as m:
        _kernel(m)
        assert svg_renderer._widget_host()
        m.setenv("QUARTO_FIG_FORMAT", "png")
        assert not svg_renderer._widget_host()
        _kernel(m, kernel=False)
        assert not svg_renderer._widget_host()
        m.delitem(sys.modules, "IPython")
        assert not svg_renderer._widget_host()
    monkeypatch.setattr(svg_renderer, "_widget_host", lambda: False)
    assert plot._repr_mimebundle_() is None
    monkeypatch.setattr(svg_renderer, "_widget_host", lambda: True)
    data, metadata = plot._repr_mimebundle_()
    widget = plot.widget
    assert widget is plot.widget and data["text/plain"] == repr(plot)
    assert data["application/vnd.jupyter.widget-view+json"]["model_id"] == widget.model_id
    # The widget holds the plot and its state, and its module is the runtime
    assert widget._esm == js and widget.html == plot.as_raw_html(runtime="none")
    assert widget.selection == plot._raw("selection") and widget.view == plot.view
    assert widget.filters == []
    # Not the other renderings
    assert svg._repr_mimebundle_() is None and svg.widget is None
    # marimo shows the widget, and the other renderings as before
    assert plot._display_() is widget
    shown = svg._display_()
    assert shown._repr_html_() == svg._repr_html_() and shown._repr_png_() == svg._repr_png_()


def test_the_viewers_state_is_what_the_viewer_has():
    plot = ec.karate_club().plot(backend="viewer", seed=1)
    home = plot.view
    assert plot.selection == {"nodes": [], "edges": []} and plot.filters == []
    assert set(home) == {"x", "y", "zoom"} and home["zoom"] == 1
    # Each ID once and in order, and an undirected edge's ends in order
    plot.selection = {"nodes": [3, 1, 3, "2"], "edges": [(2, 1), [1, 2], (4, 3)]}
    assert plot.selection == {"nodes": [1, 2, 3], "edges": [(1, 2), (3, 4)]}
    plot.selection = {"edges": [(2, 1)]}
    assert plot.selection == {"nodes": [], "edges": [(1, 2)]}
    plot.selection = None
    assert plot.selection == {"nodes": [], "edges": []}
    g = ec.Graph(directed=True)
    g.add_edges([("a", "b"), ("b", "a")], auto_create_nodes=True)
    directed = g.plot(backend="viewer", seed=1)
    directed.selection = {"edges": [(2, 1), (1, 2)]}
    assert directed.selection["edges"] == [(1, 2), (2, 1)]
    # The view keeps what is left out, and the viewer's zooms; None is the view that fits
    plot.view = {"zoom": 5000}
    assert plot.view == {**home, "zoom": 1000.0}
    plot.view = {"x": 10, "zoom": 0.1}
    assert plot.view == {"x": 10.0, "y": home["y"], "zoom": 0.25}
    plot.view = None
    assert plot.view == home
    # A filter's "of" can be left out, and its range is from low to high
    plot.filters = [
        {"attr": "age", "range": [30, 40]},
        {"attr": "w", "of": "edges", "range": (1, 1)},
    ]
    assert plot.filters == [
        {"attr": "age", "of": None, "range": (30.0, 40.0)},
        {"attr": "w", "of": "edges", "range": (1.0, 1.0)},
    ]
    plot.filters = None
    assert plot.filters == []
    bad = [
        ("selection", [1, 2], TypeError, "takes a dict"),
        ("selection", {"node": [1]}, ValueError, "not 'node'"),
        ("selection", {"nodes": [True]}, TypeError, "takes node IDs"),
        ("selection", {"nodes": ["a"]}, TypeError, "takes node IDs"),
        ("selection", {"edges": [(1, 2, 3)]}, TypeError, r"takes \(u, v\) pairs"),
        ("view", {"zoom": 0}, ValueError, "more than 0"),
        ("view", {"x": float("nan")}, TypeError, "finite number"),
        ("view", {"cx": 1}, ValueError, "not 'cx'"),
        ("filters", {"attr": "age"}, TypeError, "list of dicts"),
        ("filters", [{"attr": 1, "range": (0, 1)}], TypeError, "attribute's name"),
        ("filters", [{"attr": "a", "of": "graph", "range": (0, 1)}], ValueError, "'nodes'"),
        ("filters", [{"attr": "a", "range": 1}], TypeError, r"\(low, high\) pair"),
        ("filters", [{"attr": "a", "range": (2, 1)}], ValueError, "from low to high"),
    ]
    for name, value, error, match in bad:
        with pytest.raises(error, match=match):
            setattr(plot, name, value)
    assert plot.selection == {"nodes": [], "edges": []} and plot.filters == []
    # The other renderings have none of it
    svg = ec.karate_club().plot(seed=1)
    assert svg.selection is svg.view is svg.filters is None
    for name in ("selection", "view", "filters"):
        with pytest.raises(ValueError, match="Only a plot with backend='viewer'"):
            setattr(svg, name, None)
    with pytest.raises(ValueError, match="Only a plot with backend='viewer'"):
        svg.on_change(print)


def test_the_viewers_selection_is_the_graphs():
    g = ec.karate_club()
    plot = g.plot(backend="viewer", seed=1)
    plot.selection = {"nodes": [1, 34, 99]}
    assert sorted(g.get_selected_node_ids()) == [1, 34]
    assert g.plot(highlight="selection", seed=1).svg == g.plot(highlight=[1, 34], seed=1).svg
    # A pair selects every edge between its ends
    plot.selection = {"edges": [(2, 1), (1, 3), (5, 99)]}
    edges = sorted(g.find_edge_ids(1, 2) + g.find_edge_ids(1, 3))
    assert g.get_selected_node_ids() == [] and sorted(g.get_selected_edge_ids()) == edges
    assert (
        g.plot(highlight_edges="selection", seed=1).svg == g.plot(highlight_edges=edges, seed=1).svg
    )
    # A graph selects nodes or edges, so it has the nodes of both
    plot.selection = {"nodes": [5], "edges": [(1, 2)]}
    assert g.get_selected_node_ids() == [5] and g.get_selected_edge_ids() == []
    plot.selection = None
    assert g.get_selected_node_ids() == [] and g.get_selected_edge_ids() == []
    # Selecting in the graph leaves the viewer's selection
    g.select_nodes_by_id([7])
    assert plot.selection == {"nodes": [], "edges": []}
    g2 = ec.Graph(directed=True)
    g2.add_edges([("a", "b"), ("a", "b"), ("b", "a")], auto_create_nodes=True)
    directed = g2.plot(backend="viewer", seed=1)
    directed.selection = {"edges": [(1, 2)]}
    assert sorted(g2.get_selected_edge_ids()) == sorted(g2.find_edge_ids(1, 2)) != []
    assert len(g2.get_selected_edge_ids()) == 2


def test_on_change_follows_the_viewer_and_python():
    g = ec.karate_club()
    plot = g.plot(backend="viewer", seed=1)
    seen = []

    @plot.on_change
    def changed(name, value):
        seen.append((name, value, sorted(g.get_selected_node_ids())))

    assert callable(changed)
    plot.selection = {"nodes": [2, 1]}
    plot.selection = {"nodes": [1, 2]}
    plot.view = {"zoom": 2}
    plot.filters = []
    assert seen == [
        ("selection", {"nodes": [1, 2], "edges": []}, [1, 2]),
        ("view", {**plot.view, "zoom": 2.0}, [1, 2]),
    ]
    # Once there is a widget, it holds the state, which the viewer changes through it
    widget = plot.widget
    assert widget.selection == {"nodes": [1, 2], "edges": []} and widget.view["zoom"] == 2
    seen.clear()
    widget.selection = {"nodes": [34], "edges": []}
    widget.filters = [{"attr": "faction", "of": "nodes", "range": [1, 1]}]
    assert seen == [
        ("selection", {"nodes": [34], "edges": []}, [34]),
        ("filters", [{"attr": "faction", "of": "nodes", "range": (1.0, 1.0)}], [34]),
    ]
    assert plot.selection["nodes"] == [34]
    plot.view = None
    assert widget.view == plot.view and seen[-1][0] == "view"
    with pytest.raises(TypeError, match="callback= must be a function"):
        plot.on_change("print")


def test_the_widgets_module_renders_the_plot():
    js = (Path(svg_renderer.__file__).parent / "static" / "viewer.js").read_text()
    # anywidget's render(): the element, once upgraded, with its state both ways, and drawn
    # again for new HTML. The default export gives it to anywidget, Panel and marimo, and is
    # Streamlit's component
    assert "export default function host(component) {" in js
    assert "component?.parentElement ? streamlit(component) : { render }" in js
    assert "function render({ model, el })" in js and 'model.on("change:html", draw)' in js
    assert "customElements.upgrade(plot)" in js and "model.save_changes()" in js
    assert '"ec-change"' in js and 'const STATES = ["selection", "view", "filters"];' in js
    assert tuple(svg_renderer.STATES) == ("selection", "view", "filters")
    # A shadow root, as marimo shows a widget in, has the style, the focus and the clicks
    assert "root.getRootNode()" in js and "e.composedPath()" in js
    assert "document.activeElement" not in js


def _aged():
    g = ec.karate_club()
    g.set_node_attrs("age", [20 + i for i in range(34)], nodes=g.get_node_ids(limit=None))
    return g


def _drawn(svg):
    """The nodes that an SVG draws, by ID: (x, y, r)."""
    found = re.findall(
        r'<circle cx="([-\d.]+)" cy="([-\d.]+)" r="([\d.]+)"[^>]*data-node="(\d+)"', svg
    )
    return {int(i): (float(x), float(y), float(r)) for x, y, r, i in found}


def test_plot_filters_leave_out_what_they_hide():
    g = _aged()
    age = g.get_node_attrs("age")
    shown = {i for i, a in age.items() if 30 <= a <= 45}
    p = g.plot(
        seed=1, backend="svg", edge_routing="straight", filters=[{"attr": "age", "range": (30, 45)}]
    )
    assert set(_drawn(p.svg)) == shown
    ends = [(u, v) for _, u, v in g.get_edges_as_tuples() if u in shown and v in shown]
    assert p.svg.count("data-edge=") == len(ends)
    # The images draw them alike, and an edge's attribute filters edges
    g.plot(seed=1, backend="png", filters=[{"attr": "age", "range": (30, 45)}])._png_bytes()
    edge_ids = [e for e, _, _ in g.get_edges_as_tuples()]
    g.set_edge_attrs("w", {e: float(k) for k, e in enumerate(edge_ids)})
    p = g.plot(
        seed=1,
        backend="svg",
        edge_routing="straight",
        filters=[{"attr": "w", "of": "edges", "range": (0, 9)}],
    )
    assert len(_drawn(p.svg)) == 34 and p.svg.count("data-edge=") == 10


def test_plot_filters_of_values_turn_the_legends_swatches_off():
    g = ec.karate_club()
    faction = g.get_node_attrs("faction")
    p = g.plot(
        seed=1, backend="svg", color_by="faction", filters=[{"attr": "faction", "values": [2]}]
    )
    assert set(_drawn(p.svg)) == {i for i, f in faction.items() if f == 2}
    # The swatch off is faint, as the viewer draws it
    faint = re.findall(r'<g opacity="0\.35">(.*?)</g>', p.svg)
    assert len(faint) == 1 and ">1</text>" in faint[0]
    assert '<g opacity="0.35">' not in g.plot(seed=1, backend="svg", color_by="faction").svg


@pytest.mark.parametrize(
    "filters, error",
    [
        ([{"attr": "nope", "range": (1, 2)}], ValueError),
        ([{"attr": "age", "values": [1]}], ValueError),
        ([{"attr": "faction"}], ValueError),
        ([{"attr": "faction", "range": (1, 2), "values": [1]}], ValueError),
        ([{"attr": "faction", "values": [[1]]}], TypeError),
        ([{"attr": "faction", "values": 1}], TypeError),
        ([{"attr": "faction", "values": [float("nan")]}], TypeError),
        ([{"attr": "faction", "of": "edges", "values": [1]}], ValueError),
        ({"attr": "faction", "values": [1]}, TypeError),
    ],
)
def test_plot_filters_are_checked(filters, error):
    with pytest.raises(error):
        _aged().plot(seed=1, backend="svg", color_by="faction", filters=filters)


def test_plot_filters_of_values_need_the_legend():
    with pytest.raises(ValueError, match="swatches in the legend"):
        ec.karate_club().plot(
            backend="svg",
            color_by="faction",
            legend=False,
            filters=[{"attr": "faction", "values": [1]}],
        )


def test_filters_of_values_are_normalized():
    norm = svg_renderer._norm_filters
    assert norm([{"attr": "a", "values": {"b", "a"}}]) == [
        {"attr": "a", "of": None, "values": ["a", "b"]}
    ]
    # Each once, 1 and True alike, as the legend's groups take them
    assert norm([{"attr": "a", "of": "nodes", "values": [1, True, 1.0, None, 2]}])[0]["values"] == [
        1,
        None,
        2,
    ]
    # As the viewer gives them back
    given = [
        {"attr": "a", "of": "edges", "values": ["x"]},
        {"attr": "b", "of": "nodes", "range": [1, 2]},
    ]
    assert norm(given) == [given[0], {"attr": "b", "of": "nodes", "range": [1.0, 2.0]}]


def test_plot_view_draws_what_the_viewer_shows_there():
    g = ec.karate_club()
    home = g.plot(seed=1, backend="svg", view={})
    at = g.plot(seed=1, backend="svg", view={"zoom": 2.0})
    vb = [float(v) for v in re.search(r'viewBox="([^"]+)"', home.svg).group(1).split()]
    assert vb == [float(v) for v in re.search(r'viewBox="([^"]+)"', at.svg).group(1).split()]
    hx, hy = vb[0] + vb[2] / 2, vb[1] + vb[3] / 2
    before, after = _drawn(home.svg), _drawn(at.svg)
    assert len(before) == 34 and 0 < len(after) < 34
    for i, (x, y, r) in after.items():
        x0, y0, r0 = before[i]
        assert x == pytest.approx(hx + (x0 - hx) * 2, abs=0.2)
        assert y == pytest.approx(hy + (y0 - hy) * 2, abs=0.2)
        assert r == pytest.approx(r0 * 2**0.5, abs=0.1)
    # Framed as the viewer frames it: the legend along the bottom, the edges unrouted
    shown = g.plot(seed=1, backend="viewer", color_by="faction")
    framed = g.plot(seed=1, backend="svg", color_by="faction", view={})
    assert _drawn(framed.svg) == _drawn(shown.svg)
    # The images too, and a point named
    g.plot(seed=1, backend="png", view={"x": 300, "y": 200, "zoom": 3})._png_bytes()


def test_plot_view_places_the_nodes_at_its_positions():
    g = ec.karate_club()
    ids = g.get_node_ids(limit=None)
    # Two nodes on one spot stay there, as overlap removal leaves them; IDs not in the graph
    # are left out
    places = {i: [40.0 + 18 * (k % 8), 60.0 + 30 * (k // 8)] for k, i in enumerate(sorted(ids))}
    places[2] = list(places[1])
    frame = [0.0, 0.0, 700.0, 500.0]
    view = {"positions": {**places, 999: [1.0, 2.0]}, "frame": frame}
    p = g.plot(backend="svg", view=view)
    assert re.search(r'viewBox="([^"]+)"', p.svg).group(1) == "0.0 0.0 700.0 500.0"
    drawn = _drawn(p.svg)
    assert len(drawn) == 34
    for i, (x, y, _) in drawn.items():
        assert (x, y) == pytest.approx(tuple(places[i]), abs=0.05)
    # At a camera, about the frame's middle
    zoomed = _drawn(g.plot(backend="svg", view={**view, "x": 100, "y": 100, "zoom": 2}).svg)
    for i, (x, y, _) in zoomed.items():
        assert x == pytest.approx(350 + (places[i][0] - 100) * 2, abs=0.05)
        assert y == pytest.approx(250 + (places[i][1] - 100) * 2, abs=0.05)
    # Without a frame, one fitted to them, and the same drawing for any layout or seed
    fitted = g.plot(backend="svg", view={"positions": places}, seed=3)
    assert 'viewBox="0.0 0.0 700.0 500.0"' not in fitted.svg
    assert fitted.svg == g.plot(backend="svg", layout="circular", view={"positions": places}).svg
    g.plot(backend="png", view=view)._png_bytes()
    with pytest.raises(ValueError, match="no \\(x, y\\) for 1 of the graph's nodes, as for node 5"):
        g.plot(backend="svg", view={"positions": {i: xy for i, xy in places.items() if i != 5}})


def test_the_viewer_starts_with_the_nodes_at_the_views_positions():
    g = ec.karate_club()
    places = {i: [10.0 * i, 5.0 * (i % 7)] for i in g.get_node_ids(limit=None)}
    p = g.plot(backend="viewer", view={"zoom": 2, "positions": places})
    html = p._repr_html_()
    header, columns = _html_payload(html)
    ids = [int(i) for i in g.get_node_ids(limit=None)]
    assert [round(x, 3) for x in columns["x"]] == [places[i][0] for i in ids]
    assert [round(y, 3) for y in columns["y"]] == [places[i][1] for i in ids]
    # The view has them, with the frame that zoom 1 fits; the options leave them to the
    # payload, and its code to the viewer's camera
    vb = header["viewbox"]
    assert p.view["positions"] == places and p.view["frame"] == pytest.approx(vb)
    options = _options(html)
    assert set(options["state"]["view"]) == {"x", "y", "zoom"} and options["state"]["placed"]
    assert options["moves"] is False
    assert "view" not in dict(options["call"]["args"])
    # What the view leaves out stays as it is, and the drawing as the viewer shows it
    p.view = {"zoom": 4}
    assert p.view["positions"] == places and p.view["zoom"] == 4
    again = g.plot(backend="svg", view=p.view)
    assert re.search(r'viewBox="([^"]+)"', again.svg).group(1) == " ".join(f"{v:.1f}" for v in vb)
    # From the viewer, as JSON has them
    p.view = {"positions": {str(i): xy for i, xy in places.items()}}
    assert p.view["positions"] == places


@pytest.mark.parametrize(
    "view, error",
    [
        ({"zoom": 0}, ValueError),
        ({"x": float("nan")}, TypeError),
        ({"z": 1}, ValueError),
        (2, TypeError),
        ({"positions": [(0, 0)]}, TypeError),
        ({"positions": {1: (0, 0, 0, 0)}}, TypeError),
        ({"positions": {1: (0, float("inf"))}}, TypeError),
        ({"positions": {"one": (0, 0)}}, TypeError),
        ({"frame": (0, 0, 700, 500)}, ValueError),
        ({"positions": {1: (0, 0)}, "frame": (0, 0, 0, 500)}, ValueError),
        ({"positions": {1: (0, 0)}, "frame": (0, 0, 700)}, TypeError),
    ],
)
def test_plot_view_is_checked(view, error):
    with pytest.raises(error):
        ec.karate_club().plot(backend="svg", view=view)


def test_the_viewer_starts_at_the_view_and_the_filters_given():
    g = _aged()
    filters = [
        {"attr": "age", "range": (25, 40)},
        {"attr": "faction", "of": "nodes", "values": [2]},
    ]
    p = g.plot(seed=1, backend="viewer", color_by="faction", view={"zoom": 30000}, filters=filters)
    options = _options(p._repr_html_())
    home = g.plot(seed=1, backend="viewer", color_by="faction").view
    assert options["state"]["view"] == {**home, "zoom": 1000.0} == p.view
    values = {"attr": "faction", "of": "nodes", "values": [2]}
    assert options["state"]["filters"] == [
        {"attr": "age", "of": None, "range": [25.0, 40.0]},
        values,
    ]
    assert p.filters == [{"attr": "age", "of": None, "range": (25.0, 40.0)}, values]
    # The legend's swatches, as filters of values name them
    assert options["keys"] == [
        {"attr": "faction", "of": "nodes", "value": 1, "source": "1"},
        {"attr": "faction", "of": "nodes", "value": 2, "source": "2"},
    ]
    # Without them, none
    plain = _options(g.plot(seed=1, backend="viewer")._repr_html_())
    assert plain["state"] == {"view": None, "filters": [], "placed": False}
    assert plain["keys"] == []


def _explore_link(html):
    return re.search(r'class="ec-explore" href="([^"]+)"', html).group(1)


def test_explore_writes_the_viewer_that_the_figures_button_opens(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    g = ec.karate_club()
    p = g.plot(seed=1, color_by="faction", explore=True)
    html = p._repr_html_()
    # The button links to the file, named after what it holds, beside the page
    link = _explore_link(html)
    (file,) = tmp_path.glob("ec-explore-*.html")
    assert link == file.name
    page = file.read_text(encoding="utf-8")
    assert file.name == f"ec-explore-{hashlib.sha1(page.encode()).hexdigest()[:12]}.html"
    assert html.count("<script>(function(){") == 1 and "Explore</a>" in html
    # A page of its own, with the runtime, and the viewer in the box that the button takes it
    # from, with an ID from what it draws
    assert page.startswith("<!doctype html>") and svg_renderer._runtime_js() in page
    assert '<div class="ec-explored">' in page and '<ec-graph id="ec-viewer-' in page
    assert 'content="light dark"' in page and 'class="ec-theme"' in page
    # The same plot writes the same file, leaving it as it is
    before = file.stat().st_mtime_ns
    again = ec.karate_club().plot(seed=1, color_by="faction", explore=True)
    assert _explore_link(again._repr_html_()) == link
    assert list(tmp_path.glob("ec-explore-*.html")) == [file]
    assert file.stat().st_mtime_ns == before
    # Without it, no button, and the call that the viewer copies leaves it out
    assert "ec-explore" not in g.plot(seed=1)._repr_html_()
    assert "explore" not in dict(_options(page)["call"]["args"])


def test_the_explored_viewer_starts_where_the_figure_has_the_nodes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    g = ec.karate_club()
    for backend in ["svg", "png"]:
        kept = {}
        scene = svg_renderer.build_scene(g, backend=backend, keep=kept, seed=1, color_by="faction")
        p = g.plot(seed=1, color_by="faction", backend=backend, explore=f"{backend}.html")
        page = (tmp_path / f"{backend}.html").read_text(encoding="utf-8")
        header, columns = _html_payload(page)
        ids = [int(i) for i in g.get_node_ids(limit=None)]
        assert columns["x"] == pytest.approx([kept["positions"][i][0] for i in ids], abs=1e-3)
        assert columns["y"] == pytest.approx([kept["positions"][i][1] for i in ids], abs=1e-3)
        # In the figure's frame, at its node size, and in its edges' tone
        assert header["viewbox"] == pytest.approx(list(scene.viewbox), abs=1e-3)
        assert header["constants"]["r"] == pytest.approx(kept["node_size"])
        assert _options(page)["state"]["placed"]
        assert _explore_link(p._repr_html_()) == f"{backend}.html"
    # The SVG's nodes are where the viewer has them
    drawn = _drawn(g.plot(seed=1, color_by="faction", backend="svg").svg)
    header, columns = _html_payload((tmp_path / "svg.html").read_text(encoding="utf-8"))
    for k, i in enumerate(int(i) for i in g.get_node_ids(limit=None)):
        assert (columns["x"][k], columns["y"][k]) == pytest.approx(drawn[i][:2], abs=0.06)


def test_explore_links_from_where_the_figure_is(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    g = ec.karate_club()
    p = g.plot(seed=1, explore="figs/a b.html")
    assert (tmp_path / "figs" / "a b.html").is_file()
    assert _explore_link(p._repr_html_()) == "figs/a%20b.html"
    # Saved elsewhere, the link is from there
    (tmp_path / "out").mkdir()
    p.save(tmp_path / "out" / "fig.html")
    saved = (tmp_path / "out" / "fig.html").read_text(encoding="utf-8")
    assert _explore_link(saved) == "../figs/a%20b.html"
    g.plot(seed=1, explore="figs/a b.html", output=str(tmp_path / "figs" / "fig.html"))
    saved = (tmp_path / "figs" / "fig.html").read_text(encoding="utf-8")
    assert _explore_link(saved) == "a%20b.html"
    # A dark figure's button, in its colors, opens a dark viewer
    dark = g.plot(seed=1, theme="dark", explore="dark.html")._repr_html_()
    assert f"color:{svg_renderer.DARK.label_color}" in dark
    assert 'content="dark"' in (tmp_path / "dark.html").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "options, error",
    [
        ({"explore": True, "backend": "viewer"}, ValueError),
        ({"explore": "figs/karate.png"}, ValueError),
        ({"explore": 1}, TypeError),
        ({"explore": ["a.html"]}, TypeError),
    ],
)
def test_explore_is_checked(options, error, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(error):
        ec.karate_club().plot(**options)
    assert not list(tmp_path.iterdir())


def test_explore_writes_nothing_for_an_empty_graph(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    html = ec.Graph().plot(explore=True)._repr_html_()
    assert "ec-explore" not in html and not list(tmp_path.iterdir())


def _shown(monkeypatch, tmp_path, plot, opens=True):
    """The page that `plot.show()` writes, which it asks the browser to open."""
    monkeypatch.setattr(svg_renderer.tempfile, "tempdir", str(tmp_path))
    urls = []
    monkeypatch.setattr(svg_renderer.webbrowser, "open", lambda url: urls.append(url) or opens)
    assert plot.show() is None
    (url,) = urls
    (file,) = tmp_path.glob("edgecase-*.html")
    assert url == file.as_uri()
    return file.read_text(encoding="utf-8")


def test_show_opens_a_page_of_the_plots_own(tmp_path, monkeypatch):
    g = ec.Graph.from_edges([("Café", "Zoë")])
    page = _shown(monkeypatch, tmp_path, g.plot(seed=1, label_by="label", backend="svg"))
    assert page.startswith("<!doctype html>") and '<meta charset="utf-8">' in page
    # The plot as it shows on screen: in the automatic theme, which follows the browser's
    assert 'content="light dark"' in page and 'class="ec-theme"' in page
    assert ">Café</text>" in page and 'class="ec-plot"' in page


def test_show_opens_the_viewer_with_its_runtime(tmp_path, monkeypatch):
    page = _shown(monkeypatch, tmp_path, ec.karate_club().plot(backend="viewer", theme="dark"))
    assert '<ec-graph id="ec-viewer-' in page and svg_renderer._runtime_js() in page
    assert 'content="dark"' in page


def test_show_links_the_explore_button_from_the_page(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tmp").mkdir()
    p = ec.karate_club().plot(seed=1, explore="figs/a b.html")
    assert _explore_link(_shown(monkeypatch, tmp_path / "tmp", p)) == "../figs/a%20b.html"


def test_show_without_a_browser_says_where_the_page_is(tmp_path, monkeypatch):
    with pytest.warns(UserWarning, match=f"the plot is at {re.escape(str(tmp_path))}"):
        _shown(monkeypatch, tmp_path, ec.karate_club().plot(seed=1), opens=False)


def test_the_payload_says_when_edges_have_their_own_opacities():
    g = ec.karate_club()
    g.set_edge_attrs("w", list(range(g.count_edges())))
    header, columns = _html_payload(
        g.plot(backend="viewer", seed=1, edge_opacity_by="w")._repr_html_()
    )
    # The opacity control scales them in proportion, rather than setting them all
    assert header["style"]["own_opacity"] is True
    assert min(columns["opacity"]) == pytest.approx(0.15)
    assert max(columns["opacity"]) == pytest.approx(1.0)
