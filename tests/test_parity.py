"""Parity tests: fixed scenes and views drawn by the viewer, by the PNG backend and as SVG, compared
pixel by pixel, so that the three keep to the visual model of `src/scene/VISUAL_MODEL.md`.

The viewer is drawn in headless Chromium on SwiftShader, the software GPU, so that it draws the
same anywhere; the SVG is rasterized by the same browser. Each pair of images must be within a
tolerance of each other: a mean difference (of 255, over the color channels) over the pixels
that either draws, and a share of all the pixels that differ by more than `OFF`. The labels the
viewer chooses must be those of the SVG.

The tests need playwright and its Chromium (`pip install edgecase[parity]`, then
`playwright install chromium`) and are skipped without them, unless `EDGECASE_PARITY_REQUIRED`
is set, as it is in CI. Each pair's numbers are written to `numbers.tsv` in
`EDGECASE_PARITY_OUT`, or in the tests' temporary directory, and on a failure the images and a
diff of each pair that failed (red where they differ) as well.
"""

import base64
import functools
import os
import re
from pathlib import Path

import edgecase as ec
import edgecase.svg_renderer as svg_renderer
import pytest
from edgecase.svg_renderer import STAND_MIN

# Without playwright or its Chromium, fail rather than skip
REQUIRED = bool(os.environ.get("EDGECASE_PARITY_REQUIRED"))
if REQUIRED:
    from playwright import sync_api
else:
    sync_api = pytest.importorskip("playwright.sync_api")

# The plot's size, and the pixels per unit: the PNG backend's `RASTER_SCALE`, and the browser's
# device pixel ratio
WIDTH, HEIGHT, SCALE = 700, 500, 2
FLAGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
# A pixel is off where it differs by more than this, of 255
OFF = 32
# The most mean difference and share of pixels off: for the viewer against the PNG, which draw
# by the model's coverage, against the SVG, which the browser antialiases its own way (on Linux,
# thin strokes most), and for scenes with labels, whose glyphs come from different font engines.
# A label moved by a pixel or two fails, as do the changes of
# `test_a_small_change_to_the_viewer_fails`
TOLERANCE = {"raster": (1.0, 1e-4), "svg": (4.0, 1e-4), "labels": (6.0, 0.004)}

# The viewer's page: without its toolbar and corner, so that only the canvases show
PAGE = """<!doctype html><meta charset="utf-8">
<style>
body { margin: 0; }
.ec-viewer { border-radius: 0 !important; }
.ec-viewer::after { display: none !important; }
.ec-viewer > :not(canvas) { visibility: hidden !important; }
</style>
"""

# Once the viewer has drawn, and its labels if it has them
DRAWN = """(labels) => {
  const v = document.querySelector("ec-graph")?.viewer;
  return !!v && !v.renderer.compiling && (!labels || v.labels.drawn.nodes.length > 0);
}"""
# The viewer's drawing watched for when it has every edge in, as past its budget of them a frame
# draws only some and the frames after add the rest (`ecWhole`, until it draws again)
WATCH = """() => {
  const r = document.querySelector("ec-graph").viewer.renderer, draw = r.draw, refine = r.refine;
  window.ecWhole = false;
  r.draw = (view, count) => { window.ecWhole = false; draw.call(r, view, count); };
  r.refine = (chunk) => { const more = refine.call(r, chunk); window.ecWhole ||= !more; return more; };
}"""
# Once the viewer draws stand-ins, for a graph past `STAND_MIN` nodes, with every edge in
STOOD = """() => {
  const scene = document.querySelector("ec-graph").viewer.opening.scene();
  return !!scene?.stand && window.ecWhole;
}"""
SETTLE = """async () => {
  for (let i = 0; i < 5; i++) await new Promise(requestAnimationFrame);
}"""
# The IDs of the nodes whose labels the viewer drew
DRAWN_LABELS = """() => {
  const v = document.querySelector("ec-graph").viewer;
  return v.labels.drawn.nodes.map((k) => String(v.data.node_id[k]));
}"""
# Two images compared: their sizes, the mean difference over the pixels either draws (that aren't
# the background of its corner), the share of pixels off, and a diff image, red where they differ
# over the first one faded
COMPARE = """async ([a, b, off]) => {
  const load = (src) => new Promise((ok, no) => {
    const img = new Image();
    img.onload = () => ok(img);
    img.onerror = no;
    img.src = src;
  });
  const [ia, ib] = await Promise.all([load(a), load(b)]);
  const sizes = [[ia.naturalWidth, ia.naturalHeight], [ib.naturalWidth, ib.naturalHeight]];
  const [w, h] = sizes[0];
  if (sizes[1][0] !== w || sizes[1][1] !== h) return { sizes };
  const pixels = (img) => {
    const ctx = new OffscreenCanvas(w, h).getContext("2d");
    ctx.drawImage(img, 0, 0);
    return ctx.getImageData(0, 0, w, h).data;
  };
  const pa = pixels(ia), pb = pixels(ib);
  const diff = new ImageData(w, h), out = diff.data;
  const drawn = (p, i) => Math.abs(p[i] - p[0]) + Math.abs(p[i + 1] - p[1]) + Math.abs(p[i + 2] - p[2]) > 6;
  let sum = 0, ink = 0, offs = 0;
  for (let i = 0; i < pa.length; i += 4) {
    const d = (Math.abs(pa[i] - pb[i]) + Math.abs(pa[i + 1] - pb[i + 1]) + Math.abs(pa[i + 2] - pb[i + 2])) / 3;
    if (drawn(pa, i) || drawn(pb, i)) {
      sum += d;
      ink++;
    }
    if (d > off) offs++;
    const grey = 255 - (255 - (pa[i] + pa[i + 1] + pa[i + 2]) / 3) * 0.25, t = Math.min(d / off, 1);
    out[i] = grey + (255 - grey) * t;
    out[i + 1] = out[i + 2] = grey * (1 - t);
    out[i + 3] = 255;
  }
  const canvas = new OffscreenCanvas(w, h);
  canvas.getContext("2d").putImageData(diff, 0, 0);
  const blob = await canvas.convertToBlob({ type: "image/png" });
  const url = await new Promise((ok) => {
    const reader = new FileReader();
    reader.onload = () => ok(reader.result);
    reader.readAsDataURL(blob);
  });
  return { sizes, mean: sum / Math.max(ink, 1), share: offs / (w * h), diff: url };
}"""


def _looped():
    """A directed graph with reciprocal edges, a fan and self-loops."""
    edges = [(i, (i * 7 + 3) % 30) for i in range(30)] + [(i, i + 1) for i in range(29)]
    return ec.Graph.from_edges(edges + [(3, 3), (8, 8), (8, 8)], directed=True)


def _stored():
    """The karate club with its factions' colors stored on the nodes, one of them translucent."""
    graph = ec.karate_club().colorize_node_attrs("faction", palette=["#e15759", "#59a14f"])
    graph.set_node_attrs("color", {1: "rgb(78 121 167 / 60%)", 34: "rgb(78 121 167 / 60%)"})
    return graph


def _country(n=100_000, cols=6, rows=4):
    """A generated country of `n` people: regions on a grid of `cols` by `rows`, each of 8 to 16
    towns of lognormal sizes, each town a dense random blob, with fewer edges between the towns
    of a region and fewer still between neighboring regions. Each person has a `town` and a place
    in 3D (`pos`), about their town's, which is about their region's."""
    import numpy as np
    import scipy.sparse as sp

    rng = np.random.default_rng(1)
    regions = cols * rows
    rsize = rng.lognormal(0, 0.35, regions)
    rsize = np.maximum(1, np.round(rsize / rsize.sum() * n)).astype(int)
    rsize[-1] += n - rsize.sum()
    town_of, region_of, towns = [], [], 0
    for r, size in enumerate(rsize):
        k = int(rng.integers(8, 17))
        w = rng.lognormal(0, 0.8, k)
        least = min(30, size // (2 * k))
        for t in rng.multinomial(size - k * least, w / w.sum()) + least:
            town_of.append(np.full(t, towns))
            region_of.append(np.full(t, r))
            towns += 1
    town_of, region_of = np.concatenate(town_of), np.concatenate(region_of)
    tsize = np.bincount(town_of)
    starts = np.r_[0, np.cumsum(tsize)]
    rstarts = np.r_[0, np.cumsum(rsize)]

    def pairs(lo, hi, m, lo2=None, hi2=None):
        lo2, hi2 = (lo, hi) if lo2 is None else (lo2, hi2)
        return np.c_[rng.integers(lo, hi, m), rng.integers(lo2, hi2, m)]

    parts = []
    for t in range(towns):
        a, b = starts[t], starts[t + 1]
        parts.append(pairs(a, b, 3 * (b - a)))
        who = np.arange(a, b)
        parts.append(np.c_[who, (who - a + rng.integers(1, b - a, b - a)) % (b - a) + a])
    for r in range(regions):
        a, b = rstarts[r], rstarts[r + 1]
        parts.append(pairs(a, b, int(0.5 * (b - a))))
    for r in range(regions):
        c, w = r % cols, r // cols
        for o in ([r + 1] if c + 1 < cols else []) + ([r + cols] if w + 1 < rows else []):
            m = int(0.03 * (rsize[r] + rsize[o]) / 2)
            parts.append(pairs(rstarts[r], rstarts[r + 1], m, rstarts[o], rstarts[o + 1]))
    e = np.concatenate(parts)
    e = e[e[:, 0] != e[:, 1]]
    e = np.unique(np.sort(e, axis=1), axis=0)
    both = (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])
    m = sp.coo_array((np.ones(2 * len(e)), both), shape=(n, n)).tocsr()
    graph = ec.from_scipy_sparse_array(m, weighted=False)

    # The regions on their grid, the towns about their region's middle, and the people about
    # their town's, by its size
    grid = np.c_[np.arange(regions) % cols, np.arange(regions) // cols, np.zeros(regions)]
    region_at = (grid - grid.mean(axis=0)) * 100
    town_region = region_of[starts[:-1]]
    town_at = region_at[town_region] + rng.normal(0, 25, (towns, 3))
    spread = 0.7 * np.cbrt(tsize)[town_of]
    at = town_at[town_of] + rng.normal(0, 1, (n, 3)) * spread[:, None]

    df = graph.get_node_df()
    row = np.array([int(v) for v in df["label"].to_list()])
    ids = df["id"].to_list()
    graph.set_node_attrs("town", dict(zip(ids, [f"T{v:03d}" for v in town_of[row]])))
    graph.set_node_attrs("pos", dict(zip(ids, at[row].round(3).tolist())))
    return graph


GRAPHS = {
    "karate": ec.karate_club,
    "stored": _stored,
    "les_miserables": ec.les_miserables,
    "looped": _looped,
    "jazz": ec.jazz,
    "country": _country,
}

# By name: the graph, the plot's arguments, and whether there is an SVG of it to compare
KARATE = {"color_by": "faction"}
CASES = {
    "plain": ("karate", {**KARATE, "show_labels": False}, True),
    "shaded": ("karate", {**KARATE, "show_labels": False, "shade": True}, True),
    "curved": ("karate", {**KARATE, "show_labels": False, "curved_edges": True}, True),
    "dark": ("karate", {**KARATE, "show_labels": False, "theme": "dark"}, True),
    "stored": ("stored", {"color_by": "color", "show_labels": False, "theme": "dark"}, True),
    "thin": (
        "karate",
        {"show_labels": False, "node_size": 1.5, "edge_width": 0.3, "view": {"zoom": 1}},
        True,
    ),
    "directed": ("looped", {"show_labels": False}, True),
    "directed_curved": ("looped", {"show_labels": False, "curved_edges": True}, True),
    # The arrowheads grow, as far as their nodes allow, at an opacity over the viewer's `HEAD_GAIN`
    # so that they don't come forward
    "directed_zoom": (
        "looped",
        {"show_labels": False, "node_size": 4, "edge_opacity": 0.9, "view": {"zoom": 6}},
        True,
    ),
    "log": ("jazz", {"show_labels": False, "edge_tone": "log"}, False),
    "labels": ("karate", KARATE, True),
    "labels_zoom": ("karate", {**KARATE, "view": {"zoom": 2}}, True),
    "highlight": ("karate", {**KARATE, "highlight": [1, 2, 3, 34]}, True),
    "filters": ("karate", {**KARATE, "filters": [{"attr": "degree", "range": (2, 10)}]}, True),
    "many_labels": ("les_miserables", {}, True),
    "many_labels_zoom": ("les_miserables", {"view": {"zoom": 2.5}}, True),
    "many_labels_filtered": (
        "les_miserables",
        {"filters": [{"attr": "degree", "range": (3, 40)}]},
        True,
    ),
    # A summary with two of its blocks open, in the same levels, from the same tree and places
    "levels": (
        "les_miserables",
        {
            "reduce": {"to": "communities", "open": True},
            "show_labels": False,
            "view": {"open": ["Valjean", "Gavroche"]},
        },
        True,
    ),
    # In 3D: from the home turn and another, without the shading, with arrowheads and loops at
    # depth, and with labels, nearer first and faded with their nodes
    "3d": ("karate", {**KARATE, "show_labels": False, "dim": 3}, True),
    "3d_turned": (
        "karate",
        {**KARATE, "show_labels": False, "dim": 3, "view": {"yaw": 120, "pitch": -35, "zoom": 1.6}},
        True,
    ),
    "3d_flat": ("karate", {**KARATE, "show_labels": False, "dim": 3, "shade": False}, True),
    "3d_directed": ("looped", {"show_labels": False, "dim": 3}, True),
    "3d_labels": ("karate", {**KARATE, "dim": 3}, True),
    # The viewer measures its labels in the browser's font, and the static backends take a
    # character's width as `labels::CHAR_W`: this layout chooses the same labels from fonts 20%
    # narrower to 20% wider (with seed 1, a label beside a nearer node is in by less than a pixel
    # in Linux's fonts, and out in macOS's)
    "3d_many_labels": ("les_miserables", {"dim": 3, "seed": 4}, True),
    # Turned on a graph of 100,000 nodes, the groups far off each drawn as one stand-in, from the
    # camera as each backend has it; not as SVG, which can't tone its edges by the log of their
    # density as the others do, and here they are dense enough to show it
    "3d_stand_ins": (
        "country",
        {
            "layout": "pos",
            "color_by": "town",
            "show_labels": False,
            "dim": 3,
            "view": {"yaw": 120, "pitch": -35, "zoom": 1.6},
        },
        False,
    ),
}
# The cases whose PNG is compared in full color, not indexed as the backend has it, for in 256
# colors their stand-ins, translucent and stacked, band by more than the drawings differ
UNINDEXED = {"3d_stand_ins"}


def _url(png):
    return "data:image/png;base64," + base64.b64encode(png).decode()


@pytest.fixture(scope="module")
def page():
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch(args=FLAGS)
        except sync_api.Error as e:
            if REQUIRED:
                raise
            pytest.skip(f"Chromium won't start (run `playwright install chromium`): {e}")
        page = browser.new_page(
            viewport={"width": WIDTH + 60, "height": HEIGHT + 60}, device_scale_factor=SCALE
        )
        webgl = page.evaluate("() => !!document.createElement('canvas').getContext('webgl2')")
        assert webgl, "Chromium has no WebGL 2 on SwiftShader"
        yield page
        browser.close()


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    """Where the images of a failure go, and `numbers.tsv`, each comparison's numbers, which CI
    keeps, so that the tolerances can be set from each platform's"""
    where = os.environ.get("EDGECASE_PARITY_OUT")
    if where:
        folder = Path(where)
        folder.mkdir(parents=True, exist_ok=True)
    else:
        folder = tmp_path_factory.mktemp("parity")
    (folder / "numbers.tsv").write_text("case\ta\tb\tmean\tshare\n", encoding="utf-8")
    return folder


def draw(page, graph, kw, folder, svg=True):
    """The plot of `graph` with `kw` drawn by the viewer, by the PNG backend and (with `svg`) as
    SVG, as PNG images by name, and the IDs of the nodes whose labels the viewer drew."""
    kw = {"seed": 1, "theme": "light", "edge_routing": "straight", "legend": False, **kw}
    graph.plot(backend="viewer", **kw).save(str(folder / "viewer.html"))
    html = folder / "page.html"
    html.write_text(PAGE + (folder / "viewer.html").read_text(encoding="utf-8"), encoding="utf-8")
    page.goto(html.as_uri())
    labels = kw.get("show_labels", True)
    page.wait_for_function(DRAWN, arg=labels, timeout=30_000)
    # A summary's blocks open over some frames, more of them where the machine is busy
    if kw.get("view", {}).get("open"):
        page.wait_for_function(OPENED, timeout=30_000)
    # The stand-ins' scene is made a slice a frame, and a frame of 100,000 nodes on the software
    # GPU is slow: about a minute on CI
    if graph.count_nodes() > STAND_MIN:
        page.evaluate(WATCH)
        page.wait_for_function(STOOD, timeout=180_000)
    page.evaluate(SETTLE)
    images = {"viewer": page.locator("ec-graph").screenshot()}
    drawn = page.evaluate(DRAWN_LABELS)
    graph.plot(backend="png", **kw).save(str(folder / "plot.png"))
    images["png"] = (folder / "plot.png").read_bytes()
    if svg:
        graph.plot(backend="svg", **kw).save(str(folder / "plot.svg"))
        page.goto((folder / "plot.svg").as_uri())
        images["svg"] = page.locator("svg").first.screenshot()
    return images, drawn


def compare(page, a, b):
    """The two PNG images compared, as `COMPARE` gives it."""
    page.goto("about:blank")
    return page.evaluate(COMPARE, [_url(a), _url(b), OFF])


def tolerance(a, b, labels):
    """The most mean difference and share of pixels off between the images `a` and `b`."""
    return TOLERANCE["labels" if labels else "svg" if "svg" in (a, b) else "raster"]


def failures(page, images, labels, numbers=None):
    """The pairs of `images` that differ by more than their tolerance, as `(a, b, comparison)`,
    with each pair's numbers added to the file `numbers` as `(file, case)`."""
    names, failed = list(images), []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            r = compare(page, images[a], images[b])
            assert r["sizes"] == [[WIDTH * SCALE, HEIGHT * SCALE]] * 2, f"{a}, {b}: {r['sizes']}"
            if numbers:
                with numbers[0].open("a", encoding="utf-8") as f:
                    f.write(f"{numbers[1]}\t{a}\t{b}\t{r['mean']:.4f}\t{r['share']:.6f}\n")
            most_mean, most_share = tolerance(a, b, labels)
            if r["mean"] > most_mean or r["share"] > most_share:
                failed.append((a, b, r))
    return failed


@pytest.mark.parametrize("name", list(CASES))
def test_the_viewer_the_png_and_the_svg_draw_alike(name, page, out, tmp_path, monkeypatch):
    graph_name, kw, svg = CASES[name]
    if name in UNINDEXED:
        unindexed = functools.partial(svg_renderer.plot_png, palette=False)
        monkeypatch.setattr(svg_renderer, "plot_png", unindexed)
    labels = kw.get("show_labels", True)
    images, drawn = draw(page, GRAPHS[graph_name](), kw, tmp_path, svg)
    failed = failures(page, images, labels, (out / "numbers.tsv", name))
    if failed:
        for which, png in images.items():
            (out / f"{name}-{which}.png").write_bytes(png)
        for a, b, r in failed:
            diff = base64.b64decode(r["diff"].partition(",")[2])
            (out / f"{name}-{a}-{b}-diff.png").write_bytes(diff)
    assert not failed, f"{name} (images in {out}): " + "; ".join(
        f"{a} and {b}, mean {r['mean']:.3f} and share {r['share']:.5f}" for a, b, r in failed
    )
    if labels and svg:
        texts = re.findall(r"<text[^>]*>([^<]*)</text>", (tmp_path / "plot.svg").read_text())
        assert texts, name
        assert sorted(drawn) == sorted(texts), f"{name}: the viewer's labels aren't the SVG's"


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        # The shading's highlight reaches 1.6 of the radius, for 1.5
        ("shaded", "/ (1.5 * v_r), 1.0)", "/ (1.6 * v_r), 1.0)"),
        # Arrowheads 9 long, for 8
        ("directed", "float head_len = 8.0 * grow", "float head_len = 9.0 * grow"),
        # Zoomed in, arrowheads up to a fifth of their node across, for a quarter
        ("directed_zoom", "rb / (4.0 * base)", "rb / (5.0 * base)"),
        # Node labels 2 pixels lower
        ("labels", ".grow+2;", ".grow+4;"),
        # In 3D, what is behind the target fades up to 55% toward the background, for 65%
        ("3d", "float faded(float w) { return 0.65 *", "float faded(float w) { return 0.55 *"),
    ],
)
def test_a_small_change_to_the_viewer_fails(name, old, new, page, tmp_path):
    graph_name, kw, _ = CASES[name]
    labels = kw.get("show_labels", True)
    images, _ = draw(page, GRAPHS[graph_name](), kw, tmp_path, svg=False)
    assert not failures(page, images, labels)
    html = tmp_path / "page.html"
    text = html.read_text(encoding="utf-8")
    assert text.count(old) == 1
    html.write_text(text.replace(old, new), encoding="utf-8")
    page.goto(html.as_uri())
    page.wait_for_function(DRAWN, arg=labels, timeout=30_000)
    page.evaluate(SETTLE)
    images["viewer"] = page.locator("ec-graph").screenshot()
    assert failures(page, images, labels)


# The viewer's controls, and its "Copy as code"
CONTROLS = "() => document.querySelector('ec-graph').viewer.controls.values()"
CODE = "() => document.querySelector('ec-graph').viewer.controls.code()"
SET = "([name, value]) => document.querySelector('ec-graph').viewer.controls.set(name, value)"


def test_the_layout_tab_starts_with_the_forces_and_writes_them(page, tmp_path):
    # Not a drawing, but the viewer's in the browser: its Layout tab starts with the forces of
    # plot(forces=), and "Copy as code" writes those that differ from plot()'s as forces=
    graph = ec.karate_club()
    kw = {"seed": 1, "color_by": "faction", "show_labels": False}
    forces = {"gravity": 0.1, "cluster_by": "faction"}
    for given, start in [({}, {"gravity": 0.05, "cluster_by": ""}), (forces, forces)]:
        graph.plot(backend="viewer", forces=given or None, **kw).save(str(tmp_path / "v.html"))
        page.goto((tmp_path / "v.html").as_uri())
        page.wait_for_function(DRAWN, arg=False, timeout=30_000)
        values = page.evaluate(CONTROLS)
        assert {k: values[k] for k in start} == start
        assert values["repulsion"] == 1 and values["link_distance"] == 10
        code = page.evaluate(CODE)
        assert ('forces={"gravity": 0.1, "cluster_by": "faction"}' in code) == bool(given)
    # Changed, in the order of the forces, and none once they are plot()'s again
    page.evaluate(SET, ["link_distance", 20])
    page.evaluate(SET, ["cluster_by", ""])
    assert 'forces={"gravity": 0.1, "link_distance": 20.0}' in page.evaluate(CODE)
    page.evaluate(SET, ["gravity", 0.05])
    page.evaluate(SET, ["link_distance", 10])
    assert "forces=" not in page.evaluate(CODE)
    # With the pieces together, which has no control, from its gravity, which is then left out
    graph.plot(backend="viewer", forces={"pieces": "together"}, **kw).save(str(tmp_path / "v.html"))
    page.goto((tmp_path / "v.html").as_uri())
    page.wait_for_function(DRAWN, arg=False, timeout=30_000)
    assert page.evaluate(CONTROLS)["gravity"] == 0.25
    assert 'forces={"pieces": "together"}' in page.evaluate(CODE)
    page.evaluate(SET, ["gravity", 0.05])
    assert 'forces={"gravity": 0.05, "pieces": "together"}' in page.evaluate(CODE)


LAYOUT = "() => document.querySelector('ec-graph').viewer.layout.state()"
SETTLED = "() => document.querySelector('ec-graph').viewer.layout.state().status === 'settled'"
CAPTURE = "() => document.querySelector('ec-graph').viewer.controls.code(true)"
DEPTHS = "() => Array.from(document.querySelector('ec-graph').viewer.data.z ?? [])"


class _Called:
    """A graph that gives the arguments that its plot() is called with"""

    def plot(self, **kw):
        return kw


def _run(code, graph):
    """The arguments of the copied `code`, and its plot drawn as SVG"""
    args = eval(code, {"g": _Called()})
    graph.plot(**args | {"backend": "svg"})
    return args


def test_the_layout_tab_switches_between_2d_and_3d(page, tmp_path):
    # Not a drawing either: the Layout tab's switch runs the simulation in the dimensions switched
    # to, from where the nodes are, and "Copy as code" writes dim=, which runs, as does the code
    # of "Capture view" with the nodes in those dimensions
    graph = ec.karate_club()
    kw = {"seed": 1, "color_by": "faction", "show_labels": False}
    graph.plot(backend="viewer", **kw).save(str(tmp_path / "v.html"))
    page.goto((tmp_path / "v.html").as_uri())
    page.wait_for_function(DRAWN, arg=False, timeout=30_000)
    assert page.evaluate(CONTROLS)["dim"] == "2" and page.evaluate(DEPTHS) == []
    page.evaluate(SET, ["dim", "3"])
    assert page.evaluate(LAYOUT)["dim"] == 3 and page.evaluate(LAYOUT)["status"] == "running"
    page.wait_for_function(SETTLED, timeout=30_000)
    # Off the plane they started on, by about 200 for 560 across
    depths = page.evaluate(DEPTHS)
    assert len(depths) == 34 and max(depths) - min(depths) > 50
    args = _run(page.evaluate(CODE), graph)
    assert args["dim"] == 3 and "view" not in args
    args = _run(page.evaluate(CAPTURE), graph)
    assert args["dim"] == 3 and {"yaw", "pitch"} <= set(args["view"])
    assert {len(p) for p in args["view"]["positions"].values()} == {3}
    # Back in 2D, as they were seen, and paused there; then restored
    page.evaluate(SET, ["dim", "2"])
    assert page.evaluate(LAYOUT)["dim"] == 2 and page.evaluate(DEPTHS) == []
    assert "dim" not in _run(page.evaluate(CODE), graph)
    args = _run(page.evaluate(CAPTURE), graph)
    assert {len(p) for p in args["view"]["positions"].values()} == {2}
    # A plot in 3D, switched to 2D, writes dim=2, and restored is in 3D again, with its own dim=3
    graph.plot(backend="viewer", dim=3, **kw).save(str(tmp_path / "v.html"))
    page.goto((tmp_path / "v.html").as_uri())
    page.wait_for_function(DRAWN, arg=False, timeout=30_000)
    page.evaluate(SET, ["dim", "2"])
    assert _run(page.evaluate(CODE), graph)["dim"] == 2
    page.evaluate("() => document.querySelector('ec-graph').viewer.layout.restore()")
    assert page.evaluate(LAYOUT)["dim"] == 3 and len(page.evaluate(DEPTHS)) == 34
    assert page.evaluate(CONTROLS)["dim"] == "3" and _run(page.evaluate(CODE), graph)["dim"] == 3
    # Into 3D, the code leaves out what dim=3 can't take
    kw = {"layout": "circular", "node_overlap": "remove", "edge_routing": "around"}
    graph.plot(backend="viewer", **kw).save(str(tmp_path / "v.html"))
    page.goto((tmp_path / "v.html").as_uri())
    page.wait_for_function(DRAWN, arg=False, timeout=30_000)
    assert set(kw) <= set(_run(page.evaluate(CODE), graph))
    page.evaluate(SET, ["dim", "3"])
    args = _run(page.evaluate(CODE), graph)
    assert args["dim"] == 3 and not set(kw) & set(args)


TURNED_OFF = "() => document.querySelector('ec-graph').viewer.legend.off()"
FILTERS = "() => document.querySelector('ec-graph').viewer.state.get('filters')"


def test_the_legends_line_of_more_shows_and_hides_the_rest(page, tmp_path):
    # Not a drawing either: with more groups than colors, the legend's line of how many more is a
    # swatch for the groups that it doesn't list, which the filters of values name
    graph = ec.karate_club()
    ids = sorted(graph.get_node_ids())
    kinds = ["z"] * 10 + ["m"] * 6 + ["a"] * 3 + [f"s{k:02}" for k in range(14)]
    graph.set_node_attrs("kind", dict(zip(ids, kinds)))
    kw = {"seed": 1, "color_by": "kind", "show_labels": False}
    graph.plot(backend="viewer", **kw).save(str(tmp_path / "v.html"))
    page.goto((tmp_path / "v.html").as_uri())
    page.wait_for_function(DRAWN, arg=False, timeout=30_000)
    listed = ["z", "m", "a"] + [f"s{k:02}" for k in range(7)]
    rest = [f"s{k:02}" for k in range(7, 14)]
    page.click(".ec-key[data-rest]")
    assert sorted(page.evaluate(TURNED_OFF)) == list(range(12, 19))
    assert page.evaluate(FILTERS) == [{"attr": "kind", "of": "nodes", "values": listed + [None]}]
    page.click(".ec-key[data-rest]")
    assert page.evaluate(TURNED_OFF) == []
    # A group listed turned off, with the rest on
    page.click('.ec-key[aria-label="m"]')
    values = [v for v in listed if v != "m"] + [None] + rest
    assert page.evaluate(FILTERS) == [{"attr": "kind", "of": "nodes", "values": values}]
    # The rest alone, with Alt, which the code writes as their values
    page.click(".ec-key[data-rest]", modifiers=["Alt"])
    assert sorted(page.evaluate(TURNED_OFF)) == list(range(1, 12))
    args = _run(page.evaluate(CODE), graph)
    assert args["filters"] == [{"attr": "kind", "of": "nodes", "values": rest}]


# Once a summary's blocks that open are open all the way, with none of their chunks on its way;
# and what is open, the scene's nodes and each open block's tooltips
OPENED = """() => {
  const v = document.querySelector("ec-graph")?.viewer;
  if (!v || v.renderer.compiling || !v.opening.opened.size) return false;
  const levels = v.levels, all = [...Array(levels.blocks).keys()];
  return [...v.opening.opened.values()].every((q) => q >= 1) && !all.some((b) => levels.loading(b));
}"""
OPEN_STATE = """async () => {
  const v = document.querySelector("ec-graph").viewer;
  const opened = [...v.opening.opened.keys()].sort((a, b) => a - b);
  const tips = await Promise.all(opened.map((b) => v.levels.tips(b)));
  return { opened, nodes: v.opening.scene().header.nodes, tips, ready: v.levels.members().ready };
}"""


def test_a_saved_page_opens_its_blocks_from_the_files_beside_it(page, tmp_path, monkeypatch):
    # Not a drawing either: past what the page holds, the levels are in files beside it, which
    # the viewer opens the blocks from, from the file system, drawing them as the page that
    # holds them all does
    from edgecase import svg_renderer

    from tests.test_reduction import _regions

    graph = _regions()
    reduce = {"to": "communities", "open": True, "by": ["region", "group"]}
    kw = {"reduce": reduce, "seed": 1, "theme": "light", "color_by": "group"}
    kw["view"] = {"open": ["r0", ["r1", "5"]]}
    plot = graph.plot(backend="viewer", **kw)
    page_bytes = svg_renderer.NOTEBOOK_BYTES_MAX - plot._levels._budget
    plot.save(str(tmp_path / "all.html"))
    monkeypatch.setattr(svg_renderer, "NOTEBOOK_BYTES_MAX", page_bytes)
    hosted = graph.plot(backend="viewer", **kw)
    assert hosted._levels.hosted
    hosted.save(str(tmp_path / "a plot.html"))
    asked = []
    page.on("request", lambda r: asked.append(r.url) if "_files/" in r.url else None)
    seen = {}
    for name in ("all.html", "a plot.html"):
        page.goto((tmp_path / name).as_uri())
        page.wait_for_function(OPENED, timeout=30_000)
        page.evaluate(SETTLE)
        page.wait_for_function(OPENED, timeout=30_000)
        seen[name] = (page.evaluate(OPEN_STATE), page.locator("ec-graph").screenshot())
    state, image = seen["a plot.html"]
    assert state == seen["all.html"][0] and len(state["opened"]) == 3 and state["ready"]
    assert all(state["tips"])
    assert image == seen["all.html"][1]
    # The blocks opened, and the members' table, each asked for once, as this page's
    v = re.search(r'"v":"([0-9a-f]{12})"', (tmp_path / "a plot.html").read_text()).group(1)
    files = sorted(url.rsplit("/", 1)[1] for url in asked)
    want = sorted([f"level-{b}.js?v={v}" for b in state["opened"]] + [f"members.js?v={v}"])
    assert files == want
