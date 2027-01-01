#!/usr/bin/env python3
"""Draw the README figures into `assets/readme/`, each as a light and a dark SVG.

The hero is four graphs that draw themselves as the code under them types in, animated with
CSS alone (see `hero()`). The other network pictures come straight from `Graph.plot()`, with
seeds picked so that each layout fills its canvas, and the timeline from
`g.time.plot_timeline()`. The robustness and benchmark charts are drawn here in the colors of
the doc diagrams (`scripts/doc_graphics/core.py`); the benchmark chart reads the timings that
`scripts/benchmarks/report.py` writes to `assets/readme/benchmarks.json`.

Usage:
    python scripts/readme_graphics.py
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from html import escape
from pathlib import Path

import edgecase as ec
import polars as pl

OUT = Path(__file__).resolve().parent.parent / "assets" / "readme"

FONT_SANS = "ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif"
FONT_MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

# The doc diagram colors, on the backgrounds that `plot()` uses
THEMES = {
    "light": dict(ink="#1f2328", bg="#fafafa", accent="#c2410c", g2="#0e7490", g3="#7c3aed"),
    "dark": dict(ink="#e6edf3", bg="#0d1117", accent="#f97316", g2="#22d3ee", g3="#a78bfa"),
}


def mix(c1: str, c2: str, t: float) -> str:
    """Blend hex c1 toward c2 by t (0 = c1, 1 = c2)."""
    a = [int(c1[i : i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def write(name: str, theme: str, svg: str) -> None:
    path = OUT / f"{name}.{theme}.svg"
    path.write_text(svg)
    print(f"wrote {path.relative_to(OUT.parent.parent)}")


# --- network pictures ------------------------------------------------------


def fit_to_viewbox(svg: str, width: int) -> str:
    """Size the SVG to its cropped viewBox so no empty band is left around the drawing."""
    _, _, vw, vh = (float(v) for v in re.search(r'viewBox="([^"]+)"', svg).group(1).split())
    height = round(width * vh / vw)
    return re.sub(r'width="\d+" height="\d+"', f'width="{width}" height="{height}"', svg, count=1)


def plot_pair(name: str, graph: ec.Graph, width: int, height: int, **kwargs) -> None:
    for theme in THEMES:
        svg = graph.plot(width=width, height=height, theme=theme, **kwargs).svg
        write(name, theme, fit_to_viewbox(svg, width))


def network_pictures() -> None:
    # The tour: the karate club's communities, nodes sized by PageRank
    karate = ec.karate_club().cmty_louvain().pagerank()
    plot_pair(
        "karate",
        karate,
        800,
        480,
        color_by="cmty_louvain",
        size_by="pagerank",
        label_by="label",
        seed=9,
    )

    # Brokers: the Florentine families sized by betweenness
    florentine = ec.florentine_families().betweenness_centrality()
    plot_pair(
        "florentine",
        florentine,
        640,
        400,
        size_by="betweenness_centrality",
        label_by="label",
        seed=2,
    )

    # Payment rings found with a Cypher pattern
    payments = payments_graph()
    (
        payments.select_match(
            "MATCH (a)-[x]->(b)-[y]->(c)-[z]->(a) "
            "WHERE x.weight >= 1000 AND y.weight >= 1000 AND z.weight >= 1000"
        )
        .set_node_attrs_ws(flag="ring")
        .invert_node_selection()
        .set_node_attrs_ws(flag="ok")
        .clear_selection()
    )
    plot_pair(
        "payments", payments, 600, 360, color_by="flag", label_by="label", palette="Set1", seed=38
    )


def timeline_picture() -> None:
    # News through time: the journey from Ada to Dee over the messages' timeline
    messages = pl.DataFrame(
        {
            "sender": ["Cal", "Ada", "Ben", "Cal", "Dee", "Eve", "Fin", "Eve"],
            "recipient": ["Dee", "Ben", "Cal", "Eve", "Eve", "Fin", "Ada", "Dee"],
            "sent": [dt.date(2024, 3, d) for d in (1, 2, 4, 6, 7, 9, 11, 12)],
        }
    )
    chat = ec.Graph.from_events(messages, source="sender", target="recipient", time="sent")
    journey = chat.time.path("Ada", "Dee")
    for theme in THEMES:
        write("timeline", theme, chat.time.plot_timeline(highlight=journey, theme=theme).svg)


def payments_graph() -> ec.Graph:
    return ec.Graph.from_edges(
        [
            ("Dee", "Eve", 80),
            ("Eve", "Dee", 25),
            ("Ana", "Dee", 120),
            ("Dee", "Ben", 60),
            ("Ben", "Eve", 300),
            ("Gus", "Dee", 45),
            ("Eve", "Finn", 2_000),
            ("Ana", "Ben", 9_500),
            ("Ben", "Cruz", 9_400),
            ("Cruz", "Ana", 9_300),
            ("Finn", "Gus", 4_950),
            ("Gus", "Hal", 4_900),
            ("Hal", "Finn", 4_850),
        ],
        directed=True,
    )


# --- robustness chart ------------------------------------------------------


def robustness_chart() -> None:
    grid = ec.power_grid()
    upto = 0.30
    steps = math.ceil(upto * grid.count_nodes())
    series = [
        ("Random failure", "g2", "random"),
        ("Attack by degree", "accent", "degree"),
        ("Attack by betweenness", "g3", "betweenness"),
    ]
    curves = {
        strategy: grid.network_robustness(strategy=strategy, steps=steps, seed=1, return_dict=True)
        for _, _, strategy in series
    }

    width, height = 760, 320
    left, right, top, bottom = 64, 728, 24, 264

    def px(f: float) -> float:
        return left + f / upto * (right - left)

    def py(f: float) -> float:
        return bottom - f * (bottom - top)

    for theme, c in THEMES.items():
        grid_line = mix(c["ink"], c["bg"], 0.86)
        muted = mix(c["ink"], c["bg"], 0.35)
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="{FONT_SANS}">',
            f'<rect width="{width}" height="{height}" fill="{c["bg"]}"/>',
        ]
        for i in range(0, 7):
            x = px(i * 0.05)
            parts.append(
                f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{bottom}" stroke="{grid_line}"/>'
            )
            parts.append(
                f'<text x="{x:.1f}" y="{bottom + 18}" font-size="11" fill="{muted}" '
                f'text-anchor="middle">{i * 5}%</text>'
            )
        for i in range(0, 5):
            y = py(i * 0.25)
            parts.append(
                f'<line x1="{left}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" stroke="{grid_line}"/>'
            )
            parts.append(
                f'<text x="{left - 8}" y="{y + 4:.1f}" font-size="11" fill="{muted}" '
                f'text-anchor="end">{i * 25}%</text>'
            )
        parts.append(
            f'<text x="{(left + right) / 2}" y="{height - 10}" font-size="12" fill="{c["ink"]}" '
            f'text-anchor="middle">Share of substations removed</text>'
        )
        parts.append(
            f'<text transform="translate(16 {(top + bottom) / 2}) rotate(-90)" font-size="12" '
            f'fill="{c["ink"]}" text-anchor="middle">Share still in the largest component</text>'
        )

        # The 5% mark, where the targeted attacks have already halved the grid
        x5 = px(0.05)
        parts.append(
            f'<line x1="{x5:.1f}" y1="{top}" x2="{x5:.1f}" y2="{bottom}" stroke="{muted}" '
            f'stroke-dasharray="3 3"/>'
        )

        for name, color, strategy in series:
            points = " ".join(
                f"{px(f):.1f},{py(s):.1f}" for f, s in [(0.0, 1.0), *curves[strategy]]
            )
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{c[color]}" stroke-width="2.25" '
                f'stroke-linejoin="round"/>'
            )

        def at(strategy: str, f: float) -> float:
            return min(curves[strategy], key=lambda p: abs(p[0] - f))[1]

        # The two targeted attacks meet at 5%, so one label serves both
        for strategy, color in (("random", "g2"), ("degree", "accent")):
            s = at(strategy, 0.05)
            parts.append(f'<circle cx="{x5:.1f}" cy="{py(s):.1f}" r="4" fill="{c[color]}"/>')
            parts.append(
                f'<text x="{x5 + 8:.1f}" y="{py(s) - 8:.1f}" font-size="12" font-weight="600" '
                f'fill="{c[color]}">{s:.0%}</text>'
            )

        # Legend in the empty upper right
        lx, ly = px(0.19), top + 26
        for k, (name, color, _) in enumerate(series):
            y = ly + k * 22
            parts.append(
                f'<line x1="{lx:.1f}" y1="{y}" x2="{lx + 24:.1f}" y2="{y}" stroke="{c[color]}" '
                f'stroke-width="2.25"/>'
            )
            parts.append(
                f'<text x="{lx + 32:.1f}" y="{y + 4}" font-size="12" fill="{c["ink"]}">{name}</text>'
            )
        parts.append("</svg>")
        write("robustness", theme, "\n".join(parts) + "\n")


# --- benchmark chart -------------------------------------------------------


def benchmark_chart() -> None:
    data = json.loads((OUT / "benchmarks.json").read_text())
    rows = data["rows"]

    width = 760
    row_h, bar_h = 34, 11
    left, right, top = 208, 700, 46
    height = top + row_h * len(rows) + 40
    lo, hi = 0.1, 300.0

    def px(v: float) -> float:
        return left + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (
            right - left
        )

    def fmt(v: float) -> str:
        return f"{v:.0f}×" if v >= 10 else f"{v:.1f}×"

    for theme, c in THEMES.items():
        grid_line = mix(c["ink"], c["bg"], 0.86)
        muted = mix(c["ink"], c["bg"], 0.35)
        other = mix(c["ink"], c["bg"], 0.55)
        bottom = top + row_h * len(rows)
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" font-family="{FONT_SANS}">',
            f'<rect width="{width}" height="{height}" fill="{c["bg"]}"/>',
        ]

        # Legend
        parts.append(
            f'<rect x="{left}" y="14" width="12" height="12" rx="2" fill="{c["accent"]}"/>'
        )
        parts.append(
            f'<text x="{left + 18}" y="24" font-size="12" fill="{c["ink"]}">EdgeCase</text>'
        )
        parts.append(f'<rect x="{left + 96}" y="14" width="12" height="12" rx="2" fill="{other}"/>')
        parts.append(
            f'<text x="{left + 114}" y="24" font-size="12" fill="{c["ink"]}">igraph</text>'
        )
        parts.append(
            f'<text x="{right}" y="24" font-size="12" fill="{muted}" text-anchor="end">'
            f"speed-up over NetworkX (log scale)</text>"
        )

        for v in (0.1, 1, 10, 100):
            x = px(v)
            stroke = muted if v == 1 else grid_line
            parts.append(
                f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{bottom}" stroke="{stroke}"/>'
            )
            label = "NetworkX" if v == 1 else f"{v:g}×"
            parts.append(
                f'<text x="{x:.1f}" y="{bottom + 18}" font-size="11" fill="{muted}" '
                f'text-anchor="middle">{label}</text>'
            )

        for k, row in enumerate(rows):
            y0 = top + k * row_h
            task = row["task"]
            if row["graph"].startswith("power_grid"):
                task += " (power grid)"
            parts.append(
                f'<text x="{left - 12}" y="{y0 + row_h / 2 + 4:.1f}" font-size="12" '
                f'fill="{c["ink"]}" text-anchor="end">{task}</text>'
            )
            for j, (lib, color) in enumerate((("edgecase", c["accent"]), ("igraph", other))):
                v = row["networkx"] / row[lib]
                y = y0 + 5 + j * (bar_h + 2)
                x1, x2 = sorted((px(1), px(v)))
                parts.append(
                    f'<rect x="{x1:.1f}" y="{y}" width="{max(x2 - x1, 1):.1f}" height="{bar_h}" '
                    f'rx="2" fill="{color}"/>'
                )
                tx, anchor = (x2 + 5, "start") if v >= 1 else (x1 - 5, "end")
                weight = ' font-weight="600"' if lib == "edgecase" else ""
                parts.append(
                    f'<text x="{tx:.1f}" y="{y + bar_h - 2}" font-size="11" fill="{color}"'
                    f'{weight} text-anchor="{anchor}" font-family="{FONT_MONO}">{fmt(v)}</text>'
                )
        parts.append("</svg>")
        write("benchmarks", theme, "\n".join(parts) + "\n")


# --- the hero --------------------------------------------------------------

# A card for each of four graphs, over a code card whose lines type themselves in, one after
# another, each graph drawing itself as its line finishes and showing its result (in color,
# size, a path or a coloring) as the line's comment types in. Then a beat runs through the four
# lines and their cards in turn, forever, while a pulse runs along the path and the Medici
# breathe. A README image can't run a script, but it does play the CSS animations in its own
# <style>, so that's all the hero uses, with system fonts since it can't load any. Every
# element's own style is its place in the still picture, which the animations only lead up
# to, so with reduced motion (or wherever nothing animates) the hero is complete as it stands.

HERO_THEMES = {
    "light": dict(
        THEMES["light"],
        panel="#ffffff",
        card="#f6f8fa",
        border="#d0d7de",
        muted="#59636e",
        # Six community colors, apart under each kind of color blindness (checked in OKLab)
        cmty=("#c2410c", "#0e7490", "#ca8a04", "#0ea5e9", "#3730a3", "#8b5cf6"),
    ),
    "dark": dict(
        THEMES["dark"],
        panel="#0d1117",
        card="#161b22",
        border="#30363d",
        muted="#8b949e",
        cmty=("#f97316", "#22d3ee", "#fcd34d", "#2563eb", "#a16207", "#a78bfa"),
    ),
}

HERO_CSS = f"""
text {{ font-family: {FONT_SANS}; }}
.mono {{ font-family: {FONT_MONO}; }}
.draw {{ stroke-dasharray: 1 2; animation: draw var(--d, 0.3s) ease-out var(--t, 0s) both; }}
@keyframes draw {{ from {{ stroke-dashoffset: 1.01; }} to {{ stroke-dashoffset: 0; }} }}
.fade {{ animation: fade 0.6s ease-out var(--t, 0s) both; }}
@keyframes fade {{ from {{ opacity: 0; }} }}
.rise {{ animation: rise 0.7s cubic-bezier(0.2, 0.8, 0.2, 1) var(--t, 0s) both; }}
@keyframes rise {{ from {{ opacity: 0; transform: translateY(8px); }} }}
.pop {{ transform-box: fill-box; transform-origin: center;
  animation: pop 0.45s cubic-bezier(0.3, 1.6, 0.5, 1) var(--t, 0s) both; }}
@keyframes pop {{ from {{ transform: scale(0); }} }}
.cover {{ transform-box: fill-box; transform-origin: right; transform: scaleX(0); }}
@keyframes cover {{ from {{ transform: scaleX(1); }} to {{ transform: scaleX(0); }} }}
.caret {{ opacity: 0; }}
.beat {{ opacity: 0; animation: beat {{beat}}s ease-in-out var(--t) infinite; }}
.halo {{ opacity: 0; transform-box: fill-box; transform-origin: center;
  animation: halo 2.4s ease-out var(--t) infinite; }}
@keyframes halo {{ from {{ opacity: 0.8; transform: scale(1); }}
  to {{ opacity: 0; transform: scale(2.2); }} }}
.pulse {{ opacity: 0; stroke-dasharray: 0.07 3; animation: pulse 3s linear var(--t) infinite; }}
"""
HERO_STILL = "@media (prefers-reduced-motion: reduce) { * { animation: none !important; } }\n"

TYPE_EVERY = 0.014  # seconds a character
CHAR = 0.6  # a monospace character's advance, in ems (each character is placed at it)
BEAT = 2.5  # seconds the beat stays on each line


def num(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".")


def keyframes(name: str, cycle: float, stops: list[tuple[float, str]]) -> str:
    """A @keyframes rule from (seconds into the cycle, declarations) pairs."""
    body = " ".join(f"{100 * s / cycle:.2f}% {{ {css} }}" for s, css in stops)
    return f"@keyframes {name} {{ {body} }}\n"


def edge_list(g: ec.Graph) -> list[tuple[int, int]]:
    return [(e.source, e.target) for e in map(g.get_edge, g.get_edge_ids(limit=None))]


def hops(edges: list[tuple[int, int]], root: int) -> dict[int, int]:
    """Each node's distance from `root`, in edges."""
    nbrs: dict[int, list[int]] = {}
    for u, v in edges:
        nbrs.setdefault(u, []).append(v)
        nbrs.setdefault(v, []).append(u)
    depth, frontier = {root: 0}, [root]
    while frontier:
        nxt = []
        for u in frontier:
            for v in nbrs[u]:
                if v not in depth:
                    depth[v] = depth[u] + 1
                    nxt.append(v)
        frontier = nxt
    return depth


def fit(pos: dict, box: tuple[float, float, float, float]) -> dict:
    """Scale and center positions into the box (x, y, width, height), keeping their shape."""
    x0, y0, w, h = box
    xs, ys = [p[0] for p in pos.values()], [p[1] for p in pos.values()]
    s = min(w / (max(xs) - min(xs)), h / (max(ys) - min(ys)))
    dx = x0 + (w - s * (max(xs) - min(xs))) / 2 - s * min(xs)
    dy = y0 + (h - s * (max(ys) - min(ys))) / 2 - s * min(ys)
    return {k: (dx + s * x, dy + s * y) for k, (x, y) in pos.items()}


class Scene:
    """A graph that draws itself out from a root: each edge strokes in from its nearer end as
    the search reaches it, and each node pops up as its first edge arrives."""

    def __init__(self, pos, edges, root, start, length=1.1):
        self.pos, self.edges = pos, edges
        self.depth = hops(edges, root)
        self.step = length / max(self.depth.values())
        self.start = start

    def at(self, node: int) -> float:
        return self.start + self.step * self.depth[node]

    def edge_paths(self, stroke: str, width: float = 1, opacity: float = 1) -> list[str]:
        out = []
        for u, v in self.edges:
            if self.depth[u] > self.depth[v]:
                u, v = v, u
            (x1, y1), (x2, y2) = self.pos[u], self.pos[v]
            out.append(
                f'<path class="draw" pathLength="1" d="M{num(x1)},{num(y1)}L{num(x2)},{num(y2)}" '
                f'style="--t:{self.at(u):.2f}s;--d:{self.step:.2f}s"/>'
            )
        return [
            f'<g fill="none" stroke="{stroke}" stroke-width="{width}" '
            f'stroke-opacity="{opacity}" stroke-linecap="round">',
            *out,
            "</g>",
        ]

    def dots(self, r, fill, nodes=None, when=None, cls="pop") -> list[str]:
        """Circles at the nodes, popping up as they're reached (or at `when(node)`)."""
        out = []
        for n in nodes if nodes is not None else self.pos:
            x, y = self.pos[n]
            radius = r(n) if callable(r) else r
            color = fill(n) if callable(fill) else fill
            at = when(n) if when else self.at(n)
            out.append(
                f'<circle class="{cls}" cx="{num(x)}" cy="{num(y)}" r="{num(radius)}" '
                f'fill="{color}" style="--t:{at:.2f}s"/>'
            )
        return out


def inset(box: tuple[float, float, float, float], by: float) -> tuple[float, float, float, float]:
    x, y, w, h = box
    return x + by, y + by, w - 2 * by, h - 2 * by


def label(t, scene, node, text, radius, box, taken, fill, at, extra="") -> str:
    """A node's name, put wherever around it it overlaps the fewest nodes, edges and earlier
    labels (`taken`, which it joins) while staying in the box."""
    x, y = scene.pos[node]
    w, h = 5.6 * len(text), 10
    x0, y0, bw, bh = box

    def cost(cx, cy):
        left, top = cx - w / 2, cy - h / 2
        out = max(0, x0 - left) + max(0, left + w - x0 - bw) + max(0, y0 - top)
        out += max(0, top + h - y0 - bh)
        for n, (nx, ny) in scene.pos.items():
            gx = max(left - nx, 0, nx - left - w)
            gy = max(top - ny, 0, ny - top - h)
            out += 4 * max(0, radius(n) + 2 - math.hypot(gx, gy))
        for u, v in scene.edges:
            (ax, ay), (bx, by) = scene.pos[u], scene.pos[v]
            out += 0.3 * sum(
                left <= ax + (bx - ax) * f <= left + w and top <= ay + (by - ay) * f <= top + h
                for f in (0.2, 0.35, 0.5, 0.65, 0.8)
            )
        for ox, oy, ow in taken:
            out += 50 * (abs(cx - ox) < (w + ow) / 2 and abs(cy - oy) < h)
        return out

    r = radius(node) + 3
    spots = []
    for k in range(8):
        a = math.pi * k / 4
        dx, dy = math.cos(a), math.sin(a)
        spots.append((x + dx * (r + w / 2 * abs(dx)), y + dy * (r + h / 2 * abs(dy))))
    cx, cy = min(spots, key=lambda c: cost(*c))
    taken.append((cx, cy, w))
    return (
        f'<text class="fade" x="{num(cx)}" y="{num(cy + 3.5)}" font-size="10"{extra} '
        f'fill="{fill}" text-anchor="middle" stroke="{t["card"]}" stroke-width="3" '
        f'paint-order="stroke" style="--t:{at:.2f}s">{escape(text)}</text>'
    )


PY_TOKENS = re.compile(
    r"(?P<kw>\b(?:import|as)\b)|(?P<str>\"[^\"]*\")|(?P<num>\b\d+(?:\.\d+)?\b)"
    r"|(?P<call>\b\w+(?=\())|(?P<punct>[().,=])|(?P<text>\w+|\s+|.)"
)


def highlight(t: dict, line: str, x: float, size: float) -> str:
    """A line of Python as tspans, lightly highlighted, each character placed in its column.

    Placing every character (rather than holding the line to its width with `textLength`) keeps
    the columns whatever the monospace font, and the renderers that stretch `textLength` across
    a line's text unevenly, scattering the characters between tspans, have nothing to stretch.
    """
    colors = {
        "kw": t["accent"],
        "str": t["g2"],
        "num": t["g2"],
        "call": t["g3"],
        "punct": t["muted"],
    }
    if line.startswith("#"):
        colors = {}
    out = []
    for m in PY_TOKENS.finditer(line):
        kind, text = m.lastgroup, m.group()
        if text.isspace():
            continue
        xs = " ".join(num(x + (m.start() + i) * CHAR * size) for i in range(len(text)))
        fill = f' fill="{colors[kind]}"' if kind in colors else ""
        out.append(f'<tspan x="{xs}"{fill}>{escape(text)}</tspan>')
    return "".join(out)


def typed(t, x, y, size, line, start, fill, name, extra="") -> tuple[list[str], str]:
    """A line of code that types itself in from `start`, behind a cover the card's color that
    shrinks away a character at a time, with a caret keeping pace. Returns the elements and
    the caret's keyframes (named `name`).

    The steps are `jump-none` ones, whose last step is the end itself: some renderers hold an
    animation that has finished at its last step rather than at its end, which with plain steps
    left a sliver of the cover over the last character and a trace of the caret after it."""
    n = len(line)
    width = n * CHAR * size
    dur = n * TYPE_EVERY
    steps = f"steps({n + 1}, jump-none)"
    body = [
        f'<text class="mono" y="{num(y)}" font-size="{size}" fill="{fill}"{extra}>'
        f"{highlight(t, line, x, size)}</text>",
        f'<rect class="cover" x="{num(x - 1)}" y="{num(y - size)}" width="{num(width + 2)}" '
        f'height="{num(size * 1.45)}" fill="{t["card"]}" '
        f'style="animation: cover {dur:.2f}s {steps} {start:.2f}s both"/>',
        f'<rect class="caret" x="{num(x)}" y="{num(y - size * 0.85)}" width="1.6" '
        f'height="{num(size * 1.1)}" fill="{t["accent"]}" '
        f'style="animation: {name} {dur + 0.25:.2f}s {steps} {start:.2f}s forwards"/>',
    ]
    # The caret types along, rests at the end of the line, and goes, well before the end
    hold = 100 * dur / (dur + 0.25)
    at_end = f"transform: translateX({num(width)}px)"
    css = (
        f"@keyframes {name} {{ 0% {{ opacity: 1; transform: translateX(0); }} "
        f"{hold:.1f}% {{ opacity: 1; {at_end}; }} "
        f"{(hold + 100) / 2:.1f}% {{ opacity: 1; {at_end}; }} "
        f"{(hold + 100) / 2 + 0.1:.1f}% {{ opacity: 0; {at_end}; }} "
        f"100% {{ opacity: 0; {at_end}; }} }}\n"
    )
    return body, css


def hero() -> None:
    W, H = 960, 480
    pad, gap = 24, 16
    card_w, card_h = (W - 2 * pad - 3 * gap) / 4, 252
    code_y = pad + card_h + gap
    code_h = H - pad - code_y
    size = 13  # the code's font size
    line_h = 22

    mis = ec.les_miserables().cmty_leiden()
    flo = ec.florentine_families().betweenness_centrality()
    rgg = ec.Graph().add_random_geometric_graph(60, 0.2, seed=3).shortest_path(44, 45)
    lat = ec.Graph().add_triangular_lattice_graph(6, 10)
    colors = lat.greedy_color(strategy="dsatur")

    cmty = mis.get_node_attrs("cmty_leiden")
    sizes = sorted(set(cmty.values()), key=lambda c: -list(cmty.values()).count(c))
    rank = {c: k for k, c in enumerate(sizes)}  # the largest community takes the first color
    bc = flo.get_node_attrs("betweenness_centrality")
    medici = max(bc, key=bc.get)
    order = rgg.get_node_attrs("shortest_path_order")
    path = sorted((k for k in order if order[k] is not None), key=order.get)

    lines = [
        ("ec.les_miserables().cmty_leiden()", f"# {len(sizes)} communities"),
        (
            "ec.florentine_families().betweenness_centrality()",
            f"# {flo.get_label_from_id(medici)}: {bc[medici]:.3f}",
        ),
        (
            "ec.Graph().add_random_geometric_graph(60, 0.2, seed=3).shortest_path(44, 45)",
            f"# {len(path) - 1} hops",
        ),
        (
            'ec.Graph().add_triangular_lattice_graph(6, 10).greedy_color(strategy="dsatur")',
            f"# {len(set(colors.values()))} colors",
        ),
    ]
    captions = [
        ("Les Misérables", "Leiden communities"),
        ("Florentine families", "betweenness centrality"),
        ("Random geometric graph", "a shortest path"),
        ("Triangular lattice", "greedy coloring"),
    ]

    # When each line starts and stops typing, and when its graph is drawn and its result shown
    start = [0.9]
    for code, _ in lines:
        start.append(start[-1] + len(code) * TYPE_EVERY + 0.55)
    typed_end = [s + len(code) * TYPE_EVERY for s, (code, _) in zip(start, lines)]
    built = [e + 0.1 for e in typed_end]  # each graph starts drawing as its line is typed
    shown = [b + 1.25 for b in built]  # and shows its result once it's drawn
    beat_at = shown[-1] + 1.6
    beat_cycle = BEAT * len(lines)

    for theme, t in HERO_THEMES.items():
        edge_ink = mix(t["ink"], t["card"], 0.72)
        node_ink = mix(t["ink"], t["card"], 0.5)
        chip = mix(t["ink"], t["card"], 0.86)
        css = HERO_CSS.replace("{beat}", num(beat_cycle))
        css += keyframes(
            "beat",
            beat_cycle,
            [
                (0, "opacity: 0"),
                (0.35, "opacity: 1"),
                (BEAT - 0.25, "opacity: 1"),
                (BEAT + 0.1, "opacity: 0"),
                (beat_cycle, "opacity: 0"),
            ],
        )
        css += keyframes(
            "pulse",
            3,
            [
                (0, "opacity: 1; stroke-dashoffset: 0.07"),
                (2, "opacity: 1; stroke-dashoffset: -1"),
                (2.01, "opacity: 0; stroke-dashoffset: -1"),
                (3, "opacity: 0"),
            ],
        )
        body = []

        boxes = []
        for k in range(4):
            x = pad + k * (card_w + gap)
            boxes.append((x + 14, pad + 14, card_w - 28, card_h - 74))
            body.append(
                f'<g class="rise" style="--t:{0.1 + 0.08 * k:.2f}s">'
                f'<rect x="{num(x)}" y="{pad}" width="{num(card_w)}" height="{card_h}" rx="10" '
                f'fill="{t["card"]}" stroke="{t["border"]}"/>'
            )
            name, what = captions[k]
            cy = pad + card_h - 30
            body.append(
                f'<rect x="{num(x + 14)}" y="{cy - 8}" width="16" height="16" rx="4" '
                f'fill="{chip}"/>'
                f'<text x="{num(x + 22)}" y="{cy + 3.8}" font-size="10.5" font-weight="700" '
                f'fill="{t["muted"]}" text-anchor="middle">{k + 1}</text>'
                f'<rect class="beat" x="{num(x + 14)}" y="{cy - 8}" width="16" height="16" rx="4" '
                f'fill="{t["accent"]}" style="--t:{beat_at + k * BEAT:.2f}s"/>'
                f'<text class="beat" x="{num(x + 22)}" y="{cy + 3.8}" font-size="10.5" '
                f'font-weight="700" fill="{t["card"]}" text-anchor="middle" '
                f'style="--t:{beat_at + k * BEAT:.2f}s">{k + 1}</text>'
                f'<text x="{num(x + 38)}" y="{cy - 2}" font-size="12.5" font-weight="600" '
                f'fill="{t["ink"]}">{escape(name)}</text>'
                f'<text x="{num(x + 38)}" y="{cy + 13}" font-size="11.5" '
                f'fill="{t["muted"]}">{escape(what)}</text>'
            )
            body.append(
                f'<rect class="beat" x="{num(x)}" y="{pad}" width="{num(card_w)}" '
                f'height="{card_h}" rx="10" fill="none" stroke="{t["accent"]}" stroke-width="1.5" '
                f'style="--t:{beat_at + k * BEAT:.2f}s"/></g>'
            )

        # 1. Les Misérables, its nodes taking their communities' colors
        pos = fit(mis.layout_force(seed=7, return_dict=True), inset(boxes[0], 3))
        valjean = mis.get_id_from_label("Valjean")
        s = Scene(pos, edge_list(mis), valjean, built[0])
        color = {n: t["cmty"][rank[c]] for n, c in cmty.items()}
        body += s.edge_paths(edge_ink, 0.8)
        for c in sizes:
            inside = [(u, v) for u, v in s.edges if cmty[u] == cmty[v] == c]
            body.append(
                f'<g class="fade" stroke="{t["cmty"][rank[c]]}" stroke-width="0.9" '
                f'stroke-opacity="0.6" style="--t:{shown[0] + 0.12 * rank[c]:.2f}s">'
                + "".join(
                    f'<path d="M{num(pos[u][0])},{num(pos[u][1])}L{num(pos[v][0])},'
                    f'{num(pos[v][1])}"/>'
                    for u, v in inside
                )
                + "</g>"
            )
        body += s.dots(3.1, node_ink)
        body += s.dots(3.1, color.get, when=lambda n: shown[0] + 0.12 * rank[cmty[n]])

        # 2. The Florentine families, sized by betweenness
        pos = fit(flo.layout_kamada_kawai(return_dict=True), inset(boxes[1], 12))
        s = Scene(pos, edge_list(flo), medici, built[1], length=0.9)
        radius = {n: 3.2 + 15 * math.sqrt(b) for n, b in bc.items()}
        body += s.edge_paths(edge_ink, 1.2)
        body += s.dots(3.2, node_ink)
        mx, my = pos[medici]
        body.append(
            f'<circle class="halo" cx="{num(mx)}" cy="{num(my)}" r="{num(radius[medici])}" '
            f'fill="none" stroke="{t["g2"]}" stroke-width="1.5" style="--t:{beat_at:.2f}s"/>'
        )
        body += s.dots(
            radius.get,
            t["g2"],
            nodes=sorted(bc, key=bc.get),
            when=lambda n: shown[1] + 0.25 * (1 - bc[n] / bc[medici]),
        )
        taken: list = []
        for n in sorted(bc, key=bc.get)[-3:][::-1]:
            name = flo.get_label_from_id(n)
            body.append(label(t, s, n, name, radius.get, boxes[1], taken, t["ink"], shown[1] + 0.3))

        # 3. A random geometric graph (its labels are its nodes' positions) and a path across
        raw = {
            n: tuple(float(v) for v in rgg.get_label_from_id(n).strip("[]").split(","))
            for n in rgg.get_node_ids(limit=None)
        }
        pos = fit({n: (x, 1 - y) for n, (x, y) in raw.items()}, inset(boxes[2], 10))
        s = Scene(pos, edge_list(rgg), path[0], built[2])
        body += s.edge_paths(edge_ink, 0.9)
        body += s.dots(2.4, node_ink)
        route = "M" + "L".join(f"{num(pos[n][0])},{num(pos[n][1])}" for n in path)
        body.append(
            f'<path class="draw" pathLength="1" d="{route}" fill="none" stroke="{t["accent"]}" '
            f'stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" '
            f'style="--t:{shown[2]:.2f}s;--d:0.7s"/>'
        )
        body += s.dots(
            3.4,
            t["accent"],
            nodes=path,
            when=lambda n: shown[2] + 0.7 * path.index(n) / (len(path) - 1),
        )
        body.append(
            f'<path class="pulse" pathLength="1" d="{route}" fill="none" '
            f'stroke="{mix(t["accent"], "#ffffff", 0.6)}" stroke-width="5" stroke-linecap="round" '
            f'style="--t:{beat_at:.2f}s"/>'
        )
        taken = []
        for n in (path[0], path[-1]):
            body.append(
                label(
                    t,
                    s,
                    n,
                    str(n),
                    lambda _: 3.4,
                    boxes[2],
                    taken,
                    t["accent"],
                    shown[2] + 0.5,
                    ' font-weight="600"',
                )
            )

        # 4. A triangular lattice (its labels are its nodes' rows and columns), colored
        grid = {}
        for n in lat.get_node_ids(limit=None):
            i, j = (int(v) for v in lat.get_label_from_id(n).strip("()").split(","))
            grid[n] = (j + 0.5 * (i % 2), i * math.sqrt(3) / 2)
        pos = fit(grid, inset(boxes[3], 5))
        corner = min(grid, key=lambda n: grid[n][0] + grid[n][1])
        s = Scene(pos, edge_list(lat), corner, built[3])
        hues = (t["accent"], t["g2"], t["g3"])
        left, right = min(p[0] for p in pos.values()), max(p[0] for p in pos.values())
        body += s.edge_paths(edge_ink, 1.1)
        body += s.dots(4.2, node_ink)
        body += s.dots(
            4.2,
            lambda n: hues[colors[n]],
            when=lambda n: shown[3] + 0.6 * (pos[n][0] - left) / (right - left),
        )

        # The code
        cx = pad
        body.append(
            f'<g class="rise" style="--t:0.4s"><rect x="{cx}" y="{num(code_y)}" '
            f'width="{W - 2 * pad}" height="{num(code_h)}" rx="10" fill="{t["card"]}" '
            f'stroke="{t["border"]}"/></g>'
        )
        x0 = cx + 52
        y = code_y + 30
        comment_x = x0 + (max(len(code) for code, _ in lines) + 3) * CHAR * size
        els, caret_css = typed(t, x0, y, size, "import edgecase as ec", 0.5, t["ink"], "caret0")
        body += els
        css += caret_css
        for k, (code, note) in enumerate(lines):
            y = code_y + 30 + (k + 2) * line_h
            body.append(
                f'<rect class="beat" x="{cx + 1}" y="{num(y - 15)}" width="{W - 2 * pad - 2}" '
                f'height="{line_h}" fill="{t["accent"]}" fill-opacity="0.09" '
                f'style="--t:{beat_at + k * BEAT:.2f}s"/>'
                f'<g class="fade" style="--t:{start[k]:.2f}s">'
                f'<rect x="{cx + 18}" y="{num(y - 12)}" width="16" height="16" rx="4" '
                f'fill="{chip}"/>'
                f'<text x="{cx + 26}" y="{num(y - 0.2)}" font-size="10.5" font-weight="700" '
                f'fill="{t["muted"]}" text-anchor="middle">{k + 1}</text></g>'
                f'<rect class="beat" x="{cx + 18}" y="{num(y - 12)}" width="16" height="16" '
                f'rx="4" fill="{t["accent"]}" style="--t:{beat_at + k * BEAT:.2f}s"/>'
                f'<text class="beat" x="{cx + 26}" y="{num(y - 0.2)}" font-size="10.5" '
                f'font-weight="700" fill="{t["card"]}" text-anchor="middle" '
                f'style="--t:{beat_at + k * BEAT:.2f}s">{k + 1}</text>'
            )
            els, caret_css = typed(t, x0, y, size, code, start[k], t["ink"], f"caret{k + 1}")
            body += els
            css += caret_css
            els, caret_css = typed(
                t,
                comment_x,
                y,
                size,
                note,
                shown[k] + 0.35,
                t["muted"],
                f"note{k + 1}",
                ' font-style="italic"',
            )
            body += els
            css += caret_css

        title = (
            "Four graphs drawing themselves as the EdgeCase code under them types in: "
            "Les Misérables colored by its six Leiden communities, the Florentine families sized "
            "by betweenness centrality with the Medici largest, a shortest path of nine hops "
            "across a random geometric graph, and a triangular lattice in three greedy colors."
        )
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
            f'viewBox="0 0 {W} {H}" role="img" aria-label="{escape(title)}">\n'
            f"<title>{escape(title)}</title>\n"
            f"<style>{css}{HERO_STILL}</style>\n"
            f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="14" '
            f'fill="{t["panel"]}" stroke="{t["border"]}"/>\n' + "\n".join(body) + "\n</svg>\n"
        )
        write("hero", theme, svg)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    hero()
    network_pictures()
    timeline_picture()
    robustness_chart()
    benchmark_chart()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
