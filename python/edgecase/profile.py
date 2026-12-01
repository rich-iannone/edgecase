"""The profile that `Graph.plot_profile()` draws of a graph: three small charts of its degrees,
its components and its cores, which say more of a large graph than a drawing of it can."""

import html as html_mod
import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from edgecase import _core as rust
from edgecase.svg_renderer import (
    ACCENT_COLOR,
    DEFAULT_NODE_COLOR,
    FONT_FAMILY,
    _check_style,
    _Colors,
    _fmt_num,
    _generate_html_wrapper,
    _text_width,
)

# The smallest figure whose three charts still have room for their axes
WIDTH_MIN = 480
HEIGHT_MIN = 160

# Around the figure, and between the charts
_PAD = 16.0
_GAP = 28.0
# The charts' text: their titles, the headlines under them, and the axes' labels
_TITLE_FONT = 12.0
_HEADLINE_FONT = 11.0
_TICK_FONT = 10.0
# From the top of a chart to its plot, and from the plot's bottom to the figure's
_HEAD = 44.0
_FOOT = 30.0
# Neighboring points of a line closer than this, in pixels, are drawn as one, and dots closer
# than their width are
_THIN = 1.5
_DOT = 3.5
# The narrowest band of a bar, below which bars of consecutive core numbers share one
_BAND_MIN = 3.0
_BAR_MAX = 36.0
_BAR_GAP = 2.0
_BAR_ROUND = 4.0


@dataclass(frozen=True)
class _Ink:
    """The figure's colors, from `_Colors.pick()`."""

    bg: str
    title: str
    text: str
    grid: str
    axis: str
    mark: str
    accent: str


def profile_counts(graph: Any) -> Tuple[List[int], List[Tuple[int, int]], List[int]]:
    """How many nodes of `graph` have each degree and each core number (lists indexed by them),
    and how many components have each size (`(size, count)` pairs, smallest first), with the
    graph taken as undirected, parallel edges counted and self-loops left out, as
    `plot(reduce="core")` takes it."""
    return rust.profile_counts(graph._graph)


def _compact(v: float) -> str:
    """A tick's label: 1, 10, 100, 1k, 10k, 1M."""
    for size, suffix in ((1e6, "M"), (1e3, "k")):
        if abs(v) >= size:
            return f"{_fmt_num(v / size)}{suffix}"
    return _fmt_num(v)


def _share(part: int, whole: int) -> str:
    """`part` of `whole` as a percentage, for a tooltip or a headline, which reads 0% or 100%
    only where it is that."""
    p = 100 * part / whole
    if 0 < p < 0.1:
        return "<0.1%"
    if 99.9 < p < 100:
        return ">99.9%"
    if 99.5 <= p < 100:
        return f"{p:.1f}%"
    return f"{p:.1f}%" if p < 10 and p != round(p) else f"{p:.0f}%"


def _nice_step(span: float, ticks: int) -> float:
    """The step of 1, 2 or 5 times a power of ten that cuts `span` into about `ticks` parts."""
    raw = max(span / ticks, 1e-12)
    power = 10 ** math.floor(math.log10(raw))
    return next(m * power for m in (1, 2, 5, 10) if m * power >= raw)


def _attrs(tip: Dict[str, str]) -> str:
    """A mark's tooltip, for the page's hover script (see `_generate_html_wrapper()`)."""
    raw = json.dumps({k: html_mod.escape(v) for k, v in tip.items()}, ensure_ascii=False)
    return f' data-mark="" data-attrs="{html_mod.escape(raw)}"'


def _text(x: float, y: float, s: str, fill: str, size: float, anchor: str = "start", extra=""):
    anchored = "" if anchor == "start" else f' text-anchor="{anchor}"'
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" fill="{fill}" font-size="{size:g}"{anchored}{extra}>'
        f"{html_mod.escape(s)}</text>"
    )


class _Panel:
    """One chart's place in the figure: its plot's box, with room above it for the title and the
    headline, beside it for the y axis' labels, and below it for the x axis'."""

    def __init__(self, x0: float, width: float, height: float, y_labels: List[str]) -> None:
        self.x0, self.width = x0, width
        self.top = _PAD + _HEAD
        self.bottom = height - _PAD - _FOOT
        widest = max((_text_width(s, _TICK_FONT) for s in y_labels), default=0.0)
        self.left = x0 + widest + 6
        self.right = x0 + width - 8

    def head(self, ink: _Ink, title: str, headline: List[str]) -> List[str]:
        """The title, and as much of the headline's pieces, from the first, as fits the chart."""
        shown = headline[0]
        for piece in headline[1:]:
            if _text_width(f"{shown} · {piece}", _HEADLINE_FONT) > self.width:
                break
            shown = f"{shown} · {piece}"
        return [
            _text(self.x0, _PAD + 11, title, ink.title, _TITLE_FONT, extra=' font-weight="600"'),
            _text(self.x0, _PAD + 27, shown, ink.text, _HEADLINE_FONT),
        ]

    def x_title(self, ink: _Ink, title: str) -> str:
        mid = (self.left + self.right) / 2
        return _text(mid, self.bottom + 28, title, ink.text, _TICK_FONT, "middle")

    def message(self, ink: _Ink, text: str) -> str:
        mid_x, mid_y = (self.left + self.right) / 2, (self.top + self.bottom) / 2
        return _text(mid_x, mid_y, text, ink.text, _HEADLINE_FONT, "middle")


class _Log:
    """A log scale from 1 to `most` (or to 10, at the least) over the pixels `a` to `b`."""

    def __init__(self, most: float, a: float, b: float) -> None:
        self.hi = math.log10(max(most, 10))
        self.a, self.b = a, b

    def __call__(self, v: float) -> float:
        return self.a + (self.b - self.a) * math.log10(v) / self.hi

    def ticks(self) -> List[int]:
        return [10**e for e in range(int(math.floor(self.hi + 1e-9)) + 1)]


def _every(spacing: float, room: float) -> int:
    """Label every how manyth of the ticks `spacing` pixels apart, so that each has `room`."""
    return max(1, math.ceil(room / spacing)) if spacing > 0 else 1


def _log_axes(panel: _Panel, ink: _Ink, x: _Log, y: _Log) -> List[str]:
    """The gridlines of the decades of a log-log chart, and the labels of as many as fit."""
    parts = []
    ticks = x.ticks()
    widest = max(_text_width(_compact(t), _TICK_FONT) for t in ticks)
    every = _every(x(10) - x(1), widest + 6)
    for i, t in enumerate(ticks):
        px = x(t)
        parts.append(
            f'<line x1="{px:.1f}" y1="{panel.top:.1f}" x2="{px:.1f}" y2="{panel.bottom:.1f}" '
            f'stroke="{ink.grid}"/>'
        )
        if i % every == 0:
            label = _compact(t)
            parts.append(_text(px, panel.bottom + 14, label, ink.text, _TICK_FONT, "middle"))
    ticks = y.ticks()
    every = _every(y(1) - y(10), _TICK_FONT + 2)
    for i, t in enumerate(ticks):
        py = y(t)
        parts.append(
            f'<line x1="{panel.left:.1f}" y1="{py:.1f}" x2="{panel.right:.1f}" y2="{py:.1f}" '
            f'stroke="{ink.grid if t > 1 else ink.axis}"/>'
        )
        if i % every == 0:
            label = _compact(t)
            parts.append(_text(panel.left - 6, py + 3.5, label, ink.text, _TICK_FONT, "end"))
    return parts


def _log_labels(most: float) -> List[str]:
    return [_compact(10**e) for e in range(int(math.floor(math.log10(max(most, 10)))) + 1)]


def _degree_chart(
    x0: float, width: float, height: float, ink: _Ink, degrees: List[int]
) -> List[str]:
    """The nodes of degree k or more, for each degree k of a node, on log axes."""
    n, isolated = sum(degrees), degrees[0]
    total = sum(d * c for d, c in enumerate(degrees))
    most = len(degrees) - 1
    panel = _Panel(x0, width, height, _log_labels(n - isolated) if most else [])
    if most == 0:
        parts = panel.head(ink, "Nodes of degree ≥ k", [f"all {n:,} isolated"])
        return parts + [panel.message(ink, "No edges")]
    headline = [f"mean {_fmt_num(total / n)}", f"max {most:,}"]
    if isolated:
        headline.append(f"{isolated:,} isolated")
    parts = panel.head(ink, "Nodes of degree ≥ k", headline)
    x = _Log(most, panel.left, panel.right)
    y = _Log(n - isolated, panel.bottom, panel.top)
    parts += _log_axes(panel, ink, x, y)
    # Each degree that some node has, with the nodes of at least that degree
    points = []
    at_least = n - isolated
    for k in range(1, most + 1):
        if degrees[k]:
            points.append((k, at_least))
        at_least -= degrees[k]
    kept = [points[0]]
    for k, c in points[1:-1]:
        last = kept[-1]
        if max(abs(x(k) - x(last[0])), abs(y(c) - y(last[1]))) >= _THIN:
            kept.append((k, c))
    if len(points) > 1:
        kept.append(points[-1])
    line = " ".join(f"{x(k):.1f},{y(c):.1f}" for k, c in kept)
    parts.append(
        f'<polyline points="{line}" fill="none" stroke="{ink.mark}" stroke-width="2" '
        'stroke-linejoin="round" stroke-linecap="round"/>'
    )
    for k, c in kept[:-1]:
        tip = {"degree": f"≥ {k:,}", "nodes": f"{c:,} ({_share(c, n)})"}
        parts.append(
            f'<circle class="ec-pf-pt" cx="{x(k):.1f}" cy="{y(c):.1f}" r="3.5"{_attrs(tip)}/>'
        )
    k, c = kept[-1]
    tip = {"degree": f"{k:,}, the most", "nodes": f"{c:,} ({_share(c, n)})"}
    parts.append(
        f'<circle cx="{x(k):.1f}" cy="{y(c):.1f}" r="4" fill="{ink.accent}" stroke="{ink.bg}" '
        f'stroke-width="2"{_attrs(tip)}/>'
    )
    parts.append(panel.x_title(ink, "degree k"))
    return parts


def _component_chart(
    x0: float,
    width: float,
    height: float,
    ink: _Ink,
    components: List[Tuple[int, int]],
    directed: bool,
) -> List[str]:
    """How many components have each size, on log axes."""
    n = sum(size * c for size, c in components)
    count = sum(c for _, c in components)
    most = max(c for _, c in components)
    largest = components[-1][0]
    panel = _Panel(x0, width, height, _log_labels(most))
    title = "Weak components by size" if directed else "Components by size"
    if count == 1:
        parts = panel.head(ink, title, ["1 component", f"all {n:,} nodes"])
        connected = "weakly connected" if directed else "connected"
        return parts + [panel.message(ink, f"The graph is {connected}")]
    headline = [f"{count:,} components", f"largest {_share(largest, n)}"]
    parts = panel.head(ink, title, headline)
    x = _Log(largest, panel.left, panel.right)
    y = _Log(most, panel.bottom, panel.top)
    parts += _log_axes(panel, ink, x, y)
    kept = []
    for size, c in components[:-1]:
        if not kept or max(abs(x(size) - x(kept[-1][0])), abs(y(c) - y(kept[-1][1]))) >= 2 * _DOT:
            kept.append((size, c))
    for size, c in kept:
        nodes = f"{size * c:,} ({_share(size * c, n)})"
        tip = {"size": f"{size:,} nodes", "components": f"{c:,}", "nodes": nodes}
        parts.append(
            f'<circle cx="{x(size):.1f}" cy="{y(c):.1f}" r="{_DOT:g}" fill="{ink.mark}"'
            f"{_attrs(tip)}/>"
        )
    size, c = components[-1]
    nodes = f"{size * c:,} ({_share(size * c, n)})"
    tip = {"size": f"{size:,} nodes, the largest", "components": f"{c:,}", "nodes": nodes}
    parts.append(
        f'<circle cx="{x(size):.1f}" cy="{y(c):.1f}" r="4.5" fill="{ink.accent}" '
        f'stroke="{ink.bg}" stroke-width="2"{_attrs(tip)}/>'
    )
    parts.append(panel.x_title(ink, "component size"))
    return parts


def _bar(left: float, base: float, width: float, height: float) -> str:
    """A bar's outline, rounded at its top, from `base` up."""
    r = min(_BAR_ROUND, width / 2, height)
    top, right = base - height, left + width
    return (
        f"M{left:.1f},{base:.1f}V{top + r:.1f}Q{left:.1f},{top:.1f} {left + r:.1f},{top:.1f}"
        f"H{right - r:.1f}Q{right:.1f},{top:.1f} {right:.1f},{top + r:.1f}V{base:.1f}Z"
    )


def _core_chart(x0: float, width: float, height: float, ink: _Ink, cores: List[int]) -> List[str]:
    """The nodes of each core number, as bars, those of consecutive core numbers binned where
    one bar each would be too narrow."""
    n, top = sum(cores), len(cores) - 1
    # The bins for a plot as narrow as the widest labels of the y axis could make it
    narrowest = width - 14 - _text_width(_compact(n), _TICK_FONT)
    per_bin = max(1, math.ceil((top + 1) * _BAND_MIN / narrowest))
    bins = math.ceil((top + 1) / per_bin)
    counts = [sum(cores[j * per_bin : (j + 1) * per_bin]) for j in range(bins)]
    y_step = _nice_step(max(counts), 4)
    steps = math.ceil(max(counts) / y_step)
    y_ticks = [y_step * i for i in range(steps + 1)]
    panel = _Panel(x0, width, height, [_compact(t) for t in y_ticks])
    headline = [f"the {top}-core has {cores[top]:,} nodes" if top else "all of core number 0"]
    parts = panel.head(ink, "Nodes by core number", headline)
    unit = (panel.right - panel.left) / (bins * per_bin)

    def y(v: float) -> float:
        return panel.bottom - (panel.bottom - panel.top) * v / y_ticks[-1]

    for t in y_ticks:
        py = y(t)
        if t:
            parts.append(
                f'<line x1="{panel.left:.1f}" y1="{py:.1f}" x2="{panel.right:.1f}" '
                f'y2="{py:.1f}" stroke="{ink.grid}"/>'
            )
        parts.append(_text(panel.left - 6, py + 3.5, _compact(t), ink.text, _TICK_FONT, "end"))
    # As many labels of core numbers as fit, at a step of 1, 2 or 5 times a power of ten
    room = _text_width(f"{top:,}", _TICK_FONT) + 8
    x_step = max(1, int(_nice_step(top + 1, max(1, (panel.right - panel.left) // room))))
    while x_step * unit < room:
        x_step = int(_nice_step(x_step * 1.01, 1))
    for c in range(0, top + 1, x_step):
        px = panel.left + (c + 0.5) * unit
        parts.append(_text(px, panel.bottom + 14, f"{c:,}", ink.text, _TICK_FONT, "middle"))

    band = per_bin * unit
    bar_width = min(max(band - _BAR_GAP, 1.0), _BAR_MAX)
    in_core = n
    for j, count in enumerate(counts):
        first, last = j * per_bin, min((j + 1) * per_bin, top + 1) - 1
        span = f"{first:,}" if first == last else f"{first:,}–{last:,}"
        tip = {"core number": span, "nodes": f"{count:,} ({_share(count, n)})"}
        tip[f"in the {first:,}-core"] = f"{in_core:,}"
        in_core -= count
        left = panel.left + j * band
        parts.append(
            f'<g class="ec-pf-col"{_attrs(tip)}><rect x="{left:.1f}" y="{panel.top:.1f}" '
            f'width="{band:.1f}" height="{panel.bottom - panel.top:.1f}" fill="transparent"/>'
        )
        if count:
            # At least a pixel high, so that no core number with nodes looks empty
            tall = max(1.0, panel.bottom - y(count))
            fill = ink.accent if j == bins - 1 else ink.mark
            path = _bar(left + (band - bar_width) / 2, panel.bottom, bar_width, tall)
            parts.append(f'<path class="ec-pf-bar" d="{path}" fill="{fill}"/>')
        parts.append("</g>")
        if j == bins - 1 and top and tall < _TICK_FONT:
            # The deepest core's count over its bar, where that is too short to see
            label = f"{count:,}"
            mid = left + band / 2
            mid = min(mid, panel.right + 8 - _text_width(label, _TICK_FONT) / 2)
            above = panel.bottom - tall - 5
            parts.append(_text(mid, above, label, ink.title, _TICK_FONT, "middle"))
    parts.append(
        f'<line x1="{panel.left:.1f}" y1="{panel.bottom:.1f}" x2="{panel.right:.1f}" '
        f'y2="{panel.bottom:.1f}" stroke="{ink.axis}"/>'
    )
    parts.append(panel.x_title(ink, "core number"))
    return parts


def _check_size(name: str, value: Any, least: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, not {type(value).__name__}")
    if value < least:
        raise ValueError(f"{name} must be at least {least}, not {value}")


def plot_profile(
    graph: Any,
    width: int = 720,
    height: int = 240,
    theme: Optional[str] = None,
    output: Optional[str] = None,
) -> Any:
    """The `StepPlayer` of `graph`'s profile (see `Graph.plot_profile()`)."""
    _check_size("width", width, WIDTH_MIN)
    _check_size("height", height, HEIGHT_MIN)
    _check_style("force", theme)
    colors = _Colors(theme)
    pick: Callable[[str, str], str] = colors.pick
    ink = _Ink(
        bg=colors.theme.bg,
        title=colors.theme.label_color,
        text=pick("#6b7280", "#9ca3af"),
        grid=pick("#e5e7eb", "#21262d"),
        axis=pick("#9ca3af", "#4b5563"),
        mark=pick(DEFAULT_NODE_COLOR, "#60a5fa"),
        accent=pick(*ACCENT_COLOR),
    )
    n, m = graph.count_nodes(), graph.count_edges()
    head = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="font-family: {FONT_FAMILY};" role="img"'
    )
    if n == 0:
        svg_str = (
            f'{head} aria-label="The profile of an empty graph">'
            f'<rect width="100%" height="100%" fill="{ink.bg}"/>'
            f"{_text(width / 2, height / 2, 'Empty graph', ink.title, 14, 'middle')}</svg>"
        )
        html_str = _generate_html_wrapper(svg_str, colors.theme, width, height, tips=False)
        return colors.finish(svg_str, html_str, output)

    degrees, components, cores = profile_counts(graph)
    panel_width = (width - 2 * _PAD - 2 * _GAP) / 3
    x0, x1, x2 = (_PAD + i * (panel_width + _GAP) for i in range(3))
    parts = _degree_chart(x0, panel_width, height, ink, degrees)
    parts += _component_chart(x1, panel_width, height, ink, components, graph.is_directed())
    parts += _core_chart(x2, panel_width, height, ink, cores)

    summary = (
        f"The profile of a graph of {n:,} nodes and {m:,} edges: its degrees, "
        f"its components and its cores"
    )
    style = (
        "<style>.ec-pf-pt{fill:transparent;stroke:transparent;stroke-width:7px}"
        f".ec-pf-pt:hover{{fill:{ink.mark}}}.ec-pf-col:hover .ec-pf-bar{{opacity:.75}}</style>"
    )
    svg_str = (
        f'{head} aria-label="{html_mod.escape(summary)}">{style}'
        f'<rect width="100%" height="100%" fill="{ink.bg}"/>' + "".join(parts) + "</svg>"
    )
    html_str = _generate_html_wrapper(svg_str, colors.theme, width, height, hover="[data-mark]")
    return colors.finish(svg_str, html_str, output)
