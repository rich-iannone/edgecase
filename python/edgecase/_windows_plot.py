"""The small multiples that `TimeWindows.plot()` draws: a panel for each window of time, with the
graph in that window, its nodes in the same places in every panel."""

import datetime as dt
import html as html_mod
import math
from typing import Any, Dict, List, Optional, Tuple

from edgecase.profile import _attrs, _check_size, _text
from edgecase.svg_renderer import (
    DEFAULT_NODE_COLOR,
    FONT_FAMILY,
    _check_style,
    _Colors,
    _fmt_num,
    _fmt_time,
    _generate_html_wrapper,
    _legend_text,
    _text_width,
)

# The narrowest figure, with room for a panel of its own
WIDTH_MIN = 240
# The most nodes whose labels the panels show, unless `labels=` says
_LABELS_MOST = 12

_PAD = 16.0
_GAP = 12.0
_TITLE = 20.0
_TITLE_FONT = 11.0
_NOTE_FONT = 10.0
_LABEL_FONT = 9.0
_LABEL_CHARS = 10
# A panel's drawing is this much as tall as it is wide
_ASPECT = 0.75
_NODE = 4.0
# The arrowheads' length, and their width, in pixels whatever the line's width
_ARROW = 7.0
# The widths of a pair's line, from one edge to the most that a pair has in any window
_WIDTH_LEAST = 1.2
_WIDTH_MOST = 4.5


def _bound_text(value: Any) -> str:
    if isinstance(value, dt.timedelta):
        from edgecase._timeline import _length_label

        return _length_label(value / dt.timedelta(microseconds=1))
    if isinstance(value, (dt.date, dt.datetime)):
        return _fmt_time(value)
    return _fmt_num(value) if isinstance(value, float) else str(value)


def _title(kind: str, start: Any, end: Any) -> str:
    """A window's title, from its start to its end, as `TimeWindows` shows them: over stages,
    from its first stage to its last, or the one stage."""
    if kind == "ordinal":
        return str(start) if start == end else f"{start}–{end}"
    if (
        isinstance(start, dt.datetime)
        and isinstance(end, dt.datetime)
        and start.date() == end.date()
        and (start.hour, start.minute, end.hour, end.minute) != (0, 0, 0, 0)
    ):
        # The date once, for hours of one day
        return f"{start:%Y-%m-%d %H:%M}–{end:%H:%M}"
    return f"{_bound_text(start)} – {_bound_text(end)}"


def _placed(
    graph: Any, ids: List[int], layout: str, seed: Optional[int]
) -> Dict[int, Tuple[float, float]]:
    """The nodes `ids` at places from 0 to 1 across and down, laid out over the whole graph."""
    if layout == "force":
        found = graph.layout_force(seed=seed, return_dict=True)
    else:
        found = graph.layout_circular(return_dict=True)
    points = {n: found[n][:2] for n in ids if n in found}
    if not points:
        return {}
    xs = [p[0] for p in points.values()]
    ys = [p[1] for p in points.values()]
    span = max(max(xs) - min(xs), (max(ys) - min(ys)) / _ASPECT, 1e-9)
    # Centered, in the panel's shape
    x0 = (min(xs) + max(xs)) / 2 - span / 2
    y0 = (min(ys) + max(ys)) / 2 - span * _ASPECT / 2
    return {n: ((x - x0) / span, (y - y0) / (span * _ASPECT)) for n, (x, y) in points.items()}


def _label_sides(
    places: Dict[int, Tuple[float, float]], pairs: List[Tuple[int, int]]
) -> Dict[int, Tuple[float, float, str]]:
    """Where each node's label goes, as its offset from the node and the text's anchor: above it,
    unless its edges in the windows mostly go up, and then below it or to the side away from
    them. Nodes without one have theirs above."""
    pulls: Dict[int, List[float]] = {}
    for u, v in set(pairs):
        if u == v or u not in places or v not in places:
            continue
        (x1, y1), (x2, y2) = places[u], places[v]
        length = math.hypot(x2 - x1, (y2 - y1) * _ASPECT) or 1.0
        for n, sign in ((u, 1.0), (v, -1.0)):
            pull = pulls.setdefault(n, [0.0, 0.0])
            pull[0] += sign * (x2 - x1) / length
            pull[1] += sign * (y2 - y1) * _ASPECT / length
    sides = {}
    for n, (px, py) in pulls.items():
        if math.hypot(px, py) < 1e-9 or py > 0.3 * abs(px):
            # The edges are below it, or all round it
            continue
        gap = _NODE + 3
        if py < -abs(px):
            sides[n] = (0.0, gap + _LABEL_FONT - 2, "middle")
        else:
            sides[n] = (-gap, 3.0, "end") if px > 0 else (gap, 3.0, "start")
    return sides


def plot_windows(
    windows: Any,
    ncol: int = 4,
    layout: str = "force",
    seed: Optional[int] = 1,
    labels: Optional[bool] = None,
    max_panels: int = 36,
    width: int = 720,
    theme: Optional[str] = None,
    output: Optional[str] = None,
) -> Any:
    """The `StepPlayer` of the small multiples of `windows` (see `TimeWindows.plot()`)."""
    _check_size("width", width, WIDTH_MIN)
    _check_size("ncol", ncol, 1)
    _check_size("max_panels", max_panels, 1)
    _check_style("force", theme)
    if layout not in ("force", "circular"):
        raise ValueError(f"Unknown layout {layout!r}; use 'force' or 'circular'")
    if labels is not None and not isinstance(labels, bool):
        raise TypeError(f"labels= must be True, False or None, not {type(labels).__name__}")
    count = len(windows)
    if count > max_panels:
        raise ValueError(
            f"There are {count:,} windows, more than max_panels={max_panels}, too many to "
            "compare side by side; make them longer with every=, choose a range with start= "
            "and end= in windows(), or raise max_panels="
        )
    graph = windows._g
    kind = windows._times.kind
    directed = graph.is_directed()
    names = graph._graph.get_all_labels()

    # Each window's nodes, and its edges by pair (either way round on an undirected graph)
    panels: List[Tuple[str, str, set, Dict[Tuple[int, int], int], int]] = []
    for (start, end, view), name in zip(windows, windows._keys()):
        nodes = set(view.get_node_ids(limit=None))
        pairs: Dict[Tuple[int, int], int] = {}
        frame = view.get_edge_df().select("source", "target")
        for u, v in frame.iter_rows():
            pair = (u, v) if directed else (min(u, v), max(u, v))
            pairs[pair] = pairs.get(pair, 0) + 1
        named = _bound_text(name)
        if windows._cumulative:
            named = f"to {named}"
        panels.append((_title(kind, start, end), named, nodes, pairs, frame.height))
    every = sorted(set().union(*(p[2] for p in panels)) if panels else set())
    places = _placed(graph, every, layout, seed)
    most = max((c for p in panels for c in p[3].values()), default=1)
    show_labels = len(every) <= _LABELS_MOST if labels is None else labels
    sides = _label_sides(places, [pair for p in panels for pair in p[3]])

    colors = _Colors(theme)
    pick = colors.pick
    bg = colors.theme.bg
    title_ink = colors.theme.label_color
    muted = pick("#6b7280", "#9ca3af")
    frame_ink = pick("#e5e7eb", "#2a3039")
    idle = pick("#d1d5db", "#4b5563")
    node_ink = pick(DEFAULT_NODE_COLOR, "#60a5fa")
    edge_ink = pick("#6b7280", "#9ca3af")

    cols = max(1, min(ncol, count))
    panel_w = (width - 2 * _PAD - (cols - 1) * _GAP) / cols
    draw_h = panel_w * _ASPECT
    panel_h = _TITLE + draw_h
    rows = max(1, math.ceil(count / cols))
    height = int(math.ceil(2 * _PAD + rows * panel_h + (rows - 1) * _GAP))
    # The room around a panel's drawing for its nodes and their labels
    inset = _NODE + 3 + (_LABEL_FONT + 2 if show_labels else 0)
    arrows = directed and panel_w >= 120

    parts: List[str] = []
    if arrows:
        parts.append(
            '<defs><marker id="ec-wp-arrow" viewBox="0 0 10 10" refX="0" refY="5" '
            f'markerWidth="{_ARROW:g}" markerHeight="{_ARROW:g}" markerUnits="userSpaceOnUse" '
            'orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{edge_ink}"/></marker></defs>'
        )
    for k, (title, key, nodes, pairs, n_edges) in enumerate(panels):
        px = _PAD + (k % cols) * (panel_w + _GAP)
        py = _PAD + (k // cols) * (panel_h + _GAP)
        # The window from its start to its end, or where that doesn't fit, what names it, and
        # its count of edges in the drawing's corner
        shown = title
        if _text_width(shown, _TITLE_FONT) > panel_w:
            shown = _legend_text(key, max(4, int(panel_w / (_TITLE_FONT * 0.55))))
        note = f"{n_edges:,} edge{'' if n_edges == 1 else 's'}"
        parts.append(f"<g{_attrs({'window': title})}>")
        parts.append(_text(px, py + 12, shown, title_ink, _TITLE_FONT) + "</g>")
        top = py + _TITLE
        parts.append(
            f'<rect x="{px:.1f}" y="{top:.1f}" width="{panel_w:.1f}" height="{draw_h:.1f}" '
            f'rx="4" fill="none" stroke="{frame_ink}"/>'
        )
        parts.append(_text(px + panel_w - 5, top + draw_h - 5, note, muted, _NOTE_FONT, "end"))

        def at(n: int) -> Tuple[float, float]:
            x, y = places.get(n, (0.5, 0.5))
            return (
                px + inset + x * (panel_w - 2 * inset),
                # Above the count of edges
                top + inset + y * (draw_h - 2 * inset - _NOTE_FONT - 6),
            )

        # The pairs, the busiest on top, with their counts on hover
        for (u, v), c in sorted(pairs.items(), key=lambda item: item[1]):
            (x1, y1), (x2, y2) = at(u), at(v)
            w = _WIDTH_LEAST + (_WIDTH_MOST - _WIDTH_LEAST) * (
                0.0 if most == 1 else (c - 1) / (most - 1)
            )
            joined = " → " if directed else " – "
            tip = {
                "window": title,
                "edge": f"{names.get(u, u)}{joined}{names.get(v, v)}",
                "edges": f"{c:,}",
            }
            length = math.hypot(x2 - x1, y2 - y1)
            if length < 1e-6:
                # A loop
                parts.append(
                    f'<g{_attrs(tip)}><circle cx="{x1:.1f}" cy="{y1 - _NODE - 3:.1f}" r="3" '
                    f'fill="none" stroke="{edge_ink}" stroke-width="{w:.2f}"/></g>'
                )
                continue
            # Stopped short of the target, for its arrowhead to end at its edge
            cut = min(0.5, (_NODE + 1 + (_ARROW if arrows else 0)) / length)
            ex, ey = x2 - (x2 - x1) * cut, y2 - (y2 - y1) * cut
            marker = ' marker-end="url(#ec-wp-arrow)"' if arrows else ""
            parts.append(
                f'<g{_attrs(tip)}><line x1="{x1:.1f}" y1="{y1:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" '
                f'stroke="{edge_ink}" stroke-width="{w:.2f}" stroke-opacity="0.75" '
                f'stroke-linecap="round"{marker}/><line x1="{x1:.1f}" y1="{y1:.1f}" '
                f'x2="{x2:.1f}" y2="{y2:.1f}" stroke="transparent" stroke-width="8"/></g>'
            )
        # The nodes: those in the window, and the others faded, in their places all the same
        for n in every:
            x, y = at(n)
            here = n in nodes
            label = str(names.get(n, n))
            tip = {"window": title, "node": label}
            if not here:
                tip["in the window"] = "no"
            fill = node_ink if here else idle
            mark = (
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{_NODE if here else _NODE - 1:g}" '
                f'fill="{fill}" stroke="{bg}" stroke-width="1"/>'
            )
            if show_labels and here:
                dx, dy, anchor = sides.get(n, (0.0, -_NODE - 3, "middle"))
                mark += _text(
                    x + dx,
                    y + dy,
                    _legend_text(label, _LABEL_CHARS),
                    title_ink,
                    _LABEL_FONT,
                    anchor,
                    f' stroke="{bg}" stroke-width="3" paint-order="stroke"',
                )
            parts.append(f"<g{_attrs(tip)}>{mark}</g>")
    if not panels:
        parts.append(_text(width / 2, height / 2 + 4, "No windows", muted, 12, "middle"))

    summary = f"The graph in {count:,} window{'' if count == 1 else 's'} of time"
    svg_str = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="font-family: {FONT_FAMILY};" role="img" '
        f'aria-label="{html_mod.escape(summary)}">'
        f'<rect width="100%" height="100%" fill="{bg}"/>' + "".join(parts) + "</svg>"
    )
    html_str = _generate_html_wrapper(svg_str, colors.theme, width, height, hover="[data-mark]")
    return colors.finish(svg_str, html_str, output)
