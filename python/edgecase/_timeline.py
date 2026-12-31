"""The timeline that `Graph.time.plot_timeline()` draws of a temporal graph: a row per node and
time running from left to right, with each edge drawn at its time between its endpoints' rows,
the contact-sequence diagram of the temporal networks literature."""

import datetime as dt
import html as html_mod
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import polars as pl

from edgecase.profile import _attrs, _check_size, _nice_step, _text
from edgecase.svg_renderer import (
    _LEGEND_PAD,
    ACCENT_COLOR,
    DEFAULT_NODE_COLOR,
    FONT_FAMILY,
    MISSING_COLOR,
    SEQUENTIAL_STOPS,
    _check_style,
    _Colors,
    _fmt_num,
    _fmt_time,
    _generate_html_wrapper,
    _legend_row,
    _legend_text,
    _scale_color,
    _svg_legend,
    _text_width,
)

# The smallest timeline that still has room for its labels and its axis
WIDTH_MIN = 320
HEIGHT_MIN = 120

_PAD = 16.0
_TICK_FONT = 10.0
_LABEL_FONT = 11.0
# The most characters of a node's label at the left
_LABEL_CHARS = 18
# A row's height, unless `height=` sets it, and the least it can be
_ROW = 24.0
_ROW_MIN = 8.0
# Under the rows: the axis' labels, and the gap before a legend
_AXIS = 26.0
_LEGEND_GAP = 4.0
# The groups that a legend's block lists, as `plot()`'s does
_LEGEND_MAX = 12
# The marks: an edge's line and the dots at its ends, its arrowhead, a span's bar, and a
# journey's line
_EDGE_W = 1.5
_DOT = 2.5
_ARROW = 4.0
_BAR = 5.0
_JOURNEY_W = 2.5
# The share of the range left clear at each end of an axis that the times set
_MARGIN = 0.03

_EPOCH = dt.datetime(1970, 1, 1)
_EPOCH_UTC = dt.datetime(1970, 1, 1, tzinfo=dt.timezone.utc)
_SECOND = 1_000_000.0
_DAY = 86_400 * _SECOND


@dataclass(frozen=True)
class _Ink:
    """The timeline's colors, from `_Colors.pick()`."""

    bg: str
    title: str
    text: str
    grid: str
    row: str
    mark: str
    accent: str


@dataclass
class _Edge:
    """A timed edge, its start and end as `_Times.edges` has them (stages as positions, an end
    one past a span's last stage), and whether it lasts (a span), rather than happening at a
    moment (an event)."""

    id: int
    source: int
    target: int
    start: Any
    end: Any
    lasts: bool


def _number(kind: str, value: Any) -> float:
    """A time of the kind `kind` as a number on the axis: microseconds (since the epoch, for a
    datetime), days since the epoch, or the number or the stage's position as it is."""
    if kind == "datetime":
        epoch = _EPOCH if value.tzinfo is None else _EPOCH_UTC
        return (value - epoch) / dt.timedelta(microseconds=1)
    if kind == "date":
        return float(value.toordinal() - _EPOCH.toordinal())
    if kind == "duration":
        return value / dt.timedelta(microseconds=1)
    return float(value)


def _time_kind(value: Any) -> Optional[str]:
    if isinstance(value, dt.datetime):
        return "datetime"
    if isinstance(value, dt.date):
        return "date"
    if isinstance(value, dt.timedelta):
        return "duration"
    return None


def _value_number(value: Any) -> Optional[float]:
    """A value of an edge attribute as a number on a color scale, if it is a number or a time."""
    if isinstance(value, bool) or value is None:
        return None
    kind = _time_kind(value)
    if kind is not None:
        return _number(kind, value)
    if isinstance(value, (int, float)) and not (isinstance(value, float) and math.isnan(value)):
        return float(value)
    return None


def _length_label(micros: float) -> str:
    """A duration as a tick or a tooltip shows it, as `"1d12h"`."""
    from edgecase.temporal import _length_text

    if micros == 0:
        return "0s"
    text = _length_text(dt.timedelta(microseconds=abs(micros)))
    return f"-{text}" if micros < 0 else text


def _time_text(kind: str, value: Any, stages: Optional[Sequence[str]]) -> str:
    """A time as a tooltip shows it: a stage by its label."""
    if stages is not None:
        return str(stages[value])
    if kind == "duration":
        return _length_label(_number("duration", value))
    if kind in ("datetime", "date"):
        return _fmt_time(value)
    return _fmt_num(value) if isinstance(value, float) else str(value)


def _value_text(value: Any) -> str:
    if _time_kind(value) == "duration":
        return _length_label(_number("duration", value))
    if _time_kind(value) is not None:
        return _fmt_time(value)
    return _fmt_num(value) if isinstance(value, float) else str(value)


# The axis


# The steps of a datetime axis shorter than a month, in microseconds
_FIXED_STEPS = [
    s * _SECOND
    for s in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600, 7200, 10800, 21600, 43200)
] + [d * _DAY for d in (1, 2, 7)]
_MONTH_STEPS = (1, 2, 3, 6)
_YEAR_STEPS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)


def _datetime_ticks(kind: str, lo: float, hi: float, most: int, tz) -> List[Tuple[float, str]]:
    """Ticks for datetimes or dates from `lo` to `hi` (as `_number()` has them), at most `most`
    of them (or all those a year apart, at the least), at a step of seconds, minutes, hours,
    days, weeks, months or years."""
    unit = _DAY if kind == "date" else 1.0
    span = (hi - lo) * unit

    def at(micros: float) -> dt.datetime:
        if tz is not None:
            return (_EPOCH_UTC + dt.timedelta(microseconds=micros)).astimezone(tz)
        return _EPOCH + dt.timedelta(microseconds=micros)

    def where(moment: dt.datetime) -> float:
        return _number("date", moment.date()) if kind == "date" else _number("datetime", moment)

    def midnight(moment: dt.datetime) -> dt.datetime:
        return moment.replace(hour=0, minute=0, second=0, microsecond=0)

    first, last = at(lo * unit), at(hi * unit)
    for step in _FIXED_STEPS:
        if (kind == "date" and step < _DAY) or span / step > most:
            continue
        if step < _DAY:
            # From the midnight of the first day, at steps that divide a day
            k = math.ceil((first - midnight(first)) / dt.timedelta(microseconds=1) / step)
            tick = midnight(first) + dt.timedelta(microseconds=k * step)
        else:
            tick = midnight(first)
            if tick < first:
                tick += dt.timedelta(days=1)
            if step == 7 * _DAY:
                # On Mondays
                tick += dt.timedelta(days=-tick.weekday() % 7)
            elif step == 2 * _DAY:
                tick += dt.timedelta(days=tick.toordinal() % 2)
        ticks = []
        before = None
        while tick <= last:
            if step < _DAY:
                # With the date on the first tick and where the day changes
                shown = tick.strftime("%H:%M:%S" if step < 60 * _SECOND else "%H:%M")
                if before is None or tick.date() != before.date():
                    shown = f"{tick:%m-%d} {shown}"
            else:
                shown = tick.date().isoformat()
            ticks.append((where(tick), shown))
            before = tick
            tick += dt.timedelta(microseconds=step)
        return ticks
    years = span / (365.25 * _DAY)
    month_one = midnight(first).replace(day=1)
    for months in _MONTH_STEPS:
        if years * 12 / months > most:
            continue
        index = first.year * 12 + first.month - 1 + (month_one < first)
        index += -index % months
        ticks = []
        while True:
            tick = month_one.replace(year=index // 12, month=index % 12 + 1)
            if tick > last:
                return ticks
            ticks.append((where(tick), f"{tick.year}-{tick.month:02d}"))
            index += months
    year_one = month_one.replace(month=1)
    step = next((s for s in _YEAR_STEPS if years / s <= most), _YEAR_STEPS[-1])
    year = first.year + (year_one < first)
    year += -year % step
    ticks = []
    while year <= last.year:
        ticks.append((where(year_one.replace(year=year)), str(year)))
        year += step
    return ticks


def _plain(value: float, step: float) -> str:
    """A number at a tick `step` apart from the next, to the places that the step has."""
    places = max(0, -math.floor(math.log10(step) + 1e-9))
    return f"{value:.{places}f}"


def _number_ticks(lo: float, hi: float, most: int, label=_plain) -> List[Tuple[float, str]]:
    """Ticks from `lo` to `hi` at a step of 1, 2 or 5 times a power of ten, at most `most` of
    them, each labelled with `label(value, step)`."""
    step = _nice_step(hi - lo, max(1, most))
    while (hi - lo) / step > most:
        step = _nice_step(step * 1.01, 1)
    k = math.ceil(lo / step - 1e-9)
    ticks = []
    while k * step <= hi + 1e-9 * step:
        ticks.append((k * step, label(k * step, step)))
        k += 1
    return ticks


def _duration_ticks(lo: float, hi: float, most: int) -> List[Tuple[float, str]]:
    """Ticks for durations, in days, hours, minutes or seconds, as suits their span."""
    for size, suffix in ((_DAY, "d"), (3600 * _SECOND, "h"), (60 * _SECOND, "m")):
        if hi - lo >= 2 * size:
            break
    else:
        size, suffix = _SECOND, "s"
    ticks = _number_ticks(lo / size, hi / size, most, lambda v, s: f"{_plain(v, s)}{suffix}")
    return [(v * size, text) for v, text in ticks]


# What the timeline draws


def _in_range(times: Any, lo: Any, hi: Any) -> Dict[int, _Edge]:
    """The timed edges from `lo` to `hi` (either None for no bound): an event at a time in the
    range, and a span that overlaps it."""
    spans = times.config.end is not None
    stages = times.kind == "ordinal"
    found = {}
    for eid, u, v, s, e in times.edges:
        lasts = spans and e != s
        if hi is not None and s > hi:
            continue
        if lo is not None:
            if not lasts and s < lo:
                continue
            # A stage's span ends one past its last stage
            if lasts and e is not None and (e <= lo if stages else e < lo):
                continue
        found[eid] = _Edge(eid, u, v, s, e, lasts)
    return found


def _lifetimes(graph: Any, times: Any) -> Tuple[Dict[int, list], Dict[int, str]]:
    """The nodes' lifetimes, as `(start, end, inferred)` spans by node ID, with a stage as its
    position and an end one past its last stage (None for the beginning, or for an open end),
    and the nodes' labels."""
    stages = list(times.order) if times.kind == "ordinal" else None
    beginning = times.config.node_start_default == "beginning"
    lives: Dict[int, list] = {}
    labels: Dict[int, str] = {}
    for row in graph.time.node_lifetimes().iter_rows(named=True):
        nid = int(row["id"])
        labels[nid] = str(nid) if row["label"] is None else str(row["label"])
        s, e = row["start"], row["end"]
        if s is None and not beginning:
            # Inferred from edges, and the node has none
            continue
        if stages is not None:
            s = None if s is None else stages.index(s)
            e = None if e is None else stages.index(e) + 1
        lives.setdefault(nid, []).append((s, e, bool(row["start_inferred"])))
    return lives, labels


def _rows(graph: Any, ids: List[int], order: str, firsts: Dict[int, float], labels) -> list:
    """The nodes `ids` in the order of `order=`, and the value of the attribute it names for
    each (None for `"first"` or `"label"`), whose changes part the rows' groups."""
    if order == "first":
        ids.sort(key=lambda n: (firsts.get(n, math.inf), n))
        return None
    if order == "label":
        ids.sort(key=lambda n: (labels.get(n, ""), n))
        return None
    values = graph.get_node_attrs(order)
    if not values:
        raise ValueError(
            f"order={order!r}: use 'first', 'label' or a node attribute, and no node has an "
            f"attribute {order!r}"
        )
    try:
        ids.sort(
            key=lambda n: (values.get(n) is None, values.get(n) or 0, firsts.get(n, math.inf), n)
        )
    except TypeError:
        ids.sort(key=lambda n: (values.get(n) is None, str(values.get(n)), firsts.get(n, 0), n))
    return [values.get(n) for n in ids]


def _edge_colors(
    graph: Any, edges: Dict[int, _Edge], by: str, palette: str, ink: _Ink, pick
) -> Tuple[Dict[int, str], Dict[int, Any], List[Dict[str, Any]]]:
    """The edges' colors by the edge attribute `by`, as `plot(edge_color_by=)` colors them: on
    the sequential scale for fractional numbers and for times of one kind, from the earliest
    to the latest, and a color of `palette` for each value otherwise; with the values, and the
    legend's block."""
    from edgecase.colors import get_palette

    hues = get_palette(palette)
    if not graph.get_edge_attrs_by_id(by):
        raise ValueError(f"edge_color_by={by!r}: no edge has an attribute {by!r}")
    found = graph.get_edge_attrs_by_id(by, list(edges)) if edges else {}
    values = {e: found.get(e) for e in edges}
    present = [v for v in values.values() if v is not None]
    colors = {e: ink.mark for e in edges}
    if not present:
        return colors, values, []
    numbers = [_value_number(v) for v in present]
    kinds = {_time_kind(v) for v in present}
    timed = len(kinds) == 1 and None not in kinds
    floats = all(n is not None for n in numbers) and any(isinstance(v, float) for v in present)
    if timed or floats:
        least, most = min(numbers), max(numbers)
        for e, v in values.items():
            n = _value_number(v)
            if v is not None and n is None:
                colors[e] = pick(*MISSING_COLOR)
            elif n is not None:
                t = 0.0 if most == least else (n - least) / (most - least)
                colors[e] = pick(*_scale_color(SEQUENTIAL_STOPS, t))
        block: Dict[str, Any] = {
            "kind": "ramp",
            "title": by,
            "scale": "sequential",
            "ends": (least, most, None),
        }
        if timed:
            block["labels"] = (present[numbers.index(least)], present[numbers.index(most)])
        return colors, values, [block]
    try:
        distinct = sorted(set(present))
    except TypeError:
        distinct = sorted(set(present), key=repr)
    hue = {v: hues[k % len(hues)] for k, v in enumerate(distinct)}
    for e, v in values.items():
        if v is not None:
            colors[e] = hue[v]
    items: List[Tuple[str, Any, str]] = [
        ("edge", (hue[v], hue[v]), _value_text(v)) for v in distinct[:_LEGEND_MAX]
    ]
    block = {"kind": "swatches", "title": by, "items": items}
    if len(distinct) > _LEGEND_MAX:
        items.append(("more", None, f"{len(distinct) - _LEGEND_MAX:,} more"))
        block["rest"] = (_LEGEND_MAX, len(distinct))
    return colors, values, [block]


def _journey(times: Any, highlight: Any, edges: Dict[int, _Edge]) -> Tuple[list, set]:
    """The hops of `highlight=` as `(source, target, departure, arrival)`, stages as their
    positions, and the IDs of its edges: those of a journey from `time.path()`, or of a list of
    edge IDs, each crossed from the node it shares with the edge before it."""
    stages = list(times.order) if times.kind == "ordinal" else None
    if isinstance(highlight, pl.DataFrame):
        if "edge" not in highlight.columns:
            raise ValueError(
                "highlight= takes a journey from time.path(), a frame with an 'edge' column, "
                "or a list of edge IDs"
            )
        ids = [int(e) for e in highlight["edge"].to_list() if e is not None]
    elif isinstance(highlight, (list, tuple)):
        ids = list(highlight)
        for e in ids:
            if isinstance(e, bool) or not isinstance(e, int):
                raise TypeError(f"highlight= takes edge IDs, as integers, not {e!r}")
    else:
        raise TypeError(
            "highlight= takes a journey from time.path() or a list of edge IDs, not "
            f"{type(highlight).__name__}"
        )
    for e in ids:
        if e not in edges:
            raise ValueError(f"highlight= has edge {e}, which isn't a timed edge on the timeline")

    transit = times.config.span == "transit"

    def arrival(edge: _Edge, dep: Any) -> Any:
        """When a hop across `edge`, from `dep`, gets to its target: at its end, for transit."""
        if transit and edge.lasts and edge.end is not None:
            return edge.end - times.end_step
        return dep

    hops = []
    if isinstance(highlight, pl.DataFrame) and {"source", "target"} <= set(highlight.columns):
        has = set(highlight.columns)
        for row in highlight.iter_rows(named=True):
            edge = edges[int(row["edge"])]
            dep = row["departure"] if "departure" in has else None
            arr = row["arrival"] if "arrival" in has else None
            if stages is not None:
                dep = None if dep is None else stages.index(dep)
                arr = None if arr is None else stages.index(arr)
            dep = edge.start if dep is None else dep
            arr = arrival(edge, dep) if arr is None else arr
            hops.append((int(row["source"]), int(row["target"]), dep, arr))
        return hops, set(ids)
    for k, e in enumerate(ids):
        edge = edges[e]
        u, v = edge.source, edge.target
        dep = edge.start
        if hops:
            if hops[-1][1] == v:
                u, v = v, u
            # Not before the hop before it arrives, across a span that is still there
            dep = max(dep, hops[-1][3])
        elif k + 1 < len(ids):
            after = {edges[ids[k + 1]].source, edges[ids[k + 1]].target}
            if u in after and v not in after:
                u, v = v, u
        hops.append((u, v, dep, arrival(edge, dep)))
    return hops, set(ids)


def plot_timeline(
    graph: Any,
    times: Any,
    nodes: Any = None,
    start: Any = None,
    end: Any = None,
    order: str = "first",
    edge_color_by: Optional[str] = None,
    highlight: Any = None,
    max_rows: int = 60,
    palette: str = "tableau",
    width: int = 720,
    height: Optional[int] = None,
    theme: Optional[str] = None,
    output: Optional[str] = None,
) -> Any:
    """The `StepPlayer` of the timeline of `graph` (see `Graph.time.plot_timeline()`), whose
    times `times` (a `temporal._Times`) holds."""
    _check_size("width", width, WIDTH_MIN)
    if height is not None:
        _check_size("height", height, HEIGHT_MIN)
    _check_size("max_rows", max_rows, 1)
    _check_style("force", theme)
    if not isinstance(order, str):
        raise TypeError(f"order= must be a string, not {type(order).__name__}")
    kind = times.kind
    stages = list(times.order) if kind == "ordinal" else None
    lo = None if start is None else times.bound(start, "start")
    hi = None if end is None else times.bound(end, "end")
    if lo is not None and hi is not None and hi < lo:
        raise ValueError("end= is before start=")

    def num(value: Any) -> float:
        return _number(kind, value)

    edges = _in_range(times, lo, hi)
    lives, labels = _lifetimes(graph, times)
    if nodes is None:
        # The nodes with edges in the range, and those whose declared lifetimes overlap it
        shown = {n for edge in edges.values() for n in (edge.source, edge.target)}
        for nid, spans in lives.items():
            for s, e, inferred in spans:
                after = e is None or lo is None or (e > lo if stages is not None else e >= lo)
                if not inferred and (s is None or hi is None or s <= hi) and after:
                    shown.add(nid)
    else:
        many = isinstance(nodes, (list, tuple, set, frozenset))
        shown = set(graph._resolve_node_ids(list(nodes) if many else [nodes]))
        edges = {k: e for k, e in edges.items() if e.source in shown and e.target in shown}
    if len(shown) > max_rows:
        raise ValueError(
            f"The timeline would have {len(shown):,} rows, more than max_rows={max_rows}, too "
            "many to read; choose the nodes with nodes=, or a shorter range with start= and "
            "end=, or raise max_rows="
        )

    # The range: the given bounds, or else the times drawn. A stage is a band, from its
    # position to the next
    starts = [num(edge.start) for edge in edges.values()]
    ends = [num(edge.end) for edge in edges.values() if edge.lasts and edge.end is not None]
    for nid in shown:
        for s, e, _ in lives.get(nid, []):
            starts += [] if s is None else [num(s)]
            ends += [] if e is None else [num(e)]
    if stages is not None:
        ends += [s + 1 for s in starts]
        first = float(lo) if lo is not None else min(starts, default=0.0)
        last = float(hi) + 1 if hi is not None else max(ends, default=float(len(stages)))
    else:
        seen = starts + ends
        first = num(lo) if lo is not None else min(seen, default=0.0)
        last = num(hi) if hi is not None else max(seen, default=1.0)
        if last == first:
            pad = {"datetime": 3600 * _SECOND, "date": 1.0, "duration": _SECOND}.get(kind, 1.0)
            first, last = first - pad, last + pad
        else:
            margin = (last - first) * _MARGIN
            first -= margin if lo is None else 0.0
            last += margin if hi is None else 0.0

    # The rows, by first appearance in the range unless order= says otherwise
    firsts: Dict[int, float] = {}
    for edge in edges.values():
        for n in (edge.source, edge.target):
            firsts[n] = min(firsts.get(n, math.inf), max(num(edge.start), first))
    for n in shown:
        for s, _, _ in lives.get(n, []):
            firsts[n] = min(firsts.get(n, math.inf), first if s is None else max(num(s), first))
    ids = list(shown)
    groups = _rows(graph, ids, order, firsts, labels)

    colors = _Colors(theme)
    pick = colors.pick
    ink = _Ink(
        bg=colors.theme.bg,
        title=colors.theme.label_color,
        text=pick("#6b7280", "#9ca3af"),
        grid=pick("#eceef1", "#1f242b"),
        row=pick("#c4c9d0", "#4b5563"),
        mark=pick(DEFAULT_NODE_COLOR, "#60a5fa"),
        accent=pick(*ACCENT_COLOR),
    )
    edge_ink = {e: ink.mark for e in edges}
    edge_values: Dict[int, Any] = {}
    blocks: List[Dict[str, Any]] = []
    if edge_color_by:
        edge_ink, edge_values, blocks = _edge_colors(
            graph, edges, edge_color_by, palette, ink, pick
        )
    hops: list = []
    on_journey: set = set()
    if highlight is not None:
        hops, on_journey = _journey(times, highlight, edges)
        for u, v, _, _ in hops:
            for n in (u, v):
                if n not in shown:
                    raise ValueError(
                        f"highlight= crosses node {labels.get(n, n)!r}, which the timeline "
                        "doesn't show"
                    )

    # The frame: the labels at the left, the axis and the legend under the rows
    shown_labels = {n: _legend_text(labels.get(n, str(n)), _LABEL_CHARS) for n in ids}
    label_w = max((_text_width(s, _LABEL_FONT) for s in shown_labels.values()), default=0.0)
    left, right = _PAD + label_w + 10, width - _PAD
    legend_marks: list = []
    legend_h = 0.0
    if blocks:
        # Its marks start at x 0, and at the y of its padding, which the gap above it takes
        legend_marks, _, legend_h = _legend_row(blocks, width - 2 * (_PAD - _LEGEND_PAD))
    rows = max(len(ids), 1)
    top = _PAD
    foot = _AXIS + (legend_h - _LEGEND_PAD + _LEGEND_GAP if blocks else _PAD / 2)
    if height is None:
        row_h = _ROW
        height = int(math.ceil(top + rows * row_h + foot))
    else:
        row_h = (height - top - foot) / rows
        if row_h < _ROW_MIN:
            raise ValueError(
                f"height={height} leaves {row_h:.1f} pixels for each of the {rows} rows, less "
                f"than {_ROW_MIN:g}; give a larger height=, or draw fewer rows"
            )
    bottom = top + rows * row_h
    row_y = {n: top + (k + 0.5) * row_h for k, n in enumerate(ids)}

    def x(c: float) -> float:
        return left + (right - left) * (c - first) / (last - first)

    def at(value: Any, middle: bool = True) -> float:
        """The x of a time: over stages, the middle of its stage, or with `middle` false, its
        start."""
        c = num(value)
        return x(c + 0.5 if middle and stages is not None else c)

    parts: List[str] = []
    most = max(2, int((right - left) // (70.0 if kind == "datetime" else 56.0)))
    if stages is not None:
        band = (right - left) / (last - first)
        every = max(1, math.ceil((max(_text_width(s, _TICK_FONT) for s in stages) + 8) / band))
        p0 = int(first)
        ticks = [(p + 0.5, stages[p]) for p in range(p0, int(last)) if (p - p0) % every == 0]
        lines = [float(p) for p in range(p0, int(last) + 1)]
    else:
        if kind in ("datetime", "date"):
            ticks = _datetime_ticks(kind, first, last, most, times.tzinfo)
        elif kind == "duration":
            ticks = _duration_ticks(first, last, most)
        else:
            ticks = _number_ticks(first, last, most)
        lines = [c for c, _ in ticks]
    for c in lines:
        parts.append(
            f'<line x1="{x(c):.1f}" y1="{top:.1f}" x2="{x(c):.1f}" y2="{bottom:.1f}" '
            f'stroke="{ink.grid}"/>'
        )
    shown_to = -math.inf
    for c, label in ticks:
        px, w = x(c), _text_width(label, _TICK_FONT)
        anchor, a = "middle", px - w / 2
        if a < left - 8:
            anchor, a = "start", px
        elif px + w / 2 > right + 8:
            anchor, a = "end", px - w
        # The label of a tick that would run into the one before it is left out
        if a < shown_to + 6:
            continue
        shown_to = a + w
        parts.append(_text(px, bottom + 15, label, ink.text, _TICK_FONT, anchor))
    parts.append(
        f'<line x1="{left:.1f}" y1="{bottom:.1f}" x2="{right:.1f}" y2="{bottom:.1f}" '
        f'stroke="{ink.row}"/>'
    )
    if groups is not None:
        # Between the groups of order=
        for k in range(1, len(ids)):
            if groups[k] != groups[k - 1]:
                y = top + k * row_h
                parts.append(
                    f'<line x1="{_PAD:.1f}" y1="{y:.1f}" x2="{right:.1f}" y2="{y:.1f}" '
                    f'stroke="{ink.row}" stroke-dasharray="1 3"/>'
                )

    # The rows: each node's label, and a line through its lifetimes, dashed where inferred
    for n in ids:
        y = row_y[n]
        tip = {"node": labels.get(n, str(n))}
        spans = lives.get(n, [])
        if spans:
            texts = []
            for s, e, inferred in spans:
                a = "the beginning" if s is None else _time_text(kind, s, stages)
                if e is None:
                    b = "open"
                else:
                    b = _time_text(kind, e - 1 if stages is not None else e, stages)
                texts.append(f"{a} to {b}" + (", inferred" if inferred else ""))
            tip["lifetime"] = "; ".join(texts)
        parts.append(
            f"<g{_attrs(tip)}>"
            + _text(_PAD, y + 3.5, shown_labels[n], ink.title, _LABEL_FONT)
            + f'<rect x="{_PAD:.1f}" y="{y - row_h / 2:.1f}" width="{left - _PAD:.1f}" '
            f'height="{row_h:.1f}" fill="transparent"/></g>'
        )
        for s, e, inferred in spans:
            a = left if s is None else max(left, x(num(s)))
            b = right if e is None else min(right, x(num(e)))
            if b > a:
                dash = ' stroke-dasharray="4 3"' if inferred else ""
                parts.append(
                    f'<line x1="{a:.1f}" y1="{y:.1f}" x2="{b:.1f}" y2="{y:.1f}" '
                    f'stroke="{ink.row}" stroke-width="1.5"{dash}/>'
                )

    # The edges: a span's bars along its endpoints' rows, under the edges' lines
    faded = ' opacity="0.3"' if hops else ""

    def look(edge: _Edge) -> Tuple[str, str]:
        if edge.id in on_journey:
            return ink.accent, ""
        return edge_ink[edge.id], faded

    # A span in transit runs from its source's row at its start to its target's at its end; one
    # present lasts as a bar along both rows, under the edges' lines
    transit = times.config.span == "transit"
    for edge in edges.values():
        if edge.lasts and not (transit and edge.end is not None):
            a = max(left, at(edge.start, middle=False))
            b = right if edge.end is None else min(right, at(edge.end, middle=False))
            color, fade = look(edge)
            for n in {edge.source, edge.target}:
                parts.append(
                    f'<rect x="{a:.1f}" y="{row_y[n] - _BAR / 2:.1f}" width="{max(b - a, 1):.1f}" '
                    f'height="{_BAR:g}" rx="2" fill="{color}" fill-opacity="0.35"{fade}/>'
                )
    directed = graph.is_directed()
    joined = " → " if directed else " – "
    for edge in edges.values():
        x1 = at(edge.start)
        x2 = x1
        if transit and edge.lasts and edge.end is not None:
            x2 = at(edge.end - times.end_step)
        y1, y2 = row_y[edge.source], row_y[edge.target]
        color, fade = look(edge)
        tip = {
            "edge": f"{labels.get(edge.source)}{joined}{labels.get(edge.target)}",
            "id": str(edge.id),
        }
        if edge.lasts:
            tip["start"] = _time_text(kind, edge.start, stages)
            if edge.end is None:
                tip["end"] = "open"
            else:
                tip["end"] = _time_text(kind, edge.end - times.end_step, stages)
        else:
            tip["time"] = _time_text(kind, edge.start, stages)
        if edge_values.get(edge.id) is not None:
            tip[edge_color_by] = _value_text(edge_values[edge.id])
        length = math.hypot(x2 - x1, y2 - y1)
        if length < 2 * (_DOT + 1) + _ARROW * 1.8:
            # A loop, or an edge too short for its line
            marks = f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="{_DOT + 0.5:g}" fill="{color}"/>'
        else:
            # An arrowhead at the target's end, or a dot
            ux, uy = (x2 - x1) / length, (y2 - y1) / length
            tip_x, tip_y = x2 - ux * (_DOT + 1), y2 - uy * (_DOT + 1)
            base_x, base_y = tip_x - ux * _ARROW * 1.8, tip_y - uy * _ARROW * 1.8
            end_x, end_y = (base_x, base_y) if directed else (x2, y2)
            marks = (
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{end_x:.1f}" y2="{end_y:.1f}" '
                f'stroke="{color}" stroke-width="{_EDGE_W:g}"/>'
                f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="{_DOT:g}" fill="{color}"/>'
            )
            if directed:
                wx, wy = -uy * _ARROW, ux * _ARROW
                marks += (
                    f'<polygon points="{base_x + wx:.1f},{base_y + wy:.1f} {base_x - wx:.1f},'
                    f'{base_y - wy:.1f} {tip_x:.1f},{tip_y:.1f}" fill="{color}"/>'
                )
            else:
                marks += f'<circle cx="{x2:.1f}" cy="{y2:.1f}" r="{_DOT:g}" fill="{color}"/>'
        hit = (
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            'stroke="transparent" stroke-width="8" stroke-linecap="round"/>'
        )
        parts.append(f'<g class="ec-tl-edge"{_attrs(tip)}{fade}>{marks}{hit}</g>')

    if hops:
        # The journey as a staircase: each hop from its departure on one row to its arrival on
        # the next, and its waits along the rows between
        points = []
        for u, v, dep, arr in hops:
            points += [(at(dep), row_y[u]), (at(arr), row_y[v])]
        line = " ".join(f"{px:.1f},{py:.1f}" for px, py in points)
        parts.append(
            f'<polyline points="{line}" fill="none" stroke="{ink.accent}" '
            f'stroke-width="{_JOURNEY_W:g}" stroke-linejoin="round" stroke-linecap="round" '
            'pointer-events="none"/>'
        )
        for px, py in points[:1] + points[-1:]:
            parts.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{ink.accent}" '
                f'stroke="{ink.bg}" stroke-width="1.5" pointer-events="none"/>'
            )

    if not ids:
        middle = ((left + right) / 2, (top + bottom) / 2 + 4)
        parts.append(_text(*middle, "No timed edges in the range", ink.text, 12, "middle"))
    if blocks:
        legend = _svg_legend(legend_marks, colors, colors.theme)
        parts.append(
            f'<g transform="translate({_PAD:.1f} '
            f'{bottom + _AXIS + _LEGEND_GAP - _LEGEND_PAD:.1f})">{legend}</g>'
        )

    plural = "" if len(edges) == 1 else "s"
    summary = f"A timeline of {len(ids):,} nodes and {len(edges):,} timed edge{plural}"
    style = "<style>.ec-tl-edge:hover line[stroke-width]{stroke-width:3px}</style>"
    svg_str = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="font-family: {FONT_FAMILY};" role="img" '
        f'aria-label="{html_mod.escape(summary)}">{style}'
        f'<rect width="100%" height="100%" fill="{ink.bg}"/>' + "".join(parts) + "</svg>"
    )
    html_str = _generate_html_wrapper(svg_str, colors.theme, width, height, hover="[data-mark]")
    return colors.finish(svg_str, html_str, output)
