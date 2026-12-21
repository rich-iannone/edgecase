"""
Time on a graph: the configuration that `Graph.set_time()` sets and the `Graph.time` accessor.

An edge's time is read from its attributes: a start (an event's time, or a span's start) and,
for spans, an end. Spans are half-open, `[start, end)`; a null end leaves a span open, and an end
equal to the start makes the edge an event. Edges with no start are untimed and are left out of
every view and journey.
"""

from __future__ import annotations

import datetime as dt
import heapq
import math
import numbers
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

import polars as pl

if TYPE_CHECKING:
    from edgecase.graph import Graph

NO_TIME = "no time is set; call set_time() first"

_SPANS = ("presence", "transit")
_CLOSED = ("left", "right", "both", "none")
_NODES = ("existing", "active", "all")
_OBJECTIVES = ("earliest", "latest", "fastest", "fewest_hops")

# Polars duration units: the fixed ones as lengths of time, and the calendar ones in months
_FIXED_UNITS = {
    "ns": dt.timedelta(microseconds=0.001),
    "us": dt.timedelta(microseconds=1),
    "µs": dt.timedelta(microseconds=1),
    "ms": dt.timedelta(milliseconds=1),
    "s": dt.timedelta(seconds=1),
    "m": dt.timedelta(minutes=1),
    "h": dt.timedelta(hours=1),
    "d": dt.timedelta(days=1),
    "w": dt.timedelta(weeks=1),
}
_MONTH_UNITS = {"mo": 1, "q": 3, "y": 12}
_LENGTH_PART = re.compile(r"(\d+)(ns|us|µs|ms|mo|s|m|h|d|w|q|y)")


@dataclass(frozen=True)
class TimeConfig:
    """The attributes that hold a graph's time, as `set_time()` was given them."""

    start: str
    end: Optional[str] = None
    span: str = "presence"
    node_time: Optional[str] = None
    node_end: Optional[str] = None


# --- Reading times ----------------------------------------------------------------------------


def _kind(value) -> Optional[str]:
    """The kind of time a value is (`"datetime"`, `"date"`, `"duration"`, `"number"`), or `None`."""
    if isinstance(value, dt.datetime):  # before `date`, which it subclasses
        return "datetime"
    if isinstance(value, dt.date):
        return "date"
    if isinstance(value, dt.timedelta):
        return "duration"
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        return "number"
    return None


def _aware(value: dt.datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() is not None


class _Times:
    """
    A graph's times, read from its attributes and checked: one pass over the edges.

    `edges` holds `(edge ID, source, target, start, end)` for each timed edge, where `end` equals
    `start` for an event and is `None` for an open span.
    """

    def __init__(self, graph: "Graph", config: TimeConfig):
        self.graph = graph
        self.config = config
        self.kind: Optional[str] = None
        self.tzinfo = None  # of the first datetime, which strings and dates are read in
        self.aware = False
        self.has_float = False
        self.edges: list[tuple] = []
        self.untimed: list[int] = []
        self.n_with_end = 0
        rg = graph._graph
        for eid, u, v in rg.edges():
            attrs = rg.get_edge(eid).attributes or {}
            s = attrs.get(config.start)
            if s is None:
                self.untimed.append(eid)
                continue
            self._check(s, f"edge {eid}", config.start)
            if config.end is None:
                e = s
            else:
                e = attrs.get(config.end)
                if e is not None:
                    self.n_with_end += 1
                    self._check(e, f"edge {eid}", config.end)
                    if e < s:
                        raise ValueError(f"edge {eid} ends ({e!r}) before it starts ({s!r})")
                elif config.span == "transit":
                    raise ValueError(
                        f"edge {eid} has no {config.end!r}; a transit span needs an end"
                    )
            self.edges.append((eid, u, v, s, e))
        self.untimed.sort()
        self._lifetimes = None
        self._n_declared = 0

    def _check(self, value, where: str, attr: str) -> None:
        kind = _kind(value)
        if kind is None:
            raise TypeError(
                f"{where}'s {attr!r} is {value!r}, which isn't a time (a datetime, date, "
                "duration or number)"
            )
        if kind == "number":
            if isinstance(value, float) and math.isnan(value):
                raise ValueError(f"{where}'s {attr!r} is NaN")
            if not isinstance(value, numbers.Integral):
                self.has_float = True
        if self.kind is None:
            self.kind = kind
            if kind == "datetime":
                self.aware = _aware(value)
                self.tzinfo = value.tzinfo if self.aware else None
            return
        if kind != self.kind:
            raise ValueError(
                f"{where}'s {attr!r} is a {kind}, but the times before it are {self.kind}s"
            )
        if kind == "datetime" and _aware(value) != self.aware:
            raise ValueError(
                f"{where}'s {attr!r} mixes naive and time-zone-aware datetimes with the times "
                "before it"
            )

    # Node lifetimes

    def lifetimes(self) -> dict[int, tuple]:
        """Each node's `(start, end)`: declared, or else its first edge's start and no end.

        A start of `None` (a node with neither a declared start nor a timed edge) means it
        has always existed, and an end of `None` that it still exists.
        """
        if self._lifetimes is not None:
            return self._lifetimes
        first: dict[int, Any] = {}
        for _, u, v, s, _ in self.edges:
            for n in (u, v):
                if n not in first or s < first[n]:
                    first[n] = s
        rg = self.graph._graph
        starts, ends = {}, {}
        if self.config.node_time is not None:
            for nid, value in rg.node_attr_values(self.config.node_time):
                if value is not None:
                    self._check(value, f"node {nid}", self.config.node_time)
                    starts[nid] = value
        if self.config.node_end is not None:
            for nid, value in rg.node_attr_values(self.config.node_end):
                if value is not None:
                    self._check(value, f"node {nid}", self.config.node_end)
                    ends[nid] = value
        lifetimes = {}
        for nid in rg.get_node_ids():
            s = starts.get(nid, first.get(nid))
            e = ends.get(nid)
            if e is not None and s is not None and e < s:
                raise ValueError(f"node {nid} ends ({e!r}) before it starts ({s!r})")
            lifetimes[nid] = (s, e)
        self._n_declared = len(starts)
        self._lifetimes = lifetimes
        return lifetimes

    # Types

    @property
    def dtype(self):
        """The Polars type of the times (for numbers, `Float64` if any is a float)."""
        if self.kind == "datetime":
            return pl.Series([self.edges[0][3]]).dtype if self.edges else pl.Datetime("us")
        if self.kind == "date":
            return pl.Date
        if self.kind == "duration":
            return pl.Duration("us")
        return pl.Float64 if self.has_float else pl.Int64

    def series(self, name: str, values: list) -> pl.Series:
        """A column of times (or of numbers, as `Float64` if any value is a float)."""
        if self.kind in (None, "number"):
            floats = any(isinstance(v, float) for v in values)
            return pl.Series(name, values, dtype=pl.Float64 if floats else pl.Int64)
        return pl.Series(name, values, dtype=self.dtype)

    def bound(self, value, name: str):
        """A window bound or a journey's `start=`/`deadline=`, as a value of the graph's kind."""
        if value is None:
            return None
        kind = self.kind
        if kind == "datetime":
            given = value
            if isinstance(value, str):
                value = _parse_datetime(value, name)
            elif isinstance(value, dt.datetime):
                pass
            elif isinstance(value, dt.date):
                value = dt.datetime(value.year, value.month, value.day)
            else:
                raise TypeError(
                    f"{name}= must be a datetime, a date or a string, since the graph's times "
                    f"are datetimes, not {type(value).__name__}"
                )
            if self.aware and not _aware(value):
                if isinstance(given, dt.datetime):
                    raise ValueError(f"{name}={given!r} has no time zone, but the graph's times do")
                value = value.replace(tzinfo=self.tzinfo)
            elif not self.aware and _aware(value):
                raise ValueError(f"{name}= has a time zone, but the graph's times don't")
            return value
        if kind == "date":
            if isinstance(value, dt.datetime):
                raise TypeError(f"{name}= is a datetime, but the graph's times are dates")
            if isinstance(value, str):
                try:
                    return dt.date.fromisoformat(value)
                except ValueError:
                    raise ValueError(f"{name}={value!r} isn't a date") from None
            if not isinstance(value, dt.date):
                raise TypeError(
                    f"{name}= must be a date or a string, since the graph's times are dates, "
                    f"not {type(value).__name__}"
                )
            return value
        if kind == "duration":
            if isinstance(value, str):
                return _fixed_length(value, name)
            if not isinstance(value, dt.timedelta):
                raise TypeError(
                    f"{name}= must be a timedelta or a duration string, since the graph's times "
                    f"are durations, not {type(value).__name__}"
                )
            return value
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise TypeError(
                f"{name}= must be a number, since the graph's times are numbers, not "
                f"{type(value).__name__}"
            )
        if isinstance(value, float) and math.isnan(value):
            raise ValueError(f"{name}= is NaN")
        return value

    def wait(self, value, name: str):
        """A length of time that a journey waits (`min_wait=`, `max_wait=`): not negative."""
        if value is None:
            return None
        if self.kind == "number":
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise TypeError(
                    f"{name}= must be a number, since the graph's times are numbers, not "
                    f"{type(value).__name__}"
                )
            if value < 0:
                raise ValueError(f"{name}= can't be negative")
            return value
        if isinstance(value, str):
            value = _fixed_length(value, name)
        elif not isinstance(value, dt.timedelta):
            raise TypeError(
                f"{name}= must be a timedelta or a duration string, not {type(value).__name__}"
            )
        if value < dt.timedelta(0):
            raise ValueError(f"{name}= can't be negative")
        return value


def _parse_datetime(text: str, name: str) -> dt.datetime:
    try:
        text = text.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        return dt.datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(f"{name}={text!r} isn't a date or datetime") from None


def _length_parts(text: str, name: str) -> tuple[int, list[tuple[int, str]]]:
    """A Polars duration string's sign and `(count, unit)` parts, e.g. `"1d12h"`."""
    body = text.strip()
    sign = 1
    if body.startswith("-"):
        sign, body = -1, body[1:]
    parts, pos = [], 0
    for match in _LENGTH_PART.finditer(body):
        if match.start() != pos:
            break
        parts.append((int(match.group(1)), match.group(2)))
        pos = match.end()
    if not parts or pos != len(body):
        raise ValueError(
            f"{name}={text!r} isn't a duration string such as '30m', '1d' or '1mo' (units ns, us, "
            "ms, s, m, h, d, w, mo, q and y)"
        )
    return sign, parts


def _fixed_length(text: str, name: str) -> dt.timedelta:
    """A duration string without calendar units, as a timedelta."""
    sign, parts = _length_parts(text, name)
    total = dt.timedelta(0)
    for count, unit in parts:
        if unit in _MONTH_UNITS:
            raise ValueError(
                f"{name}={text!r} has a calendar unit ({unit}), which isn't a fixed length of time"
            )
        total += count * _FIXED_UNITS[unit]
    return sign * total


def _polars_length(value, name: str, kind: str, signed: bool = False) -> str:
    """A window length (`every=`, `period=`, `offset=`) as a Polars duration string."""
    if isinstance(value, dt.timedelta):
        micros = value // dt.timedelta(microseconds=1)
        text = f"-{-micros}us" if micros < 0 else f"{micros}us"
    elif isinstance(value, str):
        text = value.strip()
    else:
        raise TypeError(
            f"{name}= must be a timedelta or a duration string such as '1d' or '1mo', not "
            f"{type(value).__name__}"
        )
    sign, parts = _length_parts(text, name)
    if not signed and sign < 0:
        raise ValueError(f"{name}= must be positive")
    months = sum(count * _MONTH_UNITS[u] for count, u in parts if u in _MONTH_UNITS)
    fixed = sum(
        (count * _FIXED_UNITS[u] for count, u in parts if u in _FIXED_UNITS), dt.timedelta(0)
    )
    if not signed and months == 0 and fixed == dt.timedelta(0):
        raise ValueError(f"{name}= must be positive")
    if kind == "date" and fixed % dt.timedelta(days=1):
        raise ValueError(f"{name}={value!r} isn't a whole number of days, as dates need")
    return text


def _negate(length: str) -> str:
    return length[1:] if length.startswith("-") else "-" + length


def _shift(value, length: str, dtype):
    """`value` moved by a Polars duration string, in calendar terms (as `dt.offset_by()`)."""
    return pl.Series([value], dtype=dtype).dt.offset_by(length)[0]


def _shifts(first, length: str, start: int, count: int, dtype) -> list:
    """`first + i * length` for `i` in `start, ..., start + count - 1`, in calendar terms."""
    _, parts = _length_parts(length, "every")
    by = ["".join(f"{n * i}{u}" for n, u in parts) for i in range(start, start + count)]
    frame = pl.DataFrame({"t": pl.Series([first] * count, dtype=dtype), "by": by})
    return frame.select(pl.col("t").dt.offset_by(pl.col("by")))["t"].to_list()


# --- Windows ---------------------------------------------------------------------------------


def _meets(s, e, lo, hi, closed: str) -> bool:
    """Whether the time `[s, e)` (an event at `s` if `e == s`) meets the window from lo to hi.

    `s=None` means "always" (since the beginning) and `e=None` means "still open"; a bound of
    `None` is unbounded.
    """
    hi_closed = closed in ("right", "both")
    if s is not None and e is not None and e == s:  # an event
        if lo is not None and (s < lo or (s == lo and closed in ("right", "none"))):
            return False
        return hi is None or s < hi or (s == hi and hi_closed)
    if hi is not None and s is not None and (s > hi or (s == hi and not hi_closed)):
        return False
    return lo is None or e is None or e > lo


def _view(times: _Times, lo, hi, closed: str, nodes: Optional[str]) -> "Graph":
    """The graph of the edges whose times meet the window, with the nodes `nodes=` picks."""
    from edgecase import _core

    graph, config = times.graph, times.config
    if nodes is None:
        nodes = "existing" if config.node_time is not None else "active"
    elif nodes not in _NODES:
        raise ValueError(f"nodes= must be one of {', '.join(map(repr, _NODES))}, not {nodes!r}")
    kept = [eid for eid, _, _, s, e in times.edges if _meets(s, e, lo, hi, closed)]
    rg = graph._graph
    if nodes == "active":
        sub = _core.edge_subgraph(rg, kept)
    else:
        if nodes == "all":
            keep = set(rg.get_node_ids())
        else:
            keep = {n for n, (s, e) in times.lifetimes().items() if _meets(s, e, lo, hi, closed)}
            ends = {eid: (u, v) for eid, u, v, _, _ in times.edges}
            for eid in kept:
                keep.update(ends[eid])
        sub = _core.subgraph(rg, sorted(keep))
        kept_set = set(kept)
        drop = [eid for eid in sub.edge_ids() if eid not in kept_set]
        if drop:
            sub.delete_edges_by_ids(drop)
    view = type(graph)._from_rust(sub)
    view._time_config = config
    return view


# --- Journeys --------------------------------------------------------------------------------


def _hops(times: _Times) -> dict[int, list[tuple]]:
    """Each node's outgoing hops, `(departure, arrival, edge ID, head)`, sorted."""
    config = times.config
    if config.span == "presence" and any(e is None or e != s for *_, s, e in times.edges):
        raise NotImplementedError(
            "journeys over presence spans aren't available yet (span='transit' treats each span "
            "as a trip from its start to its end)"
        )
    directed = times.graph._graph.is_directed
    out = defaultdict(list)
    for eid, u, v, s, e in times.edges:
        out[u].append((s, e, eid, v))
        if not directed and u != v:
            out[v].append((s, e, eid, u))
    for hops in out.values():
        hops.sort(key=lambda h: (h[0], h[2]))
    return out


class _Journeys:
    """The earliest-arrival search from one source, with the options `earliest_arrival()` takes."""

    def __init__(self, times, source, start, deadline, strict, min_wait, max_wait):
        self.times = times
        self.source = source
        self.start = times.bound(start, "start")
        self.deadline = times.bound(deadline, "deadline")
        if strict is None:
            strict = times.config.span != "transit" or times.config.end is None
        self.strict = bool(strict)
        self.min_wait = times.wait(min_wait, "min_wait")
        self.max_wait = times.wait(max_wait, "max_wait")
        if (
            self.min_wait is not None
            and self.max_wait is not None
            and self.max_wait < self.min_wait
        ):
            raise ValueError("max_wait= can't be less than min_wait=")
        self.out = _hops(times)
        self.hop_of = {}  # edge ID and tail -> the hop, for paths
        if self.max_wait is None:
            self._label_setting()
        else:
            self._states()

    def _leaves(self, dep, arr, at) -> bool:
        """Whether a hop departing at `dep` and arriving at `arr` can be taken from `at`.

        `at` is the arrival at the hop's tail, or `None` at the source, which departs freely
        from `start=` on.
        """
        if self.deadline is not None and arr > self.deadline:
            return False
        if at is None:
            return self.start is None or dep >= self.start
        if dep < at or (self.strict and dep == at):
            return False
        wait = dep - at
        if self.min_wait is not None and wait < self.min_wait:
            return False
        return self.max_wait is None or wait <= self.max_wait

    def _label_setting(self) -> None:
        # Dijkstra by (arrival, hops): with no limit on waiting, arriving earlier is never worse,
        # so each node's earliest arrival is final when it's first taken off the heap, and the
        # `via` edges form a tree of journeys
        best = {self.source: (self.start, 0, None, None)}  # node -> (arrival, hops, via, tail)
        heap = []

        def relax(u, at, hops):
            for dep, arr, eid, v in self.out.get(u, ()):
                if v not in best and self._leaves(dep, arr, at):
                    heapq.heappush(heap, (arr, hops + 1, eid, v, u))

        relax(self.source, None, 0)
        while heap:
            arr, hops, eid, v, u = heapq.heappop(heap)
            if v in best:
                continue
            best[v] = (arr, hops, eid, u)
            relax(v, arr, hops)
        self.rows = {n: (a, h, via) for n, (a, h, via, _) in best.items()}
        self._best = best

    def _states(self) -> None:
        # With `max_wait`, a later arrival can catch an edge that an earlier one can't, so the
        # search is over (node, arrival) states, again in (arrival, hops) order
        states = {}  # (node, arrival) -> (hops, via, tail state)
        heap = []

        def relax(u, at, hops, state):
            for dep, arr, eid, v in self.out.get(u, ()):
                if (v, arr) not in states and self._leaves(dep, arr, at):
                    heapq.heappush(heap, (arr, hops + 1, eid, v, state))

        relax(self.source, None, 0, None)
        rows = {self.source: (self.start, 0, None)}
        first = {}
        while heap:
            arr, hops, eid, v, tail = heapq.heappop(heap)
            if (v, arr) in states:
                continue
            states[(v, arr)] = (hops, eid, tail)
            if v not in rows:
                rows[v] = (arr, hops, eid)
                first[v] = (v, arr)
            relax(v, arr, hops, (v, arr))
        self.rows = rows
        self._states_found = states
        self._first_state = first

    def journey(self, target) -> list[tuple]:
        """The hops `(edge, source, target, departure, arrival)` of the journey to `target`."""
        if target == self.source or target not in self.rows:
            return []
        hops = []
        if self.max_wait is None:
            node = target
            while node != self.source:
                arr, _, eid, tail = self._best[node]
                hops.append((eid, tail, node, self._departure(eid), arr))
                node = tail
        else:
            state = self._first_state[target]
            while state is not None:
                node, arr = state
                _, eid, tail = self._states_found[state]
                tail_node = self.source if tail is None else tail[0]
                hops.append((eid, tail_node, node, self._departure(eid), arr))
                state = tail
        hops.reverse()
        return hops

    def _departure(self, eid):
        if not hasattr(self, "_starts"):
            self._starts = {e: s for e, _, _, s, _ in self.times.edges}
        return self._starts[eid]


# --- The accessor ----------------------------------------------------------------------------


def set_time(
    graph: "Graph",
    start: Optional[str],
    end: Optional[str] = None,
    span: str = "presence",
    node_time: Optional[str] = None,
    node_end: Optional[str] = None,
) -> "Graph":
    """Check and record a graph's time configuration (`Graph.set_time()`)."""
    if start is None:
        if end is not None or node_time is not None or node_end is not None:
            raise ValueError("set_time() needs start=, the attribute that holds the edges' time")
        graph._time_config = None
        return graph
    for name, value in (
        ("start", start),
        ("end", end),
        ("node_time", node_time),
        ("node_end", node_end),
    ):
        if value is not None and not isinstance(value, str):
            raise TypeError(f"{name}= must be an attribute name, not {type(value).__name__}")
    if span not in _SPANS:
        raise ValueError(f"span= must be 'presence' or 'transit', not {span!r}")
    if span == "transit" and end is None:
        raise ValueError("span='transit' needs end=, the attribute that holds each trip's end")
    if node_end is not None and node_time is None:
        raise ValueError("node_end= needs node_time=")
    config = TimeConfig(start, end, span, node_time, node_end)
    times = _Times(graph, config)
    if not times.edges:
        raise ValueError(f"no edge has the attribute {start!r}")
    if end is not None and times.n_with_end == 0:
        warnings.warn(f"no edge has the attribute {end!r}, so every span is open", stacklevel=3)
    if times.untimed:
        n = len(times.untimed)
        warnings.warn(
            f"{n} edge{'s have' if n != 1 else ' has'} no {start!r} and {'are' if n != 1 else 'is'}"
            " left out of every view and journey (g.time.untimed() lists them)",
            stacklevel=3,
        )
    if node_time is not None:
        times.lifetimes()  # checks the node times
        if times._n_declared == 0:
            warnings.warn(
                f"no node has the attribute {node_time!r}, so every lifetime is inferred from the "
                "edges",
                stacklevel=3,
            )
    graph._time_config = config
    return graph


class TimeAccessor:
    """
    A graph seen through time: the methods of `Graph.time`.

    `g.time` is a thin object that refers to the graph `g` and holds nothing else. Its methods
    read the times that `Graph.set_time()` configured: views of the graph in a window of time
    (`window()`, `until()` and `at()`), sequences of windows with a metric for each
    (`windows()`), and journeys that respect time (`earliest_arrival()` and `path()`). Printing
    it gives a summary of the configuration, the range of times and the counts.

    On a graph without time, the methods raise `ValueError: no time is set; call set_time()
    first`.

    Examples
    --------
    Four calls on four days, from A to B, B to C, B to D and C to D:

    ```{python}
    import datetime as dt
    import polars as pl
    import edgecase as ec

    calls = pl.DataFrame({
        "from": ["A", "B", "B", "C"],
        "to": ["B", "C", "D", "D"],
        "day": [dt.date(2024, 1, 2), dt.date(2024, 1, 1), dt.date(2024, 1, 3),
                dt.date(2024, 1, 4)],
    })
    g = ec.Graph(edges_df=calls, directed=True).set_time("day")
    g.time
    ```

    B called C before A called B, so nothing A said can have reached C through B, though A
    reaches D, by way of B on the 3rd:

    ```{python}
    g.time.earliest_arrival("A")
    ```
    """

    __slots__ = ("_g",)

    def __init__(self, graph: "Graph"):
        self._g = graph

    def _times(self) -> _Times:
        config = getattr(self._g, "_time_config", None)
        if config is None:
            raise ValueError(NO_TIME)
        return _Times(self._g, config)

    def __repr__(self) -> str:
        config = getattr(self._g, "_time_config", None)
        if config is None:
            return f"<TimeAccessor: {NO_TIME}>"
        times = _Times(self._g, config)
        if config.end is None:
            what = f"{config.start!r}, events"
        else:
            what = f"{config.start!r} to {config.end!r}, {config.span} spans"
        if times.kind == "datetime":
            zone = f" ({times.dtype.time_zone})" if times.aware else " (naive)"
        else:
            zone = ""
        strict = "strict" if config.span != "transit" else "non-strict"
        lines = [
            "Time",
            f"  edges:  {what} (journeys {strict} by default)",
            f"  type:   {times.kind}{zone}",
        ]
        if times.edges:
            lo = min(s for *_, s, _ in times.edges)
            ends = [e for *_, e in times.edges if e is not None]
            hi = max([s for *_, s, _ in times.edges] + ends)
            lines.append(f"  range:  {lo} to {hi}")
        n_open = sum(1 for *_, e in times.edges if e is None)
        timed = f"{len(times.edges)} timed edge{'s' if len(times.edges) != 1 else ''}"
        if n_open:
            timed += f" ({n_open} open)"
        lines.append(f"  counts: {timed}, {len(times.untimed)} untimed")
        if config.node_time is not None:
            lifetimes = times.lifetimes()
            declared = times._n_declared
            node_what = repr(config.node_time)
            if config.node_end is not None:
                node_what += f" to {config.node_end!r}"
            lines.append(
                f"  nodes:  lifetimes from {node_what} ({declared} declared, "
                f"{len(lifetimes) - declared} inferred)"
            )
        else:
            lines.append("  nodes:  lifetimes inferred from the edges")
        return "\n".join(lines)

    def untimed(self) -> list[int]:
        """
        The IDs of the edges that have no time.

        An edge whose start attribute is missing or null is untimed: it stays in the graph, and
        static methods see it, but no window, view or journey includes it.

        Returns
        -------
        list[int]
            The untimed edges' IDs, in increasing order.

        Examples
        --------
        One of these three edges has no time:

        ```{python}
        import warnings
        import polars as pl
        import edgecase as ec

        edges = pl.DataFrame({"from": ["A", "B", "C"], "to": ["B", "C", "A"], "t": [1, None, 3]})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # set_time() warns about the untimed edge
            g = ec.Graph(edges_df=edges).set_time("t")
        g.time.untimed()
        ```
        """
        return list(self._times().untimed)

    # Views

    def window(
        self,
        start=None,
        end=None,
        closed: Optional[str] = None,
        nodes: Optional[str] = None,
    ) -> "Graph":
        """
        The graph in a window of time.

        An event is in the window when its time is, and a span when it overlaps the window.
        The view is a new graph with the edges in the window, and it keeps their IDs, labels
        and attributes and the time configuration, so views nest and results from different
        windows join on `id`. Its step log starts empty.

        Parameters
        ----------
        start
            The window's start, or `None` for no lower bound. A `datetime`, a `date`, a string
            such as `"2024-03-01"` or `"2024-03-01T09:30"`, a `timedelta` or a number, as the
            graph's times are. On a graph with time-zone-aware datetimes, strings and dates are
            read in its zone.
        end
            The window's end, or `None` for no upper bound.
        closed
            Which bounds the window includes: `"left"` (the default, `[start, end)`),
            `"right"`, `"both"` or `"none"`, as in Polars.
        nodes
            Which nodes the view keeps: `"existing"` (the nodes whose lifetimes overlap the
            window, the default with `node_time=`), `"active"` (the endpoints of the view's
            edges, the default otherwise) or `"all"`. Without declared lifetimes, a node's
            lifetime starts at its first edge. A view always includes the endpoints of its
            edges.

        Returns
        -------
        Graph
            The view.

        Examples
        --------
        ```{python}
        import datetime as dt
        import polars as pl
        import edgecase as ec

        calls = pl.DataFrame({
            "from": ["A", "B", "B", "C"],
            "to": ["B", "C", "D", "D"],
            "day": [dt.date(2024, 1, 2), dt.date(2024, 1, 1), dt.date(2024, 1, 3),
                    dt.date(2024, 1, 4)],
        })
        g = ec.Graph(edges_df=calls, directed=True).set_time("day")
        jan_2_3 = g.time.window("2024-01-02", "2024-01-04")
        jan_2_3.get_edge_df(labels=True)
        ```

        With `nodes="all"`, the view keeps C, which had no call on those days:

        ```{python}
        g.time.window("2024-01-02", "2024-01-04", nodes="all").count_nodes()
        ```
        """
        times = self._times()
        if closed is None:
            closed = "left"
        elif closed not in _CLOSED:
            raise ValueError(
                f"closed= must be one of {', '.join(map(repr, _CLOSED))}, not {closed!r}"
            )
        lo, hi = times.bound(start, "start"), times.bound(end, "end")
        if lo is not None and hi is not None and hi < lo:
            raise ValueError("end= can't be before start=")
        return _view(times, lo, hi, closed, nodes)

    def until(self, t, nodes: Optional[str] = None) -> "Graph":
        """
        The graph up to a time, including that time: `window(None, t, closed="both")`.

        Parameters
        ----------
        t
            The time, as for `window()`.
        nodes
            Which nodes the view keeps, as for `window()`.

        Returns
        -------
        Graph
            The view.

        Examples
        --------
        ```{python}
        import polars as pl
        import edgecase as ec

        edges = pl.DataFrame({"from": ["A", "B", "C"], "to": ["B", "C", "D"], "t": [1, 2, 3]})
        g = ec.Graph(edges_df=edges).set_time("t")
        g.time.until(2).count_edges()
        ```
        """
        return self.window(None, t, closed="both", nodes=nodes)

    def at(self, t, nodes: Optional[str] = None) -> "Graph":
        """
        The graph at one time: the events at `t` and the spans that contain it.

        A span `[s, e)` contains `t` when `s <= t < e`. This is `window(t, t, closed="both")`.

        Parameters
        ----------
        t
            The time, as for `window()`.
        nodes
            Which nodes the view keeps, as for `window()`.

        Returns
        -------
        Graph
            The view.

        Examples
        --------
        Three jobs, as spans from a start year to an end year (Cy's is current):

        ```{python}
        import polars as pl
        import edgecase as ec

        jobs = pl.DataFrame({
            "from": ["Ann", "Bo", "Cy"],
            "to": ["Acme", "Acme", "Bolt"],
            "since": [2015, 2019, 2021],
            "until": [2020, 2023, None],
        })
        g = ec.Graph(edges_df=jobs, directed=True).set_time("since", end="until")
        g.time.at(2020).get_edge_df(labels=True)
        ```

        Ann's job ended at the start of 2020, so only Bo was at Acme then.
        """
        return self.window(t, t, closed="both", nodes=nodes)

    def windows(
        self,
        every,
        period=None,
        start=None,
        end=None,
        offset=None,
        cumulative: bool = False,
        nodes: Optional[str] = None,
    ) -> "TimeWindows":
        """
        A sequence of windows of time, for a metric of each.

        The windows are described as in Polars' `group_by_dynamic()`: they start every
        `every`, last `period` and are aligned by truncating the earliest time to `every`, so
        `every="1mo"` starts them on the 1st. Each is half-open, `[start, end)`. Windows with no
        edges are kept, so the time axis has no gaps.

        Nothing is computed until the sequence is used: iterating gives `(start, end, Graph)`,
        and `.metrics()` gives a table of metrics.

        Parameters
        ----------
        every
            The step between window starts: a Polars duration string such as `"1h"`, `"1d"`,
            `"1w"` or `"1mo"`, or a `timedelta`, for times that are dates, datetimes or
            durations, and a number for numeric times. Calendar units (`mo`, `q` and `y`) are
            for dates and datetimes only.
        period
            Each window's length, as for `every=` (by default, `every`, so the windows tile time
            without overlapping).
        start
            The first window's start (by default, the earliest time, truncated to `every`).
        end
            The end of the range: the windows are those that start before it (by default, those
            that start no later than the latest time).
        offset
            A shift of the window starts, as for `every=` and possibly negative.
        cumulative
            If `True`, every window starts at the first window's start (an expanding window),
            and ends where the window of the plain sequence would.
        nodes
            Which nodes each view keeps, as for `window()`.

        Returns
        -------
        TimeWindows
            The sequence of windows.

        Examples
        --------
        ```{python}
        import datetime as dt
        import polars as pl
        import edgecase as ec

        calls = pl.DataFrame({
            "from": ["A", "B", "B", "C", "A"],
            "to": ["B", "C", "D", "D", "C"],
            "day": [dt.date(2024, 1, 2), dt.date(2024, 1, 1), dt.date(2024, 1, 3),
                    dt.date(2024, 1, 9), dt.date(2024, 1, 10)],
        })
        g = ec.Graph(edges_df=calls, directed=True).set_time("day")
        g.time.windows(every="1w").metrics("count_nodes", "count_edges")
        ```

        Weeks start on Mondays, so the first starts on 1 January 2024.
        """
        times = self._times()
        bounds = _window_bounds(times, every, period, start, end, offset, cumulative)
        return TimeWindows(self._g, times, bounds, nodes)

    # Journeys

    def earliest_arrival(
        self,
        source,
        start=None,
        deadline=None,
        strict: Optional[bool] = None,
        min_wait=None,
        max_wait=None,
    ) -> pl.DataFrame:
        """
        The earliest time each node can be reached from a source, by journeys that respect time.

        A journey is a sequence of edges, each starting where the previous one ended, crossed in
        time order. An event at `t` departs and arrives at `t`, and a transit span
        (`span="transit"`) departs at its start and arrives at its end. Between consecutive
        edges, the next departure must be after the last arrival (`strict=True`, the default for
        events) or no earlier than it (`strict=False`, the default for transit spans), and the
        wait between them at least `min_wait` and at most `max_wait`. On an undirected graph, an
        edge can be crossed either way.

        Parameters
        ----------
        source
            The node the journeys start from, as an ID or a label.
        start
            The earliest time a journey can leave the source (by default, any time).
        deadline
            The latest time a journey can arrive (by default, any time).
        strict
            Whether consecutive edges need strictly increasing times (by default, `True` for
            events and `False` for transit spans).
        min_wait
            The least time to wait between one arrival and the next departure.
        max_wait
            The most time to wait between one arrival and the next departure.

        Returns
        -------
        pl.DataFrame
            A row for each node that can be reached (the source included), in order of arrival:
            `id`, `label`, `arrival` (the earliest possible; for the source, `start`), `hops`
            and `via` (the ID of the journey's last edge; null for the source). Nodes that can't
            be reached have no row. Without `max_wait=`, the `via` edges form a tree: following
            them back from a node gives a journey that arrives there as early as possible, and
            `hops` is its length. With `max_wait=`, a journey can depend on arriving somewhere
            later than possible, so `hops` is the fewest among the earliest journeys to each node,
            and `path()` gives the journey.

        Raises
        ------
        NodeNotFoundError
            If the source isn't in the graph.
        NotImplementedError
            If the edges are presence spans, which journeys don't support yet.

        Examples
        --------
        ```{python}
        import datetime as dt
        import polars as pl
        import edgecase as ec

        calls = pl.DataFrame({
            "from": ["A", "B", "B", "C"],
            "to": ["B", "C", "D", "D"],
            "day": [dt.date(2024, 1, 2), dt.date(2024, 1, 1), dt.date(2024, 1, 3),
                    dt.date(2024, 1, 4)],
        })
        g = ec.Graph(edges_df=calls, directed=True).set_time("day")
        g.time.earliest_arrival("A")
        ```

        C can't be reached from A: B called C on the 1st, before A called B on the 2nd. Seen as
        a static graph, A reaches C in two steps:

        ```{python}
        g.shortest_path_length("A", "C")
        ```
        """
        times = self._times()
        src = self._g._resolve_node_id(source)
        search = _Journeys(times, src, start, deadline, strict, min_wait, max_wait)
        rows = sorted(search.rows.items(), key=lambda kv: (kv[1][0] is not None, kv[1], kv[0]))
        ids = [n for n, _ in rows]
        labels = [self._g.get_label_from_id(n) for n in ids]
        frame = pl.DataFrame(
            [
                pl.Series("id", ids, dtype=pl.Int64),
                pl.Series("label", labels, dtype=pl.Utf8),
                times.series("arrival", [r[0] for _, r in rows]),
                pl.Series("hops", [r[1] for _, r in rows], dtype=pl.Int64),
                pl.Series("via", [r[2] for _, r in rows], dtype=pl.Int64),
            ]
        )
        return frame

    def path(
        self,
        source,
        target,
        objective: str = "earliest",
        start=None,
        deadline=None,
        strict: Optional[bool] = None,
        min_wait=None,
        max_wait=None,
    ) -> pl.DataFrame:
        """
        One journey between two nodes that respects time.

        Journeys are defined as for `earliest_arrival()`. With `objective="earliest"`, the
        journey arrives as early as possible; among those, it takes the fewest edges that
        `earliest_arrival()` reports, and remaining ties are broken by edge ID, so the result is
        reproducible.

        Parameters
        ----------
        source
            The node the journey starts from, as an ID or a label.
        target
            The node it ends at.
        objective
            What the journey optimizes. Only `"earliest"` (the earliest arrival) is available so
            far; `"latest"`, `"fastest"` and `"fewest_hops"` are planned.
        start, deadline, strict, min_wait, max_wait
            As for `earliest_arrival()`.

        Returns
        -------
        pl.DataFrame
            A row for each edge of the journey, in order: `edge` (its ID), `source` and `target`
            (the IDs of the nodes it's crossed from and to), `departure` and `arrival`. With no
            journey (or with the source as the target), the frame has no rows.

        Examples
        --------
        Trains as transit spans, in minutes after 8:00, and the earliest journey from U to W
        with at least 3 minutes to change:

        ```{python}
        import polars as pl
        import edgecase as ec

        trains = pl.DataFrame({
            "from": ["U", "V", "V", "U"],
            "to": ["V", "W", "W", "W"],
            "dep": [0, 11, 14, 5],
            "arr": [10, 20, 22, 30],
        })
        g = ec.Graph(edges_df=trains, directed=True).set_time("dep", end="arr", span="transit")
        g.time.path("U", "W", min_wait=3)
        ```

        The train at 11 leaves only a minute to change, so the journey takes the one at 14.
        """
        if objective not in _OBJECTIVES:
            raise ValueError(
                f"objective= must be one of {', '.join(map(repr, _OBJECTIVES))}, not {objective!r}"
            )
        if objective != "earliest":
            raise NotImplementedError(f"objective={objective!r} isn't available yet")
        times = self._times()
        src = self._g._resolve_node_id(source)
        dst = self._g._resolve_node_id(target)
        search = _Journeys(times, src, start, deadline, strict, min_wait, max_wait)
        hops = search.journey(dst)
        return pl.DataFrame(
            [
                pl.Series("edge", [h[0] for h in hops], dtype=pl.Int64),
                pl.Series("source", [h[1] for h in hops], dtype=pl.Int64),
                pl.Series("target", [h[2] for h in hops], dtype=pl.Int64),
                times.series("departure", [h[3] for h in hops]),
                times.series("arrival", [h[4] for h in hops]),
            ]
        )


def _window_bounds(times: _Times, every, period, start, end, offset, cumulative) -> list:
    """The `(start, end, view start)` of each window of `windows()`."""
    kind = times.kind
    lo = times.bound(start, "start")
    hi = times.bound(end, "end")
    if lo is not None and hi is not None and hi < lo:
        raise ValueError("end= can't be before start=")
    starts = [s for *_, s, _ in times.edges]
    max_start = max(starts) if starts else None
    ends = [e for *_, s, e in times.edges if e is not None and e != s]
    max_end = max(ends) if ends else None

    def more(ws) -> bool:
        if hi is not None:
            return ws < hi
        if max_start is None:
            return False
        return ws <= max_start or (max_end is not None and ws < max_end)

    if lo is None and not starts:
        return []
    bounds = []
    if kind in ("date", "datetime"):
        dtype = times.dtype
        every_s = _polars_length(every, "every", kind)
        period_s = every_s if period is None else _polars_length(period, "period", kind)
        offset_s = None if offset is None else _polars_length(offset, "offset", kind, signed=True)
        if lo is None:
            t_min = min(starts)
            first = pl.Series([t_min], dtype=dtype).dt.truncate(every_s)[0]
            if offset_s is not None:
                first = _shift(first, offset_s, dtype)
            while first > t_min:
                first = _shift(first, _negate(every_s), dtype)
        else:
            first = lo if offset_s is None else _shift(lo, offset_s, dtype)
        window_starts, i, chunk = [], 0, 64
        while True:
            batch = _shifts(first, every_s, i, chunk, dtype)
            taken = [ws for ws in batch if more(ws)]
            window_starts.extend(taken)
            if len(taken) < len(batch):
                break
            i += chunk
            chunk *= 2
        if not window_starts:
            return []
        window_ends = pl.Series(window_starts, dtype=dtype).dt.offset_by(period_s).to_list()
    else:
        if kind == "duration":
            every_v = _fixed_length(every, "every") if isinstance(every, str) else every
            period_v = (
                every_v
                if period is None
                else _fixed_length(period, "period")
                if isinstance(period, str)
                else period
            )
            offset_v = _fixed_length(offset, "offset") if isinstance(offset, str) else offset
            zero, expected = dt.timedelta(0), (dt.timedelta,)
        else:
            every_v, period_v, offset_v = every, every if period is None else period, offset
            zero, expected = 0, (numbers.Real,)
        for name, value in (("every", every_v), ("period", period_v), ("offset", offset_v)):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, expected):
                what = "a timedelta or a duration string" if kind == "duration" else "a number"
                raise TypeError(f"{name}= must be {what}, not {type(value).__name__}")
            if name != "offset" and value <= zero:
                raise ValueError(f"{name}= must be positive")
        if lo is None:
            t_min = min(starts)
            first = (t_min // every_v) * every_v
            if offset_v is not None:
                first += offset_v
            while first > t_min:
                first -= every_v
        else:
            first = lo if offset_v is None else lo + offset_v
        window_starts, i = [], 0
        while more(first + i * every_v):
            window_starts.append(first + i * every_v)
            i += 1
        window_ends = [ws + period_v for ws in window_starts]
    for ws, we in zip(window_starts, window_ends):
        bounds.append((window_starts[0] if cumulative else ws, we))
    return bounds


class TimeWindows:
    """
    A sequence of windows of time over a graph, as `Graph.time.windows()` describes them.

    Nothing is computed until it's used. `len()` gives the number of windows, iterating gives
    `(start, end, Graph)` for each, and `metrics()` gives a table of metrics, a row per window.
    """

    def __init__(self, graph: "Graph", times: _Times, bounds: list, nodes: Optional[str]):
        if nodes is not None and nodes not in _NODES:
            raise ValueError(f"nodes= must be one of {', '.join(map(repr, _NODES))}, not {nodes!r}")
        self._g = graph
        self._times = times
        self._bounds = bounds
        self._nodes = nodes

    def __len__(self) -> int:
        return len(self._bounds)

    def __iter__(self) -> Iterator[tuple[Any, Any, "Graph"]]:
        for ws, we in self._bounds:
            yield ws, we, _view(self._times, ws, we, "left", self._nodes)

    def __repr__(self) -> str:
        n = len(self._bounds)
        if not n:
            return "<TimeWindows: no windows>"
        first, last = self._bounds[0], self._bounds[-1]
        return f"<TimeWindows: {n} window{'s' if n != 1 else ''}, {first[0]} to {last[1]}>"

    def metrics(self, *metrics, errors: str = "null", **named) -> pl.DataFrame:
        """
        A metric of each window's graph, as a table with a row per window.

        Parameters
        ----------
        *metrics
            Each metric: the name of a `Graph` method that takes no arguments and returns a
            scalar (`"density"`, `"transitivity"`, `"count_nodes"`, `"count_edges"`,
            `"diameter"`, `"is_connected"`, ...), or a function that takes a `Graph` and returns
            a scalar, whose name becomes the column's.
        errors
            What to do when a metric fails on a window (a diameter of a disconnected graph, a
            metric of an empty one): `"null"` (the default) gives a null there, and `"raise"`
            raises the error.
        **named
            Metrics as `name=metric`, for a column of that name.

        Returns
        -------
        pl.DataFrame
            The windows' `start` and `end`, then a column per metric, in the order given.

        Examples
        --------
        ```{python}
        import polars as pl
        import edgecase as ec

        edges = pl.DataFrame({
            "from": ["A", "B", "C", "A", "B"],
            "to": ["B", "C", "A", "D", "D"],
            "t": [1, 2, 3, 12, 14],
        })
        g = ec.Graph(edges_df=edges).set_time("t")
        g.time.windows(every=10).metrics(
            "count_edges",
            "transitivity",
            largest_share=lambda sub: sub.largest_component_size() / sub.count_nodes(),
        )
        ```
        """
        from edgecase.graph import Graph

        if errors not in ("null", "raise"):
            raise ValueError(f"errors= must be 'null' or 'raise', not {errors!r}")
        columns: list[tuple[str, Callable]] = []
        for metric in metrics:
            if isinstance(metric, str):
                if metric.startswith("_") or not callable(getattr(Graph, metric, None)):
                    raise ValueError(f"{metric!r} isn't a Graph method")
                columns.append((metric, _method(metric)))
            elif callable(metric):
                name = getattr(metric, "__name__", None)
                if not name or name == "<lambda>":
                    raise ValueError("give a lambda a column name, as name=lambda sub: ...")
                columns.append((name, metric))
            else:
                raise TypeError(
                    f"a metric must be a method name or a function, not {type(metric).__name__}"
                )
        for name, metric in named.items():
            if isinstance(metric, str):
                if metric.startswith("_") or not callable(getattr(Graph, metric, None)):
                    raise ValueError(f"{metric!r} isn't a Graph method")
                metric = _method(metric)
            elif not callable(metric):
                raise TypeError(
                    f"a metric must be a method name or a function, not {type(metric).__name__}"
                )
            columns.append((name, metric))
        names = [name for name, _ in columns]
        for name in names:
            if name in ("start", "end") or names.count(name) > 1:
                raise ValueError(f"the column name {name!r} is used twice")
        values = {name: [] for name in names}
        starts, ends = [], []
        for ws, we, sub in self:
            starts.append(ws)
            ends.append(we)
            for name, metric in columns:
                try:
                    value = metric(sub)
                except Exception:
                    if errors == "raise":
                        raise
                    value = None
                values[name].append(value)
        frame = [self._times.series("start", starts), self._times.series("end", ends)]
        frame += [pl.Series(name, values[name], strict=False) for name in names]
        return pl.DataFrame(frame)


def _method(name: str) -> Callable:
    def call(sub):
        return getattr(sub, name)()

    return call
