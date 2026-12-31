"""How the tooltips of a temporal graph's drawings write its times: those of `plot()`, of the
timeline, and of the players of `Graph.time.play()` and `Graph.time.play_arrival()`."""

import datetime as dt
from typing import Any, Dict, Iterable, List, Optional, Tuple

# The datetime formats, from the coarsest, and the test that a time needs no finer one
_DATETIME_FORMATS = (
    ("%Y-%m-%d", lambda v: (v.hour, v.minute, v.second, v.microsecond) == (0, 0, 0, 0)),
    ("%Y-%m-%d %H:%M", lambda v: (v.second, v.microsecond) == (0, 0)),
    ("%Y-%m-%d %H:%M:%S", lambda v: v.microsecond == 0),
    ("ms", lambda v: v.microsecond % 1000 == 0),
    ("%Y-%m-%d %H:%M:%S.%f", lambda v: True),
)


class _TimeText:
    """
    The times of a graph (its `temporal._Times`) as text: a stage by its label, a length of time
    as `"1d12h"`, a number as it is, a date as such, and a datetime in the graph's time zone,
    without its offset, at the one precision that all the graph's times need: their date, where
    they're all midnights, or else to the minute, the second, the millisecond or the
    microsecond. `more` are other times that the precision must suit, as values.
    """

    def __init__(self, times: Any, more: Iterable[Any] = ()):
        self.kind = times.kind
        self.stages = list(times.order) if times.kind == "ordinal" else None
        self.end_step = times.end_step
        self.spans = times.config.end is not None
        self.format = None
        if self.kind == "datetime":
            values = [v for *_, s, e in times.edges for v in (s, e) if v is not None]
            values += [v for v in more if isinstance(v, dt.datetime)]
            self.format = next(f for f, fits in _DATETIME_FORMATS if all(map(fits, values)))

    def __call__(self, value: Any) -> str:
        """A time as the graph stores it (a stage as its position) as text."""
        if self.stages is not None:
            return str(self.stages[value])
        if self.kind == "duration":
            from edgecase._timeline import _length_label

            return _length_label(value / dt.timedelta(microseconds=1))
        if self.kind == "datetime" and isinstance(value, dt.datetime):
            if self.format == "ms":
                return f"{value:%Y-%m-%d %H:%M:%S}.{value.microsecond // 1000:03d}"
            return value.strftime(self.format)
        if isinstance(value, dt.date):
            return value.isoformat()
        if isinstance(value, float):
            return str(int(value)) if value.is_integer() else repr(value)
        return str(value)

    def end(self, value: Any) -> str:
        """A span's end, as stored (past an inclusive end), as given, or `"open"`."""
        return "open" if value is None else self(value - self.end_step)

    def edge(self, start: Any, end: Any) -> Dict[str, str]:
        """An edge's `"time"`, or a span's `"start"` and `"end"`."""
        if self.spans and end != start:
            return {"start": self(start), "end": self.end(end)}
        return {"time": self(start)}

    def lifetime(self, spans: List[Tuple[Any, Any, bool]]) -> str:
        """A node's lifetimes (see `_timeline._lifetimes()`), as `"3 to 9"`, `"the beginning to
        open"` or `"4 to 7, inferred"`, those with gaps between them joined by `"; "`."""
        texts = []
        for s, e, inferred in spans:
            a = "the beginning" if s is None else self(s)
            if e is None:
                b = "open"
            else:
                b = self(e - 1 if self.stages is not None else e)
            texts.append(f"{a} to {b}" + (", inferred" if inferred else ""))
        return "; ".join(texts)


def lifetimes_and_text(
    graph: Any, times: Any, more: Iterable[Any] = ()
) -> Tuple[Dict[int, list], Dict[int, str], Any]:
    """The nodes' lifetimes and labels (see `_timeline._lifetimes()`), and the `_TimeText` of
    the graph's times, theirs and `more`."""
    from edgecase._timeline import _lifetimes

    lives, labels = _lifetimes(graph, times)
    more = [*more, *(v for spans in lives.values() for s, e, _ in spans for v in (s, e))]
    return lives, labels, _TimeText(times, more)


def plot_tips(graph: Any) -> Optional[Tuple[Dict[int, dict], Dict[int, dict]]]:
    """What the tooltips of `plot()` of a temporal `graph` show of its times, by node and by edge
    ID (see `SceneBuilder.tip_over()`), or None for a graph without time: each timed edge's
    time, or its span's start and end (`"open"` for an open one), written out in place of the
    attributes that hold them, and each node's `"lifetime"`, with its declared start and end
    written out the same way. Untimed edges have nothing more."""
    if graph._graph._time_config() is None:
        return None
    times = graph.time._times()
    config = times.config
    lives, _, text = lifetimes_and_text(graph, times)
    nodes: Dict[int, dict] = {}
    for nid, spans in lives.items():
        tip = {}
        if len(spans) == 1 and not spans[0][2] and text.stages is None:
            # A lifetime declared by the nodes' attributes, which show it as it's written here
            s, e, _ = spans[0]
            if config.node_time is not None and s is not None:
                tip[config.node_time] = text(s)
            if config.node_end is not None and e is not None:
                tip[config.node_end] = text(e)
        tip["lifetime"] = text.lifetime(spans)
        nodes[nid] = tip
    edges: Dict[int, dict] = {}
    for eid, _, _, s, e in times.edges:
        if config.edge_time_from is not None:
            # Dated by their nodes, with no attribute of their own
            edges[eid] = {"time": text(s)}
        elif text.spans:
            edges[eid] = {config.start: text(s), config.end: text.end(e)}
        else:
            edges[eid] = {config.start: text(s)}
    return nodes, edges
