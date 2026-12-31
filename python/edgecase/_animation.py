"""The players of time: `Graph.time.play()`, a frame for each window of time, and
`Graph.time.play_arrival()`, a frame for each moment a journey from a source first reaches nodes.
They're drawn by the step player (`svg_renderer.render_steps()`), with the frames built here in
place of a replay of steps: the nodes in one place throughout, a line for each pair of nodes as
wide as its count of edges, and tooltips with the times."""

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from edgecase._time_tips import lifetimes_and_text
from edgecase._windows_plot import _title
from edgecase.svg_renderer import _Replay, render_steps

# The fields of a frame, which are packed as what changed since the frame before (see
# `svg_renderer._UNPACK_FRAMES_JS`): sets of labels or of pairs, and dicts
_SETS = ("nodes", "edges", "idle", "fresh", "reached", "hops")
_DICTS = ("pairs",)
FIELDS = {"": [*_SETS, *_DICTS]}


@dataclass
class TimeFrames:
    """What `render_steps()` draws in place of a replay: the graph over all the frames, by
    label (`replay`), the frames, packed, the counter's word for one (`unit`), the fields that
    are packed, and `meta`, what the page's `TIME` holds: the mode, the most edges of a pair in
    any frame, the nodes' lifetimes, the times as text that the frames' pairs refer to, and for
    a journey, when each node is reached and the hops that reach them."""

    replay: _Replay
    steps: List[Dict[str, Any]]
    unit: str
    meta: Dict[str, Any]
    fields: Dict[str, List[str]]


def _plural(count: int, word: str) -> str:
    return f"{count:,} {word}{'' if count == 1 else 's'}"


def _names(graph: Any, ids: List[int]) -> Dict[int, str]:
    """What each node is drawn and keyed by: its label, or where nodes share it, the label with
    the node's ID."""
    labels = graph._graph.get_all_labels()
    names = {n: str(labels.get(n) if labels.get(n) is not None else n) for n in ids}
    seen: Dict[str, int] = {}
    for name in names.values():
        seen[name] = seen.get(name, 0) + 1
    return {n: name if seen[name] == 1 else f"{name} ({n})" for n, name in names.items()}


def _pair(directed: bool, a: str, b: str) -> Tuple[str, str]:
    return (a, b) if directed or a <= b else (b, a)


def _pack(frames: List[Dict[str, Any]]) -> None:
    """Each frame's fields as what changed since the frame before, the first frame's whole."""
    last: Dict[str, Any] = {}
    for frame in frames:
        ops: Dict[str, list] = {}
        for f in _SETS:
            now = frame.pop(f, [])
            if f not in last:
                ops[f] = ["=", now]
            else:
                was = {tuple(x) if isinstance(x, list) else x for x in last[f]}
                keys = {tuple(x) if isinstance(x, list) else x for x in now}
                if was != keys:
                    added = [x for x in now if (tuple(x) if isinstance(x, list) else x) not in was]
                    gone = [list(x) if isinstance(x, tuple) else x for x in sorted(was - keys)]
                    ops[f] = ["s", added, gone]
            last[f] = now
        for f in _DICTS:
            now = frame.pop(f, {})
            if f not in last:
                ops[f] = ["=", now]
            else:
                # Keys whose values changed; those no longer in the frame keep theirs, as their
                # pairs aren't drawn
                changed = {k: v for k, v in now.items() if last[f].get(k) != v}
                if changed:
                    ops[f] = ["d", changed]
                now = {**last[f], **now}
            last[f] = now
        frame["~"] = ops


class _Texts:
    """The times that the frames' pairs refer to, each kept once, by its place."""

    def __init__(self) -> None:
        self.list: List[str] = []
        self.index: Dict[str, int] = {}

    def __call__(self, text: str) -> int:
        if text not in self.index:
            self.index[text] = len(self.list)
            self.list.append(text)
        return self.index[text]


def _edge_times(graph: Any, times: Any, text: Any) -> Dict[int, Tuple[Any, str]]:
    """Each timed edge's start (for ordering) and its time as text: an event's time, or a span's
    start and end."""
    found = {}
    for eid, _, _, s, e in times.edges:
        shown = text.edge(s, e)
        found[eid] = (
            s,
            shown["time"] if "time" in shown else f"{shown['start']} to {shown['end']}",
        )
    return found


def _pairs(
    directed: bool,
    names: Dict[int, str],
    rows: List[Tuple[int, int, int]],
    edge_times: Dict[int, Tuple[Any, str]],
    texts: _Texts,
) -> Dict[str, list]:
    """The pairs of nodes of edges `rows` (`(id, source, target)`), keyed as the page has them,
    `"source\\0target"`, each with its count of edges and the places in `texts` of the times of
    its first and last edges, or -1 for an untimed one, which comes before the timed ones."""
    by_pair: Dict[Tuple[str, str], list] = {}
    for eid, u, v in rows:
        by_pair.setdefault(_pair(directed, names[u], names[v]), []).append(eid)
    out = {}
    for (a, b), eids in by_pair.items():
        timed = sorted((edge_times[e] for e in eids if e in edge_times), key=lambda t: t[0])
        # An untimed edge's place is -1
        first = -1 if len(timed) < len(eids) else texts(timed[0][1])
        last = texts(timed[-1][1]) if timed else -1
        out[f"{a}\0{b}"] = [len(eids), first, last]
    return out


def _replay(graph: Any, names: Dict[int, str], nodes: set, pairs: set) -> _Replay:
    """The graph over all the frames, as `render_steps()` lays it out: the nodes `nodes` (by
    ID), and the pairs, by their nodes' names."""
    id_to_label = {str(n): names[n] for n in nodes}
    label_to_id = {name: key for key, name in id_to_label.items()}
    return _Replay(
        [], [], [], [], [], [], set(id_to_label.values()), set(pairs), id_to_label, label_to_id
    )


def _check_frames(count: int, max_frames: int, fix: str) -> None:
    if isinstance(max_frames, bool) or not isinstance(max_frames, int):
        raise TypeError(f"max_frames= must be a whole number, not {type(max_frames).__name__}")
    if max_frames < 1:
        raise ValueError("max_frames= must be at least 1")
    if count > max_frames:
        raise ValueError(
            f"There would be {count:,} frames, more than max_frames={max_frames}; {fix}, or "
            "raise max_frames="
        )


def play_windows(windows: Any, max_frames: int = 200, **draw: Any) -> Any:
    """The `StepPlayer` of `Graph.time.play()`: a frame for each of `windows` (a `TimeWindows`),
    drawn with `draw`, the arguments of `render_steps()`."""
    _check_frames(
        len(windows),
        max_frames,
        "make the windows longer with every=, or choose a range with start= and end=",
    )
    if not len(windows):
        raise ValueError("There are no windows to play: end= is at or before start=")
    graph, times = windows._g, windows._times
    directed = graph.is_directed()
    lives, _, text = lifetimes_and_text(graph, times)
    edge_times = _edge_times(graph, times, text)

    # Each window's nodes and edges
    shown = []
    for start, end, view in windows:
        nodes = set(view.get_node_ids(limit=None))
        rows = view.get_edge_df().select("id", "source", "target").rows()
        shown.append((start, end, nodes, rows))
    every = set().union(*(w[2] for w in shown)) if shown else set()
    names = _names(graph, sorted(every))

    texts = _Texts()
    frames: List[Dict[str, Any]] = []
    union: set = set()
    seen: set = set()
    most = 1
    for (start, end, nodes, rows), key in zip(shown, windows._keys()):
        pairs = _pairs(directed, names, rows, edge_times, texts)
        busy = {n for _, u, v in rows for n in (u, v)}
        fresh = sorted(names[n] for n in nodes - seen)
        seen |= nodes
        edges = [k.split("\0") for k in pairs]
        union.update(map(tuple, edges))
        most = max([most, *(p[0] for p in pairs.values())])
        title = _title(times.kind, start, end)
        if windows._cumulative:
            from edgecase._windows_plot import _bound_text

            title = f"to {_bound_text(key)}"
        if rows:
            narration = (
                f"{_plural(len(rows), 'edge')} between {_plural(len(pairs), 'pair')} of nodes"
            )
        else:
            narration = "No edges"
        if fresh and frames:
            narration += f", {_plural(len(fresh), 'node')} new"
        idle = sorted(names[n] for n in nodes - busy)
        if idle:
            narration += f"; {_plural(len(idle), 'node')} without edges"
        frames.append(
            {
                "kind": "window",
                "method": "",
                "code": "",
                "title": title,
                "narration": narration,
                "nodes": sorted(names[n] for n in nodes),
                "edges": sorted(edges),
                "idle": idle,
                "fresh": fresh if frames else [],
                "pairs": pairs,
            }
        )
    _pack(frames)
    meta = {
        "mode": "windows",
        "most": most,
        "life": {names[n]: text.lifetime(spans) for n, spans in lives.items() if n in names},
        "times": texts.list,
    }
    found = TimeFrames(_replay(graph, names, every, union), frames, "Window", meta, FIELDS)
    return render_steps(graph, [], layout_mode="stable", time_frames=found, **draw)


def play_journey(
    graph: Any,
    times: Any,
    source: int,
    start: Any,
    found: Tuple[list, list, list, list],
    max_frames: int = 200,
    **draw: Any,
) -> Any:
    """The `StepPlayer` of `Graph.time.play_arrival()`: the whole graph, and a frame for each
    moment that the journeys from `source`, leaving at `start` (as stored, or None), first reach
    nodes, drawn with `draw`, the arguments of `render_steps()`. `found` is what the Rust graph
    finds: the nodes reached, their arrivals (as values; a stage as its position), hops and the
    edges that reach them."""
    ids_found, arrivals, hop_counts, via = found
    # By arrival, those reached from the beginning (with a null arrival) first
    rows = sorted(
        zip(ids_found, arrivals, hop_counts, via),
        key=lambda r: (r[1] is not None, r[1] if r[1] is not None else 0),
    )
    moments: List[Any] = []
    for row in rows:
        if not moments or moments[-1] != row[1]:
            moments.append(row[1])
    _check_frames(
        len(moments) + 1,
        max_frames,
        "end the journeys sooner with deadline=, or start them later with start=",
    )
    directed = graph.is_directed()
    ids = graph.get_node_ids(limit=None)
    names = _names(graph, ids)
    lives, _, text = lifetimes_and_text(graph, times, [start, *arrivals])
    edge_times = _edge_times(graph, times, text)
    texts = _Texts()
    every = graph.get_edge_df().select("id", "source", "target").rows()
    pairs = _pairs(directed, names, every, edge_times, texts)
    ends = {eid: (u, v) for eid, u, v in every}
    edges = sorted(k.split("\0") for k in pairs)
    nodes = sorted(names.values())

    def when(at: Any) -> str:
        return "From the beginning" if at is None else text(at)

    src = names[source]
    reach = {src: [0, "the source" + ("" if start is None else f", leaving at {text(start)}")]}
    hop_text: Dict[str, str] = {}
    reached = [src]
    hops: List[list] = []
    frames: List[Dict[str, Any]] = [
        {
            "kind": "arrival",
            "method": "",
            "code": "",
            "title": src if start is None else f"{src}, {text(start)}",
            "narration": f"Leaving {src}" + ("" if start is None else f" at {text(start)}"),
            "nodes": nodes,
            "edges": edges,
            "reached": [src],
            "fresh": [src],
            "hops": [],
            "pairs": pairs,
        }
    ]
    by_moment: Dict[Any, list] = {}
    for row in rows:
        by_moment.setdefault(row[1], []).append(row)
    for k, at in enumerate(moments, start=1):
        fresh = []
        for nid, _, count, edge in by_moment[at]:
            name = names[nid]
            fresh.append(name)
            moment = "from the beginning" if at is None else f"at {text(at)}"
            reach[name] = [k, f"reached {moment}, after {_plural(count, 'hop')}"]
            if edge is not None and edge in ends:
                u, v = ends[edge]
                pair = _pair(directed, names[u], names[v])
                key = f"{pair[0]}\0{pair[1]}"
                if key not in hop_text:
                    hops.append(list(pair))
                    hop_text[key] = f"the hop that reaches {name}"
        reached = reached + fresh
        if len(fresh) == 1:
            news = f"{fresh[0]} reached"
        else:
            shown = ", ".join(fresh[:4]) + (
                f" and {len(fresh) - 4:,} more" if len(fresh) > 4 else ""
            )
            news = f"{len(fresh):,} nodes reached: {shown}"
        so_far = " so far" if k < len(moments) else ""
        narration = f"{'From the beginning' if at is None else f'At {text(at)}'}: {news} ({len(reached):,} of {len(nodes):,}{so_far})"
        frames.append(
            {
                "kind": "arrival",
                "method": "",
                "code": "",
                "title": when(at),
                "narration": narration,
                "nodes": nodes,
                "edges": edges,
                "reached": sorted(reached),
                "fresh": sorted(fresh),
                "hops": sorted(hops),
                "pairs": pairs,
            }
        )
    left = len(nodes) - len(reached)
    if left:
        frames[-1]["narration"] += f"; {_plural(left, 'node')} never reached"
    _pack(frames)
    meta = {
        "mode": "arrival",
        "most": max((p[0] for p in pairs.values()), default=1),
        "life": {names[n]: text.lifetime(spans) for n, spans in lives.items() if n in names},
        "times": texts.list,
        "reach": reach,
        "hops": hop_text,
    }
    union = {tuple(e) for e in edges}
    shown = TimeFrames(_replay(graph, names, set(ids), union), frames, "Frame", meta, FIELDS)
    return render_steps(graph, [], layout_mode="stable", time_frames=shown, **draw)
