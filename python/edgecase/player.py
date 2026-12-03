"""The players at scale: their frames for the viewer.

The players (`play()`, `plot_traversal()` and `record_traversal().plot()`) draw every node and edge
in SVG, which a browser can redraw only up to a few thousand elements. The viewer draws far more,
and this module gives it a player's frames in the form it needs: every node and edge the frames
ever show, in one list each (the viewer lays them out once, so nothing moves between frames); for
each frame, a state for each node and edge, a byte standing for how it's drawn (the payload's
`styles` say how); and what the panel shows of each frame.

The states go frame by frame as what changed since the frame before: the positions and new states
of the nodes and edges that changed (nodes first, then edges, in one run of N + E). Now and then
a frame comes whole (a keyframe), so that the viewer can go straight to any frame, from the
keyframe before it through the changes since: whenever the changes since the last keyframe come
to more than a whole frame would. A frame is the bytes of its kind (0 for whole, 1 for changes)
and then, whole, (run length, state) pairs over the nodes and edges, or, as changes, (gap, state)
pairs, the gap being how many unchanged nodes and edges come before the next change. The numbers
are unsigned LEB128 varints, and each frame is base64.

A replay of more than `max_frames` frames shows some frames for runs of consecutive ones, each in
the state of its run's last frame, and says so (see `_runs()`).
"""

import base64
import functools
import json
import math
import warnings
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from edgecase import svg_renderer
from edgecase.svg_renderer import (
    ACCENT_COLOR,
    DARK,
    DEFAULT_NODE_COLOR,
    FONT_FAMILY,
    LAYOUTS,
    LIGHT,
    MUTED_NODE_COLOR,
    NOTEBOOK_BYTES_MAX,
    PLOT_BYTES_MAX,
    _check_style,
    _Colors,
    _graph_edges,
    _least_svg_bytes,
    _mix,
    _pack_step_frames,
    _panel_style,
    _random_layout,
    _replay,
    _runtime_js,
    _step_frames,
    _stored_layout,
    _traversal_frames,
    _user_stacklevel,
    _viewer_html,
    build_scene,
    render_steps,
    render_traversal,
    render_traversal_chain,
)

MAX_FRAMES = 500

# The nodes' states. Each player draws them as its `styles` say; the codes are shared where the
# players mean the same.
N_HIDDEN = 0
N_DEFAULT = 1
N_REMOVED = 2
N_CURRENT = 3
N_VISITED = 4
N_FRONTIER = 5
N_UNVISITED = 6
N_ACCENT = 7
N_SOFT = 8
N_MUTED = 9
N_ADDED = 10
N_SELECTED = 11
N_DIM = 12
N_MUTATED = 13
N_GROUP_FADED = 14  # not in the groups of a step that groups nodes
N_METRIC_FADED = 15  # without a value, in a step that gives nodes values
N_GROUP = 16  # to 25: in a group, by the group's color
N_PREV = 26  # selected the step before (the chain player)
N_SELECTED_PREV = 27
N_RELATED = 28  # at an end of a selected edge (the chain player)
N_METRIC = 128  # to 255: a value, at t = (state - 128) / 127 of the way from the least to the most

# The edges' states
E_HIDDEN = 0
E_DEFAULT = 1
E_REMOVED = 2
E_CURRENT = 3
E_TREE = 4
E_OTHER = 5  # of a traversal (or the chain player's), neither its current edge nor a tree edge
E_VISITED = 6  # between visited nodes, not a tree edge (plot_traversal())
E_HL_FADED = 7
E_SOFT = 8
E_ACCENT = 9
E_ADDED = 10
E_SELECTED = 11
E_DIM = 12
E_BETWEEN = 13  # between selected nodes
E_MUTATED = 14
E_MUTATED_ALL = 15  # in a step that changes an attribute of every edge
E_METRIC_FADED = 16
E_PREV = 17
E_RELATED = 18  # at a selected node (the chain player)
E_METRIC = 128

_GROUP_COLORS = (
    "#2563eb",
    "#f59e0b",
    "#10b981",
    "#ef4444",
    "#8b5cf6",
    "#ec4899",
    "#14b8a6",
    "#a16207",
    "#64748b",
    "#84cc16",
)
# The ramp for values, from the least to the most, in the light theme and in the dark
_METRIC_ENDS = (((203, 213, 225), (51, 65, 85)), ((37, 99, 235), (96, 165, 250)))

# The timeline's colors, by the kind of step
_TIMELINE_COLORS = {
    "init": ("#64748b", "#94a3b8"),
    "done": ("#64748b", "#94a3b8"),
    "build_nodes": "#22c55e",
    "build_edges": "#22c55e",
    "remove": "#ef4444",
    "mutate": "#f59e0b",
    "select": ("#7c3aed", "#a78bfa"),
    "traverse": "#3b82f6",
    "transform": "#06b6d4",
    "generate": "#06b6d4",
    "annotate": ("#9ca3af", "#6b7280"),
    "query": "#8b5cf6",
    "metric": "#8b5cf6",
    "": "#6b7280",
}


def _pair(color) -> List[str]:
    """A color as [light, dark]."""
    return list(color) if isinstance(color, tuple) else [color, color]


def _hex(rgb) -> str:
    return "#" + "".join(f"{c:02x}" for c in rgb)


def _node_style(fill, opacity=1.0, label=1.0, **rest) -> Dict[str, Any]:
    style = {"fill": _pair(fill), "opacity": opacity, "label": label}
    for key, value in rest.items():
        style[key] = _pair(value) if key in ("stroke", "label_fill") else value
    return style


def _edge_style(color, opacity=1.0, width=1.0, **rest) -> Dict[str, Any]:
    style = {"color": _pair(color), "opacity": opacity, "width": width}
    for key, value in rest.items():
        style[key] = _pair(value) if key == "arrow" else value
    return style


def _glow(color, alpha) -> list:
    return [_pair(color), alpha]


def _steps_styles() -> Dict[str, Dict]:
    """How `play()`'s player draws each state.

    Node styles have a `fill`, an `opacity` and a `label` opacity, and may have an `r` (a factor
    of the node size), a `stroke` (an outline), a `glow` ([color, alpha]), a `ring` ([color,
    opacity], a dashed circle around the node), a `label_fill` and an `order` (the opacity of the
    node's number in the visit order). Edge styles have a `color`, an `opacity` and a `width` (a
    factor of the edge width), and may have a `min_width`, a `dash`, a `glow`, an `arrow` (the
    color of the arrowhead, when not the edge's) and a `line` (the opacity of the line, but not of
    its arrowhead, times `opacity`). Colors are [light, dark]. A label without a `label_fill` is in
    the theme's color for labels, and an edge without a `line` is drawn at its full `opacity`.
    """
    default = (DEFAULT_NODE_COLOR, "#60a5fa")
    sel = ("#7c3aed", "#a78bfa")
    add, rm, mut = "#22c55e", "#ef4444", "#f59e0b"
    current, tree = ("#2563eb", "#3b82f6"), ("#2563eb", "#60a5fa")
    soft = (_mix(ACCENT_COLOR[0], LIGHT.bg, 0.7), _mix(ACCENT_COLOR[1], DARK.bg, 0.7))
    edge = (LIGHT.edge_color, DARK.edge_color)
    nodes = {
        N_HIDDEN: _node_style(default, 0.0, 0.0),
        N_DEFAULT: _node_style(default),
        N_REMOVED: _node_style(rm, 0.35, 0.4, glow=_glow(rm, 0.6), label_fill=rm),
        N_CURRENT: _node_style(current, r=1.4, order=1.0),
        N_VISITED: _node_style(default, order=0.85),
        N_FRONTIER: _node_style(("#93c5fd", "#60a5fa")),
        N_UNVISITED: _node_style(("#d1d5db", "#4b5563"), 0.4, 0.3),
        N_ACCENT: _node_style(ACCENT_COLOR, r=1.15),
        N_SOFT: _node_style(soft, stroke=ACCENT_COLOR),
        N_MUTED: _node_style(MUTED_NODE_COLOR, label=0.45),
        N_ADDED: _node_style(add, glow=_glow(add, 0.6), label_fill=add),
        N_SELECTED: _node_style(sel, r=1.15, glow=_glow(sel, 0.5), label_fill=sel),
        N_DIM: _node_style(default, 0.35, 0.3),
        N_MUTATED: _node_style(default, stroke=mut),
        N_GROUP_FADED: _node_style(default, 0.3),
        N_METRIC_FADED: _node_style(default, 0.3, 0.3),
    }
    for k, color in enumerate(_GROUP_COLORS):
        nodes[N_GROUP + k] = _node_style(color)
    edges = {
        E_HIDDEN: _edge_style(edge, 0.0),
        E_DEFAULT: _edge_style(edge),
        E_REMOVED: _edge_style(rm, 0.4, 1.5, dash=[4, 3], glow=_glow(rm, 0.6)),
        E_CURRENT: _edge_style(current, 1.0, 3.0),
        E_TREE: _edge_style(tree, 0.7, 2.0),
        E_OTHER: _edge_style(edge, 0.15),
        E_HL_FADED: _edge_style(edge, 0.2),
        E_SOFT: _edge_style(ACCENT_COLOR, 0.55, 1.6),
        E_ACCENT: _edge_style(ACCENT_COLOR, 1.0, 2.5, line=0.9),
        E_ADDED: _edge_style(add, 1.0, 2.0, glow=_glow(add, 0.6)),
        E_SELECTED: _edge_style(sel, 1.0, 2.5, glow=_glow(sel, 0.5)),
        E_DIM: _edge_style(edge, 0.15),
        E_BETWEEN: _edge_style(sel, 1.0, 1.8),
        E_MUTATED: _edge_style(mut, 1.0, 2.0),
        E_MUTATED_ALL: _edge_style(mut, 1.0, 1.8),
        E_METRIC_FADED: _edge_style(edge, 0.3),
    }
    for style in edges.values():
        style.setdefault("line", 0.4)
    return {
        "nodes": {str(k): v for k, v in nodes.items()},
        "edges": {str(k): v for k, v in edges.items()},
        # States 128 to 255, t of the way from `from` to `to` (each channel rounded), with radii
        # and widths t of the way along theirs, at full opacity
        "metric": {
            "from": [_hex(c) for c in _METRIC_ENDS[0]],
            "to": [_hex(c) for c in _METRIC_ENDS[1]],
            "r": [0.8, 1.3],
            "width": [1.0, 4.0],
            "line": 0.4,
        },
    }


def _traversal_styles() -> Dict[str, Dict]:
    """How `plot_traversal()`'s player draws each state (see `_steps_styles()`)."""
    accent = ("#2563eb", "#60a5fa")
    edge = (LIGHT.edge_color, DARK.edge_color)
    nodes = {
        N_CURRENT: _node_style(
            ("#2563eb", "#3b82f6"), 1.0, 0.9, glow=_glow(accent, 0.5), order=1.0
        ),
        N_VISITED: _node_style(DEFAULT_NODE_COLOR, 1.0, 0.8, order=0.7),
        N_FRONTIER: _node_style(("#93c5fd", "#60a5fa"), 0.7, 0.6, ring=[_pair(accent), 0.7]),
        N_UNVISITED: _node_style(("#d1d5db", "#4b5563"), 0.4, 0.3),
    }
    edges = {
        E_CURRENT: _edge_style(("#1d4ed8", "#93c5fd"), 1.0, 3.5),
        E_TREE: _edge_style(accent, 0.7, 2.5),
        E_VISITED: _edge_style(("#cbd5e1", "#64748b"), 0.25, 1.0, dash=[4, 2]),
        E_OTHER: _edge_style(edge, [0.2, 0.35], 0.4, min_width=0.5),
    }
    return {
        "nodes": {str(k): v for k, v in nodes.items()},
        "edges": {str(k): v for k, v in edges.items()},
    }


def _chain_styles() -> Dict[str, Dict]:
    """How `record_traversal().plot()`'s player draws each state (see `_steps_styles()`)."""
    accent, prev = ("#2563eb", "#60a5fa"), ("#a5b4fc", "#818cf8")
    edge = (LIGHT.edge_color, DARK.edge_color)
    selected = _node_style(accent, glow=_glow(accent, 0.5))
    nodes = {
        N_UNVISITED: _node_style(("#d1d5db", "#4b5563"), 0.4, 0.3),
        N_PREV: _node_style(prev, 0.45, 0.6, ring=[_pair(prev), 0.5]),
        N_SELECTED: selected,
        N_SELECTED_PREV: {**selected, "ring": [_pair(prev), 0.5]},
        N_RELATED: _node_style(("#bfdbfe", "#93c5fd"), 0.7, 0.8, ring=[_pair(accent), 0.4]),
    }
    edges = {
        E_OTHER: _edge_style(edge, [0.12, 0.25]),
        E_RELATED: _edge_style(("#93c5fd", "#60a5fa"), 0.4, arrow=edge),
        E_PREV: _edge_style(prev, 0.3, arrow=edge),
        E_SELECTED: _edge_style(accent, 1.0, 2.5),
    }
    return {
        "nodes": {str(k): v for k, v in nodes.items()},
        "edges": {str(k): v for k, v in edges.items()},
    }


# The tooltips' words for the states, as the SVG players have them
_NODE_TIPS = {
    N_REMOVED: "Removed this step",
    N_CURRENT: "Current node",
    N_VISITED: "Visited",
    N_FRONTIER: "Frontier",
    N_UNVISITED: "Unvisited",
    N_ADDED: "Added this step",
    N_SELECTED: "Selected",
    N_MUTATED: "Mutated",
}
_EDGE_TIPS = {
    E_REMOVED: "Removed this step",
    E_CURRENT: "Current edge",
    E_TREE: "Tree edge",
    E_ADDED: "Added this step",
    E_SELECTED: "Selected",
    E_MUTATED: "Mutated",
    E_MUTATED_ALL: "Mutated",
}
# `plot_traversal()`'s and `record_traversal().plot()`'s, which the SVG players don't show
_TRAVERSAL_TIPS = {
    "nodes": {
        N_CURRENT: "Current node",
        N_VISITED: "Visited",
        N_FRONTIER: "Frontier",
        N_UNVISITED: "Unvisited",
    },
    "edges": {E_CURRENT: "Current edge", E_TREE: "Tree edge"},
}
_CHAIN_TIPS = {
    "nodes": {
        N_SELECTED: "Selected",
        N_PREV: "Selected the step before",
        N_SELECTED_PREV: "Selected, and the step before",
        N_RELATED: "At a selected edge",
    },
    "edges": {
        E_SELECTED: "Selected",
        E_PREV: "Selected the step before",
        E_RELATED: "At a selected node",
    },
}


# --- Runs of frames ----------------------------------------------------------------------------


def _check_budget(max_frames) -> int:
    if isinstance(max_frames, bool) or not isinstance(max_frames, int):
        raise TypeError(f"max_frames must be an integer, got {max_frames!r}")
    if max_frames < 2:
        raise ValueError(f"max_frames must be at least 2, got {max_frames}")
    return max_frames


def _even(a: int, b: int, k: int) -> List[Tuple[int, int]]:
    """Frames a to b (inclusive) in k runs, as even as can be."""
    n = b - a + 1
    starts = [a + (j * n) // k for j in range(k + 1)]
    return [(starts[j], starts[j + 1] - 1) for j in range(k)]


def _apportion(lengths: List[int], total: int) -> List[int]:
    """`total` shared out over runs of these lengths in proportion to them (by largest remainder),
    each getting at least one and at most its length."""
    whole = sum(lengths)
    quotas = [n * total / whole for n in lengths]
    shares = [min(n, max(1, int(q))) for n, q in zip(lengths, quotas)]
    while sum(shares) < total:
        k = max(
            (k for k in range(len(lengths)) if shares[k] < lengths[k]),
            key=lambda k: quotas[k] - shares[k],
        )
        shares[k] += 1
    while sum(shares) > total:
        k = min(
            (k for k in range(len(lengths)) if shares[k] > 1), key=lambda k: quotas[k] - shares[k]
        )
        shares[k] -= 1
    return shares


def _runs(groups: Sequence[Optional[int]], max_frames: int) -> List[Tuple[int, int]]:
    """The frames shown, as runs of frames [a, b] each shown as one, for frames in these groups
    (None for a frame of no group, such as a step without sub-steps).

    Every frame is shown when they number no more than `max_frames`. Otherwise, when there's room
    for every frame of no group and a frame for each group, those frames are shown and the groups
    (such as the frames of a traversal) share the rest of the room in proportion to their lengths,
    each in even runs of its frames; else the first frame is shown and the rest in even runs.
    """
    n = len(groups)
    if n <= max_frames:
        return [(i, i) for i in range(n)]
    runs: List[List] = []
    for i, g in enumerate(groups):
        if g is not None and runs and runs[-1][2] == g:
            runs[-1][1] = i
        else:
            runs.append([i, i, g])
    if len(runs) > max_frames:
        return [(0, 0)] + _even(1, n - 1, max_frames - 1)
    grouped = [r for r in runs if r[2] is not None]
    room = max_frames - (len(runs) - len(grouped))
    shares = iter(_apportion([b - a + 1 for a, b, _ in grouped], room))
    out: List[Tuple[int, int]] = []
    for a, b, g in runs:
        out += [(a, b)] if g is None else _even(a, b, next(shares))
    return out


# --- The states, as bytes ----------------------------------------------------------------------


def _varint_lengths(x: np.ndarray) -> np.ndarray:
    return 1 + (x >= 1 << 7) + (x >= 1 << 14) + (x >= 1 << 21) + (x >= 1 << 28)


def _pairs(x: np.ndarray, v: np.ndarray) -> bytes:
    """Each of x as a varint followed by the byte of v, one after another."""
    x = x.astype(np.int64)
    n = _varint_lengths(x)
    ends = np.cumsum(n + 1)
    starts = ends - n - 1
    out = np.empty(int(ends[-1]) if len(ends) else 0, np.uint8)
    for k in range(5):
        m = n > k
        if not m.any():
            break
        more = (n[m] > k + 1).astype(np.int64) << 7
        out[starts[m] + k] = ((x[m] >> (7 * k)) & 0x7F) | more
    out[ends - 1] = v
    return out.tobytes()


class _Frames:
    """The states of the frames shown, packed as whole frames or as the changes since the frame
    before, whichever the rule in this module's docstring picks."""

    def __init__(self):
        self.packed: List[str] = []
        self.keys: List[int] = []
        self.prev: Optional[np.ndarray] = None
        self.since = 0  # the bytes of the changes since the last keyframe

    def add(self, states: np.ndarray) -> None:
        # The size of each form, before making the one chosen
        starts = np.flatnonzero(np.r_[True, states[1:] != states[:-1]]) if len(states) else states
        lengths = np.diff(np.r_[starts, len(states)])
        whole = 1 + int(_varint_lengths(lengths).sum()) + len(starts)
        if self.prev is not None:
            changed = np.flatnonzero(self.prev != states)
            gaps = np.diff(changed, prepend=-1) - 1
            delta = 1 + int(_varint_lengths(gaps).sum()) + len(changed)
        if self.prev is None or self.since + delta > whole:
            self.keys.append(len(self.packed))
            data = b"\x00" + _pairs(lengths, states[starts])
            self.since = 0
        else:
            data = b"\x01" + _pairs(gaps, states[changed])
            self.since += delta
        self.packed.append(base64.b64encode(data).decode("ascii"))
        self.prev = states


def _varint(buf: bytes, pos: int) -> Tuple[int, int]:
    value = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        value |= (b & 0x7F) << shift
        shift += 7
        if b < 0x80:
            return value, pos


def decode_states(payload: Dict[str, Any]) -> List[np.ndarray]:
    """Each shown frame's states, nodes then edges, as the viewer reads them (for the tests)."""
    size = len(payload["nodes"]) + len(payload["edges"]) // 2
    out: List[np.ndarray] = []
    for packed in payload["states"]:
        buf = base64.b64decode(packed)
        pos = 1
        if buf[0] == 0:
            states = np.zeros(size, np.uint8)
            i = 0
            while pos < len(buf):
                run, pos = _varint(buf, pos)
                states[i : i + run] = buf[pos]
                pos += 1
                i += run
            if i != size:
                raise ValueError(f"a keyframe of {i} states, for {size} nodes and edges")
        else:
            states = out[-1].copy()
            i = -1
            while pos < len(buf):
                gap, pos = _varint(buf, pos)
                i += gap + 1
                states[i] = buf[pos]
                pos += 1
        out.append(states)
    return out


# --- Sets of nodes and edges, followed through the frames ----------------------------------------


class _Index:
    """Positions of nodes, by key, and of edges, by their ends (on undirected graphs, either way
    round, as the SVG players match them)."""

    def __init__(self, nodes: Sequence[str], edges: Sequence[Tuple[str, str]], both_ways: bool):
        self.nodes = {v: i for i, v in enumerate(nodes)}
        self.edges: Dict[Tuple[str, str], List[int]] = {}
        for i, (s, t) in enumerate(edges):
            self.edges.setdefault((s, t), []).append(i)
            if both_ways and s != t:
                self.edges.setdefault((t, s), []).append(i)
        self.n, self.m = len(nodes), len(edges)
        self.src = np.array([self.nodes[s] for s, _ in edges], np.int64)
        self.tgt = np.array([self.nodes[t] for _, t in edges], np.int64)

    def node_ids(self, labels: Iterable) -> np.ndarray:
        get = self.nodes.get
        return np.fromiter((i for i in map(get, labels) if i is not None), np.int64)

    def edge_ids(self, pairs: Iterable) -> np.ndarray:
        get = self.edges.get
        return np.fromiter((i for e in pairs for i in get((e[0], e[1]), ())), np.int64)


class _NodeSet:
    """A set of nodes, as the `"~"` ops of the frames change it."""

    def __init__(self, index: _Index):
        self.index = index
        self.mask = np.zeros(index.n, bool)

    def apply(self, op) -> None:
        kind = op[0]
        if kind == "=":
            self.mask[:] = False
            self.mask[self.index.node_ids(op[1])] = True
        elif kind == "+":
            self.mask[self.index.node_ids(op[1])] = True
        else:
            self.mask[self.index.node_ids(op[2])] = False
            self.mask[self.index.node_ids(op[1])] = True


class _EdgeSet:
    """A set of edges, by their ends, as the `"~"` ops change it, and which of the edges drawn
    are in it (more than one pair may stand for an edge drawn: both ways round, undirected)."""

    def __init__(self, index: _Index):
        self.index = index
        self.pairs: set = set()
        self.count = np.zeros(index.m, np.int32)

    def _add(self, pairs) -> None:
        for e in pairs:
            key = (e[0], e[1])
            if key not in self.pairs:
                self.pairs.add(key)
                for i in self.index.edges.get(key, ()):
                    self.count[i] += 1

    def apply(self, op) -> None:
        kind = op[0]
        if kind == "=":
            self.pairs = set()
            self.count[:] = 0
            self._add(op[1])
        elif kind == "+":
            self._add(op[1])
        else:
            for e in op[2]:
                key = (e[0], e[1])
                if key in self.pairs:
                    self.pairs.discard(key)
                    for i in self.index.edges.get(key, ()):
                        self.count[i] -= 1
            self._add(op[1])

    @property
    def mask(self) -> np.ndarray:
        return self.count > 0


class _Visits:
    """A traversal's visited nodes, frontier and tree edges, as the frames' ops change them."""

    def __init__(self, index: _Index):
        self.visited = _NodeSet(index)
        self.frontier = _NodeSet(index)
        self.tree = _EdgeSet(index)

    def apply(self, ops: Dict[str, list]) -> None:
        for name, target in (
            ("visited", self.visited),
            ("frontier", self.frontier),
            ("tree_edges", self.tree),
        ):
            if name in ops:
                target.apply(ops[name])


def _scaled(values: List[float], lo: float, hi: float) -> np.ndarray:
    """Values as states of the ramp, from lo to hi."""
    if hi == lo:
        hi = lo + 1
    t = (np.asarray(values, float) - lo) / (hi - lo)
    return (N_METRIC + np.rint(np.clip(t, 0, 1) * 127)).astype(np.uint8)


# --- The payloads --------------------------------------------------------------------------------


def _merged(
    frame_meta: Dict[str, Any], a: int, b: int, n: int, narrate: bool, held: Sequence[str] = ()
) -> Dict[str, Any]:
    """A shown frame's panel, for a run of frames a to b of n, after the notes of the run's
    other frames (`held`), which would be lost with them."""
    if a != b:
        frame_meta["span"] = [a, b]
        if narrate:
            said = " ".join([*held, frame_meta["narration"]])
            frame_meta["narration"] = f"Steps {a + 1:,}–{b + 1:,} of {n:,}, in one frame. {said}"
    return frame_meta


def _chips(d: Dict[str, Any]) -> List[List[str]]:
    """The chips under a step's code, what it added, removed, changed and selected, as the SVG
    player's `fillPanel()` writes them: [kind, text]."""
    chips = []

    def edge(e):
        return f"{e[0]} → {e[1]}"

    for key, kind, sign, noun in (
        ("na", "add", "+", "nodes"),
        ("ea", "add", "+", "edges"),
        ("nr", "rm", "−", "nodes"),
        ("er", "rm", "−", "edges"),
    ):
        items = d.get(key) or []
        if items:
            one = items[0] if noun == "nodes" else edge(items[0])
            chips.append([kind, f"{sign} {one if len(items) == 1 else f'{len(items)} {noun}'}"])
    for k, v in (d.get("ac") or {}).items():
        text = v if isinstance(v, str) else _js_json(v)
        if len(text) > 30:
            text = text[:27] + "…"
        chips.append(["attr", f"{k} = {text}"])
    sn, se = d.get("sn") or [], d.get("se") or []
    if sn:
        chips.append(["sel", "◉ " + (", ".join(sn) if len(sn) <= 4 else f"{len(sn)} nodes")])
    if se:
        text = ", ".join(map(edge, se)) if len(se) <= 2 else f"{len(se)} edges"
        chips.append(["sel", "◉ " + text])
    return chips


def _js_json(v) -> str:
    """A value as JavaScript's `JSON.stringify()` writes it."""
    import json

    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return json.dumps(v, separators=(",", ":"), ensure_ascii=False)


def _group_state(value, firsts: Dict[Any, int]) -> int:
    """A group's state: by its number, or, for groups not numbered, by when it first came."""
    if isinstance(value, int) and not isinstance(value, bool):
        return N_GROUP + value % len(_GROUP_COLORS)
    return N_GROUP + firsts.setdefault(value, len(firsts)) % len(_GROUP_COLORS)


# The most characters of a step's code that the panel gets, which shows it on one line: a step
# that adds a large graph's edges has them all in its code
CODE_MAX = 1_000


def _short_code(code: str) -> str:
    return code if len(code) <= CODE_MAX else code[: CODE_MAX - 1] + "…"


class _StepStates:
    """The states of `play()`'s frames, as its SVG player's `applyStep()` draws them."""

    def __init__(self, index: _Index):
        self.index = index
        self.nodes = _NodeSet(index)
        self.edges = _EdgeSet(index)
        self.visits = _Visits(index)
        self.group_firsts: Dict[Any, int] = {}

    def apply(self, frame: Dict[str, Any]) -> None:
        ops = frame.get("~", {})
        if "nodes" in ops:
            self.nodes.apply(ops["nodes"])
        if "edges" in ops:
            self.edges.apply(ops["edges"])
        if "traverse" in frame:
            self.visits.apply(frame["traverse"].get("~", {}))

    def states(self, frame: Dict[str, Any]) -> np.ndarray:
        ix = self.index
        d = frame.get("delta") or {}
        tv = frame.get("traverse")
        hl = frame.get("hl")
        method = frame.get("method", "")
        nodes = np.full(ix.n, N_DEFAULT, np.uint8)
        edges = np.full(ix.m, E_DEFAULT, np.uint8)

        # From the least to the most telling, each over the ones before
        has_mut = bool(d.get("ac"))
        if has_mut and not d.get("em") and "edge" in method:
            edges[:] = E_MUTATED_ALL
        mv = d.get("mv")
        if mv:
            nodes[:] = N_METRIC_FADED
            vals = list(mv.values())
            nodes[ix.node_ids(mv)] = _scaled(
                [v for k, v in mv.items() if k in ix.nodes], min(vals), max(vals)
            )
        if d.get("emv"):
            edges[:] = E_METRIC_FADED
            vals = [e[2] for e in d["emv"]]
            at: List[int] = []
            scaled: List[int] = []
            for e, state in zip(d["emv"], _scaled(vals, min(0.0, min(vals)), max(vals))):
                found = ix.edges.get((e[0], e[1]), ())
                at += found
                scaled += [state] * len(found)
            edges[np.asarray(at, np.int64)] = scaled
        ng = d.get("ng")
        if ng:
            nodes[:] = N_GROUP_FADED
            for label, value in ng.items():
                if label in ix.nodes:
                    nodes[ix.nodes[label]] = _group_state(value, self.group_firsts)
        if has_mut and not d.get("nm") and "node" in method:
            nodes[:] = N_MUTATED
        nodes[ix.node_ids(d.get("nm") or ())] = N_MUTATED
        edges[ix.edge_ids(d.get("em") or ())] = E_MUTATED
        sn, se = d.get("sn") or [], d.get("se") or []
        if sn:
            nodes[:] = N_DIM
        if sn or se:
            edges[:] = E_DIM
            if sn and not se:
                picked = np.zeros(ix.n, bool)
                picked[ix.node_ids(sn)] = True
                edges[picked[ix.src] & picked[ix.tgt]] = E_BETWEEN
        nodes[ix.node_ids(sn)] = N_SELECTED
        edges[ix.edge_ids(se)] = E_SELECTED
        nodes[ix.node_ids(d.get("na") or ())] = N_ADDED
        edges[ix.edge_ids(d.get("ea") or ())] = E_ADDED
        if hl:
            nodes[:] = N_MUTED
            nodes[ix.node_ids(hl["sn"])] = N_SOFT
            nodes[ix.node_ids(hl["an"])] = N_ACCENT
            edges[:] = E_HL_FADED
            edges[ix.edge_ids(hl["se"])] = E_SOFT
            edges[ix.edge_ids(hl["ae"])] = E_ACCENT
        if tv:
            nodes[:] = N_UNVISITED
            nodes[self.visits.frontier.mask] = N_FRONTIER
            nodes[self.visits.visited.mask] = N_VISITED
            nodes[ix.node_ids([tv["current"]])] = N_CURRENT
            edges[:] = E_OTHER
            edges[self.visits.tree.mask] = E_TREE
            if tv.get("current_edge"):
                edges[ix.edge_ids([tv["current_edge"]])] = E_CURRENT
        nodes[~self.nodes.mask] = N_HIDDEN
        edges[~self.edges.mask] = E_HIDDEN
        nodes[ix.node_ids(d.get("nr") or ())] = N_REMOVED
        edges[ix.edge_ids(d.get("er") or ())] = E_REMOVED
        return np.concatenate([nodes, edges])

    def meta(self, frame: Dict[str, Any]) -> Dict[str, Any]:
        """What the panel shows of a frame."""
        tv = frame.get("traverse")
        d = frame.get("delta") or {}
        out = {
            "kind": frame["kind"],
            "method": frame["method"],
            "code": _short_code(frame["code"]),
            "narration": frame["narration"],
        }
        if tv:
            out["badge"] = f"{frame['method'].upper()} ({tv['step_num']}/{tv['total']})"
            out["visits"] = tv["step_num"]
        else:
            out["badge"] = frame["kind"]
            chips = _chips(d)
            if chips:
                out["chips"] = chips
        if "group" in frame:
            out["group"] = frame["group"]["id"]
        mv = d.get("mv")
        if mv:
            # The values, for the tooltips
            name = next(iter(d["ac"])) if d.get("ac") else "value"
            known = [(self.index.nodes[k], v) for k, v in mv.items() if k in self.index.nodes]
            out["values"] = {
                "name": name,
                "nodes": [i for i, _ in known],
                "v": [v for _, v in known],
            }
        return out


def _encode(
    frames: List[Dict[str, Any]],
    walker,
    groups: List[Optional[int]],
    max_frames: int,
    narrate: bool,
    notes: Optional[Sequence[Optional[str]]] = None,
) -> Dict[str, Any]:
    """Walk every frame and pack the states of the frames shown, with their panels. `notes`
    are the frames' own words (a `note()`, say), which a frame shown for a run keeps."""
    runs = _runs(groups, _check_budget(max_frames))
    packed = _Frames()
    metas = []
    shown = iter(runs)
    a, b = next(shown, (None, None))
    held: List[str] = []
    for i, frame in enumerate(frames):
        walker.apply(frame)
        if i == b:
            packed.add(walker.states(frame))
            metas.append(_merged(walker.meta(frame), a, b, len(frames), narrate, held))
            a, b = next(shown, (None, None))
            held = []
        elif notes and notes[i]:
            held.append(notes[i])
    return {
        "frames": metas,
        "states": packed.packed,
        "keys": packed.keys,
        "steps": len(frames),
        "at": [b for _, b in runs],
        "sampled": len(runs) < len(frames),
    }


def _own_words(step) -> Optional[str]:
    """A step's narration where it's the user's (an annotation, or a step after a `note()`),
    which its first frame shows."""
    from edgecase.steps import KIND_ANNOTATE, auto_narrate

    if step.kind == KIND_ANNOTATE or step.narration != auto_narrate(step):
        return step.narration
    return None


def steps_payload(
    graph,
    steps: list,
    full_steps: Optional[list] = None,
    baseline: Optional[tuple] = None,
    highlight=None,
    highlight_edges=None,
    max_frames: int = MAX_FRAMES,
) -> Dict[str, Any]:
    """`play()`'s frames for the viewer: every node and edge any step shows (by label), the
    states of the frames shown and their panels, and the styles of the states."""
    _check_budget(max_frames)
    rp = _replay(graph, steps, full_steps, baseline)
    frames, sources = _step_frames(graph, steps, rp, highlight, highlight_edges)
    _pack_step_frames(frames)
    notes = [
        _own_words(steps[s])
        if f["kind"] not in ("init", "done") and f.get("group", {}).get("pos", 0) == 0
        else None
        for f, s in zip(frames, sources)
    ]
    directed = graph.is_directed()
    nodes = sorted(rp.all_nodes)
    edges = sorted(rp.all_edges)
    index = _Index(nodes, edges, both_ways=not directed)
    out = {"v": 1, "player": "steps", "directed": directed, "nodes": nodes}
    out["edges"] = [index.nodes[v] for e in edges for v in e]
    out["styles"] = _steps_styles()
    out["tips"] = {"nodes": _NODE_TIPS, "edges": _EDGE_TIPS}
    out.update(
        _encode(
            frames,
            _StepStates(index),
            [f["group"]["id"] if "group" in f else None for f in frames],
            max_frames,
            narrate=True,
            notes=notes,
        )
    )
    # The groups: the code of the step they're the frames of, and for traversals, the nodes in
    # the order visited (for their numbers)
    groups: Dict[str, Dict[str, Any]] = {}
    for f in frames:
        if "group" in f:
            g = groups.setdefault(
                str(f["group"]["id"]), {"code": _short_code(f["group"]["parent_code"])}
            )
            if "traverse" in f:
                g.setdefault("order", []).append(index.nodes.get(f["traverse"]["current"], -1))
    out["groups"] = groups
    out["timeline"] = {k: _pair(v) for k, v in _TIMELINE_COLORS.items()}
    return out


class _TraversalStates:
    """The states of `plot_traversal()`'s frames, as its SVG player draws them."""

    def __init__(self, index: _Index):
        self.index = index
        self.visits = _Visits(index)

    def apply(self, frame: Dict[str, Any]) -> None:
        self.visits.apply(frame.get("~", {}))

    def states(self, frame: Dict[str, Any]) -> np.ndarray:
        ix = self.index
        visited = self.visits.visited.mask
        nodes = np.full(ix.n, N_UNVISITED, np.uint8)
        nodes[self.visits.frontier.mask] = N_FRONTIER
        nodes[visited] = N_VISITED
        edges = np.full(ix.m, E_OTHER, np.uint8)
        edges[visited[ix.src] & visited[ix.tgt]] = E_VISITED
        edges[self.visits.tree.mask] = E_TREE
        if frame["current"] is not None:
            nodes[ix.node_ids([frame["current"]])] = N_CURRENT
        if frame["current_edge"]:
            edges[ix.edge_ids([frame["current_edge"]])] = E_CURRENT
        return np.concatenate([nodes, edges])

    def meta(self, frame: Dict[str, Any]) -> Dict[str, Any]:
        return {}


def traversal_payload(
    graph,
    visit_order: list,
    tree_edges: Optional[list] = None,
    algorithm: str = "",
    max_frames: int = MAX_FRAMES,
) -> Dict[str, Any]:
    """`plot_traversal()`'s frames for the viewer (see `steps_payload()`), its nodes by ID. Frame
    k shows the graph after k visits, as the SVG player's "Step k"."""
    _check_budget(max_frames)
    edges, order, frames = _traversal_frames(graph, visit_order, tree_edges, algorithm)
    nodes = [str(v) for v in graph.get_node_ids(limit=None)]
    # The tree and current edges match either way round, even on directed graphs, as in the SVG
    index = _Index(nodes, edges, both_ways=True)
    out = {"v": 1, "player": "traversal", "directed": graph.is_directed(), "nodes": nodes}
    out["edges"] = [index.nodes[v] for e in edges for v in e]
    out["styles"] = _traversal_styles()
    out["algorithm"] = algorithm
    out["tips"] = _TRAVERSAL_TIPS
    # Frame 0 is before the first visit; the visits are as one group, shown in even runs
    groups = [None] + [0] * (len(frames) - 1)
    out.update(_encode(frames, _TraversalStates(index), groups, max_frames, narrate=False))
    out["order"] = [index.nodes.get(v, -1) for v in order]
    return out


class _ChainStates:
    """The states of `record_traversal().plot()`'s frames, as its SVG player draws them. A frame
    is a selection: `{"sel": "nodes" | "edges", "nodes": [...], "edges": [...], "op": ...}`, by
    position."""

    def __init__(self, index: _Index, incident: List[List[int]]):
        self.index = index
        self.incident = incident
        self.prev: Optional[Dict[str, Any]] = None
        self.last: Optional[Dict[str, Any]] = None

    def apply(self, frame: Dict[str, Any]) -> None:
        self.prev, self.last = self.last, frame

    def states(self, frame: Dict[str, Any]) -> np.ndarray:
        ix = self.index
        nodes = np.full(ix.n, N_UNVISITED, np.uint8)
        edges = np.full(ix.m, E_OTHER, np.uint8)
        prev = self.prev if self.prev is not None and self.prev["sel"] == frame["sel"] else None
        if frame["sel"] == "nodes":
            picked = np.asarray(frame["nodes"], np.int64)
            was = np.zeros(ix.n, bool)
            if prev is not None:
                was[np.asarray(prev["nodes"], np.int64)] = True
            nodes[was] = N_PREV
            nodes[picked] = np.where(was[picked], N_SELECTED_PREV, N_SELECTED)
            related = [e for v in frame["nodes"] for e in self.incident[v]]
            edges[np.asarray(related, np.int64)] = E_RELATED
        else:
            picked = np.asarray(frame["edges"], np.int64)
            ends = np.r_[ix.src[picked], ix.tgt[picked]]
            nodes[ends] = N_RELATED
            if prev is not None:
                edges[np.asarray(prev["edges"], np.int64)] = E_PREV
            edges[picked] = E_SELECTED
        return np.concatenate([nodes, edges])

    def meta(self, frame: Dict[str, Any]) -> Dict[str, Any]:
        return {"op": frame["op"], "short": frame["short"], "sel": frame["sel"]}


def chain_payload(
    graph, chain_steps: List[Dict[str, Any]], max_frames: int = MAX_FRAMES
) -> Dict[str, Any]:
    """`record_traversal().plot()`'s frames for the viewer (see `steps_payload()`), its nodes by
    ID: a frame for each step of the chain."""
    _check_budget(max_frames)
    directed = graph.is_directed()
    edges, _ = _graph_edges(graph)
    nodes = [str(v) for v in graph.get_node_ids(limit=None)]
    index = _Index(nodes, edges, both_ways=False)
    incident: List[List[int]] = [[] for _ in nodes]
    for i, (s, t) in enumerate(zip(index.src, index.tgt)):
        incident[s].append(i)
        if t != s:
            incident[t].append(i)

    def drawn(eid) -> Optional[int]:
        # A selected edge's position: by its ends, or on undirected graphs the other way round
        e = graph.get_edge(eid)
        if not e:
            return None
        s, t = str(e.source), str(e.target)
        found = index.edges.get((s, t)) or (None if directed else index.edges.get((t, s)))
        return found[0] if found else None

    frames = []
    for step in chain_steps:
        # The pill's text, as the SVG player shortens it
        short = step["op"].replace("select_nodes_by_id", "select")
        short = short.replace("select_edges_by_id", "select")
        if len(short) > 16:
            short = short[:14] + ".."
        frame = {
            "sel": step["selection_type"],
            "op": step["op_display"],
            "short": short,
            "nodes": [],
            "edges": [],
        }
        if frame["sel"] == "nodes":
            ids = (index.nodes.get(str(v)) for v in step["ids"])
            frame["nodes"] = list(dict.fromkeys(i for i in ids if i is not None))
        else:
            ids = (drawn(eid) for eid in step["ids"])
            frame["edges"] = list(dict.fromkeys(i for i in ids if i is not None))
        frames.append(frame)
    out = {"v": 1, "player": "chain", "directed": directed, "nodes": nodes}
    out["edges"] = [index.nodes[v] for e in edges for v in e]
    out["styles"] = _chain_styles()
    out["tips"] = _CHAIN_TIPS
    out.update(
        _encode(frames, _ChainStates(index, incident), [None] * len(frames), max_frames, False)
    )
    return out


# --- The players in the viewer -------------------------------------------------------------------


def _chrome(colors, accent: Tuple[str, str]) -> str:
    """The CSS variables of a player's chrome around the viewer (`player()` in
    `static/viewer.js`), the SVG players' colors in `colors`'s theme."""
    pairs = {
        "accent": accent,
        "border": ("#d0d7de", "#30363d"),
        "code-bg": ("#f6f8fa", "#161b22"),
        "narr": ("#656d76", "#8b949e"),
        "ctrl-bg": ("#f0f3f6", "#0d1117"),
        "kw": ("#8839ef", "#cba6f7"),
        "fn": ("#1e66f5", "#89b4fa"),
        "str": ("#40a02b", "#a6e3a1"),
        "num": ("#fe640b", "#fab387"),
        "cmt": ("#9ca0b0", "#6c7086"),
        "replay": ("#9ca3af", "#6b7280"),
        "btn-bg": ("#e5e7eb", "#374151"),
        "btn-fg": ("#374151", "#e5e7eb"),
        "add": ("#15803d", "#4ade80"),
        "add-bg": ("#dcfce7", "#16533822"),
        "rm": ("#b91c1c", "#f87171"),
        "rm-bg": ("#fee2e2", "#45181822"),
        "attr": ("#b45309", "#fbbf24"),
        "attr-bg": ("#fef3c7", "#42290622"),
        "sel": ("#6d28d9", "#a78bfa"),
        "sel-bg": ("#ede9fe", "#2e1a6522"),
    }
    picked = {name: colors.pick(*pair) for name, pair in pairs.items()}
    picked["badge-bg"] = colors.tint(picked["accent"])
    return ";".join(f"--ecp-{name}:{value}" for name, value in picked.items())


def _off_sentinel(value: float, sentinel: float) -> float:
    """`value`, or the float next to it where it is `build_scene()`'s sentinel for a size of its
    own choosing."""
    return math.nextafter(value, 0.0) if value == sentinel else value


def _in_viewer(
    graph,
    payload: Dict[str, Any],
    colors,
    layout: str,
    width: int,
    height: int,
    node_size: float,
    edge_width: float,
    node_overlap,
    show_labels: bool,
    seed: Optional[int],
    accent: Tuple[str, str],
    output: Optional[str],
    svg_player: Callable[[], Any],
    label_by: str = "label",
):
    """The player of `payload` in the viewer, `graph` laid out as `plot(backend="viewer")` lays
    it out, labelled by `label_by`, and the chrome around it in a box like the SVG player's. Its
    SVG is that of `svg_player()`, the SVG player of the same steps, made when first wanted."""
    kept: Dict[str, Any] = {}
    scene = build_scene(
        graph,
        layout=layout,
        dim=2,
        label_by=label_by,
        width=width,
        height=height,
        node_size=_off_sentinel(node_size, 16.0),
        edge_width=_off_sentinel(edge_width, 1.2),
        node_overlap=node_overlap,
        show_labels=show_labels,
        seed=seed,
        legend=False,
        backend="viewer",
        keep=kept,
        stand_ins=False,
    )
    payload["ink"] = [LIGHT.label_color, DARK.label_color]
    options = {"layout": layout, "node_overlap": node_overlap}
    html, home, state = _viewer_html(
        scene,
        colors,
        options,
        None,
        None,
        "over",
        "over",
        False,
        unit=kept["unit"],
        player=json.dumps(payload, separators=(",", ":")),
    )
    box = (
        f"max-width:{width}px;margin:1em auto;font-family:{FONT_FAMILY};font-size:13px;"
        f"line-height:1.4;{_chrome(colors, accent)};{_panel_style(colors.theme, colors)}"
    )
    html = f'<div class="ec-player" style="{box}">\n{html}\n</div>'
    # With the runtime, as a notebook has it
    total = len(html) + len(_runtime_js())
    if total > NOTEBOOK_BYTES_MAX:
        warnings.warn(
            f"The player is {total / 1e6:,.0f} MB, past the {NOTEBOOK_BYTES_MAX / 1e6:.0f} MB a "
            "notebook output should stay within. Playing a part of the graph makes it smaller",
            stacklevel=_user_stacklevel(),
        )
    n, m = graph.count_nodes(), graph.count_edges()

    def vector() -> Tuple[str, Optional[str]]:
        # The SVG player's SVG, and the one for files
        least = _least_svg_bytes(n, m)
        if least > PLOT_BYTES_MAX:
            raise ValueError(
                f"The player's SVG would take at least {least / 1e6:,.0f} MB for {n:,} nodes and "
                f"{m:,} edges, past plot()'s limit of {PLOT_BYTES_MAX / 1e6:.0f} MB. Save it as "
                ".html instead"
            )
        drawn = svg_player()
        svg = drawn.svg
        if len(svg) > NOTEBOOK_BYTES_MAX:
            warnings.warn(
                f"The SVG is {len(svg) / 1e6:,.0f} MB, which the viewer shows more readily. A "
                ".html file of the player is smaller",
                stacklevel=_user_stacklevel(),
            )
        return svg, drawn._for_files[0] if drawn._for_files else None

    empty = f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"/>'
    result = colors.finish(empty, html, None, viewer=True, home=home, state=state)
    # The SVG player's, already its theme's, which `finish()` would give its own variables
    result._make_svg = vector
    if output:
        result.save(output)
    return result


def _check_size(node_size, edge_width) -> None:
    for name, value in (("node_size", node_size), ("edge_width", edge_width)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
            raise ValueError(f"{name} must be a positive number, got {value!r}")


def render_steps_viewer(
    graph,
    steps: list,
    full_steps: Optional[list] = None,
    baseline: Optional[tuple] = None,
    layout: str = "force",
    theme: Optional[str] = None,
    width: int = 700,
    height: int = 500,
    node_size: float = 16.0,
    edge_width: float = 1.2,
    show_labels: bool = True,
    auto_play: bool = False,
    speed: float = 1.0,
    layout_mode: str = "progressive",
    output: Optional[str] = None,
    seed: Optional[int] = None,
    highlight=None,
    highlight_edges=None,
    max_frames: int = MAX_FRAMES,
):
    """`play()`'s player in the viewer: `render_steps()`'s arguments, and the most frames it
    shows. Every node and edge that any step shows is laid out once (`layout_mode=` has no
    effect, as nothing moves between frames), and the frames draw them in the states' styles."""
    from edgecase.graph import Graph

    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not speed > 0:
        raise ValueError(f"speed must be a positive number, got {speed!r}")
    _check_style(layout, theme, layout_mode, stored_ok=True)
    _check_size(node_size, edge_width)
    payload = steps_payload(
        graph, steps, full_steps, baseline, highlight, highlight_edges, max_frames
    )
    if not payload["nodes"]:
        # Nothing to lay out: the SVG player says so
        return render_steps(graph, [], theme=theme, width=width, height=height, output=output)
    svg_player = functools.partial(
        render_steps,
        graph,
        list(steps),
        full_steps,
        baseline,
        layout=layout,
        theme=theme,
        width=width,
        height=height,
        node_size=node_size,
        edge_width=edge_width,
        show_labels=show_labels,
        auto_play=auto_play,
        speed=speed,
        layout_mode=layout_mode,
        seed=seed,
        highlight=highlight,
        highlight_edges=highlight_edges,
    )
    colors = _Colors(theme)
    labels = payload["nodes"]
    n = len(labels)
    # The sizes that `render_steps()` gives, but for smaller nodes on large graphs
    if node_size == 16.0:
        node_size = max(1.0, min(16.0, math.sqrt(width * height / n) * 0.15))
    if edge_width == 1.2:
        edge_width = max(0.5, 3.0 - n * 0.06) if n < 40 else max(0.5, 1.2 - (n - 40) * 0.002)
    edge_width = max(edge_width, 0.5)

    # The graph of every node and edge the steps show, by label
    union = Graph(directed=payload["directed"])
    union.add_nodes(labels)
    ids = [union.get_id_from_label(label) for label in labels]
    pairs = payload["edges"]
    if pairs:
        union.add_edges_by_id([(ids[a], ids[b]) for a, b in zip(pairs[::2], pairs[1::2])])
    payload["ids"] = [str(i) for i in ids]
    if layout not in LAYOUTS:
        # Stored positions for the nodes the graph still has, and the others at random, as
        # `render_steps()` places them, held by the graph drawn (y up, as stored positions are)
        present = graph.get_node_ids(limit=None)
        placed, _ = _stored_layout(graph, present, layout, float(width), float(height), dim=2)
        xy = {}
        for label in labels:
            nid = graph.get_id_from_label(label)
            if nid is not None and str(nid) in placed:
                xy[label] = placed[str(nid)]
        gone = [label for label in labels if label not in xy]
        xy.update(_random_layout(gone, float(width), float(height), seed=seed))
        union.set_node_attrs(
            "xy", {i: [xy[label][0], -xy[label][1]] for i, label in zip(ids, labels)}
        )
        layout = "xy"
    speeds = sorted({0.5, 1.0, 2.0, 4.0, float(speed)})
    payload["speeds"] = [[f"{s:g}×", round(1200 / s)] for s in speeds]
    payload["speed"] = round(1200 / speed)
    payload["auto_play"] = bool(auto_play)
    payload["timeline"] = {kind: colors.pick(*pair) for kind, pair in payload["timeline"].items()}
    overlap = "auto" if layout in ("force", "random") else "allow"
    return _in_viewer(
        union,
        payload,
        colors,
        layout,
        width,
        height,
        node_size,
        edge_width,
        overlap,
        show_labels,
        seed,
        ("#4e79a7", "#60a5fa"),
        output,
        svg_player,
    )


def _traversal_sizes(n: int, width: int, height: int, node_size: float, edge_width: float):
    """The node size and edge width of `plot_traversal()`'s and `record_traversal().plot()`'s
    players, the nodes smaller on large graphs."""
    if node_size == 18.0:
        node_size = max(1.0, min(18.0, math.sqrt(width * height / max(n, 1)) * 0.18))
    if edge_width == 1.5:
        edge_width = max(0.5, 3.0 - n * 0.06) if n < 40 else max(0.5, 1.5 - (n - 40) * 0.002)
    return node_size, max(edge_width, 0.5)


def render_traversal_viewer(
    graph,
    visit_order: list,
    tree_edges: Optional[list] = None,
    algorithm: str = "",
    layout: str = "force",
    theme: Optional[str] = None,
    width: int = 700,
    height: int = 500,
    node_size: float = 18.0,
    edge_width: float = 1.5,
    node_overlap="remove",
    show_labels: bool = True,
    output: Optional[str] = None,
    seed: Optional[int] = None,
    max_frames: int = MAX_FRAMES,
):
    """`plot_traversal()`'s player in the viewer: `render_traversal()`'s arguments, and the most
    frames it shows."""
    _check_style(layout, theme, stored_ok=True)
    _check_size(node_size, edge_width)
    if not graph.count_nodes():
        return render_traversal(
            graph, visit_order, tree_edges, algorithm, theme=theme, output=output
        )
    payload = traversal_payload(graph, visit_order, tree_edges, algorithm, max_frames)
    svg_player = functools.partial(
        render_traversal,
        graph,
        visit_order,
        tree_edges,
        algorithm,
        layout=layout,
        theme=theme,
        width=width,
        height=height,
        node_size=node_size,
        edge_width=edge_width,
        node_overlap=node_overlap,
        show_labels=show_labels,
        seed=seed,
    )
    colors = _Colors(theme)
    node_size, edge_width = _traversal_sizes(
        len(payload["nodes"]), width, height, node_size, edge_width
    )
    visits = payload["steps"] - 1
    payload["label"] = (
        f"{algorithm} traversal — " if algorithm else "Traversal — "
    ) + f"{visits:,} nodes"
    payload["speeds"] = [["Slow", 1200], ["Normal", 600], ["Fast", 250], ["Very fast", 100]]
    payload["speed"] = 600
    return _in_viewer(
        graph,
        payload,
        colors,
        layout,
        width,
        height,
        node_size,
        edge_width,
        "auto" if node_overlap == "remove" else node_overlap,
        show_labels,
        seed,
        ("#2563eb", "#60a5fa"),
        output,
        svg_player,
    )


def render_chain_viewer(
    graph,
    chain_steps: List[Dict[str, Any]],
    layout: str = "force",
    theme: Optional[str] = None,
    width: int = 700,
    height: int = 500,
    node_size: float = 18.0,
    edge_width: float = 1.5,
    node_overlap="remove",
    show_labels: bool = True,
    output: Optional[str] = None,
    seed: Optional[int] = None,
    max_frames: int = MAX_FRAMES,
):
    """`record_traversal().plot()`'s player in the viewer: `render_traversal_chain()`'s
    arguments, and the most frames it shows."""
    _check_style(layout, theme, stored_ok=True)
    _check_size(node_size, edge_width)
    if not graph.count_nodes() or not chain_steps:
        return render_traversal_chain(graph, chain_steps, theme=theme, output=output)
    payload = chain_payload(graph, chain_steps, max_frames)
    svg_player = functools.partial(
        render_traversal_chain,
        graph,
        list(chain_steps),
        layout=layout,
        theme=theme,
        width=width,
        height=height,
        node_size=node_size,
        edge_width=edge_width,
        node_overlap=node_overlap,
        show_labels=show_labels,
        seed=seed,
    )
    colors = _Colors(theme)
    node_size, edge_width = _traversal_sizes(
        len(payload["nodes"]), width, height, node_size, edge_width
    )
    payload["speeds"] = [["Slow", 1500], ["Normal", 800], ["Fast", 350], ["Very fast", 150]]
    payload["speed"] = 800
    return _in_viewer(
        graph,
        payload,
        colors,
        layout,
        width,
        height,
        node_size,
        edge_width,
        "auto" if node_overlap == "remove" else node_overlap,
        show_labels,
        seed,
        ("#2563eb", "#60a5fa"),
        output,
        svg_player,
        # By ID, as the SVG player labels them, and as the chain selects them
        "id",
    )


# What the players draw in: `"auto"` is the SVG player up to the S tier's size, and the viewer
# past it (see `pick_backend()`)
BACKENDS = ("auto", "svg", "viewer")
AUTO_NODES = 500
AUTO_EDGES = 3_000


def pick_backend(backend: str, max_frames: int, size: Callable[[], Tuple[int, int]]) -> str:
    """`"svg"` or `"viewer"`, for `backend=`: `"auto"` by `size()`, the nodes and edges that the
    player draws, the SVG player while they're within `AUTO_NODES` and `AUTO_EDGES`."""
    if not isinstance(backend, str) or backend not in BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}; use one of {', '.join(map(repr, BACKENDS))}"
        )
    _check_budget(max_frames)
    if backend != "auto":
        return backend
    n, m = size()
    return "svg" if n <= AUTO_NODES and m <= AUTO_EDGES else "viewer"


def play(backend: str = "auto", max_frames: int = MAX_FRAMES, **options):
    """`play()`'s player, `render_steps()`'s or `render_steps_viewer()`'s of `options` by
    `backend=`: `"auto"` by every node and edge that any step shows, as the SVG player draws each
    of them."""

    def size() -> Tuple[int, int]:
        # As `_replay()` gathers them, without the graph at each step
        full_steps = options.get("full_steps")
        nodes, edges = (set(part) for part in options.get("baseline") or ([], []))
        for step in options["steps"] if full_steps is None else full_steps:
            nodes.update(step.delta.nodes_added)
            edges.update((src, tgt) for src, tgt in step.delta.edges_added)
        return len(nodes), len(edges)

    if pick_backend(backend, max_frames, size) == "viewer":
        return render_steps_viewer(max_frames=max_frames, **options)
    return svg_renderer.render_steps(**options)


def _graph_size(graph) -> Callable[[], Tuple[int, int]]:
    return lambda: (graph.count_nodes(), graph.count_edges())


def play_traversal(graph, backend: str = "auto", max_frames: int = MAX_FRAMES, **options):
    """`plot_traversal()`'s player, `render_traversal()`'s or `render_traversal_viewer()`'s of
    `options` by `backend=`: `"auto"` by the graph's nodes and edges."""
    if pick_backend(backend, max_frames, _graph_size(graph)) == "viewer":
        return render_traversal_viewer(graph, max_frames=max_frames, **options)
    return svg_renderer.render_traversal(graph, **options)


def play_chain(
    graph, chain_steps: list, backend: str = "auto", max_frames: int = MAX_FRAMES, **options
):
    """`record_traversal().plot()`'s player, `render_traversal_chain()`'s or
    `render_chain_viewer()`'s of `chain_steps` and `options` by `backend=`: `"auto"` by the
    graph's nodes and edges."""
    if pick_backend(backend, max_frames, _graph_size(graph)) == "viewer":
        return render_chain_viewer(graph, chain_steps, max_frames=max_frames, **options)
    return svg_renderer.render_traversal_chain(graph, chain_steps, **options)
