from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class StepDelta:
    """What changed in a single step."""

    nodes_added: list[str] = field(default_factory=list)
    nodes_removed: list[str] = field(default_factory=list)
    edges_added: list[tuple[str, str]] = field(default_factory=list)
    edges_removed: list[tuple[str, str]] = field(default_factory=list)
    attrs_changed: dict[str, Any] = field(default_factory=dict)
    nodes_mutated: list[str] = field(default_factory=list)
    edges_mutated: list[tuple[str, str]] = field(default_factory=list)
    nodes_selected: list[str] = field(default_factory=list)
    edges_selected: list[tuple[str, str]] = field(default_factory=list)
    metric_values: dict[str, float] = field(default_factory=dict)
    edge_metric_values: dict[tuple[str, str], float] = field(default_factory=dict)
    node_groups: dict[str, int] = field(default_factory=dict)


@dataclass
class Step:
    """A single recorded operation on a Graph."""

    index: int
    kind: str
    method: str
    code: str
    narration: str = ""
    delta: StepDelta = field(default_factory=StepDelta)
    result: Any = None
    sub_steps: list[Step] = field(default_factory=list)
    timestamp: float = field(default_factory=time.monotonic)

    def __repr__(self) -> str:
        sub = f"  [{len(self.sub_steps)} sub-steps]" if self.sub_steps else ""
        return f"Step({self.index}, {self.kind!r}, {self.method!r}{sub})"


class StepList(list):
    """A list of Steps with Polars-style filtering and export."""

    _graph_ref = None
    # Node labels and (source, target) label pairs present when clear_steps() was called, so
    # play() can start from them instead of an empty graph
    baseline: Optional[tuple[list[str], list[tuple[str, str]]]] = None

    def _with_graph(self, source: "StepList") -> "StepList":
        """Copy graph reference (and clear_steps() baseline) from another StepList."""
        self._graph_ref = source._graph_ref
        self.baseline = source.baseline
        return self

    def filter(
        self,
        kind: Optional[str | list[str]] = None,
        method: Optional[str | list[str]] = None,
        involves: Optional[str | list[str]] = None,
        negate: bool = False,
    ) -> StepList:
        """Filter steps by kind, method, or involved nodes."""
        result = StepList()

        if isinstance(kind, str):
            kind = [kind]
        if isinstance(method, str):
            method = [method]
        if isinstance(involves, str):
            involves = [involves]

        for step in self:
            match = True

            if kind is not None:
                match = match and step.kind in kind
            if method is not None:
                match = match and step.method in method
            if involves is not None:
                # A node is involved if a step adds, removes, changes or selects it (or an edge
                # at it), not merely because a score was computed for every node
                touched = set()
                for delta in [step.delta] + [sub.delta for sub in step.sub_steps]:
                    touched.update(
                        delta.nodes_added + delta.nodes_removed + delta.nodes_mutated
                        + delta.nodes_selected
                    )
                    for src, tgt in (
                        delta.edges_added + delta.edges_removed + delta.edges_mutated
                        + delta.edges_selected
                    ):
                        touched.add(src)
                        touched.add(tgt)
                match = match and bool(touched & set(involves))

            if negate:
                match = not match

            if match:
                result.append(step)

        return result._with_graph(self)

    def head(self, n: int = 5) -> StepList:
        return StepList(self[:n])._with_graph(self)

    def tail(self, n: int = 5) -> StepList:
        return StepList(self[-n:])._with_graph(self)

    def select(self, *fields: str) -> list[dict]:
        """Extract specific fields from each step."""
        return [{f: getattr(s, f, None) for f in fields} for s in self]

    def to_dicts(self) -> list[dict]:
        """Export steps as JSON-serializable dicts."""
        results = []
        for s in self:
            d = {
                "index": s.index,
                "kind": s.kind,
                "method": s.method,
                "code": s.code,
                "narration": s.narration,
                "nodes_added": s.delta.nodes_added,
                "nodes_removed": s.delta.nodes_removed,
                "edges_added": s.delta.edges_added,
                "edges_removed": s.delta.edges_removed,
                "nodes_selected": s.delta.nodes_selected,
                "edges_selected": s.delta.edges_selected,
                "sub_step_count": len(s.sub_steps),
                "timestamp": s.timestamp,
            }
            results.append(d)
        return results

    def to_json(self) -> str:
        import json

        return json.dumps(self.to_dicts(), indent=2)

    def to_polars(self):
        import polars as pl

        return pl.DataFrame(self.to_dicts())

    def to_pandas(self):
        import pandas as pd

        return pd.DataFrame(self.to_dicts())

    def __repr__(self) -> str:
        if not self:
            return "StepList([])"
        lines = []
        for s in self:
            sub = f"  [{len(s.sub_steps)} sub-steps]" if s.sub_steps else ""
            lines.append(f"  {s.index + 1:>3}  {s.kind:<14s} {s.method}(){sub}")
        return "StepList([\n" + "\n".join(lines) + "\n])"

    def play(
        self,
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
        backend: str = "auto",
        max_frames: int = 500,
    ):
        """Replay this subset of steps as an interactive visualization.

        The graph at each frame is rebuilt from the whole log, with only these steps shown, so
        a filtered log replays its steps on top of everything done before them. The options are
        those of `Graph.play()`: `backend="auto"` draws the player as SVG while the log shows at
        most 500 nodes and 3,000 edges, and with the viewer past either, and `max_frames=` is
        the most frames the viewer shows.
        """

        graph = self._graph_ref() if self._graph_ref else None
        if graph is None:
            raise ValueError(
                "No graph reference available. Use G.play() or pass a graph: "
                "G.steps.filter(...).play()"
            )
        from edgecase.player import play

        full_steps = list(graph.steps)
        return play(
            backend=backend,
            max_frames=max_frames,
            graph=graph,
            steps=list(self),
            full_steps=full_steps,
            baseline=graph.steps.baseline,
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
            output=output,
            seed=seed,
            highlight=highlight,
            highlight_edges=highlight_edges,
        )

    def __getitem__(self, key):
        result = super().__getitem__(key)
        if isinstance(key, slice):
            return StepList(result)._with_graph(self)
        return result


# ── Step kind constants ─────────────────────────────────────────────────

KIND_BUILD_NODES = "build_nodes"
KIND_BUILD_EDGES = "build_edges"
KIND_REMOVE = "remove"
KIND_MUTATE = "mutate"
KIND_QUERY = "query"
KIND_METRIC = "metric"
KIND_TRAVERSE = "traverse"
KIND_SELECT = "select"
KIND_TRANSFORM = "transform"
KIND_ANNOTATE = "annotate"
KIND_GENERATE = "generate"


# ── Narration templates ─────────────────────────────────────────────────


def auto_narrate(step: Step) -> str:
    """Generate a human-readable narration for a step."""
    d = step.delta

    if step.kind == KIND_ANNOTATE:
        return step.narration

    if step.kind == KIND_BUILD_NODES:
        n = len(d.nodes_added)
        if n == 1:
            return f"Node '{d.nodes_added[0]}' added."
        labels = ", ".join(d.nodes_added[:8])
        suffix = f" and {n - 8} more" if n > 8 else ""
        return f"{n} nodes added: {labels}{suffix}."

    if step.kind == KIND_BUILD_EDGES:
        n = len(d.edges_added)
        if n == 1:
            src, tgt = d.edges_added[0]
            return f"Edge {src} → {tgt} added."
        nodes = set()
        for src, tgt in d.edges_added:
            nodes.add(src)
            nodes.add(tgt)
        return f"{n} edges added, connecting {len(nodes)} nodes."

    if step.kind == KIND_REMOVE:
        parts = []
        if d.nodes_removed:
            parts.append(f"{len(d.nodes_removed)} node(s) removed")
        if d.edges_removed:
            parts.append(f"{len(d.edges_removed)} edge(s) removed")
        return "; ".join(parts) + "."

    if step.kind == KIND_TRAVERSE:
        n = len(step.sub_steps)
        return f"{step.method.upper()} traversal: {n} nodes visited."

    if step.kind == KIND_GENERATE:
        parts = []
        if d.nodes_added:
            parts.append(f"{len(d.nodes_added)} nodes")
        if d.edges_added:
            parts.append(f"{len(d.edges_added)} edges")
        detail = " and ".join(parts)
        if detail:
            return f"{step.method}() added {detail}."
        return f"Graph structure generated via {step.method}()."

    if step.kind == KIND_MUTATE:
        if d.attrs_changed:
            attrs = ", ".join(d.attrs_changed.keys())
            return f"Attribute(s) updated: {attrs}."
        return f"{step.method}() applied."

    if step.kind == KIND_SELECT:
        nn = len(d.nodes_selected)
        ne = len(d.edges_selected)
        if step.method == "clear_selection":
            return "Selection cleared."
        if nn and ne:
            return f"{nn} nodes and {ne} edges selected."
        if nn:
            return f"{nn} node{'s' if nn != 1 else ''} selected via {step.method}()."
        if ne:
            return f"{ne} edge{'s' if ne != 1 else ''} selected via {step.method}()."
        return f"Selection updated via {step.method}()."

    if step.kind in (KIND_METRIC, KIND_QUERY, KIND_TRANSFORM) and d.node_groups:
        k = len(set(d.node_groups.values()))
        return f"{step.method}() grouped {len(d.node_groups)} nodes into {k} groups."

    if step.kind == KIND_QUERY and (d.nodes_selected or d.edges_selected):
        n = len(d.nodes_selected)
        return f"{step.method}() found {n} node{'s' if n != 1 else ''}."

    if step.kind == KIND_METRIC:
        if d.edge_metric_values:
            (src, tgt), top = max(d.edge_metric_values.items(), key=lambda kv: kv[1])
            n = len(d.edge_metric_values)
            return f"{step.method}() scored {n} edges; highest: {src}–{tgt} ({top:.3g})."
        if d.metric_values:
            lbl, top = max(d.metric_values.items(), key=lambda kv: kv[1])
            n = len(d.metric_values)
            return f"{step.method}() scored {n} nodes; highest: {lbl} ({top:.3g})."
        return f"{step.method}() computed."

    if step.kind == KIND_TRANSFORM:
        if d.edges_added:
            return f"{step.method}() added {len(d.edges_added)} edges."
        return f"Graph transformed via {step.method}()."

    return f"{step.method}() called."
