"""
Syncing a graph with time to tables of current state and to feeds of changes (`g.time.sync()`,
`g.time.apply_changes()` and their node counterparts), and ending edges and nodes.

A sync compares a table of what's true at a time `at` with the graph's current edges (or nodes)
and writes the difference as history: a key that's new starts an edge at `at`, a key that's gone
has its edge ended at `at`, and a key whose tracked values changed has its edge ended and a new
version started, so the graph keeps every state the tables have had. A change feed (inserts,
updates and deletes, each at its own time) is applied the same way, a change at a time.

Each of these keeps what it needs to be undone, and `g.time.revert_last()` undoes the last; a dry
run applies one and undoes it, giving only its summary.
"""

from __future__ import annotations

import datetime as dt
import math
import numbers
import os
import warnings
from typing import TYPE_CHECKING, Any, Callable, Optional

import polars as pl

from edgecase.errors import EdgeNotFoundError
from edgecase.graph import (
    _BULK_ROWS,
    _edge_columns,
    _edge_frame,
    _key_names,
    _merged_record,
    _record_number,
)
from edgecase.steps import KIND_BUILD_EDGES, KIND_BUILD_NODES, KIND_MUTATE, KIND_REMOVE, StepDelta
from edgecase.temporal import (
    NO_TIME,
    Changes,
    _bound,
    _events,
    _inclusive_setting,
    _shown,
    _Times,
    set_time,
)

if TYPE_CHECKING:
    from edgecase.graph import Graph

# The attributes a sync writes when the graph doesn't name them yet
_START, _END = "valid_from", "valid_to"

# The prefix of the working columns of a sync's tables
_P = "__sync_"

# How a change feed's operations can be written (Debezium's codes among them)
_OPS = {
    "insert": "insert",
    "update": "update",
    "delete": "delete",
    "i": "insert",
    "c": "insert",
    "r": "insert",
    "u": "update",
    "d": "delete",
}

_NO_SYNC_TIME = object()


class _SyncState:
    """What a graph keeps of its syncs: their times, the last change, to undo it, and the time
    before which it was pruned, as `(key, value)`."""

    __slots__ = ("times", "last", "pruned")

    def __init__(self):
        self.times: list = []
        self.last: Optional[_Run] = None
        self.pruned: Optional[tuple] = None


def pruned_before(graph: "Graph"):
    """The time before which the graph was pruned (`None` if it wasn't), for the summary."""
    state = getattr(graph, "_sync_state", None)
    return None if state is None or state.pruned is None else state.pruned[1]


def _state(graph: "Graph") -> _SyncState:
    state = getattr(graph, "_sync_state", None)
    if state is None:
        state = graph._sync_state = _SyncState()
    return state


def sync_times(graph: "Graph") -> list:
    """The times the graph was synced to, in order (`g.time.sync_times()`)."""
    return list(_state(graph).times)


def _syncs_shown(times: list) -> str:
    """The summary's line on the graph's syncs: how many, how often and from when to when."""
    n = len(times)
    if n == 1:
        return f"1, at {_shown(times[0])}"
    return f"{n}, {_cadence(times)}, {_shown(times[0])} to {_shown(times[-1])}"


def _cadence(times: list) -> str:
    """How often the times come: `"daily"`, `"every 2"`, ... or `"irregular"`."""
    try:
        steps = {b - a for a, b in zip(times, times[1:])}
    except TypeError:
        steps = set()
    if len(steps) == 1:
        step = steps.pop()
        if isinstance(step, dt.timedelta):
            named = {
                dt.timedelta(hours=1): "hourly",
                dt.timedelta(days=1): "daily",
                dt.timedelta(weeks=1): "weekly",
            }
            if step in named:
                return named[step]
            return f"every {step}"
        return f"every {step}"
    if all(isinstance(t, dt.date) for t in times):
        months = {
            (b.year - a.year) * 12 + b.month - a.month
            for a, b in zip(times, times[1:])
            if a.day == b.day and getattr(a, "time", None) == getattr(b, "time", None)
        }
        if len(months) == 1 and all(a.day == b.day for a, b in zip(times, times[1:])):
            step = months.pop()
            return {1: "monthly", 3: "quarterly", 12: "yearly"}.get(step, f"every {step} months")
    return "irregular"


# --- Times -----------------------------------------------------------------------------------


def _first_value(value, name: str):
    """A time given to a graph that has no time yet, which must say its own kind."""
    if isinstance(value, str):
        raise TypeError(
            f"{name}= must be a datetime, a date, a timedelta or a number, since the graph has "
            "no time yet to read a string as"
        )
    if isinstance(value, dt.datetime):
        aware = value.tzinfo is not None and value.utcoffset() is not None
        return _bound(value, name, "datetime", None, value.tzinfo if aware else None)
    if isinstance(value, dt.date):
        return _bound(value, name, "date")
    if isinstance(value, dt.timedelta):
        return _bound(value, name, "duration")
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"{name}= must be a datetime, a date, a timedelta or a number, not "
            f"{type(value).__name__}"
        )
    return _bound(value, name, "number")


class _Clock:
    """
    Times as a sync writes them: for a time, the value a start at it takes, its key (as the
    graph stores starts, or `None` on a graph without time) and the value an end at it takes
    (one unit before it, for inclusive ends).
    """

    def __init__(self, graph: "Graph", config: Optional[dict]):
        self.rg = graph._graph
        self.times = None if config is None else _Times(graph, config)

    def at(self, value, name: str = "at") -> tuple:
        if self.times is None:
            value = _first_value(value, name)
            return value, None, value
        times = self.times
        bound = times.bound(value, name)
        start = times.order[bound] if times.kind == "ordinal" else bound
        key = self.rg._time_keys([start], name)[0]
        return start, key, self._end(bound)

    def many(self, values: list, name: str) -> tuple[list, list, list]:
        """`at()` of each of `values` (computed once for each distinct value)."""
        seen: dict = {}
        if self.times is None:
            for value in values:
                if value not in seen:
                    seen[value] = _first_value(value, name)
            starts = [seen[v] for v in values]
            # Keys that order the times as they compare, for a graph that has none yet
            keys = pl.Series(starts).rank("dense").cast(pl.Int64).to_list()
            return starts, keys, starts
        times = self.times
        for value in values:
            if value not in seen:
                bound = times.bound(value, name)
                start = times.order[bound] if times.kind == "ordinal" else bound
                seen[value] = (start, self._end(bound))
        distinct = list(seen)
        keys = self.rg._time_keys([seen[v][0] for v in distinct], name)
        key_of = dict(zip(distinct, keys))
        return (
            [seen[v][0] for v in values],
            [key_of[v] for v in values],
            [seen[v][1] for v in values],
        )

    def _end(self, bound):
        times = self.times
        inclusive = times.config.end_inclusive is not False
        if times.kind == "ordinal":
            position = bound - 1 if inclusive else bound
            if position < 0:
                raise ValueError(
                    f"nothing can end at {times.order[0]!r}, the first stage, since ends are "
                    "inclusive"
                )
            return times.order[position]
        return bound - times.end_step if inclusive else bound


# --- A change, and undoing it ----------------------------------------------------------------


class _Run:
    """
    One sync, change feed or ending: the attributes it writes, what it saved to undo it, and
    what it changed.
    """

    def __init__(self, graph: "Graph", method: str, count: bool = True):
        self.g = graph
        self.rg = graph._graph
        self.method = method
        self.mark = self.rg._addition_mark()
        self.config = self.rg._time_config()
        self.clock = _Clock(graph, self.config)
        self.changes = Changes(method)
        # What's saved to undo the change: what was taken out, with the method that puts it back
        self.kept: list = []
        self.edges: dict = {}  # edge ID: (attributes, weight, type record)
        self.nodes: dict = {}  # node ID: (attributes, gaps, type record)
        self.config_set = False
        self.gaps: list = []
        self.removed: list = []  # the ends of the edges taken out, as labels
        self.removed_nodes: list = []  # the nodes taken out, as labels
        self.kind: Optional[str] = None  # the kind of step, if not that of the changes
        self.pruned: Optional[tuple] = None  # a prune's time, as `(key, value)`
        self.pruned_was: Optional[tuple] = None
        # The attributes written
        self.start = self.end = self.node_time = self.node_end = None
        self.open_end = None if self.config is None else self.config["open_end"]
        self.new_config: Optional[dict] = None
        self.wrote_times = False
        # The violations before (`None` for a change that doesn't count them)
        self.before = self.count_violations() if count else None
        self.step = None
        self.after = None
        self.times_len = 0

    def count_violations(self) -> int:
        config = self.rg._time_config()
        if config is None or config["node_time"] is None:
            return 0
        return len(self.rg._time_violations())

    # Saving and undoing

    def save_edges(self, ids) -> None:
        new = [i for i in dict.fromkeys(ids) if i not in self.edges]
        if new:
            dicts = self.rg._edge_attr_dicts(new)
            types = self.rg._types_of(False, new, False)
            for edge_id, (attrs, weight), record in zip(new, dicts, types):
                self.edges[edge_id] = (attrs, weight, record)

    def save_nodes(self, ids) -> None:
        new = [i for i in dict.fromkeys(ids) if i not in self.nodes]
        if new:
            dicts = self.rg._node_attr_dicts(new)
            types = self.rg._types_of(True, new, False)
            for node_id, (attrs, gaps), record in zip(new, dicts, types):
                self.nodes[node_id] = (attrs, gaps, record)

    def take(self, ids: list) -> None:
        if ids:
            self.removed.extend(self.g._edges_ends(ids))
            self.kept.append((self.rg._restore_edges, self.rg._take_edges(ids)))

    def take_nodes(self, ids: list) -> None:
        """Take out nodes, whose edges were taken out first."""
        if ids:
            self.removed_nodes.extend(self.g._node_labels(ids))
            self.kept.append((self.rg._restore_nodes, self.rg._take_nodes(ids)))

    def undo(self) -> None:
        rg = self.rg
        rg._discard_additions(self.mark)
        for restore, kept in reversed(self.kept):
            restore(kept)
        self.kept = []
        rg._restore_attrs(
            [(i, attrs, weight) for i, (attrs, weight, _) in self.edges.items()],
            [(i, attrs, gaps) for i, (attrs, gaps, _) in self.nodes.items()],
        )
        rg._set_types(False, list(self.edges), [r for *_, r in self.edges.values()])
        rg._set_types(True, list(self.nodes), [r for *_, r in self.nodes.values()])
        if self.config_set:
            _restore_config(self.g, self.config)
            if self.gaps:
                rg._set_node_gaps(self.gaps)

    # The attributes written

    def edge_names(self, start: Optional[str], end: Optional[str]) -> None:
        """Settle the attributes that hold the edges' starts and ends, checking that the graph's
        time is spans a sync can keep."""
        config = self.config
        for setting, name in (("start", start), ("end", end)):
            if name is not None and not isinstance(name, str):
                raise TypeError(f"{setting}= must be an attribute name, not {type(name).__name__}")
        if config is None:
            if self.rg.num_edges():
                raise ValueError(
                    "the graph has edges but no time; set_time() says which attributes hold "
                    "their times, and then it can be synced"
                )
            self.start, self.end = start or _START, end or _END
            if self.start == self.end:
                raise ValueError(f"start= and end= both name {self.start!r}")
            self.new_config = {}
            return
        if config["edge_time_from"] is not None:
            raise ValueError(
                "the graph dates its edges from their ends' times (edge_time_from=), so a sync "
                "can't give them times of their own"
            )
        if config["end"] is None:
            raise ValueError(
                "the graph's edges are events, but a sync ends edges, so it needs spans, with "
                "an end attribute (set_time()'s end=)"
            )
        if config["span"] == "transit":
            raise ValueError(
                "the graph's spans are trips (span='transit'), but a sync keeps spans of presence"
            )
        for setting, given, have in (
            ("start", start, config["start"]),
            ("end", end, config["end"]),
        ):
            if given is not None and given != have:
                raise ValueError(
                    f"{setting}={given!r} isn't the graph's attribute ({have!r}, as set_time() "
                    "set it)"
                )
        self.start, self.end = config["start"], config["end"]

    def node_names(self, node_time: Optional[str], node_end: Optional[str]) -> None:
        """Settle the attributes that hold the nodes' lifetimes."""
        config = self.config
        for setting, name in (("node_time", node_time), ("node_end", node_end)):
            if name is not None and not isinstance(name, str):
                raise TypeError(f"{setting}= must be an attribute name, not {type(name).__name__}")
        if self.start is None:
            if config is None:
                if self.rg.num_edges():
                    raise ValueError(
                        "the graph has edges but no time; set_time() says which attributes "
                        "hold their times, and then it can be synced"
                    )
                self.start, self.end = _START, _END
                self.new_config = {}
            else:
                self.start, self.end = config["start"], config["end"]
        if config is not None and config["edge_time_from"] is not None:
            raise ValueError(
                "the graph dates its edges from their ends' times (edge_time_from=), so a sync "
                "of nodes would date them again; give the graph time of its own with set_time()"
            )
        have_time = None if config is None else config["node_time"]
        have_end = None if config is None else config["node_end"]
        for setting, given, have in (
            ("node_time", node_time, have_time),
            ("node_end", node_end, have_end),
        ):
            if given is not None and have is not None and given != have:
                raise ValueError(
                    f"{setting}={given!r} isn't the graph's attribute ({have!r}, as set_time() "
                    "set it)"
                )
        self.node_time = have_time or node_time or _START
        self.node_end = have_end or node_end or _END
        if self.node_time == self.node_end:
            raise ValueError(f"node_time= and node_end= both name {self.node_time!r}")
        if have_time is None or have_end is None:
            self.new_config = self.new_config or {}

    def apply_config(self) -> None:
        """Give the graph the time configuration the change needs, if it isn't the graph's."""
        if self.new_config is None:
            return
        if self.config is None and not self.wrote_times:
            return  # nothing to read the kind of times from: the graph stays without time
        config = self.config or {}
        if self.config is not None:
            ids, _, _, gaps = self.rg._node_time_keys()
            self.gaps = [(i, g) for i, g in zip(ids, gaps) if g]
        has_end = self.end is not None or self.node_end is not None
        self.config_set = True
        set_time(
            self.g,
            self.start,
            end=self.end,
            span=config.get("span", "presence"),
            node_time=self.node_time or config.get("node_time"),
            node_end=self.node_end or config.get("node_end"),
            node_start_default=config.get("node_start_default", "unknown"),
            violations=config.get("violations", "allow"),
            order=config.get("order"),
            end_inclusive=(
                _inclusive_setting(config["end_inclusive"]) if config and has_end else None
            ),
            open_end=config.get("open_end") if has_end else None,
            untimed=config.get("untimed", "never"),
            warn_open=False,
            require_timed=False,
        )

    def finish(self) -> None:
        self.apply_config()
        if self.before is None:
            return
        n = max(0, self.count_violations() - self.before)
        self.changes.violations = n
        config = self.rg._time_config()
        if n and config is not None and config["violations"] == "raise":
            raise ValueError(
                f"the {self.method} would put {n} edge{'s' if n != 1 else ''} outside the "
                "lifetime of an end, and the graph's violations raise (set_time()'s "
                "violations=)"
            )


def _restore_config(graph: "Graph", config: Optional[dict]) -> None:
    """Give a graph back the time configuration `_time_config()` gave as `config`."""
    if config is None:
        graph._graph._clear_time()
        return
    has_end = config["end"] is not None or config["node_end"] is not None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        set_time(
            graph,
            config["start"],
            end=config["end"],
            span=config["span"],
            node_time=config["node_time"],
            node_end=config["node_end"],
            node_start_default=config["node_start_default"],
            edge_time_from=config["edge_time_from"],
            violations=config["violations"],
            order=config["order"],
            end_inclusive=_inclusive_setting(config["end_inclusive"]) if has_end else None,
            open_end=config["open_end"] if has_end else None,
            untimed=config["untimed"],
            warn_open=False,
            require_timed=False,
        )


def _execute(
    graph: "Graph",
    method: str,
    code: str,
    dry_run: bool,
    body: Callable[[_Run], Any],
    sync_time=_NO_SYNC_TIME,
) -> Changes:
    """Run a change, undoing it if it raises (or, for a dry run, when it's done), and record it
    as a step that `revert_last()` can undo."""
    if not isinstance(dry_run, bool):
        raise TypeError(f"dry_run= must be True or False, not {type(dry_run).__name__}")
    run = _Run(graph, method)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            body(run)
            run.finish()
        except BaseException:
            run.undo()
            raise
        if dry_run:
            run.undo()
    changes = run.changes
    if dry_run:
        changes.dry_run = True
        return changes
    state = _state(graph)
    run.times_len = len(state.times)
    if sync_time is not _NO_SYNC_TIME:
        state.times.append(sync_time)
    if graph._recording_depth == 0:
        mutated = list(changes.ended) + list(changes.updated) + [old for old, _ in changes.changed]
        added = bool(changes.started or changes.changed or changes.nodes_added)
        run.step = graph._record_additions(
            method,
            code,
            run.mark,
            run.kind or (KIND_BUILD_EDGES if added else KIND_MUTATE),
            narration=f"{changes!r}.",
            edges_mutated=[i for i in mutated if i not in set(changes.deleted)],
            edges_removed=run.removed,
        )
        nodes = changes.nodes_returned + changes.nodes_ended + changes.nodes_updated
        if nodes:
            run.step.delta.nodes_mutated = graph._node_labels(nodes)
        if run.removed_nodes:
            run.step.delta.nodes_removed = list(run.removed_nodes)
    if run.pruned is not None:
        run.pruned_was = state.pruned
        if state.pruned is None or run.pruned[0] > state.pruned[0]:
            state.pruned = run.pruned
    run.after = graph._graph._addition_mark()
    state.last = run
    return changes


def revert_last(graph: "Graph") -> "Graph":
    """Undo the last sync, change feed, ending or prune (`g.time.revert_last()`)."""
    state = _state(graph)
    run = state.last
    if run is None:
        raise ValueError(
            "there's nothing to revert: the graph hasn't been synced, given a change feed, had "
            "edges or nodes ended or been pruned since it was built or last reverted"
        )
    steps = graph._steps
    if graph._graph._addition_mark() != run.after or (
        run.step is not None and (not steps or steps[-1] is not run.step)
    ):
        raise ValueError(
            f"the graph has changed since the last {run.method}(), so it can't be reverted; "
            "revert_last() undoes the last change only when nothing has come after it"
        )
    labels, added, sources, targets = graph._graph._additions_since(run.mark)
    removed = [(labels[s], labels[t]) for s, t in zip(sources, targets)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run.undo()
    del state.times[run.times_len :]
    if run.pruned is not None:
        state.pruned = run.pruned_was
    state.last = None
    if graph._recording_depth == 0:
        delta = StepDelta(nodes_removed=list(labels[:added]), edges_removed=removed)
        if run.removed or run.removed_nodes:
            # Put back, as additions
            delta.nodes_added = list(run.removed_nodes)
            delta.edges_added = list(run.removed)
        restored = run.changes.ended + [old for old, _ in run.changes.changed]
        restored = [i for i in restored if graph._graph.has_edge_id(i)] if restored else []
        if restored:
            delta.edges_mutated = graph._edges_ends(restored)
        graph._record_step(
            KIND_REMOVE,
            "revert_last",
            "G.time.revert_last()",
            delta=delta,
            narration=f"Reverted the {run.changes!r}.",
        )
    return graph


# --- Tables ----------------------------------------------------------------------------------


def _check_fraction(max_ended) -> None:
    if max_ended is None:
        return
    if isinstance(max_ended, bool) or not isinstance(max_ended, numbers.Real):
        raise TypeError(
            f"max_ended= must be a fraction between 0 and 1, or None, not "
            f"{type(max_ended).__name__}"
        )
    if math.isnan(max_ended) or not 0 <= max_ended <= 1:
        raise ValueError(f"max_ended= must be a fraction between 0 and 1, not {max_ended!r}")


def _check_ended(max_ended, n_ended: int, n_current: int, what: str) -> None:
    """Raise if a sync would end more than the fraction `max_ended` of the current edges or
    nodes, as a table that's missing rows would."""
    if max_ended is None or n_current == 0 or n_ended <= max_ended * n_current:
        return
    raise ValueError(
        f"the sync would end {n_ended} of the graph's {n_current} current {what}, more than "
        f"max_ended={max_ended!r} of them, as a table that's missing rows would; if the table "
        "is whole, give a larger max_ended= (or None)"
    )


def _graph_column(name: str, values: list, dtype, key: bool) -> pl.Series:
    """Values of an attribute read from the graph as a column of a table's type, for comparing
    with the table's. A key's values must all be of the type; another's that can't be compared
    are read as nulls (and so differ from the table's)."""
    try:
        return pl.Series(name, values, dtype=dtype, strict=key)
    except (TypeError, ValueError, OverflowError, pl.exceptions.PolarsError):
        if key:
            raise TypeError(
                f"the graph's values of {name!r} aren't all of the table's type ({dtype}), so "
                "the edges can't be matched to the rows by it"
            ) from None
        return pl.Series(name, [None] * len(values), dtype=dtype)


def _same(a, b) -> bool:
    if a is b:
        return True
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    try:
        return bool(a == b)
    except (TypeError, ValueError):
        return False


def _value_dtype(value) -> pl.DataType:
    return pl.Series([value]).dtype


def _rows_of(frame: pl.DataFrame, positions: pl.Series, names: list, extra: list) -> pl.DataFrame:
    """The columns `names` of the rows of `frame` at `positions`, with the Series `extra`
    (built from Series, since a frame of no columns has no rows)."""
    return pl.DataFrame([frame[name][positions] for name in names] + extra)


def _merged_records(olds, new: int) -> list[int]:
    """`_merged_record()` of each of `olds` with `new`, working out each distinct pair once."""
    merged: dict = {}
    out = []
    for old in olds:
        number = merged.get(old)
        if number is None:
            number = merged[old] = _merged_record(old, new)
        out.append(number)
    return out


class _Plan:
    """
    The writes of a change to the edges: the existing edges to take out, end and edit, and the
    new ones to add (versions built in Python, then a table's rows), with references to them
    for the summary: an existing edge's ID, or `-(i + 1)` for the i-th new edge.
    """

    def __init__(self):
        self.take: list[int] = []
        self.ends: dict[int, Any] = {}
        self.edits: dict[int, dict] = {}
        # New edges: (source, target, weight, attributes, the existing edge it copies or None)
        self.versions: list[tuple] = []
        self.dropped: set[int] = set()
        self.inserts: Optional[tuple] = None  # (frame, names, sources, targets)
        self.started: list[int] = []
        self.ended: list[int] = []
        self.changed: list[tuple[int, int]] = []
        self.updated: list[int] = []
        self.deleted: list[int] = []


def _write_edges(run: _Run, plan: _Plan, record: int) -> None:
    """Make the writes `plan` holds, and add what they changed to the run's summary. `record`
    is the type record of the table the new values come from."""
    rg, g = run.rg, run.g
    run.take(plan.take)
    run.save_edges(plan.edits)
    run.save_edges(plan.ends)
    # An end is never None, so an edge that's only ended has nothing to pop
    end = run.end
    updates = []
    popped = {}
    for edge_id, edit in plan.edits.items():
        values = {k: v for k, v in edit.items() if v is not None}
        if edge_id in plan.ends:
            values[end] = plan.ends[edge_id]
        updates.append((edge_id, values))
        names = [k for k, v in edit.items() if v is None]
        if names:
            popped[edge_id] = names
    edits = plan.edits
    updates.extend((i, {end: v}) for i, v in plan.ends.items() if i not in edits)
    if updates:
        rg._update_edges(updates)
        _pop_edge_attrs(rg, popped)
    first = rg._addition_mark()[3]
    mark = rg._addition_mark()
    kept = [v for i, v in enumerate(plan.versions) if i not in plan.dropped]
    for start in range(0, len(kept), _BULK_ROWS):
        part = kept[start : start + _BULK_ROWS]
        rg.add_edges_from(
            [v[0] for v in part],
            [v[1] for v in part],
            [v[2] for v in part],
            [v[3] or None for v in part],
        )
    n_versions = len(kept)
    if plan.inserts is not None:
        frame, names, sources, targets = plan.inserts
        g._add_edge_frame(frame, names, sources, targets, {})
    # Each new edge is read as the table's columns, and a version as its old edge's too
    rg._stamp_types(mark, 0, record)
    copies = [(first + n, v[4]) for n, v in enumerate(kept) if v[4] is not None]
    if copies:
        olds = rg._types_of(False, [o for _, o in copies], False)
        rg._set_types(False, [n for n, _ in copies], _merged_records(olds, record))
    if plan.edits and record:
        ids = list(plan.edits)
        rg._set_types(False, ids, _merged_records((run.edges[i][2] for i in ids), record))
    if plan.ends:
        ids = [i for i in plan.ends if i not in plan.edits]
        end_record = _record_number({run.end: _value_dtype(next(iter(plan.ends.values())))})
        rg._set_types(False, ids, _merged_records((run.edges[i][2] for i in ids), end_record))
    if n_versions or plan.inserts is not None:
        run.wrote_times = True

    # The summary, with the new edges' IDs
    new_ids, n = {}, 0
    for i in range(len(plan.versions)):
        if i not in plan.dropped:
            new_ids[i] = first + n
            n += 1
    if plan.inserts is not None:
        for row in range(plan.inserts[0].height):
            new_ids[len(plan.versions) + row] = first + n_versions + row

    def ref(r):
        return r if r >= 0 else new_ids.get(-r - 1)

    changes = run.changes
    changes.started.extend(i for i in map(ref, plan.started) if i is not None)
    changes.ended.extend(i for i in map(ref, plan.ended) if i is not None)
    changes.changed.extend(
        (ref(a), ref(b)) for a, b in plan.changed if ref(a) is not None and ref(b) is not None
    )
    changes.updated.extend(i for i in map(ref, plan.updated) if i is not None)
    changes.deleted.extend(plan.deleted)


def _pop_edge_attrs(rg, popped: dict) -> None:
    """Take the attributes listed out of the edges, which were given nulls."""
    if not popped:
        return
    ids = list(popped)
    restored = []
    for edge_id, (attrs, weight) in zip(ids, rg._edge_attr_dicts(ids)):
        for name in popped[edge_id]:
            if attrs is not None:
                attrs.pop(name, None)
        restored.append((edge_id, attrs or None, weight))
    rg._restore_attrs(restored, [])


def _pop_node_attrs(rg, popped: dict) -> None:
    """Take the attributes listed out of the nodes, which were given nulls."""
    if not popped:
        return
    ids = list(popped)
    restored = []
    for node_id, (attrs, gaps) in zip(ids, rg._node_attr_dicts(ids)):
        for name in popped[node_id]:
            if attrs is not None:
                attrs.pop(name, None)
        restored.append((node_id, attrs or None, gaps))
    rg._restore_attrs([], restored)


# --- Syncing edges ---------------------------------------------------------------------------


class _EdgeTable:
    """A table of edges read for a sync or a change feed: its attribute columns, its key, the
    columns tracked, and its endpoints as node IDs."""

    def __init__(
        self,
        run: _Run,
        frame: pl.DataFrame,
        source: str,
        target: str,
        key,
        track,
        weight: Optional[str],
        rel: Optional[str],
        auto_create: bool,
        skip: tuple = (),
    ):
        self.run = run
        table, names = _edge_columns(frame, source, target, weight, rel)
        names = [n for n in names if n not in skip]
        for name in names:
            if name in (run.start, run.end):
                setting = "start" if name == run.start else "end"
                raise ValueError(
                    f"the table has a {name!r} column, but that's the attribute that holds the "
                    f"edges' {setting}s, which the sync writes"
                )
        self.table, self.names = table, names
        self.key = self._key(key, source, target, weight, rel)
        attrs = [n for n in names if n not in self.key]
        if track is None:
            tracked = attrs
        elif not isinstance(track, str) and len(track) == 0:
            tracked = []
        else:
            tracked = list(_key_names(track))
            renames = {weight: "weight", rel: "rel"}
            tracked = [renames.get(n, n) if n is not None else n for n in tracked]
            for name in tracked:
                if name in self.key:
                    raise ValueError(f"track= names {name!r}, which is part of the key")
                if name not in attrs:
                    raise ValueError(f"track= names {name!r}, which isn't a column of the table")
        self.tracked = tracked
        self.untracked = [n for n in attrs if n not in tracked]
        sources, targets, new = run.g._endpoint_ids(table[source], table[target], auto_create)
        first = run.rg.next_node_id
        self.sources, self.targets = run.g._create_endpoints(sources, targets, new)
        run.changes.nodes_added.extend(range(first, run.rg.next_node_id))
        self.source, self.target = source, target
        self.both = "source" in self.key and "target" in self.key
        # The type record of the new edges: the table's columns and the time written
        types = {name: table.schema[name] for name in names}
        self.types = types

    def _key(self, key, source, target, weight, rel) -> list[str]:
        run = self.run
        graph_key = run.rg._edge_key()
        if graph_key is not None and run.start not in graph_key:
            shown = repr(tuple(graph_key)) if len(graph_key) > 1 else repr(graph_key[0])
            raise ValueError(
                f"the graph's edge key {shown} would be shared by an edge's versions, which a "
                "sync keeps as separate edges; give it the start attribute too, with "
                f"set_edge_key({tuple(graph_key) + (run.start,)!r})"
            )
        if key is None:
            if graph_key is not None:
                names = [k for k in graph_key if k != run.start]
                for name in names:
                    if name not in ("source", "target") and name not in self.names:
                        raise ValueError(
                            f"the graph's edge key has {name!r}, which the table has no column "
                            "for; give key="
                        )
                if not names:
                    raise ValueError(
                        "the graph's edge key is its start attribute alone, which can't match "
                        "rows to edges; give key="
                    )
                return names
            return ["source", "target"] + (["rel"] if "rel" in self.names else [])
        names = []
        for name in _key_names(key):
            if name == source or name == "source":
                names.append("source")
            elif name == target or name == "target":
                names.append("target")
            elif name == weight or name == rel:
                names.append("weight" if name == weight else "rel")
            elif name in self.names:
                names.append(name)
            else:
                raise ValueError(f"key= names {name!r}, which isn't a column of the table")
        return list(dict.fromkeys(names))

    def record(self, extra: dict) -> int:
        return _record_number({**self.types, **extra})

    def key_frame(self) -> pl.DataFrame:
        """The table's rows as their keys (`k0`, `k1`, ...), endpoints (`src`, `tgt`) and row
        numbers (`row`), with the attribute columns."""
        P = _P
        frame = pl.DataFrame(
            [
                self.sources.alias(P + "src").cast(pl.UInt64),
                self.targets.alias(P + "tgt").cast(pl.UInt64),
            ]
        ).hstack([self.table[n] for n in self.names])
        frame = frame.with_row_index(P + "row").with_columns(_key_exprs(self))
        return frame

    def key_text(self, values: tuple) -> str:
        """A row's key, as an error gives it, with endpoints by label."""
        shown = []
        for name, value in zip(self.key, values):
            if name in ("source", "target") and isinstance(value, int):
                try:
                    value = self.run.g._node_labels([value])[0]
                except (ValueError, KeyError, TypeError):
                    pass
            shown.append(value)
        if len(self.key) == 1:
            return f"{self.key[0]} = {shown[0]!r}"
        return f"({', '.join(self.key)}) = {tuple(shown)!r}"


def _key_exprs(table: _EdgeTable) -> list:
    """The key columns `k0`, `k1`, ... of a frame with `src` and `tgt` columns and the key's
    attribute columns (an undirected graph's ends in order, when the key has both)."""
    P = _P
    lo = pl.min_horizontal(P + "src", P + "tgt")
    hi = pl.max_horizontal(P + "src", P + "tgt")
    undirected = table.both and not table.run.rg.is_directed
    exprs = []
    for i, name in enumerate(table.key):
        if name == "source":
            expr = lo if undirected else pl.col(P + "src")
        elif name == "target":
            expr = hi if undirected else pl.col(P + "tgt")
        else:
            expr = pl.col(name)
        exprs.append(expr.alias(f"{P}k{i}"))
    return exprs


def _state_frame(table: _EdgeTable) -> pl.DataFrame:
    """The graph's timed edges, with their IDs (`id`), endpoints, start and end keys, the
    values of the table's columns (as `g_<name>`), and keys as `_EdgeTable.key_frame()` gives
    them."""
    P = _P
    rg = table.run.rg
    ids, sources, targets, starts, ends, columns = rg._edge_state(table.names)
    frame = pl.DataFrame(
        {
            P + "id": pl.Series(ids, dtype=pl.UInt64),
            P + "src": pl.Series(sources, dtype=pl.UInt64),
            P + "tgt": pl.Series(targets, dtype=pl.UInt64),
            P + "start": pl.Series(starts, dtype=pl.Int64),
            P + "end": pl.Series(ends, dtype=pl.Int64),
        }
    )
    schema = table.table.schema
    keyed = set(table.key)
    frame = frame.with_columns(
        _graph_column(P + "g_" + name, values, schema[name], name in keyed)
        for name, values in zip(table.names, columns)
    )
    frame = frame.filter(pl.col(P + "start").is_not_null())
    exprs = []
    for expr, name in zip(_key_exprs(table), table.key):
        if name not in ("source", "target"):
            expr = pl.col(P + "g_" + name).alias(expr.meta.output_name())
        exprs.append(expr)
    return frame.with_columns(exprs)


def _check_unique(table: _EdgeTable, frame: pl.DataFrame, keys: list, what: str) -> None:
    for column in keys:
        if frame[column].null_count():
            name = table.key[keys.index(column)]
            raise ValueError(
                f"the table's {name!r} column has missing values, but it's part of the key"
            )
    duplicated = frame.select(keys).is_duplicated()
    if duplicated.any():
        row = frame.filter(duplicated).row(0, named=True)
        shown = table.key_text(tuple(row[k] for k in keys))
        raise ValueError(f"{what} have the key {shown} more than once; each key can have one row")


def _diff(names: list, endpoints: bool, undirected: bool) -> pl.Expr:
    """Whether a matched row's values of `names` (and with `endpoints`, its ends) differ from
    its edge's."""
    P = _P
    exprs = [pl.col(n).ne_missing(pl.col(P + "g_" + n)) for n in names]
    if endpoints:
        if undirected:
            ends = [
                (
                    pl.min_horizontal(P + "src", P + "tgt"),
                    pl.min_horizontal(P + "gsrc", P + "gtgt"),
                ),
                (
                    pl.max_horizontal(P + "src", P + "tgt"),
                    pl.max_horizontal(P + "gsrc", P + "gtgt"),
                ),
            ]
        else:
            ends = [
                (pl.col(P + "src"), pl.col(P + "gsrc")),
                (pl.col(P + "tgt"), pl.col(P + "gtgt")),
            ]
        exprs.extend(a != b for a, b in ends)
    return pl.any_horizontal(exprs) if exprs else pl.lit(False)


def _plan_snapshot(table: _EdgeTable, at: tuple, max_ended) -> tuple[_Plan, int]:
    """Plan a sync of the graph's edges to a table of their state at a time: what to end,
    start, change and update. Returns the plan and the table's type record."""
    P = _P
    run = table.run
    start_value, at_key, end_value = at
    rows = table.key_frame()
    keys = [f"{P}k{i}" for i in range(len(table.key))]
    _check_unique(table, rows, keys, "rows")
    plan = _Plan()
    new_columns = {run.start: _value_dtype(start_value)}
    if run.open_end is not None:
        new_columns[run.end] = _value_dtype(run.open_end)
    record = table.record(new_columns)

    def insert(selected: pl.DataFrame) -> None:
        positions = selected[P + "row"]
        n = len(positions)
        times = {run.start: pl.Series(run.start, [start_value] * n, dtype=new_columns[run.start])}
        if run.open_end is not None:
            times[run.end] = pl.Series(run.end, [run.open_end] * n, dtype=new_columns[run.end])
        frame = _rows_of(table.table, positions, table.names, list(times.values()))
        names = table.names + list(times)
        base = len(plan.versions)
        plan.inserts = (frame, names, table.sources[positions], table.targets[positions])
        plan.started.extend(-(base + i + 1) for i in range(frame.height))

    if at_key is None:  # the first sync: every row starts an edge
        insert(rows)
        return plan, record

    state = _state_frame(table)
    current = state.filter(pl.col(P + "end").is_null())
    _check_unique(table, current, keys, "the graph's current edges")
    _check_ended(max_ended, current.join(rows, on=keys, how="anti").height, current.height, "edges")

    def at_text() -> str:
        return _shown(start_value)

    # Rows whose keys have current edges
    gone = current.rename({P + "src": P + "gsrc", P + "tgt": P + "gtgt"})
    matched = rows.join(gone, on=keys, how="inner")
    early = matched.filter(pl.col(P + "start") > at_key)
    if early.height:
        row = early.row(0, named=True)
        raise ValueError(
            f"the edge with the key {table.key_text(tuple(row[k] for k in keys))} started after "
            f"at={at_text()}, so the sync can't change it then"
        )
    undirected = not run.rg.is_directed
    endpoints = not table.both
    matched = matched.with_columns(
        _diff(table.tracked, endpoints, undirected).alias(P + "tracked"),
        _diff(table.untracked, False, undirected).alias(P + "untracked"),
        (pl.col(P + "start") == at_key).alias(P + "now"),
    )
    versions = matched.filter(pl.col(P + "tracked") & ~pl.col(P + "now"))
    in_place = matched.filter(
        (pl.col(P + "tracked") & pl.col(P + "now"))
        | (~pl.col(P + "tracked") & pl.col(P + "untracked"))
    )

    # New versions copy their old edges, with the row's values on top
    if versions.height:
        olds = versions[P + "id"].to_list()
        dicts = run.rg._edge_attr_dicts(olds)
        weighted = "weight" in table.names
        attrs_names = [n for n in table.names if n != "weight"]
        columns = versions.select(attrs_names).to_dict(as_series=False)
        weights = versions["weight"].to_list() if weighted else None
        sources, targets = versions[P + "src"].to_list(), versions[P + "tgt"].to_list()
        for i, old in enumerate(olds):
            attrs, weight = dicts[i]
            attrs = dict(attrs or {})
            for name in attrs_names:
                value = columns[name][i]
                if value is None:
                    attrs.pop(name, None)
                else:
                    attrs[name] = value
            attrs[run.start] = start_value
            if run.open_end is None:
                attrs.pop(run.end, None)
            else:
                attrs[run.end] = run.open_end
            if weighted:
                weight = weights[i]
            plan.versions.append((sources[i], targets[i], weight, attrs, old))
            plan.ends[old] = end_value
            plan.changed.append((old, -len(plan.versions)))

    # Values changed in place: those not tracked, or any of an edge that started at `at` (one
    # whose ends change is replaced instead)
    if in_place.height:
        names = table.tracked + table.untracked
        flags = in_place.select(
            [pl.col(n).ne_missing(pl.col(P + "g_" + n)).alias(P + "d_" + n) for n in names]
        )
        values = in_place.select(names).to_dict(as_series=False)
        moved = (
            in_place.select(_diff([], True, undirected)).to_series().to_list()
            if endpoints
            else [False] * in_place.height
        )
        ids = in_place[P + "id"].to_list()
        for i, edge_id in enumerate(ids):
            if moved[i]:
                continue
            edit = {}
            for name in names:
                if flags[P + "d_" + name][i]:
                    edit[name] = values[name][i]
            plan.edits[edge_id] = edit
            plan.updated.append(edge_id)
        moved_ids = [edge_id for edge_id, m in zip(ids, moved) if m]
        if moved_ids:
            # An edge that started at `at` and moves is taken out, and its row added in its
            # place
            plan.take.extend(moved_ids)
            plan.deleted.extend(moved_ids)
            moved_rows = in_place.filter(pl.Series(moved))
            dicts = run.rg._edge_attr_dicts(moved_ids)
            for i, (attrs, weight) in enumerate(dicts):
                row = moved_rows.row(i, named=True)
                attrs = dict(attrs or {})
                for name in table.names:
                    if name == "weight":
                        weight = row[name]
                    elif row[name] is None:
                        attrs.pop(name, None)
                    else:
                        attrs[name] = row[name]
                plan.versions.append((row[P + "src"], row[P + "tgt"], weight, attrs, moved_ids[i]))
                plan.updated.append(-len(plan.versions))

    # Rows with new keys, which mustn't overlap the keys' earlier edges
    new = rows.join(current, on=keys, how="anti")
    if new.height:
        history = (
            state.filter(pl.col(P + "end").is_not_null())
            .group_by(keys)
            .agg(
                pl.col(P + "start").max().alias(P + "last_start"),
                pl.col(P + "end").max().alias(P + "last_end"),
            )
        )
        late = new.join(history, on=keys, how="inner").filter(
            (pl.col(P + "last_end") > at_key) | (pl.col(P + "last_start") > at_key)
        )
        if late.height:
            row = late.row(0, named=True)
            raise ValueError(
                f"the key {table.key_text(tuple(row[k] for k in keys))} had an edge until after "
                f"at={at_text()}, so the sync can't start another then"
            )
        insert(new)

    # Current edges whose keys the table no longer has end (or, if they started at `at`, go)
    absent = current.join(rows, on=keys, how="anti")
    if absent.height:
        early = absent.filter(pl.col(P + "start") > at_key)
        if early.height:
            row = early.row(0, named=True)
            raise ValueError(
                f"the edge with the key {table.key_text(tuple(row[k] for k in keys))} started "
                f"after at={at_text()}, so the sync can't end it then"
            )
        now = absent.filter(pl.col(P + "start") == at_key)[P + "id"].to_list()
        plan.take.extend(now)
        plan.deleted.extend(now)
        for edge_id in absent.filter(pl.col(P + "start") < at_key)[P + "id"].to_list():
            plan.ends[edge_id] = end_value
            plan.ended.append(edge_id)
    return plan, record


def sync(
    graph: "Graph",
    data,
    at,
    source: str = "source",
    target: str = "target",
    key=None,
    track=None,
    weight: Optional[str] = None,
    rel: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    nodes=None,
    node_key: str = "label",
    node_time: Optional[str] = None,
    node_end: Optional[str] = None,
    auto_create_nodes: Optional[bool] = None,
    max_ended: Optional[float] = 0.5,
    dry_run: bool = False,
    method: str = "sync",
    code: Optional[str] = None,
) -> Changes:
    """Sync the graph's edges (and nodes) to tables of their state at a time (`g.time.sync()`)."""
    _check_fraction(max_ended)
    frame = _edge_frame(data, "rows")
    node_frame = None if nodes is None else _edge_frame(nodes, "nodes")
    if auto_create_nodes is None:
        auto_create_nodes = nodes is None
    if code is None:
        code = _code(
            f"G.time.{method}",
            _rows(frame),
            [
                ("at", at, _REQUIRED),
                ("source", source, "source"),
                ("target", target, "target"),
                ("key", key, None),
                ("track", track, None),
                ("weight", weight, None),
                ("rel", rel, None),
                ("start", start, None),
                ("end", end, None),
                ("nodes", None if node_frame is None else _Rows(node_frame), None),
                ("node_key", node_key, "label"),
                ("node_time", node_time, None),
                ("node_end", node_end, None),
                ("auto_create_nodes", auto_create_nodes, nodes is None),
                ("max_ended", max_ended, 0.5),
            ],
        )

    def body(run: _Run) -> None:
        run.edge_names(start, end)
        if node_frame is not None:
            run.node_names(node_time, node_end)
        moment = run.clock.at(at)
        run.changes.at = moment[0]
        node_plan = None
        if node_frame is not None:
            node_plan = _plan_node_snapshot(run, node_frame, node_key, moment, max_ended)
            _write_nodes(run, node_plan, first=True)
        table = _EdgeTable(run, frame, source, target, key, track, weight, rel, auto_create_nodes)
        plan, record = _plan_snapshot(table, moment, max_ended)
        _write_edges(run, plan, record)
        if node_plan is not None:
            _write_nodes(run, node_plan, first=False)

    return _execute(graph, method, code, dry_run, body, sync_time=_sync_time(graph, at))


def _sync_time(graph: "Graph", at):
    """`at` as a sync records it: as the graph's kind of time, when it has one."""
    config = graph._graph._time_config()
    if config is None:
        return at
    times = _Times(graph, config)
    bound = times.bound(at, "at")
    return times.order[bound] if times.kind == "ordinal" else bound


# --- Change feeds ----------------------------------------------------------------------------


def _feed(run: _Run, frame: pl.DataFrame, time: str, op: str, ops) -> tuple:
    """A change feed's rows in the order they're applied (by time, and in the table's order at
    one time): the frame, its operations and its times as `_Clock.many()` gives them."""
    for setting, name in (("time", time), ("op", op)):
        if not isinstance(name, str):
            raise TypeError(f"{setting}= must be a column name, not {type(name).__name__}")
        if name not in frame.columns:
            raise ValueError(f"the changes have no {name!r} column ({setting}=)")
    if ops is None:
        table = _OPS
    else:
        if not isinstance(ops, dict):
            raise TypeError(f"ops= must be a dict, not {type(ops).__name__}")
        for code, meaning in ops.items():
            if meaning not in ("insert", "update", "delete"):
                raise ValueError(
                    f"ops= maps {code!r} to {meaning!r}, but an operation is 'insert', 'update' "
                    "or 'delete'"
                )
        table = ops
    if frame[time].null_count():
        raise ValueError(f"the {time!r} column has missing values, but each change needs a time")
    values = frame[time].to_list()
    starts, keys, ends = run.clock.many(values, "time")
    order = sorted(range(len(keys)), key=keys.__getitem__)
    operations = []
    for i, code in enumerate(frame[op].to_list()):
        found = table.get(code)
        if found is None and ops is None and isinstance(code, str):
            found = table.get(code.lower())
        if found is None:
            raise ValueError(
                f"row {i} has the operation {code!r}, which isn't 'insert', 'update' or "
                "'delete' (ops= says what other codes mean)"
            )
        operations.append(found)
    return order, operations, starts, keys, ends


def apply_changes(
    graph: "Graph",
    data,
    time: str = "at",
    op: str = "op",
    ops: Optional[dict] = None,
    source: str = "source",
    target: str = "target",
    key=None,
    track=None,
    weight: Optional[str] = None,
    rel: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    auto_create_nodes: bool = True,
    dry_run: bool = False,
) -> Changes:
    """Apply a feed of changes to the graph's edges (`g.time.apply_changes()`)."""
    frame = _edge_frame(data, "changes")
    code = _code(
        "G.time.apply_changes",
        _rows(frame, "change"),
        [
            ("time", time, "at"),
            ("op", op, "op"),
            ("ops", ops, None),
            ("source", source, "source"),
            ("target", target, "target"),
            ("key", key, None),
            ("track", track, None),
            ("weight", weight, None),
            ("rel", rel, None),
            ("start", start, None),
            ("end", end, None),
            ("auto_create_nodes", auto_create_nodes, True),
        ],
    )
    last = []

    def body(run: _Run) -> None:
        run.edge_names(start, end)
        order, operations, starts, keys, ends = _feed(run, frame, time, op, ops)
        if order:
            run.changes.since, run.changes.at = starts[order[0]], starts[order[-1]]
            last.append(starts[order[-1]])
        table = _EdgeTable(
            run, frame, source, target, key, track, weight, rel, auto_create_nodes, skip=(time, op)
        )
        plan, record = _plan_feed(table, order, operations, starts, keys, ends)
        _write_edges(run, plan, record)

    changes = _execute(graph, "apply_changes", code, dry_run, body)
    if not dry_run and last:
        state = _state(graph)
        state.times.append(last[0])
        state.last.times_len = len(state.times) - 1
    return changes


def _plan_feed(
    table: _EdgeTable, order: list, operations: list, starts: list, keys: list, ends: list
) -> tuple[_Plan, int]:
    """Plan a change feed: each change in turn, against the graph's edges and the versions the
    earlier changes made."""
    P = _P
    run = table.run
    plan = _Plan()
    record = table.record({run.start: _value_dtype(starts[0])} if starts else {})
    rows = table.key_frame()
    key_columns = [f"{P}k{i}" for i in range(len(table.key))]
    for column in key_columns:
        if rows[column].null_count():
            name = table.key[key_columns.index(column)]
            raise ValueError(
                f"the table's {name!r} column has missing values, but it's part of the key"
            )
    row_keys = list(rows.select(key_columns).iter_rows())

    # The graph's edges with the feed's keys: the current one of each, and when the others
    # started and ended
    current: dict = {}  # key: [reference, start key]
    latest: dict = {}  # key: (last start, last end) of the ended edges
    if run.clock.times is not None:
        state = _state_frame(table)
        state = state.join(rows.select(key_columns).unique(), on=key_columns, how="semi")
        open_edges = state.filter(pl.col(P + "end").is_null())
        _check_unique(table, open_edges, key_columns, "the graph's current edges")
        for row in open_edges.select(key_columns + [P + "id", P + "start"]).iter_rows():
            current[row[:-2]] = [row[-2], row[-1]]
        history = (
            state.filter(pl.col(P + "end").is_not_null())
            .group_by(key_columns)
            .agg(pl.col(P + "start").max(), pl.col(P + "end").max())
        )
        for row in history.iter_rows():
            latest[row[:-2]] = (row[-2], row[-1])
    olds = [ref for ref, _ in current.values()]
    attrs_of: dict = {}  # an existing edge's attributes and weight, as the feed leaves them
    for edge_id, (attrs, weight) in zip(olds, run.rg._edge_attr_dicts(olds)):
        attrs_of[edge_id] = [dict(attrs or {}), weight]

    names = table.names
    attr_names = [n for n in names if n != "weight"]
    weighted = "weight" in names
    columns = rows.select(names).to_dict(as_series=False)
    sources, targets = rows[P + "src"].to_list(), rows[P + "tgt"].to_list()
    undirected = not run.rg.is_directed
    endpoints = not table.both
    updated: set = set()

    def where(i) -> str:
        return f"row {i} ({operations[i]} of {table.key_text(row_keys[i])} at {_shown(starts[i])})"

    def values(ref):
        """The attributes and weight of an edge, existing or new."""
        if ref >= 0:
            return attrs_of[ref]
        version = plan.versions[-ref - 1]
        return [version[3], version[2]]

    def ends_of(ref) -> tuple:
        if ref >= 0:
            return run.g._graph.get_edge(ref).source, run.g._graph.get_edge(ref).target
        version = plan.versions[-ref - 1]
        return version[0], version[1]

    def end_at(ref, i) -> None:
        if ref >= 0:
            plan.ends[ref] = ends[i]
        else:
            version = plan.versions[-ref - 1]
            version[3][run.end] = ends[i]

    def new_version(i, attrs: dict, weight, based_on) -> int:
        attrs = dict(attrs)
        for name in attr_names:
            value = columns[name][i]
            if value is None:
                attrs.pop(name, None)
            else:
                attrs[name] = value
        if weighted:
            weight = columns["weight"][i]
        attrs[run.start] = starts[i]
        if run.open_end is None:
            attrs.pop(run.end, None)
        else:
            attrs[run.end] = run.open_end
        plan.versions.append((sources[i], targets[i], weight, attrs, based_on))
        return -len(plan.versions)

    def same_ends(i, ref) -> bool:
        a, b = ends_of(ref)
        s, t = sources[i], targets[i]
        if undirected:
            return {a, b} == {s, t} and sorted((a, b)) == sorted((s, t))
        return (a, b) == (s, t)

    # An insert of a key the graph and the rest of the feed don't have needs no checks, so
    # those (as in a first load) are added together, as a table's rows
    counts = rows.group_by(key_columns).len(name=P + "n")
    once = rows.join(counts, on=key_columns, how="left")[P + "n"].to_list()
    solo = [
        operations[i] == "insert" and once[i] == 1 and k not in current and k not in latest
        for i, k in enumerate(row_keys)
    ]

    for i in order:
        if solo[i]:
            continue
        k, at_key, operation = row_keys[i], keys[i], operations[i]
        found = current.get(k)
        if operation == "insert":
            if found is not None:
                raise ValueError(f"{where(i)}: the key has a current edge")
            last_start, last_end = latest.get(k, (None, None))
            if (last_end is not None and at_key < last_end) or (
                last_start is not None and at_key < last_start
            ):
                raise ValueError(f"{where(i)}: the key had an edge until after then")
            ref = new_version(i, {}, None, None)
            plan.started.append(ref)
            current[k] = [ref, at_key]
            continue
        if found is None:
            raise ValueError(f"{where(i)}: the key has no current edge")
        ref, start_key = found
        if at_key < start_key:
            raise ValueError(f"{where(i)}: the key's current edge starts after then")
        if operation == "delete":
            current.pop(k)
            if at_key == start_key:
                if ref >= 0:
                    plan.take.append(ref)
                    plan.deleted.append(ref)
                    plan.edits.pop(ref, None)
                    if ref in plan.updated:
                        plan.updated.remove(ref)
                else:
                    plan.dropped.add(-ref - 1)
                    for pair in [p for p in plan.changed if p[1] == ref]:
                        plan.changed.remove(pair)
                        plan.ended.append(pair[0])
                latest[k] = (start_key, at_key)
            else:
                end_at(ref, i)
                plan.ended.append(ref)
                latest[k] = (start_key, at_key)
            continue
        # An update
        attrs, weight = values(ref)
        diffs = {}
        for name in attr_names:
            if not _same(attrs.get(name), columns[name][i]):
                diffs[name] = columns[name][i]
        if weighted and not _same(weight, columns["weight"][i]):
            diffs["weight"] = columns["weight"][i]
        moved = endpoints and not same_ends(i, ref)
        tracked = moved or any(name in diffs for name in table.tracked)
        if not diffs and not moved:
            continue
        if tracked and at_key > start_key:
            end_at(ref, i)
            new = new_version(i, attrs, weight, ref if ref >= 0 else None)
            plan.changed.append((ref, new))
            current[k] = [new, at_key]
            latest[k] = (start_key, at_key)
        elif moved:
            # It started now, so it's replaced by an edge between the new ends
            if ref >= 0:
                plan.take.append(ref)
                plan.deleted.append(ref)
                plan.edits.pop(ref, None)
            else:
                plan.dropped.add(-ref - 1)
            new = new_version(i, attrs, weight, ref if ref >= 0 else None)
            plan.versions[-new - 1][3][run.start] = starts[i]
            plan.updated.append(new)
            current[k] = [new, at_key]
        else:
            if ref >= 0:
                edit = plan.edits.setdefault(ref, {})
                for name, value in diffs.items():
                    edit[name] = value
                    if name == "weight":
                        attrs_of[ref][1] = value
                    elif value is None:
                        attrs_of[ref][0].pop(name, None)
                    else:
                        attrs_of[ref][0][name] = value
            else:
                version = plan.versions[-ref - 1]
                for name, value in diffs.items():
                    if name == "weight":
                        plan.versions[-ref - 1] = (*version[:2], value, *version[3:])
                        version = plan.versions[-ref - 1]
                    elif value is None:
                        version[3].pop(name, None)
                    else:
                        version[3][name] = value
            if ref not in updated:
                updated.add(ref)
                plan.updated.append(ref)
    positions = [i for i in order if solo[i]]
    if positions:
        dtype = _value_dtype(starts[0])
        times = [pl.Series(run.start, [starts[i] for i in positions], dtype=dtype)]
        if run.open_end is not None:
            end_dtype = _value_dtype(run.open_end)
            times.append(pl.Series(run.end, [run.open_end] * len(positions), dtype=end_dtype))
        frame = _rows_of(table.table, positions, names, times)
        plan.inserts = (
            frame,
            names + [t.name for t in times],
            table.sources[positions],
            table.targets[positions],
        )
        base = len(plan.versions)
        plan.started.extend(-(base + n + 1) for n in range(len(positions)))
    # A new edge's references among the dropped are left out of the summary
    gone = {-(i + 1) for i in plan.dropped}
    plan.started = [r for r in plan.started if r not in gone]
    plan.ended = [r for r in plan.ended if r not in gone]
    plan.updated = [r for r in plan.updated if r not in gone]
    plan.changed = [(a, b) for a, b in plan.changed if a not in gone and b not in gone]
    return plan, record


# --- Nodes -----------------------------------------------------------------------------------


class _NodePlan:
    """The writes of a change to the nodes: those to add (labels and attributes), to edit in
    place (with lifetimes reopened and gaps), and, last, to end."""

    def __init__(self):
        self.labels: list = []
        self.attrs: list = []
        self.edits: dict[int, dict] = {}
        self.gaps: dict[int, list] = {}
        self.ends: dict[int, Any] = {}
        self.end_keys: dict[int, Any] = {}  # an ended node's time, as a key, for end_edges
        self.returned: list[int] = []
        self.updated: list[int] = []
        self.ended: list[int] = []
        self.record = 0
        self.end_edges = False
        self.stamp: Optional[tuple] = None  # (attribute, time) written to what's ended


class _NodeTable:
    """A table of nodes read for a sync or a change feed: its key, its attribute columns and the
    graph's nodes by key, with their lifetimes."""

    def __init__(self, run: _Run, frame: pl.DataFrame, key: str, skip: tuple = ()):
        if not isinstance(key, str):
            raise TypeError(f"key= must be a column name, not {type(key).__name__}")
        if key not in frame.columns:
            raise ValueError(f"the table of nodes has no {key!r} column (key=)")
        if frame[key].null_count():
            raise ValueError(f"the {key!r} column has missing values, but it's the nodes' key")
        self.run, self.frame, self.key = run, frame, key
        names = [c for c in frame.columns if c not in ("id", "label", *skip) or c == key]
        if key == "label":
            names.remove("label")
        for name in names:
            if name in (run.node_time, run.node_end):
                raise ValueError(
                    f"the table of nodes has a {name!r} column, but that's the attribute that "
                    "holds the nodes' lifetimes, which the sync writes"
                )
        self.names = names
        values = frame[key].to_list()
        if key == "label":
            values = [v if isinstance(v, str) else str(v) for v in values]
        self.keys = values
        self.labels = (
            values
            if key == "label"
            else (
                [v if v is None or isinstance(v, str) else str(v) for v in frame["label"].to_list()]
                if "label" in frame.columns
                else [str(v) for v in values]
            )
        )
        self.columns = frame.select(names).to_dict(as_series=False)
        # The graph's nodes by key, with their declared lifetimes as keys (none if they can't
        # be read yet) and gaps
        rg = run.rg
        if key == "label":
            self.index = {label: node_id for node_id, label in rg.get_all_labels().items()}
        else:
            self.index = {}
            for node_id, value in rg.node_attr_values(key):
                if value is None:
                    continue
                if value in self.index:
                    raise ValueError(
                        f"two nodes have {key} = {value!r}, so the table's rows can't be "
                        "matched to the nodes by it"
                    )
                self.index[value] = node_id
        self.read_lifetimes()
        types = {name: frame.schema[name] for name in names}
        self.types = types

    def read_lifetimes(self) -> None:
        """Read the nodes' declared lifetimes, as keys (none if the graph can't read them yet),
        and their gaps."""
        config = self.run.rg._time_config()
        self.starts: dict = {}
        self.ends: dict = {}
        self.gaps: dict = {}
        if config is not None and config["node_time"] is not None:
            ids, starts, ends, gaps = self.run.rg._node_time_keys()
            self.starts = dict(zip(ids, starts))
            if config["node_end"] is not None:
                self.ends = dict(zip(ids, ends))
            self.gaps = {i: g for i, g in zip(ids, gaps) if g}

    def label_of(self, node_id: int) -> str:
        return self.run.g._node_labels([node_id])[0]

    def row_attrs(self, i: int) -> dict:
        return {n: self.columns[n][i] for n in self.names if self.columns[n][i] is not None}

    def diffs(self, node_id: int, i: int, attrs: dict) -> dict:
        out = {}
        for name in self.names:
            value = self.columns[name][i]
            if not _same(attrs.get(name), value):
                out[name] = value
        return out


def _incident(run: _Run) -> set:
    """The nodes with an edge."""
    _, sources, targets, *_ = run.rg._edge_state([])
    return set(sources) | set(targets)


def _plan_node_snapshot(
    run: _Run, frame: pl.DataFrame, key: str, at: tuple, max_ended, end_edges: bool = False
) -> _NodePlan:
    """Plan a sync of the graph's nodes to a table of their state at a time."""
    start_value, at_key, end_value = at
    table = _NodeTable(run, frame, key)
    if len(set(table.keys)) != len(table.keys):
        seen = set()
        for value in table.keys:
            if value in seen:
                raise ValueError(
                    f"the table of nodes has {key} = {value!r} more than once; each node can "
                    "have one row"
                )
            seen.add(value)
    plan = _NodePlan()
    plan.end_edges = end_edges
    plan.record = _record_number({**table.types, run.node_time: _value_dtype(start_value)})
    current = [n for n in table.index.values() if table.ends.get(n) is None]
    in_table = set()
    matched = [table.index.get(v) for v in table.keys]
    _check_ended(
        max_ended,
        len(set(current) - {m for m in matched if m is not None}),
        len(current),
        "nodes",
    )
    existing = [m for m in matched if m is not None]
    dicts = dict(zip(existing, (a for a, _ in run.rg._node_attr_dicts(existing))))
    incident = None
    for i, node_id in enumerate(matched):
        if node_id is None:
            attrs = table.row_attrs(i)
            attrs[run.node_time] = start_value
            if run.open_end is not None:
                attrs[run.node_end] = run.open_end
            plan.labels.append(table.labels[i])
            plan.attrs.append(attrs)
            continue
        in_table.add(node_id)
        edit = table.diffs(node_id, i, dicts[node_id] or {})
        ended = table.ends.get(node_id)
        if ended is not None:
            if at_key < ended:
                raise ValueError(
                    f"node {table.label_of(node_id)!r} ended after at={_shown(start_value)}, so "
                    "the sync can't bring it back then"
                )
            edit[run.node_end] = run.open_end
            if at_key > ended:
                plan.gaps[node_id] = list(table.gaps.get(node_id, [])) + [(ended, at_key)]
            plan.returned.append(node_id)
        elif table.starts.get(node_id) is None:
            # A node with no start and no edges starts now
            if incident is None:
                incident = _incident(run)
            if node_id not in incident:
                edit[run.node_time] = start_value
        if edit:
            plan.edits[node_id] = edit
            if ended is None:
                plan.updated.append(node_id)
    for node_id in current:
        if node_id in in_table:
            continue
        start = table.starts.get(node_id)
        if start is not None and at_key is not None and at_key <= start:
            raise ValueError(
                f"node {table.label_of(node_id)!r} started at or after at={_shown(start_value)}, "
                "so the sync can't end it then"
            )
        plan.ends[node_id] = end_value
        plan.end_keys[node_id] = at_key
        plan.ended.append(node_id)
    return plan


def _write_nodes(run: _Run, plan: _NodePlan, first: bool) -> None:
    """Make a node plan's writes: with `first`, the additions and edits, and otherwise the
    endings (and the edges they end)."""
    rg = run.rg
    changes = run.changes
    if first:
        if plan.labels:
            begin = rg._addition_mark()
            first_id = begin[2]
            rg.add_nodes_from(plan.labels, plan.attrs)
            rg._stamp_types(begin, plan.record, 0)
            changes.nodes_added.extend(range(first_id, first_id + len(plan.labels)))
            run.wrote_times = True
        if plan.edits:
            run.save_nodes(plan.edits)
            rg._update_nodes(
                [(i, {k: v for k, v in d.items() if v is not None}) for i, d in plan.edits.items()]
            )
            popped = {i: [k for k, v in d.items() if v is None] for i, d in plan.edits.items()}
            _pop_node_attrs(rg, {i: names for i, names in popped.items() if names})
            ids = list(plan.edits)
            rg._set_types(True, ids, _merged_records((run.nodes[i][2] for i in ids), plan.record))
            run.wrote_times = True
        if plan.gaps:
            rg._set_node_gaps(list(plan.gaps.items()))
        changes.nodes_returned.extend(plan.returned)
        changes.nodes_updated.extend(plan.updated)
        return
    if not plan.ends:
        return
    # The edges first, so that a graph whose violations raise never has them in between
    if plan.end_edges and run.clock.times is not None:
        edges = _Plan()
        ids, sources, targets, starts, ends, _ = rg._edge_state([])
        for edge_id, s, t, start, end in zip(ids, sources, targets, starts, ends):
            if start is None or end is not None:
                continue
            for node in (s, t):
                at_key = plan.end_keys.get(node)
                if at_key is not None and start < at_key:
                    edges.ends[edge_id] = plan.ends[node]
                    edges.ended.append(edge_id)
                    break
        if edges.ends:
            _write_edges(run, edges, _stamp_edits(edges, plan.stamp))
    run.save_nodes(plan.ends)
    stamp = {} if plan.stamp is None else dict([plan.stamp])
    rg._update_nodes([(i, {run.node_end: v, **stamp}) for i, v in plan.ends.items()])
    end_record = _record_number(
        {run.node_end: _value_dtype(next(iter(plan.ends.values())))}
        | {name: _value_dtype(v) for name, v in stamp.items()}
    )
    ids = list(plan.ends)
    rg._set_types(True, ids, _merged_records((run.nodes[i][2] for i in ids), end_record))
    changes.nodes_ended.extend(plan.ended)
    run.wrote_times = True


def sync_nodes(
    graph: "Graph",
    data,
    at,
    key: str = "label",
    node_time: Optional[str] = None,
    node_end: Optional[str] = None,
    end_edges: bool = False,
    max_ended: Optional[float] = 0.5,
    dry_run: bool = False,
) -> Changes:
    """Sync the graph's nodes to a table of their state at a time (`g.time.sync_nodes()`)."""
    _check_fraction(max_ended)
    frame = _edge_frame(data, "nodes")
    code = _code(
        "G.time.sync_nodes",
        _rows(frame),
        [
            ("at", at, _REQUIRED),
            ("key", key, "label"),
            ("node_time", node_time, None),
            ("node_end", node_end, None),
            ("end_edges", end_edges, False),
            ("max_ended", max_ended, 0.5),
        ],
    )

    def body(run: _Run) -> None:
        run.node_names(node_time, node_end)
        moment = run.clock.at(at)
        run.changes.at = moment[0]
        plan = _plan_node_snapshot(run, frame, key, moment, max_ended, end_edges)
        _write_nodes(run, plan, first=True)
        _write_nodes(run, plan, first=False)

    return _execute(graph, "sync_nodes", code, dry_run, body, sync_time=_sync_time(graph, at))


def apply_node_changes(
    graph: "Graph",
    data,
    time: str = "at",
    op: str = "op",
    ops: Optional[dict] = None,
    key: str = "label",
    node_time: Optional[str] = None,
    node_end: Optional[str] = None,
    end_edges: bool = False,
    dry_run: bool = False,
) -> Changes:
    """Apply a feed of changes to the graph's nodes (`g.time.apply_node_changes()`)."""
    frame = _edge_frame(data, "changes")
    code = _code(
        "G.time.apply_node_changes",
        _rows(frame, "change"),
        [
            ("time", time, "at"),
            ("op", op, "op"),
            ("ops", ops, None),
            ("key", key, "label"),
            ("node_time", node_time, None),
            ("node_end", node_end, None),
            ("end_edges", end_edges, False),
        ],
    )
    last = []

    def body(run: _Run) -> None:
        run.node_names(node_time, node_end)
        order, operations, starts, keys, ends = _feed(run, frame, time, op, ops)
        if order:
            run.changes.since, run.changes.at = starts[order[0]], starts[order[-1]]
            last.append(starts[order[-1]])
        table = _NodeTable(run, frame, key, skip=(time, op))
        values = frame[time].to_list()
        _apply_node_feed(run, table, order, operations, values, starts, keys, ends, end_edges)

    changes = _execute(graph, "apply_node_changes", code, dry_run, body)
    if not dry_run and last:
        state = _state(graph)
        state.times.append(last[0])
        state.last.times_len = len(state.times) - 1
    return changes


def _apply_node_feed(
    run: _Run,
    table: _NodeTable,
    order: list,
    operations: list,
    values: list,
    starts: list,
    keys: list,
    ends: list,
    end_edges: bool,
) -> None:
    """Apply a feed of node changes a time at a time: the changes at each time are written
    together, as a sync's are."""
    by_time: dict = {}
    for i in order:
        by_time.setdefault(keys[i], []).append(i)
    record = _record_number(
        {**table.types, run.node_time: _value_dtype(starts[order[0]])} if order else table.types
    )
    for rows in by_time.values():
        at_key = keys[rows[0]]
        plan = _NodePlan()
        plan.record = record
        plan.end_edges = end_edges
        added: dict = {}  # key: index among the plan's new nodes
        for i in rows:
            k, operation = table.keys[i], operations[i]
            node_id = table.index.get(k)
            where = f"row {i} ({operation} of {table.key} = {k!r} at {_shown(starts[i])})"
            ended = None if node_id is None else table.ends.get(node_id)
            current = node_id is not None and ended is None and node_id not in plan.ends
            if operation == "insert":
                if k in added or current:
                    raise ValueError(f"{where}: the node is current")
                if node_id is None or node_id in plan.ends:
                    if node_id is not None:
                        raise ValueError(f"{where}: the node ended at the same time")
                    attrs = table.row_attrs(i)
                    attrs[run.node_time] = starts[i]
                    if run.open_end is not None:
                        attrs[run.node_end] = run.open_end
                    added[k] = len(plan.labels)
                    plan.labels.append(table.labels[i])
                    plan.attrs.append(attrs)
                    continue
                if at_key < ended:
                    raise ValueError(f"{where}: the node ended after then")
                attrs = run.rg._node_attr_dicts([node_id])[0][0] or {}
                edit = table.diffs(node_id, i, attrs)
                edit[run.node_end] = run.open_end
                if at_key > ended:
                    plan.gaps[node_id] = list(table.gaps.get(node_id, [])) + [(ended, at_key)]
                plan.edits[node_id] = edit
                plan.returned.append(node_id)
                continue
            if k in added:
                attrs = plan.attrs[added[k]]
                if operation == "delete":
                    raise ValueError(f"{where}: the node started at the same time")
                for name, value in table.row_attrs(i).items():
                    attrs[name] = value
                for name in table.names:
                    if table.columns[name][i] is None:
                        attrs.pop(name, None)
                continue
            if not current:
                raise ValueError(f"{where}: the node isn't current")
            if operation == "delete":
                start = table.starts.get(node_id)
                if start is not None and at_key <= start:
                    raise ValueError(f"{where}: the node started at or after then")
                plan.ends[node_id] = ends[i]
                plan.end_keys[node_id] = at_key
                plan.ended.append(node_id)
                continue
            attrs = dict(run.rg._node_attr_dicts([node_id])[0][0] or {})
            attrs.update(plan.edits.get(node_id, {}))
            edit = table.diffs(node_id, i, attrs)
            if edit:
                plan.edits.setdefault(node_id, {}).update(edit)
                if node_id not in plan.updated and node_id not in plan.returned:
                    plan.updated.append(node_id)
        _write_nodes(run, plan, first=True)
        _write_nodes(run, plan, first=False)
        # What the next time's changes see
        if plan.labels:
            new_ids = run.changes.nodes_added[-len(plan.labels) :]
            for (k, index), node_id in zip(sorted(added.items(), key=lambda p: p[1]), new_ids):
                table.index[k] = node_id
                table.starts[node_id] = at_key
        for node_id in plan.ends:
            table.ends[node_id] = at_key
        for node_id in plan.returned:
            table.ends[node_id] = None
            if node_id in plan.gaps:
                table.gaps[node_id] = plan.gaps[node_id]
        if run.new_config is not None and run.wrote_times:
            # The graph gets its node lifetimes now, so that the later changes' times (and
            # gaps) are read as it reads them
            run.apply_config()
            run.new_config = None
            run.clock = _Clock(run.g, run.rg._time_config())
            _, keys[:], ends[:] = run.clock.many(values, "time")
            table.read_lifetimes()


# --- Ending edges and nodes ------------------------------------------------------------------


def _stamp_edits(plan: _Plan, stamp: Optional[tuple]) -> int:
    """Write the attribute and time `stamp` (a clock's `record_as=`) to the edges a plan ends,
    giving the type record of the edits."""
    if stamp is None:
        return 0
    name, value = stamp
    for edge_id in plan.ends:
        plan.edits.setdefault(edge_id, {})[name] = value
    return _record_number({name: _value_dtype(value)})


def end_edges(
    graph: "Graph", edges, at, dry_run: bool = False, stamp: Optional[tuple] = None
) -> Changes:
    """End open edges at a time (`g.time.end_edges()`), writing `stamp`, `(attribute, time)`,
    to them if it's given."""
    ids = _edge_ids(edges)
    code = _code(
        "G.time.end_edges",
        repr(edges if not isinstance(edges, range) else ids),
        [("at", at, _REQUIRED)],
    )

    def body(run: _Run) -> None:
        if run.config is None:
            raise ValueError(NO_TIME)
        run.edge_names(None, None)
        start_value, at_key, end_value = run.clock.at(at)
        run.changes.at = start_value
        plan = _Plan()
        edge_ids, _, _, starts, ends, _ = run.rg._edge_state([])
        state = dict(zip(edge_ids, zip(starts, ends)))
        for edge_id in ids:
            if edge_id not in state:
                raise EdgeNotFoundError(f"Edge with ID {edge_id} does not exist")
            start, end = state[edge_id]
            if start is None:
                raise ValueError(f"edge {edge_id} is untimed, so it can't be ended")
            if end is not None:
                raise ValueError(f"edge {edge_id} has already ended")
            if start >= at_key:
                raise ValueError(
                    f"edge {edge_id} starts at or after at={_shown(start_value)}, so it can't "
                    "end then (remove it instead)"
                )
            plan.ends[edge_id] = end_value
            plan.ended.append(edge_id)
        _write_edges(run, plan, _stamp_edits(plan, stamp))

    return _execute(graph, "end_edges", code, dry_run, body)


def end_nodes(
    graph: "Graph",
    nodes,
    at,
    end_edges: bool = False,
    dry_run: bool = False,
    stamp: Optional[tuple] = None,
) -> Changes:
    """End nodes at a time (`g.time.end_nodes()`), writing `stamp`, `(attribute, time)`, to them
    (and the edges they end) if it's given."""
    if isinstance(nodes, (str, int)) and not isinstance(nodes, bool):
        nodes = [nodes]
    nodes = list(nodes)
    code = _code(
        "G.time.end_nodes", repr(nodes), [("at", at, _REQUIRED), ("end_edges", end_edges, False)]
    )

    def body(run: _Run) -> None:
        if run.config is None:
            raise ValueError(NO_TIME)
        run.node_names(None, None)
        ids = graph._resolve_node_ids(nodes)
        start_value, at_key, end_value = run.clock.at(at)
        run.changes.at = start_value
        plan = _NodePlan()
        plan.end_edges = end_edges
        plan.stamp = stamp
        config = run.config
        starts, ends = {}, {}
        if config["node_time"] is not None:
            all_ids, s, e, _ = run.rg._node_time_keys()
            starts = dict(zip(all_ids, s))
            if config["node_end"] is not None:
                ends = dict(zip(all_ids, e))
        for node_id in dict.fromkeys(ids):
            label = graph._node_label(node_id)
            if ends.get(node_id) is not None:
                raise ValueError(f"node {label!r} has already ended")
            start = starts.get(node_id)
            if start is not None and start >= at_key:
                raise ValueError(
                    f"node {label!r} starts at or after at={_shown(start_value)}, so it can't "
                    "end then"
                )
            plan.ends[node_id] = end_value
            plan.end_keys[node_id] = at_key
            plan.ended.append(node_id)
        _write_nodes(run, plan, first=False)

    return _execute(graph, "end_nodes", code, dry_run, body)


def prune(graph: "Graph", before, drop_isolated: bool = False, dry_run: bool = False) -> Changes:
    """Delete the graph's history before a time (`g.time.prune()`)."""
    if not isinstance(drop_isolated, bool):
        raise TypeError(f"drop_isolated= must be True or False, not {type(drop_isolated).__name__}")
    code = _code("G.time.prune", repr(before), [("drop_isolated", drop_isolated, False)])

    def body(run: _Run) -> None:
        if run.config is None:
            raise ValueError(NO_TIME)
        rg = run.rg
        config = run.config
        start_value, key, _ = run.clock.at(before, "before")
        run.changes.at = start_value
        run.kind = KIND_REMOVE
        run.pruned = (key, start_value)
        node_ids, node_starts, node_ends, node_gaps = (
            rg._node_time_keys() if config["node_time"] is not None else ([], [], [], [])
        )
        dead = [n for n, s, e in zip(node_ids, node_starts, node_ends) if _wholly_before(s, e, key)]
        gone_nodes = set(dead)
        edge_ids, sources, targets, starts, ends, _ = rg._edge_state([])
        gone = []
        had, left = set(), set()
        for edge_id, s, t, start, end in zip(edge_ids, sources, targets, starts, ends):
            had.update((s, t))
            if _wholly_before(start, end, key) or s in gone_nodes or t in gone_nodes:
                gone.append(edge_id)
            else:
                left.update((s, t))
        if drop_isolated:
            declared = {
                n
                for n, s, e in zip(node_ids, node_starts, node_ends)
                if s is not None or e is not None
            }
            dead.extend(sorted(had - left - gone_nodes - declared))
        # The spans of the nodes that left and came back that are wholly before the time
        trims = {}
        for n, gaps in zip(node_ids, node_gaps):
            if n in gone_nodes or not gaps:
                continue
            k = sum(1 for gap_start, _ in gaps if gap_start <= key)
            if k:
                trims[n] = (k, gaps)
        run.take(gone)
        run.take_nodes(dead)
        run.changes.deleted.extend(gone)
        run.changes.nodes_deleted.extend(dead)
        if trims:
            # Each starts again when it came back after the last of them
            times = run.clock.times
            spans: dict = {}
            for n, s in zip(*rg._node_spans()[:2]):
                if n in trims:
                    spans.setdefault(n, []).append(s)
            plan = _NodePlan()
            for n, (k, gaps) in trims.items():
                start = spans[n][k - len(gaps) - 1]
                value = times.order[start] if times.kind == "ordinal" else times._decode([start])[0]
                plan.edits[n] = {config["node_time"]: value}
                plan.gaps[n] = gaps[k:]
                plan.updated.append(n)
            plan.record = _record_number({config["node_time"]: _value_dtype(value)})
            _write_nodes(run, plan, first=True)

    return _execute(graph, "prune", code, dry_run, body)


def _wholly_before(start, end, key) -> bool:
    """Whether a span or event, with keys `start` and `end`, is over before the time `key`: a
    span ends at or before it, and an event is before it."""
    return end is not None and (end < key or end == key != start)


def _edge_ids(edges) -> list[int]:
    if isinstance(edges, bool):
        raise TypeError("edges= must be an edge ID or a list of them, not bool")
    if isinstance(edges, numbers.Integral):
        return [int(edges)]
    ids = list(edges)
    for edge_id in ids:
        if isinstance(edge_id, bool) or not isinstance(edge_id, numbers.Integral):
            raise TypeError(f"an edge is given by its ID, an integer, not {type(edge_id).__name__}")
    return [int(i) for i in ids]


# --- Node lifetimes ---------------------------------------------------------------------------


def node_lifetimes(graph: "Graph", times: _Times) -> pl.DataFrame:
    """The spans of the nodes' lifetimes (`g.time.node_lifetimes()`)."""
    ids, starts, ends, inferred = graph._graph._node_spans()
    if times.kind == "ordinal":
        inclusive = times.config.end_inclusive is not False
        ends = [None if e is None else e - 1 if inclusive else e for e in ends]
    else:
        starts, ends = times._decode(starts), times._decode(ends)
        if times.config.end_inclusive is not False:
            ends = [None if e is None else e - times.end_step for e in ends]
    labels = graph._graph.get_all_labels()
    return pl.DataFrame(
        [
            pl.Series("id", ids, dtype=pl.UInt64),
            pl.Series("label", [labels.get(i) for i in ids], dtype=pl.String),
            times.series("start", starts),
            times.series("end", ends),
            pl.Series("start_inferred", inferred, dtype=pl.Boolean),
        ]
    )


# --- Building graphs from snapshots ------------------------------------------------------------


def from_sequence(
    cls,
    tables,
    times=None,
    source: str = "source",
    target: str = "target",
    key=None,
    track=None,
    directed: bool = True,
    weight: Optional[str] = None,
    rel: Optional[str] = None,
    start: str = _START,
    end: str = _END,
    max_ended: Optional[float] = None,
    graph_name: Optional[str] = None,
    method: str = "from_sequence",
    code: Optional[str] = None,
) -> "Graph":
    """Build a graph with time from a sequence of snapshots (`Graph.from_sequence()`)."""
    if isinstance(tables, dict):
        if times is not None:
            raise ValueError(
                "times= can't be given with a dict of tables, whose keys are the times"
            )
        pairs = list(tables.items())
    else:
        if isinstance(tables, (pl.DataFrame, pl.LazyFrame, str, bytes)):
            raise TypeError(
                "tables= must be a list (or dict) of tables, one for each snapshot; for one table "
                "with a column of times, use Graph.from_snapshots()"
            )
        tables = list(tables)
        if times is None:
            times = list(range(len(tables)))
        else:
            times = list(times)
            if len(times) != len(tables):
                raise ValueError(
                    f"times= has {len(times)} time{'s' if len(times) != 1 else ''} for "
                    f"{len(tables)} table{'s' if len(tables) != 1 else ''}"
                )
        pairs = list(zip(times, tables))
    if not pairs:
        raise ValueError("there are no snapshots")
    frames = [(t, _edge_frame(table, "snapshots")) for t, table in pairs]
    weighted = weight is not None or any("weight" in f.columns for _, f in frames)
    graph = cls(directed=directed, weighted=weighted, graph_name=graph_name)
    mark = graph._graph._addition_mark()
    with graph._no_recording():
        for t, frame in frames:
            sync(
                graph,
                frame,
                t,
                source=source,
                target=target,
                key=key,
                track=track,
                weight=weight,
                rel=rel,
                start=start if graph._graph._time_config() is None else None,
                end=end if graph._graph._time_config() is None else None,
                max_ended=max_ended,
                code="",
            )
    _state(graph).last = None
    if code is None:
        n = len(frames)
        code = _code(
            f"Graph.{method}",
            f"<{n} snapshot{'s' if n != 1 else ''}>",
            [
                ("source", source, "source"),
                ("target", target, "target"),
                ("key", key, None),
                ("track", track, None),
                ("directed", directed, True),
                ("weight", weight, None),
                ("rel", rel, None),
                ("start", start, _START),
                ("end", end, _END),
                ("max_ended", max_ended, None),
                ("graph_name", graph_name, None),
            ],
        )
    graph._record_additions(method, code, mark, KIND_BUILD_NODES)
    return graph


def from_snapshots(
    cls,
    data,
    at: str,
    source: str = "source",
    target: str = "target",
    key=None,
    track=None,
    directed: bool = True,
    weight: Optional[str] = None,
    rel: Optional[str] = None,
    start: str = _START,
    end: str = _END,
    max_ended: Optional[float] = None,
    graph_name: Optional[str] = None,
) -> "Graph":
    """Build a graph with time from one table of snapshots (`Graph.from_snapshots()`)."""
    frame = _events(data)
    if isinstance(frame, pl.LazyFrame):
        frame = frame.collect()
    if not isinstance(at, str):
        raise TypeError(f"at= must be a column name, not {type(at).__name__}")
    if at not in frame.columns:
        raise ValueError(f"the snapshots have no {at!r} column (at=)")
    if frame[at].null_count():
        raise ValueError(f"the {at!r} column has missing values, but each row needs a snapshot")
    if frame.height == 0:
        raise ValueError("there are no snapshots")
    parts = frame.sort(at, maintain_order=True).partition_by(at, maintain_order=True, as_dict=True)
    pairs = {t[0]: part.drop(at) for t, part in parts.items()}
    args = [
        repr(os.fspath(data))
        if isinstance(data, (str, os.PathLike))
        else f"<{frame.height} row{'s' if frame.height != 1 else ''}>"
    ]
    code = _code(
        "Graph.from_snapshots",
        args[0],
        [
            ("at", at, _REQUIRED),
            ("source", source, "source"),
            ("target", target, "target"),
            ("key", key, None),
            ("track", track, None),
            ("directed", directed, True),
            ("weight", weight, None),
            ("rel", rel, None),
            ("start", start, _START),
            ("end", end, _END),
            ("max_ended", max_ended, None),
            ("graph_name", graph_name, None),
        ],
    )
    return from_sequence(
        cls,
        pairs,
        source=source,
        target=target,
        key=key,
        track=track,
        directed=directed,
        weight=weight,
        rel=rel,
        start=start,
        end=end,
        max_ended=max_ended,
        graph_name=graph_name,
        method="from_snapshots",
        code=code,
    )


# --- Step code ---------------------------------------------------------------------------------

_REQUIRED = object()


class _Rows:
    def __init__(self, frame: pl.DataFrame, what: str = "row"):
        self.n, self.what = frame.height, what

    def __repr__(self) -> str:
        return f"<{self.n} {self.what}{'s' if self.n != 1 else ''}>"


def _rows(frame: pl.DataFrame, what: str = "row") -> str:
    return repr(_Rows(frame, what))


def _code(call: str, first: str, args: list) -> str:
    shown = [first]
    for name, value, default in args:
        if default is _REQUIRED or value is not default and value != default:
            shown.append(f"{name}={value!r}")
    return f"{call}({', '.join(shown)})"
