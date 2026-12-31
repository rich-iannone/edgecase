"""
Time on a graph: the configuration that `Graph.set_time()` sets and the `Graph.time` accessor.

An edge's time is read from its attributes: a start (an event's time, or a span's start) and,
for spans, an end. Spans are half-open, `[start, end)`; a null end leaves a span open, and an end
equal to the start makes the edge an event. Edges with no start are untimed and are left out of
every view and journey.

Ordinal time is stages in a sequence, such as an organism's developmental stages, given as labels
with their order. They're stored as their positions in the order, and spans are given with
inclusive ends (an edge seen from "larva" to "pupa" is present at both).

Inclusive ends (`end_inclusive=`, by default only for stages) are stored one unit past the end
given (a day, for dates, or the length `end_inclusive=` gives), so that spans are half-open inside,
as with other time. An end equal to `open_end=` is stored as no end at all.
"""

from __future__ import annotations

import datetime as dt
import inspect
import math
import numbers
import os
import re
import warnings
import zoneinfo
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional, Sequence, Union

import polars as pl

from edgecase._arguments import check_arguments, user_stacklevel

if TYPE_CHECKING:
    from edgecase.graph import Graph
    from edgecase.multiplex import MultiplexGraph

NO_TIME = "no time is set; call set_time() first"

_SPANS = ("presence", "transit")
_CLOSED = ("left", "right", "both", "none")
_NODES = ("existing", "active", "all")
_OBJECTIVES = ("earliest", "latest", "fastest", "fewest_hops")
_DERIVES = ("source", "target", "later")
_VIOLATIONS = ("allow", "raise")
_UNTIMED = ("never", "always")
_NODE_START_DEFAULTS = ("unknown", "beginning")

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

# The most windows `windows()` gives
_MAX_WINDOWS = 10_000_000

_NO_DURATIONS = (
    "ordinal time has an order but no durations; use integer time if the stages are equally spaced"
)


@dataclass(frozen=True)
class TimeConfig:
    """The attributes that hold a graph's time, as `set_time()` was given them."""

    start: str
    end: Optional[str] = None
    span: str = "presence"
    node_time: Optional[str] = None
    node_end: Optional[str] = None
    order: Optional[tuple[str, ...]] = None
    edge_time_from: Optional[str] = None
    violations: str = "allow"
    node_start_default: str = "unknown"
    end_inclusive: Any = False
    open_end: Any = None
    untimed: str = "never"


# --- Reading times ----------------------------------------------------------------------------


def _aware(value: dt.datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() is not None


def _inclusive_setting(value):
    """`end_inclusive=` as the Rust graph gives it back: a bool, or a length in microseconds."""
    if isinstance(value, bool):
        return value
    return dt.timedelta(microseconds=value)


def _end_length(value) -> Optional[int]:
    """`end_inclusive=` as a length of time (a duration string or a timedelta), in microseconds,
    or `None` for a bool."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        length = _fixed_length(value, "end_inclusive")
    elif isinstance(value, dt.timedelta):
        length = value
    else:
        raise TypeError(
            "end_inclusive= must be True, False, a duration string such as '1s' or a timedelta, "
            f"not {type(value).__name__}"
        )
    if length <= dt.timedelta(0):
        raise ValueError("end_inclusive= must be a positive length of time")
    return length // dt.timedelta(microseconds=1)


class _Times:
    """
    A graph's time configuration and times, as the Rust graph holds them.

    `edges` holds `(edge ID, source, target, start, end)` for each timed edge, in the order the
    edges are stored, where `end` equals `start` for an event and is `None` for an open span. It's
    read when it's first used. Stages are their positions, and an inclusive end is stored
    `end_step` past the end given (one past a span's last stage).
    """

    def __init__(self, graph: "Graph", config: dict):
        self.graph = graph
        order = None if config["order"] is None else tuple(config["order"])
        self.config = TimeConfig(
            config["start"],
            config["end"],
            config["span"],
            config["node_time"],
            config["node_end"],
            order,
            config["edge_time_from"],
            config["violations"],
            config["node_start_default"],
            _inclusive_setting(config["end_inclusive"]),
            config["open_end"],
            config["untimed"],
        )
        self.order = order
        kind = config["kind"]
        self.kind: str = "number" if kind in ("int", "float") else kind
        self.has_float = kind == "float"
        self.tzinfo = config["tzinfo"]  # of time-zone-aware datetimes
        self.aware = self.tzinfo is not None
        # What an inclusive end is stored past the end given by, as a value of the times' kind
        unit = config["end_unit"]
        if self.kind == "date":
            self.end_step = dt.timedelta(days=unit)
        elif self.kind in ("datetime", "duration"):
            self.end_step = dt.timedelta(microseconds=unit)
        else:
            self.end_step = unit
        self._edges: Optional[list[tuple]] = None

    @property
    def edges(self) -> list[tuple]:
        if self._edges is None:
            ids, sources, targets, starts, ends = self.graph._graph._time_edges()
            starts, ends = self._decode(starts), self._decode(ends)
            self._edges = list(zip(ids, sources, targets, starts, ends))
        return self._edges

    def _decode(self, keys: list) -> list:
        """Times as the Rust graph gives them (as microseconds, days or numbers) as values."""
        if self.kind in ("number", "ordinal"):
            return keys
        series = pl.Series(keys, dtype=pl.Int64)
        if self.kind == "date":
            series = series.cast(pl.Int32)
        return series.cast(self.dtype).to_list()

    @property
    def untimed(self) -> list[int]:
        return self.graph._graph._untimed_edges()

    # Types

    @property
    def dtype(self):
        """The Polars type of the times (for numbers, `Float64` if any is a float)."""
        if self.kind == "datetime":
            if self.aware:
                return pl.Series([dt.datetime(2000, 1, 1, tzinfo=self.tzinfo)]).dtype
            return pl.Datetime("us")
        if self.kind == "date":
            return pl.Date
        if self.kind == "duration":
            return pl.Duration("us")
        if self.kind == "ordinal":
            return pl.Enum(self.order)
        return pl.Float64 if self.has_float else pl.Int64

    def label(self, position):
        """The label of the stage at a position, or `None` for `None`."""
        return None if position is None else self.order[position]

    def series(self, name: str, values: list) -> pl.Series:
        """A column of times (or of numbers, as `Float64` if any value is a float, or of the
        labels of the stages at positions, as an `Enum`)."""
        if self.kind == "ordinal":
            return pl.Series(name, [self.label(v) for v in values], dtype=self.dtype)
        if self.kind in (None, "number"):
            floats = any(isinstance(v, float) for v in values)
            return pl.Series(name, values, dtype=pl.Float64 if floats else pl.Int64)
        return pl.Series(name, values, dtype=self.dtype)

    def bound(self, value, name: str):
        """A window bound or a journey's `start=`/`deadline=`, as a value of the graph's kind."""
        return _bound(value, name, self.kind, self.order, self.tzinfo)

    def wait(self, value, name: str):
        """A length of time that a journey waits (`min_wait=`, `max_wait=`): not negative."""
        if value is None:
            return None
        if self.kind == "ordinal":
            return _stage_count(value, name, zero=True)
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


def _bound(value, name: str, kind: Optional[str], order=None, tzinfo=None):
    """A window bound or a journey's `start=`/`deadline=`, as a value of the kind of times
    `kind` (with the stages `order`, and for datetimes, the time zone `tzinfo` or `None`)."""
    if value is None:
        return None
    if kind == "ordinal":
        if not isinstance(value, str):
            raise TypeError(
                f"{name}= must be a stage's label, since the graph's times are stages, not "
                f"{type(value).__name__}"
            )
        try:
            return order.index(value)
        except ValueError:
            raise ValueError(f"{name}={value!r} isn't one of the stages") from None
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
        if tzinfo is not None and not _aware(value):
            if isinstance(given, dt.datetime):
                raise ValueError(f"{name}={given!r} has no time zone, but the graph's times do")
            value = value.replace(tzinfo=tzinfo)
        elif tzinfo is None and _aware(value):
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


def _stage_count(value, name: str, zero: bool = False) -> int:
    """A length in stages (`every=`, `max_wait=`, ...) over ordinal time: a whole number, positive
    (or not negative, with `zero`)."""
    if isinstance(value, (str, dt.timedelta)):
        raise TypeError(
            f"{name}={value!r} is a length of time: {_NO_DURATIONS} ({name}= counts stages)"
        )
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(
            f"{name}= counts stages, so it must be a whole number, not {type(value).__name__}"
        )
    if value < 0:
        raise ValueError(f"{name}= can't be negative")
    if value == 0 and not zero:
        raise ValueError(f"{name}= must be positive")
    return int(value)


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


def _shifts(first, length: str, start: int, count: int, dtype, limit) -> list:
    """`first + i * length` for `i` in `start, ..., start + count - 1`, in calendar terms, up
    to `limit` (included)."""
    _, parts = _length_parts(length, "every")
    by = ["".join(f"{n * i}{u}" for n, u in parts) for i in range(start, start + count)]
    frame = pl.DataFrame({"t": pl.Series([first] * count, dtype=dtype), "by": by})
    shifted = frame.select(pl.col("t").dt.offset_by(pl.col("by")))
    # (filtered before they're Python values, which end at the year 9999)
    return shifted.filter(pl.col("t") <= pl.lit(limit, dtype=dtype))["t"].to_list()


# --- Windows ---------------------------------------------------------------------------------


def _view(times: _Times, lo, hi, closed: str, nodes: Optional[str]) -> "Graph":
    """The graph of the edges whose times meet the window, with the nodes `nodes=` picks."""
    graph = times.graph
    if nodes is None:
        nodes = "existing" if times.config.node_time is not None else "active"
    elif nodes not in _NODES:
        raise ValueError(f"nodes= must be one of {', '.join(map(repr, _NODES))}, not {nodes!r}")
    return type(graph)._from_rust(graph._graph._time_view(lo, hi, closed, nodes))


# --- Journeys --------------------------------------------------------------------------------


# Waits beyond this many keys (about 146,000 years in microseconds) are as good as no limit
_FAR = 2**62
_DAY_US = 86_400_000_000


def _wait_keys(times: _Times, value, least: bool):
    """A wait of `_Times.wait()` in the keys the Rust graph compares: microseconds for datetimes
    and durations, whole days for dates, stages, or numbers. Integer keys round a least wait
    (`least`) up and a most wait down, so that a whole number of keys meets the wait."""
    if value is None:
        return None
    if isinstance(value, dt.timedelta):
        micros = value // dt.timedelta(microseconds=1)
        if times.kind == "date":
            micros = -(-micros // _DAY_US) if least else micros // _DAY_US
        return min(micros, _FAR)
    if times.has_float:
        return float(value)
    if not isinstance(value, numbers.Integral):
        if math.isinf(value):
            return _FAR if least else None
        value = math.ceil(value) if least else math.floor(value)
    return min(int(value), _FAR)


def _journey_options(times: _Times, start, deadline, strict, min_wait, max_wait) -> dict:
    """The options of a journey search, checked, as the Rust graph takes them."""
    start = times.bound(start, "start")
    deadline = times.bound(deadline, "deadline")
    if start is not None and deadline is not None and deadline < start:
        raise ValueError("deadline= can't be before start=")
    if deadline is None and times.kind == "ordinal":
        # Time ends at the last stage, and so does a span that's open
        deadline = len(times.order) - 1
    if strict is None:
        # Events need strictly increasing times, unlike spans and stages
        strict = times.kind != "ordinal" and times.config.end is None
    least = times.wait(min_wait, "min_wait")
    most = times.wait(max_wait, "max_wait")
    if least is not None and most is not None and most < least:
        raise ValueError("max_wait= can't be less than min_wait=")
    return {
        "start": start,
        "deadline": deadline,
        "strict": bool(strict),
        "min_wait": _wait_keys(times, least, True),
        "max_wait": _wait_keys(times, most, False),
    }


def _journey_frame(graph: "Graph", times: _Times, root, at, name: str, found) -> pl.DataFrame:
    """The frame of `earliest_arrival()` or `latest_departure()`: the root, at `at`, then the
    nodes the Rust graph found, with their times in the column `name`."""
    ids, found_times, hops, via = found
    ids = [root, *ids]
    return pl.DataFrame(
        [
            pl.Series("id", ids, dtype=pl.Int64),
            pl.Series("label", [graph.get_label_from_id(n) for n in ids], dtype=pl.Utf8),
            times.series(name, [at, *times._decode(found_times)]),
            pl.Series("hops", [0, *hops], dtype=pl.Int64),
            pl.Series("via", [None, *via], dtype=pl.Int64),
        ]
    )


# --- The accessor ----------------------------------------------------------------------------


def set_time(
    graph: "Graph",
    start: Optional[str] = None,
    end: Optional[str] = None,
    span: str = "presence",
    node_time: Optional[str] = None,
    node_end: Optional[str] = None,
    node_start_default: str = "unknown",
    edge_time_from: Optional[str] = None,
    violations: str = "allow",
    order=None,
    end_inclusive=None,
    open_end=None,
    untimed: str = "never",
    warn_open: bool = True,
    require_timed: bool = True,
) -> "Graph":
    """Check and record a graph's time configuration (`Graph.set_time()`). `warn_open=False`
    is for a caller that has already checked that the ends' column exists, where spans that
    are all open aren't a sign of a misspelled `end=`, and `require_timed=False` for one that
    gives a graph time before it has timed edges (a sync)."""
    if edge_time_from is not None:
        if edge_time_from not in _DERIVES:
            raise ValueError(
                f"edge_time_from= must be 'source', 'target' or 'later', not {edge_time_from!r}"
            )
        if node_time is None:
            raise ValueError("edge_time_from= needs node_time=, the attribute that dates the edges")
        if end is not None:
            raise ValueError("edge_time_from= dates each edge as an event, so it can't take end=")
        if start is None and isinstance(node_time, str):
            start = node_time
    if start is None:
        given = (end, node_time, node_end, order, end_inclusive, open_end)
        if any(value is not None for value in given) or untimed != "never":
            raise ValueError("set_time() needs start=, the attribute that holds the edges' time")
        graph._graph._clear_time()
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
    if node_start_default not in _NODE_START_DEFAULTS:
        raise ValueError(
            f"node_start_default= must be 'unknown' or 'beginning', not {node_start_default!r}"
        )
    if node_start_default == "beginning" and node_time is None:
        raise ValueError("node_start_default='beginning' needs node_time=")
    if violations not in _VIOLATIONS:
        raise ValueError(f"violations= must be 'allow' or 'raise', not {violations!r}")
    if untimed not in _UNTIMED:
        raise ValueError(f"untimed= must be 'never' or 'always', not {untimed!r}")
    if order is not None:
        order = _stages(order)
    end_length = _end_length(end_inclusive)
    if (end_inclusive is not None or open_end is not None) and end is None and node_end is None:
        setting = "end_inclusive=" if end_inclusive is not None else "open_end="
        raise ValueError(f"{setting} needs end= or node_end=, the attributes that hold the ends")
    untimed_ids, n_with_end, n_declared, n_violations, notes = graph._graph._set_time(
        start,
        end,
        transit=span == "transit",
        node_time=node_time,
        node_end=node_end,
        order=order,
        edge_time_from=edge_time_from,
        raise_violations=violations == "raise",
        from_beginning=node_start_default == "beginning",
        end_inclusive=end_inclusive if isinstance(end_inclusive, bool) else None,
        end_length=end_length,
        open_end=open_end,
        untimed_always=untimed == "always",
        require_timed=require_timed,
    )
    if end is not None and n_with_end == 0 and warn_open:
        warnings.warn(
            f"no edge has the attribute {end!r}, so every span is open",
            stacklevel=user_stacklevel(),
        )
    if untimed_ids and untimed == "never":
        n = len(untimed_ids)
        one = n == 1
        if edge_time_from is None:
            why = f"{'has' if one else 'have'} no {start!r}"
        else:
            whose = {
                "source": "its source has" if one else "their sources have",
                "target": "its target has" if one else "their targets have",
                "later": "one of its ends has" if one else "an end of each has",
            }[edge_time_from]
            if edge_time_from == "later" and node_start_default == "beginning":
                whose = "neither of its ends has" if one else "neither of their ends has"
            why = f"{'is' if one else 'are'} untimed, since {whose} no {node_time!r},"
        warnings.warn(
            f"{n} edge{'' if one else 's'} {why} and {'is' if one else 'are'} left out of every "
            "view and journey (g.time.untimed() lists them; untimed='always' keeps them in "
            "every one)",
            stacklevel=user_stacklevel(),
        )
    if node_time is not None and n_declared == 0:
        warnings.warn(
            f"no node has the attribute {node_time!r}, so every lifetime is inferred from the "
            "edges",
            stacklevel=user_stacklevel(),
        )
    if n_violations:
        n = n_violations
        warnings.warn(
            f"{n} edge{'s are' if n != 1 else ' is'} outside the lifetime of an end "
            "(g.time.violations() lists them)",
            stacklevel=user_stacklevel(),
        )
    for note in notes:
        warnings.warn(note, stacklevel=user_stacklevel())
    return graph


# --- Building a graph from events -------------------------------------------------------------

# How a path's extension says to read it (a directory, a glob without an extension or a path
# without one is read as Parquet). A CSV's dates and times are parsed, as they'd otherwise be
# strings, which aren't times.
_READERS = {
    ".csv": lambda path: pl.scan_csv(path, try_parse_dates=True),
    ".ipc": pl.scan_ipc,
    ".arrow": pl.scan_ipc,
    ".feather": pl.scan_ipc,
    ".ndjson": pl.scan_ndjson,
    ".jsonl": pl.scan_ndjson,
    ".parquet": pl.scan_parquet,
    ".pq": pl.scan_parquet,
}


def _scan(path) -> pl.LazyFrame:
    """A file, a directory (Hive-partitioned or not), a glob or a URL of events, read lazily by
    its extension."""
    text = os.fspath(path)
    if isinstance(text, bytes):
        text = os.fsdecode(text)
    if os.path.isdir(text):
        return pl.scan_parquet(text)
    name = text.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    suffix = os.path.splitext(name)[1].lower()
    if suffix in _READERS:
        return _READERS[suffix](text)
    if suffix == "":
        return pl.scan_parquet(text)
    raise ValueError(
        f"can't tell how to read {text!r} from its extension ({suffix}); read it with Polars and "
        "pass the DataFrame or LazyFrame"
    )


def _events(data) -> "pl.DataFrame | pl.LazyFrame":
    if isinstance(data, (str, bytes, os.PathLike)):
        return _scan(data)
    if isinstance(data, (pl.DataFrame, pl.LazyFrame)):
        return data
    if type(data).__module__.split(".")[0] == "pandas" and hasattr(data, "columns"):
        return pl.from_pandas(data)
    raise TypeError(
        "the events must be a Polars DataFrame or LazyFrame, a pandas DataFrame, or a path, "
        f"directory, glob or URL of files, not {type(data).__name__}"
    )


def _column_kind(dtype) -> tuple[Optional[str], Any]:
    """The kind of times a column of `dtype` holds, as `_bound()` takes it, and the time zone of
    aware datetimes, or `(None, None)` for a column whose times can't be compared as they are
    (strings, or stages)."""
    if isinstance(dtype, pl.Datetime):
        if dtype.time_zone is None:
            return "datetime", None
        try:
            return "datetime", zoneinfo.ZoneInfo(dtype.time_zone)
        except (zoneinfo.ZoneInfoNotFoundError, ValueError):
            return None, None
    if dtype == pl.Date:
        return "date", None
    if isinstance(dtype, pl.Duration):
        return "duration", None
    if dtype.is_numeric():
        return "number", None
    return None, None


def _between_filter(
    schema, time: str, end: Optional[str], lo, hi, end_inclusive, open_end, untimed: str
):
    """
    A filter that keeps at least the events of a window `[lo, hi]` (either `None` for no
    bound) and drops most of the others, so that a large file isn't read whole, or `None` when
    the time column's type doesn't allow one. The exact window is applied afterwards, and with
    `untimed="always"`, the events with no time are in every window.
    """
    dtype = schema[time]
    kind, tzinfo = _column_kind(dtype)
    if kind is None:
        return None
    lo, hi = _bound(lo, "between", kind, None, tzinfo), _bound(hi, "between", kind, None, tzinfo)
    if lo is not None and hi is not None and hi < lo:
        raise ValueError("between= ends before it starts")

    def literal(value):
        return pl.lit(value).cast(dtype) if kind in ("datetime", "duration") else pl.lit(value)

    conditions = [pl.col(time).is_not_null()]
    if hi is not None:
        conditions.append(pl.col(time) <= literal(hi))
    if lo is not None:
        if end is None:
            conditions.append(pl.col(time) >= literal(lo))
        elif open_end is None and schema[end] == dtype:
            # A span is in the window if it ends after lo (an inclusive end reaches a little
            # further than its value)
            length = _end_length(end_inclusive)
            low = lo if length is None else lo - dt.timedelta(microseconds=length)
            conditions.append(pl.col(end).is_null() | (pl.col(end) >= literal(low)))
    if untimed == "always":
        if len(conditions) == 1:
            return None
        return pl.col(time).is_null() | pl.all_horizontal(conditions[1:])
    return pl.all_horizontal(conditions)


def _event_key(key, schema, source, target, weight, rel) -> list[str]:
    """`from_events(key=)` as the graph's edge key: the endpoints' columns as `"source"` and
    `"target"`, and the weight's and the relationship type's as `"weight"` and `"rel"`."""
    from edgecase.graph import _key_names

    columns = []
    for name in _key_names(key):
        if name == source or name == target:
            columns.append("source" if name == source else "target")
        elif name == rel or name == weight:
            columns.append("rel" if name == rel else "weight")
        elif name == "id":
            raise ValueError(
                "an 'id' column is left out, since the graph numbers its edges itself, so it "
                "can't be part of the edge key; rename it"
            )
        elif name in schema or name in ("source", "target"):
            columns.append(name)
        else:
            raise ValueError(f"key= names {name!r}, which isn't a column of the events")
    return columns


def from_events(
    cls,
    data,
    source: str,
    target: str,
    time: str,
    end: Optional[str] = None,
    span: str = "presence",
    key=None,
    directed: bool = True,
    weight: Optional[str] = None,
    rel: Optional[str] = None,
    between=None,
    order=None,
    violations: str = "allow",
    end_inclusive=None,
    open_end=None,
    untimed: str = "never",
    graph_name: Optional[str] = None,
    nodes=None,
    node_key: str = "label",
    node_time: Optional[str] = None,
    node_end: Optional[str] = None,
    auto_create_nodes: Optional[bool] = None,
) -> "Graph":
    """Build a graph with time from a table, or files, of events (`Graph.from_events()`)."""
    from edgecase.graph import _check_precision, _edge_columns, _edge_frame, _type_record
    from edgecase.steps import KIND_BUILD_NODES

    node_frame = None if nodes is None else _node_table(_edge_frame(nodes, "nodes"), node_key)
    if node_frame is None:
        for setting, value in (("node_time", node_time), ("node_end", node_end)):
            if value is not None:
                raise ValueError(f"{setting}= names an attribute of the nodes, given by nodes=")
    if auto_create_nodes is None:
        auto_create_nodes = nodes is None
    frame = _events(data)
    schema = frame.collect_schema()
    for setting, name in (("source", source), ("target", target), ("time", time), ("end", end)):
        if name is None and setting == "end":
            continue
        if not isinstance(name, str):
            raise TypeError(f"{setting}= must be a column name, not {type(name).__name__}")
        if name not in schema:
            raise ValueError(f"the events have no {name!r} column ({setting}=)")
    for setting, name in (("time", time), ("end", end)):
        if name is not None and name in (source, target, weight, rel, "weight"):
            raise ValueError(f"{setting}={name!r} names a column that isn't a time's")
    edge_key = None if key is None else _event_key(key, schema, source, target, weight, rel)
    window = None
    if between is not None:
        if isinstance(between, (str, bytes)) or not isinstance(between, (tuple, list)):
            raise TypeError(
                "between= must be a (start, end) pair, with None for no bound, not "
                f"{type(between).__name__}"
            )
        if len(between) != 2:
            raise ValueError("between= must be a (start, end) pair, with None for no bound")
        window = tuple(between)
        condition = _between_filter(schema, time, end, *window, end_inclusive, open_end, untimed)
        if condition is not None:
            frame = frame.filter(condition)
    if isinstance(frame, pl.LazyFrame):
        frame = frame.collect()
    _check_precision(frame)
    weighted = weight is not None or "weight" in schema

    def build(rows: pl.DataFrame) -> tuple:
        if rows.height == 0:
            raise ValueError(
                "there are no events" if window is None else "there are no events in between="
            )
        graph = cls(directed=directed, weighted=weighted, graph_name=graph_name)
        mark = graph._graph._addition_mark()
        if edge_key is not None:
            graph._graph._set_edge_key(edge_key)
        if node_frame is not None:
            labels, columns, record = node_frame
            attributes = None
            if columns:
                names = list(columns)
                attributes = [
                    {k: v for k, v in zip(names, row) if v is not None} or None
                    for row in zip(*columns.values())
                ]
            graph._graph.add_nodes_from(labels, attributes)
            graph._take_types(mark, True, record)
        table, names = _edge_columns(rows, source, target, weight, rel)
        sources, targets, new = graph._endpoint_ids(
            table[source], table[target], auto_create_nodes
        )
        sources, targets = graph._create_endpoints(sources, targets, new)
        graph._add_edge_frame(table, names, sources, targets, {})
        graph._take_types(mark, False, _type_record(table, names))
        set_time(
            graph,
            time,
            end=end,
            span=span,
            node_time=node_time,
            node_end=node_end,
            violations=violations,
            order=order,
            end_inclusive=end_inclusive,
            open_end=open_end,
            untimed=untimed,
            warn_open=False,
        )
        return graph, mark

    # The warnings of the graph that's returned are given once, and point at the caller
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        graph, mark = build(frame)
    if window is not None:
        view = graph.time.window(*window)
        if view.count_edges() < graph.count_edges():
            row_of = {edge_id: i for i, edge_id in enumerate(graph._graph.edge_ids())}
            frame = frame[sorted(row_of[edge_id] for edge_id in view._graph.edge_ids())]
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                graph, mark = build(frame)
    for warning in caught:
        warnings.warn(warning.message, stacklevel=user_stacklevel())

    n = frame.height
    args = [
        repr(os.fspath(data))
        if isinstance(data, (str, os.PathLike))
        else f"<{n} event{'' if n == 1 else 's'}>"
    ]
    for name, value, default in (
        ("source", source, object()),
        ("target", target, object()),
        ("time", time, object()),
        ("end", end, None),
        ("span", span, "presence"),
        ("key", key, None),
        ("directed", directed, True),
        ("weight", weight, None),
        ("rel", rel, None),
        ("between", between, None),
        ("order", order, None),
        ("violations", violations, "allow"),
        ("end_inclusive", end_inclusive, None),
        ("open_end", open_end, None),
        ("graph_name", graph_name, None),
        ("node_key", node_key, "label"),
        ("node_time", node_time, None),
        ("node_end", node_end, None),
        ("auto_create_nodes", auto_create_nodes, nodes is None),
    ):
        if value != default:
            args.append(f"{name}={value!r}")
    if nodes is not None:
        n = len(node_frame[0])
        args.append(f"nodes=<{n} node{'' if n == 1 else 's'}>")
    graph._record_additions(
        "from_events", f"Graph.from_events({', '.join(args)})", mark, KIND_BUILD_NODES
    )
    return graph


def _node_table(frame: pl.DataFrame, key: str) -> tuple:
    """A table of nodes for `from_events(nodes=)`: the labels in its `key` column (as strings),
    its other columns (but `id`) as attributes, and their type record."""
    from edgecase.graph import _type_record

    if not isinstance(key, str):
        raise TypeError(f"node_key= must be a column name, not {type(key).__name__}")
    if key not in frame.columns:
        raise ValueError(f"the nodes have no {key!r} column (node_key=)")
    if frame[key].null_count():
        raise ValueError(f"the {key!r} column has missing values, but it gives the nodes' labels")
    if key != "label" and "label" in frame.columns:
        raise ValueError(
            f"the nodes have a 'label' column as well as node_key={key!r}, whose column gives "
            "the labels; drop or rename one of them"
        )
    labels = [v if isinstance(v, str) else str(v) for v in frame[key].to_list()]
    seen = set()
    for label in labels:
        if label in seen:
            raise ValueError(f"the nodes have {key} = {label!r} more than once")
        seen.add(label)
    names = [c for c in frame.columns if c not in (key, "id", "label")]
    columns = {name: frame[name].to_list() for name in names}
    return labels, columns, _type_record(frame, names)


def _ends_shown(times: _Times) -> Optional[str]:
    """The summary's line on how ends are read, when that isn't the default for the kind."""
    config = times.config
    if config.end is None and config.node_end is None:
        return None
    inclusive = config.end_inclusive
    parts = []
    if inclusive != (times.kind == "ordinal"):
        if inclusive is False:
            parts.append("exclusive")
        elif inclusive is True:
            parts.append("inclusive")
        else:
            parts.append(f"inclusive of the last {_length_text(inclusive)}")
    if config.open_end is not None:
        shown = config.open_end
        parts.append(f"open at {shown!r}" if isinstance(shown, str) else f"open at {shown}")
    return ", ".join(parts) or None


def _length_text(length: dt.timedelta) -> str:
    """A positive length of time as a duration string, such as `"1s"` or `"1d12h"`."""
    micros = length // dt.timedelta(microseconds=1)
    parts = []
    for unit, size in (
        ("d", 86_400_000_000),
        ("h", 3_600_000_000),
        ("m", 60_000_000),
        ("s", 1_000_000),
        ("ms", 1000),
        ("us", 1),
    ):
        count, micros = divmod(micros, size)
        if count:
            parts.append(f"{count}{unit}")
    return "".join(parts)


def _stages(order) -> list[str]:
    """`set_time()`'s `order=`, the stages' labels in order: a list or tuple, or a `pl.Enum`."""
    if isinstance(order, pl.Enum):
        labels = order.categories.to_list()
    elif isinstance(order, (list, tuple)):
        labels = list(order)
    else:
        raise TypeError(
            "order= must be a list of the stages' labels in order, or a pl.Enum, not "
            f"{type(order).__name__}"
        )
    if not labels:
        raise ValueError("order= needs at least one stage")
    seen = set()
    for label in labels:
        if not isinstance(label, str):
            raise TypeError(f"order= must hold the stages' labels, as strings, not {label!r}")
        if label in seen:
            raise ValueError(f"order= has the stage {label!r} twice")
        seen.add(label)
    return labels


class Changes:
    """
    What a sync, a change feed, an ending or a prune changed: the IDs of the edges and nodes it
    touched, by what happened to them.

    Printing it gives a one-line summary, such as `sync at 2024-02-01: 120 started, 14 ended,
    9 changed`. Edge IDs are those the edges have after the change (for a dry run, those they
    would have).

    Attributes
    ----------
    started
        The edges started for keys that had no current edge.
    ended
        The edges ended: their keys left the table, or were deleted, or (with `end_edges=True`)
        an end of them ended.
    changed
        The edges whose tracked values changed, as pairs of IDs: the old edge, ended, and the
        new version that replaces it.
    updated
        The edges given new values in place: values that aren't tracked, or any values of an
        edge that started at the time of the change.
    deleted
        The edges removed: by a sync or a change feed, those that would have ended at their start
        (they started at the time of the change), and by a prune, those over before its time.
    nodes_added
        The nodes added.
    nodes_returned
        The nodes that had ended and are current again.
    nodes_ended
        The nodes ended.
    nodes_updated
        The nodes given new values in place (by a prune, a later start).
    nodes_deleted
        The nodes a prune removed.
    violations
        The number of edges the change put outside the lifetime of an end (see
        `g.time.violations()`).
    at
        The time of the change (for a change feed, of its last change).
    dry_run
        Whether this is the summary of a dry run, which left the graph as it was.

    Examples
    --------
    A sync returns one. Its attributes are lists of IDs to look up, and it's true when the sync
    changed something:

    ```{python}
    import polars as pl
    import edgecase as ec

    G = ec.Graph()
    G.time.sync(pl.DataFrame({"source": ["a", "b"], "target": ["b", "c"]}), 1)
    changes = G.time.sync(pl.DataFrame({"source": ["a", "c"], "target": ["b", "d"]}), 2)
    changes
    ```

    ```{python}
    changes.started, changes.ended, bool(changes)
    ```
    """

    __slots__ = (
        "method",
        "at",
        "since",
        "dry_run",
        "started",
        "ended",
        "changed",
        "updated",
        "deleted",
        "nodes_added",
        "nodes_returned",
        "nodes_ended",
        "nodes_updated",
        "nodes_deleted",
        "violations",
    )

    def __init__(self, method: str, at: Any = None, since: Any = None):
        self.method = method
        self.at = at
        self.since = since
        self.dry_run = False
        self.started: list[int] = []
        self.ended: list[int] = []
        self.changed: list[tuple[int, int]] = []
        self.updated: list[int] = []
        self.deleted: list[int] = []
        self.nodes_added: list[int] = []
        self.nodes_returned: list[int] = []
        self.nodes_ended: list[int] = []
        self.nodes_updated: list[int] = []
        self.nodes_deleted: list[int] = []
        self.violations = 0

    def __bool__(self) -> bool:
        return any(getattr(self, name) for name in self.__slots__[4:])

    def _parts(self) -> list[str]:
        parts = []
        for name in ("started", "ended", "changed", "updated", "deleted"):
            n = len(getattr(self, name))
            if n:
                parts.append(f"{n} {name}")
        for name in ("added", "returned", "ended", "updated", "deleted"):
            n = len(getattr(self, f"nodes_{name}"))
            if n:
                parts.append(f"{n} node{'s' if n != 1 else ''} {name}")
        if self.violations:
            n = self.violations
            parts.append(f"{n} new violation{'s' if n != 1 else ''}")
        return parts

    def __repr__(self) -> str:
        if self.method == "prune":
            head = f"prune before {_shown(self.at)}"
        elif self.since is not None and self.since != self.at:
            head = f"{self.method} from {_shown(self.since)} to {_shown(self.at)}"
        elif self.at is not None:
            head = f"{self.method} at {_shown(self.at)}"
        else:
            head = self.method
        if self.dry_run:
            head = f"dry run of {head}"
        return f"{head}: {', '.join(self._parts()) or 'no changes'}"


def _shown(value) -> str:
    return str(value)


class TimeAccessor:
    """
    A graph seen through time: the methods of `Graph.time`.

    `g.time` is a thin object that refers to the graph `g` and holds nothing else. Its methods
    read the times that `Graph.set_time()` configured: views of the graph in a window of time
    (`window()`, `until()` and `at()`), sequences of windows with a metric for each
    (`windows()`), journeys that respect time (`earliest_arrival()`, `latest_departure()` and
    `path()`), temporal motifs and cycles (`motif_counts()`, `motifs()` and `cycles()`), and the
    edges without a time or outside their ends' lifetimes (`untimed()` and `violations()`).
    Printing it gives a summary of the configuration, the range of times and the counts.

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
        "source": ["A", "B", "B", "C"],
        "target": ["B", "C", "D", "D"],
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
        config = self._g._graph._time_config()
        if config is None:
            raise ValueError(NO_TIME)
        return _Times(self._g, config)

    def __repr__(self) -> str:
        clock = self._g._clock
        if self._g._graph._time_config() is None:
            if clock is not None:
                return (
                    f"<TimeAccessor: no time is set yet; the clock ({clock.describe()}) sets it "
                    "with the first change>"
                )
            return f"<TimeAccessor: {NO_TIME}>"
        times = self._times()
        config = times.config
        if config.edge_time_from is not None:
            whose = {
                "source": "their sources'",
                "target": "their targets'",
                "later": "the later of their ends'",
            }[config.edge_time_from]
            what = f"{config.start!r}, events dated by {whose} {config.node_time!r}"
        elif config.end is None:
            what = f"{config.start!r}, events"
        else:
            what = f"{config.start!r} to {config.end!r}, {config.span} spans"
        if times.kind == "datetime":
            zone = f" ({times.dtype.time_zone})" if times.aware else " (naive)"
        elif times.kind == "ordinal":
            order = times.order
            shown = order if len(order) <= 6 else order[:3] + ("...",) + order[-2:]
            n = len(order)
            zone = f", {n} stage{'s' if n != 1 else ''} ({', '.join(shown)})"
        else:
            zone = ""
        ordinal = times.kind == "ordinal"
        strict = "strict" if config.end is None and not ordinal else "non-strict"
        lines = [
            "Time",
            f"  edges:  {what} (journeys {strict} by default)",
            f"  type:   {times.kind}{zone}",
        ]
        ends = _ends_shown(times)
        if ends:
            lines.append(f"  ends:   {ends}")
        if times.edges:
            lo = min(s for *_, s, _ in times.edges)
            # An inclusive end is stored past the end given (one past a span's last stage)
            step = times.end_step
            ends = [e - step if e != s else e for *_, s, e in times.edges if e is not None]
            hi = max([s for *_, s, _ in times.edges] + ends)
            if ordinal:
                lo, hi = times.label(lo), times.label(hi)
            lines.append(f"  range:  {lo} to {hi}")
        n_open = sum(1 for *_, e in times.edges if e is None)
        timed = f"{len(times.edges)} timed edge{'s' if len(times.edges) != 1 else ''}"
        if n_open:
            timed += f" ({n_open} open)"
        counts = f"  counts: {timed}, {len(times.untimed)} untimed"
        if config.untimed == "always":
            counts += " (always present)"
        if config.node_time is not None:
            n = len(self._g._graph._time_violations())
            counts += f", {n} violation{'s' if n != 1 else ''}"
        lines.append(counts)
        state = getattr(self._g, "_sync_state", None)
        if state is not None and state.times:
            from edgecase._sync import _syncs_shown

            lines.append(f"  syncs:  {_syncs_shown(state.times)}")
        if state is not None and state.pruned is not None:
            lines.append(f"  pruned: before {_shown(state.pruned[1])}")
        if clock is not None:
            lines.append(f"  clock:  {clock.describe()}")
        if config.node_time is not None:
            lifetimes, _, _, declared = self._g._graph._node_lifetimes()
            node_what = repr(config.node_time)
            if config.node_end is not None:
                node_what += f" to {config.node_end!r}"
            rest = "from the beginning" if config.node_start_default == "beginning" else "inferred"
            raises = "; violations raise" if config.violations == "raise" else ""
            lines.append(
                f"  nodes:  lifetimes from {node_what} ({declared} declared, "
                f"{len(lifetimes) - declared} {rest}){raises}"
            )
        else:
            lines.append("  nodes:  lifetimes inferred from the edges")
        return "\n".join(lines)

    def untimed(self) -> list[int]:
        """
        The IDs of the edges that have no time.

        An edge whose start attribute is missing or null is untimed: it stays in the graph, and
        static methods see it, but no window, view or journey includes it, unless
        `set_time(untimed="always")` has it present at every time.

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

        edges = pl.DataFrame(
            {"source": ["A", "B", "C"], "target": ["B", "C", "A"], "t": [1, None, 3]}
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # set_time() warns about the untimed edge
            g = ec.Graph(edges_df=edges).set_time("t")
        g.time.untimed()
        ```
        """
        return list(self._times().untimed)

    def violations(self, labels: bool = False) -> pl.DataFrame:
        """
        The edges outside the lifetime of one of their ends.

        A node's lifetime is declared by its `node_time=` and `node_end=` attributes (see
        `Graph.set_time()`), and an edge violates it if it lies outside it: an event before the
        node's start or at or after its end, or a span that isn't wholly inside it (so an open
        span is a violation at a node that ends). A start that isn't declared can't be violated.
        Views and journeys still use the edges; this lists them so they can be fixed or
        dropped. With `violations="raise"`, `set_time()` and later writes don't allow them.

        Parameters
        ----------
        labels
            If `True`, the `source` and `target` columns hold the ends' labels rather than their
            node IDs, as in `get_edge_df()`.

        Returns
        -------
        pl.DataFrame
            One row per violation, in edge ID order: the edge's `id`, `source` and `target`, its
            time attributes, and `outside`, the end whose lifetime it's outside: `"source"`,
            `"target"` or `"both"`. It has no rows if there are none.

        Examples
        --------
        A paper can only cite papers already published, so a citation dated before the cited
        paper is a mistake in the data:

        ```{python}
        import warnings
        import polars as pl
        import edgecase as ec

        papers = pl.DataFrame({"id": ["P1", "P2", "P3"], "year": [2001, 2003, 2005]})
        citations = pl.DataFrame({
            "source": ["P2", "P3", "P3"],
            "target": ["P1", "P2", "P1"],
            "year": [2003, 2005, 2000],
        })
        g = ec.Graph(nodes_df=papers, edges_df=citations, directed=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # set_time() warns about the violation
            g.set_time("year", node_time="year")
        g.time.violations(labels=True)
        ```
        """
        times = self._times()
        found = self._g._graph._time_violations()
        config = times.config
        columns = ["id", "source", "target", config.start]
        if config.end is not None:
            columns.append(config.end)
        frame = self._g.get_edge_df(labels=labels)
        columns = [c for c in columns if c in frame.columns]
        ids = [eid for eid, _ in found]
        outside = pl.DataFrame(
            {
                "id": pl.Series(ids, dtype=frame.schema["id"]),
                "outside": pl.Series(
                    [("source", "target", "both")[ends - 1] for _, ends in found], dtype=pl.String
                ),
            }
        )
        return frame.select(columns).join(outside, on="id", how="inner").sort("id")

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

        ![Window of time](../assets/graphs/window.light.svg){.lightbox fig-alt="Phone calls between A, B, C and D, each edge labeled with its day: A to B on Jan 2, B to C on Jan 1, B to D on Jan 3 and C to D on Jan 4. The view of Jan 2 and 3 keeps A to B and B to D (accent color); the calls on Jan 1 and Jan 4 are dropped (dashed), and so is C, which had no call on those days." width="100%"}

        An event is in the window when its time is, and a span when it overlaps the window.
        The view is a new graph with the edges in the window, and it keeps their IDs, labels
        and attributes and the time configuration, so views nest and results from different
        windows join on `id`. Its step log starts empty.

        Parameters
        ----------
        start
            The window's start, or `None` for no lower bound. A `datetime`, a `date`, a string
            such as `"2024-03-01"` or `"2024-03-01T09:30"`, a `timedelta`, a number or a stage's
            label, as the graph's times are. On a graph with time-zone-aware datetimes, strings
            and dates are read in its zone.
        end
            The window's end, or `None` for no upper bound.
        closed
            Which bounds the window includes: `"left"` (the default, `[start, end)`),
            `"right"`, `"both"` or `"none"`, as in Polars. Over stages, the default is `"both"`,
            so a window from one stage to another includes both.
        nodes
            Which nodes the view keeps: `"existing"` (the nodes whose lifetimes overlap the
            window, the default with `node_time=`), `"active"` (the endpoints of the view's
            edges, the default otherwise) or `"all"`. Without a declared start, a node's
            lifetime starts at its first edge, so a node with neither never exists (unless
            `set_time()` has `node_start_default="beginning"`). A view always includes the
            endpoints of its edges.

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
            "source": ["A", "B", "B", "C"],
            "target": ["B", "C", "D", "D"],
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
            closed = "both" if times.kind == "ordinal" else "left"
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

        ![Up to a time](../assets/graphs/until.light.svg){.lightbox fig-alt="A path A, B, C, D whose edges are at times 1, 2 and 3. The view up to time 2, including it, keeps A to B and B to C (accent color); the edge at 3 and D are dropped (dashed)." width="100%"}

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

        edges = pl.DataFrame({"source": ["A", "B", "C"], "target": ["B", "C", "D"], "t": [1, 2, 3]})
        g = ec.Graph(edges_df=edges).set_time("t")
        g.time.until(2).count_edges()
        ```
        """
        return self.window(None, t, closed="both", nodes=nodes)

    def at(self, t, nodes: Optional[str] = None) -> "Graph":
        """
        The graph at one time: the events at `t` and the spans that contain it.

        ![At one time](../assets/graphs/at.light.svg){.lightbox fig-alt="Three jobs as spans of years: Ann at Acme from 2015 to 2020, Bo at Acme from 2019 to 2023, and Cy at Bolt since 2021, still current. The view at 2020 keeps only Bo at Acme (accent color): Ann's job ended at the start of 2020 and Cy's hadn't begun, so they are dropped (dashed), with Bolt." width="100%"}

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
            "source": ["Ann", "Bo", "Cy"],
            "target": ["Acme", "Acme", "Bolt"],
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

        Over stages (ordinal time), `every=` and `period=` count stages, and the windows tile
        the stages from the first to the last: `every=1` gives a window per stage. Each window
        is shown by its first and last stages, both included.

        Nothing is computed until the sequence is used: iterating gives `(start, end, Graph)`
        (over stages, `(first_stage, last_stage, Graph)`), and `.metrics()` gives a table of
        metrics.

        Parameters
        ----------
        every
            The step between window starts: a Polars duration string such as `"1h"`, `"1d"`,
            `"1w"` or `"1mo"`, or a `timedelta`, for times that are dates, datetimes or
            durations, a number for numeric times, and a whole number of stages for ordinal
            time. Calendar units (`mo`, `q` and `y`) are for dates and datetimes only.
        period
            Each window's length, as for `every=` (by default, `every`, so the windows tile time
            without overlapping).
        start
            The first window's start (by default, the earliest time, truncated to `every`, or
            over stages, the first stage).
        end
            The end of the range: the windows are those that start before it (by default, those
            that start no later than the latest time). Over stages, it's the last stage the
            windows cover (by default, the last of all), and a window that would go past it ends
            there.
        offset
            A shift of the window starts, as for `every=` and possibly negative. Not used over
            stages, where `start=` gives the first window's stage.
        cumulative
            If `True`, every window starts at the first window's start (an expanding window),
            and ends where the window of the plain sequence would.
        nodes
            Which nodes each view keeps, as for `window()`.

        Returns
        -------
        TimeWindows
            The sequence of windows.

        Raises
        ------
        ValueError
            If there would be more than 10 million windows (a year of `every="1s"`, say), or the
            last would end after the year 9999.

        Examples
        --------
        ```{python}
        import datetime as dt
        import polars as pl
        import edgecase as ec

        calls = pl.DataFrame({
            "source": ["A", "B", "B", "C", "A"],
            "target": ["B", "C", "D", "D", "C"],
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
        return TimeWindows(self._g, times, bounds, nodes, cumulative)

    # Journeys

    def earliest_arrival(
        self,
        source,
        start=None,
        deadline=None,
        strict: Optional[bool] = None,
        min_wait=None,
        max_wait=None,
        respect_nodes: bool = True,
    ) -> pl.DataFrame:
        """
        The earliest time each node can be reached from a source, by journeys that respect time.

        ![Earliest arrival](../assets/graphs/earliest-arrival.light.svg){.lightbox fig-alt="Phone calls between A, B, C and D, each edge labeled with its day: A to B on Jan 2, B to C on Jan 1, B to D on Jan 3 and C to D on Jan 4. From the source A (outlined), B is reached on Jan 2 by edge 1 and D on Jan 3 by edge 3 (accent color). C stays muted: B called C on Jan 1, before A called B. The table lists label, arrival, hops and via." width="100%"}

        A journey is a sequence of edges, each starting where the previous one ended, crossed in
        time order. An event at `t` departs and arrives at `t`, a transit span (`span="transit"`)
        departs at its start and arrives at its end, and a presence span can be crossed at any
        moment it's present (from its start up to its end, or on, if it's open), arriving as it
        departs. Between consecutive edges, the next departure must be after the last arrival
        (`strict=True`, the default for events) or no earlier than it (`strict=False`, the
        default for spans and for stages), and the wait between them at least `min_wait` and at
        most `max_wait`. A journey leaves and reaches nodes only while they exist, by their
        declared lifetimes (`node_time=` in `set_time()`), unless `respect_nodes=False`. On an
        undirected graph, an edge can be crossed either way. Over stages, a transit span arrives
        at its last stage, waits are counted in stages, so `max_wait=0` keeps the journey
        within one stage, and time ends at the last stage, so an open span lasts until then.
        With `set_time(untimed="always")`, an untimed edge can be crossed at any time, as a
        presence span over all of time, so with no `start=`, a node reached by untimed edges
        alone has a null arrival: it's reached from the beginning.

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
            events and `False` for spans and for stages).
        min_wait
            The least time to wait between one arrival and the next departure.
        max_wait
            The most time to wait between one arrival and the next departure.
        respect_nodes
            Whether journeys keep to the nodes' declared lifetimes: each edge departs while its
            tail exists and arrives while its head does. Lifetimes that aren't declared (those
            inferred from the edges) never stand in a journey's way.

        Returns
        -------
        pl.DataFrame
            A row for each node that can be reached (the source first), in order of arrival:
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
        ValueError
            If `deadline=` is before `start=`.
        NotImplementedError
            With `max_wait=` over presence spans (or untimed edges, under `untimed="always"`)
            with float times and `strict=True` or a `min_wait=`, or over transit spans and
            untimed edges, which journeys don't support yet.

        See Also
        --------
        latest_departure : The latest time each node can be left to reach a target.
        path : One journey between two nodes.

        Examples
        --------
        ```{python}
        import datetime as dt
        import polars as pl
        import edgecase as ec

        calls = pl.DataFrame({
            "source": ["A", "B", "B", "C"],
            "target": ["B", "C", "D", "D"],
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

        Presence spans can be crossed whenever they're present. Here, friendships from one
        year to another (the end year not included), and how early news from A could reach each
        person:

        ```{python}
        friends = pl.DataFrame({
            "source": ["A", "B", "C", "A"],
            "target": ["B", "C", "D", "D"],
            "since": [2010, 2014, 2012, 2020],
            "until": [2016, 2018, 2014, None],
        })
        f = ec.Graph(edges_df=friends).set_time("since", end="until")
        f.time.earliest_arrival("A")
        ```

        C heard it in 2014, the year C's friendship with D ended, so D heard it from A, in 2020.
        """
        times = self._times()
        src = self._g._resolve_node_id(source, arg="source")
        options = _journey_options(times, start, deadline, strict, min_wait, max_wait)
        found = self._g._graph._time_journeys(src, True, respect_nodes=respect_nodes, **options)
        return _journey_frame(self._g, times, src, options["start"], "arrival", found)

    def latest_departure(
        self,
        target,
        deadline=None,
        start=None,
        strict: Optional[bool] = None,
        min_wait=None,
        max_wait=None,
        respect_nodes: bool = True,
    ) -> pl.DataFrame:
        """
        The latest time each node can be left to reach a target, by journeys that respect time.

        ![Latest departure](../assets/graphs/latest-departure.light.svg){.lightbox fig-alt="Trains between stations U, V and W, each edge labeled with its departure and arrival in minutes: U to V 0 to 10, V to W 11 to 20 and 14 to 22, and U to W 5 to 30. To reach the target W (outlined) by 25, V can be left as late as 14 by edge 3 and U at 0 by edge 1 (accent color); the direct train from U arrives at 30, too late. The table lists label, departure, hops and via." width="100%"}

        This is `earliest_arrival()` with time running backwards: journeys are defined as there,
        and each node's departure is the latest at which a journey from it can leave and still
        reach the target by `deadline=`. It answers questions such as the last moment a message
        can be sent from each node to reach someone in time, or the last train from each
        station that makes a connection.

        Parameters
        ----------
        target
            The node the journeys end at, as an ID or a label.
        deadline
            The latest time a journey can arrive at the target (by default, any time).
        start
            The earliest time a journey can leave (by default, any time).
        strict, min_wait, max_wait, respect_nodes
            As for `earliest_arrival()`.

        Returns
        -------
        pl.DataFrame
            A row for each node that can reach the target (the target first), latest departure
            first: `id`, `label`, `departure` (the latest possible; for the target, `deadline`),
            `hops` and `via` (the ID of the journey's first edge; null for the target). A
            departure is null when there's no latest one (a presence span that's still open, or
            an untimed edge under `untimed="always"`, with no deadline, though over stages it's
            the last stage). A presence span `[s, e)`
            can be left at most at the last time before `e`: `e - 1` for integers and dates, a
            microsecond before for datetimes and durations, and the float just below `e` (say,
            `2.4999999999999996` for `2.5`); with `end_inclusive=`, at `e`. Nodes that can't
            reach the target have no row. Without `max_wait=`, the `via` edges form a tree:
            following them on from a node gives a journey that leaves as late as possible, and
            `hops` is its length.

        Raises
        ------
        NodeNotFoundError
            If the target isn't in the graph.
        ValueError
            If `deadline=` is before `start=`.
        NotImplementedError
            With `max_wait=` over presence spans (or untimed edges, under `untimed="always"`)
            with float times and `strict=True` or a `min_wait=`, or over transit spans and
            untimed edges, which journeys don't support yet.

        See Also
        --------
        earliest_arrival : The earliest time each node can be reached from a source.
        path : One journey between two nodes; `objective="latest"` gives the latest departure.

        Examples
        --------
        Trains as transit spans, in minutes after 8:00, and the latest each station can be left
        to reach W by 8:25:

        ```{python}
        import polars as pl
        import edgecase as ec

        trains = pl.DataFrame({
            "source": ["U", "V", "V", "U"],
            "target": ["V", "W", "W", "W"],
            "dep": [0, 11, 14, 5],
            "arr": [10, 20, 22, 30],
        })
        g = ec.Graph(edges_df=trains, directed=True).set_time("dep", end="arr", span="transit")
        g.time.latest_departure("W", deadline=25)
        ```

        The train from U at 5 arrives at 30, too late, so U has to leave at 0 and change at V.
        """
        times = self._times()
        dst = self._g._resolve_node_id(target, arg="target")
        options = _journey_options(times, start, deadline, strict, min_wait, max_wait)
        found = self._g._graph._time_journeys(dst, False, respect_nodes=respect_nodes, **options)
        shown = None if deadline is None else options["deadline"]
        return _journey_frame(self._g, times, dst, shown, "departure", found)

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
        respect_nodes: bool = True,
    ) -> pl.DataFrame:
        """
        One journey between two nodes that respects time.

        ![One journey](../assets/graphs/path.light.svg){.lightbox fig-alt="Trains between stations U, V and W, each edge labeled with its departure and arrival in minutes: U to V 0 to 10, V to W 11 to 20 and 14 to 22, and U to W 5 to 30. Three journeys from U (outlined) to W (outlined): the earliest with at least 3 minutes to change takes edges 1 and 3 (accent color), the latest takes edge 4 (teal), and the fastest takes edges 1 and 2 (violet). The table lists each with its edges, departure and arrival." width="100%"}

        Journeys are defined as for `earliest_arrival()`. The objective picks the journey:

        - `"earliest"`: it arrives as early as possible, and among those, takes the fewest
          edges that `earliest_arrival()` reports;
        - `"latest"`: it leaves the source as late as possible and still arrives by
          `deadline=`, as `latest_departure()` reports;
        - `"fastest"`: it takes the least time from its departure to its arrival, and among
          those, arrives earliest;
        - `"fewest_hops"`: it crosses the fewest edges, and among those, arrives earliest.

        Remaining ties are broken by edge ID, so the result is reproducible.

        Parameters
        ----------
        source
            The node the journey starts from, as an ID or a label.
        target
            The node it ends at.
        objective
            What the journey optimizes: `"earliest"`, `"latest"`, `"fastest"` or
            `"fewest_hops"`. Stages have no durations, so `"fastest"` raises over them.
        start, deadline, strict, min_wait, max_wait, respect_nodes
            As for `earliest_arrival()`.

        Returns
        -------
        pl.DataFrame
            A row for each edge of the journey, in order: `edge` (its ID), `source` and `target`
            (the IDs of the nodes it's crossed from and to), `departure` and `arrival`. With no
            journey (or with the source as the target), the frame has no rows. With
            `objective="latest"`, the times are null where there's no latest one (presence spans
            still open, with no deadline), and a journey that leaves at the end of a presence
            span leaves at the last time before it, as `latest_departure()` describes.

        Raises
        ------
        NodeNotFoundError
            If the source or the target isn't in the graph.
        ValueError
            If `deadline=` is before `start=`, or `objective="fastest"` over stages.
        NotImplementedError
            With `max_wait=` or `objective="fastest"` over presence spans (or untimed edges,
            under `untimed="always"`) with float times and `strict=True` or a `min_wait=`, or
            over transit spans and untimed edges, which journeys don't support yet.

        Examples
        --------
        Trains as transit spans, in minutes after 8:00, and the earliest journey from U to W
        with at least 3 minutes to change:

        ```{python}
        import polars as pl
        import edgecase as ec

        trains = pl.DataFrame({
            "source": ["U", "V", "V", "U"],
            "target": ["V", "W", "W", "W"],
            "dep": [0, 11, 14, 5],
            "arr": [10, 20, 22, 30],
        })
        g = ec.Graph(edges_df=trains, directed=True).set_time("dep", end="arr", span="transit")
        g.time.path("U", "W", min_wait=3)
        ```

        The train at 11 leaves only a minute to change, so the journey takes the one at 14.
        Leaving as late as possible, the direct train at 5 makes it, and it's also the journey
        with the fewest edges:

        ```{python}
        g.time.path("U", "W", objective="latest")
        ```

        The quickest journey changes at V, taking 20 minutes rather than the direct train's 25:

        ```{python}
        g.time.path("U", "W", objective="fastest")
        ```
        """
        if objective not in _OBJECTIVES:
            raise ValueError(
                f"objective= must be one of {', '.join(map(repr, _OBJECTIVES))}, not {objective!r}"
            )
        times = self._times()
        if objective == "fastest" and times.kind == "ordinal":
            raise ValueError(f"objective='fastest' needs durations: {_NO_DURATIONS}")
        src = self._g._resolve_node_id(source, arg="source")
        dst = self._g._resolve_node_id(target, arg="target")
        options = _journey_options(times, start, deadline, strict, min_wait, max_wait)
        edges, tails, heads, departures, arrivals = self._g._graph._time_journey(
            src, dst, objective, respect_nodes=respect_nodes, **options
        )
        return pl.DataFrame(
            [
                pl.Series("edge", edges, dtype=pl.Int64),
                pl.Series("source", tails, dtype=pl.Int64),
                pl.Series("target", heads, dtype=pl.Int64),
                times.series("departure", times._decode(departures)),
                times.series("arrival", times._decode(arrivals)),
            ]
        )

    # State

    def sync(
        self,
        data: Any,
        at: Any,
        source: str = "source",
        target: str = "target",
        key: Union[str, Sequence[str], None] = None,
        track: Union[str, Sequence[str], None] = None,
        weight: Optional[str] = None,
        rel: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        nodes: Any = None,
        node_key: str = "label",
        node_time: Optional[str] = None,
        node_end: Optional[str] = None,
        auto_create_nodes: Optional[bool] = None,
        max_ended: Optional[float] = 0.5,
        dry_run: bool = False,
    ) -> Changes:
        """
        Sync the graph's edges to a table of what's true at a time, keeping the history.

        Data about a network is often kept as its current state: a table of who follows whom,
        of which accounts are linked, of who holds which job, read again each day or week.
        Each read says what's true at that moment and nothing of what changed, so reading it
        into a graph each time loses the history. `sync()` compares the table with the
        graph's current edges (its open spans) and writes the difference as spans of time:

        - an edge whose key isn't current starts at `at`;
        - a current edge whose key the table no longer has ends at `at`;
        - a current edge whose tracked values (`track=`) changed ends at `at`, and a new
          version, with the table's values, starts there;
        - a change to other values is made in place, on the current edge.

        So after a series of syncs, the graph holds every state the tables had, and
        `time.at()` gives the network as it was at any of them. A key is matched by `key=`:
        by default the graph's edge key (see `set_edge_key()`) without its start attribute, or
        else the endpoints, with the relationship type if the table has a `rel` column. A
        table's keys must be unique, and the current edges' too.

        On a graph without time, the first sync sets it, with spans from `start=` to `end=`
        (by default `valid_from` and `valid_to`), and `at` must say what kind of time it is (a
        date, datetime, timedelta or number). On a graph with time, the edges must be spans
        of presence, and a sync can't change the past: an edge that starts after `at`, or a
        key with an edge until after it, raises. An edge that started at `at` itself is
        changed in place, and one whose key is gone then is removed (it would end where it
        started).

        A table that's missing rows (a truncated file, an export that failed halfway) would
        end every edge it lacks, so `max_ended=` raises if more than that fraction of the
        current edges would end. Nothing is written if the sync raises, and
        `time.revert_last()` undoes the last sync. With `dry_run=True`, the sync gives its
        summary and leaves the graph as it was.

        With `nodes=`, a table of the nodes' state at `at` is synced too (see
        `time.sync_nodes()`), before the edges, so that nodes that are new start before their
        edges, and nodes the table no longer has end after them.

        Parameters
        ----------
        data
            The edges at `at`: a Polars or pandas DataFrame, or a path to a file.
        at
            The time the table gives the state at, a value of the graph's kind of time (or a
            string it parses).
        source
            The column of the edges' sources. Default is `"source"`.
        target
            The column of the edges' targets. Default is `"target"`.
        key
            The columns that identify an edge from one sync to the next: a column name, or a
            tuple of them, where the `source=` and `target=` columns stand for the endpoints.
            Default is `None`, for the graph's edge key without its start attribute, or the
            endpoints (with `rel`, if the table has it).
        track
            The columns whose changes make a new version of an edge: a column name, or a tuple
            of them (`()` for none). Changes to the others are made in place. Default is
            `None`, which tracks every column but the key's.
        weight
            The column of the weights. Default is `None`, which uses the `weight` column, if
            there is one.
        rel
            The column of the relationship types. Default is `None`, which uses the `rel`
            column, if there is one.
        start
            The attribute that holds the edges' starts, for a graph without time. Default is
            `None`, which is `"valid_from"` (on a graph with time, its own).
        end
            The attribute that holds the edges' ends, for a graph without time. Default is
            `None`, which is `"valid_to"` (on a graph with time, its own).
        nodes
            A table of the nodes at `at`, synced as `time.sync_nodes()` syncs it. Default is
            `None`, which leaves the nodes as they are.
        node_key
            The column of `nodes=` that identifies a node: `"label"` (the default), which
            matches the nodes' labels, or another, which matches an attribute.
        node_time
            The attribute that holds the nodes' starts, if the graph has none. Default is
            `None`, which is `"valid_from"`.
        node_end
            The attribute that holds the nodes' ends, if the graph has none. Default is
            `None`, which is `"valid_to"`.
        auto_create_nodes
            Whether an endpoint the graph doesn't have is added as a node. Default is `None`,
            which is `True` without `nodes=` and `False` with it (where every node must be in
            `nodes=`).
        max_ended
            The largest fraction of the current edges (and nodes) that the sync may end. Default
            is `0.5`; `None` allows any.
        dry_run
            If `True`, the summary of the sync is returned and the graph left as it was.
            Default is `False`.

        Returns
        -------
        Changes
            What the sync changed, by edge (and node) IDs. Printing it gives a summary, such as
            `sync at 2024-02-01: 1 started, 1 ended, 1 changed`.

        Raises
        ------
        ValueError
            If the table has a key twice, or a null in it, or a column with the name of a time
            attribute; if the graph's times aren't spans of presence, or its edge key lacks its
            start attribute; if the sync would change the past; if it would end more than
            `max_ended=` of the current edges; or if it puts edges outside nodes' lifetimes on
            a graph whose violations raise.
        TypeError
            If `at` isn't a time of the graph's kind.
        NodeNotFoundError
            If an endpoint isn't a node, with `auto_create_nodes=False`.

        See Also
        --------
        time.apply_changes : Apply a feed of changes, each at its own time.
        time.revert_last : Undo the last sync.
        time.sync_nodes : Sync the nodes to a table of their state.
        Graph.from_snapshots : Build a graph from a series of states.

        Examples
        --------
        A team's reporting lines, as read in January:

        ```{python}
        import datetime as dt
        import polars as pl
        import edgecase as ec

        january = pl.DataFrame({
            "source": ["ana", "ben", "cy"],
            "target": ["dee", "dee", "ana"],
            "role": ["lead", "dev", "dev"],
        })
        g = ec.Graph(directed=True)
        g.time.sync(january, dt.date(2024, 1, 1))
        ```

        In February, Cy reports to Ben instead, Ben is a lead, and Eve joins:

        ```{python}
        february = pl.DataFrame({
            "source": ["ana", "ben", "cy", "eve"],
            "target": ["dee", "dee", "ben", "ben"],
            "role": ["lead", "lead", "dev", "dev"],
        })
        g.time.sync(february, dt.date(2024, 2, 1))
        ```

        The graph keeps both states, and each edge's span:

        ```{python}
        g.get_edge_df(labels=True)
        ```

        ```{python}
        g.time.at("2024-01-15").get_edge_df(labels=True)
        ```

        A table that has lost most of its rows raises rather than ending the edges it lacks:

        ```{python}
        try:
            g.time.sync(february.head(1), dt.date(2024, 3, 1))
        except ValueError as e:
            print(e)
        ```
        """
        from edgecase import _sync

        return _sync.sync(
            self._g,
            data,
            at,
            source=source,
            target=target,
            key=key,
            track=track,
            weight=weight,
            rel=rel,
            start=start,
            end=end,
            nodes=nodes,
            node_key=node_key,
            node_time=node_time,
            node_end=node_end,
            auto_create_nodes=auto_create_nodes,
            max_ended=max_ended,
            dry_run=dry_run,
        )

    def apply_changes(
        self,
        data: Any,
        time: str = "at",
        op: str = "op",
        ops: Optional[dict] = None,
        source: str = "source",
        target: str = "target",
        key: Union[str, Sequence[str], None] = None,
        track: Union[str, Sequence[str], None] = None,
        weight: Optional[str] = None,
        rel: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        auto_create_nodes: bool = True,
        dry_run: bool = False,
    ) -> Changes:
        """
        Apply a feed of changes to the graph's edges, each at its own time.

        A database's change feed (change data capture, or an audit log) gives each insert,
        update and delete of a table of edges with the time it happened. `apply_changes()`
        applies them in order of time (and in the table's order at one time), as spans:

        - an insert starts an edge, for a key with no current edge;
        - an update of a current edge's tracked values (`track=`) ends it and starts a new
          version; an update of other values is made in place;
        - a delete ends the key's current edge.

        A row has the time in its `time=` column, the operation in its `op=` column, and the
        edge's values in the others, as a table that `time.sync()` takes. The operations are
        `"insert"`, `"update"` and `"delete"`, or their first letters, in any case (and
        Debezium's `"c"` and `"r"` for inserts); `ops=` maps other codes to them. Applying a
        feed gives the graph the same history as syncing it to the table after each change.

        Nothing is written if a change raises, and `time.revert_last()` undoes the whole feed.
        With `dry_run=True`, the summary is returned and the graph left as it was.

        Parameters
        ----------
        data
            The changes: a Polars or pandas DataFrame, or a path to a file.
        time
            The column of the changes' times. Default is `"at"`.
        op
            The column of the operations. Default is `"op"`.
        ops
            A dict that maps the feed's codes to `"insert"`, `"update"` or `"delete"`. Default
            is `None`, for the codes above.
        source
            The column of the edges' sources. Default is `"source"`.
        target
            The column of the edges' targets. Default is `"target"`.
        key
            The columns that identify an edge, as in `time.sync()`.
        track
            The columns whose changes make a new version, as in `time.sync()`.
        weight
            The column of the weights. Default is `None`, which uses the `weight` column, if
            there is one.
        rel
            The column of the relationship types. Default is `None`, which uses the `rel`
            column, if there is one.
        start
            The attribute that holds the edges' starts, for a graph without time. Default is
            `None`, which is `"valid_from"`.
        end
            The attribute that holds the edges' ends, for a graph without time. Default is
            `None`, which is `"valid_to"`.
        auto_create_nodes
            Whether an endpoint the graph doesn't have is added as a node. Default is `True`.
        dry_run
            If `True`, the summary is returned and the graph left as it was. Default is
            `False`.

        Returns
        -------
        Changes
            What the feed changed, by edge IDs. Printing it gives a summary, such as
            `apply_changes from 1 to 3: 2 started, 1 ended`.

        Raises
        ------
        ValueError
            If a change doesn't fit the graph's state: an insert of a key that has a current
            edge, an update or delete of one that hasn't, or a change before its key's
            current edge started; if an operation isn't known; or for the reasons
            `time.sync()` raises.

        See Also
        --------
        time.sync : Sync to a table of the current state.
        time.apply_node_changes : Apply a feed of changes to the nodes.

        Examples
        --------
        Three days of a feed of follows: Ana follows Ben and Cy, then stops following Ben,
        and Cy's follow of Ana is muted:

        ```{python}
        import polars as pl
        import edgecase as ec

        feed = pl.DataFrame({
            "at": [1, 1, 2, 3, 3],
            "op": ["insert", "insert", "insert", "delete", "update"],
            "source": ["ana", "ana", "cy", "ana", "cy"],
            "target": ["ben", "cy", "ana", "ben", "ana"],
            "muted": [False, False, False, False, True],
        })
        g = ec.Graph(directed=True)
        g.time.apply_changes(feed)
        ```

        ```{python}
        g.get_edge_df(labels=True)
        ```
        """
        from edgecase import _sync

        return _sync.apply_changes(
            self._g,
            data,
            time=time,
            op=op,
            ops=ops,
            source=source,
            target=target,
            key=key,
            track=track,
            weight=weight,
            rel=rel,
            start=start,
            end=end,
            auto_create_nodes=auto_create_nodes,
            dry_run=dry_run,
        )

    def revert_last(self) -> "Graph":
        """
        Undo the last sync, change feed, ending or prune.

        `time.sync()`, `time.apply_changes()`, their node counterparts, `time.end_edges()`,
        `time.end_nodes()` and `time.prune()` keep what they changed, so the last of them can
        be undone: its new edges and nodes are removed, the edges and nodes it removed come
        back with their IDs, and the attributes it changed (and the graph's time configuration,
        if it set one) are as they were. It's recorded as a step of its own.

        Only the last change can be undone, and only while nothing else has changed the graph
        since.

        Returns
        -------
        Graph
            The graph, for chaining.

        Raises
        ------
        ValueError
            If there's no change to undo, or the graph has changed since.

        Examples
        --------
        A sync that read the wrong file can be taken back:

        ```{python}
        import polars as pl
        import edgecase as ec

        g = ec.Graph()
        g.time.sync(pl.DataFrame({"source": ["a", "b"], "target": ["b", "c"]}), 1)
        g.time.sync(pl.DataFrame({"source": ["x"], "target": ["y"]}), 2, max_ended=None)
        g.time.revert_last()
        g.get_edge_df(labels=True)
        ```
        """
        from edgecase import _sync

        return _sync.revert_last(self._g)

    def sync_times(self) -> list:
        """
        The times the graph was synced to, in order.

        Each `time.sync()` and `time.sync_nodes()` adds its `at`, and each change feed the
        time of its last change (`time.revert_last()` takes it off again). The times aren't
        saved with the graph.

        Returns
        -------
        list
            The times, as values of the graph's kind.

        Examples
        --------
        ```{python}
        import polars as pl
        import edgecase as ec

        g = ec.Graph()
        for day in (1, 2, 3):
            g.time.sync(pl.DataFrame({"source": ["a"], "target": [f"n{day}"]}), day,
                        max_ended=None)
        g.time.sync_times()
        ```
        """
        from edgecase import _sync

        return _sync.sync_times(self._g)

    def sync_nodes(
        self,
        data: Any,
        at: Any,
        key: str = "label",
        node_time: Optional[str] = None,
        node_end: Optional[str] = None,
        end_edges: bool = False,
        max_ended: Optional[float] = 0.5,
        dry_run: bool = False,
    ) -> Changes:
        """
        Sync the graph's nodes to a table of the nodes that exist at a time.

        A node's lifetime is declared by its `node_time=` and `node_end=` attributes (see
        `Graph.set_time()`). `sync_nodes()` compares a table of the nodes that exist at `at`
        (accounts that are open, products on sale) with the graph's current nodes, those
        without an end:

        - a node the graph doesn't have is added, starting at `at`;
        - a current node the table no longer has ends at `at`;
        - a node that had ended and is in the table again comes back at `at`, with a gap in
          its lifetime from its end to `at` (see `time.node_lifetimes()`);
        - the table's other values are set on the nodes in place.

        A node is matched by `key=`: its label, or with another column, the attribute of that
        name. Nodes keep their IDs, so an edge that's a violation (outside the lifetime of an
        end, see `time.violations()`) can be found once a node ends. With `end_edges=True`,
        the open edges of a node that ends are ended with it.

        On a graph without node lifetimes, the first sync sets `node_time=` and `node_end=`
        (by default `valid_from` and `valid_to`), keeping the rest of its time configuration
        (and on a graph without time, giving it spans of `valid_from` to `valid_to`). As with
        `time.sync()`, `max_ended=` guards against a table that's missing rows, nothing is
        written if it raises, `dry_run=True` only gives the summary, and
        `time.revert_last()` undoes it.

        Parameters
        ----------
        data
            The nodes at `at`: a Polars or pandas DataFrame, or a path to a file.
        at
            The time the table gives the nodes at.
        key
            The column that identifies a node: `"label"` (the default), matched with the nodes'
            labels, or another, matched with the attribute of that name. With another key, a
            `label` column gives the labels of new nodes (by default, the key's values).
        node_time
            The attribute that holds the nodes' starts, if the graph has none. Default is
            `None`, which is `"valid_from"`.
        node_end
            The attribute that holds the nodes' ends, if the graph has none. Default is `None`,
            which is `"valid_to"`.
        end_edges
            Whether a node that ends ends its open edges too. Default is `False`.
        max_ended
            The largest fraction of the current nodes that the sync may end. Default is `0.5`;
            `None` allows any.
        dry_run
            If `True`, the summary is returned and the graph left as it was. Default is
            `False`.

        Returns
        -------
        Changes
            What the sync changed, by node (and edge) IDs.

        Raises
        ------
        ValueError
            If the table has a key twice or a null key, or a column named as a lifetime
            attribute; if two nodes share a key attribute's value; if the sync would change
            the past (end a node that starts after `at`, or bring back one that ended after
            it); or if it would end more than `max_ended=` of the current nodes.

        See Also
        --------
        time.sync : Sync the edges, and with `nodes=`, the nodes too.
        time.apply_node_changes : Apply a feed of changes to the nodes.
        time.node_lifetimes : The spans of the nodes' lifetimes.
        time.end_nodes : End some nodes.

        Examples
        --------
        The open accounts in each of three months, where Cy closes an account in February and
        opens it again in March:

        ```{python}
        import polars as pl
        import edgecase as ec

        g = ec.Graph()
        g.time.sync_nodes(pl.DataFrame({"label": ["ana", "ben", "cy"]}), 1)
        g.time.sync_nodes(pl.DataFrame({"label": ["ana", "ben"]}), 2)
        g.time.sync_nodes(pl.DataFrame({"label": ["ana", "ben", "cy"]}), 3)
        ```

        ```{python}
        g.time.node_lifetimes()
        ```
        """
        from edgecase import _sync

        return _sync.sync_nodes(
            self._g,
            data,
            at,
            key=key,
            node_time=node_time,
            node_end=node_end,
            end_edges=end_edges,
            max_ended=max_ended,
            dry_run=dry_run,
        )

    def apply_node_changes(
        self,
        data: Any,
        time: str = "at",
        op: str = "op",
        ops: Optional[dict] = None,
        key: str = "label",
        node_time: Optional[str] = None,
        node_end: Optional[str] = None,
        end_edges: bool = False,
        dry_run: bool = False,
    ) -> Changes:
        """
        Apply a feed of changes to the graph's nodes, each at its own time.

        The node counterpart of `time.apply_changes()`: in order of time, an insert adds a
        node (or brings back one that had ended), an update sets a current node's values in
        place, and a delete ends it. The rows have the time in their `time=` column, the
        operation in their `op=` column (with the codes `time.apply_changes()` takes) and the
        node's values in the others, as a table that `time.sync_nodes()` takes.

        Parameters
        ----------
        data
            The changes: a Polars or pandas DataFrame, or a path to a file.
        time
            The column of the changes' times. Default is `"at"`.
        op
            The column of the operations. Default is `"op"`.
        ops
            A dict that maps the feed's codes to `"insert"`, `"update"` or `"delete"`. Default
            is `None`.
        key
            The column that identifies a node, as in `time.sync_nodes()`. Default is `"label"`.
        node_time
            The attribute that holds the nodes' starts, if the graph has none. Default is
            `None`, which is `"valid_from"`.
        node_end
            The attribute that holds the nodes' ends, if the graph has none. Default is `None`,
            which is `"valid_to"`.
        end_edges
            Whether a node that ends ends its open edges too. Default is `False`.
        dry_run
            If `True`, the summary is returned and the graph left as it was. Default is
            `False`.

        Returns
        -------
        Changes
            What the feed changed, by node (and edge) IDs.

        Raises
        ------
        ValueError
            If a change doesn't fit the nodes' state: an insert of a current node, an update or
            delete of one that isn't current, or a change before its node started (or, for an
            insert, ended); or for the reasons `time.sync_nodes()` raises.

        Examples
        --------
        ```{python}
        import polars as pl
        import edgecase as ec

        feed = pl.DataFrame({
            "at": [1, 1, 4, 6],
            "op": ["insert", "insert", "delete", "insert"],
            "label": ["ana", "ben", "ben", "ben"],
        })
        g = ec.Graph()
        g.time.apply_node_changes(feed)
        g.time.node_lifetimes()
        ```
        """
        from edgecase import _sync

        return _sync.apply_node_changes(
            self._g,
            data,
            time=time,
            op=op,
            ops=ops,
            key=key,
            node_time=node_time,
            node_end=node_end,
            end_edges=end_edges,
            dry_run=dry_run,
        )

    def clock(
        self,
        t: Any,
        history: Optional[bool] = None,
        track: Optional[Union[str, Sequence[str]]] = None,
        record_as: Optional[str] = None,
    ) -> "Graph":
        """
        Set the graph's clock, a current time that the changes made under it are stamped with.

        An application that builds a graph as data comes in (a Shiny app, a notebook following
        a feed) knows when each change happens but has no table of changes to hand over. Under
        a clock, `add_node()` and `add_nodes()` start the nodes' lifetimes at the clock's time
        (a node that ended and is added again comes back, with a gap), `add_edge()` and
        `add_edges()` open spans then (or record events, on a graph of events), and
        `time.end_edges()` and `time.end_nodes()` end them then, so the graph keeps its history
        as `time.sync()` does. A call given its own time (the start attribute, as `ts=...`)
        keeps it. The clock stays where it's set until it's set again, and it only moves
        forward.

        On a graph without time, the first change under the clock gives it time, as spans with
        `valid_from` and `valid_to` (lifetimes too, with nodes); a string is then read as an ISO
        date or datetime.

        With history kept (the default), the deletes (`delete_node()`, `delete_edge()` and the
        others) raise, since they would erase the graph's past; end the nodes or edges instead.
        On a graph of events, edges can still be deleted, since an event has nothing to end.
        `set_edge_attrs()` of an attribute in `track=` ends each current edge whose value
        changes and starts a new version, with a new ID, as a sync does; other attributes are
        edited in place.

        Each call's step in the log keeps the clock's time (see `print_steps()`), and the
        graph's summary (`g.time`) shows the clock. Views and new graphs made from the graph
        don't have its clock.

        Parameters
        ----------
        t
            The time: a value of the graph's times (or a string it reads), `"now"` (the time
            when each call is made, in the graph's time zone, for a graph of datetimes or
            dates), a function that gives the time for each call, or `None` to stop the clock.
        history
            Whether the graph keeps its history: with `False`, deletes delete and attributes
            are edited in place. Default is `True`, or the clock's setting.
        track
            The attributes whose changes by `set_edge_attrs()` start new versions of the
            edges. Default is none, or the clock's setting.
        record_as
            An attribute to write the clock's time to on whatever each call adds or ends (as
            when a change was learned of, while the calls give their own times). Default is
            none, or the clock's setting.

        Returns
        -------
        Graph
            The graph, for chaining.

        Raises
        ------
        ValueError
            If the time is before the clock's, the graph has edges but no time, its spans are
            trips (`span='transit'`), or `track=` is given with `history=False`.

        Examples
        --------
        A graph built under a clock: three nodes and two links on 1 March, then, on the 4th,
        the A to B link ends and A links to C:

        ```{python}
        import edgecase as ec

        g = (
            ec.Graph(directed=True)
            .time.clock("2024-03-01")
            .add_nodes(["A", "B", "C"])
            .add_edges([("A", "B"), ("B", "C")])
            .time.clock("2024-03-04")
        )
        g.time.end_edges(1)
        g.add_edge("A", "C")
        g.get_edge_df(labels=True)
        ```

        The graph keeps the links of 2 March, and each step its time:

        ```{python}
        g.time.at("2024-03-02").get_edge_df(labels=True)
        ```

        ```{python}
        g.print_steps()
        ```

        A tracked attribute keeps its history too: B to C's status changes on the 6th, and the
        link of before stays as it was:

        ```{python}
        g.time.clock("2024-03-06", track="status")
        g.set_edge_attrs("status", "slow", edge_ids=[2])
        g.get_edge_df(labels=True)
        ```
        """
        from edgecase._clock import set_clock

        return set_clock(self._g, t, history=history, track=track, record_as=record_as)

    def end_edges(self, edges: Union[int, Sequence[int]], at: Any = None) -> Changes:
        """
        End open edges at a time.

        Each edge, given by its ID, must be timed, open (a span with no end) and started
        before `at`; its end attribute is set to `at` (one unit before it, for inclusive
        ends). `time.revert_last()` undoes it.

        Parameters
        ----------
        edges
            An edge ID, or a list of them.
        at
            The time they end. Under a clock (`time.clock()`), it's the clock's time by
            default; otherwise it must be given.

        Returns
        -------
        Changes
            The edges ended.

        Raises
        ------
        ValueError
            If the graph has no time, or an edge is untimed, has ended or starts at or after
            `at`.
        TypeError
            If `at` isn't given and the graph has no clock.
        EdgeNotFoundError
            If an edge doesn't exist.

        Examples
        --------
        ```{python}
        import polars as pl
        import edgecase as ec

        g = ec.Graph()
        g.time.sync(pl.DataFrame({"source": ["a", "b"], "target": ["b", "c"]}), 1)
        g.time.end_edges(1, 5)
        g.get_edge_df(labels=True)
        ```
        """
        from edgecase import _sync

        return self._clocked(_sync.end_edges, "edges", edges, at)

    def _clocked(self, end, what: str, items, at, **settings) -> Changes:
        """`end()` of `items` at `at`, which under a clock defaults to its time (and the clock's
        `record_as=` attribute is written)."""
        graph = self._g
        if graph._clock is None:
            if at is None:
                raise TypeError(
                    f"end_{what}() needs at=, the time the {what} end, since the graph has no "
                    "clock (time.clock()) to end them at its time"
                )
            return end(graph, items, at, **settings)
        from edgecase._clock import stamping

        with stamping(graph) as stamp:
            stamped = None if stamp.record_as is None else (stamp.record_as, stamp.value)
            return end(graph, items, stamp.value if at is None else at, stamp=stamped, **settings)

    def end_nodes(
        self,
        nodes: Union[int, str, Sequence[Union[int, str]]],
        at: Any = None,
        end_edges: bool = False,
    ) -> Changes:
        """
        End nodes at a time.

        Each node, given by its ID or label, must be current (with no end) and must start
        before `at`; its `node_end=` attribute is set to `at` (on a graph without one, the
        graph's node lifetimes are set, as `time.sync_nodes()` sets them). With
        `end_edges=True`, their open edges end too. `time.revert_last()` undoes it.

        Parameters
        ----------
        nodes
            A node (ID or label), or a list of them.
        at
            The time they end. Under a clock (`time.clock()`), it's the clock's time by
            default; otherwise it must be given.
        end_edges
            Whether the nodes' open edges end with them. Default is `False`.

        Returns
        -------
        Changes
            The nodes (and edges) ended.

        Raises
        ------
        ValueError
            If the graph has no time, or a node has ended or starts at or after `at`.
        TypeError
            If `at` isn't given and the graph has no clock.
        NodeNotFoundError
            If a node doesn't exist.

        Examples
        --------
        ```{python}
        import polars as pl
        import edgecase as ec

        g = ec.Graph()
        g.time.sync(pl.DataFrame({"source": ["a", "b"], "target": ["b", "c"]}), 1)
        g.time.end_nodes("c", 4, end_edges=True)
        ```
        """
        from edgecase import _sync

        return self._clocked(_sync.end_nodes, "nodes", nodes, at, end_edges=end_edges)

    def prune(self, before: Any, drop_isolated: bool = False, dry_run: bool = False) -> Changes:
        """
        Delete the history before a time.

        A graph kept up to date, by syncs, change feeds or a clock, keeps its whole history;
        pruning keeps what's needed from a time on. Removed are the events before `before` and
        the spans that ended at or before it (a span still open, or ending after it, stays
        whole), the nodes whose lifetimes ended by then, with their edges, and, for a node that
        left and came back, the spans of its lifetime before then (it starts again when it last
        came back). Untimed edges stay. So from `before` on, the graph has the edges and the
        lifetimes it had, and views, windows and journeys from then are as they were (but a
        start inferred from a node's first edge is now inferred from its first edge left).

        The time is kept, and the graph's summary (`g.time`) shows it. `time.revert_last()`
        undoes a prune.

        Parameters
        ----------
        before
            The time from which the history is kept.
        drop_isolated
            Whether the nodes left with no edges by the prune, and with no lifetime of their
            own, are removed too. Default is `False`.
        dry_run
            Whether to only say what the prune would remove, leaving the graph as it is.
            Default is `False`.

        Returns
        -------
        Changes
            The edges and nodes removed (`deleted` and `nodes_deleted`) and the nodes given a
            later start (`nodes_updated`).

        Raises
        ------
        ValueError
            If the graph has no time.

        Examples
        --------
        Calls on four days, of which a dry run says what pruning before the 3rd would take:

        ```{python}
        import datetime as dt
        import polars as pl
        import edgecase as ec

        calls = pl.DataFrame({
            "source": ["A", "B", "B", "C"],
            "target": ["B", "C", "D", "D"],
            "day": [dt.date(2024, 1, d) for d in (1, 2, 3, 4)],
        })
        g = ec.Graph(edges_df=calls, directed=True).set_time("day")
        g.time.prune(dt.date(2024, 1, 3), dry_run=True)
        ```

        Pruned, the graph keeps the calls from the 3rd on, and A, with no calls left, goes too:

        ```{python}
        g.time.prune(dt.date(2024, 1, 3), drop_isolated=True)
        g.get_edge_df(labels=True)
        ```
        """
        from edgecase import _sync

        return _sync.prune(self._g, before, drop_isolated=drop_isolated, dry_run=dry_run)

    def node_lifetimes(self) -> pl.DataFrame:
        """
        The spans of the nodes' lifetimes.

        A node lives from its start to its end, and a node that ended and came back (by
        `time.sync_nodes()` or `time.apply_node_changes()`) has a gap between: it has a row
        for each span. A start that isn't declared is inferred, as `Graph.set_time()` says:
        from the node's first edge, or from the beginning with
        `node_start_default="beginning"` (where it's null).

        Returns
        -------
        pl.DataFrame
            One row per span, in node ID order: the node's `id` and `label`, the span's `start`
            and `end` (null if it's open, or for an inferred start with no edges), and
            `start_inferred`, whether the start was inferred rather than declared.

        Raises
        ------
        ValueError
            If the graph has no time.

        Examples
        --------
        ```{python}
        import polars as pl
        import edgecase as ec

        g = ec.Graph()
        g.time.sync_nodes(pl.DataFrame({"label": ["ana", "ben"]}), 1)
        g.time.end_nodes("ben", 3)
        g.time.node_lifetimes()
        ```
        """
        from edgecase import _sync

        return _sync.node_lifetimes(self._g, self._times())

    # Gaps between events, and splits

    def inter_event_times(self, by: Optional[str] = "node", labels: bool = False) -> pl.DataFrame:
        """
        The times between consecutive events: of each node, of each pair of nodes, or of the
        whole graph.

        ![Times between events](../assets/graphs/inter-event-times.light.svg){.lightbox fig-alt="A timeline of hours 0 to 22 with a row for each of three people, a tick at each hour they sent or got a message. Ann's ticks are at 1, 2, 3, 20 and 21, Bo's at 1, 3, 10, 20 and 21, and Cy's at 2 and 10. Between each tick and the next is a gap, drawn in the accent color and labeled with its length: Ann's are 1, 1, 17 and 1, Bo's 2, 7, 10 and 1, and Cy's 8." width="100%"}

        A node's events are the edges it's an end of (a loop counts once), a pair's are the
        edges between the two (on a directed graph, from the one to the other), and the graph's
        are all its edges. Each gap is the time from one event to the next, so `n` events give
        `n - 1` gaps, and events at the same time give a gap of zero. A span's time is its
        start. Untimed edges have no time, so they're left out.

        Parameters
        ----------
        by
            Whose events: `"node"` (the default), `"pair"`, or `None` for all of the graph's.
        labels
            If `True`, the `source` and `target` columns of `by="pair"` hold the nodes' labels
            rather than their IDs, as in `get_edge_df()`.

        Returns
        -------
        pl.DataFrame
            A row per gap, in order of time: with `by="node"`, the node's `id` and `label` and
            the `gap`, in node ID order; with `by="pair"`, the pair's `source` and `target` and
            the `gap`, in their order (on an undirected graph, `source` is the end with the
            smaller ID); and with `by=None`, the `gap` alone. A gap is a duration for dates,
            datetimes and durations, a number for numbers, and a number of stages for ordinal
            time.

        Raises
        ------
        ValueError
            If the graph has no time.

        See Also
        --------
        burstiness : How bursty the gaps are.

        Examples
        --------
        Messages between three people, at hours of the day:

        ```{python}
        import polars as pl
        import edgecase as ec

        messages = pl.DataFrame({
            "source": ["ann", "ann", "ann", "bo", "ann", "bo"],
            "target": ["bo", "cy", "bo", "cy", "bo", "ann"],
            "hour": [1, 2, 3, 10, 20, 21],
        })
        g = ec.Graph(edges_df=messages, directed=True).set_time("hour")
        g.time.inter_event_times()
        ```

        Ann was busy for the first three hours and the last two, with 17 quiet hours between.
        Of the pairs, only Ann and Bo wrote more than once, and only Ann to Bo:

        ```{python}
        g.time.inter_event_times(by="pair", labels=True)
        ```
        """
        times = self._times()
        events, key = _event_times(times, by)
        gaps = _gaps(events, key)
        if by == "node":
            return gaps.select("id", _labels_of(self._g, "id").alias("label"), "gap")
        if by == "pair":
            return gaps.select(*_pair_columns(self._g, labels), "gap")
        return gaps.select("gap")

    def burstiness(
        self, by: Optional[str] = "node", corrected: bool = True, labels: bool = False
    ) -> pl.DataFrame:
        """
        How bursty each node's events are, or each pair's, or the graph's: the burstiness and
        the memory of the times between them (Goh and Barabási, 2008).

        ![Burstiness](../assets/graphs/burstiness.light.svg){.lightbox fig-alt="A timeline of ten hours, in minutes, with three rows. Ann posts in three bursts, three posts a few minutes apart at the start, at 4 hours and at 8 hours, a burstiness of 0.54. Bo posts every two hours, a burstiness of -1. The chat, with both people's posts, is between, at 0.23." width="100%"}

        The burstiness *B* of a sequence of gaps with mean *μ* and standard deviation *σ* is
        *(σ - μ) / (σ + μ)*: near 1 for bursts of activity separated by long silences, 0 for
        events at random (a Poisson process), and -1 for events evenly spaced. With few events,
        *B* is biased, so by default it's corrected for the number of gaps *n*, as Kim and Jo
        (2016) give it, with *r = σ / μ*:

        *B = (√(n + 1) r - √(n - 1)) / ((√(n + 1) - 2) r + √(n - 1))*

        That's 1 for the most bursty *n* gaps (all of them zero but one), -1 for even gaps, and
        about 0 for events at random times. The memory *M* is the correlation of each gap with
        the next: positive when long gaps follow long ones and short follow short, and negative
        when they alternate.

        The events and gaps are those of `inter_event_times()`.

        Parameters
        ----------
        by
            Whose events: `"node"` (the default), `"pair"`, or `None` for all of the graph's.
        corrected
            Whether to correct the burstiness for the number of gaps. Default is `True`.
        labels
            If `True`, the `source` and `target` columns of `by="pair"` hold the nodes' labels
            rather than their IDs, as in `get_edge_df()`.

        Returns
        -------
        pl.DataFrame
            With `by="node"`, a row per node, in ID order: its `id` and `label`, the number of
            `events`, the `burstiness` and the `memory`. With `by="pair"`, a row per pair with
            events, with `source` and `target` (as in `inter_event_times()`) instead of `id` and
            `label`. With `by=None`, one row, for the graph. The burstiness is null with fewer
            than three events, or with all of them at once, and the memory is null with fewer
            than four events, or when the gaps it compares don't vary.

        Raises
        ------
        ValueError
            If the graph has no time.

        See Also
        --------
        inter_event_times : The gaps themselves.

        Examples
        --------
        Two people post in a group chat. Ann posts in bursts, three posts a few minutes apart,
        and Bo posts every two hours:

        ```{python}
        import polars as pl
        import edgecase as ec

        ann = [0, 2, 5, 240, 241, 245, 480, 484, 486]
        bo = [0, 120, 240, 360, 480, 600]
        posts = pl.DataFrame({
            "source": ["ann"] * len(ann) + ["bo"] * len(bo),
            "target": "chat",
            "minute": ann + bo,
        })
        g = ec.Graph(edges_df=posts, directed=True).set_time("minute")
        g.time.burstiness()
        ```

        The chat, with both people's posts, is somewhere between. Ann's memory is negative
        because each of Ann's long gaps follows a short one and is followed by one.
        """
        if not isinstance(corrected, bool):
            raise TypeError(f"corrected= must be True or False, not {type(corrected).__name__}")
        times = self._times()
        events, key = _event_times(times, by)
        gaps = _gaps(events, key)
        gap = pl.col("gap")
        if isinstance(gaps.schema["gap"], pl.Duration):
            gap = gap.dt.total_microseconds()
        gaps = gaps.with_columns(x=gap.cast(pl.Float64))
        counts = events.group_by(key).len("events") if key else events.select(events=pl.len())
        stats = _gap_stats(gaps, key, corrected)
        if not key:
            frame = pl.concat([counts, stats], how="horizontal")
        else:
            frame = counts.join(stats, on=key, how="left", maintain_order="left")
        if by == "node":
            ids = pl.DataFrame({"id": pl.Series(self._g.get_node_ids(limit=None), dtype=pl.Int64)})
            frame = ids.join(frame, on="id", how="left").with_columns(
                pl.col("events").fill_null(0)
            )
            frame = frame.sort("id").select(
                "id", _labels_of(self._g, "id").alias("label"), "events", "burstiness", "memory"
            )
        elif by == "pair":
            frame = frame.sort(key).select(
                *_pair_columns(self._g, labels), "events", "burstiness", "memory"
            )
        return frame.with_columns(pl.col("events").cast(pl.Int64))

    def split(
        self,
        train_end=None,
        val_end=None,
        fractions: Optional[Sequence[float]] = None,
        new_nodes: Optional[str] = None,
    ) -> "TemporalSplit":
        """
        Split the edges into a training part, a validation part and a test part, in order of
        time.

        ![Split in order of time](../assets/graphs/split.light.svg){.lightbox fig-alt="Ratings of three films (A, B and C) by four people over eight days, a row per person and a column per day. Days 1 to 4 are shaded as the training part (accent color), days 5 and 6 as the validation part (teal), and days 7 and 8 as the test part (violet), and each rating takes the color of its part. u4 is marked new: their ratings are on days 6 and 8, after training." width="100%"}

        A model that predicts edges is trained on edges from the past and tested on edges from
        the future: a random split of the edges would train it on the future. The training part
        has the edges that start before `train_end`, the validation part those that start from
        then and before `val_end`, and the test part those from `val_end` on. A span is in the
        part its start is in, so every timed edge is in one part. Untimed edges are in none,
        unless `set_time(untimed="always")` has them present at every time, when they're known
        in training and are in the training part.

        `fractions=` puts the boundaries at quantiles of the edges' times instead, as the
        Temporal Graph Benchmark (Huang et al., 2023) does: `fractions=(0.7, 0.15, 0.15)` puts
        70% of the edges in training, and 15% in each of the others. Edges at the same time stay
        in the same part, so the fractions are approximate.

        Every part has every node, so models can embed the nodes of the later parts (the
        transductive setting). A node is *new* if it isn't known by the end of training: if it
        has no edge in the training part, or, with declared lifetimes (`node_time=` in
        `Graph.set_time()`), if it arrived at or after `train_end`. The second is the better
        test, since a member who joined early but stayed quiet isn't unseen. For the inductive
        setting, `new_nodes="drop"` removes the later edges that touch a new node, and
        `new_nodes="only"` keeps only those, to test a model on nodes it hasn't seen.

        Parameters
        ----------
        train_end
            The end of the training part and the start of the validation part, as a time of the
            graph's (as for `window()`).
        val_end
            The end of the validation part and the start of the test part. Without it, there's
            no validation part: the test part starts at `train_end`.
        fractions
            The fractions of the edges in each part, three numbers that add up to 1, instead of
            `train_end=` and `val_end=`. The first and the last must be positive.
        new_nodes
            What to do with the edges in the validation and test parts that touch a new node:
            `None` (the default) keeps them, `"drop"` removes them, and `"only"` keeps only
            them.

        Returns
        -------
        TemporalSplit
            The three parts, `train`, `val` and `test`, each a graph with every node, and the
            boundaries and the new nodes. Unpacking it gives the three parts.

        Raises
        ------
        ValueError
            If the graph has no time, `val_end` is before `train_end`, or with `fractions=`, if
            the graph has no timed edges, or so few that a part would be empty.

        Examples
        --------
        Ratings of three films by four people, on eight days:

        ```{python}
        import polars as pl
        import edgecase as ec

        ratings = pl.DataFrame({
            "source": ["u1", "u2", "u1", "u3", "u2", "u4", "u3", "u4"],
            "target": ["Alien", "Brazil", "Clue", "Alien", "Alien", "Alien", "Brazil", "Clue"],
            "day": [1, 2, 3, 4, 5, 6, 7, 8],
        })
        g = ec.Graph(edges_df=ratings, directed=True).set_time("day")
        parts = g.time.split(train_end=5, val_end=7)
        parts
        ```

        ```{python}
        parts.test.get_edge_df(labels=True).select("source", "target", "day")
        ```

        `u4` rated nothing before day 5, so a model trained on the first four days can't know
        them. Without their ratings, the validation and test parts have one each:

        ```{python}
        train, val, test = g.time.split(train_end=5, val_end=7, new_nodes="drop")
        val.count_edges(), test.count_edges()
        ```

        The same boundaries, as fractions of the edges:

        ```{python}
        g.time.split(fractions=(0.5, 0.25, 0.25))
        ```
        """
        times = self._times()
        if new_nodes not in (None, "drop", "only"):
            raise ValueError(f"new_nodes= must be None, 'drop' or 'only', not {new_nodes!r}")
        edges = times.edges
        if fractions is not None:
            if train_end is not None or val_end is not None:
                raise ValueError("give fractions= or train_end= (and val_end=), not both")
            lo, hi = _split_quantiles(sorted(s for *_, s, _ in edges), fractions)
        elif train_end is None:
            raise ValueError("split() needs train_end= or fractions=")
        else:
            lo = times.bound(train_end, "train_end")
            hi = lo if val_end is None else times.bound(val_end, "val_end")
            if hi < lo:
                raise ValueError("val_end= can't be before train_end=")
        parts: tuple[list, list, list] = ([], [], [])
        for eid, _, _, s, _ in edges:
            parts[0 if s < lo else 1 if s < hi else 2].append(eid)
        if times.config.untimed == "always":
            parts[0].extend(times.untimed)
        ends = {
            eid: (u, v)
            for eid, u, v in self._g.get_edge_df().select("id", "source", "target").iter_rows()
        }
        new = _new_nodes(self._g, times, lo, {n for eid in parts[0] for n in ends[eid]})
        later = [eid for eid in parts[1] + parts[2] if new.intersection(ends[eid])]
        found = sorted({n for eid in later for n in ends[eid] if n in new})
        dropped = 0
        if new_nodes is not None:
            touched = set(later)
            for part in parts[1:]:
                kept = [eid for eid in part if (eid in touched) == (new_nodes == "only")]
                dropped += len(part) - len(kept)
                part[:] = kept
        view = type(self._g)._from_rust
        graphs = [view(self._g._graph._edges_view(part)) for part in parts]
        if times.kind == "ordinal":
            lo, hi = times.label(lo), times.label(hi)
        return TemporalSplit(*graphs, lo, hi, found, new_nodes, dropped)

    # Motifs and cycles

    def motif_counts(self, delta) -> pl.DataFrame:
        """
        Count the temporal motifs of three edges on two or three nodes: the 36 of Paranjape,
        Benson and Leskovec (2017).

        ![Temporal motifs](../assets/graphs/motif-counts.light.svg){.lightbox fig-alt="Messages between ann, bo and cy, each edge labeled with its ID and its minute: ann to bo at 0, bo to cy at 4, cy to ann at 9, bo to ann at 15 and ann to cy at 18. Within ten minutes, two motifs of three messages happen once each: M12 (a to b, c to b, b to a), in minutes 9 to 18, and M24 (a to b, b to c, c to a), in minutes 0 to 9. The table lists them with their patterns and counts, and the other 34 motifs with a count of 0." width="100%"}

        A *δ-temporal motif* is a sequence of edges in order of time, each after the one
        before, with the last at most `delta` after the first. Each of the 36 motifs starts
        with an edge from a node *a* to a node *b*, and is named by the second edge (the row of
        the paper's 6 × 6 grid, `M1` to `M6`: *c → b*, *b → c*, *c → a*, *a → c*, *b → a* or
        *a → b*) and the third (the column, 1 to 6: *a → b*, *b → a*, *a → c*, *c → a*,
        *b → c* or *c → b*). `M24` is *a → b*, *b → c*, *c → a*: a message passed around a
        triangle and back to its sender. The motifs of rows 5 and 6 with columns 1 and 2 are on
        two nodes, and the others on three.

        Edges at the same time aren't in order, so no motif has two of them. A span's time is
        its start, and untimed edges and loops are left out. The counts are of the instances,
        each a sequence of edges: a burst of five messages from *a* to *b* has ten instances of
        `M61`. They're computed with the paper's fast algorithms (as in SNAP's
        `TempMotifCounter`), in one pass over the edges for each pair of nodes, each node and
        each triangle.

        Parameters
        ----------
        delta
            The most time from a motif's first edge to its last: a duration string such as
            `"1h"` or a timedelta for dates, datetimes and durations, or a number for numbers.
            For ordinal time, it counts stages.

        Returns
        -------
        pl.DataFrame
            A row per motif, in the order of the grid (`M11`, `M12`, ..., `M66`): its `motif`
            name, the number of `nodes` it's on, its `pattern` of edges, and its `count`.

        Raises
        ------
        ValueError
            If the graph has no time or isn't directed (`motifs()` finds the instances of a
            pattern on an undirected graph).

        See Also
        --------
        motifs : The instances of a motif, or of any pattern of edges.
        cycles : Cycles of edges in order of time, of any length.

        Examples
        --------
        Three people message each other, the times in minutes. Which motifs happen within ten
        minutes?

        ```{python}
        import polars as pl
        import edgecase as ec

        messages = pl.DataFrame({
            "source": ["ann", "bo", "cy", "bo", "ann"],
            "target": ["bo", "cy", "ann", "ann", "cy"],
            "minute": [0, 4, 9, 15, 18],
        })
        g = ec.Graph(edges_df=messages, directed=True).set_time("minute")
        counts = g.time.motif_counts(delta=10)
        counts.filter(pl.col("count") > 0)
        ```

        In minutes 0 to 9, a message went from ann to bo, from bo to cy, and from cy back to
        ann: an `M24`. In minutes 9 to 18, ann got messages from cy and then bo, and replied to
        cy: an `M12`. The other sequences of three messages take longer than ten minutes.
        """
        times = self._times()
        if not self._g.is_directed():
            raise ValueError(
                "motif_counts() counts motifs of directed edges, and the graph is undirected; "
                "motifs() finds a pattern's instances on an undirected graph"
            )
        grid = self._g._graph._time_motif_counts(_delta_keys(times, delta))
        names = list(_MOTIFS)
        patterns = [_MOTIFS[name] for name in names]
        sizes = [len({n for edge in p for n in edge}) for p in patterns]
        return pl.DataFrame(
            [
                pl.Series("motif", names, dtype=pl.String),
                pl.Series("nodes", sizes, dtype=pl.Int64),
                pl.Series("pattern", [", ".join(f"{u}→{v}" for u, v in p) for p in patterns]),
                pl.Series("count", [c for row in grid for c in row], dtype=pl.Int64),
            ]
        )

    def motifs(
        self, pattern, delta, limit: Optional[int] = None, labels: bool = False
    ) -> pl.DataFrame:
        """
        Find the instances of a temporal motif: a pattern of edges, in order of time, within
        `delta`.

        ![Instances of a motif](../assets/graphs/motifs.light.svg){.lightbox fig-alt="Messages between ann, bo and cy, each edge labeled with its ID and its minute: ann to bo at 0, bo to cy at 4, cy to ann at 9, bo to ann at 15 and ann to cy at 18. The pattern a to b, then b to c, within ten minutes, has three instances: ann, bo, cy by edges 1 and 2 (accent color), bo, cy, ann by edges 2 and 3 (teal), and bo, ann, cy by edges 4 and 5 (violet). Edge 2, in two of them, is drawn in both colors. The table lists each instance's nodes and edges." width="100%"}

        The pattern is a list of edges between named nodes, such as
        `[("a", "b"), ("b", "c"), ("c", "a")]`, or the name of one of the motifs of
        `motif_counts()`, such as `"M24"` (the same pattern). An instance maps the pattern's
        nodes to distinct nodes of the graph and its edges to edges between them, each after
        the one before, with the last at most `delta` after the first. On an undirected graph,
        a pattern's edges match edges either way round.

        Edges at the same time aren't in order, so no instance has two of them. A span's time
        is its start, and untimed edges and loops are left out.

        Parameters
        ----------
        pattern
            The edges of the pattern, in order, as pairs of names (strings or other values), or
            a motif's name, `"M11"` to `"M66"`. An edge can't join a name to itself.
        delta
            The most time from an instance's first edge to its last: a duration string such as
            `"1h"` or a timedelta for dates, datetimes and durations, or a number for numbers.
            For ordinal time, it counts stages.
        limit
            The most instances to find. Default is `None`, for all of them.
        labels
            If `True`, the nodes' columns hold their labels rather than their IDs.

        Returns
        -------
        pl.DataFrame
            A row per instance, in order of the times of its edges: a column for each of the
            pattern's names (in the order they first appear), holding the node it maps to, then
            the IDs of the `edges` in order, and the `start` and `end`, the times of the first
            and last.

        Raises
        ------
        ValueError
            If the graph has no time, `pattern` isn't a motif's name or has an edge that joins
            a name to itself, or a name is `"edges"`, `"start"` or `"end"`.

        See Also
        --------
        motif_counts : The counts of all 36 motifs of three edges.
        cycles : Cycles of edges in order of time, of any length.

        Examples
        --------
        Three people message each other, the times in minutes. Who passed a message on within
        ten minutes? The pattern is a message from *a* to *b*, then one from *b* to *c*:

        ```{python}
        import polars as pl
        import edgecase as ec

        messages = pl.DataFrame({
            "source": ["ann", "bo", "cy", "bo", "ann"],
            "target": ["bo", "cy", "ann", "ann", "cy"],
            "minute": [0, 4, 9, 15, 18],
        })
        g = ec.Graph(edges_df=messages, directed=True).set_time("minute")
        g.time.motifs([("a", "b"), ("b", "c")], delta=10, labels=True)
        ```

        Each edge's ID is its row in `messages`, from 1. A motif's name is its pattern: `M24` is
        *a → b*, *b → c*, *c → a*, the message that went around the triangle and back:

        ```{python}
        g.time.motifs("M24", delta=10, labels=True)
        ```
        """
        times = self._times()
        edges, names = _pattern(pattern)
        limit = _limit(limit)
        found = self._g._graph._time_motifs(edges, len(names), _delta_keys(times, delta), limit)
        nodes, ids, starts, ends = found
        k, m = len(names), len(edges)
        columns = [
            _node_series(self._g, str(name), nodes[i::k], labels) for i, name in enumerate(names)
        ]
        rows = [ids[r * m : (r + 1) * m] for r in range(len(starts))]
        columns.append(pl.Series("edges", rows, dtype=pl.List(pl.Int64)))
        columns.append(times.series("start", times._decode(starts)))
        columns.append(times.series("end", times._decode(ends)))
        return pl.DataFrame(columns)

    def cycles(
        self,
        delta,
        max_length: Optional[int] = None,
        limit: Optional[int] = None,
        labels: bool = False,
    ) -> pl.DataFrame:
        """
        Find the cycles of edges in order of time: from a node and back, each edge after the one
        before, the last at most `delta` after the first.

        ![Temporal cycles](../assets/graphs/cycles.light.svg){.lightbox fig-alt="Transfers between five accounts, A to E, each edge labeled with its ID and its day: A to B on day 1, B to C on 2, C to A on 4, B to D on 3, D to E on 5, E to B on 6, C to D on 7 and E to A on 12. Within a week, the money goes around two rings: A, B, C by edges 1, 2 and 3, on days 1 to 4 (accent color), and B, D, E by edges 4, 5 and 6, on days 3 to 6 (teal). The other transfers are muted. The table lists each cycle's nodes, edges, start and end." width="100%"}

        A temporal cycle (Kumar and Calders, 2018) is simple, through distinct nodes, and its
        edges are in order of time, each strictly after the one before: money sent around a ring
        of accounts and back, within a week. A cycle starts at the source of its first edge, so
        each is found once. On a directed graph, a cycle has at least two edges; on an
        undirected graph, edges can be crossed either way round, and a cycle has at least three.

        Each edge starts a search along the edges after it, which skips the nodes that can't
        get back in time. On a large graph with a long `delta`, there can be very many cycles:
        `max_length=` and `limit=` keep the search short.

        Parameters
        ----------
        delta
            The most time from a cycle's first edge to its last: a duration string such as
            `"1d"` or a timedelta for dates, datetimes and durations, or a number for numbers.
            For ordinal time, it counts stages.
        max_length
            The most edges in a cycle. Default is `None`, for no limit.
        limit
            The most cycles to find. Default is `None`, for all of them.
        labels
            If `True`, the `nodes` column holds the nodes' labels rather than their IDs.

        Returns
        -------
        pl.DataFrame
            A row per cycle, in order of the time of its first edge: its `nodes`, in order from
            the first edge's source, the IDs of its `edges` in order, its `length` (the number
            of edges), and the `start` and `end`, the times of the first and last edges.

        Raises
        ------
        ValueError
            If the graph has no time, or `max_length` is less than 2.

        See Also
        --------
        motifs : The instances of any pattern of edges.

        Examples
        --------
        Money moves between five accounts, the times in days. Did any go around a ring of
        accounts and back within a week?

        ```{python}
        import polars as pl
        import edgecase as ec

        transfers = pl.DataFrame({
            "source": ["A", "B", "C", "B", "D", "E", "C", "E"],
            "target": ["B", "C", "A", "D", "E", "B", "D", "A"],
            "day": [1, 2, 4, 3, 5, 6, 7, 12],
        })
        g = ec.Graph(edges_df=transfers, directed=True).set_time("day")
        g.time.cycles(delta=7, labels=True)
        ```

        Two rings: A, B and C in days 1 to 4, and B, D and E in days 3 to 6. Within 11 days,
        the money A sent on day 1 also comes back through B, D and E, on day 12:

        ```{python}
        g.time.cycles(delta=11, labels=True)
        ```
        """
        times = self._times()
        if max_length is not None:
            if isinstance(max_length, bool) or not isinstance(max_length, numbers.Integral):
                raise TypeError(
                    f"max_length= must be a whole number, not {type(max_length).__name__}"
                )
            if max_length < 2:
                raise ValueError("max_length= must be at least 2, since a cycle has two edges")
        limit = _limit(limit)
        found = self._g._graph._time_cycles(_delta_keys(times, delta), max_length, limit)
        lengths, nodes, ids, starts, ends = found
        cuts = [0]
        for length in lengths:
            cuts.append(cuts[-1] + length)
        node_rows = [nodes[a:b] for a, b in zip(cuts, cuts[1:])]
        if _check_labels(labels):
            names = self._g._graph.get_all_labels()
            node_rows = [[names.get(n) for n in row] for row in node_rows]
            node_type = pl.List(pl.String)
        else:
            node_type = pl.List(pl.Int64)
        return pl.DataFrame(
            [
                pl.Series("nodes", node_rows, dtype=node_type),
                pl.Series("edges", [ids[a:b] for a, b in zip(cuts, cuts[1:])], pl.List(pl.Int64)),
                pl.Series("length", lengths, dtype=pl.Int64),
                times.series("start", times._decode(starts)),
                times.series("end", times._decode(ends)),
            ]
        )

    def plot_timeline(
        self,
        nodes: Optional[Union[int, str, Sequence[Union[int, str]]]] = None,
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
    ):
        """
        Draw the graph's timeline: a row per node, and each edge at its time between its
        endpoints' rows.

        A drawing of the graph shows who is linked to whom, but not when, nor in what order, and
        order is what decides which journeys there are. The timeline (the contact sequence of the
        temporal networks literature) lays time out from left to right, with a row for each
        node, and draws each timed edge as a line at its time from its source's row to its
        target's: an arrowhead at the target on a directed graph, and a dot on an undirected
        one. A journey is then a path that only moves right, and `highlight=` draws one, from
        `path()`, as a staircase across the rows, its waits along them.

        An edge that lasts (with `end=` in `set_time()`) has a bar along both endpoints' rows
        while it lasts, and an open one runs to the right edge. With `span="transit"`, an edge
        runs from its source's row at its start to its target's at its end, as a train's line
        does in a timetable's chart. Over stages (`order=` in `set_time()`), each stage is a
        band of its own.

        Each node's row has a line through its lifetime: solid where it's declared (with
        `node_time=`) and dashed where it's inferred from the node's first edge. Hovering an
        edge or a node's label shows its times.

        Parameters
        ----------
        nodes
            The nodes to show, as a list of labels or IDs, or one node. Only the edges between
            them are drawn. Default is `None`: the nodes with an edge in the range, and those
            whose declared lifetimes overlap it.
        start, end
            The range of time to show, from `start` to `end`, both included, as values of the
            graph's time (or stage labels). An edge that lasts is drawn when it overlaps the
            range. Default is `None` for each, for the times of the edges and lifetimes shown.
        order
            The order of the rows: `"first"` (the default), by the time each node is first
            seen in the range; `"label"`, by label; or the name of a node attribute, grouping
            the nodes by its value, with a dotted line between the groups, and by first time
            within each.
        edge_color_by
            An edge attribute to color the edges by, as `plot(edge_color_by=)` does: a
            sequential scale for fractional numbers and for times (with the earliest and latest
            on the legend), and a color from `palette` for each value otherwise, with a legend
            under the axis.
        highlight
            A journey to draw over the timeline in the accent color, the other edges faded: a
            frame from `path()`, or a list of edge IDs in the order they're crossed.
        max_rows
            The most rows to draw. Default is 60. More is too many to read, so a larger graph
            raises an error that suggests `nodes=` or a shorter range.
        palette
            The palette of `edge_color_by=`'s colors, when they aren't on a scale. Default is
            `"tableau"`. See `edgecase.colors.list_palettes()`.
        width
            The width in pixels. Default is 720.
        height
            The height in pixels. Default is `None`, for 24 pixels a row, with the axis and the
            legend.
        theme
            `"light"`, `"dark"` or `"auto"`, which follows the page's color scheme. Default is
            `None`: `"auto"` on screen, and `"light"` in a saved file.
        output
            A path to save the drawing to, as `.svg` or `.html`. Default is `None`.

        Returns
        -------
        StepPlayer
            The timeline, which displays itself in a notebook or a Quarto page. Its `.svg`
            holds the SVG.

        Raises
        ------
        ValueError
            If the graph has no time, there would be more rows than `max_rows`, `end` is before
            `start`, `order` or `edge_color_by` names an attribute no node or edge has,
            `highlight` has an edge that isn't drawn, or `height` is too small for the rows.
        TypeError
            If `highlight` is neither a frame nor a list of edge IDs.

        See Also
        --------
        path : One journey between two nodes, to draw with `highlight=`.
        node_lifetimes : The nodes' lifetimes that the rows' lines show.
        TimeWindows.plot : The graph in each window of time, side by side.

        Examples
        --------
        Calls among six people over a month. The timeline shows who called whom, and when:

        ```{python}
        import datetime as dt

        import polars as pl
        import edgecase as ec

        calls = pl.DataFrame({
            "caller": ["ann", "ann", "bo", "cy", "bo", "dee", "cy", "eli", "fay"],
            "callee": ["bo", "cy", "cy", "dee", "dee", "eli", "eli", "fay", "ann"],
            "on": [dt.date(2024, 5, d) for d in (1, 3, 6, 9, 13, 18, 22, 26, 30)],
            "kind": ["voice", "text", "voice", "text", "voice", "voice", "text", "text", "voice"],
        })
        g = ec.Graph.from_events(calls, source="caller", target="callee", time="on")
        g.time.plot_timeline(edge_color_by="kind")
        ```

        News from ann can only travel forward in time. The earliest journey to fay goes through
        cy, dee and eli, waiting at each:

        ```{python}
        g.time.plot_timeline(highlight=g.time.path("ann", "fay"))
        ```

        Trains, with `span="transit"`, run from their departures to their arrivals. The
        earliest journey from U to W with 3 minutes to change takes the one that leaves V at
        minute 14:

        ```{python}
        trains = pl.DataFrame({
            "from": ["U", "V", "V", "U"],
            "to": ["V", "W", "W", "W"],
            "departs": [0, 11, 14, 5],
            "arrives": [10, 20, 22, 30],
        })
        rail = ec.Graph.from_events(
            trains, source="from", target="to", time="departs", end="arrives", span="transit"
        )
        rail.time.plot_timeline(highlight=rail.time.path("U", "W", min_wait=3))
        ```
        """
        from edgecase._timeline import plot_timeline

        return plot_timeline(
            self._g,
            self._times(),
            nodes=nodes,
            start=start,
            end=end,
            order=order,
            edge_color_by=edge_color_by,
            highlight=highlight,
            max_rows=max_rows,
            palette=palette,
            width=width,
            height=height,
            theme=theme,
            output=output,
        )

    def play(
        self,
        every,
        period=None,
        start=None,
        end=None,
        offset=None,
        cumulative: bool = False,
        nodes: str = "existing",
        layout: str = "force",
        theme: Optional[str] = None,
        width: int = 700,
        height: int = 500,
        show_labels: bool = True,
        auto_play: bool = False,
        speed: float = 1.0,
        max_frames: int = 200,
        seed: Optional[int] = None,
        output: Optional[str] = None,
    ):
        """
        Play the graph through time, a frame for each window.

        The windows are those of `windows()`, and each frame draws the graph in one: its nodes,
        and a line for each pair of nodes with edges in the window, as wide as their count, so
        that a pair that called each other ten times that week stands out from one that called
        once. The nodes keep their places from frame to frame, laid out once over every node and
        pair that any window shows, so what changes between frames is who's there and who's in
        touch. A node in a window without an edge in it (one whose declared lifetime covers the
        window, with `nodes="existing"`) is faded.

        The player is the one of `Graph.play()`: previous and next buttons, play and pause with
        a speed menu, a slider, keyboard shortcuts, and a list of the frames (`L`), each named
        by its window. Each frame's note counts its edges, pairs and the nodes new to it.
        Hovering a node shows its lifetime, and a pair its count of edges and the times of the
        first and last.

        Parameters
        ----------
        every, period, start, end, offset
            The windows, as for `windows()`: they start every `every` and last `period`.
        cumulative
            If `True`, each frame shows everything from the first window's start to its own end,
            so the graph builds up. Default is `False`.
        nodes
            Which nodes each frame shows, as for `window()`: `"existing"` (the default), those
            whose lifetimes overlap the window; `"active"`, only those with an edge in it; or
            `"all"`, every node in every frame.
        layout
            `"force"` (the default), `"circular"`, `"random"`, or the name of a node attribute
            holding `(x, y)` positions, as for `Graph.play()`.
        theme
            `"light"`, `"dark"` or `"auto"`, which follows the page's color scheme. Default is
            `None`: `"auto"` on screen, and `"light"` in a saved file.
        width, height
            The size of the drawing in pixels. Defaults are 700 and 500.
        show_labels
            Whether to show the nodes' labels. Default is `True`.
        auto_play
            Whether to start playing as soon as the player is shown. Default is `False`.
        speed
            The initial speed, a positive number: `1.0` (the default) is about 1.2 seconds a
            frame.
        max_frames
            The most windows to play. Default is 200. More raises an error that suggests longer
            windows or a shorter range.
        seed
            A seed for the `"force"` and `"random"` layouts, for the same places on every call.
            Default is `None`.
        output
            A path to save the player to: `.html` for the player, or `.svg` for its drawing
            alone. Default is `None`.

        Returns
        -------
        StepPlayer
            The player, which displays itself in a notebook or a Quarto page.

        Raises
        ------
        ValueError
            If the graph has no time, the windows are as `windows()` rejects, there would be
            more than `max_frames` of them, or `nodes`, `layout` or `theme` is unknown.

        See Also
        --------
        windows : The windows, for metrics of each.
        TimeWindows.plot : The same windows, side by side.
        play_arrival : How a journey from a node reaches the others, frame by frame.

        Examples
        --------
        Calls among six people over a month, a frame for each week:

        ```{python}
        import datetime as dt

        import polars as pl
        import edgecase as ec

        calls = pl.DataFrame({
            "caller": ["ann", "ann", "bo", "cy", "bo", "dee", "cy", "eli", "fay", "ann"],
            "callee": ["bo", "cy", "cy", "dee", "dee", "eli", "eli", "fay", "ann", "bo"],
            "on": [dt.date(2024, 5, d) for d in (1, 3, 6, 9, 13, 18, 22, 26, 30, 2)],
        })
        g = ec.Graph.from_events(calls, source="caller", target="callee", time="on")
        g.time.play(every="1w", seed=1)
        ```

        Weeks start on Mondays, so the first is the week of 29 April. ann called bo twice in it,
        so their line is the wider. With `cumulative=True`, the calls build up instead:

        ```{python}
        g.time.play(every="1w", cumulative=True, seed=1)
        ```
        """
        from edgecase._animation import play_windows

        windows = self.windows(
            every,
            period=period,
            start=start,
            end=end,
            offset=offset,
            cumulative=cumulative,
            nodes=nodes,
        )
        return play_windows(
            windows,
            max_frames=max_frames,
            layout=layout,
            theme=theme,
            width=width,
            height=height,
            show_labels=show_labels,
            auto_play=auto_play,
            speed=speed,
            seed=seed,
            output=output,
        )

    def play_arrival(
        self,
        source,
        start=None,
        deadline=None,
        strict: Optional[bool] = None,
        min_wait=None,
        max_wait=None,
        respect_nodes: bool = True,
        layout: str = "force",
        theme: Optional[str] = None,
        width: int = 700,
        height: int = 500,
        show_labels: bool = True,
        auto_play: bool = False,
        speed: float = 1.0,
        max_frames: int = 200,
        seed: Optional[int] = None,
        output: Optional[str] = None,
    ):
        """
        Play how journeys from a node reach the others, a frame for each time of arrival.

        The journeys are those of `earliest_arrival()`, and the player shows the whole graph,
        a line for each pair of nodes, with the source picked out on the first frame. Each
        frame after it is a time at which a journey first reaches some nodes: they're picked
        out, glowing on the frame they're reached, and so is the hop that reaches each, the last
        edge of its earliest journey, so the hops so far form a tree from the source. The nodes
        no journey has reached yet stay muted, and so do those that none ever reaches, which
        the last frame's note counts. Nodes reached by untimed edges alone (under
        `untimed="always"` in `set_time()`, with no `start=`) are reached from the beginning, in
        a frame of their own.

        The player is the one of `Graph.play()`. Hovering a node shows when it was reached and
        in how many hops, and a pair its count of edges and their times.

        Parameters
        ----------
        source, start, deadline, strict, min_wait, max_wait, respect_nodes
            The journeys, as for `earliest_arrival()`.
        layout, theme, width, height, show_labels, auto_play, speed, seed, output
            The player, as for `play()`.
        max_frames
            The most frames to play, the first included. Default is 200. More raises an error
            that suggests an earlier `deadline=`.

        Returns
        -------
        StepPlayer
            The player, which displays itself in a notebook or a Quarto page.

        Raises
        ------
        NodeNotFoundError
            If the source isn't in the graph.
        ValueError
            If the graph has no time, the journeys are as `earliest_arrival()` rejects, there
            would be more than `max_frames` frames, or `layout` or `theme` is unknown.

        See Also
        --------
        earliest_arrival : The same journeys, as a table.
        plot_timeline : A journey from `path()`, drawn across a timeline.
        play : The graph, a frame for each window of time.

        Examples
        --------
        Calls among six people over a month, and how news from ann could spread:

        ```{python}
        import datetime as dt

        import polars as pl
        import edgecase as ec

        calls = pl.DataFrame({
            "caller": ["ann", "ann", "bo", "cy", "bo", "dee", "cy", "eli", "fay"],
            "callee": ["bo", "cy", "cy", "dee", "dee", "eli", "eli", "fay", "ann"],
            "on": [dt.date(2024, 5, d) for d in (1, 3, 6, 9, 13, 18, 22, 26, 30)],
        })
        g = ec.Graph.from_events(calls, source="caller", target="callee", time="on")
        g.time.play_arrival("ann", seed=1)
        ```

        The news reaches fay on 26 May, after four hops. With a deadline of 20 May, it stops at
        eli:

        ```{python}
        g.time.play_arrival("ann", deadline=dt.date(2024, 5, 20), seed=1)
        ```
        """
        from edgecase._animation import play_journey

        times = self._times()
        src = self._g._resolve_node_id(source, arg="source")
        options = _journey_options(times, start, deadline, strict, min_wait, max_wait)
        ids, found_times, hops, via = self._g._graph._time_journeys(
            src, True, respect_nodes=respect_nodes, **options
        )
        return play_journey(
            self._g,
            times,
            src,
            options["start"],
            (ids, times._decode(found_times), hops, via),
            max_frames=max_frames,
            layout=layout,
            theme=theme,
            width=width,
            height=height,
            show_labels=show_labels,
            auto_play=auto_play,
            speed=speed,
            seed=seed,
            output=output,
        )


# --- Gaps between events, and splits ----------------------------------------------------------


def _event_times(times: _Times, by: Optional[str]) -> tuple[pl.DataFrame, list[str]]:
    """The events of `inter_event_times()`: the timed edges, as `edge` and their start `t` (a
    position, for stages), with the node they're events of (`id`, a row for each end of an
    edge but a loop), or their pair (`source` and `target`, the smaller ID first when
    undirected), sorted by those and time; and the names of the columns they're grouped by."""
    if by is not None and by not in ("node", "pair"):
        raise ValueError(f"by= must be 'node', 'pair' or None, not {by!r}")
    ids, sources, targets, starts = [], [], [], []
    for eid, u, v, s, _ in times.edges:
        ids.append(eid)
        sources.append(u)
        targets.append(v)
        starts.append(s)
    if times.kind == "ordinal":
        t = pl.Series("t", starts, dtype=pl.Int64)
    else:
        t = times.series("t", starts)
    frame = pl.DataFrame(
        [
            pl.Series("edge", ids, dtype=pl.Int64),
            pl.Series("source", sources, dtype=pl.Int64),
            pl.Series("target", targets, dtype=pl.Int64),
            t,
        ]
    )
    if by == "node":
        loops = pl.col("source") == pl.col("target")
        frame = pl.concat(
            [
                frame.select("edge", pl.col("source").alias("id"), "t"),
                frame.filter(~loops).select("edge", pl.col("target").alias("id"), "t"),
            ]
        )
        key = ["id"]
    elif by == "pair":
        if not times.graph.is_directed():
            u, v = pl.col("source"), pl.col("target")
            frame = frame.with_columns(
                source=pl.min_horizontal(u, v), target=pl.max_horizontal(u, v)
            )
        key = ["source", "target"]
    else:
        key = []
    return frame.sort(*key, "t", "edge"), key


def _gaps(events: pl.DataFrame, key: list[str]) -> pl.DataFrame:
    """The events with the `gap` since the one before of the same `key`, without the first of
    each (durations in microseconds)."""
    gap = pl.col("t").diff()
    if key:
        gap = gap.over(key)
    gaps = events.with_columns(gap=gap).drop_nulls("gap")
    if isinstance(gaps.schema["gap"], pl.Duration):
        gaps = gaps.with_columns(pl.col("gap").cast(pl.Duration("us")))
    return gaps


def _gap_stats(gaps: pl.DataFrame, key: list[str], corrected: bool) -> pl.DataFrame:
    """The `burstiness` and `memory` of the gaps `x` of each `key` (see `burstiness()`)."""
    x = pl.col("x")
    after = x.shift(-1).over(key) if key else x.shift(-1)
    gaps = gaps.with_columns(after=after)
    n = pl.len().cast(pl.Float64)
    mean, std = x.mean(), x.std(ddof=0)
    r = std / mean
    if corrected:
        above, below = (n + 1).sqrt(), (n - 1).sqrt()
        b = (above * r - below) / ((above - 2) * r + below)
    else:
        b = (r - 1) / (r + 1)
    # The memory is the correlation of each gap but the last with the one after it
    pair = pl.col("after").is_not_null()
    first, second = x.filter(pair), pl.col("after").filter(pair)
    spread = first.std(ddof=0) * second.std(ddof=0)
    scale = first.abs().max() * second.abs().max()
    memory = ((first - first.mean()) * (second - second.mean())).mean() / spread
    stats = [
        pl.when((n >= 2) & (mean > 0)).then(b).alias("burstiness"),
        pl.when(spread > 1e-24 * scale).then(memory).alias("memory"),
    ]
    if key:
        return gaps.group_by(key).agg(stats)
    return gaps.select(stats)


def _labels_of(graph: "Graph", column: str) -> pl.Expr:
    """The labels of the nodes whose IDs are in `column`."""
    labels = graph._graph.get_all_labels()
    return pl.col(column).replace_strict(labels, default=None, return_dtype=pl.String)


def _pair_columns(graph: "Graph", labels: bool) -> list:
    """The `source` and `target` columns, as labels with `labels`."""
    if not isinstance(labels, bool):
        raise TypeError(f"labels= must be True or False, not {type(labels).__name__}")
    if not labels:
        return ["source", "target"]
    return [_labels_of(graph, end).alias(end) for end in ("source", "target")]


def _split_quantiles(starts: list, fractions) -> tuple:
    """The `train_end` and `val_end` of `split(fractions=)`, from the edges' sorted `starts`."""
    if isinstance(fractions, (str, bytes)) or not isinstance(fractions, Sequence):
        raise TypeError(f"fractions= must be three numbers, not {type(fractions).__name__}")
    if len(fractions) != 3:
        raise ValueError(
            "fractions= must be three numbers, for training, validation and testing, not "
            f"{len(fractions)}"
        )
    for f in fractions:
        if isinstance(f, bool) or not isinstance(f, numbers.Real):
            raise TypeError(f"fractions= must be numbers, not {type(f).__name__}")
        if not math.isfinite(f) or f < 0:
            raise ValueError(f"fractions= can't have {f}")
    train, val, test = fractions
    if train == 0 or test == 0:
        raise ValueError("the fractions for training and testing must be positive")
    if abs(train + val + test - 1) > 1e-9:
        raise ValueError(f"fractions= must add up to 1, not {train + val + test:g}")
    m = len(starts)
    if not m:
        raise ValueError("the graph has no timed edges to split")
    first, second = math.floor(train * m + 0.5), math.floor((train + val) * m + 0.5)
    if first == 0 or second >= m:
        raise ValueError(
            f"with {m} timed edge{'s' if m != 1 else ''}, fractions={tuple(fractions)} would "
            "leave the training or test part empty"
        )
    return starts[first], starts[second]


def _new_nodes(graph: "Graph", times: _Times, train_end, seen: set) -> set:
    """The nodes not known by `train_end`: those with a declared start at or after it, and
    those with no declared start (and not there from the beginning) that aren't in `seen`, the
    ends of the training edges."""
    if times.config.node_time is None:
        return set(graph.get_node_ids(limit=None)) - seen
    ids, starts, _, inferred = graph._graph._node_spans()
    if times.kind != "ordinal":
        starts = times._decode(starts)
    beginning = times.config.node_start_default == "beginning"
    new, first = set(), set()
    for n, start, guess in zip(ids, starts, inferred):
        if n in first:
            continue
        first.add(n)
        if not guess:
            if start >= train_end:
                new.add(n)
        elif not beginning and n not in seen:
            new.add(n)
    return new


# --- Motifs and cycles -----------------------------------------------------------------------

# The motifs of three edges, `M11` to `M66`: each starts a→b, the row gives the second edge and
# the column the third, as in Paranjape, Benson and Leskovec (2017, figure 2)
_SECOND = ("cb", "bc", "ca", "ac", "ba", "ab")
_THIRD = ("ab", "ba", "ac", "ca", "bc", "cb")
_MOTIFS = {
    f"M{i + 1}{j + 1}": (("a", "b"), tuple(second), tuple(third))
    for i, second in enumerate(_SECOND)
    for j, third in enumerate(_THIRD)
}
_MOTIF_COLUMNS = ("edges", "start", "end")


def _delta_keys(times: _Times, delta):
    """`delta=` of the motifs and cycles, in the keys the Rust graph compares (`None` for an
    infinite number)."""
    return _wait_keys(times, times.wait(delta, "delta"), False)


def _limit(limit) -> Optional[int]:
    if limit is None:
        return None
    if isinstance(limit, bool) or not isinstance(limit, numbers.Integral):
        raise TypeError(f"limit= must be a whole number or None, not {type(limit).__name__}")
    if limit < 0:
        raise ValueError("limit= can't be negative")
    return int(limit)


def _check_labels(labels) -> bool:
    if not isinstance(labels, bool):
        raise TypeError(f"labels= must be True or False, not {type(labels).__name__}")
    return labels


def _pattern(pattern) -> tuple[list[tuple[int, int]], list]:
    """The edges of a pattern (or a motif's name) between its names, numbered in the order they
    first appear, and the names."""
    if isinstance(pattern, str):
        if pattern not in _MOTIFS:
            raise ValueError(
                f"pattern={pattern!r} isn't a motif's name ('M11' to 'M66', as in "
                "motif_counts()) or a list of edges"
            )
        pattern = _MOTIFS[pattern]
    if not isinstance(pattern, Sequence) or isinstance(pattern, bytes):
        raise TypeError(
            "pattern= must be a list of edges, such as [('a', 'b'), ('b', 'c')], or a motif's "
            f"name, not {type(pattern).__name__}"
        )
    if not pattern:
        raise ValueError("pattern= has no edges")
    names: dict = {}
    edges = []
    for edge in pattern:
        if isinstance(edge, (str, bytes)) or not isinstance(edge, Sequence) or len(edge) != 2:
            raise TypeError(
                f"each edge of pattern= must be a pair of names, such as ('a', 'b'), not {edge!r}"
            )
        u, v = edge
        if u == v:
            raise ValueError(f"the edge {tuple(edge)!r} of pattern= joins {u!r} to itself")
        for name in (u, v):
            if name not in names:
                if str(name) in _MOTIF_COLUMNS:
                    raise ValueError(
                        f"pattern= can't name a node {name!r}, which is a column of the result"
                    )
                names[name] = len(names)
        edges.append((names[u], names[v]))
    shown = [str(name) for name in names]
    if len(set(shown)) < len(shown):
        raise ValueError("pattern= has two names that look the same as text")
    return edges, list(names)


def _node_series(graph: "Graph", name: str, ids: list, labels) -> pl.Series:
    """A column of nodes, as IDs or, with `labels`, as labels."""
    if _check_labels(labels):
        names = graph._graph.get_all_labels()
        return pl.Series(name, [names.get(n) for n in ids], dtype=pl.String)
    return pl.Series(name, ids, dtype=pl.Int64)


def _window_bounds(times: _Times, every, period, start, end, offset, cumulative) -> list:
    """The `(start, end)` of each window of `windows()`, half-open (for stages, positions)."""
    kind = times.kind
    lo = times.bound(start, "start")
    hi = times.bound(end, "end")
    if lo is not None and hi is not None and hi < lo:
        raise ValueError("end= can't be before start=")
    if kind == "ordinal":
        return _stage_bounds(times, every, period, lo, hi, offset, cumulative)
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

    def check_count(first, step) -> None:
        # Each window takes about 170 bytes before any metric, so 10 million take 1.7 GB
        if hi is None and max_start is None:
            return
        limit = hi if hi is not None else max(t for t in (max_start, max_end) if t is not None)
        if limit > first and (limit - first) / step > _MAX_WINDOWS:
            raise ValueError(
                f"windows() would give about {int((limit - first) / step):,} windows, more than "
                f"{_MAX_WINDOWS:,}; give a longer every= (or a shorter range, with start= and "
                "end=)"
            )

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
        if hi is None and max_start is None:
            return []
        limit = hi if hi is not None else max(t for t in (max_start, max_end) if t is not None)
        check_count(first, _shift(first, every_s, dtype) - first)
        window_starts, i, chunk = [], 0, 64
        while True:
            taken = [ws for ws in _shifts(first, every_s, i, chunk, dtype, limit) if more(ws)]
            window_starts.extend(taken)
            if len(taken) < chunk:
                break
            i += chunk
            chunk *= 2
        if not window_starts:
            return []
        window_ends = pl.Series(window_starts, dtype=dtype).dt.offset_by(period_s)
        if window_ends.dt.year().max() > 9999:
            raise ValueError(
                "the last window would end after the year 9999, the last a date or datetime can "
                "be; give an earlier end= (if an end such as 9999-12-31 means that a span is "
                "still open, give set_time() open_end=)"
            )
        window_ends = window_ends.to_list()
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
        check_count(first, every_v)
        window_starts, i = [], 0
        while more(first + i * every_v):
            window_starts.append(first + i * every_v)
            i += 1
        window_ends = [ws + period_v for ws in window_starts]
    for ws, we in zip(window_starts, window_ends):
        bounds.append((window_starts[0] if cumulative else ws, we))
    return bounds


def _stage_bounds(times: _Times, every, period, lo, hi, offset, cumulative) -> list:
    """`_window_bounds()` over stages: windows of `every` stages, from `lo` to `hi` (positions,
    both included, by default the first stage and the last), the last window cut short at
    `hi`."""
    if offset is not None:
        raise ValueError("offset= isn't used with ordinal time; start= gives the first stage")
    every = _stage_count(every, "every")
    period = every if period is None else _stage_count(period, "period")
    first = 0 if lo is None else lo
    stop = len(times.order) if hi is None else hi + 1
    starts = range(first, stop, every)
    return [(first if cumulative else ws, min(ws + period, stop)) for ws in starts]


class TimeWindows:
    """
    A sequence of windows of time over a graph, as `Graph.time.windows()` describes them.

    Nothing is computed until it's used. `len()` gives the number of windows, iterating gives
    `(start, end, Graph)` for each (over stages, `(first_stage, last_stage, Graph)`), and the
    methods compute over all the windows: `metrics()` gives a metric of each window's graph,
    `node_metrics()` a metric of each node in each window, `turnover()` the change from each
    window to the next, and `communities()` how the communities change. `graphs()` and
    `to_multiplex()` give the windows' graphs themselves.
    """

    def __init__(
        self,
        graph: "Graph",
        times: _Times,
        bounds: list,
        nodes: Optional[str],
        cumulative: bool = False,
    ):
        if nodes is not None and nodes not in _NODES:
            raise ValueError(f"nodes= must be one of {', '.join(map(repr, _NODES))}, not {nodes!r}")
        self._g = graph
        self._times = times
        self._bounds = bounds
        self._nodes = nodes
        self._cumulative = cumulative

    def __len__(self) -> int:
        return len(self._bounds)

    def __iter__(self) -> Iterator[tuple[Any, Any, "Graph"]]:
        for ws, we in self._bounds:
            yield (*self._shown(ws, we), _view(self._times, ws, we, "left", self._nodes))

    def _shown(self, ws, we) -> tuple:
        """A window's bounds as they're shown: for stages, its first and last stages."""
        if self._times.kind == "ordinal":
            return self._times.label(ws), self._times.label(we - 1)
        return ws, we

    def _bound_names(self) -> tuple[str, str]:
        if self._times.kind == "ordinal":
            return "first_stage", "last_stage"
        return "start", "end"

    def _bound_columns(self, starts: list, ends: list) -> list[pl.Series]:
        """The first columns of a table of windows: their bounds, as they're shown."""
        names = self._bound_names()
        if self._times.kind == "ordinal":
            dtype = self._times.dtype
            return [pl.Series(n, v, dtype=dtype) for n, v in zip(names, (starts, ends))]
        return [self._times.series(n, v) for n, v in zip(names, (starts, ends))]

    def _keys(self) -> list:
        """What names each window: its start (or first stage), or on cumulative windows, which
        all start together, its end (or last stage)."""
        return [self._shown(*b)[1 if self._cumulative else 0] for b in self._bounds]

    def __repr__(self) -> str:
        n = len(self._bounds)
        if not n:
            return "<TimeWindows: no windows>"
        first, last = self._shown(*self._bounds[0])[0], self._shown(*self._bounds[-1])[1]
        return f"<TimeWindows: {n} window{'s' if n != 1 else ''}, {first} to {last}>"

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
            raises the error. An error raised in a function's own code (rather than by a method
            it calls) is likelier a mistake, so with `"null"` it also gives a warning.
            A metric that gives something other than a single value, such as the dict of
            `"pagerank"`, raises a `TypeError` either way.
        **named
            Metrics as `name=metric`, for a column of that name.

        Returns
        -------
        pl.DataFrame
            The windows' `start` and `end` (over stages, `first_stage` and `last_stage`, both
            included), then a column per metric, in the order given.

        Examples
        --------
        ```{python}
        import polars as pl
        import edgecase as ec

        edges = pl.DataFrame({
            "source": ["A", "B", "C", "A", "B"],
            "target": ["B", "C", "A", "D", "D"],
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
        if errors not in ("null", "raise"):
            raise ValueError(f"errors= must be 'null' or 'raise', not {errors!r}")
        columns: list[tuple[str, Callable]] = []
        for metric in metrics:
            if isinstance(metric, str):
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
                metric = _method(metric)
            elif not callable(metric):
                raise TypeError(
                    f"a metric must be a method name or a function, not {type(metric).__name__}"
                )
            columns.append((name, metric))
        names = [name for name, _ in columns]
        bound_names = self._bound_names()
        for name in names:
            if name in bound_names or names.count(name) > 1:
                raise ValueError(f"the column name {name!r} is used twice")
        values = {name: [] for name in names}
        foreign: dict[str, tuple[Exception, int]] = {}  # errors not raised by edgecase
        starts, ends = [], []
        for ws, we, sub in self:
            starts.append(ws)
            ends.append(we)
            for name, metric in columns:
                try:
                    value = metric(sub)
                except Exception as err:
                    if errors == "raise":
                        raise
                    if not _raised_here(err):
                        first, count = foreign.get(name, (err, 0))
                        foreign[name] = (first, count + 1)
                    value = None
                if not _scalar(value):
                    raise TypeError(
                        f"the metric {name!r} gave a {type(value).__name__}, not a single value; "
                        f"give it as a function that reduces it, as {name}=lambda sub: ..."
                    )
                values[name].append(value)
        for name, (err, count) in foreign.items():
            warnings.warn(
                f"the metric {name!r} raised {type(err).__name__}({str(err)!r}) on {count} of "
                f"{len(starts)} windows, which are null there; errors='raise' raises it",
                stacklevel=user_stacklevel(),
            )
        frame = self._bound_columns(starts, ends)
        frame += [pl.Series(name, values[name], strict=False) for name in names]
        return pl.DataFrame(frame)

    def node_metrics(
        self,
        metric: Union[str, Callable],
        nodes: Optional[Union[int, str, Sequence[Union[int, str]]]] = None,
        name: Optional[str] = None,
        errors: str = "null",
    ) -> pl.DataFrame:
        """
        A metric of each node in each window, as a table with a row per window and node.

        The metric is computed on each window's graph, so a node's value is the one it had in
        that window, among the nodes of that window: its PageRank in March, say, among the
        people who wrote in March. The table is long, with a row per window and node, which is
        the shape that plots and `pivot()` take. A node that isn't in a window has no row there
        (rather than a zero), since not being there differs from being there with no
        influence; which nodes a window has is up to `nodes=` of `Graph.time.windows()`.

        Parameters
        ----------
        metric
            The name of a `Graph` method that gives a value for each node with
            `return_dict=True` (`"pagerank"`, `"degree_centrality"`,
            `"betweenness_centrality"`, ...), or a function that takes a `Graph` and returns a
            dict of nodes (IDs or labels) to values.
        nodes
            The nodes to keep in the table (a node or a list, by ID or label), or `None` (the
            default) for every node. This shortens the table but not the computation, since
            most metrics are computed for all the nodes at once.
        name
            The name of the metric's column (by default, the method's or the function's name).
            A `lambda` needs one.
        errors
            What to do when the metric fails on a window: `"null"` (the default) gives each of
            the window's nodes a null, and `"raise"` raises the error. An error raised in a
            function's own code (rather than by a method it calls) also gives a warning.

        Returns
        -------
        pl.DataFrame
            The windows' `start` and `end` (over stages, `first_stage` and `last_stage`), the
            node's `id` and `label`, and the metric, in the order of the windows and then of the
            node IDs.

        Raises
        ------
        ValueError
            If `metric=` names something that isn't a `Graph` method with `return_dict=`, a
            `lambda` has no `name=`, or the column name is already used.
        TypeError
            If the metric gives something other than a dict of single values.

        Examples
        --------
        Five messages over twenty days, with a window for each ten:

        ```{python}
        import polars as pl
        import edgecase as ec

        edges = pl.DataFrame({
            "source": ["A", "B", "C", "A", "B"],
            "target": ["B", "C", "A", "D", "D"],
            "t": [1, 2, 3, 12, 14],
        })
        g = ec.Graph(edges_df=edges, directed=True).set_time("t")
        g.time.windows(every=10).node_metrics("degree_centrality")
        ```

        D has no row for the first window, which it wasn't in. With `pivot()`, a column per
        node:

        ```{python}
        (
            g.time.windows(every=10)
            .node_metrics("degree_centrality", nodes=["A", "D"])
            .pivot("label", index="start", values="degree_centrality")
        )
        ```
        """
        if errors not in ("null", "raise"):
            raise ValueError(f"errors= must be 'null' or 'raise', not {errors!r}")
        if isinstance(metric, str):
            compute = _per_node_method(metric)
            column = metric if name is None else name
        elif callable(metric):
            compute = metric
            column = getattr(metric, "__name__", None) if name is None else name
            if not column or column == "<lambda>":
                raise ValueError("give a lambda a column name, with name=")
        else:
            raise TypeError(
                f"metric= must be a method name or a function, not {type(metric).__name__}"
            )
        if column in (*self._bound_names(), "id", "label"):
            raise ValueError(f"the column name {column!r} is used twice")
        wanted = None
        if nodes is not None:
            nodes = [nodes] if isinstance(nodes, (int, str)) else list(nodes)
            wanted = set(self._g._resolve_node_ids(nodes))
        starts, ends, ids, labels, values = [], [], [], [], []
        foreign: list[Exception] = []
        for ws, we, sub in self:
            try:
                result = compute(sub)
            except Exception as err:
                if errors == "raise":
                    raise
                if not _raised_here(err):
                    foreign.append(err)
                result = dict.fromkeys(sub.get_node_ids(limit=None))
            if not isinstance(result, Mapping):
                raise TypeError(
                    f"the metric {column!r} gave a {type(result).__name__}, not a dict of nodes "
                    "to values"
                )
            by_id = dict(zip(sub._resolve_node_ids(result), result.values()))
            names = sub._graph.get_all_labels()
            for node_id in sorted(by_id):
                if wanted is not None and node_id not in wanted:
                    continue
                value = by_id[node_id]
                if not _scalar(value):
                    raise TypeError(
                        f"the metric {column!r} gave a {type(value).__name__} for a node, not a "
                        "single value"
                    )
                starts.append(ws)
                ends.append(we)
                ids.append(node_id)
                labels.append(names.get(node_id))
                values.append(value)
        if foreign:
            warnings.warn(
                f"the metric {column!r} raised {type(foreign[0]).__name__}"
                f"({str(foreign[0])!r}) on {len(foreign)} of {len(self)} windows, whose nodes "
                "are null there; errors='raise' raises it",
                stacklevel=user_stacklevel(),
            )
        return pl.DataFrame(
            [
                *self._bound_columns(starts, ends),
                pl.Series("id", ids, dtype=pl.Int64),
                pl.Series("label", labels, dtype=pl.String),
                pl.Series(column, values, strict=False),
            ]
        )

    def turnover(self) -> pl.DataFrame:
        """
        How much of each window's graph is new since the window before, and how much is gone.

        Each window is compared with the one before it: the nodes by ID, and the edges by their
        endpoints, so a pair with edges in both windows counts as kept however many edges it
        has in each (on an undirected graph, either way round). `jaccard` is the Jaccard
        similarity of the two windows' pairs, as in `Graph.edge_overlap()`: 1 when the same
        pairs have edges in both, and 0 when none do. The first window has nothing before it,
        so its changes are null. On cumulative windows, nothing is ever removed.

        With node lifetimes (`node_time=` in `Graph.set_time()`), the table also has
        `arrivals` and `departures`: the lifetimes that began and ended in each window. These
        differ from `nodes_added` and `nodes_removed`, which compare the windows' nodes,
        whenever a node arrives before its first edge or goes quiet before it leaves (with
        `nodes="active"`), and they count a node that leaves and comes back each time. A start
        inferred from a node's first edge isn't an arrival.

        Returns
        -------
        pl.DataFrame
            A row per window: its `start` and `end` (over stages, `first_stage` and
            `last_stage`), the numbers of `nodes` and `edges` in it, `nodes_added`,
            `nodes_removed`, `edges_added` and `edges_removed` (counted in pairs of endpoints),
            `jaccard`, and with node lifetimes, `arrivals` and `departures`.

        Examples
        --------
        ```{python}
        import polars as pl
        import edgecase as ec

        edges = pl.DataFrame({
            "source": ["A", "B", "C", "A", "B", "A"],
            "target": ["B", "C", "A", "D", "D", "B"],
            "t": [1, 2, 3, 12, 14, 15],
        })
        g = ec.Graph(edges_df=edges, directed=True).set_time("t")
        g.time.windows(every=10).turnover()
        ```

        In the second window, D is new and C is gone, and of the three pairs with messages, only
        A to B was there before.

        With lifetimes, from the days the members joined and left, a member who joins but stays
        quiet, as E does, is an arrival, though not one of the nodes added to the active nodes:

        ```{python}
        members = pl.DataFrame({
            "id": ["A", "B", "C", "D", "E"],
            "joined": [0, 0, 0, 11, 13],
            "left": [None, None, 10, None, None],
        })
        h = ec.Graph(nodes_df=members, edges_df=edges, directed=True)
        h.set_time("t", node_time="joined", node_end="left")
        (
            h.time.windows(every=10, nodes="active")
            .turnover()
            .select("start", "nodes", "nodes_added", "nodes_removed", "arrivals", "departures")
        )
        ```
        """
        times = self._times
        directed = self._g.is_directed()
        arrivals = departures = None
        if times.config.node_time is not None:
            _, spans_start, spans_end, inferred = self._g._graph._node_spans()
            if times.kind != "ordinal":
                spans_start, spans_end = times._decode(spans_start), times._decode(spans_end)
            arrived = [s for s, guess in zip(spans_start, inferred) if s is not None and not guess]
            left = [e for e in spans_end if e is not None]
            arrivals, departures = [], []
        starts, ends, node_counts, edge_counts = [], [], [], []
        changes: dict[str, list] = {
            k: [] for k in ("nodes_added", "nodes_removed", "edges_added", "edges_removed")
        }
        jaccards: list[Optional[float]] = []
        before = None
        for ws, we in self._bounds:
            sub = _view(times, ws, we, "left", self._nodes)
            shown = self._shown(ws, we)
            starts.append(shown[0])
            ends.append(shown[1])
            nodes = set(sub.get_node_ids(limit=None))
            ends_df = sub.get_edge_df().select("source", "target")
            if directed:
                pairs = set(ends_df.iter_rows())
            else:
                pairs = {(min(u, v), max(u, v)) for u, v in ends_df.iter_rows()}
            node_counts.append(len(nodes))
            edge_counts.append(ends_df.height)
            if before is None:
                for k in changes:
                    changes[k].append(None)
                jaccards.append(None)
            else:
                old_nodes, old_pairs = before
                changes["nodes_added"].append(len(nodes - old_nodes))
                changes["nodes_removed"].append(len(old_nodes - nodes))
                changes["edges_added"].append(len(pairs - old_pairs))
                changes["edges_removed"].append(len(old_pairs - pairs))
                union = len(pairs | old_pairs)
                jaccards.append(len(pairs & old_pairs) / union if union else 1.0)
            before = (nodes, pairs)
            if arrivals is not None:
                arrivals.append(sum(ws <= s < we for s in arrived))
                departures.append(sum(ws <= e < we for e in left))
        frame = [
            *self._bound_columns(starts, ends),
            pl.Series("nodes", node_counts, dtype=pl.Int64),
            pl.Series("edges", edge_counts, dtype=pl.Int64),
            *(pl.Series(k, v, dtype=pl.Int64) for k, v in changes.items()),
            pl.Series("jaccard", jaccards, dtype=pl.Float64),
        ]
        if arrivals is not None:
            frame.append(pl.Series("arrivals", arrivals, dtype=pl.Int64))
            frame.append(pl.Series("departures", departures, dtype=pl.Int64))
        return pl.DataFrame(frame)

    def communities(
        self,
        method: Union[str, Callable],
        threshold: float = 0.3,
        size_change: float = 0.1,
        **options,
    ) -> "CommunityEvolution":
        """
        The communities of each window, followed from one window to the next.

        ![Communities over time](../assets/graphs/communities.light.svg){.lightbox fig-alt="Six people, A to F, on three days. On day 1, A, B and C message each other, and so do D, E and F: two communities are born, 0 (accent color) and 1 (teal). On day 2 everyone is in touch, and the two merge into one community, which keeps the ID 0. On day 3 they're apart again, and the community splits: A, B and C keep the ID 0, and D, E and F get a new ID, 2 (violet)." width="100%"}

        A community method is run on each window's graph, and the communities of consecutive
        windows are matched by the Jaccard similarity of their nodes, as Greene, Doyle and
        Cunningham (2010) match them: two are a match when their similarity is at least
        `threshold=`. The matches say what happened to each community, as an event:

        - `"birth"`: a community with no match in the window before (every community of the
          first window is born)
        - `"death"`: a community with no match in the window after
        - `"continue"`: one matched to one, about the same size
        - `"grow"` and `"shrink"`: one matched to one, the size up or down by more than
          `size_change=`
        - `"merge"`: several matched to one
        - `"split"`: one matched to several

        A community method numbers its communities afresh on each window, so the communities are
        given IDs of their own that last from window to window: a community that continues,
        grows or shrinks keeps its ID, a merge keeps the ID of the largest community merged,
        and a split leaves it with the part most like the community before. Any other community
        gets a new ID.

        Louvain and Leiden can divide the same graph differently from one run to the next, and
        a different division looks like a change. A `seed=`, for the methods that take one,
        makes them repeatable, and longer or cumulative windows give each run more edges to
        work with.

        Parameters
        ----------
        method
            The name of a `Graph` community method (`"cmty_louvain"`, `"cmty_leiden"`,
            `"cmty_label_propagation"`, ...), which is run with `return_dict=True`, or a
            function that takes a `Graph` and returns a dict of nodes (IDs or labels) to
            communities.
        threshold
            The least Jaccard similarity of two communities' nodes for them to match, more than
            0 and at most 1. The default is `0.3`, as in Greene et al.
        size_change
            How much a community matched one to one must grow or shrink, as a share of its size
            before, to count as a `"grow"` or `"shrink"` rather than a `"continue"`. The default
            is `0.1`, a tenth.
        **options
            Arguments for the community method, such as `seed=` or `resolution=`, when it's
            given by name.

        Returns
        -------
        CommunityEvolution
            The communities' `membership` in each window and the `events` between windows.

        Raises
        ------
        ValueError
            If `method=` names something that isn't a `Graph` method with `return_dict=`, or
            `threshold=` or `size_change=` is out of range.
        TypeError
            If the method gives something other than a dict, or `**options` are given with a
            function, or aren't the method's arguments.

        Examples
        --------
        Two groups of three, who are all in touch with each other on the second day, and apart
        again on the third:

        ```{python}
        import itertools
        import polars as pl
        import edgecase as ec

        groups = [("A", "B"), ("B", "C"), ("C", "A"), ("D", "E"), ("E", "F"), ("F", "D")]
        everyone = list(itertools.combinations("ABCDEF", 2))
        edges = pl.DataFrame(
            [(s, t, 1) for s, t in groups]
            + [(s, t, 2) for s, t in everyone]
            + [(s, t, 3) for s, t in groups],
            schema=["source", "target", "t"],
            orient="row",
        )
        g = ec.Graph(edges_df=edges).set_time("t")
        evo = g.time.windows(every=1).communities("cmty_louvain")
        evo
        ```

        The events, window by window:

        ```{python}
        evo.events
        ```

        And which community each person was in, as a column per window:

        ```{python}
        evo.membership.pivot("start", index="label", values="community")
        ```
        """
        if isinstance(method, str):
            compute = _per_node_method(method, options)
        elif callable(method):
            if options:
                raise TypeError(
                    f"{', '.join(f'{k}=' for k in options)} can't be given with a function; "
                    "call the method with them in the function"
                )
            compute = method
        else:
            raise TypeError(
                f"method= must be a method name or a function, not {type(method).__name__}"
            )
        for arg, value in (("threshold", threshold), ("size_change", size_change)):
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise TypeError(f"{arg}= must be a number, not {type(value).__name__}")
        if not 0 < threshold <= 1:
            raise ValueError(f"threshold= must be more than 0 and at most 1, not {threshold!r}")
        if not (math.isfinite(size_change) and size_change >= 0):
            raise ValueError(f"size_change= must be 0 or more, not {size_change!r}")
        return _evolve(self, compute, threshold, size_change)

    def graphs(self) -> dict:
        """
        The windows' graphs, as a dict.

        Each window is named by its start (over stages, its first stage), or on cumulative
        windows, which all start together, by its end (over stages, its last stage). The
        graphs are views, as from `Graph.time.window()`, with the nodes that `nodes=` of
        `Graph.time.windows()` picks.

        Returns
        -------
        dict
            The windows' names to their graphs, in the order of the windows.

        Examples
        --------
        ```{python}
        import polars as pl
        import edgecase as ec

        edges = pl.DataFrame(
            {"source": ["A", "B", "C"], "target": ["B", "C", "D"], "t": [1, 2, 13]}
        )
        g = ec.Graph(edges_df=edges).set_time("t")
        {start: view.count_edges() for start, view in g.time.windows(every=10).graphs().items()}
        ```
        """
        return {key: view for key, (*_, view) in zip(self._keys(), self)}

    def to_multiplex(self) -> "MultiplexGraph":
        """
        The windows as the layers of a multiplex graph.

        Each window is a layer, with every node of the graph (as with `nodes="all"`, whatever
        `nodes=` of `Graph.time.windows()` says, since a multiplex graph's layers have the same
        nodes), named by the window's start as text (over stages, its first stage), or on
        cumulative windows, by its end. Multiplex methods then treat time as layers:
        `MultiplexGraph.multiplex_pagerank()` ranks the nodes over all the windows, and
        `MultiplexGraph.multiplex_community_detection()` finds communities that hold across
        them.

        Returns
        -------
        MultiplexGraph
            A layer for each window.

        Raises
        ------
        ValueError
            If there are no windows.

        Examples
        --------
        ```{python}
        import polars as pl
        import edgecase as ec

        edges = pl.DataFrame({
            "source": ["A", "B", "C", "A", "B"],
            "target": ["B", "C", "A", "D", "D"],
            "t": [1, 2, 3, 12, 14],
        })
        g = ec.Graph(edges_df=edges).set_time("t")
        layers = g.time.windows(every=10).to_multiplex()
        layers.layer_names
        ```

        PageRank over both windows, where A and B, with edges in both, rank above C and D,
        with edges in one each:

        ```{python}
        layers.multiplex_pagerank(return_dict=True)
        ```
        """
        from edgecase.multiplex import MultiplexGraph

        if not self._bounds:
            raise ValueError("there are no windows to make layers of")
        layers = {
            str(key): _view(self._times, ws, we, "left", "all")
            for key, (ws, we) in zip(self._keys(), self._bounds)
        }
        return MultiplexGraph(layers)

    def plot(
        self,
        ncol: int = 4,
        layout: str = "force",
        seed: Optional[int] = 1,
        labels: Optional[bool] = None,
        max_panels: int = 36,
        width: int = 720,
        theme: Optional[str] = None,
        output: Optional[str] = None,
    ):
        """
        Draw the graph in each window, side by side, its nodes in the same places in each.

        Small multiples show how a graph changes: a panel for each window, in order, with the
        window's graph. The nodes are laid out once, over the whole graph, so a node is in the
        same place in every panel, and what changes from one panel to the next is which edges
        are there. The nodes of a window (as `nodes=` of `Graph.time.windows()` picks them) are
        drawn in color, and the others faded. A pair of nodes with edges in a window has one
        line there, thicker for more edges, and its count on hover.

        Parameters
        ----------
        ncol
            The most panels in a row. Default is 4.
        layout
            How the nodes are laid out: `"force"` (the default) or `"circular"`.
        seed
            The seed of the force layout, so that the same graph is drawn the same way. Default
            is 1; `None` gives a different layout each time.
        labels
            Whether to label the nodes. Default is `None`: when there are at most 12 nodes.
        max_panels
            The most windows to draw. Default is 36. More is too many to compare, so more
            windows raise an error that suggests a longer `every=`.
        width
            The width in pixels, which the panels share. The height follows from the number of
            rows. Default is 720.
        theme
            `"light"`, `"dark"` or `"auto"`, which follows the page's color scheme. Default is
            `None`: `"auto"` on screen, and `"light"` in a saved file.
        output
            A path to save the drawing to, as `.svg` or `.html`. Default is `None`.

        Returns
        -------
        StepPlayer
            The panels, which display themselves in a notebook or a Quarto page. Its `.svg`
            holds the SVG.

        Raises
        ------
        ValueError
            If there are more windows than `max_panels`, or `layout` is unknown.

        See Also
        --------
        turnover : How much of each window's graph is new, and how much is gone.
        Graph.time.plot_timeline : Every edge at its time, a row per node.

        Examples
        --------
        Calls among six people over a month, a panel for each week:

        ```{python}
        import datetime as dt

        import polars as pl
        import edgecase as ec

        calls = pl.DataFrame({
            "caller": ["ann", "ann", "ann", "ann", "bo", "cy", "bo", "dee", "cy", "eli", "fay"],
            "callee": ["bo", "bo", "cy", "bo", "cy", "dee", "dee", "eli", "eli", "fay", "ann"],
            "on": [dt.date(2024, 5, d) for d in (1, 2, 3, 4, 6, 9, 13, 18, 22, 26, 30)],
        })
        g = ec.Graph.from_events(calls, source="caller", target="callee", time="on")
        g.time.windows(every="1w").plot()
        ```

        The first week's calls are around ann, and later ones move on along the chain to fay,
        who closes the loop by calling ann. With `cumulative=True`, each window holds all the
        calls up to its end, so the graph grows from panel to panel:

        ```{python}
        g.time.windows(every="1w", cumulative=True).plot(ncol=5)
        ```
        """
        from edgecase._windows_plot import plot_windows

        return plot_windows(
            self,
            ncol=ncol,
            layout=layout,
            seed=seed,
            labels=labels,
            max_panels=max_panels,
            width=width,
            theme=theme,
            output=output,
        )


def _scalar(value: Any) -> bool:
    """Whether a metric's value is a single value, for a column of `metrics()`."""
    single = (numbers.Number, str, bytes, dt.date, dt.time, dt.timedelta)
    if value is None or isinstance(value, single):
        return True
    return getattr(value, "ndim", None) == 0  # a NumPy scalar


def _raised_here(err: Exception) -> bool:
    """Whether an error was raised in edgecase (by a method failing on a window's graph), rather
    than in the caller's own code."""
    tb = err.__traceback__
    while tb.tb_next is not None:
        tb = tb.tb_next
    return os.path.dirname(os.path.abspath(tb.tb_frame.f_code.co_filename)) == _PACKAGE


_PACKAGE = os.path.dirname(os.path.abspath(__file__))


def _method(name: str) -> Callable:
    """A metric given as the name of a `Graph` method, which must take no arguments."""
    from edgecase.graph import Graph

    method = getattr(Graph, name, None)
    if name.startswith("_") or not callable(method):
        raise ValueError(f"{name!r} isn't a Graph method")
    needed = [
        p.name
        for p in list(inspect.signature(method).parameters.values())[1:]
        if p.default is p.empty and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]
    if needed:
        raise ValueError(
            f"{name}() needs {', '.join(f'{n}=' for n in needed)}; give it as a function, "
            f"as {name}=lambda sub: sub.{name}(...)"
        )

    def call(sub):
        return getattr(sub, name)()

    return call


def _per_node_method(name: str, options: Optional[dict] = None) -> Callable:
    """A `Graph` method, given by name, that gives a value for each node with
    `return_dict=True`, as a function of a window's graph."""
    from edgecase.graph import Graph

    method = getattr(Graph, name, None)
    if name.startswith("_") or not callable(method):
        raise ValueError(f"{name!r} isn't a Graph method")
    params = list(inspect.signature(method).parameters.values())[1:]
    if not any(p.name == "return_dict" for p in params):
        raise ValueError(f"{name}() gives no value for each node (it has no return_dict=)")
    options = dict(options or {})
    if "return_dict" in options:
        raise TypeError("return_dict= is always True here")
    named = {p.name for p in params if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)}
    if not any(p.kind == p.VAR_KEYWORD for p in params):
        unknown = [k for k in options if k not in named]
        if unknown:
            raise TypeError(f"{name}() has no {', '.join(f'{k}=' for k in unknown)}")
    needed = [
        p.name
        for p in params
        if p.default is p.empty
        and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
        and p.name not in options
    ]
    if needed:
        raise ValueError(
            f"{name}() needs {', '.join(f'{n}=' for n in needed)}; give it as a function, "
            f"as lambda sub: sub.{name}(..., return_dict=True)"
        )

    def call(sub):
        return getattr(sub, name)(**options, return_dict=True)

    call.__name__ = name
    return call


def _evolve(windows: TimeWindows, compute: Callable, threshold: float, size_change: float):
    """Run a community method on each window and follow its communities from window to window,
    for `TimeWindows.communities()`."""
    m_starts, m_ends, m_ids, m_labels, m_communities = [], [], [], [], []
    events: list[tuple] = []
    before: list[tuple[int, frozenset]] = []  # the last window's communities, with their IDs
    next_id = 0
    for ws, we, sub in windows:
        result = compute(sub)
        if not isinstance(result, Mapping):
            raise TypeError(
                f"the community method gave a {type(result).__name__}, not a dict of nodes to "
                "communities"
            )
        groups: dict[Any, list[int]] = defaultdict(list)
        for node_id, group in zip(sub._resolve_node_ids(result), result.values()):
            if group is not None:
                groups[group].append(node_id)
        now = sorted((frozenset(nodes) for nodes in groups.values()), key=min)
        # The pairs of the last window's and this window's communities that match
        where = {node: i for i, (_, nodes) in enumerate(before) for node in nodes}
        pairs = []
        for j, nodes in enumerate(now):
            shared = Counter(where[node] for node in nodes if node in where)
            for i, inter in shared.items():
                jaccard = inter / (len(before[i][1]) + len(nodes) - inter)
                if jaccard >= threshold:
                    pairs.append((i, j, jaccard))
        preds, succs = defaultdict(list), defaultdict(list)
        for i, j, _ in pairs:
            preds[j].append(i)
            succs[i].append(j)
        # A community takes the ID of its largest match, and a community's ID goes to its
        # closest match; any other community gets a new ID
        ids: dict[int, int] = {}
        taken = set()
        ranked = sorted(pairs, key=lambda p: (-len(before[p[0]][1]), -p[2], p[0], p[1]))
        for i, j, _ in ranked:
            if j not in ids and i not in taken:
                ids[j] = before[i][0]
                taken.add(i)
        for j in range(len(now)):
            if j not in ids:
                ids[j] = next_id
                next_id += 1
        found = []
        for i, j, jaccard in pairs:
            if len(preds[j]) > 1:
                event = "merge"
            elif len(succs[i]) > 1:
                event = "split"
            else:
                change = (len(now[j]) - len(before[i][1])) / len(before[i][1])
                if change > size_change:
                    event = "grow"
                elif change < -size_change:
                    event = "shrink"
                else:
                    event = "continue"
            found.append((event, before[i][0], ids[j], jaccard))
        found += [("birth", None, ids[j], None) for j in range(len(now)) if j not in preds]
        found += [("death", c, None, None) for i, (c, _) in enumerate(before) if i not in succs]
        found.sort(key=lambda e: (e[2] is None, e[2] or 0, e[1] is None, e[1] or 0))
        events += [(ws, we, *e) for e in found]
        names = sub._graph.get_all_labels()
        for node_id, community in sorted((n, ids[j]) for j, nodes in enumerate(now) for n in nodes):
            m_starts.append(ws)
            m_ends.append(we)
            m_ids.append(node_id)
            m_labels.append(names.get(node_id))
            m_communities.append(community)
        before = [(ids[j], nodes) for j, nodes in enumerate(now)]
    membership = pl.DataFrame(
        [
            *windows._bound_columns(m_starts, m_ends),
            pl.Series("id", m_ids, dtype=pl.Int64),
            pl.Series("label", m_labels, dtype=pl.String),
            pl.Series("community", m_communities, dtype=pl.Int64),
        ]
    )
    columns = list(zip(*events)) if events else [[]] * 6
    event_frame = pl.DataFrame(
        [
            *windows._bound_columns(list(columns[0]), list(columns[1])),
            pl.Series("event", columns[2], dtype=pl.String),
            pl.Series("before", columns[3], dtype=pl.Int64),
            pl.Series("after", columns[4], dtype=pl.Int64),
            pl.Series("jaccard", columns[5], dtype=pl.Float64),
        ]
    )
    return CommunityEvolution(membership, event_frame, len(windows))


# How the summary of a `CommunityEvolution` counts the events that aren't nouns
_EVENT_COUNTS = {"continue": "continued", "grow": "grew", "shrink": "shrank"}


class CommunityEvolution:
    """
    The communities of a sequence of windows, followed from one window to the next, as
    `TimeWindows.communities()` finds them.

    Printing it gives a summary: the numbers of windows and communities, and of each kind of
    event.

    Attributes
    ----------
    membership
        Which community each node is in, in each window: a row per window and node, with the
        window's `start` and `end` (over stages, `first_stage` and `last_stage`), the node's `id`
        and `label`, and its `community`, an ID that lasts from window to window.
    events
        What happened to the communities in each window: a row per event, with the window's
        bounds, the `event` (`"birth"`, `"death"`, `"continue"`, `"grow"`, `"shrink"`,
        `"merge"` or `"split"`), the community it happened to `before` (null for a birth) and
        the community it became `after` (null for a death), and the `jaccard` similarity of the
        two communities' nodes. A merge or a split has a row for each pair of communities that
        match.

    Examples
    --------
    A group of three, joined by D on the second day, and without A on the third:

    ```{python}
    import polars as pl
    import edgecase as ec

    edges = pl.DataFrame({
        "source": ["A", "B", "C", "A", "B", "C", "A", "B", "B", "C", "D"],
        "target": ["B", "C", "A", "B", "C", "A", "D", "D", "C", "D", "B"],
        "t": [1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3],
    })
    g = ec.Graph(edges_df=edges).set_time("t")
    evo = g.time.windows(every=1).communities("cmty_louvain")
    evo
    ```

    The group is one community throughout, which grows by a third and then shrinks by a
    quarter:

    ```{python}
    evo.events
    ```

    ```{python}
    evo.membership
    ```
    """

    def __init__(self, membership: pl.DataFrame, events: pl.DataFrame, windows: int):
        self.membership = membership
        self.events = events
        self._windows = windows

    def __repr__(self) -> str:
        n = self._windows
        communities = self.membership["community"].n_unique()
        head = (
            f"communities over {n} window{'s' if n != 1 else ''}: "
            f"{communities} communit{'ies' if communities != 1 else 'y'}"
        )
        counts = dict(self.events["event"].value_counts().iter_rows())
        parts = []
        for event in ("birth", "continue", "grow", "shrink", "merge", "split", "death"):
            k = counts.get(event, 0)
            if k:
                shown = _EVENT_COUNTS.get(event) or (event if k == 1 else f"{event}s")
                parts.append(f"{k} {shown}")
        return f"{head}; {', '.join(parts)}" if parts else head


class TemporalSplit:
    """
    The edges of a graph split in order of time into a training part, a validation part and a
    test part, as `Graph.time.split()` splits them.

    Printing it gives a summary: the boundaries, the numbers of edges in each part, and the
    number of new nodes. Unpacking it gives the three parts: `train, val, test = g.time.split(...)`.

    Attributes
    ----------
    train
        The training part: a graph with every node and the edges that start before
        `train_end`.
    val
        The validation part: a graph with every node and the edges that start from `train_end`
        and before `val_end`.
    test
        The test part: a graph with every node and the edges that start from `val_end` on.
    train_end
        The time at which the training part ends and the validation part starts.
    val_end
        The time at which the validation part ends and the test part starts (`train_end`, if
        there's no validation part).
    new_nodes
        The IDs of the nodes with edges in the validation or test parts that aren't known by
        the end of training, in increasing order. They're listed whatever `split(new_nodes=)`
        did with their edges.

    Examples
    --------
    ```{python}
    import polars as pl
    import edgecase as ec

    edges = pl.DataFrame({
        "source": ["A", "B", "C", "A", "D"],
        "target": ["B", "C", "A", "C", "A"],
        "t": [1, 2, 3, 4, 5],
    })
    g = ec.Graph(edges_df=edges).set_time("t")
    parts = g.time.split(train_end=3, val_end=5)
    parts
    ```

    ```{python}
    [part.count_edges() for part in parts], g.get_label_from_id(parts.new_nodes[0])
    ```
    """

    def __init__(
        self,
        train: "Graph",
        val: "Graph",
        test: "Graph",
        train_end: Any,
        val_end: Any,
        new_nodes: list[int],
        handled: Optional[str] = None,
        dropped: int = 0,
    ):
        self.train = train
        self.val = val
        self.test = test
        self.train_end = train_end
        self.val_end = val_end
        self.new_nodes = new_nodes
        self._handled = handled
        self._dropped = dropped

    def __iter__(self) -> Iterator["Graph"]:
        return iter((self.train, self.val, self.test))

    def __repr__(self) -> str:
        counts = [part.count_edges() for part in self]
        train = f"{counts[0]} training edge{'s' if counts[0] != 1 else ''}"
        if self.val_end == self.train_end and not counts[1]:
            head = f"split at {_shown(self.train_end)}: {train}, {counts[2]} test"
        else:
            head = (
                f"split at {_shown(self.train_end)} and {_shown(self.val_end)}: {train}, "
                f"{counts[1]} validation, {counts[2]} test"
            )
        n = len(self.new_nodes)
        new = f"{n} new node{'s' if n != 1 else ''}"
        k = self._dropped
        if self._handled == "drop" and k:
            new += f" (their {k} later edge{'s' if k != 1 else ''} dropped)"
        elif self._handled == "only" and k:
            new += f" ({k} later edge{'s' if k != 1 else ''} between known nodes dropped)"
        return f"{head}; {new}"


check_arguments(TimeAccessor)
check_arguments(TimeWindows)
