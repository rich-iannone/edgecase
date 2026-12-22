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
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

import polars as pl

from edgecase._arguments import check_arguments, user_stacklevel

if TYPE_CHECKING:
    from edgecase.graph import Graph

NO_TIME = "no time is set; call set_time() first"

_SPANS = ("presence", "transit")
_CLOSED = ("left", "right", "both", "none")
_NODES = ("existing", "active", "all")
_OBJECTIVES = ("earliest", "latest", "fastest", "fewest_hops")
_DERIVES = ("source", "target", "later")
_VIOLATIONS = ("allow", "raise")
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
    warn_open: bool = True,
) -> "Graph":
    """Check and record a graph's time configuration (`Graph.set_time()`). `warn_open=False`
    is for a caller that has already checked that the ends' column exists, where spans that
    are all open aren't a sign of a misspelled `end=`."""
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
        if any(value is not None for value in given):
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
    if order is not None:
        order = _stages(order)
    end_length = _end_length(end_inclusive)
    if (end_inclusive is not None or open_end is not None) and end is None and node_end is None:
        setting = "end_inclusive=" if end_inclusive is not None else "open_end="
        raise ValueError(f"{setting} needs end= or node_end=, the attributes that hold the ends")
    untimed, n_with_end, n_declared, n_violations, notes = graph._graph._set_time(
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
    )
    if end is not None and n_with_end == 0 and warn_open:
        warnings.warn(
            f"no edge has the attribute {end!r}, so every span is open",
            stacklevel=user_stacklevel(),
        )
    if untimed:
        n = len(untimed)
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
            "view and journey (g.time.untimed() lists them)",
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


def _between_filter(schema, time: str, end: Optional[str], lo, hi, end_inclusive, open_end):
    """
    A filter that keeps at least the events of a window `[lo, hi]` (either `None` for no
    bound) and drops most of the others, so that a large file isn't read whole, or `None` when
    the time column's type doesn't allow one. The exact window is applied afterwards.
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
    graph_name: Optional[str] = None,
) -> "Graph":
    """Build a graph with time from a table, or files, of events (`Graph.from_events()`)."""
    from edgecase.graph import _check_precision, _edge_columns, _type_record
    from edgecase.steps import KIND_BUILD_NODES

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
        condition = _between_filter(schema, time, end, *window, end_inclusive, open_end)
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
        table, names = _edge_columns(rows, source, target, weight, rel)
        sources, targets, new = graph._endpoint_ids(table[source], table[target], True)
        sources, targets = graph._create_endpoints(sources, targets, new)
        graph._add_edge_frame(table, names, sources, targets, {})
        graph._take_types(mark, False, _type_record(table, names))
        set_time(
            graph,
            time,
            end=end,
            span=span,
            violations=violations,
            order=order,
            end_inclusive=end_inclusive,
            open_end=open_end,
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
    ):
        if value != default:
            args.append(f"{name}={value!r}")
    graph._record_additions(
        "from_events", f"Graph.from_events({', '.join(args)})", mark, KIND_BUILD_NODES
    )
    return graph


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


class TimeAccessor:
    """
    A graph seen through time: the methods of `Graph.time`.

    `g.time` is a thin object that refers to the graph `g` and holds nothing else. Its methods
    read the times that `Graph.set_time()` configured: views of the graph in a window of time
    (`window()`, `until()` and `at()`), sequences of windows with a metric for each
    (`windows()`), journeys that respect time (`earliest_arrival()`, `latest_departure()` and
    `path()`), and the edges without a time or outside their ends' lifetimes (`untimed()` and
    `violations()`).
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
        if self._g._graph._time_config() is None:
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
        if config.node_time is not None:
            n = len(self._g._graph._time_violations())
            counts += f", {n} violation{'s' if n != 1 else ''}"
        lines.append(counts)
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
            With `max_wait=` over presence spans, which journeys don't support yet.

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
            departure is null when there's no latest one (a presence span that's still open,
            with no deadline, though over stages it's the last stage). A presence span `[s, e)`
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
            With `max_wait=` over presence spans, which journeys don't support yet.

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
            With `max_wait=`, or `objective="fastest"`, over presence spans, which journeys don't
            support yet.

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
    `(start, end, Graph)` for each (over stages, `(first_stage, last_stage, Graph)`), and
    `metrics()` gives a table of metrics, a row per window.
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
            yield (*self._shown(ws, we), _view(self._times, ws, we, "left", self._nodes))

    def _shown(self, ws, we) -> tuple:
        """A window's bounds as they're shown: for stages, its first and last stages."""
        if self._times.kind == "ordinal":
            return self._times.label(ws), self._times.label(we - 1)
        return ws, we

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
        ordinal = self._times.kind == "ordinal"
        bound_names = ("first_stage", "last_stage") if ordinal else ("start", "end")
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
                values[name].append(value)
        for name, (err, count) in foreign.items():
            warnings.warn(
                f"the metric {name!r} raised {type(err).__name__}({str(err)!r}) on {count} of "
                f"{len(starts)} windows, which are null there; errors='raise' raises it",
                stacklevel=user_stacklevel(),
            )
        if ordinal:
            dtype = self._times.dtype
            frame = [pl.Series(n, v, dtype=dtype) for n, v in zip(bound_names, (starts, ends))]
        else:
            frame = [self._times.series("start", starts), self._times.series("end", ends)]
        frame += [pl.Series(name, values[name], strict=False) for name in names]
        return pl.DataFrame(frame)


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


check_arguments(TimeAccessor)
check_arguments(TimeWindows)
