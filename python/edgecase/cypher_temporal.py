"""Cypher's temporal values: reading them from ISO 8601 text and from maps, their properties,
`duration.between()` and its kind, their arithmetic with durations, and their text.

Cypher has six temporal types, and the query evaluator holds each as a Python value:

- **Date:** a `datetime.date`.
- **LocalDateTime and DateTime:** a `datetime.datetime`, naive for a local date-time, and with a
  `tzinfo` for a date-time in a time zone (a fixed offset, or a named zone as a `ZoneInfo`).
- **LocalTime and Time:** a `datetime.time`, naive, or with a fixed offset.
- **Duration:** a `Duration`, whose months, days and seconds are kept apart, as a month and a day
  have no fixed length. A `datetime.timedelta` (an attribute, or a parameter) is a duration too,
  read as `Duration.from_timedelta()` reads it.

These are the values that date and time attributes already hold, so a query reads them as they
are. Date-times and times keep what Python keeps, microseconds, and drop the rest of a fraction of
a second given in nanoseconds; durations keep nanoseconds. A date-time or time without a zone,
where Cypher needs one, is in UTC, Cypher's default time zone.

The functions here raise `TemporalError` for a value they can't take, with a message that
follows the name of the Cypher function. This module imports nothing from the rest of EdgeCase.
"""

from __future__ import annotations

import calendar
import datetime as dt
import math
import numbers
import re
import zoneinfo
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Optional

_UTC = dt.timezone.utc
_EPOCH = dt.datetime(1970, 1, 1, tzinfo=_UTC)
_NANOS = 10**9
_DAY = 86400
# the average length of a month in days (365.2425 / 12), for a fraction of a month
_MONTH_DAYS = Fraction(36524250, 1200000)


class TemporalError(ValueError):
    """A value a temporal function can't take. The message follows the function's name, as in
    "can't read '07/21/2015', ..."."""


def _tdiv(a: int, b: int) -> int:
    """`a / b` rounded toward zero, as Java divides (Cypher's durations follow Java's)."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b > 0) else -q


def _tmod(a: int, b: int) -> int:
    """The remainder of `_tdiv()`, with the sign of `a`."""
    return a - b * _tdiv(a, b)


# =============================================================================
# Durations
# =============================================================================


@dataclass(frozen=True)
class Duration:
    """A Cypher duration: a number of months, of days, and of seconds and nanoseconds.

    The three are kept apart, as Cypher keeps them: a month has no fixed number of days, and a
    day across a change of the clocks doesn't have 24 hours, so `P1M`, `P30D` and `PT720H` are
    different durations. Seconds and nanoseconds have the same sign, and there are fewer than a
    billion nanoseconds. Two durations are equal when all four parts are.
    """

    months: int = 0
    days: int = 0
    seconds: int = 0
    nanoseconds: int = 0

    @classmethod
    def of(cls, months: int, days: int, nanos: int) -> "Duration":
        """A duration from months, days and a number of nanoseconds, which can be any size."""
        seconds = _tdiv(nanos, _NANOS)
        return cls(months, days, seconds, nanos - seconds * _NANOS)

    @classmethod
    def from_timedelta(cls, delta: dt.timedelta) -> "Duration":
        """A `timedelta` as a duration of its days, seconds and microseconds, all with the sign
        of the `timedelta` (which Python keeps as negative days and positive seconds)."""
        sign = -1 if delta < dt.timedelta(0) else 1
        delta = abs(delta)
        return cls(0, sign * delta.days, sign * delta.seconds, sign * delta.microseconds * 1000)

    @property
    def total_nanos(self) -> int:
        """The seconds and nanoseconds together, in nanoseconds."""
        return self.seconds * _NANOS + self.nanoseconds

    def to_timedelta(self) -> dt.timedelta:
        """The duration as a `timedelta`, which has no months (so it needs `months == 0`), and
        microseconds, the nanoseconds rounded toward zero."""
        if self.months:
            raise TemporalError(f"the duration {self} has months, which a timedelta can't hold")
        return dt.timedelta(days=self.days, seconds=self.seconds,
                            microseconds=_tdiv(self.nanoseconds, 1000))

    def to_dict(self) -> dict:
        return {"months": self.months, "days": self.days, "seconds": self.seconds,
                "nanoseconds": self.nanoseconds}

    def __str__(self) -> str:
        """The ISO 8601 text, as Cypher's `toString()` writes it: `P1Y2M10DT2H30M15.5S`, with
        each part signed, and `PT0S` for no time at all."""
        years, months = _tdiv(self.months, 12), _tmod(self.months, 12)
        rest = self.total_nanos
        hours = _tdiv(rest, 3600 * _NANOS)
        rest -= hours * 3600 * _NANOS
        minutes = _tdiv(rest, 60 * _NANOS)
        rest -= minutes * 60 * _NANOS
        date = "".join(f"{v}{unit}" for v, unit in ((years, "Y"), (months, "M"),
                                                     (self.days, "D")) if v)
        time = "".join(f"{v}{unit}" for v, unit in ((hours, "H"), (minutes, "M")) if v)
        if rest or not (date or time):
            seconds = _tdiv(rest, _NANOS)
            fraction = abs(rest - seconds * _NANOS)
            sign = "-" if rest < 0 and seconds == 0 else ""
            time += f"{sign}{seconds}" + (f".{fraction:09d}".rstrip("0") if fraction else "") + "S"
        return "P" + date + ("T" + time if time else "")


def as_duration(value: Any) -> Duration:
    """A `Duration` or `timedelta` as a `Duration`."""
    return value if isinstance(value, Duration) else Duration.from_timedelta(value)


# the units of a duration's map and text: name -> (months, days, seconds) in one of it
_DURATION_UNITS = {
    "years": (12, 0, 0), "quarters": (3, 0, 0), "months": (1, 0, 0), "weeks": (0, 7, 0),
    "days": (0, 1, 0), "hours": (0, 0, 3600), "minutes": (0, 0, 60), "seconds": (0, 0, 1),
    "milliseconds": (0, 0, Fraction(1, 1000)), "microseconds": (0, 0, Fraction(1, 10**6)),
    "nanoseconds": (0, 0, Fraction(1, 10**9)),
}


def _duration_of(amounts: dict[str, Fraction]) -> Duration:
    """The duration of an amount of each unit. A fraction of a month carries into days (an
    average month, 30.436875 days) and a fraction of a day into seconds, as in Cypher."""
    months = sum((amount * _DURATION_UNITS[unit][0] for unit, amount in amounts.items()),
                 Fraction(0))
    days = sum((amount * _DURATION_UNITS[unit][1] for unit, amount in amounts.items()),
               Fraction(0))
    seconds = sum((amount * _DURATION_UNITS[unit][2] for unit, amount in amounts.items()),
                  Fraction(0))
    whole_months = math.trunc(months)
    days += (months - whole_months) * _MONTH_DAYS
    whole_days = math.trunc(days)
    seconds += (days - whole_days) * _DAY
    return Duration.of(whole_months, whole_days, math.trunc(seconds * _NANOS))


_DURATION_TEXT = re.compile(
    r"""(?P<sign>[-+])?P
        (?:(?P<years>[-+]?\d+(?:[.,]\d+)?)Y)?
        (?:(?P<months>[-+]?\d+(?:[.,]\d+)?)M)?
        (?:(?P<weeks>[-+]?\d+(?:[.,]\d+)?)W)?
        (?:(?P<days>[-+]?\d+(?:[.,]\d+)?)D)?
        (?:T
          (?:(?P<hours>[-+]?\d+(?:[.,]\d+)?)H)?
          (?:(?P<minutes>[-+]?\d+(?:[.,]\d+)?)M)?
          (?:(?P<seconds>[-+]?\d+(?:[.,]\d+)?)S)?
        )?""",
    re.VERBOSE | re.IGNORECASE,
)


def _parse_duration(text: str) -> Duration:
    m = _DURATION_TEXT.fullmatch(text)
    found = {} if m is None else {
        unit: Fraction(value.replace(",", "."))
        for unit, value in m.groupdict().items() if unit != "sign" and value is not None}
    if not found or text.upper().endswith("T"):
        raise _unreadable(text, "duration")
    if m.group("sign") == "-":
        found = {unit: -amount for unit, amount in found.items()}
    return _duration_of(found)


def _duration_from_map(fields: dict) -> Duration:
    amounts = {}
    for key, value in fields.items():
        unit = _DURATION_KEYS.get(str(key).lower())
        if unit is None:
            raise _bad_key(key, "duration", list(_DURATION_UNITS))
        if not isinstance(value, numbers.Real) or isinstance(value, bool) or not math.isfinite(
                value):
            raise TemporalError(f"needs {key} to be a number, not {value!r}")
        amounts[unit] = _fraction(value)
    return _duration_of(amounts)


def _fraction(value: numbers.Real) -> Fraction:
    """A number exactly, a float as the decimal it's written as (so 0.3 is 3/10)."""
    return Fraction(repr(value)) if isinstance(value, float) else Fraction(value)


_DURATION_KEYS = {unit.lower(): unit for unit in _DURATION_UNITS}


# =============================================================================
# Kinds, zones and text
# =============================================================================


def kind(value: Any) -> Optional[str]:
    """The Cypher type of a temporal value: `"date"`, `"localdatetime"`, `"datetime"`,
    `"localtime"`, `"time"` or `"duration"`, or `None` for a value that isn't temporal."""
    if isinstance(value, dt.datetime):
        return "localdatetime" if value.utcoffset() is None else "datetime"
    if isinstance(value, dt.date):
        return "date"
    if isinstance(value, dt.time):
        return "localtime" if value.utcoffset() is None else "time"
    if isinstance(value, (Duration, dt.timedelta)):
        return "duration"
    return None


# what each kind is called in a message
NAMES = {
    "date": "date", "localdatetime": "local date-time", "datetime": "date-time",
    "localtime": "local time", "time": "time", "duration": "duration",
}
# the text each function reads, as an example
_EXAMPLES = {
    "date": "'2015-07-21'", "localdatetime": "'2015-07-21T21:40:32'",
    "datetime": "'2015-07-21T21:40:32Z' or '2015-07-21T21:40:32+01:00'",
    "localtime": "'21:40:32'", "time": "'21:40:32+01:00'", "duration": "'P1Y2M10DT2H30M'",
}


def _unreadable(text: str, fn: str, reason: str = "") -> TemporalError:
    reason = f" ({reason})" if reason else ""
    return TemporalError(f"can't read {text!r}{reason}; it takes ISO 8601 text, such as "
                         f"{_EXAMPLES[fn]}")


def _bad_key(key: Any, fn: str, keys: list[str]) -> TemporalError:
    return TemporalError(f"can't take the key {key!r}; the keys of a {NAMES[fn]} are "
                         + ", ".join(keys))


_OFFSET_TEXT = re.compile(r"([+-])(\d{2})(?::?(\d{2}))?(?::?(\d{2}))?")


def zone(text: Any) -> dt.tzinfo:
    """The time zone of `text`: `Z`, an offset such as `+01:00`, `-0800` or `+05`, or an IANA
    name such as `Europe/Stockholm`."""
    if not isinstance(text, str):
        raise TemporalError(f"needs the time zone to be a string, not {text!r}")
    if text in ("Z", "z"):
        return _UTC
    m = _OFFSET_TEXT.fullmatch(text)
    if m:
        sign, hours, minutes, seconds = m.groups()
        offset = dt.timedelta(hours=int(hours), minutes=int(minutes or 0),
                              seconds=int(seconds or 0))
        if offset >= dt.timedelta(hours=18):
            raise TemporalError(f"can't take the offset {text!r}, which is 18 hours or more")
        return _UTC if not offset else dt.timezone(-offset if sign == "-" else offset)
    try:
        return zoneinfo.ZoneInfo(text)
    except (zoneinfo.ZoneInfoNotFoundError, ValueError):
        raise TemporalError(f"doesn't know the time zone {text!r}") from None


def _offset_text(offset: dt.timedelta) -> str:
    """`Z` for no offset, else as in `+01:00`."""
    total = int(offset.total_seconds())
    if total == 0:
        return "Z"
    sign = "+" if total > 0 else "-"
    hours, rest = divmod(abs(total), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{sign}{hours:02d}:{minutes:02d}" + (f":{seconds:02d}" if seconds else "")


def _zone_name(value: Any) -> str:
    """The time zone of an aware date-time or time: a named zone's name, or its offset."""
    if isinstance(value.tzinfo, zoneinfo.ZoneInfo):
        return value.tzinfo.key
    return _offset_text(value.utcoffset())


def _time_text(t: Any) -> str:
    fraction = f".{t.microsecond:06d}".rstrip("0") if t.microsecond else ""
    return f"{t.hour:02d}:{t.minute:02d}:{t.second:02d}{fraction}"


def text(value: Any) -> str:
    """A temporal value as Cypher's `toString()` writes it: ISO 8601 text, such as
    `2015-07-21T21:40:32.142+01:00`, a named zone after the offset in brackets."""
    k = kind(value)
    if k == "duration":
        return str(as_duration(value))
    if k == "date":
        return value.isoformat()
    if k in ("localtime", "time"):
        found = _time_text(value)
    else:
        found = value.date().isoformat() + "T" + _time_text(value)
    if k in ("time", "datetime"):
        found += _offset_text(value.utcoffset())
        if isinstance(value.tzinfo, zoneinfo.ZoneInfo):
            found += f"[{value.tzinfo.key}]"
    return found


def sort_value(value: Any) -> Any:
    """A key that orders the temporal values of one kind in time (date-times and times with
    zones as moments, as Python compares them), and durations, which have no order of their
    own, by their length with a month of 30.436875 days, and then by their months and days."""
    if kind(value) != "duration":
        return value
    d = as_duration(value)
    return ((d.months * _MONTH_DAYS + d.days) * _DAY * _NANOS + d.total_nanos, d.months, d.days)


def describe(value: Any) -> str:
    """A temporal value in a message, as in "the date 2015-07-21"."""
    return f"the {NAMES[kind(value)]} {text(value)}"


# the functions that make each kind, for to_cypher()
FUNCTIONS = {
    "date": "date", "localdatetime": "localdatetime", "datetime": "datetime",
    "localtime": "localtime", "time": "time", "duration": "duration",
}


def literal(value: Any) -> str:
    """A temporal value as Cypher that makes it, such as `date('2015-07-21')`."""
    return f"{FUNCTIONS[kind(value)]}('{text(value)}')"


# =============================================================================
# Reading text
# =============================================================================

_DATE_TEXT = [
    re.compile(r"(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})"),
    re.compile(r"(?P<year>\d{4})(?P<month>\d{2})(?P<day>\d{2})"),
    re.compile(r"(?P<year>\d{4})-?W(?P<week>\d{2})(?:-?(?P<dayOfWeek>\d))?"),
    re.compile(r"(?P<year>\d{4})-?(?P<ordinalDay>\d{3})"),
    re.compile(r"(?P<year>\d{4})-?(?P<month>\d{2})"),
    re.compile(r"(?P<year>\d{4})"),
]
_TIME_TEXT = re.compile(
    r"""(?P<hour>\d{2})
        (?::?(?P<minute>\d{2})
          (?::?(?P<second>\d{2})(?:[.,](?P<fraction>\d{1,9}))?)?)?
        (?P<offset>[Zz]|[+-]\d{2}(?::?\d{2})?)?
        (?:\[(?P<zone>[^\]]+)\])?""",
    re.VERBOSE,
)


def _date_text(text: str, fn: str) -> dt.date:
    for pattern in _DATE_TEXT:
        m = pattern.fullmatch(text)
        if m:
            fields = {k: int(v) for k, v in m.groupdict().items() if v is not None}
            try:
                return _date_of(fields, None)
            except TemporalError as e:
                raise _unreadable(text, fn, str(e)) from None
    raise _unreadable(text, fn)


def _time_text_of(text: str, fn: str) -> tuple[dt.time, Optional[dt.tzinfo]]:
    """The time of `text`, naive, and its zone, if it gives one."""
    m = _TIME_TEXT.fullmatch(text)
    if m is None:
        raise _unreadable(text, fn)
    fraction = m.group("fraction") or ""
    try:
        t = dt.time(int(m.group("hour")), int(m.group("minute") or 0),
                    int(m.group("second") or 0), int((fraction + "000000")[:6]))
    except ValueError as e:
        raise _unreadable(text, fn, str(e)) from None
    tz = None
    if m.group("zone"):
        tz = zone(m.group("zone"))
    elif m.group("offset"):
        tz = zone(m.group("offset"))
    return t, tz


def _parse(text: str, fn: str, now: Callable[[], dt.datetime]) -> Any:
    if fn == "duration":
        return _parse_duration(text)
    if fn == "date":
        return _date_text(text, fn)
    if fn in ("localtime", "time"):
        t, tz = _time_text_of(text, fn)
        return _finish_time(t, tz, fn, now)
    date_part, sep, time_part = text.partition("T") if "T" in text else text.partition("t")
    if not sep and " " in text.strip():
        raise _unreadable(text, fn, "a T joins the date and the time, not a space")
    d = _date_text(date_part, fn)
    if sep:
        t, tz = _time_text_of(time_part, fn)
    else:
        t, tz = dt.time(), None
    return _finish_datetime(dt.datetime.combine(d, t), tz, fn)


def _finish_datetime(naive: dt.datetime, tz: Optional[dt.tzinfo], fn: str) -> dt.datetime:
    if fn == "localdatetime":
        return naive
    return naive.replace(tzinfo=_UTC if tz is None else tz)


def _fixed_offset(moment: dt.datetime) -> dt.tzinfo:
    """The offset of an aware date-time, as a fixed zone."""
    offset = moment.utcoffset()
    return _UTC if not offset else dt.timezone(offset)


def _fixed(tz: dt.tzinfo, now: Callable[[], dt.datetime]) -> dt.tzinfo:
    """A zone for a time, which has no date: a named zone becomes its offset now."""
    if isinstance(tz, zoneinfo.ZoneInfo):
        return _fixed_offset(now().astimezone(tz))
    return tz


def _finish_time(t: dt.time, tz: Optional[dt.tzinfo], fn: str,
                 now: Callable[[], dt.datetime]) -> dt.time:
    if fn == "localtime":
        return t
    return t.replace(tzinfo=_UTC if tz is None else _fixed(tz, now))


# =============================================================================
# Reading maps
# =============================================================================

_DATE_KEYS = ["year", "quarter", "month", "week", "dayOfQuarter", "day", "ordinalDay",
              "dayOfWeek"]
_TIME_KEYS = ["hour", "minute", "second", "millisecond", "microsecond", "nanosecond"]
# the keys of each function's map, and the temporal values a map can start from
_MAP_KEYS = {
    "date": _DATE_KEYS + ["date", "timezone"],
    "localdatetime": _DATE_KEYS + _TIME_KEYS + ["date", "time", "datetime", "timezone"],
    "datetime": _DATE_KEYS + _TIME_KEYS + ["timezone", "date", "time", "datetime",
                                           "epochSeconds", "epochMillis"],
    "localtime": _TIME_KEYS + ["time", "timezone"],
    "time": _TIME_KEYS + ["timezone", "time"],
}
_KEY_NAMES = {key.lower(): key for keys in _MAP_KEYS.values() for key in keys}
_KEY_NAMES["weekday"] = "dayOfWeek"


def _whole(fields: dict, key: str) -> Optional[int]:
    value = fields.get(key)
    if value is None:
        return None
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise TemporalError(f"needs {key} to be a whole number, not {value!r}")


def _date_of(fields: dict, base: Optional[dt.date]) -> dt.date:
    """The date of a map's (or a text's) year, month, day, week and so on, those it doesn't
    give coming from the date `base` (or else the first of each)."""
    get = {key: _whole(fields, key) for key in _DATE_KEYS}
    year = get["year"] if get["year"] is not None else None if base is None else base.year
    if year is None:
        given = [key for key in _DATE_KEYS if get[key] is not None]
        raise TemporalError(f"needs a year, to go with the {given[0]}")
    try:
        if get["week"] is not None or (get["dayOfWeek"] is not None and get["month"] is None
                                       and get["day"] is None):
            week = get["week"]
            if week is None:
                if base is None:
                    raise TemporalError("needs a week, to go with the dayOfWeek")
                year, week = base.isocalendar()[:2]
            return dt.date.fromisocalendar(year, week, get["dayOfWeek"] or 1)
        if get["quarter"] is not None or get["dayOfQuarter"] is not None:
            quarter = get["quarter"] or (1 if base is None else (base.month - 1) // 3 + 1)
            if not 1 <= quarter <= 4:
                raise TemporalError(f"needs a quarter from 1 to 4, not {quarter}")
            start = dt.date(year, 3 * quarter - 2, 1)
            found = start + dt.timedelta(days=(get["dayOfQuarter"] or 1) - 1)
            if (get["dayOfQuarter"] or 1) < 1 or (found.month - 1) // 3 + 1 != quarter:
                raise TemporalError(f"can't make the date: quarter {quarter} of {year} has no "
                                    f"day {get['dayOfQuarter']}")
            return found
        if get["ordinalDay"] is not None:
            found = dt.date(year, 1, 1) + dt.timedelta(days=get["ordinalDay"] - 1)
            if get["ordinalDay"] < 1 or found.year != year:
                raise TemporalError(f"can't make the date: {year} has no day {get['ordinalDay']}")
            return found
        month = get["month"] if get["month"] is not None else 1 if base is None else base.month
        day = get["day"] if get["day"] is not None else 1 if base is None else base.day
        return dt.date(year, month, day)
    except (ValueError, OverflowError) as e:
        if isinstance(e, TemporalError):
            raise
        raise TemporalError(f"can't make the date: {_reason(e)}") from None


def _time_of(fields: dict, base: Optional[dt.time]) -> dt.time:
    """The time of a map's hour, minute, second and fraction of a second, those it doesn't give
    coming from the time `base` (or else 0). Milliseconds, microseconds and nanoseconds add up,
    and nanoseconds beyond the microsecond are dropped."""
    get = {key: _whole(fields, key) for key in _TIME_KEYS}
    parts = []
    for key, default in zip(("hour", "minute", "second"),
                            (0, 0, 0) if base is None else (base.hour, base.minute,
                                                            base.second)):
        parts.append(get[key] if get[key] is not None else default)
    if any(get[key] is not None for key in ("millisecond", "microsecond", "nanosecond")):
        nanos = ((get["millisecond"] or 0) * 10**6 + (get["microsecond"] or 0) * 1000
                 + (get["nanosecond"] or 0))
        if not 0 <= nanos < _NANOS:
            raise TemporalError("needs the fraction of a second to be less than a second")
        micros = nanos // 1000
    else:
        micros = 0 if base is None else base.microsecond
    try:
        return dt.time(*parts, micros)
    except ValueError as e:
        raise TemporalError(f"can't make the time: {_reason(e)}") from None


def _reason(e: Exception) -> str:
    """Python's message for a date or time it can't make, as in "day is out of range for
    month", to follow a colon."""
    text = str(e)
    return text[:1].lower() + text[1:]


def _from_map(fields: dict, fn: str, now: Callable[[], dt.datetime]) -> Any:
    found = {}
    for key, value in fields.items():
        name = _KEY_NAMES.get(str(key).lower())
        if name is None or name not in _MAP_KEYS[fn]:
            raise _bad_key(key, fn, _MAP_KEYS[fn])
        if value is not None:
            found[name] = value
    tz = zone(found["timezone"]) if "timezone" in found else None
    if set(found) <= {"timezone"}:
        # the current date or time in that zone
        moment = now().astimezone(tz or _UTC)
        return {"date": moment.date(), "localdatetime": moment.replace(tzinfo=None),
                "datetime": moment, "localtime": moment.time(),
                "time": moment.timetz().replace(tzinfo=_fixed_offset(moment))}[fn]
    if tz is not None and fn in ("localdatetime", "localtime"):
        raise TemporalError(f"takes a timezone only on its own, for the current {NAMES[fn]} "
                            f"there; a {NAMES[fn]} has no time zone")
    if fn == "datetime" and ("epochSeconds" in found or "epochMillis" in found):
        return _from_epoch(found, tz)

    def base(key: str, kinds: tuple) -> Any:
        value = found.get(key)
        if value is not None and kind(value) not in kinds:
            names = " or ".join(f"a {NAMES[k]}" for k in kinds)
            raise TemporalError(f"needs {key} to be {names}, not {value!r}")
        return value

    whole = base("datetime", ("datetime", "localdatetime"))
    if whole is not None and tz is not None and whole.utcoffset() is not None:
        # a new zone for a date-time keeps its instant
        whole = whole.astimezone(tz)
    date_base = base("date", ("date", "datetime", "localdatetime"))
    time_base = base("time", ("time", "localtime", "datetime", "localdatetime"))
    if whole is not None:
        date_base = date_base or whole
        time_base = time_base or whole
    if isinstance(date_base, dt.datetime):
        date_base = date_base.date()
    zoned = time_base if time_base is not None and time_base.utcoffset() is not None else None
    if isinstance(time_base, dt.datetime):
        time_base = time_base.timetz()
    if fn in ("localtime", "time"):
        if fn == "time" and tz is not None and zoned is not None and time_base is not None:
            time_base = _shift_time(time_base, tz, now)
        t = _time_of(found, None if time_base is None else time_base.replace(tzinfo=None))
        return _finish_time(t, tz or (None if zoned is None else zoned.tzinfo), fn, now)
    has_date = date_base is not None or any(key in found for key in _DATE_KEYS)
    if not has_date and fn != "date":
        if time_base is None and not any(key in found for key in _TIME_KEYS):
            raise TemporalError("needs a date, as a year or a date")
        raise TemporalError("needs a date, as a year or a date, to go with the time")
    d = _date_of(found, date_base)
    if fn == "date":
        return d
    t = _time_of(found, None if time_base is None else time_base.replace(tzinfo=None))
    return _finish_datetime(dt.datetime.combine(d, t),
                            tz or (None if zoned is None else zoned.tzinfo), fn)


def _shift_time(t: dt.time, tz: dt.tzinfo, now: Callable[[], dt.datetime]) -> dt.time:
    """An aware time at the same instant in another zone."""
    day = dt.datetime.combine(dt.date(2000, 1, 1), t)
    return day.astimezone(_fixed(tz, now)).timetz()


def _from_epoch(found: dict, tz: Optional[dt.tzinfo]) -> dt.datetime:
    if "epochSeconds" in found and "epochMillis" in found:
        raise TemporalError("takes epochSeconds or epochMillis, not both")
    key = "epochSeconds" if "epochSeconds" in found else "epochMillis"
    value = found[key]
    if not isinstance(value, numbers.Real) or isinstance(value, bool):
        raise TemporalError(f"needs {key} to be a number, not {value!r}")
    if not math.isfinite(value):
        raise TemporalError(f"needs {key} to be a finite number, not {value!r}")
    nanos = _fraction(value) * (_NANOS if key == "epochSeconds" else 10**6)
    nanos += _whole(found, "nanosecond") or 0
    nanos += (_whole(found, "microsecond") or 0) * 1000
    nanos += (_whole(found, "millisecond") or 0) * 10**6
    try:
        moment = _EPOCH + dt.timedelta(microseconds=math.floor(nanos / 1000))
    except OverflowError:
        raise TemporalError(f"can't take {key} {value!r}, which is out of range") from None
    return moment if tz is None else moment.astimezone(tz)


# =============================================================================
# The functions
# =============================================================================


def make(fn: str, value: Any, now: Callable[[], dt.datetime]) -> Any:
    """What Cypher's `date()`, `localdatetime()`, `datetime()`, `localtime()`, `time()` or
    `duration()` (`fn`) gives for `value`: ISO 8601 text, a map of its parts, or a temporal
    value to convert. `now()` is the query's clock, an aware date-time in UTC, which the
    functions read for no argument (`value` is `None`) and for a map with only a time zone."""
    if value is None:
        if fn == "duration":
            raise TemporalError("needs an argument")
        moment = now()
        return {"date": moment.date(), "localdatetime": moment.replace(tzinfo=None),
                "datetime": moment, "localtime": moment.time(),
                "time": moment.timetz()}[fn]
    if isinstance(value, str):
        return _parse(value, fn, now)
    if isinstance(value, dict):
        if fn == "duration":
            return _duration_from_map(value)
        return _from_map(value, fn, now)
    return _convert(value, fn, now)


def _convert(value: Any, fn: str, now: Callable[[], dt.datetime]) -> Any:
    """A temporal value as one of the kind `fn`, keeping what that kind has: the date of a
    date-time, a date at midnight, a local date-time or time in UTC."""
    k = kind(value)
    if fn == "duration":
        if k != "duration":
            raise TemporalError(f"can't take {describe(value)}; to measure the time between "
                                "two, use duration.between()")
        return as_duration(value)
    if k == "duration" or (fn in ("date", "localdatetime", "datetime")
                           and k in ("localtime", "time")):
        raise TemporalError(f"can't take {describe(value)}, which has no date")
    if fn == "date":
        return value.date() if isinstance(value, dt.datetime) else value
    if fn in ("localdatetime", "datetime"):
        if k == "date":
            value = dt.datetime.combine(value, dt.time())
        if fn == "localdatetime":
            return value.replace(tzinfo=None)
        return value if value.utcoffset() is not None else value.replace(tzinfo=_UTC)
    if k == "date":
        raise TemporalError(f"can't take {describe(value)}, which has no time")
    if isinstance(value, dt.datetime):
        value = _time_part(value)
    if fn == "localtime":
        return value.replace(tzinfo=None)
    return value if value.utcoffset() is not None else value.replace(tzinfo=_UTC)


def _add_months(moment: dt.datetime, months: int) -> dt.datetime:
    """`moment` that many months later, on the last day of the month when it has no such day."""
    years, month = divmod(moment.month - 1 + months, 12)
    year = moment.year + years
    if not dt.MINYEAR <= year <= dt.MAXYEAR:
        raise TemporalError("gives a date out of range")
    day = min(moment.day, calendar.monthrange(year, month + 1)[1])
    return moment.replace(year=year, month=month + 1, day=day)


def between(a: Any, b: Any, unit: Optional[str] = None) -> Duration:
    """The duration from `a` to `b`, as `duration.between()` gives it: whole months, then whole
    days, then the seconds left, each with the sign of the difference. With `unit` (`"months"`,
    `"days"` or `"seconds"`), all of it in that unit, the rest dropped, as
    `duration.inMonths()`, `duration.inDays()` and `duration.inSeconds()` give it.

    A date is at midnight, and when one value has a time zone and the other doesn't, the other
    is in the same zone. When either has no date (a time), only the times count.
    """
    ka, kb = kind(a), kind(b)
    for value, k in ((a, ka), (b, kb)):
        if k is None or k == "duration":
            raise TemporalError(f"can't take {_plain_describe(value)}; it takes two dates, "
                                "date-times or times")
    aware_a, aware_b = ka in ("datetime", "time"), kb in ("datetime", "time")
    has_date = ka not in ("time", "localtime") and kb not in ("time", "localtime")
    if not has_date:
        ta, tb = _time_part(a), _time_part(b)
        if aware_a and aware_b:
            shift = tb.utcoffset() - ta.utcoffset()
        else:
            shift = dt.timedelta(0)
        nanos = (_micros_of_day(tb) - _micros_of_day(ta)) * 1000 - _delta_nanos(shift)
        if unit in ("months", "days"):
            return Duration()
        return Duration.of(0, 0, nanos)
    da, db = _moment(a), _moment(b)
    if aware_a and aware_b:
        real = _delta_nanos(db - da)
        db = db.astimezone(da.tzinfo)
    else:
        real = None
    da, db = da.replace(tzinfo=None), db.replace(tzinfo=None)
    if real is None:
        real = _delta_nanos(db - da)
    if unit == "seconds":
        return Duration.of(0, 0, real)
    if unit == "days":
        return Duration(0, _tdiv(_delta_nanos(db - da), _DAY * _NANOS))
    months = (db.year - da.year) * 12 + db.month - da.month
    within_a, within_b = (da.day, da.time()), (db.day, db.time())
    if months > 0 and within_b < within_a:
        months -= 1
    elif months < 0 and within_b > within_a:
        months += 1
    if unit == "months":
        return Duration(months)
    rest = _delta_nanos(db - _add_months(da, months))
    days = _tdiv(rest, _DAY * _NANOS)
    return Duration.of(months, days, rest - days * _DAY * _NANOS)


def _plain_describe(value: Any) -> str:
    if kind(value) is not None:
        return describe(value)
    text = repr(value)
    return text if len(text) <= 40 else text[:37] + "..."


def _delta_nanos(delta: dt.timedelta) -> int:
    return ((delta.days * _DAY + delta.seconds) * 10**6 + delta.microseconds) * 1000


def _micros_of_day(t: dt.time) -> int:
    return ((t.hour * 60 + t.minute) * 60 + t.second) * 10**6 + t.microsecond


def _time_part(value: Any) -> dt.time:
    """The time of a date-time or time (midnight for a date), with its zone."""
    if isinstance(value, dt.datetime):
        t = value.timetz()
        return t if value.utcoffset() is None else t.replace(
            tzinfo=dt.timezone(value.utcoffset()))
    if isinstance(value, dt.date):
        return dt.time()
    return value


def _moment(value: Any) -> dt.datetime:
    return value if isinstance(value, dt.datetime) else dt.datetime.combine(value, dt.time())


# =============================================================================
# Arithmetic
# =============================================================================


def add(value: Any, duration: Duration) -> Any:
    """A date, date-time or time `value` moved by `duration`, as Cypher's `+` moves it: by the
    months first (to the last day of the month when it has no such day), then the days, then
    the seconds. A date moves by whole days only, so the seconds count in whole days, rounded
    toward zero, and a time moves by the seconds only, around the clock. A date-time in a time
    zone moves by months and days on its clock and by seconds as a moment, so that `PT1H` is an
    hour across a change of the clocks, and `P1D` the same time the next day."""
    k = kind(value)
    nanos = duration.total_nanos
    if k in ("localtime", "time"):
        # (a time holds microseconds, so the nanoseconds left over are dropped)
        micros = (_micros_of_day(value) * 1000 + nanos) % (_DAY * _NANOS) // 1000
        hour, rest = divmod(micros, 3600 * 10**6)
        minute, rest = divmod(rest, 60 * 10**6)
        second, micro = divmod(rest, 10**6)
        return value.replace(hour=hour, minute=minute, second=second, microsecond=micro)
    try:
        if duration.months:
            value = _add_months(value, duration.months)
        days = duration.days + (_tdiv(duration.seconds, _DAY) if k == "date" else 0)
        if days:
            value = value + dt.timedelta(days=days)
        if k == "date" or not nanos:
            return value
        step = dt.timedelta(microseconds=nanos // 1000)
        if k == "datetime":
            return (value.astimezone(_UTC) + step).astimezone(value.tzinfo)
        return value + step
    except OverflowError:
        raise TemporalError("gives a date out of range")


def add_durations(a: Duration, b: Duration) -> Duration:
    """The sum of two durations, month by month, day by day and second by second."""
    return Duration.of(a.months + b.months, a.days + b.days, a.total_nanos + b.total_nanos)


def negate(duration: Duration) -> Duration:
    return Duration(-duration.months, -duration.days, -duration.seconds, -duration.nanoseconds)


def scale(duration: Duration, factor: numbers.Real) -> Duration:
    """`duration` times a finite number, as Cypher's `*` scales it: each of its months, days
    and seconds times the number, with a fraction of a month carried into days (an average
    month, 30.436875 days), and a fraction of a day into seconds. A float is the decimal it's
    written as."""
    if not math.isfinite(factor):
        raise TemporalError(f"can't scale a duration by {factor!r}")
    return _scaled(duration, _fraction(factor))


def divide(duration: Duration, divisor: numbers.Real) -> Duration:
    """`duration` divided by a finite number other than 0, as Cypher's `/` divides it (see
    `scale()`)."""
    if not math.isfinite(divisor) or divisor == 0:
        raise TemporalError(f"can't divide a duration by {divisor!r}")
    return _scaled(duration, 1 / _fraction(divisor))


def _scaled(duration: Duration, factor: Fraction) -> Duration:
    return _duration_of({"months": duration.months * factor, "days": duration.days * factor,
                         "nanoseconds": duration.total_nanos * factor})


# =============================================================================
# Properties
# =============================================================================


def _iso(d: dt.date) -> tuple:
    return d.isocalendar()


_DATE_FIELDS: dict[str, Callable] = {
    "year": lambda v: v.year,
    "quarter": lambda v: (v.month - 1) // 3 + 1,
    "month": lambda v: v.month,
    "week": lambda v: _iso(v)[1],
    "weekYear": lambda v: _iso(v)[0],
    "dayOfQuarter": lambda v: (_moment(v).date() - dt.date(v.year, 3 * ((v.month - 1) // 3)
                                                           + 1, 1)).days + 1,
    "day": lambda v: v.day,
    "ordinalDay": lambda v: v.timetuple().tm_yday,
    "dayOfWeek": lambda v: v.isoweekday(),
    "weekDay": lambda v: v.isoweekday(),
}
_TIME_FIELDS: dict[str, Callable] = {
    "hour": lambda v: v.hour,
    "minute": lambda v: v.minute,
    "second": lambda v: v.second,
    "millisecond": lambda v: v.microsecond // 1000,
    "microsecond": lambda v: v.microsecond,
    "nanosecond": lambda v: v.microsecond * 1000,
}
_ZONE_FIELDS: dict[str, Callable] = {
    "timezone": _zone_name,
    "offset": lambda v: _offset_text(v.utcoffset()),
    "offsetMinutes": lambda v: int(v.utcoffset().total_seconds()) // 60,
    "offsetSeconds": lambda v: int(v.utcoffset().total_seconds()),
}
_EPOCH_FIELDS: dict[str, Callable] = {
    "epochSeconds": lambda v: _delta_nanos(v - _EPOCH) // _NANOS,
    "epochMillis": lambda v: _delta_nanos(v - _EPOCH) // 10**6,
}
_DURATION_FIELDS: dict[str, Callable] = {
    "years": lambda d: _tdiv(d.months, 12),
    "quarters": lambda d: _tdiv(d.months, 3),
    "months": lambda d: d.months,
    "weeks": lambda d: _tdiv(d.days, 7),
    "days": lambda d: d.days,
    "hours": lambda d: _tdiv(d.seconds, 3600),
    "minutes": lambda d: _tdiv(d.seconds, 60),
    "seconds": lambda d: d.seconds,
    "milliseconds": lambda d: _tdiv(d.total_nanos, 10**6),
    "microseconds": lambda d: _tdiv(d.total_nanos, 1000),
    "nanoseconds": lambda d: d.total_nanos,
    "quartersOfYear": lambda d: _tmod(_tdiv(d.months, 3), 4),
    "monthsOfQuarter": lambda d: _tmod(d.months, 3),
    "monthsOfYear": lambda d: _tmod(d.months, 12),
    "daysOfWeek": lambda d: _tmod(d.days, 7),
    "minutesOfHour": lambda d: _tmod(_tdiv(d.seconds, 60), 60),
    "secondsOfMinute": lambda d: _tmod(d.seconds, 60),
    "millisecondsOfSecond": lambda d: _tdiv(d.nanoseconds, 10**6),
    "microsecondsOfSecond": lambda d: _tdiv(d.nanoseconds, 1000),
    "nanosecondsOfSecond": lambda d: d.nanoseconds,
}
# the properties of each kind
FIELDS: dict[str, dict[str, Callable]] = {
    "date": _DATE_FIELDS,
    "localdatetime": {**_DATE_FIELDS, **_TIME_FIELDS},
    "datetime": {**_DATE_FIELDS, **_TIME_FIELDS, **_ZONE_FIELDS, **_EPOCH_FIELDS},
    "localtime": _TIME_FIELDS,
    "time": {**_TIME_FIELDS, **_ZONE_FIELDS},
    "duration": _DURATION_FIELDS,
}
# lower-cased -> as documented, for each kind (Cypher reads these names in any case)
_FIELD_NAMES = {k: {name.lower(): name for name in fields} for k, fields in FIELDS.items()}


def field(value: Any, key: str) -> Any:
    """The property `key` of a temporal value, as in `d.year` or `duration.days`, in any case.
    `None` when the value's kind has no such property (see `FIELDS`)."""
    k = kind(value)
    name = _FIELD_NAMES[k].get(key.lower())
    if name is None:
        return None
    if k == "duration":
        return FIELDS[k][name](as_duration(value))
    return FIELDS[k][name](value)
