"""Tests for dates, times and durations in Cypher queries: reading them from text and from maps,
their properties, `duration.between()` and its units, comparing them (and the warning for a
comparison that can never hold), `ORDER BY`, `DISTINCT` and aggregates, the columns they give,
map literals, `from_cypher()` and `to_cypher()`, and the times of graphs with time (and of their
views)."""

import datetime as dt
import warnings
import zoneinfo

import edgecase as ec
import polars as pl
import pytest
from edgecase.cypher import make_matcher, make_projection, parse_query
from edgecase.cypher_temporal import Duration

UTC = dt.timezone.utc
STOCKHOLM = zoneinfo.ZoneInfo("Europe/Stockholm")
PLUS_ONE = dt.timezone(dt.timedelta(hours=1))
# Python's own words for 30 February, which Python 3.14 changed
FEB_30 = r"(day is out of range for month|day 30 must be in range 1\.\.28 for month 2 in year 2015)"

GRAPH = """
CREATE (:Person {name: 'Ann', born: date('1990-05-01'), seen: datetime('2020-01-01T10:00:00+01:00'),
                 wakes: localtime('07:30'), shift: duration('P1DT2H'), text: '1990-05-01'}),
       (:Person {name: 'Bo', born: date('1985-12-31'), seen: datetime('2021-06-15T08:00:00Z')}),
       (:Person {name: 'Cy'})
"""


@pytest.fixture(scope="module")
def g():
    return ec.from_cypher(GRAPH)


def table(g, text, params=None):
    """The rows of `text`, from both engines, which must agree."""
    query = parse_query(text)
    found = []
    for engine in ("rust", "python"):
        matcher = make_matcher(query, text, g._graph, params, engine=engine)
        cells, _ = make_projection(query, matcher).table(None, True)
        found.append(list(zip(*cells)))
    assert found[0] == found[1], text
    return found[0]


def value(g, expr, params=None):
    """The value of `expr` for Ann, from both engines."""
    return table(g, f"MATCH (n:Person {{name: 'Ann'}}) RETURN {expr} AS x", params)[0][0]


def clash(g, text, params=None):
    """The comparison `text` noted for a warning, as `(pos, message)`, from both engines."""
    query = parse_query(text)
    found = []
    for engine in ("rust", "python"):
        matcher = make_matcher(query, text, g._graph, params, engine=engine)
        make_projection(query, matcher).table(None, True)
        found.append(matcher.view.clash)
    assert found[0] == found[1], text
    return found[0]


def fails(g, expr, message):
    with pytest.raises(ValueError, match=r"^Cypher: " + message):
        g.match(f"MATCH (n:Person {{name: 'Ann'}}) RETURN {expr} AS x")


def type_warnings(run):
    """The `CypherTypeWarning`s that `run()` gives."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run()
    return [w for w in caught if issubclass(w.category, ec.CypherTypeWarning)]


# =============================================================================
# Reading text
# =============================================================================


@pytest.mark.parametrize("expr, expected", [
    ("date('2015-07-21')", dt.date(2015, 7, 21)),
    ("date('20150721')", dt.date(2015, 7, 21)),
    ("date('2015-W30-2')", dt.date(2015, 7, 21)),
    ("date('2015W302')", dt.date(2015, 7, 21)),
    ("date('2015-W30')", dt.date(2015, 7, 20)),
    ("date('2015-202')", dt.date(2015, 7, 21)),
    ("date('2015-07')", dt.date(2015, 7, 1)),
    ("date('2015')", dt.date(2015, 1, 1)),
    ("localdatetime('2015-07-21T21:40:32.142')", dt.datetime(2015, 7, 21, 21, 40, 32, 142000)),
    ("localdatetime('2015-07-21T21:40')", dt.datetime(2015, 7, 21, 21, 40)),
    ("localdatetime('2015-07-21')", dt.datetime(2015, 7, 21)),
    ("datetime('2015-07-21T21:40:32Z')", dt.datetime(2015, 7, 21, 21, 40, 32, tzinfo=UTC)),
    ("datetime('2015-07-21T21:40:32')", dt.datetime(2015, 7, 21, 21, 40, 32, tzinfo=UTC)),
    ("datetime('2015-07-21T21:40:32+01:00')",
     dt.datetime(2015, 7, 21, 21, 40, 32, tzinfo=PLUS_ONE)),
    ("datetime('2015-07-21T21:40:32+0100')",
     dt.datetime(2015, 7, 21, 21, 40, 32, tzinfo=PLUS_ONE)),
    ("datetime('2015-07-21T21:40:32[Europe/Stockholm]')",
     dt.datetime(2015, 7, 21, 21, 40, 32, tzinfo=STOCKHOLM)),
    ("localtime('21:40:32')", dt.time(21, 40, 32)),
    ("localtime('214032')", dt.time(21, 40, 32)),
    ("localtime('21:40:32.123456789')", dt.time(21, 40, 32, 123456)),
    ("time('21:40:32+01:00')", dt.time(21, 40, 32, tzinfo=PLUS_ONE)),
    ("time('21:40')", dt.time(21, 40, tzinfo=UTC)),
    ("duration('P1Y2M10DT2H30M15.5S')", Duration(14, 10, 9015, 500_000_000)),
    ("duration('P1M2W')", Duration(1, 14)),
    ("duration('-P1D')", Duration(0, -1)),
    ("duration('PT0.000000001S')", Duration(0, 0, 0, 1)),
    ("duration('P0.5D')", Duration(0, 0, 43200)),
])
def test_text(g, expr, expected):
    found = value(g, expr)
    assert found == expected
    assert type(found) is type(expected)
    if isinstance(expected, (dt.datetime, dt.time)):
        assert found.utcoffset() == expected.utcoffset()


@pytest.mark.parametrize("expr, message", [
    ("date('07/21/2015')", r"date\(\) can't read '07/21/2015'; it takes ISO 8601 text, such as "
                           r"'2015-07-21' \(line 1, column 39\)"),
    ("date('2015-02-30')", r"date\(\) can't read '2015-02-30' \(can't make the date: " + FEB_30
                           + r"\)"),
    ("datetime('2015-07-21 21:40')", r"datetime\(\) can't read '2015-07-21 21:40' \(a T joins "
                                     r"the date and the time, not a space\)"),
    ("localtime('25:00')", r"localtime\(\) can't read '25:00' \(hour must be in 0\.\.23(, not "
                           r"25)?\)"),
    ("time('10:00[Nowhere/Zone]')", r"time\(\) doesn't know the time zone 'Nowhere/Zone'"),
    ("time('10:00+18:00')", r"time\(\) can't take the offset '\+18:00', which is 18 hours"),
    ("duration('PT')", r"duration\(\) can't read 'PT'; it takes ISO 8601 text, such as "
                       r"'P1Y2M10DT2H30M'"),
    ("duration('1D')", r"duration\(\) can't read '1D'"),
    ("date(n.name)", r"date\(\) can't read 'Ann'"),
    ("date(3)", r"date\(\) can't take 3"),
    ("duration()", r"duration\(\) takes one argument, not 0"),
])
def test_text_errors(g, expr, message):
    fails(g, expr, message)


# =============================================================================
# Reading maps
# =============================================================================


@pytest.mark.parametrize("expr, expected", [
    ("date({year: 2015, month: 7, day: 21})", dt.date(2015, 7, 21)),
    ("date({year: 2015})", dt.date(2015, 1, 1)),
    ("date({year: 2015, week: 30, dayOfWeek: 2})", dt.date(2015, 7, 21)),
    ("date({year: 2015, ordinalDay: 202})", dt.date(2015, 7, 21)),
    ("date({year: 2015, quarter: 3, dayOfQuarter: 21})", dt.date(2015, 7, 21)),
    ("date({YEAR: 2015, Month: 7})", dt.date(2015, 7, 1)),
    ("date({date: n.born, day: 9})", dt.date(1990, 5, 9)),
    ("date({date: n.seen})", dt.date(2020, 1, 1)),
    ("localdatetime({year: 2015, month: 7, day: 21, hour: 21, minute: 40})",
     dt.datetime(2015, 7, 21, 21, 40)),
    ("localdatetime({date: n.born, time: n.wakes})", dt.datetime(1990, 5, 1, 7, 30)),
    ("datetime({year: 2015, hour: 12, timezone: 'Europe/Stockholm'})",
     dt.datetime(2015, 1, 1, 12, tzinfo=STOCKHOLM)),
    ("datetime({year: 2015, millisecond: 1, microsecond: 2, nanosecond: 3999})",
     dt.datetime(2015, 1, 1, 0, 0, 0, 1005, tzinfo=UTC)),
    ("datetime({datetime: n.seen, timezone: '+03:00'})",
     dt.datetime(2020, 1, 1, 12, tzinfo=dt.timezone(dt.timedelta(hours=3)))),
    ("datetime({epochSeconds: 86400})", dt.datetime(1970, 1, 2, tzinfo=UTC)),
    ("datetime({epochMillis: 1500})", dt.datetime(1970, 1, 1, 0, 0, 1, 500000, tzinfo=UTC)),
    ("localtime({hour: 9, second: 5})", dt.time(9, 0, 5)),
    ("time({hour: 9, timezone: '-05:00'})",
     dt.time(9, tzinfo=dt.timezone(dt.timedelta(hours=-5)))),
    ("time({time: n.wakes, minute: 45})", dt.time(7, 45, tzinfo=UTC)),
    ("duration({days: 1, hours: 2})", Duration(0, 1, 7200)),
    ("duration({years: 1.5})", Duration(18)),
    ("duration({months: 0.5})", Duration(0, 15, 18873)),
    ("duration({seconds: -1, milliseconds: 500})", Duration(0, 0, 0, -500_000_000)),
])
def test_maps(g, expr, expected):
    found = value(g, expr)
    assert found == expected
    if isinstance(expected, (dt.datetime, dt.time)):
        assert found.utcoffset() == expected.utcoffset()


@pytest.mark.parametrize("expr, message", [
    ("date({yeer: 2015})", r"date\(\) can't take the key 'yeer'; the keys of a date are year, "
                           r"quarter, month, week, dayOfQuarter, day, ordinalDay, dayOfWeek, "
                           r"date, timezone"),
    ("date({month: 7})", r"date\(\) needs a year, to go with the month"),
    ("date({year: 2015, month: 2, day: 30})", r"date\(\) can't make the date: " + FEB_30),
    ("date({year: 2015, ordinalDay: 400})", r"date\(\) can't make the date: 2015 has no day "
                                            r"400"),
    ("date({year: 2015, quarter: 5})", r"date\(\) needs a quarter from 1 to 4, not 5"),
    ("date({year: 'x'})", r"date\(\) needs year to be a whole number, not 'x'"),
    ("localtime({hour: 25})", r"localtime\(\) can't make the time: hour must be in 0\.\.23"),
    ("localtime({hour: 10, timezone: 'UTC'})", r"localtime\(\) takes a timezone only on its "
                                               r"own, for the current local time there"),
    ("localdatetime({hour: 10})", r"localdatetime\(\) needs a date, as a year or a date, to go "
                                  r"with the time"),
    ("date({date: n.wakes})", r"date\(\) needs date to be a date or a date-time or a local "
                              r"date-time"),
    ("datetime({epochSeconds: 1, epochMillis: 1})", r"datetime\(\) takes epochSeconds or "
                                                    r"epochMillis, not both"),
    ("duration({dayz: 1})", r"duration\(\) can't take the key 'dayz'"),
    ("duration({days: 'x'})", r"duration\(\) needs days to be a number, not 'x'"),
])
def test_map_errors(g, expr, message):
    fails(g, expr, message)


def test_current_values(g):
    """No argument, or a map with only a time zone, reads the query's clock, the same all through
    the query."""
    before = dt.datetime.now(UTC)
    row = g.match("MATCH (n:Person) RETURN date() AS d, datetime() AS t, localdatetime() AS l, "
                  "time() AS u, localtime() AS v, datetime({timezone: 'Europe/Stockholm'}) AS s, "
                  "timestamp() AS ms").rows()
    after = dt.datetime.now(UTC)
    assert len(set(row)) == 1
    d, t, l, u, v, s, ms = row[0]
    assert before - dt.timedelta(microseconds=1) <= t <= after
    assert t.utcoffset() == dt.timedelta(0)
    assert d == t.date() and l == t.replace(tzinfo=None) and v == t.time()
    # a column of times with zones is in UTC
    assert u == t.time()
    assert s == t and s.tzinfo == STOCKHOLM
    assert ms == int((t - dt.datetime(1970, 1, 1, tzinfo=UTC)).total_seconds() * 1000)
    assert value(g, "date({timezone: 'UTC'}) = date()") is True


def test_conversions(g):
    assert value(g, "date(n.seen)") == dt.date(2020, 1, 1)
    assert value(g, "datetime(n.born)") == dt.datetime(1990, 5, 1, tzinfo=UTC)
    assert value(g, "localdatetime(n.seen)") == dt.datetime(2020, 1, 1, 10)
    assert value(g, "localtime(n.seen)") == dt.time(10)
    assert value(g, "time(n.wakes)") == dt.time(7, 30, tzinfo=UTC)
    assert value(g, "duration(n.shift)") == Duration(0, 1, 7200)
    assert value(g, "date(null)") is None
    fails(g, "date(n.wakes)", r"date\(\) can't take the local time 07:30:00, which has no date")
    fails(g, "localtime(n.born)", r"localtime\(\) can't take the date 1990-05-01, which has no "
                                  r"time")
    fails(g, "duration(n.born)", r"duration\(\) can't take the date 1990-05-01; to measure the "
                                 r"time between two, use duration.between\(\)")


def test_constant_calls_are_read_once(g):
    """A call with constant arguments is read once, so a mistake in one fails even with no rows,
    and the same value comes back for every row."""
    rows = table(g, "MATCH (n:Person) RETURN date('2015-07-21') AS d")
    assert rows == [(dt.date(2015, 7, 21),)] * 3
    with pytest.raises(ValueError, match=r"date\(\) can't read 'x'"):
        g.match("MATCH (n:Person) RETURN date('x') AS d")
    assert table(g, "MATCH (n:Person) RETURN date($d) AS d", {"d": "2015-07-21"}) == rows
    assert table(g, "MATCH (n:Person) RETURN date({year: $y}) AS d", {"y": 2015})[0] == (
        dt.date(2015, 1, 1),)


# =============================================================================
# Properties
# =============================================================================


@pytest.mark.parametrize("expr, expected", [
    ("n.born.year", 1990), ("n.born.month", 5), ("n.born.day", 1), ("n.born.quarter", 2),
    ("n.born.week", 18), ("n.born.weekYear", 1990), ("n.born.dayOfWeek", 2),
    ("n.born.weekDay", 2), ("n.born.ordinalDay", 121), ("n.born.dayOfQuarter", 31),
    ("n.born.YEAR", 1990), ("n.born.dayofweek", 2),
    ("n.seen.hour", 10), ("n.seen.timezone", "+01:00"), ("n.seen.offset", "+01:00"),
    ("n.seen.offsetMinutes", 60), ("n.seen.offsetSeconds", 3600),
    ("n.seen.epochSeconds", 1577869200), ("n.seen.epochMillis", 1577869200000),
    ("datetime('2015-07-21T21:40[Europe/Stockholm]').timezone", "Europe/Stockholm"),
    ("datetime('2015-07-21T21:40:32.142Z').millisecond", 142),
    ("datetime('2015-07-21T21:40:32.142Z').microsecond", 142000),
    ("datetime('2015-07-21T21:40:32.142Z').nanosecond", 142000000),
    ("n.wakes.hour", 7), ("n.wakes.minute", 30), ("n.wakes.second", 0),
    ("n.shift.days", 1), ("n.shift.hours", 2), ("n.shift.minutes", 120),
    ("n.shift.seconds", 7200),
    ("duration('P1Y5M').years", 1), ("duration('P1Y5M').months", 17),
    ("duration('P1Y5M').monthsOfYear", 5), ("duration('P1Y5M').quarters", 5),
    ("duration('P1Y5M').quartersOfYear", 1), ("duration('P1Y5M').monthsOfQuarter", 2),
    ("duration('P17D').weeks", 2), ("duration('P17D').daysOfWeek", 3),
    ("duration('PT1H2M3.5S').minutesOfHour", 2), ("duration('PT1H2M3.5S').secondsOfMinute", 3),
    ("duration('PT1H2M3.5S').millisecondsOfSecond", 500),
    ("duration('PT1H2M3.5S').milliseconds", 3723500),
    ("duration('-PT1H30M').hours", -1), ("duration('-PT1H30M').minutesOfHour", -30),
    ("n.nothing.year", None),
])
def test_properties(g, expr, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ec.CypherSchemaWarning)
        assert value(g, expr) == expected


def test_property_of_a_with_value(g):
    rows = table(g, "MATCH (n:Person) WITH n.born AS b WHERE b IS NOT NULL "
                    "RETURN b.year AS y ORDER BY y")
    assert rows == [(1985,), (1990,)]


def test_unknown_property(g):
    fails(g, "n.born.yeer", r"a date has no property 'yeer'; did you mean 'year'\? \(its "
                            r"properties are year, quarter, month, week, weekYear, dayOfQuarter, "
                            r"day, ordinalDay, dayOfWeek, weekDay\) \(line 1, column 46\)")
    fails(g, "n.wakes.timezone", r"a local time has no property 'timezone'")
    fails(g, "n.shift.year", r"a duration has no property 'year'; did you mean 'years'\?")


# =============================================================================
# duration.between() and its units
# =============================================================================


@pytest.mark.parametrize("expr, expected", [
    ("duration.between(date('2020-01-31'), date('2020-03-01'))", Duration(1, 1)),
    ("duration.between(date('2020-03-01'), date('2020-01-31'))", Duration(-1, -1)),
    ("duration.between(date('2019-01-01'), date('2020-03-15'))", Duration(14, 14)),
    ("duration.between(localdatetime('2020-01-01T10:00'), localdatetime('2020-01-02T09:00'))",
     Duration(0, 0, 82800)),
    ("duration.between(date('2020-01-01'), localdatetime('2020-01-01T12:30'))",
     Duration(0, 0, 45000)),
    ("duration.between(datetime('2020-01-01T00:00+01:00'), datetime('2020-01-01T00:00Z'))",
     Duration(0, 0, 3600)),
    ("duration.between(localtime('10:00'), localtime('09:00:00.5'))",
     Duration(0, 0, -3599, -500_000_000)),
    ("duration.between(time('10:00+01:00'), time('10:00Z'))", Duration(0, 0, 3600)),
    ("duration.between(n.born, n.born)", Duration()),
    ("duration.between(n.born, null)", None),
    ("duration.inMonths(date('2020-01-31'), date('2020-03-01'))", Duration(1)),
    ("duration.inDays(date('2020-01-01'), date('2020-03-01'))", Duration(0, 60)),
    ("duration.inDays(localdatetime('2020-01-01T10:00'), localdatetime('2020-01-02T09:00'))",
     Duration()),
    ("duration.inSeconds(date('2020-01-01'), date('2020-01-02'))", Duration(0, 0, 86400)),
    ("duration.inSeconds(localtime('10:00'), localtime('09:00'))", Duration(0, 0, -3600)),
    ("duration.inDays(localtime('10:00'), localtime('09:00'))", Duration()),
    ("duration.between(date('1990-05-01'), date('2026-12-05')).years", 36),
    ("duration.inDays(date('2020-01-01'), date('2020-03-01')).days", 60),
    ("duration . between(n.born, n.born)", Duration()),
    ("DURATION.BETWEEN(n.born, n.born)", Duration()),
])
def test_between(g, expr, expected):
    assert value(g, expr) == expected


def test_between_errors(g):
    fails(g, "duration.between(n.born, 1)", r"duration.between\(\) can't take 1; it takes two "
                                            r"dates, date-times or times")
    fails(g, "duration.between(n.shift, n.born)", r"duration.between\(\) can't take the "
                                                  r"duration P1DT2H")
    fails(g, "duration.betwen(n.born, n.born)", r"the function duration.betwen\(\) isn't "
                                                r"supported; did you mean duration.between\(\)")
    fails(g, "date.truncate('month', n.born)", r"the function date.truncate\(\) isn't supported")


# =============================================================================
# Comparisons
# =============================================================================


@pytest.mark.parametrize("expr, expected", [
    ("n.born = date('1990-05-01')", True),
    ("n.born < date('2000-01-01')", True),
    ("n.born >= date({year: 1990, month: 5})", True),
    ("n.seen = datetime('2020-01-01T09:00Z')", True),
    ("n.seen < datetime('2020-01-01T10:00Z')", True),
    ("n.wakes < localtime('08:00')", True),
    ("time('10:00+01:00') = time('09:00Z')", True),
    ("n.shift = duration({hours: 26})", False),
    ("n.shift = duration('P1DT2H')", True),
    ("duration('PT24H') = duration({hours: 24})", True),
    ("duration('P1D') = duration('PT24H')", False),
    ("duration('P1D') < duration('P2D')", None),
    ("n.born = '1990-05-01'", False),
    ("n.born <> '1990-05-01'", True),
    ("n.born < '2000-01-01'", None),
    ("n.born = n.seen", False),
    ("n.born < localdatetime('2000-01-01T00:00')", None),
    ("n.born IN [date('1990-05-01')]", True),
    ("n.born IN ['1990-05-01']", False),
    ("n.born = date(n.text)", True),
    ("n.born = $d", True),
    # a naive Python datetime is a local date-time, which has no order with a date
    ("n.born < $later", None),
])
def test_comparisons(g, expr, expected):
    params = {"d": dt.date(1990, 5, 1), "later": dt.datetime(2000, 1, 1)}
    assert value(g, expr, params) == expected


def test_where_with_temporal_values(g):
    rows = table(g, "MATCH (n:Person) WHERE n.born > date('1988-01-01') RETURN n.name AS name")
    assert rows == [("Ann",)]
    rows = table(g, "MATCH (n:Person) WHERE n.born > $d RETURN n.name AS name",
                 {"d": dt.date(1980, 1, 1)})
    assert sorted(rows) == [("Ann",), ("Bo",)]
    rows = table(g, "MATCH (n:Person {born: date('1985-12-31')}) RETURN n.name AS name")
    assert rows == [("Bo",)]
    rows = table(g, "MATCH (n:Person) WHERE duration.between(n.born, date('2020-01-01')).years "
                    "< 32 RETURN n.name AS name")
    assert rows == [("Ann",)]


# =============================================================================
# The warning for a comparison that can never hold
# =============================================================================


ADVICE = "which are never equal and have no order, since they're of different types"


@pytest.mark.parametrize("text, pos, message", [
    ("MATCH (n:Person) WHERE n.born = '1990-05-01' RETURN n",
     30, f"this = compares a date with a string, {ADVICE}; to read the string as a date, "
         "write date('1990-05-01')"),
    ("MATCH (n:Person) WHERE n.text = n.born RETURN n",
     30, f"this = compares a string with a date, {ADVICE}; to read the string as a date, write "
         "date(n.text)"),
    ("MATCH (n:Person) WHERE n.born < $s RETURN n",
     30, f"this < compares a date with a string, {ADVICE}; to read the string as a date, write "
         "date($s)"),
    ("MATCH (n:Person) WHERE n.seen > '2020' RETURN n",
     30, f"this > compares a date-time with a string, {ADVICE}; to read the string as a "
         "date-time, write datetime('2020')"),
    ("MATCH (n:Person) WHERE n.born <= n.seen RETURN n",
     30, f"this <= compares a date with a date-time, {ADVICE}; to compare their dates, write "
         "date(n.seen)"),
    ("MATCH (n:Person) WHERE n.seen = localdatetime('2020-01-01T09:00') RETURN n",
     30, f"this = compares a date-time with a local date-time, {ADVICE}; to read the local "
         "date-time in UTC, write datetime(localdatetime('2020-01-01T09:00'))"),
    ("MATCH (n:Person) WHERE n.wakes = time('07:30Z') RETURN n",
     31, f"this = compares a local time with a time, {ADVICE}; to read the local time in UTC, "
         "write time(n.wakes)"),
    ("MATCH (n:Person) WHERE n.seen.hour > 0 AND localtime(n.seen) > n.seen RETURN n",
     61, f"this > compares a local time with a date-time, {ADVICE}; to compare their times, "
         "write localtime(n.seen)"),
    ("MATCH (n:Person) WHERE n.shift > '1' RETURN n",
     31, f"this > compares a duration with a string, {ADVICE}; to read the string as a "
         "duration, write duration('1')"),
])
def test_clash(g, text, pos, message):
    assert clash(g, text, {"s": "2000"}) == (pos, message)


def test_clash_advice_for_an_expression(g):
    pos, message = clash(g, "MATCH (n:Person) WHERE head([n.text]) = n.born RETURN n")
    assert message.endswith("to read the string as a date, write date() around the string")


@pytest.mark.parametrize("text", [
    "MATCH (n:Person) WHERE n.born = date(n.text) RETURN n",
    "MATCH (n:Person) WHERE n.name = 'Ann' RETURN n",
    "MATCH (n:Person) WHERE n.born IN ['1990-05-01'] RETURN n",
    "MATCH (n:Person) WHERE n.born = null RETURN n",
    "MATCH (n:Person) WHERE n.born = 1990 RETURN n",
    "MATCH (n:Person) WHERE duration('P1D') < duration('P2D') RETURN n",
])
def test_no_clash(g, text):
    assert clash(g, text) is None


def test_clash_warns_once(g):
    text = "MATCH (n:Person) WHERE n.born = '1990-05-01' OR n.seen < '2020' RETURN n.name"
    found = type_warnings(lambda: g.match(text))
    assert len(found) == 1
    w = found[0]
    assert str(w.message) == (
        f"Cypher: this = compares a date with a string, {ADVICE}; to read the string as a date, "
        "write date('1990-05-01') (line 1, column 31)")
    assert (w.message.line, w.message.column) == (1, 31)
    assert w.filename == __file__
    assert not issubclass(w.category, ec.CypherSchemaWarning)


def test_clash_line_and_column(g):
    text = "MATCH (n:Person)\nWHERE n.born\n  < '2000'\nRETURN n.name"
    (w,) = type_warnings(lambda: g.match(text))
    assert (w.message.line, w.message.column) == (3, 3)


def test_clash_from_every_query_method(g):
    text = "MATCH (n:Person) WHERE n.born < '2000'"
    for run in (lambda: g.match(text + " RETURN n"), lambda: g.count_matches(text + " RETURN n"),
                lambda: g.select_match(text), lambda: g.match(text + " RETURN n", strict=True)):
        (w,) = type_warnings(run)
        assert w.filename == __file__


def test_no_warning_without_a_clash(g):
    assert type_warnings(lambda: g.match(
        "MATCH (n:Person) WHERE n.born < date('2000') RETURN n.name")) == []
    # with no rows, nothing is compared
    assert type_warnings(lambda: g.match(
        "MATCH (n:Person {name: 'Nobody'}) WHERE n.born < '2000' RETURN n.name")) == []


def test_clash_can_be_an_error(g):
    with warnings.catch_warnings():
        warnings.simplefilter("error", ec.CypherTypeWarning)
        with pytest.raises(ec.CypherTypeWarning, match="compares a date with a string"):
            g.match("MATCH (n:Person) WHERE n.born < '2000' RETURN n.name")


# =============================================================================
# ORDER BY, DISTINCT and aggregates
# =============================================================================


@pytest.fixture(scope="module")
def mixed():
    """A graph whose nodes' `x` is a value of each kind (and a string, a number and none)."""
    values = [
        ("num", 3), ("str", "a"), ("dur_long", dt.timedelta(days=2)),
        ("dur_short", dt.timedelta(hours=1)), ("localtime", dt.time(9)),
        ("time", dt.time(8, tzinfo=PLUS_ONE)), ("date_late", dt.date(2021, 1, 1)),
        ("date_early", dt.date(2020, 1, 1)), ("local", dt.datetime(2020, 1, 1)),
        ("zoned_late", dt.datetime(2020, 1, 1, 12, tzinfo=UTC)),
        ("zoned_early", dt.datetime(2020, 1, 1, 12, tzinfo=PLUS_ONE)), ("none", None),
    ]
    graph = ec.Graph()
    for label, x in values:
        graph = graph.add_node(label=label, **({} if x is None else {"x": x}))
    return graph


def test_order_by_kind_then_time(mixed):
    rows = table(mixed, "MATCH (n) RETURN n.name AS name ORDER BY n.x")
    assert [r[0] for r in rows] == [
        "zoned_early", "zoned_late", "local", "date_early", "date_late", "time", "localtime",
        "dur_short", "dur_long", "str", "num", "none"]
    rows = table(mixed, "MATCH (n) RETURN n.name AS name ORDER BY n.x DESC")
    assert rows[0] == ("none",) and rows[-1] == ("zoned_early",)


def test_order_by_durations():
    graph = ec.Graph()
    for label, d in [("a", "P1M"), ("b", "P30D"), ("c", "P31D"), ("d", "PT720H"), ("e", "P1D")]:
        graph = graph.add_node(label=label, d=d)
    rows = table(graph, "MATCH (n) RETURN n.name AS name ORDER BY duration(n.d), n.name")
    # a month is 30.436875 days, and 30 days and 720 hours are as long, months then days first
    assert [r[0] for r in rows] == ["e", "d", "b", "a", "c"]


def test_distinct_and_aggregates(g):
    rows = table(g, "MATCH (n:Person) RETURN DISTINCT date(n.seen) AS d ORDER BY d")
    assert rows == [(dt.date(2020, 1, 1),), (dt.date(2021, 6, 15),), (None,)]
    rows = table(g, "MATCH (n:Person) RETURN DISTINCT duration({hours: 24}) AS a, "
                    "duration('PT24H') AS b")
    assert rows == [(Duration(0, 0, 86400), Duration(0, 0, 86400))]
    rows = table(g, "MATCH (n:Person) RETURN min(n.born) AS a, max(n.born) AS b, "
                    "max(n.seen) AS c, count(DISTINCT n.born) AS k")
    assert rows == [(dt.date(1985, 12, 31), dt.date(1990, 5, 1),
                     dt.datetime(2021, 6, 15, 8, tzinfo=UTC), 2)]
    rows = table(g, "MATCH (n:Person) WITH n ORDER BY n.born RETURN collect(n.born) AS c")
    assert rows == [([dt.date(1985, 12, 31), dt.date(1990, 5, 1)],)]


def test_grouping_by_a_date(g):
    rows = table(g, "MATCH (n:Person) RETURN n.born.year < 1989 AS early, count(*) AS k "
                    "ORDER BY early")
    assert rows == [(False, 1), (True, 1), (None, 1)]


# =============================================================================
# The columns of the result
# =============================================================================


DURATION = pl.Struct({"months": pl.Int64, "days": pl.Int64, "seconds": pl.Int64,
                      "nanoseconds": pl.Int64})


def test_column_dtypes(g):
    df = g.match("MATCH (n:Person) RETURN n.born AS born, n.seen AS seen, n.wakes AS wakes, "
                 "n.shift AS shift, localdatetime(n.seen) AS local, time(n.wakes) AS time, "
                 "duration.between(n.born, date('2000-01-01')) AS age, "
                 "datetime({year: 2020, timezone: 'Europe/Stockholm'}) AS sthlm, "
                 "timestamp() AS ms ORDER BY n.name")
    assert df.schema == pl.Schema({
        "born": pl.Date, "seen": pl.Datetime("us", "UTC"), "wakes": pl.Time,
        "shift": pl.Duration("us"), "local": pl.Datetime("us"), "time": pl.Time,
        "age": DURATION, "sthlm": pl.Datetime("us", "Europe/Stockholm"), "ms": pl.Int64})
    assert df["born"].to_list() == [dt.date(1990, 5, 1), dt.date(1985, 12, 31), None]
    assert df["seen"][0] == dt.datetime(2020, 1, 1, 9, tzinfo=zoneinfo.ZoneInfo("UTC"))
    assert df["local"].to_list() == [dt.datetime(2020, 1, 1, 10), dt.datetime(2021, 6, 15, 8),
                                     None]
    assert df["age"].to_list() == [
        {"months": 116, "days": 0, "seconds": 0, "nanoseconds": 0},
        {"months": 168, "days": 1, "seconds": 0, "nanoseconds": 0}, None]
    assert df["shift"][0] == dt.timedelta(days=1, hours=2)


def test_times_with_zones_are_in_utc():
    graph = ec.Graph().add_node(label="a", t=dt.time(10, tzinfo=dt.timezone(dt.timedelta(
        hours=2))))
    df = graph.match("MATCH (n) RETURN n.t AS t, time('23:30-01:00') AS u")
    assert df.schema == pl.Schema({"t": pl.Time, "u": pl.Time})
    assert df.row(0) == (dt.time(8), dt.time(0, 30))


def test_datetime_zones():
    graph = (ec.Graph()
             .add_node(label="a", t=dt.datetime(2020, 1, 1, 12, tzinfo=STOCKHOLM),
                       u=dt.datetime(2020, 1, 1, 12, tzinfo=PLUS_ONE), zone="Asia/Tokyo")
             .add_node(label="b", t=dt.datetime(2020, 6, 1, 12, tzinfo=STOCKHOLM),
                       u=dt.datetime(2020, 6, 1, 12, tzinfo=UTC), zone="Europe/Paris"))
    # a single named zone is kept; fixed offsets, or mixed zones, become UTC
    df = graph.match("MATCH (n) RETURN datetime(n.t) AS t, datetime(n.u) AS u, "
                     "datetime({datetime: n.t, timezone: n.zone}) AS v ORDER BY n.name")
    assert df.schema == pl.Schema({"t": pl.Datetime("us", "Europe/Stockholm"),
                                   "u": pl.Datetime("us", "UTC"),
                                   "v": pl.Datetime("us", "UTC")})
    assert df["t"].to_list() == [dt.datetime(2020, 1, 1, 12, tzinfo=STOCKHOLM),
                                 dt.datetime(2020, 6, 1, 12, tzinfo=STOCKHOLM)]
    assert df["u"][0] == dt.datetime(2020, 1, 1, 11, tzinfo=zoneinfo.ZoneInfo("UTC"))


def test_lists_and_maps_of_temporal_values(g):
    df = g.match("MATCH (n:Person {name: 'Ann'}) RETURN [n.born, date('2000-01-01')] AS l, "
                 "[duration('P1D')] AS ds, {born: n.born, age: duration.between(n.born, "
                 "date('2000-01-01'))} AS m")
    assert df.schema["l"] == pl.List(pl.Date)
    assert df.schema["ds"] == pl.List(DURATION)
    assert df.schema["m"] == pl.Struct({"born": pl.Date, "age": DURATION})
    assert df["m"][0] == {"born": dt.date(1990, 5, 1),
                          "age": {"months": 116, "days": 0, "seconds": 0, "nanoseconds": 0}}


def test_to_string(g):
    assert value(g, "toString(n.born)") == "1990-05-01"
    assert value(g, "toString(n.seen)") == "2020-01-01T10:00:00+01:00"
    assert value(g, "toString(datetime('2015-07-21T21:40:32.142[Europe/Stockholm]'))") == (
        "2015-07-21T21:40:32.142+02:00[Europe/Stockholm]")
    assert value(g, "toString(localdatetime('2015-07-21T21:40'))") == "2015-07-21T21:40:00"
    assert value(g, "toString(n.wakes)") == "07:30:00"
    assert value(g, "toString(time('07:30Z'))") == "07:30:00Z"
    assert value(g, "toString(n.shift)") == "P1DT2H"
    assert value(g, "toString(duration('P14M'))") == "P1Y2M"
    assert value(g, "toString(duration({days: 1.5}))") == "P1DT12H"
    assert value(g, "toString(duration('-PT0.5S'))") == "PT-0.5S"
    assert value(g, "toString(duration('PT0S'))") == "PT0S"
    assert value(g, "toString(duration('-PT1H30M'))") == "PT-1H-30M"


# =============================================================================
# Map literals
# =============================================================================


def test_map_literals(g):
    assert value(g, "{a: 1, b: {c: [1, 2]}, `odd key`: n.name}") == {
        "a": 1, "b": {"c": [1, 2]}, "odd key": "Ann"}
    assert value(g, "{}") == {}
    assert value(g, "{a: 1}.a") == 1
    assert value(g, "{a: n.born}.a.year") == 1990
    assert value(g, "keys({b: 1, a: 2})") == ["b", "a"]
    assert value(g, "{a: 1} = {a: 1}") is True
    rows = table(g, "MATCH (n:Person) WITH {name: n.name, born: n.born} AS m "
                    "WHERE m.born IS NOT NULL RETURN m.name AS name ORDER BY m.born")
    assert rows == [("Bo",), ("Ann",)]


@pytest.mark.parametrize("expr, message", [
    ("{a: 1, a: 2}", r"the key 'a' is given twice \(line 1, column 46\)"),
    ("{a 1}", r"expected ':' after the key, found '1'"),
    ("{a: 1 b: 2}", r"expected ',' or '}' in the map, found 'b'"),
    ("{1: 2}", r"expected a key, found '1'"),
])
def test_map_literal_errors(g, expr, message):
    fails(g, expr, message)


# =============================================================================
# from_cypher() and to_cypher()
# =============================================================================


def test_from_cypher_reads_temporal_values():
    graph = ec.from_cypher("""
        CREATE (:E {d: date('2015-07-21'), l: localdatetime('2015-07-21T21:40'),
                    t: datetime('2015-07-21T21:40:32.5+01:00'),
                    z: datetime({year: 2015, month: 7, timezone: 'Europe/Stockholm'}),
                    lt: localtime('21:40'), tt: time('21:40Z'), dur: duration('P1DT2H'),
                    ds: [date('2015-07-21'), date('2015-07-22')], neg: duration('-PT1.5S')})
    """)
    attrs = graph.get_node(graph.get_node_ids()[0]).attributes
    assert attrs == {
        "type": "E", "d": dt.date(2015, 7, 21), "l": dt.datetime(2015, 7, 21, 21, 40),
        "t": dt.datetime(2015, 7, 21, 21, 40, 32, 500000, tzinfo=PLUS_ONE),
        "z": dt.datetime(2015, 7, 1, tzinfo=STOCKHOLM), "lt": dt.time(21, 40),
        "tt": dt.time(21, 40, tzinfo=UTC), "dur": dt.timedelta(days=1, hours=2),
        "ds": [dt.date(2015, 7, 21), dt.date(2015, 7, 22)],
        "neg": dt.timedelta(seconds=-1.5)}
    assert attrs["t"].utcoffset() == dt.timedelta(hours=1)
    assert attrs["z"].tzinfo == STOCKHOLM


@pytest.mark.parametrize("text, message", [
    ("CREATE (:E {d: duration('P1M')})", r"the duration P1M has months, which an attribute "
                                         r"can't hold, since a timedelta has none; give it in "
                                         r"days, as in duration\('P30D'\)"),
    ("CREATE (:E {d: [duration('P1Y')]})", r"the duration P1Y has months"),
    ("CREATE (:E {d: date('x')})", r"date\(\) can't read 'x'"),
    ("CREATE (:E {d: date(3)})", r"date\(\) takes ISO 8601 text or a map, not 3"),
    ("CREATE (:E {d: date({yeer: 1})})", r"date\(\) can't take the key 'yeer'"),
])
def test_from_cypher_errors(text, message):
    with pytest.raises(ValueError, match=message):
        ec.from_cypher(text)


def test_to_cypher_writes_temporal_values():
    graph = (ec.Graph()
             .add_node(label="a", d=dt.date(2015, 7, 21), l=dt.datetime(2015, 7, 21, 21, 40),
                       t=dt.datetime(2015, 7, 21, 21, 40, 32, 500000, tzinfo=PLUS_ONE),
                       z=dt.datetime(2015, 7, 21, 21, 40, tzinfo=STOCKHOLM),
                       lt=dt.time(21, 40, 0, 1), tt=dt.time(21, 40, tzinfo=UTC),
                       dur=dt.timedelta(days=-1, hours=2), ds=[dt.date(2015, 7, 21)]))
    text = ec.to_cypher(graph)
    for written in ("date('2015-07-21')", "localdatetime('2015-07-21T21:40:00')",
                    "datetime('2015-07-21T21:40:32.5+01:00')",
                    "datetime('2015-07-21T21:40:00+02:00[Europe/Stockholm]')",
                    "localtime('21:40:00.000001')", "time('21:40:00Z')",
                    "duration('PT-22H')", "[date('2015-07-21')]"):
        assert written in text
    back = ec.from_cypher(text)
    assert back.get_node("a").attributes == graph.get_node("a").attributes
    assert back.get_node("a").attributes["z"].tzinfo == STOCKHOLM


def test_round_trip_query():
    graph = ec.from_cypher(ec.to_cypher(ec.Graph().add_node(label="a", d=dt.date(2015, 7, 21))))
    df = graph.match("MATCH (n) WHERE n.d = date('2015-07-21') RETURN n.d.year AS y")
    assert df["y"].to_list() == [2015]


# =============================================================================
# Graphs with time
# =============================================================================

PARIS = zoneinfo.ZoneInfo("Europe/Paris")
CHAIN = "MATCH (a)-[r1]->(b)-[r2]->(c) WHERE r1.t < r2.t RETURN a.name AS a, c.name AS c"


def calls(times, **columns):
    """Calls a -> b, b -> c and a -> c at `times`, the graph's time."""
    df = pl.DataFrame({"source": ["a", "b", "a"], "target": ["b", "c", "c"], "t": times, **columns})
    return ec.Graph(edges_df=df, directed=True)


# the times go first, third, second, and the bound is the third
@pytest.mark.parametrize("times, bound", [
    ([dt.date(2024, 1, 1), dt.date(2024, 1, 3), dt.date(2024, 1, 2)], "date('2024-01-02')"),
    ([dt.datetime(2024, 1, 1, 9), dt.datetime(2024, 1, 1, 11), dt.datetime(2024, 1, 1, 10)],
     "localdatetime('2024-01-01T10:00')"),
    ([dt.datetime(2024, 1, 1, h, tzinfo=UTC) for h in (9, 11, 10)],
     "datetime('2024-01-01T10:00Z')"),
    ([dt.datetime(2024, 1, 1, h, tzinfo=PARIS) for h in (9, 11, 10)],
     "datetime('2024-01-01T09:00Z')"),
    ([1, 3, 2], "2"),
    ([0.5, 1.5, 1.0], "1.0"),
])
def test_the_time_of_edges_is_ordered(times, bound):
    for g in (calls(times), calls(times).set_time("t")):
        assert table(g, CHAIN) == [("a", "c")]
        assert table(g, f"MATCH ()-[r]->() WHERE r.t >= {bound} RETURN id(r) AS i "
                        "ORDER BY i") == [(2,), (3,)]
        assert table(g, "MATCH ()-[r]->() RETURN id(r) AS i ORDER BY r.t DESC") == [
            (2,), (3,), (1,)]
        assert table(g, "MATCH ()-[r]->() RETURN min(r.t) AS lo, max(r.t) AS hi") == [
            (times[0], times[1])]


def test_views_and_spans():
    day = dt.datetime(2024, 1, 1, tzinfo=PARIS)
    times = [day, day + dt.timedelta(hours=2), day + dt.timedelta(hours=1)]
    ends = [day + dt.timedelta(hours=3), None, day + dt.timedelta(hours=4)]
    g = calls(times, e=ends).set_time("t", end="e")
    # b -> c starts at 02:00, after the window, so the view has no chain
    view = g.time.window(day, day + dt.timedelta(hours=1, minutes=30))
    assert table(view, "MATCH ()-[r]->() RETURN id(r) AS i ORDER BY r.t") == [(1,), (3,)]
    assert table(view, CHAIN) == []
    assert table(g, CHAIN) == [("a", "c")]
    # an open span has no end (so `r1.t < r2.e` is null for it), and spans overlap when each
    # starts before the other ends
    assert table(g, "MATCH ()-[r]->() WHERE r.e IS NULL RETURN id(r) AS i") == [(2,)]
    rows = table(g, "MATCH ()-[r1]->(), ()-[r2]->() WHERE id(r1) < id(r2) AND r1.t < r2.e "
                    "AND r2.t < r1.e RETURN id(r1) AS i, id(r2) AS j ORDER BY i, j")
    assert rows == [(1, 3)]


STAGES = ["egg", "larva", "pupa", "adult"]


def staged():
    """Calls at the larval, pupal and egg stages, with `born` as the nodes' time."""
    g = calls(["larva", "pupa", "egg"])
    g.set_node_attrs("born", {1: "egg", 2: "egg", 3: "larva"})
    return g.set_time("t", node_time="born", order=STAGES)


def test_stages_are_in_their_order():
    # alphabetically, `adult` would come first and `pupa` last
    g = staged()
    assert table(g, CHAIN) == [("a", "c")]
    assert table(g, "MATCH ()-[r]->() WHERE r.t >= 'larva' RETURN id(r) AS i "
                    "ORDER BY i") == [(1,), (2,)]
    assert table(g, "MATCH ()-[r]->() WHERE 'larva' > r.t RETURN id(r) AS i") == [(3,)]
    assert table(g, "MATCH ()-[r]->() RETURN id(r) AS i ORDER BY r.t DESC") == [
        (2,), (1,), (3,)]
    assert table(g, "MATCH ()-[r]->() RETURN min(r.t) AS lo, max(r.t) AS hi") == [
        ("egg", "pupa")]
    assert table(g, "MATCH ()-[r]->() WITH r.t AS t ORDER BY t RETURN collect(t) AS ts") == [
        (["egg", "larva", "pupa"],)]
    # a node's time, beside an edge's
    assert table(g, "MATCH (a)-[r]->() WHERE a.born < r.t RETURN id(r) AS i "
                    "ORDER BY i") == [(1,), (2,)]
    assert table(g, "MATCH (n) WHERE n.born > 'egg' RETURN n.name AS n") == [("c",)]
    # equality is by label, as for any string
    assert table(g, "MATCH ()-[r]->() WHERE r.t IN ['egg', 'adult'] RETURN id(r) AS i") == [
        (3,)]
    assert table(g, "MATCH ()-[r]->() WHERE r.t = 'egg' RETURN toUpper(r.t) AS t") == [
        ("EGG",)]
    view = g.time.window("egg", "larva")
    assert table(view, "MATCH ()-[r]->() RETURN id(r) AS i ORDER BY r.t") == [(3,), (1,)]


def test_a_column_of_stages_is_an_enum():
    df = staged().match("MATCH ()-[r]->() RETURN r.t AS t, max(r.t) AS hi, "
                        "collect(r.t) AS all, r.t + '!' AS text")
    assert df.schema == {"t": pl.Enum(STAGES), "hi": pl.Enum(STAGES),
                         "all": pl.List(pl.String), "text": pl.String}
    assert df["t"].to_list() == ["larva", "pupa", "egg"]
    rows = staged()._records("MATCH ()-[r]->() RETURN r.t AS t")
    assert [type(row["t"]) for row in rows] == [str, str, str]


def test_a_string_that_isnt_a_stage_warns():
    g = staged()
    for text, op, string, hint in [
            ("MATCH ()-[r]->() WHERE r.t < 'pupae' RETURN r", "<", "pupae", "pupa"),
            ("MATCH ()-[r]->() WHERE r.t = 'Larva' RETURN r", "=", "Larva", "larva"),
            ("MATCH ()-[r]->(b) WHERE r.t <= b.name RETURN r", "<=", "b", None)]:
        assert table(g, text) == []
        pos, message = clash(g, text)
        assert pos == text.index(op)
        assert message == (f"this {op} compares a stage with '{string}', which isn't one of the "
                           "stages (egg, larva, pupa, adult), so they're never equal and have no "
                           "order" + (f"; did you mean '{hint}'?" if hint else ""))
    with pytest.warns(ec.CypherTypeWarning, match=r"did you mean 'pupa'\? \(line 1, column 28\)"):
        g.match("MATCH ()-[r]->() WHERE r.t < 'pupae' RETURN r")
    # a stage's own label, a number or another stage don't
    for text in ["MATCH ()-[r]->() WHERE r.t = 'adult' RETURN r",
                 "MATCH ()-[r]->() WHERE r.t = 1 RETURN r",
                 "MATCH ()-[r1]->(), ()-[r2]->() WHERE r1.t = r2.t AND id(r1) < id(r2) RETURN r1"]:
        assert clash(g, text) is None
