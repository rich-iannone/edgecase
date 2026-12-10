"""Tests for arithmetic in Cypher queries: the operators `+ - * / % ^` and unary `-` and `+` on
numbers, `+` on strings and lists, dates and times moved by durations and durations scaled by
numbers, `null`, the errors and their hints, `CASE`, `sum()` and `avg()` of durations, the columns
they give, and conditions that the Rust search checks itself after folding constants."""

import datetime as dt
import math
import zoneinfo

import edgecase as ec
import numpy as np
import polars as pl
import pytest
from edgecase.cypher import Matcher, make_matcher, make_projection, parse_query
from edgecase.cypher_temporal import Duration

STOCKHOLM = zoneinfo.ZoneInfo("Europe/Stockholm")

GRAPH = """
CREATE (:M {title: 'A', revenue: 300, budget: 100, rating: 7.5, day: date('2020-01-31'),
            run: duration('PT1H30M'), at: datetime('2021-03-27T12:00:00[Europe/Stockholm]'),
            wakes: localtime('23:30'), tags: ['x', 'y'], code: '7',
            big: 9223372036854775807}),
       (:M {title: 'B', revenue: 50, budget: 0, rating: 6.0, run: duration('P1D')}),
       (:M {title: 'C', revenue: 80, budget: 40, rating: 5.0})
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
    assert found[0] == found[1] or all(math.isnan(a[0][0]) for a in found), text
    return found[0]


def value(g, expr, params=None):
    """The value of `expr` for the movie A, from both engines."""
    return table(g, f"MATCH (m:M {{title: 'A'}}) RETURN {expr} AS x", params)[0][0]


def fails(g, expr, message, params=None):
    """Check that `expr`, for the movie A, raises `message` on both engines."""
    text = f"MATCH (m:M {{title: 'A'}}) RETURN {expr} AS x"
    query = parse_query(text)
    for engine in ("rust", "python"):
        matcher = make_matcher(query, text, g._graph, params, engine=engine)
        with pytest.raises(ValueError, match=r"^Cypher: .*" + message):
            make_projection(query, matcher).table(None, True)


# =============================================================================
# Numbers
# =============================================================================


@pytest.mark.parametrize("expr, expected", [
    ("m.revenue + m.budget", 400),
    ("m.revenue - m.budget * 2", 100),
    ("(m.revenue - m.budget) * 2", 400),
    ("m.revenue / m.budget", 3),
    ("m.rating * 2", 15.0),
    ("m.revenue + 0.5", 300.5),
    ("m.revenue * 1.0 / 8", 37.5),
    # integers divide toward zero, and a remainder takes the sign of the dividend, as in Java
    ("7 / 2", 3),
    ("-7 / 2", -3),
    ("7 / -2", -3),
    ("7 % 3", 1),
    ("-7 % 3", -1),
    ("7 % -3", 1),
    ("7.5 % 2", 1.5),
    ("-7.5 % 2", -1.5),
    # `^` gives a float, is left-associative, and binds less tightly than a unary minus
    ("2 ^ 3", 8.0),
    ("2 ^ 0.5", math.sqrt(2)),
    ("2 ^ 3 ^ 2", 64.0),
    ("-2 ^ 2", 4.0),
    ("-(2 ^ 2)", -4.0),
    ("0 ^ -1", math.inf),
    ("10.0 ^ 400", math.inf),
    ("1 / 0.0", math.inf),
    ("-1 / 0.0", -math.inf),
    ("-m.revenue", -300),
    ("+m.rating", 7.5),
    ("- -m.revenue", 300),
    ("-m.big - 1", -2**63),
    ("m.big * 1.0 + 1", 2.0**63),
    ("$n * 2", 6),
])
def test_numbers(g, expr, expected):
    found = value(g, expr, {"n": np.int64(3)})
    assert found == expected and type(found) is type(expected)


@pytest.mark.parametrize("expr", ["0.0 / 0.0", "1.0 % 0", "(-8) ^ (1.0 / 3)"])
def test_nan(g, expr):
    assert math.isnan(value(g, expr))


@pytest.mark.parametrize("expr", [
    "null + 1", "1 - null", "m.missing * 2", "null / 0", "null ^ 2", "-null", "'a' + null",
    "[1] + null", "null + []", "m.missing + duration('P1D')",
])
def test_null(g, expr):
    assert value(g, expr) is None


# =============================================================================
# Strings and lists
# =============================================================================


@pytest.mark.parametrize("expr, expected", [
    ("m.title + '!'", "A!"),
    ("'n=' + m.revenue", "n=300"),
    ("m.rating + ' stars'", "7.5 stars"),
    ("'b' + true", "btrue"),
    ("'d: ' + m.day", "d: 2020-01-31"),
    ("m.run + '!'", "PT1H30M!"),
    ("m.tags + ['z']", ["x", "y", "z"]),
    ("m.tags + 'z'", ["x", "y", "z"]),
    ("'w' + m.tags", ["w", "x", "y"]),
    ("[1] + [[2]]", [1, [2]]),
    ("[] + []", []),
])
def test_concatenation(g, expr, expected):
    assert value(g, expr) == expected


# =============================================================================
# Dates, times and durations
# =============================================================================


@pytest.mark.parametrize("expr, expected", [
    # months first, with the day clamped to the end of the month
    ("m.day + duration({months: 1})", dt.date(2020, 2, 29)),
    ("m.day - duration({months: 2})", dt.date(2019, 11, 30)),
    ("m.day + duration({years: 1, months: 1})", dt.date(2021, 2, 28)),
    ("localdatetime('2020-01-31T10:00') + duration({months: 1, days: 1})",
     dt.datetime(2020, 3, 1, 10)),
    # a date takes the whole days in the seconds
    ("m.day + duration({hours: 47})", dt.date(2020, 2, 1)),
    ("m.day - duration({days: 1, hours: 47})", dt.date(2020, 1, 29)),
    ("duration({days: 3}) + m.day", dt.date(2020, 2, 3)),
    # a time wraps around midnight
    ("m.wakes + duration({hours: 1})", dt.time(0, 30)),
    ("time('23:00+01:00') + duration({hours: 2})",
     dt.time(1, 0, tzinfo=dt.timezone(dt.timedelta(hours=1)))),
    ("localtime('00:10') - duration({minutes: 20})", dt.time(23, 50)),
    # an aware date-time moves days on the calendar, and seconds on the instant
    ("m.at + duration({days: 1})", dt.datetime(2021, 3, 28, 12, tzinfo=STOCKHOLM)),
    ("m.at + duration({hours: 24})", dt.datetime(2021, 3, 28, 13, tzinfo=STOCKHOLM)),
    ("m.at + duration('PT1.5S')", dt.datetime(2021, 3, 27, 12, 0, 1, 500000, tzinfo=STOCKHOLM)),
    # nanoseconds are floored to microseconds
    ("localtime('10:00') + duration({nanoseconds: 1999})", dt.time(10, 0, 0, 1)),
])
def test_moving_by_a_duration(g, expr, expected):
    found = value(g, expr)
    assert found == expected and type(found) is type(expected)
    if isinstance(expected, dt.datetime) and expected.tzinfo is not None:
        assert found.utcoffset() == expected.utcoffset()


@pytest.mark.parametrize("expr, expected", [
    ("m.run + duration({minutes: 30})", Duration(0, 0, 7200, 0)),
    ("duration({days: 1}) - duration({hours: 1})", Duration(0, 1, -3600, 0)),
    ("m.run * 2", Duration(0, 0, 10800, 0)),
    ("2 * m.run", Duration(0, 0, 10800, 0)),
    ("m.run * 1.5", Duration(0, 0, 8100, 0)),
    ("m.run / 4", Duration(0, 0, 1350, 0)),
    ("duration({days: 1}) / 2", Duration(0, 0, 43200, 0)),
    # a fraction of a month is in days of an average month (30.436875 days) and seconds
    ("duration({months: 1}) * 0.5", Duration(0, 15, 18873, 0)),
    ("duration({months: 3}) / 2", Duration(1, 15, 18873, 0)),
    ("-m.run", Duration(0, 0, -5400, 0)),
    ("+m.run", Duration(0, 0, 5400, 0)),
])
def test_duration_arithmetic(g, expr, expected):
    assert value(g, expr) == expected


# =============================================================================
# Errors
# =============================================================================


@pytest.mark.parametrize("expr, message", [
    ("m.big + 1", r"9223372036854775807 \+ 1 is 9223372036854775808, which doesn't fit in a "
                  r"64-bit integer; for a float, make a side of it a float, as in toFloat\(x\) "
                  r"\(line 1, column 39\)"),
    ("-m.big - 2", r"-9223372036854775807 - 2 is -9223372036854775809, which doesn't fit"),
    ("m.big * 2", r"doesn't fit in a 64-bit integer"),
    ("2 * $n", r"doesn't fit in a 64-bit integer"),
    ("7 / 0", r"can't divide the integer 7 by 0; for Infinity or NaN, divide a float, as in "
              r"toFloat\(x\) / 0 \(line 1, column 35\)"),
    ("m.revenue % 0", r"can't take the remainder of the integer 300 divided by 0; for NaN, "
                      r"divide a float, as in toFloat\(x\) % 0"),
    ("m.code * 2", r"can't multiply '7' by 2; to read the string as a number, write "
                   r"toInteger\(m.code\) or toFloat\(m.code\) \(line 1, column 40\)"),
    ("'a' - 1", r"can't subtract 1 from 'a' \(line 1, column 37\)"),
    ("[1] - 1", r"can't subtract 1 from \[1\]"),
    ("true + 1", r"can't add true and 1"),
    ("m.tags * 2", r"can't multiply \['x', 'y'\] by 2"),
    ("-m.title", r"unary - takes a number or a duration, not 'A' \(line 1, column 33\)"),
    ("+m.title", r"unary \+ takes a number or a duration, not 'A'"),
    ("m.day - m.day", r"can't subtract the date 2020-01-31 from the date 2020-01-31; for the "
                      r"duration from one to the other, write duration.between\(m.day, m.day\) "
                      r"\(line 1, column 39\)"),
    ("m.day + m.day", r"can't add the date 2020-01-31 and the date 2020-01-31; add a duration to "
                      r"a date or time, as in d \+ duration\(\{days: 1\}\)"),
    ("m.day + 1", r"can't add the date 2020-01-31 and 1; a number has no unit, so add a "
                  r"duration, as in duration\(\{days: 1\}\)"),
    ("m.day - 2", r"a number has no unit, so subtract a duration, as in duration\(\{days: 2\}\)"),
    ("m.run + 7", r"can't add the duration PT1H30M and 7; a number has no unit"),
    ("m.day * 2", r"can't multiply the date 2020-01-31 by 2 \(line"),
    ("m.run / 0", r"can't divide the duration PT1H30M by 0"),
    ("m.run * (1.0 / 0.0)", r"can't multiply the duration PT1H30M by inf"),
    ("duration('P1D') - m.day", r"can't subtract the date 2020-01-31 from the duration P1D"),
    ("CASE WHEN m.rating THEN 1 END",
     r"a WHEN of CASE needs true, false or null, not 7.5; to compare a value with each WHEN, "
     r"write CASE value WHEN ... THEN ... END \(line 1, column 43\)"),
])
def test_errors(g, expr, message):
    fails(g, expr, message, {"n": 2**62})


def test_errors_in_where(g):
    # a condition with arithmetic raises at the row that fails, on either engine
    text = "MATCH (m:M) WHERE m.revenue / m.budget > 1 RETURN m.title"
    query = parse_query(text)
    for engine in ("rust", "python"):
        matcher = make_matcher(query, text, g._graph, None, engine=engine)
        with pytest.raises(ValueError, match=r"can't divide the integer 50 by 0; .* column 29"):
            make_projection(query, matcher).table(None, True)


# =============================================================================
# CASE
# =============================================================================


@pytest.mark.parametrize("expr, expected", [
    ("CASE m.budget WHEN 100 THEN 'hit' WHEN 0 THEN 'free' END", "hit"),
    ("CASE m.budget WHEN 1 THEN 'one' END", None),
    ("CASE m.budget WHEN 1 THEN 'one' ELSE 'other' END", "other"),
    ("CASE m.budget WHEN 100.0 THEN 'equal' END", "equal"),
    ("CASE m.budget WHEN 50 * 2 THEN 'equal' END", "equal"),
    # null equals nothing, not even null
    ("CASE m.missing WHEN null THEN 1 ELSE 2 END", 2),
    ("CASE WHEN m.rating > 7 THEN 'good' WHEN m.rating > 5 THEN 'ok' END", "good"),
    ("CASE WHEN m.rating > 9 THEN 'great' WHEN m.rating > 5 THEN 'ok' END", "ok"),
    ("CASE WHEN m.missing THEN 1 ELSE 0 END", 0),
    ("CASE WHEN m.missing > 1 THEN 1 END", None),
    # only the result that's chosen is computed
    ("CASE WHEN m.budget = 0 THEN m.revenue / m.budget ELSE m.revenue / 2 END", 150),
    ("CASE WHEN true THEN 1 ELSE 1 / 0 END", 1),
    ("CASE m.title WHEN 'A' THEN CASE WHEN m.rating > 7 THEN 'A+' END END", "A+"),
])
def test_case(g, expr, expected):
    assert value(g, expr) == expected


def test_case_in_where_order_and_aggregates(g):
    rows = table(g, "MATCH (m:M) WHERE CASE WHEN m.budget > 0 THEN m.revenue / m.budget > 1 "
                    "ELSE false END RETURN m.title, CASE m.title WHEN 'A' THEN 1 ELSE 2 END AS k "
                    "ORDER BY CASE WHEN m.title = 'A' THEN 1 ELSE 0 END, m.title")
    assert rows == [("C", 2), ("A", 1)]
    rows = table(g, "MATCH (m:M) RETURN sum(CASE WHEN m.rating > 5.5 THEN 1 ELSE 0 END) AS n")
    assert rows == [(2,)]


# =============================================================================
# Queries
# =============================================================================


def test_where_return_and_order_by(g):
    rows = table(g, "MATCH (m:M) WHERE m.budget > 0 AND m.revenue / m.budget >= 2 "
                    "RETURN m.title, m.revenue - m.budget AS profit ORDER BY m.revenue * -1")
    assert rows == [("A", 200), ("C", 40)]


def test_with_and_skip_limit(g):
    rows = table(g, "MATCH (m:M) WITH m.title AS t, m.revenue * 2 AS r WHERE r > 150 "
                    "RETURN t + '!' AS t, r ORDER BY r DESC SKIP 2 - 1 LIMIT $n * 2", {"n": 1})
    assert rows == [("C!", 160)]


def test_sum_and_avg_of_durations(g):
    rows = table(g, "MATCH (m:M) RETURN sum(m.run) AS s, avg(m.run) AS a, sum(m.revenue - "
                    "m.budget) AS p, avg(m.rating) AS r")
    assert rows == [(Duration(0, 1, 5400, 0), Duration(0, 0, 45900, 0), 290, 37 / 6)]
    rows = table(g, "MATCH (m:M) WHERE m.run IS NULL RETURN sum(m.run) AS s, avg(m.run) AS a")
    assert rows == [(0, None)]


@pytest.mark.parametrize("expr, message", [
    ("sum(CASE WHEN m.run IS NULL THEN 1 ELSE m.run END)",
     r"sum\(\) takes numbers or durations, not a mix of them, as 1 beside a duration"),
    ("avg(coalesce(m.run, 1.5))", r"avg\(\) takes numbers or durations, not a mix of them"),
    ("sum(m.title)", r"sum\(\) needs numbers or durations, not 'A'"),
])
def test_aggregate_errors(g, expr, message):
    with pytest.raises(ValueError, match=r"^Cypher: " + message):
        g.match(f"MATCH (m:M) RETURN {expr} AS x")


def test_column_dtypes(g):
    df = g.match("MATCH (m:M) RETURN m.revenue / m.budget AS a, m.rating * 2 AS b, "
                 "-m.revenue AS c, 2 ^ 2 AS d, toInteger(m.revenue) + 1 AS e, "
                 "toString(m.revenue) + '!' AS f, duration({days: 1}) * 2 AS h, "
                 "date('2020-01-01') + duration({days: 1}) AS i, "
                 "CASE WHEN m.rating > 6 THEN 'good' ELSE 'meh' END AS j, "
                 "CASE m.title WHEN 'A' THEN 1 ELSE 2.5 END AS k LIMIT 1")
    assert df.dtypes[1:] == [pl.Float64, pl.Int64, pl.Float64, pl.Int64, pl.String,
                             df.dtypes[6], pl.Date, pl.String, pl.Float64]
    df = g.match("MATCH (m:Nothing) RETURN avg(m.x) AS a, sum(toInteger(m.x)) AS s, "
                 "avg(duration(m.x)) AS d")
    assert df.dtypes[:2] == [pl.Float64, pl.Int64]


# =============================================================================
# Conditions the Rust search checks itself
# =============================================================================


class TestNative:
    def native(self, condition, params=None):
        text = f"MATCH (a)-[r]->(b) WHERE {condition}"
        matcher = Matcher(parse_query(text), text, ec.Graph(directed=True)._graph, params)
        (cond,) = [c for s in matcher._program[4] for step in s[4] for c in step[6]]
        return cond[0]

    @pytest.mark.parametrize("condition, expected", [
        ("a.k > 30 - 5", ("cmp", ("prop", 0, "k"), ">", 25)),
        ("a.k = -(2 * 3)", ("cmp", ("prop", 0, "k"), "=", -6)),
        ("a.k <= $n / 2", ("cmp", ("prop", 0, "k"), "<=", 2)),
        ("a.k < 2 ^ 3", ("cmp", ("prop", 0, "k"), "<", 8.0)),
        ("a.k IN [1 + 1, 'a' + 'b']", ("in", ("prop", 0, "k"), [2, "ab"])),
        ("a.name STARTS WITH 'x' + 'y'", ("text", "STARTS WITH", ("prop", 0, "name"),
                                          ("const", "xy"))),
        ("a.k = CASE WHEN true THEN 1 END", None),
        ("a.k = 1 / 0", None),
        ("a.k + 1 > 2", None),
        ("a.k > b.k * 2", None),
        ("a.k = duration('P1D') * 2", None),
    ])
    def test_forms(self, condition, expected):
        assert self.native(condition, {"n": 5}) == expected

    def test_a_folded_error_is_raised_by_the_row(self):
        g = ec.from_cypher("CREATE (:P {k: 1})-[:R]->(:P {k: 2})")
        with pytest.raises(ValueError, match=r"can't divide the integer 1 by 0"):
            g.match("MATCH (a)-->(b) WHERE a.k = 1 / 0 RETURN a")
