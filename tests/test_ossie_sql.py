"""Tests for edgecase.ossie_sql, the evaluator of the OSSIE_SQL_2026 expressions of Ossie mappings:
the semantics the specification fixes (and where they differ from Polars SQL's), each function,
the choices it leaves to an engine, and the expressions it raises for."""

import datetime as dt
from decimal import Decimal

import polars as pl
import pytest
from edgecase.ossie_sql import compile_expression

T = pl.DataFrame(
    {
        "I": [5, -5, 7, None],
        "J": [2, 2, 0, 1],
        "F": [2.5, -2.5, 0.125, None],
        "S": ["héllo", "a,b,c", None, "Abc"],
        "D": [dt.date(2015, 12, 31), dt.date(2026, 1, 7), dt.date(2026, 1, 31), None],
        "TS": [
            dt.datetime(2026, 1, 1, 23, 59, 59),
            dt.datetime(2026, 1, 2, 0, 0, 1),
            None,
            dt.datetime(2026, 3, 1),
        ],
    }
)


def reference(parts: list[str]) -> pl.Expr:
    if len(parts) != 2 or parts[0] != "T":
        raise ValueError(f"no field {'.'.join(parts)}")
    return pl.col(parts[1])


def dtype(expression: pl.Expr) -> pl.DataType:
    return T.lazy().select(expression).collect_schema().dtypes()[0]


def values(text: str) -> list:
    return T.select(x=compile_expression(text, reference, dtype))["x"].to_list()


def date(*parts: int) -> dt.date:
    return dt.date(*parts)


# =============================================================================
# The semantics the specification fixes
# =============================================================================


@pytest.mark.parametrize(
    "text, want",
    [
        # True division, and a modulo with the dividend's sign
        ("T.I / T.J", [2.5, -2.5, None, None]),
        ("T.I % T.J", [1, -1, None, None]),
        ("MOD(T.I, 3)", [2, -2, 1, None]),
        # Ties away from zero, to any number of places
        ("ROUND(T.F, 0)", [3.0, -3.0, 0.0, None]),
        ("ROUND(T.F, 2)", [2.5, -2.5, 0.13, None]),
        ("ROUND(T.I, -1)", [10, -10, 10, None]),
        ("TRUNC(T.F, 1)", [2.5, -2.5, 0.1, None]),
        # The base first
        ("LOG(2, 8)", [3.0]),
        # Null if an argument is
        ("GREATEST(T.I, T.J, 3)", [5, 3, 7, None]),
        ("LEAST(T.I, T.J)", [2, -5, 0, None]),
        # ISO 8601's day of the week, Monday 1 to Sunday 7
        ("DATE_PART('dayofweek', T.D)", [4, 3, 6, None]),
        (
            "DATE_TRUNC('week', T.D)",
            [date(2015, 12, 28), date(2026, 1, 5), date(2026, 1, 26), None],
        ),
        # The boundaries crossed
        ("DATEDIFF(year, DATE '2015-12-31', DATE '2016-01-01')", [1]),
        ("DATEDIFF(quarter, DATE '2026-03-31', DATE '2026-04-01')", [1]),
        ("DATEDIFF(month, DATE '2015-12-31', DATE '2016-01-01')", [1]),
        ("DATEDIFF(week, DATE '2026-01-04', DATE '2026-01-05')", [1]),
        ("DATEDIFF(day, T.D, DATE '2026-01-31')", [3684, 24, 0, None]),
        ("DATEDIFF(second, T.TS, TIMESTAMP '2026-01-02 00:00:00')", [1, -1, None, -5011200]),
        ("DATEDIFF(hour, T.D, T.TS)", [87719, -120, None, None]),
        # Three-valued logic
        ("T.I NOT IN (5, NULL)", [False, None, None, None]),
        ("T.I > 0 AND T.J > 1", [True, False, False, False]),
        ("T.I > 0 OR T.J > 1", [True, True, True, None]),
        ("TRUE AND NULL", [None]),
        ("T.I IS DISTINCT FROM 5", [False, True, True, True]),
        ("T.I IS NOT DISTINCT FROM NULL", [False, False, False, True]),
    ],
)
def test_specified_semantics(text, want):
    assert values(text) == want


# =============================================================================
# The functions
# =============================================================================


@pytest.mark.parametrize(
    "text, want",
    [
        ("ABS(T.I)", [5, 5, 7, None]),
        ("FLOOR(T.F)", [2.0, -3.0, 0.0, None]),
        ("CEIL(T.F)", [3.0, -2.0, 1.0, None]),
        ("CEILING(1.5)", [2.0]),
        ("SIGN(T.I)", [1, -1, 1, None]),
        ("SQRT(16)", [4.0]),
        ("POWER(T.J, 3)", [8.0, 8.0, 0.0, 1.0]),
        ("EXP(0)", [1.0]),
        ("LN(1)", [0.0]),
        ("DEGREES(PI())", [180.0]),
        ("RADIANS(180)", [3.141592653589793]),
        ("SIN(0) + COS(0) + TAN(0)", [1.0]),
        ("ASIN(1)", [1.5707963267948966]),
        ("ACOS(1) + ATAN(0)", [0.0]),
        ("ATAN2(1, 1)", [0.7853981633974483]),
    ],
)
def test_math(text, want):
    assert values(text) == want


def test_log10():
    assert values("LOG10(1000)") == [pytest.approx(3.0)]


@pytest.mark.parametrize(
    "text, want",
    [
        ("CONCAT(T.S, '!')", ["héllo!", "a,b,c!", None, "Abc!"]),
        ("T.S || '!'", ["héllo!", "a,b,c!", None, "Abc!"]),
        ("LENGTH(T.S)", [5, 5, None, 3]),
        ("LOWER(T.S)", ["héllo", "a,b,c", None, "abc"]),
        ("UPPER(T.S)", ["HÉLLO", "A,B,C", None, "ABC"]),
        ("TRIM('  a  ')", ["a"]),
        ("LTRIM('  a  ')", ["a  "]),
        ("RTRIM('  a  ')", ["  a"]),
        ("LEFT(T.S, 2)", ["hé", "a,", None, "Ab"]),
        ("RIGHT(T.S, 2)", ["lo", ",c", None, "bc"]),
        # Characters, not bytes, counted from 1, and a start before 1 shortens the text
        ("SUBSTRING(T.S, 3)", ["llo", "b,c", None, "c"]),
        ("SUBSTRING(T.S, 0, 2)", ["h", "a", None, "A"]),
        ("POSITION('l' IN T.S)", [3, 0, None, 0]),
        ("CHARINDEX('b', T.S)", [0, 3, None, 2]),
        ("REPLACE(T.S, ',', ';')", ["héllo", "a;b;c", None, "Abc"]),
        ("SPLIT_PART(T.S, ',', 2)", ["", "b", None, ""]),
        ("SPLIT_PART(T.S, ',', -1)", ["héllo", "c", None, "Abc"]),
        ("CONTAINS(T.S, 'b')", [False, True, None, True]),
        ("STARTSWITH(T.S, 'a')", [False, True, None, False]),
        ("ENDSWITH(T.S, 'c')", [False, True, None, True]),
        ("T.S LIKE 'a_b%'", [False, True, None, False]),
        # A pattern's other characters are literal
        ("T.S LIKE 'a.b%'", [False, False, None, False]),
        ("T.S NOT LIKE '%c'", [True, False, None, False]),
        ("T.S ILIKE 'a%'", [False, True, None, True]),
        ("REGEXP_LIKE(T.S, 'b')", [False, True, None, True]),
        ("REGEXP_EXTRACT(T.S, '[a-z]+')", ["h", "a", None, "bc"]),
        (
            "REGEXP_REPLACE(T.S, '([a-z])', '<\\1>')",
            ["<h>é<l><l><o>", "<a>,<b>,<c>", None, "A<b><c>"],
        ),
        ("REGEXP_COUNT(T.S, 'l')", [2, 0, None, 0]),
    ],
)
def test_text(text, want):
    assert values(text) == want


@pytest.mark.parametrize(
    "text, want",
    [
        ("YEAR(T.D)", [2015, 2026, 2026, None]),
        ("QUARTER(T.D)", [4, 1, 1, None]),
        ("MONTH(T.D)", [12, 1, 1, None]),
        ("DAY(T.D)", [31, 7, 31, None]),
        ("DAYOFYEAR(T.D)", [365, 7, 31, None]),
        ("HOUR(T.TS)", [23, 0, None, 0]),
        ("MINUTE(T.TS)", [59, 0, None, 0]),
        ("SECOND(T.TS)", [59, 1, None, 0]),
        ("EXTRACT(YEAR FROM T.D)", [2015, 2026, 2026, None]),
        ("DATE_PART(month, T.D)", [12, 1, 1, None]),
        ("DATE_TRUNC(year, T.D)", [date(2015, 1, 1), date(2026, 1, 1), date(2026, 1, 1), None]),
        (
            "DATE_TRUNC('month', T.TS)",
            [dt.datetime(2026, 1, 1), dt.datetime(2026, 1, 1), None, dt.datetime(2026, 3, 1)],
        ),
        # The end of a shorter month
        ("DATEADD(month, 1, T.D)", [date(2016, 1, 31), date(2026, 2, 7), date(2026, 2, 28), None]),
        (
            "DATEADD('year', -1, T.D)",
            [date(2014, 12, 31), date(2025, 1, 7), date(2025, 1, 31), None],
        ),
        ("DATEADD(day, T.J, T.D)", [date(2016, 1, 2), date(2026, 1, 9), date(2026, 1, 31), None]),
        # A date with hours is a timestamp
        (
            "DATEADD(hour, 3, T.D)",
            [
                dt.datetime(2015, 12, 31, 3),
                dt.datetime(2026, 1, 7, 3),
                dt.datetime(2026, 1, 31, 3),
                None,
            ],
        ),
        ("TO_DATE('2026-02-03')", [date(2026, 2, 3)]),
        ("TO_TIMESTAMP('2026-02-03 04:05:06')", [dt.datetime(2026, 2, 3, 4, 5, 6)]),
        ("DATE '2026-02-03'", [date(2026, 2, 3)]),
        ("TIME '04:05:06'", [dt.time(4, 5, 6)]),
        ("TIMESTAMP '2026-02-03 04:05:06'", [dt.datetime(2026, 2, 3, 4, 5, 6)]),
    ],
)
def test_dates(text, want):
    assert values(text) == want


@pytest.mark.parametrize(
    "text, want",
    [
        ("IF(T.I > 0, 'pos', 'neg')", ["pos", "neg", "pos", "neg"]),
        ("IFF(T.I > 0, 1, 0)", [1, 0, 1, 0]),
        ("COALESCE(T.S, 'none')", ["héllo", "a,b,c", "none", "Abc"]),
        ("IFNULL(T.S, 'none')", ["héllo", "a,b,c", "none", "Abc"]),
        ("NVL(T.I, 0)", [5, -5, 7, 0]),
        ("NVL2(T.I, 'has', 'null')", ["has", "has", "has", "null"]),
        ("ZEROIFNULL(T.I)", [5, -5, 7, 0]),
        ("NULLIFZERO(T.J)", [2, 2, None, 1]),
        ("NULLIF(T.J, 2)", [None, None, 0, 1]),
        ("CASE T.J WHEN 2 THEN 'two' WHEN 0 THEN 'zero' END", ["two", "two", "zero", None]),
        (
            "CASE WHEN T.I > 5 THEN 'big' WHEN T.I > 0 THEN 'small' ELSE 'other' END",
            ["small", "other", "big", "other"],
        ),
        ("T.I BETWEEN 0 AND 6", [True, False, False, None]),
        ("T.I NOT BETWEEN 0 AND 6", [False, True, True, None]),
        ("T.I IN (5, 7)", [True, False, True, None]),
        ("T.S IS NULL", [False, False, True, False]),
        ("T.S IS NOT NULL", [True, True, False, True]),
        ("NOT T.I > 0", [False, True, False, None]),
        ("T.I <> 5", [False, True, True, None]),
        ("T.I == 5", [True, False, False, None]),
        # A value with a filter is null where the filter doesn't hold
        ("T.I WHERE ( T.J = 2 )", [5, -5, None, None]),
    ],
)
def test_conditions(text, want):
    assert values(text) == want


@pytest.mark.parametrize(
    "text, want",
    [
        ("CAST(T.I AS VARCHAR)", ["5", "-5", "7", None]),
        # Half away from zero
        ("CAST(T.F AS INTEGER)", [3, -3, 0, None]),
        ("CAST(T.I AS FLOAT)", [5.0, -5.0, 7.0, None]),
        ("CAST('1.5' AS DOUBLE)", [1.5]),
        ("CAST(T.F AS DECIMAL(10, 2))", [Decimal("2.50"), Decimal("-2.50"), Decimal("0.12"), None]),
        ("CAST(T.J AS BOOLEAN)", [True, True, False, True]),
        ("CAST('TRUE' AS BOOLEAN)", [True]),
        ("TRY_CAST('maybe' AS BOOLEAN)", [None]),
        ("TRY_CAST(T.S AS INTEGER)", [None, None, None, None]),
        ("CAST('2026-02-03' AS DATE)", [date(2026, 2, 3)]),
        ("CAST(T.TS AS DATE)", [date(2026, 1, 1), date(2026, 1, 2), None, date(2026, 3, 1)]),
        (
            "CAST(T.TS AS TIME)",
            [dt.time(23, 59, 59), dt.time(0, 0, 1), None, dt.time(0, 0)],
        ),
        (
            "CAST('2024-01-15T10:30:00.5' AS TIMESTAMP)",
            [dt.datetime(2024, 1, 15, 10, 30, 0, 500000)],
        ),
        ("CAST('10:30:00' AS TIME)", [dt.time(10, 30)]),
    ],
)
def test_casts(text, want):
    assert values(text) == want


def test_a_strict_cast_raises():
    with pytest.raises(pl.exceptions.InvalidOperationError):
        values("CAST(T.S AS INTEGER)")


# =============================================================================
# The engine's choices, and the grammar
# =============================================================================


@pytest.mark.parametrize(
    "text, want",
    [
        # Null for a division or modulo by zero
        ("T.I / 0", [None, None, None, None]),
        ("MOD(7, 0)", [None]),
        # Doubles for fractions and exponents, integers otherwise
        ("1e3", [1000.0]),
        (".5 + 1", [1.5]),
        ("- 2.5", [-2.5]),
        ("-T.F", [-2.5, 2.5, -0.125, None]),
        ("2 * 3 + 4", [10]),
        ("2 * (3 + 4)", [14]),
        ("10 - 2 - 3", [5]),
        # Names in any case unless quoted, and comments
        ('T."I" + 1', [6, -4, 8, None]),
        ("t.i -- a comment", [5, -5, 7, None]),
        ("T.I /* a comment */ + 1", [6, -4, 8, None]),
        ("abs(T.I) where t.j = 2", [5, 5, None, None]),
        ("'it''s'", ["it's"]),
        ("NULL", [None]),
    ],
)
def test_engine_choices_and_grammar(text, want):
    assert values(text) == want


def test_current_date_and_time():
    today = dt.date.today()
    assert values("CURRENT_DATE")[0] in (today, today + dt.timedelta(days=1))
    assert isinstance(values("CURRENT_TIMESTAMP()")[0], dt.datetime)
    assert isinstance(values("CURRENT_TIME")[0], dt.time)


def test_references_are_normalized():
    seen = []

    def record(parts):
        seen.append(parts)
        return pl.lit(1)

    compile_expression('a.b + "a"."b" + "A b".C$1', record, dtype)
    assert seen == [["A", "B"], ["a", "b"], ["A b", "C$1"]]


@pytest.mark.parametrize(
    "text, match",
    [
        ("  ", "an expression must be non-empty text"),
        ("'abc", "a string at character 1 isn't closed"),
        ('"abc', "a quoted identifier at character 1 isn't closed"),
        ("/* x", "a comment at character 1 isn't closed"),
        ("T.I ? 1", "'\\?' at character 5 isn't part of OSSIE_SQL_2026"),
        ("SUM(T.I)", "SUM\\(\\) is an aggregate function, and an expression of a row can't"),
        ("ROW_NUMBER()", "ROW_NUMBER\\(\\) is a window function"),
        ("ABS(T.I) OVER (PARTITION BY T.J)", "ABS\\(\\) OVER \\(...\\) is a window"),
        ("TO_CHAR(T.D, 'YYYY')", "TO_CHAR\\(\\) is experimental in OSSIE_SQL_2026"),
        ("TO_DATE('x', 'YYYY')", "TO_DATE\\(\\) with a format string is experimental"),
        ("EXISTS_IN(T.I)", "EXISTS_IN\\(\\) filters by the rows of another dataset"),
        ("FOO(1)", "FOO\\(\\) isn't a function of OSSIE_SQL_2026"),
        ("ABS(1, 2)", "ABS\\(\\) takes 1 argument, but is given 2"),
        ("SUBSTRING('a')", "SUBSTRING\\(\\) takes 2 to 3 arguments, but is given 1"),
        ("CONCAT()", "CONCAT\\(\\) takes 1 or more arguments, but is given 0"),
        ("PI(1)", "PI\\(\\) takes 0 arguments, but is given 1"),
        ("CAST(T.I AS BLOB)", "BLOB isn't a type that CAST converts to: VARCHAR, STRING"),
        ("CAST(T.I AS DECIMAL(x))", "expected the size of DECIMAL, but found 'x' at character 21"),
        ("DATE 'x'", "DATE 'x' isn't a date in ISO 8601 form"),
        ("DATEADD(fortnight, 1, T.D)", "expected a part of a date or time for DATEADD \\(year"),
        ("9223372036854775808", "9223372036854775808 is too large for a 64-bit integer"),
        ("T.I +", "expected a value, but found the end"),
        ("(1", "expected \\) to close the parenthesis, but found the end"),
        ("T.I T.J", "expected the end of the expression, but found 'T' at character 5"),
        ("T.S LIKE T.S", "LIKE and ILIKE take a pattern that's a literal string"),
        ("ROUND(T.F, T.I)", "ROUND\\(\\) takes a number of decimal places that's a literal"),
        ("T. 1", "expected a name after '.', but found '1' at character 4"),
        ("T.I IS 5", "expected NULL or DISTINCT FROM after IS, but found '5'"),
        ("AND", "expected a value, but found 'AND' at character 1"),
        ("1 WHERE", "expected a value, but found the end"),
        ("U.I", "no field U.I"),
    ],
)
def test_errors(text, match):
    with pytest.raises(ValueError, match=match):
        compile_expression(text, reference, dtype)
