"""The expressions of an Ossie mapping as Polars expressions: OSSIE_SQL_2026, the SQL of the
Apache Ossie specification, without the parts that aggregate rows.

`compile_expression()` reads an expression of a row (a column, a computed value, or a value with
a filter, `DATASET.FIELD WHERE ( predicate )`) and gives the Polars expression that evaluates it,
with the semantics the specification fixes where Polars SQL's differ:

- `/` is true division (`5 / 2` is `2.5`), and `%` and `MOD()` take the sign of the dividend
  (`-5 % 2` is `-1`).
- `ROUND()` breaks ties away from zero (`ROUND(2.5, 0)` is `3`).
- `LOG(base, x)` takes the base first.
- `GREATEST()` and `LEAST()` are null if an argument is.
- `DAYOFWEEK` is ISO 8601's: Monday is `1` and Sunday `7`.
- `DATEDIFF()` counts the boundaries crossed (a year from 31 December to 1 January).

Where the specification leaves a result to the engine, this one gives:

- A number with a fraction or an exponent (`2.5`, `1e3`) is a double, not a decimal.
- Dividing by zero, or taking a modulo of zero, gives null.
- `CONCAT()` and `||` give null if an argument is, as standard SQL's `||` does.
- `LIKE` and `ILIKE` take a literal pattern, and `REGEXP_LIKE()` is true if the pattern matches
  a part of the text, not only the whole of it.
- Regular expressions are those of Rust's `regex` crate (Polars'), and a replacement refers to a
  group as `\\1`.
- `SPLIT_PART()` is `''` for a part that isn't there, and counts a negative part from the end.
- `CAST()` to an integer rounds a fraction half away from zero, and to a boolean reads the
  strings `'true'` and `'false'` (in any case) and a number as true unless it's zero.
- `CURRENT_DATE`, `CURRENT_TIME` and `CURRENT_TIMESTAMP` are the local date and time when the
  expression is read.
- `==`, which the specification's example mappings write, is read as `=`.

Aggregate and window functions, `EXISTS_IN()`, and the experimental forms with a format string
(`TO_CHAR()`, and `TO_DATE()` and `TO_TIMESTAMP()` with two arguments) raise a `ValueError`, as
does an expression that isn't OSSIE_SQL_2026. Identifiers are normalized as the specification
has them: a regular one upper-cased, a quoted one as written; function names and keywords match
in any case. This module imports nothing from the rest of EdgeCase.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from typing import Any, Callable, NamedTuple, Optional

import polars as pl

_TOKEN = re.compile(
    r"""(?P<space>\s+|--[^\n]*|/\*.*?\*/)
    |(?P<string>'(?:[^']|'')*')
    |(?P<number>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)
    |(?P<quoted>"(?:[^"]|"")+")
    |(?P<name>[A-Za-z_][A-Za-z0-9_$]*)
    |(?P<op>\|\||==|<>|!=|<=|>=|[=<>+\-*/%(),.])""",
    re.S | re.X,
)

# The words a name can't be, since the grammar has them
_KEYWORDS = frozenset(
    "AND OR NOT IS NULL TRUE FALSE IN BETWEEN LIKE ILIKE CASE WHEN THEN ELSE END DISTINCT FROM "
    "AS WHERE OVER".split()
)

_AGGREGATES = frozenset(
    "AGG APPROX_COUNT_DISTINCT APPROX_PERCENTILE AVG COUNT COUNT_IF MAX MEDIAN METRIC MIN "
    "PERCENTILE_CONT PERCENTILE_DISC STDDEV STDDEV_POP STDDEV_SAMP SUM VAR_POP VAR_SAMP "
    "VARIANCE".split()
)

_WINDOWS = frozenset(
    "CUME_DIST DENSE_RANK FIRST_VALUE LAG LAST_VALUE LEAD NTH_VALUE NTILE PERCENT_RANK RANK "
    "ROW_NUMBER".split()
)

# The characters of a regular expression that a literal one escapes (Rust's `regex` escapes)
_REGEX_META = frozenset("\\.+*?()|[]{}^$#&-~")

# The parts of a date or time that EXTRACT() and DATE_PART() read
_PARTS: dict[str, Callable[[pl.Expr], pl.Expr]] = {
    "YEAR": lambda e: e.dt.year(),
    "QUARTER": lambda e: e.dt.quarter(),
    "MONTH": lambda e: e.dt.month(),
    "WEEK": lambda e: e.dt.week(),
    "DAY": lambda e: e.dt.day(),
    "DAYOFWEEK": lambda e: e.dt.weekday(),
    "DAYOFYEAR": lambda e: e.dt.ordinal_day(),
    "HOUR": lambda e: e.dt.hour(),
    "MINUTE": lambda e: e.dt.minute(),
    "SECOND": lambda e: e.dt.second(),
    "MILLISECOND": lambda e: e.dt.millisecond(),
}

# The parts that DATE_TRUNC(), DATEADD() and DATEDIFF() take, as Polars durations
_UNITS = {
    "YEAR": "y",
    "QUARTER": "q",
    "MONTH": "mo",
    "WEEK": "w",
    "DAY": "d",
    "HOUR": "h",
    "MINUTE": "m",
    "SECOND": "s",
}

_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S%.f"


class _Token(NamedTuple):
    kind: str  # string, number, quoted, name, op or end
    text: str
    at: int
    value: Any


def _tokens(text: str, pattern: re.Pattern = _TOKEN) -> list[_Token]:
    out, at = [], 0
    while at < len(text):
        found = pattern.match(text, at)
        if found is None or (text.startswith("/*", at) and found.lastgroup != "space"):
            what = {"'": "a string", '"': "a quoted identifier", "/": "a comment"}.get(text[at])
            if what is not None:
                raise ValueError(f"{what} at character {at + 1} isn't closed")
            raise ValueError(f"{text[at]!r} at character {at + 1} isn't part of OSSIE_SQL_2026")
        kind, token = found.lastgroup, found.group()
        if kind == "string":
            out.append(_Token(kind, token, at, token[1:-1].replace("''", "'")))
        elif kind == "number":
            exact = not any(c in token for c in ".eE")
            out.append(_Token(kind, token, at, int(token) if exact else float(token)))
        elif kind == "quoted":
            out.append(_Token(kind, token, at, token[1:-1].replace('""', '"')))
        elif kind in ("name", "op"):
            out.append(_Token(kind, token, at, token.upper()))
        at = found.end()
    out.append(_Token("end", "", len(text), None))
    return out


_NOT_LITERAL = object()


class _Term(NamedTuple):
    """A parsed expression: its Polars expression and, for a literal, its value."""

    expr: pl.Expr
    literal: Any = _NOT_LITERAL


def _literal(value: Any, dtype: Optional[pl.DataType] = None) -> _Term:
    return _Term(pl.lit(value, dtype=dtype), value)


class _Parser:
    def __init__(
        self,
        text: str,
        reference: Callable[[list[str]], pl.Expr],
        dtype: Callable[[pl.Expr], pl.DataType],
    ):
        self.tokens = _tokens(text)
        self.at = 0
        self.reference = reference
        self.dtype_of = dtype
        self.now = dt.datetime.now()

    # -- tokens ---------------------------------------------------------------------------

    def peek(self, ahead: int = 0) -> _Token:
        return self.tokens[min(self.at + ahead, len(self.tokens) - 1)]

    def advance(self) -> _Token:
        token = self.peek()
        self.at += 1
        return token

    def keyword(self, *words: str, ahead: int = 0) -> bool:
        token = self.peek(ahead)
        return token.kind == "name" and token.value in words

    def accept(self, word: str) -> bool:
        if self.keyword(word):
            self.advance()
            return True
        return False

    def is_op(self, op: str, ahead: int = 0) -> bool:
        token = self.peek(ahead)
        return token.kind == "op" and token.value == op

    def accept_op(self, op: str) -> bool:
        if self.is_op(op):
            self.advance()
            return True
        return False

    def expect(self, word: str, after: str) -> None:
        if not (self.accept_op(word) if not word[0].isalpha() else self.accept(word)):
            raise self.error(f"expected {word} {after}")

    def error(self, message: str) -> ValueError:
        token = self.peek()
        found = "the end" if token.kind == "end" else repr(token.text)
        where = "" if token.kind == "end" else f" at character {token.at + 1}"
        return ValueError(f"{message}, but found {found}{where}")

    def dtype(self, term: _Term) -> pl.DataType:
        return self.dtype_of(term.expr)

    # -- the grammar, from the loosest binding to the tightest -------------------------------

    def parse(self) -> pl.Expr:
        value = self.expression()
        if self.accept("WHERE"):
            value = _Term(pl.when(self.expression().expr).then(value.expr))
        if self.peek().kind != "end":
            raise self.error("expected the end of the expression")
        return value.expr

    def expression(self) -> _Term:
        left = self.conjunction()
        while self.accept("OR"):
            left = _Term(left.expr | self.conjunction().expr)
        return left

    def conjunction(self) -> _Term:
        left = self.negation()
        while self.accept("AND"):
            left = _Term(left.expr & self.negation().expr)
        return left

    def negation(self) -> _Term:
        if self.accept("NOT"):
            return _Term(~self.negation().expr)
        return self.comparison()

    def comparison(self) -> _Term:
        left = self.concatenation()
        token = self.peek()
        if token.kind == "op" and token.value in _COMPARISONS:
            self.advance()
            return _Term(_COMPARISONS[token.value](left.expr, self.concatenation().expr))
        if self.accept("IS"):
            negated = self.accept("NOT")
            if self.accept("NULL"):
                return _Term(left.expr.is_not_null() if negated else left.expr.is_null())
            if self.accept("DISTINCT"):
                self.expect("FROM", "after IS DISTINCT")
                same = left.expr.eq_missing(self.concatenation().expr)
                return _Term(same if negated else ~same)
            raise self.error("expected NULL or DISTINCT FROM after IS")
        negated = self.keyword("NOT") and self.keyword("BETWEEN", "IN", "LIKE", "ILIKE", ahead=1)
        if negated:
            self.advance()
        if self.accept("BETWEEN"):
            low = self.concatenation()
            self.expect("AND", "between the bounds of BETWEEN")
            high = self.concatenation()
            found = (left.expr >= low.expr) & (left.expr <= high.expr)
        elif self.accept("IN"):
            self.expect("(", "after IN")
            items = [self.expression()]
            while self.accept_op(","):
                items.append(self.expression())
            self.expect(")", "after the list of IN")
            found = left.expr == items[0].expr
            for item in items[1:]:
                found = found | (left.expr == item.expr)
        elif self.keyword("LIKE", "ILIKE"):
            insensitive = self.advance().value == "ILIKE"
            pattern = self.concatenation()
            if pattern.literal is None:
                found = pl.lit(None, dtype=pl.Boolean)
            elif isinstance(pattern.literal, str):
                found = left.expr.str.contains(_like(pattern.literal, insensitive))
            else:
                raise ValueError("LIKE and ILIKE take a pattern that's a literal string")
        else:
            if negated:
                raise self.error("expected BETWEEN, IN, LIKE or ILIKE after NOT")
            return left
        return _Term(~found if negated else found)

    def concatenation(self) -> _Term:
        left = self.additive()
        parts = [left.expr]
        while self.accept_op("||"):
            parts.append(self.additive().expr)
        if len(parts) == 1:
            return left
        return _Term(pl.concat_str([part.cast(pl.String) for part in parts]))

    def additive(self) -> _Term:
        left = self.multiplicative()
        while self.is_op("+") or self.is_op("-"):
            plus = self.advance().value == "+"
            right = self.multiplicative()
            left = _Term(left.expr + right.expr if plus else left.expr - right.expr)
        return left

    def multiplicative(self) -> _Term:
        left = self.unary()
        while self.is_op("*") or self.is_op("/") or self.is_op("%"):
            op = self.advance().value
            right = self.unary().expr
            if op == "*":
                left = _Term(left.expr * right)
            elif op == "/":
                left = _Term(_divide(left.expr, right))
            else:
                left = _Term(_modulo(left.expr, right))
        return left

    def unary(self) -> _Term:
        if self.accept_op("-"):
            term = self.unary()
            if _is_number(term.literal):
                return _literal(
                    -term.literal, pl.Int64 if isinstance(term.literal, int) else pl.Float64
                )
            return _Term(-term.expr)
        if self.accept_op("+"):
            return self.unary()
        return self.primary()

    def primary(self) -> _Term:
        token = self.advance()
        if token.kind == "number":
            if isinstance(token.value, float):
                return _literal(token.value, pl.Float64)
            if token.value >= 2**63:
                raise ValueError(f"{token.text} is too large for a 64-bit integer")
            return _literal(token.value, pl.Int64)
        if token.kind == "string":
            return _literal(token.value, pl.String)
        if token.kind == "op" and token.value == "(":
            term = self.expression()
            self.expect(")", "to close the parenthesis")
            return term
        if token.kind == "quoted":
            return self.reference_from(token)
        if token.kind != "name":
            self.at -= 1
            raise self.error("expected a value")
        word = token.value
        if word in ("TRUE", "FALSE"):
            return _literal(word == "TRUE", pl.Boolean)
        if word == "NULL":
            return _literal(None)
        if word == "CASE":
            return self.case()
        if word in ("DATE", "TIME", "TIMESTAMP", "TIMESTAMP_NTZ") and self.peek().kind == "string":
            return self.typed_literal(word, self.advance())
        if word in ("CURRENT_DATE", "CURRENT_TIME", "CURRENT_TIMESTAMP") and not self.is_op("."):
            if self.accept_op("("):
                self.expect(")", f"after {word}(")
            value = {"CURRENT_DATE": self.now.date(), "CURRENT_TIME": self.now.time()}
            return _literal(value.get(word, self.now))
        if self.is_op("("):
            return self.call(token)
        if word in _KEYWORDS:
            self.at -= 1
            raise self.error("expected a value")
        return self.reference_from(token)

    def reference_from(self, token: _Token) -> _Term:
        parts = [token.value]
        while self.accept_op("."):
            part = self.advance()
            if part.kind not in ("name", "quoted"):
                self.at -= 1
                raise self.error("expected a name after '.'")
            parts.append(part.value)
        return _Term(self.reference(parts))

    def typed_literal(self, word: str, token: _Token) -> _Term:
        try:
            if word == "DATE":
                return _literal(dt.date.fromisoformat(token.value), pl.Date)
            if word == "TIME":
                return _literal(dt.time.fromisoformat(token.value), pl.Time)
            return _literal(dt.datetime.fromisoformat(token.value), pl.Datetime("us"))
        except ValueError:
            raise ValueError(
                f"{word} {token.text} isn't a {word.lower().replace('_', ' ')} in ISO 8601 form"
            ) from None

    def case(self) -> _Term:
        subject = None if self.keyword("WHEN") else self.expression()
        chain: Any = None
        while self.accept("WHEN"):
            condition = self.expression().expr
            self.expect("THEN", "after the condition of WHEN")
            value = self.expression().expr
            if subject is not None:
                condition = subject.expr == condition
            chain = (pl.when if chain is None else chain.when)(condition).then(value)
        if chain is None:
            raise self.error("expected WHEN in CASE")
        if self.accept("ELSE"):
            chain = chain.otherwise(self.expression().expr)
        self.expect("END", "to close CASE")
        return _Term(chain)

    def call(self, token: _Token) -> _Term:
        name = token.value
        self.advance()  # (
        if name in _AGGREGATES:
            raise ValueError(
                f"{name}() is an aggregate function, and an expression of a row can't aggregate"
            )
        if name in _WINDOWS:
            raise ValueError(
                f"{name}() is a window function, and an expression of a row can't read others"
            )
        if name == "TO_CHAR":
            raise ValueError("TO_CHAR() is experimental in OSSIE_SQL_2026")
        if name == "EXISTS_IN":
            raise ValueError(
                "EXISTS_IN() filters by the rows of another dataset, which an "
                "expression of a row can't read"
            )
        if name in ("CAST", "TRY_CAST"):
            value = self.expression()
            self.expect("AS", f"after the value of {name}")
            target = self.type_name()
            self.expect(")", f"to close {name}")
            return _Term(_cast(self, value, target, strict=name == "CAST"))
        if name == "EXTRACT":
            part = self.part("EXTRACT", _PARTS)
            self.expect("FROM", "after the part of EXTRACT")
            value = self.expression()
            self.expect(")", "to close EXTRACT")
            return _Term(_PARTS[part](value.expr).cast(pl.Int64))
        if name == "POSITION":
            needle = self.concatenation()
            self.expect("IN", "after the text POSITION looks for")
            haystack = self.expression()
            self.expect(")", "to close POSITION")
            return _Term(_position(needle.expr, haystack.expr))
        args: list[Any] = []
        if name in ("DATE_PART", "DATE_TRUNC", "DATEADD", "DATEDIFF"):
            args.append(self.part(name, _PARTS if name == "DATE_PART" else _UNITS))
            self.expect(",", f"after the part of {name}")
        if not (not args and self.accept_op(")")):
            args.append(self.expression())
            while self.accept_op(","):
                args.append(self.expression())
            self.expect(")", f"after the arguments of {name}")
        if self.keyword("OVER"):
            raise ValueError(
                f"{name}() OVER (...) is a window, and an expression of a row can't read others"
            )
        if name in ("TO_DATE", "TO_TIMESTAMP") and len(args) == 2:
            raise ValueError(
                f"{name}() with a format string is experimental in OSSIE_SQL_2026; "
                "with one argument, it reads an ISO 8601 date or time"
            )
        if name not in _FUNCTIONS:
            raise ValueError(f"{name}() isn't a function of OSSIE_SQL_2026")
        low, high, build = _FUNCTIONS[name]
        if not low <= len(args) <= high:
            takes = (
                str(low) if low == high else f"{low} or more" if high > 99 else f"{low} to {high}"
            )
            raise ValueError(
                f"{name}() takes {takes} argument{'' if takes == '1' else 's'}, "
                f"but is given {len(args)}"
            )
        return _Term(build(self, args))

    def part(self, function: str, parts: dict) -> str:
        """The part of a date that a function's first argument names, as a name (`month`) or
        a string (`'month'`)."""
        token = self.advance()
        if token.kind not in ("name", "string") or str(token.value).upper() not in parts:
            self.at -= 1
            raise self.error(
                f"expected a part of a date or time for {function} "
                f"({', '.join(p.lower() for p in parts)})"
            )
        return str(token.value).upper()

    def type_name(self) -> tuple:
        token = self.advance()
        word = token.value if token.kind == "name" else None
        sizes = []
        if self.accept_op("("):
            while True:
                size = self.advance()
                if size.kind != "number" or not isinstance(size.value, int):
                    self.at -= 1
                    raise self.error(f"expected the size of {word}")
                sizes.append(size.value)
                if not self.accept_op(","):
                    break
            self.expect(")", f"after the size of {word}")
        if word in ("VARCHAR", "STRING"):
            return ("string",)
        if word in ("INTEGER", "INT", "BIGINT"):
            return ("integer",)
        if word in ("DECIMAL", "NUMERIC"):
            precision, scale = (sizes + [38, 0][len(sizes) :])[:2]
            return "decimal", precision, scale
        if word in ("FLOAT", "DOUBLE"):
            return ("float",)
        if word in ("BOOLEAN", "DATE", "TIME", "TIMESTAMP", "TIMESTAMP_NTZ"):
            return (word.lower().replace("_ntz", ""),)
        raise ValueError(
            f"{token.text or 'the end'} isn't a type that CAST converts to: VARCHAR, STRING, "
            "INTEGER, INT, BIGINT, DECIMAL, NUMERIC, FLOAT, DOUBLE, BOOLEAN, DATE, TIMESTAMP, "
            "TIMESTAMP_NTZ or TIME"
        )


_COMPARISONS: dict[str, Callable[[pl.Expr, pl.Expr], pl.Expr]] = {
    "=": lambda a, b: a == b,
    "==": lambda a, b: a == b,
    "<>": lambda a, b: a != b,
    "!=": lambda a, b: a != b,
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _like(pattern: str, insensitive: bool) -> str:
    """The regular expression of a `LIKE` pattern, matching the whole of a text."""
    out = []
    for char in pattern:
        if char == "%":
            out.append(".*")
        elif char == "_":
            out.append(".")
        else:
            out.append("\\" + char if char in _REGEX_META else char)
    return ("(?si)" if insensitive else "(?s)") + "^" + "".join(out) + "$"


def _divide(a: pl.Expr, b: pl.Expr) -> pl.Expr:
    return pl.when(b != 0).then(a / b)


def _modulo(a: pl.Expr, b: pl.Expr) -> pl.Expr:
    # Polars' remainder takes the sign of the divisor; SQL's takes the dividend's
    floored = a % b
    return pl.when(b != 0).then(
        pl.when((floored != 0) & ((floored < 0) != (a < 0))).then(floored - b).otherwise(floored)
    )


def _integer_literal(term: _Term, function: str, what: str) -> int:
    if not isinstance(term.literal, int) or isinstance(term.literal, bool):
        raise ValueError(f"{function}() takes {what} that's a literal integer")
    return term.literal


def _string_literal(term: _Term, function: str, what: str) -> Optional[str]:
    if term.literal is not None and not isinstance(term.literal, str):
        raise ValueError(f"{function}() takes {what} that's a literal string")
    return term.literal


def _toward_zero(e: pl.Expr) -> pl.Expr:
    return pl.when(e >= 0).then(e.floor()).otherwise(e.ceil())


def _round(p: _Parser, args: list[_Term], truncate: bool = False) -> pl.Expr:
    function = "TRUNC" if truncate else "ROUND"
    places = (
        _integer_literal(args[1], function, "a number of decimal places") if len(args) > 1 else 0
    )
    x, dtype = args[0].expr, p.dtype(args[0])
    if dtype.is_integer():
        if places >= 0:
            return x
        factor = 10**-places
        size = x.abs() if truncate else x.abs() + factor // 2
        return x.sign() * (size // factor) * factor
    if not truncate and places >= 0:
        return x.round(places, mode="half_away_from_zero")
    if not truncate:
        factor = 10**-places
        return (x / factor).round(0, mode="half_away_from_zero") * factor
    if places >= 0:
        factor = 10**places
        return _toward_zero(x * factor) / factor
    factor = 10**-places
    return _toward_zero(x / factor) * factor


def _all_given(exprs: list[pl.Expr], value: pl.Expr) -> pl.Expr:
    return pl.when(pl.all_horizontal([e.is_not_null() for e in exprs])).then(value)


def _position(needle: pl.Expr, haystack: pl.Expr) -> pl.Expr:
    """The position of `needle` in `haystack`, from 1, or 0 if it isn't there."""
    before = haystack.str.split(needle).list.first().str.len_chars().cast(pl.Int64) + 1
    return _all_given(
        [needle, haystack],
        pl.when(needle == "")
        .then(pl.lit(1, dtype=pl.Int64))
        .when(haystack.str.contains(needle, literal=True))
        .then(before)
        .otherwise(pl.lit(0, dtype=pl.Int64)),
    )


def _non_negative(e: pl.Expr) -> pl.Expr:
    return pl.when(e < 0).then(pl.lit(0, dtype=pl.Int64)).otherwise(e)


def _substring(p: _Parser, args: list[_Term]) -> pl.Expr:
    text, start = args[0].expr, args[1].expr.cast(pl.Int64)
    # A start before the first character shortens the length by as many, as in standard SQL
    first = pl.when(start < 1).then(pl.lit(1, dtype=pl.Int64)).otherwise(start)
    if len(args) == 2:
        return text.str.slice(first - 1)
    end = start + args[2].expr.cast(pl.Int64)
    return text.str.slice(first - 1, _non_negative(end - first))


def _split_part(p: _Parser, args: list[_Term]) -> pl.Expr:
    text, delimiter, part = args[0].expr, args[1].expr, args[2].expr.cast(pl.Int64)
    index = pl.when(part > 0).then(part - 1).when(part < 0).then(part)
    parts = (
        pl.when(delimiter == "").then(pl.concat_list([text])).otherwise(text.str.split(delimiter))
    )
    return _all_given(
        [text, delimiter, part], parts.list.get(index, null_on_oob=True).fill_null("")
    )


def _replace(p: _Parser, args: list[_Term]) -> pl.Expr:
    old = _string_literal(args[1], "REPLACE", "a text to replace")
    if old is None:
        return pl.lit(None, dtype=pl.String)
    if old == "":
        return args[0].expr
    return args[0].expr.str.replace_all(old, args[2].expr, literal=True)


def _pattern(term: _Term, function: str) -> Optional[str]:
    return _string_literal(term, function, "a pattern")


def _regexp(p: _Parser, args: list[_Term], function: str) -> pl.Expr:
    text = args[0].expr
    pattern = _pattern(args[1], function)
    if pattern is None:
        return pl.lit(None)
    if function == "REGEXP_LIKE":
        return text.str.contains(pattern)
    if function == "REGEXP_EXTRACT":
        return text.str.extract(pattern, 0)
    if function == "REGEXP_COUNT":
        return text.str.count_matches(pattern).cast(pl.Int64)
    replacement = _string_literal(args[2], function, "a replacement")
    if replacement is None:
        return pl.lit(None, dtype=pl.String)
    return text.str.replace_all(pattern, _replacement(replacement))


def _replacement(text: str) -> str:
    """A replacement that refers to a group as `\\1`, as Polars writes it (`${1}`)."""
    out, at = [], 0
    while at < len(text):
        char, after = text[at], text[at + 1 : at + 2]
        if char == "\\" and after.isdigit():
            out.append("${" + after + "}")
            at += 2
        elif char == "\\" and after == "\\":
            out.append("\\")
            at += 2
        else:
            out.append("$$" if char == "$" else char)
            at += 1
    return "".join(out)


def _date_trunc(p: _Parser, args: list[_Term]) -> pl.Expr:
    return args[1].expr.dt.truncate("1" + _UNITS[args[0]])


def _timed(p: _Parser, term: _Term, unit: str) -> pl.Expr:
    """A date as a timestamp, for a part of a day."""
    if unit in ("h", "m", "s") and p.dtype(term) == pl.Date:
        return term.expr.cast(pl.Datetime("us"))
    return term.expr


def _dateadd(p: _Parser, args: list[_Term]) -> pl.Expr:
    unit = _UNITS[args[0]]
    amount = args[1]
    if isinstance(amount.literal, int) and not isinstance(amount.literal, bool):
        offset: Any = f"{amount.literal}{unit}"
    else:
        offset = pl.concat_str([amount.expr.cast(pl.Int64).cast(pl.String), pl.lit(unit)])
    return _timed(p, args[2], unit).dt.offset_by(offset)


def _datediff(p: _Parser, args: list[_Term]) -> pl.Expr:
    part, start, end = args
    unit = _UNITS[part]
    a, b = start.expr, end.expr
    if part == "YEAR":
        out = b.dt.year() - a.dt.year()
    elif part in ("QUARTER", "MONTH"):
        size, inner = (4, "quarter") if part == "QUARTER" else (12, "month")

        def months(e: pl.Expr) -> pl.Expr:
            return e.dt.year().cast(pl.Int64) * size + getattr(e.dt, inner)()

        out = months(b) - months(a)
    elif part in ("WEEK", "DAY"):
        span = b.cast(pl.Date).dt.truncate("1" + unit) - a.cast(pl.Date).dt.truncate("1" + unit)
        out = span.dt.total_days() // (7 if part == "WEEK" else 1)
    else:
        span = _timed(p, end, unit).dt.truncate("1" + unit) - _timed(p, start, unit).dt.truncate(
            "1" + unit
        )
        out = getattr(
            span.dt, {"h": "total_hours", "m": "total_minutes"}.get(unit, "total_seconds")
        )()
    return out.cast(pl.Int64)


def _timestamp_text(e: pl.Expr) -> pl.Expr:
    """ISO 8601 text of a date or a timestamp as `_TIMESTAMP_FORMAT` reads it."""
    text = e.str.strip_chars().str.replace("T", " ", literal=True)
    return pl.when(text.str.len_chars() == 10).then(text + " 00:00:00").otherwise(text)


def _cast(p: _Parser, term: _Term, target: tuple, strict: bool) -> pl.Expr:
    kind = target[0]
    if kind == "decimal":
        dtype: pl.DataType = pl.Decimal(target[1], target[2])
    else:
        dtype = {
            "string": pl.String,
            "integer": pl.Int64,
            "float": pl.Float64,
            "boolean": pl.Boolean,
            "date": pl.Date,
            "timestamp": pl.Datetime("us"),
            "time": pl.Time,
        }[kind]
    source, e = p.dtype(term), term.expr
    if source == pl.Null:
        return pl.lit(None, dtype=dtype)
    text = source == pl.String
    if kind == "integer" and (source.is_float() or source.is_decimal()):
        e = e.round(0, mode="half_away_from_zero")
    elif kind == "boolean" and text:
        words = e.str.strip_chars().str.to_lowercase()
        if strict:
            return words.replace_strict(["true", "false"], [True, False], return_dtype=pl.Boolean)
        return words.replace_strict(
            ["true", "false"], [True, False], default=None, return_dtype=pl.Boolean
        )
    elif kind == "boolean" and source.is_numeric():
        return e != 0
    elif kind == "date" and text:
        return e.str.strip_chars().str.to_date("%Y-%m-%d", strict=strict)
    elif kind == "date" and source == pl.Datetime:
        return e.dt.date()
    elif kind == "timestamp" and text:
        return _timestamp_text(e).str.to_datetime(_TIMESTAMP_FORMAT, strict=strict, time_unit="us")
    elif kind == "time" and text:
        return e.str.strip_chars().str.to_time("%H:%M:%S%.f", strict=strict)
    elif kind == "time" and source == pl.Datetime:
        return e.dt.time()
    elif kind == "integer" and text:
        e = e.str.strip_chars()
    return e.cast(dtype, strict=strict)


def _iso_cast(kind: str) -> Callable[[_Parser, list[_Term]], pl.Expr]:
    return lambda p, args: _cast(p, args[0], (kind,), strict=True)


def _extract(part: str) -> Callable[[_Parser, list[_Term]], pl.Expr]:
    return lambda p, args: _PARTS[part](args[0].expr).cast(pl.Int64)


def _float(e: pl.Expr) -> pl.Expr:
    return e.cast(pl.Float64)


def _unary(method: str) -> Callable[[_Parser, list[_Term]], pl.Expr]:
    return lambda p, args: getattr(_float(args[0].expr), method)()


def _extreme(largest: bool) -> Callable[[_Parser, list[_Term]], pl.Expr]:
    def build(p: _Parser, args: list[_Term]) -> pl.Expr:
        exprs = [a.expr for a in args]
        return _all_given(exprs, (pl.max_horizontal if largest else pl.min_horizontal)(exprs))

    return build


def _concat(p: _Parser, args: list[_Term]) -> pl.Expr:
    return pl.concat_str([a.expr.cast(pl.String) for a in args])


_MANY = 1000

# Each function's least and greatest number of arguments, and how it's built
_FUNCTIONS: dict[str, tuple[int, int, Callable[[_Parser, list], pl.Expr]]] = {
    # Math
    "ABS": (1, 1, lambda p, a: a[0].expr.abs()),
    "ROUND": (1, 2, _round),
    "TRUNC": (1, 2, lambda p, a: _round(p, a, truncate=True)),
    "TRUNCATE": (1, 2, lambda p, a: _round(p, a, truncate=True)),
    "FLOOR": (1, 1, lambda p, a: a[0].expr.floor()),
    "CEIL": (1, 1, lambda p, a: a[0].expr.ceil()),
    "CEILING": (1, 1, lambda p, a: a[0].expr.ceil()),
    "MOD": (2, 2, lambda p, a: _modulo(a[0].expr, a[1].expr)),
    "SIGN": (1, 1, lambda p, a: a[0].expr.sign()),
    "POWER": (2, 2, lambda p, a: _float(a[0].expr).pow(a[1].expr)),
    "SQRT": (1, 1, _unary("sqrt")),
    "EXP": (1, 1, _unary("exp")),
    "LN": (1, 1, _unary("log")),
    "LOG": (2, 2, lambda p, a: _float(a[1].expr).log() / _float(a[0].expr).log()),
    "LOG10": (1, 1, _unary("log10")),
    "SIN": (1, 1, _unary("sin")),
    "COS": (1, 1, _unary("cos")),
    "TAN": (1, 1, _unary("tan")),
    "ASIN": (1, 1, _unary("arcsin")),
    "ACOS": (1, 1, _unary("arccos")),
    "ATAN": (1, 1, _unary("arctan")),
    "ATAN2": (2, 2, lambda p, a: pl.arctan2(_float(a[0].expr), _float(a[1].expr))),
    "RADIANS": (1, 1, _unary("radians")),
    "DEGREES": (1, 1, _unary("degrees")),
    "PI": (0, 0, lambda p, a: pl.lit(math.pi)),
    "GREATEST": (1, _MANY, _extreme(True)),
    "LEAST": (1, _MANY, _extreme(False)),
    # Text
    "CONCAT": (1, _MANY, _concat),
    "LENGTH": (1, 1, lambda p, a: a[0].expr.str.len_chars().cast(pl.Int64)),
    "LOWER": (1, 1, lambda p, a: a[0].expr.str.to_lowercase()),
    "UPPER": (1, 1, lambda p, a: a[0].expr.str.to_uppercase()),
    "TRIM": (1, 1, lambda p, a: a[0].expr.str.strip_chars()),
    "LTRIM": (1, 1, lambda p, a: a[0].expr.str.strip_chars_start()),
    "RTRIM": (1, 1, lambda p, a: a[0].expr.str.strip_chars_end()),
    "LEFT": (2, 2, lambda p, a: a[0].expr.str.head(_non_negative(a[1].expr.cast(pl.Int64)))),
    "RIGHT": (2, 2, lambda p, a: a[0].expr.str.tail(_non_negative(a[1].expr.cast(pl.Int64)))),
    "SUBSTRING": (2, 3, _substring),
    "REPLACE": (3, 3, _replace),
    "SPLIT_PART": (3, 3, _split_part),
    "CHARINDEX": (2, 2, lambda p, a: _position(a[0].expr, a[1].expr)),
    "CONTAINS": (2, 2, lambda p, a: a[0].expr.str.contains(a[1].expr, literal=True)),
    "STARTSWITH": (2, 2, lambda p, a: a[0].expr.str.starts_with(a[1].expr)),
    "ENDSWITH": (2, 2, lambda p, a: a[0].expr.str.ends_with(a[1].expr)),
    "REGEXP_LIKE": (2, 2, lambda p, a: _regexp(p, a, "REGEXP_LIKE")),
    "REGEXP_EXTRACT": (2, 2, lambda p, a: _regexp(p, a, "REGEXP_EXTRACT")),
    "REGEXP_REPLACE": (3, 3, lambda p, a: _regexp(p, a, "REGEXP_REPLACE")),
    "REGEXP_COUNT": (2, 2, lambda p, a: _regexp(p, a, "REGEXP_COUNT")),
    # Dates and times
    "DATE_PART": (2, 2, lambda p, a: _PARTS[a[0]](a[1].expr).cast(pl.Int64)),
    "DATE_TRUNC": (2, 2, _date_trunc),
    "DATEADD": (3, 3, _dateadd),
    "DATEDIFF": (3, 3, _datediff),
    "TO_DATE": (1, 1, _iso_cast("date")),
    "TO_TIMESTAMP": (1, 1, _iso_cast("timestamp")),
    **{
        part: (1, 1, _extract(part))
        for part in ("YEAR", "QUARTER", "MONTH", "DAY", "DAYOFYEAR", "HOUR", "MINUTE", "SECOND")
    },
    # Conditions
    "IF": (3, 3, lambda p, a: pl.when(a[0].expr).then(a[1].expr).otherwise(a[2].expr)),
    "IFF": (3, 3, lambda p, a: pl.when(a[0].expr).then(a[1].expr).otherwise(a[2].expr)),
    "NULLIF": (2, 2, lambda p, a: pl.when(a[0].expr == a[1].expr).then(None).otherwise(a[0].expr)),
    "COALESCE": (1, _MANY, lambda p, a: pl.coalesce([t.expr for t in a])),
    "IFNULL": (2, 2, lambda p, a: pl.coalesce([a[0].expr, a[1].expr])),
    "NVL": (2, 2, lambda p, a: pl.coalesce([a[0].expr, a[1].expr])),
    "NVL2": (
        3,
        3,
        lambda p, a: pl.when(a[0].expr.is_not_null()).then(a[1].expr).otherwise(a[2].expr),
    ),
    "ZEROIFNULL": (1, 1, lambda p, a: a[0].expr.fill_null(0)),
    "NULLIFZERO": (1, 1, lambda p, a: pl.when(a[0].expr == 0).then(None).otherwise(a[0].expr)),
}


def compile_expression(
    text: str,
    reference: Callable[[list[str]], pl.Expr],
    dtype: Callable[[pl.Expr], pl.DataType],
) -> pl.Expr:
    """
    The Polars expression that evaluates an OSSIE_SQL_2026 expression of a row.

    `reference` gives the expression of a reference (`DATASET.FIELD`) from its parts,
    normalized (`["DATASET", "FIELD"]`), or raises a `ValueError` for one it can't read.
    `dtype` gives the type of an expression's values, which some functions need: `ROUND()`
    keeps an integer whole, and `CAST()` reads a string differently from a number.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("an expression must be non-empty text")
    return _Parser(text, reference, dtype).parse()
