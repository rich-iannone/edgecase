"""Cypher: the tokenizer, parser and syntax tree, the evaluator for query expressions, and the
query planner and matcher.

`from_cypher()` builds graphs from the `CREATE` clauses parsed here, and the query methods run the
`MATCH` queries. Parsing checks the syntax and how variables are used. The `Evaluator` gives the
expressions their meaning (which functions exist, how values compare, Cypher's `null` logic),
reading the graph through a `GraphView`. A `Plan` orders the search for a query's matches, the
`Matcher` carries it out, and a `Projection` makes the table of `RETURN` from them. Before a
query runs, `schema_problems()` finds the labels, types and properties it names that the graph
doesn't have.

This module imports nothing from the rest of EdgeCase but `cypher_temporal` (the temporal values,
which imports nothing), so that both `io` and `graph` can use it.
"""

from __future__ import annotations

import datetime
import decimal
import difflib
import functools
import itertools
import math
import numbers
import re
from dataclasses import dataclass, field, replace
from typing import Any, Optional, Union

from . import cypher_temporal as temporal
from ._core import (
    Vector,
    node_vectors,
    read_similarity_values,
    vector_index_query,
    vector_similarity,
)

# =============================================================================
# Tokens
# =============================================================================

# `<-` and `->` aren't tokens of their own: a relationship is read from `<`, `-` and `>`, so that
# `a<-1` in an expression is still `a < -1`
_TOKEN = re.compile(
    r"""
      (?P<space>\s+|//[^\n]*|/\*.*?\*/)
    | (?P<name>[^\W\d]\w*)
    | (?P<quoted>`(?:[^`]|``)*`)
    | (?P<string>'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")
    | (?P<number>(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)
    | (?P<param>\$(?:[^\W\d]\w*|\d+|`(?:[^`]|``)*`))
    | (?P<punct><>|<=|>=|=~|\.\.|[()\[\]{}:,;<>\-.=|*+/%^&!])
    """,
    re.VERBOSE | re.DOTALL,
)

_ESCAPES = {"t": "\t", "b": "\b", "n": "\n", "r": "\r", "f": "\f", "'": "'", '"': '"', "\\": "\\"}

# what `_CypherParser._prop_value()` has before it reads a value
_NO_VALUE = object()

# words that can't be read as a variable inside an expression
# (not END, which queries often name a node, as in (start)-->(end))
_RESERVED = frozenset({
    "AND", "AS", "CONTAINS", "CREATE", "DISTINCT", "ELSE", "ENDS", "IN", "IS", "MATCH", "NOT",
    "OR", "RETURN", "STARTS", "THEN", "WHEN", "WHERE", "WITH", "XOR",
})

_COMPARISONS = ("=", "<>", "<", "<=", ">", ">=", "=~")

# the aggregating functions, which only RETURN, WITH and ORDER BY can use
_AGGREGATES = frozenset({"avg", "collect", "count", "max", "min", "sum", "stdev", "stdevp",
                         "percentilecont", "percentiledisc"})
# the ones that take a percentile as a second argument
_PERCENTILES = frozenset({"percentilecont", "percentiledisc"})

# the list predicates, any(x IN list WHERE ...) and the rest
_LIST_PREDICATES = frozenset({"ANY", "ALL", "NONE", "SINGLE"})

# the shortest-path functions of a pattern, lower-cased -> as documented
_SHORTEST = {"shortestpath": "shortestPath", "allshortestpaths": "allShortestPaths"}

# the clauses a query can start with, for messages
_STARTS = "MATCH, UNWIND, WITH, RETURN or CALL"

# the procedures CALL can run, lower-cased -> (as documented, the columns of its rows, the kind
# of the variable each column makes, what each of its arguments is)
_PROCEDURES = {
    "db.schema.visualization": ("db.schema.visualization", ("nodes", "relationships"),
                                ("value", "value"), ()),
    "db.index.vector.querynodes": ("db.index.vector.queryNodes", ("node", "score"),
                                   ("node", "value"),
                                   ("the index name", "the number of nodes", "the query vector")),
}

# for some procedures CALL can't run, lower-cased: a query that gives the same
_INSTEAD = {
    "db.labels": "MATCH (n) UNWIND labels(n) AS label RETURN DISTINCT label",
    "db.relationshiptypes": "MATCH ()-[r]->() RETURN DISTINCT type(r) AS relationshipType",
    "db.index.vector.queryrelationships": (
        "MATCH ()-[r]->() WITH r, vector.similarity.cosine(r.embedding, $query) AS score "
        "WHERE score IS NOT NULL RETURN r, score ORDER BY score DESC LIMIT 10"),
}


def line_column(text: str, pos: int) -> tuple[int, int]:
    """The line and column of `pos` in `text`, both counted from 1."""
    return text.count("\n", 0, pos) + 1, pos - (text.rfind("\n", 0, pos) + 1) + 1


def position_error(fmt: str, text: str, pos: int, message: str) -> ValueError:
    """A `ValueError` for a problem at `pos` in `text`, giving its line and column."""
    line, column = line_column(text, pos)
    return ValueError(f"{fmt}: {message} (line {line}, column {column})")


def cypher_error(text: str, pos: int, message: str) -> ValueError:
    """A `ValueError` for a problem at `pos` in the Cypher `text`."""
    return position_error("Cypher", text, pos, message)


# =============================================================================
# Syntax tree
# =============================================================================

# Every node keeps the position of its text, for error messages; positions don't count when
# comparing nodes.


@dataclass
class Literal:
    """A string, number, boolean, `null` or list of those."""

    value: Any
    pos: int = field(default=0, compare=False)


@dataclass
class Param:
    """A query parameter, `$name`."""

    name: str
    pos: int = field(default=0, compare=False)


@dataclass
class Var:
    """A variable bound by the pattern."""

    name: str
    pos: int = field(default=0, compare=False)


@dataclass
class Prop:
    """A property lookup, `subject.key`, or with `subscript`, the same written `subject['key']`
    (a subscript of a literal string)."""

    subject: Expr
    key: str
    pos: int = field(default=0, compare=False)
    key_pos: int = field(default=0, compare=False, repr=False)
    subscript: bool = field(default=False, compare=False, repr=False)


@dataclass
class Index:
    """A subscript, `subject[index]`: the item of a list at an integer index (counted from the
    end when negative), or the value of a map, node or relationship at a string key."""

    subject: Expr
    index: Expr
    pos: int = field(default=0, compare=False)


@dataclass
class Slice:
    """A slice of a list, `subject[start..end]`, from `start` up to but not including `end`
    (counted from the end when negative); either may be left out (`None`)."""

    subject: Expr
    start: Optional[Expr]
    end: Optional[Expr]
    pos: int = field(default=0, compare=False)


@dataclass
class HasLabels:
    """A label test, `subject:A:B` or `subject:A|B` (the same form as `NodePattern.labels`), or
    any other label expression, as `test` (see `LabelTest`)."""

    subject: Expr
    labels: list[tuple[str, ...]]
    pos: int = field(default=0, compare=False)
    # the position of each label, in the order written
    label_pos: list[int] = field(default_factory=list, compare=False, repr=False)
    test: Optional["LabelTest"] = None


@dataclass
class Call:
    """A function call, `name(args)`; the name is kept as written."""

    name: str
    args: list[Expr]
    pos: int = field(default=0, compare=False)


@dataclass
class Aggregate:
    """An aggregating function, `name([DISTINCT] arg)`, with the name lower-cased; `arg` is
    `None` for `count(*)`. `percentileCont()` and `percentileDisc()` have a `percentile` too,
    which reads no variables."""

    name: str
    arg: Optional[Expr]
    distinct: bool = False
    pos: int = field(default=0, compare=False)
    percentile: Optional[Expr] = None


@dataclass
class ListExpr:
    """A list of expressions, `[a, b]`."""

    items: list[Expr]
    pos: int = field(default=0, compare=False)


@dataclass
class MapExpr:
    """A map of expressions, `{key: value, ...}`, its keys in the order written."""

    items: dict[str, Expr]
    pos: int = field(default=0, compare=False)


@dataclass
class MapProjection:
    """A map projection, `subject {.key, key: value, variable, .*}`: a map of some of the
    properties of the node, relationship or map `subject`, and of other values. `items` holds
    `(key, value)` pairs in the order written, where `.key` is the `Prop` `subject.key`, a
    `variable` is that `Var`, under its name, and `.*`, every property, is `(None, None)`. A
    later key replaces an earlier one, and a `null` subject makes the whole map `null`."""

    subject: Expr
    items: list[tuple[Optional[str], Optional[Expr]]]
    pos: int = field(default=0, compare=False)


@dataclass
class Not:
    operand: Expr
    pos: int = field(default=0, compare=False)


@dataclass
class Unary:
    """Unary minus or plus (`op` is `"-"` or `"+"`) on anything but a number literal (which is
    folded into the literal)."""

    op: str
    operand: Expr
    pos: int = field(default=0, compare=False)


@dataclass
class Arith:
    """An arithmetic operator, `+`, `-`, `*`, `/`, `%` or `^` (which also concatenates strings
    and lists, and moves dates and times by durations). `pos` is where the operator is."""

    op: str
    left: Expr
    right: Expr
    pos: int = field(default=0, compare=False)


@dataclass
class Case:
    """`CASE subject WHEN value THEN result ... [ELSE default] END`, which gives the result of
    the first value that equals the subject, or with no `subject`, `CASE WHEN condition THEN
    result ... END`, which gives the result of the first condition that is true. Either gives
    `default` when none does (`null` without an `ELSE`). `whens` holds the `(value or
    condition, result)` pairs, in order."""

    subject: Optional[Expr]
    whens: list[tuple[Expr, Expr]]
    default: Optional[Expr] = None
    pos: int = field(default=0, compare=False)


@dataclass
class BoolOp:
    """`AND`, `OR` or `XOR` over two or more operands."""

    op: str
    operands: list[Expr]
    pos: int = field(default=0, compare=False)


@dataclass
class Compare:
    """A binary predicate: `=`, `<>`, `<`, `<=`, `>`, `>=`, `=~`, `IN`, `STARTS WITH`,
    `ENDS WITH` or `CONTAINS`. A chain such as `a < b < c` becomes an `AND` of comparisons."""

    op: str
    left: Expr
    right: Expr
    pos: int = field(default=0, compare=False)


@dataclass
class IsNull:
    """`operand IS NULL`, or `IS NOT NULL` when `negated`."""

    operand: Expr
    negated: bool = False
    pos: int = field(default=0, compare=False)


@dataclass
class Subquery:
    """A pattern or a subquery in an expression, which reads the variables of the query around
    it.

    - **Forms:** `form` is `"pattern"` for a pattern on its own, as in `WHERE (a)-->(b)`, and
      `"exists"` for `exists(pattern)` and `EXISTS { ... }`, which are all true when the query
      inside has a row and false when it has none. It's `"count"` for `COUNT { ... }`, the
      number of rows, and `"collect"` for `COLLECT { ... }`, the list of the values of its one
      column. A pattern comprehension, `[(a)-->(b) WHERE ... | b.name]`, is a `"collect"` of
      one `MATCH` clause.
    - **The query inside:** `query` is its last part, as `parse_query()` gives it. A pattern,
      or a body of patterns with a `WHERE`, is a query of one `MATCH` clause, and a body that
      starts with `MATCH`, `UNWIND`, `WITH`, `RETURN` or `CALL` may have `WITH` parts and a
      `RETURN`, or end with `WITH` or a feed (`UNWIND` or `CALL`). It may also be a
      `UnionQuery` of such bodies.
    - **Variables:** `names` holds every variable the query inside names, in its own
      subqueries too. Those that the query around it defines where it's used are `imports`, as
      `Var`s, in the order the query around it defines them; they are the inputs of the first
      part (`Query.inputs`), found when the query around it is checked. The others are new
      variables of the query inside.
    """

    form: str
    query: Union["Query", "UnionQuery"]
    names: set[str] = field(default_factory=set, compare=False, repr=False)
    imports: list[Var] = field(default_factory=list)
    pos: int = field(default=0, compare=False)
    # the end of its text
    end: int = field(default=0, compare=False, repr=False)


@dataclass
class Comprehension:
    """`[variable IN source WHERE where | result]`, a list comprehension (`form` `"list"`), in
    which `where` and `result` may each be left out; or a list predicate, `form(variable IN
    source WHERE where)`, where `form` is `"any"`, `"all"`, `"none"` or `"single"`.

    `variable` takes each item of the list in turn, and only `where` and `result` see it (it
    may hide a variable of the same name outside). Its kind (`"node"`, `"relationship"` or
    `"value"`, as in `Query.variables`) is set when the query around it is checked: a node or
    relationship when the list always holds those (see `_item_kind()`)."""

    form: str
    variable: str
    source: Expr
    where: Optional[Expr] = None
    result: Optional[Expr] = None
    pos: int = field(default=0, compare=False)
    kind: str = field(default="value", compare=False, repr=False)


@dataclass
class Reduce:
    """`reduce(accumulator = init, variable IN source | result)`: `accumulator` starts as
    `init`, and becomes `result` for each item of the list in turn, which `variable` takes.
    Only `result` sees the two variables. `kind` is the kind of `variable`, as in
    `Comprehension`."""

    accumulator: str
    init: Expr
    variable: str
    source: Expr
    result: Expr
    pos: int = field(default=0, compare=False)
    kind: str = field(default="value", compare=False, repr=False)


Expr = Union[Literal, Param, Var, Prop, Index, Slice, HasLabels, Call, Aggregate, ListExpr,
             MapExpr, MapProjection, Not, Unary, Arith, Case, BoolOp, Compare, IsNull, Subquery,
             Comprehension, Reduce]

# A label expression, as nested tuples: `("name", label)`, `("any",)` for `%` (any label at
# all), `("not", test)` for `!`, and `("and", tests)` and `("or", tests)` for `&` and `|` (or
# `:A:B`, which is `A&B`). A relationship's type is its one label.
LabelTest = tuple


def label_names(labels: list, test: Optional[LabelTest]) -> list[str]:
    """The labels that `labels` (the groups of a node, or the types of a relationship) or else
    `test` names, in the order written."""
    if test is None:
        return [name for group in labels for name in ((group,) if isinstance(group, str)
                                                      else group)]
    op = test[0]
    if op == "name":
        return [test[1]]
    if op == "not":
        return label_names([], test[1])
    if op in ("and", "or"):
        return [name for sub in test[1] for name in label_names([], sub)]
    return []


def _joined(op: str, parts: list) -> LabelTest:
    """`parts` joined by `op` (`"and"` or `"or"`), with those joined by `op` themselves spliced
    in; or the one part."""
    if len(parts) == 1:
        return parts[0]
    flat = [sub for part in parts for sub in (part[1] if part[0] == op else (part,))]
    return (op, tuple(flat))


def label_groups(test: LabelTest) -> Optional[list[tuple[str, ...]]]:
    """`test` as label groups (see `NodePattern.labels`), when it's an `&` of labels and of
    `|`s of labels, or else `None`."""
    found = []
    for part in test[1] if test[0] == "and" else (test,):
        if part[0] == "name":
            found.append((part[1],))
        elif part[0] == "or" and all(sub[0] == "name" for sub in part[1]):
            found.append(tuple(sub[1] for sub in part[1]))
        else:
            return None
    return found


def has_labels(test: LabelTest, have) -> bool:
    """Whether a node with the labels `have` (or a relationship of the one type in it) passes
    `test`."""
    op = test[0]
    if op == "name":
        return test[1] in have
    if op == "any":
        return bool(have)
    if op == "not":
        return not has_labels(test[1], have)
    if op == "and":
        return all(has_labels(sub, have) for sub in test[1])
    return any(has_labels(sub, have) for sub in test[1])


@dataclass
class NodePattern:
    """`(variable:Label {key: value})`.

    `labels` is a list of alternatives that must all hold: `:A:B` (or `:A&B`) is `[("A",),
    ("B",)]` and `:A|B` is `[("A", "B")]`. Any other label expression, such as `:!A` or
    `:(A&B)|C`, is `test` (see `LabelTest`), with no `labels`. Property values are `Literal`s
    or `Param`s in `CREATE`, and any expression but an aggregation in a query; `null` values
    are kept.
    """

    variable: Optional[str] = None
    labels: list[tuple[str, ...]] = field(default_factory=list)
    props: dict[str, Expr] = field(default_factory=dict)
    pos: int = field(default=0, compare=False)
    # the position of each label, in the order written, and of each property name
    label_pos: list[int] = field(default_factory=list, compare=False, repr=False)
    prop_pos: dict[str, int] = field(default_factory=dict, compare=False, repr=False)
    test: Optional[LabelTest] = None


@dataclass
class RelPattern:
    """`-[variable:TYPE|OTHER *min..max {key: value}]->`, with `direction` `"out"` (`->`), `"in"`
    (`<-`) or `"either"` (no arrow, or in a query both, `<-->`). `types` holds the alternatives
    (empty for any type). Any other label expression, such as `:!TYPE`, is `test` (see
    `LabelTest`), with no `types`.

    `length` is `None` for a single relationship, and `(min, max)` for a variable-length one,
    with `max` `None` when there is no upper bound: `*` is `(1, None)`, `*2` is `(2, 2)` and
    `*0..3` is `(0, 3)`. The types and properties then hold for every relationship on the path.
    """

    variable: Optional[str] = None
    types: list[str] = field(default_factory=list)
    props: dict[str, Expr] = field(default_factory=dict)
    direction: str = "out"
    length: Optional[tuple[int, Optional[int]]] = None
    pos: int = field(default=0, compare=False)
    # the position of each type and of each property name
    type_pos: list[int] = field(default_factory=list, compare=False, repr=False)
    prop_pos: dict[str, int] = field(default_factory=dict, compare=False, repr=False)
    test: Optional[LabelTest] = None


@dataclass
class Pattern:
    """A chain of nodes joined by relationships: `rels[k]` joins `nodes[k]` and `nodes[k + 1]`.

    `variable` names the whole path, as in `p = (a)-->(b)`. `shortest` is `"one"` for
    `shortestPath(...)` and `"all"` for `allShortestPaths(...)`, whose pattern is one
    variable-length relationship between two nodes. `where` is the `WHERE` of a parenthesized
    pattern, as in `((a)-->(b) WHERE a.x > 1)`, until its `Clause` takes it.
    """

    nodes: list[NodePattern]
    rels: list[RelPattern] = field(default_factory=list)
    variable: Optional[str] = None
    shortest: Optional[str] = None
    pos: int = field(default=0, compare=False)
    where: Optional[Expr] = field(default=None, compare=False, repr=False)


@dataclass
class ReturnItem:
    """A `RETURN` column: an expression and its name, which is the alias of `expr AS name`, or
    else `v` for a variable, `v.key` for its property, and the expression as written for
    anything else."""

    expr: Expr
    name: str
    pos: int = field(default=0, compare=False)


@dataclass
class SortItem:
    """An `ORDER BY` key, `expr [ASC | DESC]`. Once the query is parsed, the names of `RETURN`
    columns in `expr` are replaced by the expressions of those columns."""

    expr: Expr
    descending: bool = False
    pos: int = field(default=0, compare=False)


@dataclass
class Return:
    """`RETURN [DISTINCT] items [ORDER BY order] [SKIP skip] [LIMIT limit]`, or the same with
    `WITH` (`keyword`), which may end with `WHERE where`. For `RETURN *`, `star` is set and
    `items` starts with every named variable, in order."""

    items: list[ReturnItem]
    distinct: bool = False
    pos: int = field(default=0, compare=False)
    order: list[SortItem] = field(default_factory=list)
    skip: Optional[Expr] = None
    limit: Optional[Expr] = None
    star: bool = False
    keyword: str = "RETURN"
    where: Optional[Expr] = None


@dataclass
class Clause:
    """`[OPTIONAL] MATCH patterns [WHERE where]`. The `WHERE`s of parenthesized patterns
    (`Pattern.where`) join `where`, before it, with `AND`."""

    patterns: list[Pattern]
    where: Optional[Expr] = None
    optional: bool = False
    pos: int = field(default=0, compare=False)

    def __post_init__(self):
        found = [pattern.where for pattern in self.patterns if pattern.where is not None]
        if found:
            for pattern in self.patterns:
                pattern.where = None
            if self.where is not None:
                found.append(self.where)
            self.where = found[0] if len(found) == 1 else BoolOp("AND", found, found[0].pos)


@dataclass
class Unwind:
    """`UNWIND expr AS variable`, which makes a row for each item of the list `expr` (none for
    an empty list or `null`, and one for a value that isn't a list)."""

    expr: Expr
    variable: str
    pos: int = field(default=0, compare=False)


@dataclass
class CallSubquery:
    """`[OPTIONAL] CALL [(scope)] { query }`, a subquery that runs for each row, which becomes a
    row for each row of the subquery, with its columns as new variables. A row the subquery
    has no rows for is dropped, or with `optional`, kept with them all `null`.

    - **Imports:** `CALL (a, b) { }` imports the variables of `scope`, `CALL (*) { }` (`star`)
      every variable, and `CALL () { }` none. Without a scope, each query of a `UNION` in it
      imports the variables that a `WITH` at its start reads, and no others. `imports` lists
      them, in the order the query around it defines them, and they are the inputs of the
      first part of each query (`Query.inputs`), found when the query around it is checked. A
      name inside that the query around it defines but that isn't imported is a new variable,
      which parsing notes (see `Query.notes`).
    - **Columns:** `columns` maps the columns of its `RETURN` to their kinds, as `WITH`
      carries them (see `Query.inputs`), but `"value"` where the queries of a `UNION` give a
      column different kinds, and `lists` gives those that hold lists of nodes or
      relationships (as `Query.lists` does). The rows of a `UNION` compare as values, and of
      a `UNION ALL` aren't compared.
    """

    query: Union["Query", "UnionQuery"]
    scope: Optional[list[Var]] = None
    star: bool = False
    optional: bool = False
    pos: int = field(default=0, compare=False)
    imports: list[str] = field(default_factory=list)
    columns: dict[str, str] = field(default_factory=dict)
    lists: dict[str, str] = field(default_factory=dict)


@dataclass
class ProcedureCall:
    """`[OPTIONAL] CALL name(args) [YIELD column [AS variable], ... [WHERE where]]`, a procedure,
    which makes rows for each row before it, from the values of its arguments there, with each
    yielded column as a new variable of the column's kind in `_PROCEDURES` (a row the `WHERE`
    keeps none of is dropped, or with `optional`, kept with them all `null`). `name` is as
    documented (see `_PROCEDURES`), and `yields` holds `(column, variable, pos)`, every column
    under its own name when `every` is set: a `CALL` without `YIELD` (or with `YIELD *`), which
    is a query on its own."""

    name: str
    args: list[Expr]
    yields: list[tuple[str, str, int]] = field(default_factory=list)
    where: Optional[Expr] = None
    optional: bool = False
    every: bool = False
    pos: int = field(default=0, compare=False)


# what starts a part of a query and makes the rows its clauses extend
Feed = Union[Unwind, CallSubquery, ProcedureCall]


def defined_by(feed: Feed) -> list[str]:
    """The variables `feed` defines, in order."""
    if isinstance(feed, Unwind):
        return [feed.variable]
    if isinstance(feed, CallSubquery):
        return list(feed.columns)
    return [variable for _, variable, _ in feed.yields]


@dataclass
class Query:
    """One or more `MATCH` clauses, then `[RETURN returns]`; or one part of a query that `WITH`,
    `UNWIND` and `CALL` split into parts.

    `variables` maps each named variable to its kind, in the order they first appear: `"node"`,
    `"relationship"`, `"relationships"` for a variable-length relationship (a list of them),
    `"path"` for a path variable, or `"value"` for a column of `WITH` (or a variable of
    `UNWIND`) that holds any other value.

    - **Parts:** `parse_query()` gives the last part. Each part before it ends with `WITH`
      (its `returns`, with `keyword` `"WITH"`), and the part after it has it as `previous`.
      A part may have no clauses, so a query may start with `WITH` or `RETURN` (which see one
      empty row), and the last part may have no `RETURN`.
    - **Feeds:** a part starts with its `feeds`, in order: `UNWIND`, `CALL { }` and procedure
      calls, which make the rows its clauses extend (from one empty row, at the start of a
      query). One that follows a `MATCH` ends the part before it with an implicit `WITH *`
      (`keyword` `"UNWIND"`), which carries every named variable.
    - **Inputs:** `inputs` maps the columns of the `WITH` before a part to their kinds, in
      order (and they start `variables`, followed by the variables of `feeds`). A column of
      a variable keeps its kind, one that always holds a node or a relationship (`min(n)`) is
      a `"node"` or `"relationship"`, and any other is a `"value"`. `lists` gives the
      `"value"` columns that always hold a list of nodes or of relationships (`collect(n)`),
      as `"nodes"` or `"relationships"`, so that their items are nodes or relationships to
      `UNWIND` and list comprehensions.
    - **Notes:** `parse_query()` gives the query `notes`, as `(position, message)`: the names
      in a `CALL { }` that are new variables though the query around it has variables of
      the same names, for a `CypherScopeWarning`.
    """

    clauses: list[Clause]
    returns: Optional[Return] = None
    variables: dict[str, str] = field(default_factory=dict)
    inputs: dict[str, str] = field(default_factory=dict)
    previous: Optional["Query"] = None
    feeds: list[Feed] = field(default_factory=list)
    lists: dict[str, str] = field(default_factory=dict)
    notes: list[tuple[int, str]] = field(default_factory=list, compare=False, repr=False)

    @property
    def starts(self) -> dict[str, str]:
        """The variables every row of the part starts with, and their kinds: the inputs, then
        the variables of `feeds`."""
        fed = [name for feed in self.feeds for name in defined_by(feed)]
        return {**self.inputs, **{name: self.variables[name] for name in fed}}

    @property
    def patterns(self) -> list[Pattern]:
        """The patterns of every clause, in order."""
        return [pattern for clause in self.clauses for pattern in clause.patterns]

    @property
    def parts(self) -> list["Query"]:
        """This part and those before it, first to last."""
        parts, part = [], self
        while part is not None:
            parts.append(part)
            part = part.previous
        return parts[::-1]

    @property
    def columns(self) -> list[str]:
        """The names of the columns of `RETURN`, or without one, of every named variable."""
        if self.returns is None:
            return list(self.variables)
        return [item.name for item in self.returns.items]


@dataclass
class UnionQuery:
    """`query UNION query ...`, or with `all`, `UNION ALL` (which keeps repeated rows). Each of
    `queries` is the last part of its query, as `parse_query()` gives it, and they all return
    the same columns, in any order; the table has them in the order of the first.
    `positions` holds where each `UNION` is, and `notes` is as in `Query`."""

    queries: list[Query]
    all: bool = False
    positions: list[int] = field(default_factory=list, compare=False)
    notes: list[tuple[int, str]] = field(default_factory=list, compare=False, repr=False)

    @property
    def columns(self) -> list[str]:
        return self.queries[0].columns


def branches(query: Union[Query, UnionQuery]) -> list[Query]:
    """The queries of a `UNION`, or `[query]` for a query without one."""
    return query.queries if isinstance(query, UnionQuery) else [query]


def _query_names(query: Union[Query, UnionQuery]) -> set[str]:
    """Every variable that the parts of `query` name, in their subqueries too."""
    names: set[str] = set()
    for part in (part for branch in branches(query) for part in branch.parts):
        exprs = [clause.where for clause in part.clauses]
        for feed in part.feeds:
            if isinstance(feed, Unwind):
                exprs.append(feed.expr)
            elif isinstance(feed, CallSubquery):
                names.update(_query_names(feed.query), (var.name for var in feed.scope or ()))
                returns = branches(feed.query)[0].returns
                names.update(item.name for item in returns.items)
            else:
                exprs += [*feed.args, feed.where]
            names.update(defined_by(feed))
        for pattern in part.patterns:
            names.update(p.variable for p in [*pattern.nodes, *pattern.rels, pattern]
                         if p.variable is not None)
            exprs += [value for p in [*pattern.nodes, *pattern.rels] for value in p.props.values()]
        returns = part.returns
        if returns is not None:
            exprs += [item.expr for item in returns.items]
            exprs += [key.expr for key in returns.order]
            exprs += [returns.skip, returns.limit, returns.where]
        for expr in exprs:
            names |= _names_in(expr)
    return names


def _names_in(expr: Optional[Expr]) -> set[str]:
    """The variables `expr` reads, and those its subqueries name."""
    if expr is None:
        return set()
    names = {var.name for var in _free(expr)}
    return names.union(*(sub.names for sub in walk(expr) if isinstance(sub, Subquery)))


def _scoped(expr: Expr) -> list[tuple[Expr, tuple[str, ...]]]:
    """The expressions directly inside `expr`, each with the variables that it sees and the
    query around `expr` doesn't: those of a list comprehension, list predicate or `reduce()`,
    for the expressions that see them."""
    if isinstance(expr, Comprehension):
        found = [(expr.source, ())]
        return found + [(e, (expr.variable,)) for e in (expr.where, expr.result) if e is not None]
    if isinstance(expr, Reduce):
        return [(expr.init, ()), (expr.source, ()),
                (expr.result, (expr.accumulator, expr.variable))]
    return [(sub, ()) for sub in _children(expr)]


def _free(expr: Expr, bound: frozenset = frozenset(), aggregates: bool = True):
    """Yield each `Var` in `expr` that reads a variable of the query around it (rather than
    one that a list comprehension, list predicate or `reduce()` in it defines), in order, or
    without `aggregates`, those outside its aggregating function calls."""
    if isinstance(expr, Var):
        if expr.name not in bound:
            yield expr
        return
    if isinstance(expr, Aggregate) and not aggregates:
        return
    for sub, names in _scoped(expr):
        yield from _free(sub, bound | set(names), aggregates)


def _children(expr: Expr) -> list[Expr]:
    """The expressions directly inside `expr`. Those of a subquery are its imports, the
    variables it reads from the query around it."""
    if isinstance(expr, Comprehension):
        return [e for e in (expr.source, expr.where, expr.result) if e is not None]
    if isinstance(expr, Reduce):
        return [expr.init, expr.source, expr.result]
    if isinstance(expr, Index):
        return [expr.subject, expr.index]
    if isinstance(expr, Slice):
        return [e for e in (expr.subject, expr.start, expr.end) if e is not None]
    if isinstance(expr, (Prop, HasLabels)):
        return [expr.subject]
    if isinstance(expr, (Not, Unary, IsNull)):
        return [expr.operand]
    if isinstance(expr, (Compare, Arith)):
        return [expr.left, expr.right]
    if isinstance(expr, Case):
        found = [] if expr.subject is None else [expr.subject]
        found += [e for pair in expr.whens for e in pair]
        return found + ([] if expr.default is None else [expr.default])
    if isinstance(expr, Call):
        return expr.args
    if isinstance(expr, Aggregate):
        return [e for e in (expr.arg, expr.percentile) if e is not None]
    if isinstance(expr, ListExpr):
        return expr.items
    if isinstance(expr, MapExpr):
        return list(expr.items.values())
    if isinstance(expr, MapProjection):
        return [expr.subject] + [value for _, value in expr.items if value is not None]
    if isinstance(expr, BoolOp):
        return expr.operands
    if isinstance(expr, Subquery):
        return list(expr.imports)
    return []


def walk(expr: Expr):
    """Yield `expr` and every expression inside it, parents first."""
    yield expr
    for sub in _children(expr):
        yield from walk(sub)


def aggregates_in(expr: Expr) -> list[Aggregate]:
    """The aggregating function calls in `expr`, in order."""
    return [sub for sub in walk(expr) if isinstance(sub, Aggregate)]


def implicit_keys(expr: Expr) -> list[Expr]:
    """The grouping keys that the map projections with an aggregation in `expr` add, as Neo4j
    has them: the subject of each, and its values without an aggregation (but not the
    subject's properties, which the subject decides)."""
    found: list[Expr] = []
    for sub in walk(expr):
        if not isinstance(sub, MapProjection) or not aggregates_in(sub):
            continue
        for value in [sub.subject, *(value for _, value in sub.items if value is not None)]:
            own = isinstance(value, Prop) and value.subject == sub.subject
            if not own and not aggregates_in(value) and value not in found:
                found.append(value)
    return found


def _outside(expr: Expr) -> set[str]:
    """The variables `expr` reads outside its aggregating function calls."""
    return {var.name for var in _free(expr, aggregates=False)}


def substitute(expr: Expr, names: dict[str, Expr]) -> Expr:
    """`expr` with each variable named in `names` replaced by its expression there (which is
    left as it is, so a name it uses isn't replaced again), but not where a list comprehension,
    list predicate or `reduce()` defines a variable of the name. A subquery is left as it is
    too, since `ORDER BY` doesn't let one read a column that isn't the variable it's named
    for."""

    def maybe(e: Optional[Expr], hidden: tuple[str, ...] = ()) -> Optional[Expr]:
        if e is None:
            return None
        inner = {k: v for k, v in names.items() if k not in hidden} if hidden else names
        return substitute(e, inner)

    if isinstance(expr, Var):
        return names.get(expr.name, expr)
    if isinstance(expr, Comprehension):
        return replace(expr, source=maybe(expr.source),
                       where=maybe(expr.where, (expr.variable,)),
                       result=maybe(expr.result, (expr.variable,)))
    if isinstance(expr, Reduce):
        return replace(expr, init=maybe(expr.init), source=maybe(expr.source),
                       result=maybe(expr.result, (expr.accumulator, expr.variable)))
    if isinstance(expr, Index):
        return replace(expr, subject=maybe(expr.subject), index=maybe(expr.index))
    if isinstance(expr, Slice):
        return replace(expr, subject=maybe(expr.subject), start=maybe(expr.start),
                       end=maybe(expr.end))
    if isinstance(expr, (Prop, HasLabels)):
        return replace(expr, subject=substitute(expr.subject, names))
    if isinstance(expr, (Not, Unary, IsNull)):
        return replace(expr, operand=substitute(expr.operand, names))
    if isinstance(expr, (Compare, Arith)):
        return replace(expr, left=substitute(expr.left, names),
                       right=substitute(expr.right, names))
    if isinstance(expr, Case):
        return replace(expr, subject=maybe(expr.subject), default=maybe(expr.default),
                       whens=[(substitute(w, names), substitute(t, names)) for w, t in expr.whens])
    if isinstance(expr, Call):
        return replace(expr, args=[substitute(e, names) for e in expr.args])
    if isinstance(expr, Aggregate) and expr.arg is not None:
        # the percentile reads no variables, so it stays as it is
        return replace(expr, arg=substitute(expr.arg, names))
    if isinstance(expr, ListExpr):
        return replace(expr, items=[substitute(e, names) for e in expr.items])
    if isinstance(expr, MapExpr):
        return replace(expr, items={k: substitute(e, names) for k, e in expr.items.items()})
    if isinstance(expr, MapProjection):
        return replace(expr, subject=substitute(expr.subject, names),
                       items=[(k, maybe(e)) for k, e in expr.items])
    if isinstance(expr, BoolOp):
        return replace(expr, operands=[substitute(e, names) for e in expr.operands])
    return expr


# =============================================================================
# Parsing
# =============================================================================


class _TokenParser:
    """The token helpers shared by the text-format parsers (Cypher, DOT)."""

    FORMAT = ""

    def __init__(self, text: str):
        self.text = text
        # (kind, text, position) for every token
        self.tokens: list[tuple[str, Any, int]] = []
        self.i = 0

    def _pos(self) -> int:
        """The position of the next token (the end of the text if there's none)."""
        return self.tokens[self.i][2] if self.i < len(self.tokens) else len(self.text)

    def _fail(self, message: str, pos: Optional[int] = None):
        raise position_error(self.FORMAT, self.text, self._pos() if pos is None else pos, message)

    def _peek(self) -> Optional[str]:
        """The next token's text (`None` at the end)."""
        return self.tokens[self.i][1] if self.i < len(self.tokens) else None

    def _next(self, what: str) -> tuple[str, Any, int]:
        if self.i >= len(self.tokens):
            self._fail(f"expected {what}, but the text ended")
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def _expect(self, punct: str, what: Optional[str] = None) -> None:
        tok = self._next(what or repr(punct))
        if tok[1] != punct:
            self.i -= 1
            self._fail(f"expected {what or repr(punct)}, found {tok[1]!r}")


_UPSERTS = "Graph.upsert_nodes() and Graph.upsert_edges()"
_DELETES = "Graph.select_match() followed by delete_nodes_ws() or delete_edges_ws()"
# the clauses that write, and the methods that write instead
_WRITES = {
    "CREATE": f"{_UPSERTS} add nodes and edges, and merge them into those already there",
    "MERGE": f"{_UPSERTS} add nodes and edges, and merge them into those already there",
    "SET": f"{_UPSERTS} set attributes, as does Graph.select_match() followed by "
           "set_node_attrs_ws()",
    "DELETE": f"{_DELETES} deletes what a pattern matches",
    "DETACH": f"{_DELETES} deletes what a pattern matches",
    "REMOVE": "Graph.select_match() followed by set_node_attrs_ws() with None clears an attribute",
}


def _unsupported(word: str) -> Optional[str]:
    """Why a clause can't follow the pattern of a query, if `word` starts one."""
    if word in _WRITES:
        clause = "DETACH DELETE" if word == "DETACH" else word
        return f"{clause} isn't supported: a query only reads the graph; {_WRITES[word]}"
    return None


def _unknown_procedure(written: str) -> str:
    """Why `CALL written()` can't run, as `_PROCEDURES` doesn't have it."""
    known = _listing([f"{known[0]}()" for known in _PROCEDURES.values()], "or").replace("`", "")
    lower = written.lower()
    if lower.startswith("apoc."):
        message = f"{written}() is an APOC procedure, from a Neo4j plugin"
    else:
        message = f"the procedure {written}() isn't supported"
    message += f"; CALL only runs {known}"
    if lower in _INSTEAD:
        message += f"; for the same rows, write {_INSTEAD[lower]}"
    elif lower.startswith("apoc.meta."):
        message += ", which describes the schema too (as does Graph.get_schema())"
    return message


class _CypherParser(_TokenParser):
    """A parser for Cypher `CREATE` scripts and `MATCH` queries."""

    FORMAT = "Cypher"

    def __init__(self, text: str):
        super().__init__(text)
        self._projecting = False
        # the aggregating function being parsed, as written, to reject another inside it
        self._aggregating: Optional[str] = None
        # what runs an expression for each item of a list, as "a list comprehension", while
        # parsing it, to reject an aggregating function inside it
        self._over_list: Optional[str] = None
        # the variables that patterns and subqueries in expressions define inside them
        self._inner: set[str] = set()
        # the variables that take the items of a list, in UNWIND and list comprehensions
        self._items: set[str] = set()
        # the time the text is read, for a temporal value of no argument, such as date()
        self._now: Optional[datetime.datetime] = None
        # the variables of the query around the CALL { } being checked that it doesn't import
        self._outer: set[str] = set()
        # see `Query.notes`
        self.notes: list[tuple[int, str]] = []
        pos = 0
        while pos < len(text):
            m = _TOKEN.match(text, pos)
            if m is not None and m.lastgroup == "punct" and text.startswith("/*", pos):
                # `/` alone is division, so an unclosed comment would read as `/` then `*`
                m = None
            if m is None:
                if text.startswith("/*", pos):
                    self._fail("a comment that never ends", pos)
                if text[pos] in "'\"`":
                    self._fail(f"the quote {text[pos]} is never closed", pos)
                self._fail(f"unexpected character {text[pos]!r}", pos)
            if text.startswith("!=", pos):
                self._fail("Cypher writes <> for not equal, not !=", pos)
            kind = m.lastgroup
            if kind != "space":
                self.tokens.append((kind, m.group(), pos))
            pos = m.end()

    # --- token helpers --------------------------------------------------------

    def _accept(self, punct: str) -> bool:
        if self._peek() == punct and self.tokens[self.i][0] == "punct":
            self.i += 1
            return True
        return False

    def _at_keyword(self, word: str) -> bool:
        return (self.i < len(self.tokens) and self.tokens[self.i][0] == "name"
                and self.tokens[self.i][1].upper() == word)

    def _at_clause(self) -> bool:
        """Whether a clause that can start a part of a query is next: `MATCH`, `UNWIND`, `CALL`
        or one of them with `OPTIONAL`."""
        return any(self._at_keyword(word) for word in ("MATCH", "OPTIONAL", "UNWIND", "CALL"))

    def _at_feed(self) -> bool:
        """Whether `UNWIND`, `CALL` or `OPTIONAL CALL` is next."""
        if self._at_keyword("UNWIND") or self._at_keyword("CALL"):
            return True
        tokens, k = self.tokens, self.i + 1
        return (self._at_keyword("OPTIONAL") and k < len(tokens) and tokens[k][0] == "name"
                and tokens[k][1].upper() == "CALL")

    def _at_start(self) -> bool:
        """Whether a clause that can start a query is next: one that starts a part (see
        `_at_clause()`), `WITH` or `RETURN`."""
        return self._at_clause() or self._at_keyword("WITH") or self._at_keyword("RETURN")

    def _accept_keyword(self, word: str) -> bool:
        if self._at_keyword(word):
            self.i += 1
            return True
        return False

    def _expect_keyword(self, word: str) -> None:
        if not self._accept_keyword(word):
            if self.i >= len(self.tokens):
                self._fail(f"expected {word}, but the text ended")
            self._fail(f"expected {word}, found {self._peek()!r}")

    def _at_name(self) -> bool:
        return self.i < len(self.tokens) and self.tokens[self.i][0] in ("name", "quoted")

    def _name(self, what: str) -> str:
        kind, value, _ = self._next(what)
        if kind == "name":
            return value
        if kind == "quoted":
            return value[1:-1].replace("``", "`")
        self.i -= 1
        self._fail(f"expected {what}, found {value!r}")

    # --- clauses --------------------------------------------------------------

    def parse_create(self) -> list[Pattern]:
        patterns = []
        while self.i < len(self.tokens):
            if self._accept(";"):
                continue
            kind, word, _ = self._next("CREATE")
            if kind != "name" or word.upper() != "CREATE":
                self.i -= 1
                hint = ""
                if kind == "name" and word.upper() == "MATCH":
                    hint = "; to query a graph, use Graph.match(), select_match() or count_matches()"
                self._fail(f"only CREATE clauses can build a graph, found {word!r}{hint}")
            patterns.append(self._pattern(create=True))
            while self._accept(","):
                patterns.append(self._pattern(create=True))
        return patterns

    def parse_query(self) -> Union[Query, UnionQuery]:
        query = self._union()
        query.notes = sorted(self.notes)
        return query

    def _union(self, nested: bool = False) -> Union[Query, UnionQuery]:
        """A query, or queries joined by `UNION` (see `_query()`). The columns of a nested
        `UNION` are checked with its parts (see `_resolve()` and `_check_call()`)."""
        queries, positions, keep = [self._query(nested)], [], None
        while self._at_keyword("UNION"):
            pos = self._pos()
            self.i += 1
            all_rows = self._accept_keyword("ALL")
            if not all_rows:
                self._accept_keyword("DISTINCT")
            if keep is not None and all_rows != keep:
                self._fail("a query can't mix UNION and UNION ALL: UNION drops repeated rows "
                           "and UNION ALL keeps them, so use the same one throughout", pos)
            keep = all_rows
            if not self._at_start():
                found = ("but the text ended" if self.i >= len(self.tokens)
                         else f"found {self._peek()!r}")
                self._fail(f"expected a query that starts with {_STARTS} after UNION, {found}")
            queries.append(self._query(nested, joined=True))
            positions.append(pos)
        if not positions:
            return queries[0]
        union = UnionQuery(queries, keep, positions)
        if not nested:
            self._check_columns(union)
        return union

    def _check_columns(self, union: UnionQuery) -> None:
        """Check that the queries of `union` have the same columns, in any order."""

        def columns(query: Query) -> str:
            if not query.columns:
                return "names no variables"
            names = _listing(query.columns)
            return f"returns {names}" if query.returns is not None else f"names {names}"

        first = union.queries[0]
        for query, pos in zip(union.queries[1:], union.positions):
            if set(query.columns) != set(first.columns):
                self._fail(f"the queries of a UNION must return the same columns, in any order: "
                           f"the first {columns(first)}, but this one {columns(query)}",
                           pos if query.returns is None else query.returns.pos)

    def _query(self, nested: bool = False, joined: bool = False) -> Query:
        """A query, or with `nested`, the query in a subquery's braces, up to its `}` (which
        may end with `WITH`, `UNWIND` or `CALL`). Either ends at a `UNION`, which joins it to
        the next (and `joined` is set for a query after one). The parts of a nested query are
        checked later, with the variables of the query around it (see `_resolve()` and
        `_check_call()`)."""
        if not self._at_start():
            if self.i >= len(self.tokens):
                self._fail(f"a query starts with {_STARTS}, but the text is empty")
            kind, word, _ = self.tokens[self.i]
            reason = _unsupported(word.upper()) if kind == "name" else None
            self._fail(reason or f"a query starts with {_STARTS}, found {word!r}")
        previous: Optional[Query] = None
        while True:
            clauses: list[Clause] = []
            feeds: list[Feed] = []
            while self._at_clause():
                pos = self._pos()
                if self._at_feed():
                    if clauses:
                        break  # it starts the next part
                    feeds.append(self._feed())
                    continue
                optional = self._accept_keyword("OPTIONAL")
                self._expect_keyword("MATCH")
                patterns = [self._pattern(create=False)]
                while self._accept(","):
                    patterns.append(self._pattern(create=False))
                where = self._expr() if self._accept_keyword("WHERE") else None
                clauses.append(Clause(patterns, where, optional, pos))
            returns, pos = None, self._pos()
            if self._at_feed():
                # after MATCH, as if after WITH *
                returns = Return([], pos=pos, star=True, keyword="UNWIND")
            elif self._accept_keyword("WITH"):
                returns = self._return(pos, "WITH")
                if self._accept_keyword("WHERE"):
                    returns.where = self._expr()
            else:
                break
            part = Query(clauses, returns, previous=previous, feeds=feeds)
            if not nested:
                self._check_variables(part)
            previous = part
        if self._accept_keyword("RETURN"):
            returns = self._return(pos)
        union = self._at_keyword("UNION")
        if nested:
            ended = union or self._peek() == "}" and self.tokens[self.i][0] == "punct"
            end = "'}' to close the subquery"
        else:
            if not union:
                self._accept(";")
            ended = union or self.i >= len(self.tokens)
            end = "the end of the query"
        after_unwind = bool(feeds) and not clauses and returns is None
        after_with = previous is not None and not clauses and not feeds and returns is None
        # a procedure call that is the whole query returns its columns
        alone = (ended and after_unwind and previous is None and len(feeds) == 1
                 and isinstance(feeds[0], ProcedureCall) and not (nested or union or joined))
        if ended and after_with and not nested:
            self._fail("a query can't end with WITH; finish it with RETURN (or MATCH)",
                       previous.returns.pos)
        if ended and after_unwind and not nested and not alone:
            last = feeds[-1]
            what = ("UNWIND" if isinstance(last, Unwind) else "CALL { }"
                    if isinstance(last, CallSubquery) else f"CALL {last.name}()")
            self._fail(f"a query can't end with {what}; finish it with RETURN (or MATCH)",
                       last.pos)
        if not ended:
            # only a subquery can be cut off: its `}` is missing
            kind, word, _ = (self.tokens[self.i] if self.i < len(self.tokens)
                             else ("end", None, None))
            upper = word.upper() if kind == "name" else None
            reason = None if upper is None else _unsupported(upper)
            if upper == "UNION":
                # (any other UNION ends the query)
                reason = "UNION joins two queries, so it can't follow the ';' that ends one"
            if upper in ("ORDER", "SKIP", "LIMIT"):
                what = "ORDER BY" if upper == "ORDER" else upper
                if after_with:
                    reason = ("ORDER BY, SKIP and LIMIT come after WITH, in that order, and "
                              "before its WHERE")
                elif returns is None:
                    reason = f"{what} needs a RETURN before it (RETURN * returns every variable)"
                else:
                    reason = "ORDER BY, SKIP and LIMIT come after RETURN, in that order"
            if upper == "WHERE" and after_unwind:
                last = feeds[-1]
                what = ("UNWIND" if isinstance(last, Unwind) else "CALL { }"
                        if isinstance(last, CallSubquery) else "a CALL without YIELD")
                reason = (f"{what} has no WHERE; to keep only some rows, follow it with WITH * "
                          "WHERE ...")
            if reason is None:
                last = previous.returns if after_with else returns
                if after_unwind:
                    options = ["MATCH", "UNWIND", "WITH", "RETURN"] + ([end] if nested else [])
                elif last is None:
                    options = ["MATCH", "UNWIND", "WITH", "RETURN", end]
                    if not clauses[-1].where:
                        options.insert(0, "WHERE")
                else:
                    options = (["MATCH", "UNWIND", "WITH", "RETURN"] + ([end] if nested else [])
                               if after_with else [end])
                    if after_with and last.where is None:
                        options.insert(0, "WHERE")
                    if last.where is None:
                        tail = (["ORDER BY"] if not last.order else []) + ["SKIP", "LIMIT"]
                        if last.limit is not None:
                            tail = []
                        elif last.skip is not None:
                            tail = ["LIMIT"]
                        options[:0] = tail
                expected = (options[0] if len(options) == 1 else
                            ", ".join(options[:-1]) + " or " + options[-1])
                found = "but the text ended" if word is None else f"found {word!r}"
                reason = f"expected {expected}, {found}"
            self._fail(reason)
        query = Query(clauses, returns, previous=previous, feeds=feeds)
        for part in query.parts:
            for feed in part.feeds:
                if isinstance(feed, ProcedureCall) and feed.every and not alone:
                    _, columns, _, arguments = _PROCEDURES[feed.name.lower()]
                    written = f"{feed.name}({'...' if arguments else ''})"
                    self._fail(f"CALL {written} in a larger query needs YIELD to name the "
                               f"columns it uses (not YIELD *), as in CALL {written} YIELD "
                               f"{', '.join(columns)}", feed.pos)
        if not nested:
            self._check_variables(query)
        return query

    def _undefined(self, query: Query, name: str, pos: int, extra: str = "") -> None:
        """Fail on the variable `name`, which `query` doesn't define."""
        earlier = query.previous
        while earlier is not None:
            if name in earlier.variables:
                self._fail(f"the variable `{name}` isn't carried over by the WITH before it; "
                           "list it in that WITH to use it after", pos)
            earlier = earlier.previous
        words = (["MATCH"] + (["UNWIND"] if any(isinstance(f, Unwind) for f in query.feeds)
                              else [])
                 + (["CALL"] if any(not isinstance(f, Unwind) for f in query.feeds) else [])
                 + (["WITH"] if query.previous is not None else []))
        where = words[0] if len(words) == 1 else ", ".join(words[:-1]) + " or " + words[-1]
        if name in self._inner:
            extra += (f"; a new variable in a pattern or subquery in an expression, as `{name}` "
                      "is, is only defined inside it")
        if name in self._outer:
            extra += (f"; the query around this CALL {{ }} defines `{name}`, but the subquery "
                      f"only sees the variables it imports, as in CALL ({name}) {{ ... }}")
        self._fail(f"the variable `{name}` isn't defined in {where}{extra}", pos)

    def _check_variables(self, query: Query) -> None:
        kinds = query.variables
        if query.previous is not None:
            query.inputs, query.lists = self._carried(query.previous)
        # (the first part of a subquery has inputs too: its imports)
        kinds.update(query.inputs)
        for feed in query.feeds:
            if isinstance(feed, CallSubquery):
                self._check_call(query, feed)
                continue
            if isinstance(feed, ProcedureCall):
                self._check_procedure(query, feed)
                continue
            self._resolve(feed.expr, kinds, query.lists)
            for var in _free(feed.expr):
                if var.name not in kinds:
                    self._undefined(query, var.name, var.pos)
            if feed.variable in kinds:
                self._fail(f"the variable `{feed.variable}` is already defined, so UNWIND "
                           "can't define it again; name it differently", feed.pos)
            kinds[feed.variable] = _item_kind(feed.expr, kinds, query.lists)
            self._items.add(feed.variable)
        # every pattern variable, to tell a WHERE that looks ahead from one that has a typo
        anywhere = {part.variable for pattern in query.patterns
                    for part in [*pattern.nodes, *pattern.rels, pattern]}
        for clause in query.clauses:
            in_clause: set[str] = set()
            for pattern in clause.patterns:
                name = pattern.variable
                if name is not None:
                    known = kinds.get(name)
                    if known == "path":
                        self._fail(f"the path variable `{name}` is defined twice", pattern.pos)
                    if known == "value":
                        self._value_in_pattern(name, pattern.pos)
                    if known is not None:
                        what = "node" if known == "node" else "relationship"
                        self._fail(f"`{name}` is used for both a path and a {what}", pattern.pos)
                    kinds[name] = "path"
                parts: list[Union[NodePattern, RelPattern]] = [pattern.nodes[0]]
                for rel, node in zip(pattern.rels, pattern.nodes[1:]):
                    parts += [rel, node]
                for part in parts:
                    self._check_part(part, kinds, in_clause)
            # the property values of the patterns see every variable of the clause
            for pattern in clause.patterns:
                for element in [*pattern.nodes, *pattern.rels]:
                    for value in element.props.values():
                        self._check_reads(query, value, anywhere,
                                          "a pattern's properties see their")
            self._check_reads(query, clause.where, anywhere, "a WHERE sees its")
        if query.returns is not None:
            self._check_return(query, kinds)

    def _check_reads(self, query: Query, expr: Optional[Expr], anywhere: set,
                     what: str) -> None:
        """Check the variables that `expr`, in a clause of `query`, reads, where `anywhere`
        holds every pattern variable of the part, to tell one that looks ahead from a typo."""
        if expr is None:
            return
        kinds = query.variables
        self._resolve(expr, kinds, query.lists)
        for sub in _free(expr):
            if sub.name not in kinds:
                if sub.name in anywhere:
                    self._fail(f"the variable `{sub.name}` is only defined in a later MATCH; "
                               f"{what} own MATCH and the ones before it", sub.pos)
                self._undefined(query, sub.name, sub.pos)

    def _check_call(self, query: Query, call: CallSubquery) -> None:
        """Check `call`, a `CALL { }` of the part `query`, with the variables defined before it:
        find its imports and check the parts of its queries in order (see `CallSubquery`),
        then add its columns to the variables of `query`."""
        kinds, lists = query.variables, query.lists
        listed: list[str] = []
        for var in call.scope or ():
            if var.name not in kinds:
                self._undefined(query, var.name, var.pos)
            if var.name in listed:
                self._fail(f"CALL imports `{var.name}` twice", var.pos)
            listed.append(var.name)
        queries = branches(call.query)
        found, imported, hidden = [], set(), []
        outer = self._outer
        for branch in queries:
            parts = branch.parts
            first = parts[0]
            if call.star:
                names = set(kinds)
            elif call.scope is not None:
                names = set(listed)
            elif first.clauses or first.feeds or first.returns.keyword != "WITH":
                names = set()
            elif first.returns.star:
                names = set(kinds)
            else:
                # an importing WITH
                returns = first.returns
                names = set().union(*map(_names_in, [item.expr for item in returns.items]
                                                    + [key.expr for key in returns.order]))
            first.inputs = {name: kind for name, kind in kinds.items() if name in names}
            first.lists = {name: kind for name, kind in lists.items() if name in first.inputs}
            imported |= set(first.inputs)
            self._outer = set(kinds) - set(first.inputs)
            for part in parts:
                self._check_variables(part)
            self._outer = outer
            hidden += [name for name in kinds if name in _query_names(branch)
                       and name not in first.inputs and name not in hidden]
            found.append(_carried_kinds(branch))
        if isinstance(call.query, UnionQuery):
            self._check_columns(call.query)
        call.imports = [name for name in kinds if name in imported]
        for name in found[0][0]:
            own = [columns[name] for columns, _ in found]
            call.columns[name] = own[0] if len(set(own)) == 1 else "value"
            held = {column_lists.get(name, columns[name]) for columns, column_lists in found}
            if call.columns[name] == "value" and len(held) == 1 and held <= {"nodes",
                                                                           "relationships"}:
                call.lists[name] = held.pop()
        if hidden:
            are, ones, them = (("are new variables", "those", "them") if len(hidden) > 1
                               else ("is a new variable", f"the `{hidden[0]}`", "it"))
            scope = ", ".join([*call.imports, *hidden])
            self.notes.append((call.pos, f"{_listing(hidden)} in this CALL {{ }} {are}, not "
                               f"{ones} of the query around it, since the subquery doesn't "
                               f"import {them}; to import {them}, write CALL ({scope}) {{ ... }}"))
        for item in queries[0].returns.items:
            if item.name in kinds:
                self._fail(f"the variable `{item.name}` is already defined, so CALL {{ }} can't "
                           "return a column of that name; name the column differently, as in "
                           "RETURN ... AS other", item.pos)
        kinds.update(call.columns)
        lists.update(call.lists)

    def _check_procedure(self, query: Query, call: ProcedureCall) -> None:
        """Check `call`, a procedure call of the part `query`, and add the variables it yields
        to those of `query`."""
        kinds = query.variables
        for arg in call.args:
            self._check_reads(query, arg, set(), "")
        _, columns, column_kinds, _ = _PROCEDURES[call.name.lower()]
        for column, variable, pos in call.yields:
            if variable in kinds:
                self._fail(f"the variable `{variable}` is already defined, so YIELD can't define "
                           f"it again; name it differently, as in YIELD {column} AS other", pos)
            kinds[variable] = column_kinds[columns.index(column)]
        self._check_reads(query, call.where, set(), "")

    def _carried(self, part: Query) -> tuple[dict[str, str], dict[str, str]]:
        """The columns that the `WITH` of `part` carries to the next part, and their kinds, and
        those of its lists of nodes or relationships (see `_carried_kinds()`), after checking
        its `WHERE` (which sees only those columns)."""
        carried, lists = _carried_kinds(part)
        where = part.returns.where
        self._resolve(where, carried, lists)
        for sub in _free(where) if where is not None else ():
            if sub.name not in carried:
                if sub.name in part.variables:
                    self._fail(f"the WHERE of WITH sees only the columns of WITH, and `{sub.name}` "
                               "isn't one; list it in the WITH to use it", sub.pos)
                self._undefined(part, sub.name, sub.pos)
        return carried, lists

    def _resolve(self, expr: Optional[Expr], kinds: dict[str, str],
                 lists: Optional[dict[str, str]] = None) -> None:
        """Check the subqueries in `expr`, where the query around them has the variables
        `kinds` (and the lists `lists`, as in `Query.lists`): each imports those of its names
        that are there, and then its parts are checked in order, the first with the imports as
        its inputs. The percentile of an aggregation reads no variables, and nor do the
        subqueries in it. A list comprehension, list predicate or `reduce()` gets the kind of
        its variable (see `_item_kind()`), which the expressions that see it see too."""
        if expr is None:
            return
        lists = {} if lists is None else lists
        if isinstance(expr, Aggregate) and expr.percentile is not None:
            self._resolve(expr.arg, kinds, lists)
            self._resolve(expr.percentile, {})
            return
        if isinstance(expr, (Comprehension, Reduce)):
            if isinstance(expr, Reduce):
                self._resolve(expr.init, kinds, lists)
            self._resolve(expr.source, kinds, lists)
            expr.kind = _item_kind(expr.source, kinds, lists)
            self._items.add(expr.variable)
            inner = {**kinds, expr.variable: expr.kind}
            hidden = {expr.variable}
            if isinstance(expr, Reduce):
                inner[expr.accumulator] = "value"
                hidden.add(expr.accumulator)
            inner_lists = {name: kind for name, kind in lists.items() if name not in hidden}
            for sub, _ in _scoped(expr)[1 if isinstance(expr, Comprehension) else 2:]:
                self._resolve(sub, inner, inner_lists)
            return
        if not isinstance(expr, Subquery):
            for sub in _children(expr):
                self._resolve(sub, kinds, lists)
            return
        expr.imports = [Var(name, expr.pos) for name in kinds if name in expr.names]
        for query in branches(expr.query):
            # each query of a UNION imports the names it uses
            parts, names = query.parts, _query_names(query)
            parts[0].inputs = {name: kind for name, kind in kinds.items() if name in names}
            parts[0].lists = {name: kind for name, kind in lists.items()
                              if name in parts[0].inputs}
            for part in parts:
                self._check_variables(part)
            self._inner.update(name for part in parts for name in part.variables
                               if name not in kinds)
        if isinstance(expr.query, UnionQuery):
            self._check_columns(expr.query)
        returns = branches(expr.query)[0].returns
        if expr.form == "collect" and len(returns.items) != 1:
            self._fail(f"COLLECT {{ }} gives a list of the values of one column, but its RETURN "
                       f"has {len(returns.items)}", returns.pos)

    def _value_in_pattern(self, name: str, pos: int) -> None:
        if name in self._items:
            self._fail(f"`{name}` takes the items of a list that may hold values other than "
                       "nodes or relationships, so it can't be used in a pattern", pos)
        self._fail(f"`{name}` holds a value that WITH carries over, not a node or relationship, "
                   "so it can't be used in a pattern", pos)

    def _check_return(self, query: Query, kinds: dict[str, str]) -> None:
        """Check the variables of `RETURN` (or `WITH`) and what follows it, list the variables of
        `RETURN *`, and replace the column names in `ORDER BY` with their expressions."""
        returns = query.returns
        word = returns.keyword
        verb, listed = ("return", "returned") if word == "RETURN" else ("list", "listed")
        if returns.star:
            if not kinds and word != "UNWIND":
                self._fail(f"{word} * {verb}s every named variable, but the query names none",
                           returns.pos)
            returns.items[:0] = [ReturnItem(Var(name, returns.pos), name, returns.pos)
                                 for name in kinds]
        columns: dict[str, Expr] = {}
        for item in returns.items:
            self._resolve(item.expr, kinds, query.lists)
            for sub in _free(item.expr):
                if sub.name not in kinds:
                    self._undefined(query, sub.name, sub.pos)
            if item.name in columns:
                self._fail(f"the column {item.name!r} is {listed} twice", item.pos)
            columns[item.name] = item.expr
        returned = list(columns.values())
        grouping = [expr for expr in returned if not aggregates_in(expr)]
        aggregating = len(grouping) < len(returned)

        def grouped(expr: Expr, bound: frozenset = frozenset()) -> None:
            # beside an aggregation, a column can only use the grouping keys (and the
            # variables of the list comprehensions in it)
            if expr in grouping or isinstance(expr, Aggregate):
                return
            if isinstance(expr, MapProjection) and aggregates_in(expr):
                # its subject and its other values are grouping keys (see `implicit_keys()`)
                for _, value in expr.items:
                    if value is not None and aggregates_in(value):
                        grouped(value, bound)
                return
            if isinstance(expr, Var) and expr.name not in bound:
                self._fail(f"`{expr.name}` is used beside an aggregation, so it must be a grouping "
                           f"key: {verb} `{expr.name}` (or the expression it's in) as a column "
                           "of its own", expr.pos)
            for sub, names in _scoped(expr):
                grouped(sub, bound | set(names))

        if aggregating:
            for expr in returned:
                grouped(expr)
        after = f"{word} DISTINCT" if returns.distinct else "an aggregation"

        def check(expr: Expr, bound: frozenset = frozenset()) -> None:
            # after DISTINCT or an aggregation, a key can only be made of returned columns
            if expr in returned or isinstance(expr, Var) and (expr.name in columns
                                                              or expr.name in bound):
                return
            if isinstance(expr, Aggregate):
                self._fail(f"ORDER BY can only sort by an aggregation that {word} {verb}s; "
                           f"{verb} {expr.name}() as a column, and sort by its name", expr.pos)
            if isinstance(expr, Var) and (returns.distinct or aggregating):
                self._fail(f"after {after}, ORDER BY can only use the {listed} columns, and "
                           f"`{expr.name}` isn't one", expr.pos)
            for sub, names in _scoped(expr):
                check(sub, bound | set(names))

        for key in returns.order:
            for sub in walk(key.expr):
                if isinstance(sub, Subquery):
                    # it reads variables, so a column it names must be the variable itself
                    for name in sorted(sub.names & set(columns)):
                        if columns[name] != Var(name):
                            self._fail(f"a subquery in ORDER BY reads the variables of the query, "
                                       f"not the columns of {word}, and `{name}` is a column; "
                                       f"sort by the column, or name it differently", sub.pos)
            self._resolve(key.expr, kinds, query.lists)
            for sub in _free(key.expr):
                if sub.name not in kinds and sub.name not in columns:
                    self._undefined(query, sub.name, sub.pos, f", or as a column of {word}")
            check(key.expr)
            key.expr = substitute(key.expr, columns)
        for what, expr in (("SKIP", returns.skip), ("LIMIT", returns.limit)):
            # a count reads no variables, and nor do the subqueries in it
            self._resolve(expr, {})
            for sub in _free(expr) if expr is not None else ():
                self._fail(f"{what} can't use the variable `{sub.name}`; it takes a number or a "
                           "parameter", sub.pos)

    def _check_part(self, part: Union[NodePattern, RelPattern], kinds: dict[str, str],
                    in_clause: set[str]) -> None:
        """Record the kind of a pattern element's variable, and check how it's reused."""
        name = part.variable
        if name is None:
            return
        if isinstance(part, NodePattern):
            kind = "node"
        else:
            kind = "relationship" if part.length is None else "relationships"
        known = kinds.get(name)
        if known is None:
            kinds[name] = kind
        elif known == "value":
            self._value_in_pattern(name, part.pos)
        elif known == "path":
            what = "node" if kind == "node" else "relationship"
            self._fail(f"`{name}` is a path variable, so it can't also be a {what}", part.pos)
        elif (known == "node") != (kind == "node"):
            self._fail(f"`{name}` is used for both a node and a relationship", part.pos)
        elif kind != "node" and name in in_clause:
            # a row matches each relationship once, so its variable can't repeat in a clause
            self._fail(f"the relationship variable `{name}` is used more than once in one MATCH",
                       part.pos)
        elif "relationships" in (known, kind):
            self._fail(f"the variable-length relationship `{name}` can't be used again in a "
                       "later MATCH", part.pos)
        in_clause.add(name)

    def _return(self, start: int, keyword: str = "RETURN") -> Return:
        returns = Return([], self._accept_keyword("DISTINCT"), start, keyword=keyword)
        self._projecting = True  # where aggregating functions get their own error
        returns.star = self._accept("*")
        if not returns.star or self._accept(","):
            while True:
                pos = self._pos()
                expr = self._expr()
                if self._accept_keyword("AS"):
                    name = self._name("a column name")
                elif isinstance(expr, Var):
                    name = expr.name
                elif keyword == "WITH":
                    # as in Neo4j, since the name is how the rest of the query reads the column
                    self._fail("WITH needs a name for each expression that isn't a variable, as "
                               "in WITH a.name AS name", pos)
                elif (isinstance(expr, Prop) and isinstance(expr.subject, Var)
                      and not expr.subscript):
                    name = f"{expr.subject.name}.{expr.key}"
                else:
                    name = self.text[pos:self._end()]
                returns.items.append(ReturnItem(expr, name, pos))
                if not self._accept(","):
                    break
        if self._accept_keyword("ORDER"):
            self._expect_keyword("BY")
            while True:
                pos = self._pos()
                key = SortItem(self._expr(), pos=pos)
                if self._accept_keyword("DESC") or self._accept_keyword("DESCENDING"):
                    key.descending = True
                elif not self._accept_keyword("ASC"):
                    self._accept_keyword("ASCENDING")
                returns.order.append(key)
                if not self._accept(","):
                    break
        self._projecting = False
        if self._accept_keyword("SKIP"):
            returns.skip = self._expr()
        if self._accept_keyword("LIMIT"):
            returns.limit = self._expr()
        return returns

    def _end(self) -> int:
        """The end of the last token read."""
        _, text, pos = self.tokens[self.i - 1]
        return pos + len(text)

    def _feed(self) -> Feed:
        """`UNWIND expr AS variable`, `[OPTIONAL] CALL [(scope)] { query }` or `[OPTIONAL] CALL
        name(args) [YIELD ...]`."""
        pos = self._pos()
        if self._accept_keyword("UNWIND"):
            expr = self._expr()
            self._expect_keyword("AS")
            return Unwind(expr, self._name("a variable"), pos)
        optional = self._accept_keyword("OPTIONAL")
        self._expect_keyword("CALL")
        if self._peek() in ("(", "{") and self.tokens[self.i][0] == "punct":
            return self._call_subquery(optional, pos)
        return self._procedure(optional, pos)

    def _call_subquery(self, optional: bool, pos: int) -> CallSubquery:
        """The rest of `[OPTIONAL] CALL [(scope)] { query }`, after `CALL`. Its parts are checked
        later (see `_check_call()`)."""
        call = CallSubquery(None, optional=optional, pos=pos)
        if self._accept("("):
            call.scope = []
            if self._accept("*"):
                call.star = True
            elif self._peek() != ")":
                while True:
                    var_pos = self._pos()
                    call.scope.append(Var(self._name("a variable to import"), var_pos))
                    if not self._accept(","):
                        break
            self._expect(")", "',' or ')' in the variables CALL imports")
        self._expect("{", "'{' to start the subquery")
        if not self._at_start():
            found = ("but the text ended" if self.i >= len(self.tokens)
                     else f"found {self._peek()!r}")
            kind = self.tokens[self.i][0] if self.i < len(self.tokens) else None
            reason = _unsupported(self._peek().upper()) if kind == "name" else None
            self._fail(reason or f"CALL {{ }} holds a query that starts with {_STARTS}, {found}")
        call.query = self._union(nested=True)
        self._expect("}", "'}' to close the subquery")
        if self._at_keyword("IN"):
            self._fail("CALL { } IN TRANSACTIONS writes in batches, and a query only reads the "
                       "graph")
        if any(query.returns is None for query in branches(call.query)):
            what = "each query of its UNION" if isinstance(call.query, UnionQuery) else "it"
            self._fail(f"CALL {{ }} gives rows of the columns of its RETURN, so {what} needs "
                       "one, as in CALL { MATCH (a)-->(b) RETURN b }", pos)
        return call

    def _procedure(self, optional: bool, pos: int) -> ProcedureCall:
        """The rest of `[OPTIONAL] CALL name(args) [YIELD column [AS variable], ... [WHERE
        where]]`, or of `YIELD *`, after `CALL`."""
        written = self._name("a procedure name, or '{' to start a subquery")
        while self._accept("."):
            written += "." + self._name("the rest of the procedure name")
        known = _PROCEDURES.get(written.lower())
        if known is None:
            self._fail(_unknown_procedure(written), pos)
        name, columns, _, arguments = known
        args: list[Expr] = []
        if self._accept("("):
            if not self._accept(")"):
                args.append(self._expr())
                while self._accept(","):
                    args.append(self._expr())
                self._expect(")", "',' or ')' in the arguments")
        if len(args) != len(arguments):
            if not arguments:
                self._fail(f"{name}() takes no arguments", pos)
            self._fail(f"{name}() takes {_arity(len(arguments), len(arguments))}, "
                       f"{_listing(arguments).replace('`', '')}, not {len(args)}", pos)
        call = ProcedureCall(name, args, optional=optional, pos=pos)
        if self._accept_keyword("YIELD"):
            if self._accept("*"):
                call.every = True
            else:
                while True:
                    column_pos = self._pos()
                    column = self._name(f"a column of {name}()")
                    if column not in columns:
                        self._fail(f"{name}() has no column `{column}`; its columns are "
                                   f"{_listing(columns)}", column_pos)
                    variable = self._name("a variable") if self._accept_keyword("AS") else column
                    call.yields.append((column, variable, column_pos))
                    if not self._accept(","):
                        break
            if self._accept_keyword("WHERE"):
                call.where = self._expr()
        else:
            call.every = True
        if call.every:
            call.yields = [(column, column, pos) for column in columns]
        return call

    # --- patterns -------------------------------------------------------------

    def _pattern(self, create: bool) -> Pattern:
        """A chain of nodes and relationships, and in a query, `p = chain` or
        `[p =] shortestPath(chain)` (or `allShortestPaths`)."""
        start = self._pos()
        variable = None
        if (self._at_name() and self.i + 1 < len(self.tokens)
                and self.tokens[self.i + 1][:2] == ("punct", "=")):
            if create:
                self._fail("a path variable (p = ...) can only be used in a query")
            variable = self._name("a path variable")
            self.i += 1  # the `=`
        word = self._peek() if self._at_name() else None
        if (not create and word is not None and word.lower() in _SHORTEST
                and self.i + 1 < len(self.tokens) and self.tokens[self.i + 1][1] == "("):
            name, pos = _SHORTEST[word.lower()], self._pos()
            self.i += 2  # the name and `(`
            pattern = self._chain(create)
            self._expect(")", f"')' to close {name}()")
            if len(pattern.rels) != 1:
                self._fail(f"{name}() takes a pattern with one relationship, such as "
                           "(a)-[*]-(b)", pos)
            rel = pattern.rels[0]
            if rel.length is None:
                self._fail(f"{name}() needs a variable-length relationship, such as -[*]- or "
                           "-[:KNOWS*..5]-", rel.pos)
            if rel.length[0] > 1:
                self._fail(f"{name}() finds paths of at least 0 or 1 relationships, not "
                           f"{rel.length[0]}", rel.pos)
            pattern.shortest = "all" if name == "allShortestPaths" else "one"
        else:
            pattern = self._chain(create)
        pattern.variable, pattern.pos = variable, start
        return pattern

    def _chain(self, create: bool) -> Pattern:
        """A chain of nodes and relationships. In a query, a quantified path pattern, as in
        `(a) (()-[:R]->()){1,3} (b)`, is a variable-length relationship (see `_quantified()`),
        between the nodes either side of it, or anonymous ones at the ends of the chain. A
        parenthesized path that isn't quantified, with an optional `WHERE`, is a whole chain
        (see `Pattern.where`)."""
        pattern = Pattern([])
        if not create and self._at_group():
            inner, where, length, pos = self._group()
            if length is None:
                if self._peek() in ("(", "-", "<"):
                    self._fail("a parenthesized path that isn't quantified is a whole pattern, "
                               "as in MATCH ((a)-->(b) WHERE ...)", pos)
                inner.where = where
                return inner
            pattern.nodes.append(NodePattern(pos=pos))
            pattern.rels.append(self._quantified(inner, where, length, pos))
        else:
            pattern.nodes.append(self._node(create))
        while True:
            if len(pattern.nodes) == len(pattern.rels):
                # the node a quantified path pattern ends at, written or not
                written = self._peek() == "(" and not self._at_group()
                pattern.nodes.append(self._node(create) if written
                                     else NodePattern(pos=self._pos()))
            elif not create and self._at_group():
                inner, where, length, pos = self._group()
                if length is None:
                    self._fail("a parenthesized path that isn't quantified is a whole pattern, "
                               "as in MATCH ((a)-->(b) WHERE ...)", pos)
                pattern.rels.append(self._quantified(inner, where, length, pos))
            elif self._peek() in ("-", "<"):
                pattern.rels.append(self._rel(create))
                if not create and self._at_group():
                    self._fail("a relationship ends at a node, not a parenthesized path; put a "
                               "node between them, as in (a)-->() (()-[:R]->()){1,3}", self._pos())
                pattern.nodes.append(self._node(create))
            else:
                return pattern

    def _at_group(self) -> bool:
        """Whether a parenthesized path is next: `(` and then the `(` of a node."""
        tokens, k = self.tokens, self.i
        return (k + 1 < len(tokens) and tokens[k][:2] == ("punct", "(")
                and tokens[k + 1][:2] == ("punct", "("))

    def _group(self) -> tuple[Pattern, Optional[Expr], Optional[tuple[int, Optional[int]]], int]:
        """A parenthesized path, `(chain [WHERE where])`, and the quantifier after it (or
        `None`), with the position of its `(`."""
        pos = self._pos()
        self.i += 1  # the `(`
        inner = self._chain(create=False)
        where = inner.where
        if self._accept_keyword("WHERE"):
            found = self._expr()
            where = found if where is None else BoolOp("AND", [where, found], where.pos)
        inner.where = None
        self._expect(")", "')' to close the parenthesized path")
        return inner, where, self._quantifier(), pos

    def _quantifier(self) -> Optional[tuple[int, Optional[int]]]:
        """A quantifier, `{m,n}`, `{m,}`, `{,n}`, `{n}`, `+` or `*`, as `(min, max)` (see
        `RelPattern.length`), or `None` when none is next."""
        pos = self._pos()
        if self._accept("+"):
            return 1, None
        if self._accept("*"):
            return 0, None
        tokens, k = self.tokens, self.i
        if not (self._peek() == "{" and k + 1 < len(tokens)
                and (tokens[k + 1][0] == "number" or tokens[k + 1][:2] == ("punct", ","))):
            return None
        self.i += 1  # the `{`
        low = self._hops() if self._at_number() else None
        high = low
        if self._accept(","):
            high = self._hops() if self._at_number() else None
        self._expect("}", "'}' to close the quantifier")
        low = 0 if low is None else low
        if high is not None and low > high:
            self._fail(f"a quantifier's least count, {low}, can't be more than its most, "
                       f"{high}; write {{{high},{low}}}", pos)
        return low, high

    def _quantified(self, inner: Pattern, where: Optional[Expr],
                    length: tuple[int, Optional[int]], pos: int) -> RelPattern:
        """The quantified path pattern `inner`, repeated `length` times, as the variable-length
        relationship it stands for: it must be one relationship between bare nodes, as in
        `(()-[r:R]->()){1,3}`, which is `-[r:R*1..3]->`."""
        if where is not None:
            self._fail("a WHERE inside a quantified path pattern isn't supported; put the "
                       "condition in the relationship's properties, or test every relationship "
                       "of the list, as in WHERE all(x IN r WHERE x.weight > 1)", where.pos)
        nodes = inner.nodes
        if inner.variable is not None or inner.shortest is not None or len(inner.rels) != 1 or any(
                node.variable or node.labels or node.test or node.props for node in nodes):
            self._fail("a quantified path pattern is supported for one relationship between "
                       "bare nodes, as in (a) (()-[:R]->()){1,3} (b), the same as "
                       "(a)-[:R*1..3]->(b)", pos)
        rel = inner.rels[0]
        if rel.length is not None:
            self._fail("a quantified path pattern can't hold a variable-length relationship",
                       rel.pos)
        rel.length = length
        return rel

    def _node(self, create: bool) -> NodePattern:
        start = self._pos()
        self._expect("(", "'(' to start a node")
        variable = self._name("a variable") if self._at_name() else None
        labels, label_pos, test = self._labels(create)
        self._no_parameter_map()
        props, prop_pos = self._map(create) if self._peek() == "{" else ({}, {})
        self._expect(")", "')' to end the node")
        return NodePattern(variable, labels, props, start, label_pos, prop_pos, test)

    def _no_parameter_map(self) -> None:
        """Fail at a parameter that stands for the properties of a node or relationship, as in
        `(n $props)`, which Neo4j doesn't allow in a pattern that matches either."""
        if self.i < len(self.tokens) and self.tokens[self.i][0] == "param":
            self._fail("a parameter can't stand for the properties in a pattern; give each "
                       "one, as in (n {name: $p.name})", self._pos())

    def _labels(self, create: bool, expression: bool = False,
                rel: bool = False) -> tuple[list[tuple[str, ...]], list[int], Optional[LabelTest]]:
        """The label groups (see `NodePattern.labels`), the position of each label, and the
        label expression when it isn't groups (see `LabelTest`), or with `rel`, those of a
        relationship's types, with the groups as one group of its alternatives. In an
        `expression`, a `|` that isn't followed by a label, as in `[(a)-->(b) WHERE b:X |
        b.name]`, ends them."""
        positions: list[int] = []
        tests = []
        while self._accept(":"):
            if rel and tests:
                self._fail("a relationship has a single type; write :A|B to match either")
            tests.append(self._label_or(create, expression, rel, positions, False))
        if not tests:
            return [], positions, None
        test = _joined("and", tests)
        groups = label_groups(test)
        if rel and groups is not None and len(groups) == 1:
            return [groups[0]], positions, None
        if not rel and groups is not None:
            return groups, positions, None
        return [], positions, test

    def _label_or(self, create: bool, expression: bool, rel: bool, positions: list[int],
                  nested: bool) -> LabelTest:
        """A label expression, `A|B`, or one alternative of it (see `_labels()`)."""
        parts = [self._label_and(create, expression, rel, positions)]
        while self._peek() == "|" and (nested or not (expression and self._ends_labels())):
            if create:
                self._fail("a relationship in CREATE needs exactly one type" if rel else
                           "a node in CREATE needs plain labels (:A:B), not alternatives (:A|B)")
            self.i += 1
            self._accept(":")  # the older `:A|:B` spelling
            parts.append(self._label_and(create, expression, rel, positions))
        return _joined("or", parts)

    def _label_and(self, create: bool, expression: bool, rel: bool,
                   positions: list[int]) -> LabelTest:
        """`A&B`, or one part of it (see `_labels()`)."""
        parts = [self._label_not(create, expression, rel, positions)]
        while self._accept("&"):
            if create and rel:
                self._fail("a relationship in CREATE needs exactly one type")
            parts.append(self._label_not(create, expression, rel, positions))
        return _joined("and", parts)

    def _label_not(self, create: bool, expression: bool, rel: bool,
                   positions: list[int]) -> LabelTest:
        """`!A`, `%`, `(...)` or a label (see `_labels()`)."""
        what = "a relationship type" if rel else "a node label"
        if create and self._peek() in ("!", "%", "("):
            self._fail("a relationship in CREATE needs exactly one type" if rel else
                       "a node in CREATE needs plain labels (:A:B), not a label expression")
        if self._accept("!"):
            return ("not", self._label_not(create, expression, rel, positions))
        if self._accept("%"):
            return ("any",)
        if self._accept("("):
            test = self._label_or(create, expression, rel, positions, True)
            self._expect(")", "')' to close the label expression")
            return test
        positions.append(self._pos())
        return ("name", self._name(what))

    def _ends_labels(self) -> bool:
        """Whether the `|` next isn't followed by a label: by a name that isn't then followed by
        `.`, `(` or `[`, or by `:`, `!` or `%`."""
        tokens, k = self.tokens, self.i + 1
        if k < len(tokens) and tokens[k][:2] in (("punct", ":"), ("punct", "!"), ("punct", "%")):
            return False
        if k >= len(tokens) or tokens[k][0] not in ("name", "quoted"):
            return True
        return k + 1 < len(tokens) and tokens[k + 1][:2] in (("punct", "."), ("punct", "("),
                                                            ("punct", "["))

    def _rel(self, create: bool) -> RelPattern:
        start = self._pos()
        back = self._accept("<")
        self._expect("-", "'-' in a relationship")
        rel = RelPattern(pos=start)
        if self._accept("["):
            if self._at_name():
                rel.variable = self._name("a relationship variable")
            if self._peek() == ":":
                types, rel.type_pos, rel.test = self._labels(create, rel=True)
                rel.types = list(types[0]) if types else []
            if self._peek() == "*" and not create:
                rel.length = self._length()
            if rel.length is None:
                # not -[*$n]->, which reads as a length
                self._no_parameter_map()
            if self._peek() == "{":
                rel.props, rel.prop_pos = self._map(create)
            self._expect("]")
        self._expect("-", "'-' in a relationship")
        forward = self._accept(">")
        if back and forward and create:
            self._fail("a relationship can't point both ways", start)
        length = None if create else self._quantifier()
        if length is not None:
            # a quantified relationship, as in -[:R]->{1,3}
            if rel.length is not None:
                self._fail("a relationship can't be both variable-length and quantified; write "
                           "-[*1..3]-> or -[]->{1,3}", start)
            rel.length = length
        # (in a query, `<-->` matches either way, as `--` does)
        rel.direction = "either" if back == forward else "in" if back else "out"
        return rel

    def _length(self) -> tuple[int, Optional[int]]:
        """`*`, `*n`, `*min..max`, `*min..` or `*..max`, as `(min, max)`."""
        pos = self._pos()
        self.i += 1  # the `*`
        low = self._hops() if self._at_number() else None
        if self._accept(".."):
            high = self._hops() if self._at_number() else None
            low = 1 if low is None else low
        elif low is None:
            high, low = None, 1
        else:
            high = low
        if high is not None and low > high:
            self._fail(f"a variable-length relationship can't have more than {high} hops and at "
                       f"least {low}; write *{high}..{low}", pos)
        return low, high

    def _at_number(self) -> bool:
        return self.i < len(self.tokens) and self.tokens[self.i][0] == "number"

    def _hops(self) -> int:
        _, value, pos = self._next("a number of hops")
        if not value.isdigit():
            self._fail(f"a number of hops is a whole number, not {value!r}", pos)
        return int(value)

    def _map(self, create: bool) -> tuple[dict[str, Expr], dict[str, int]]:
        """The properties, and the position of each property name. In a query, a value may be
        any expression but an aggregation (see `_prop_value()`)."""
        self._expect("{")
        out: dict[str, Expr] = {}
        positions: dict[str, int] = {}
        if self._accept("}"):
            return out, positions
        while True:
            pos = self._pos()
            key = self._name("a property name")
            self._expect(":", "':' after the property name")
            if key in out:
                self._fail(f"the property {key!r} is given twice", pos)
            positions[key] = pos
            pos = self._pos()
            if not create:
                out[key] = self._prop_value(pos)
            elif self.i < len(self.tokens) and self.tokens[self.i][0] == "param":
                self._fail("parameters ($name) can only be used in queries")
            else:
                out[key] = Literal(self._stored(self._value(), pos), pos)
            if self._accept(","):
                continue
            self._expect("}", "',' or '}' in the properties")
            return out, positions

    def _prop_value(self, pos: int) -> Expr:
        """A property value of a pattern in a query: a `Literal` when it's a value as `CREATE`
        writes one, and else any expression but an aggregation, which may read the variables
        of its clause and those before it (see `_check_variables()`)."""
        start, value = self.i, _NO_VALUE
        try:
            value = self._value()
        except ValueError:
            pass
        if value is not _NO_VALUE and self._peek() in (",", "}"):
            return Literal(value, pos)
        self.i = start
        outside = self._projecting, self._aggregating
        self._projecting, self._aggregating = False, None
        expr = self._expr()
        self._projecting, self._aggregating = outside
        return expr

    def _stored(self, value: Any, pos: int) -> Any:
        """A value of `CREATE` as an attribute holds it, a duration as a `timedelta`."""
        if isinstance(value, list):
            return [self._stored(v, pos) for v in value]
        if isinstance(value, temporal.Duration):
            if value.months:
                self._fail(f"the duration {value} has months, which an attribute can't hold, "
                           "since a timedelta has none; give it in days, as in "
                           "duration('P30D')", pos)
            return value.to_timedelta()
        return value

    def _value(self) -> Any:
        kind, value, pos = self._next("a value")
        if kind == "string":
            return self._unquote(value, pos)
        if kind == "number":
            return _number(value)
        if value == "-" and self._peek() is not None and self.tokens[self.i][0] == "number":
            return -self._value()
        if kind == "name" and value.lower() in ("true", "false", "null"):
            return {"true": True, "false": False, "null": None}[value.lower()]
        if kind == "name" and value.lower() in temporal.FUNCTIONS and self._peek() == "(":
            return self._temporal_value(value, pos)
        if value == "[":
            items = []
            if self._accept("]"):
                return items
            while True:
                items.append(self._value())
                if self._accept(","):
                    continue
                self._expect("]", "',' or ']' in the list")
                return items
        if value == "{":
            self._fail("a property value can't be a map", pos)
        self._fail(f"expected a value, found {value!r}", pos)

    def _temporal_value(self, fn: str, pos: int) -> Any:
        """A date, time or duration written as a call, as in `date('2015-07-21')`, of its
        ISO 8601 text, a map of its parts, or nothing (the time the text is read)."""
        self._expect("(")
        arg: Any = None
        if self._accept("{"):
            arg = {}
            if not self._accept("}"):
                while True:
                    key = self._name("a key")
                    self._expect(":", "':' after the key")
                    arg[key] = self._value()
                    if self._accept(","):
                        continue
                    self._expect("}", "',' or '}' in the map")
                    break
        elif self._peek() != ")":
            arg_pos = self._pos()
            arg = self._value()
            if not isinstance(arg, str):
                self._fail(f"{fn}() takes ISO 8601 text or a map, not {arg!r}", arg_pos)
        self._expect(")", f"')' to close {fn}()")
        if self._now is None:
            self._now = datetime.datetime.now(datetime.timezone.utc)
        try:
            return temporal.make(fn.lower(), arg, lambda: self._now)
        except temporal.TemporalError as e:
            self._fail(f"{fn}() {e}", pos)

    def _unquote(self, token: str, pos: int) -> str:
        body, out, k = token[1:-1], [], 0
        while k < len(body):
            c = body[k]
            if c != "\\":
                out.append(c)
                k += 1
                continue
            e = body[k + 1]
            if e in _ESCAPES:
                out.append(_ESCAPES[e])
                k += 2
            elif e in "uU":
                width = 4 if e == "u" else 8
                digits = body[k + 2:k + 2 + width]
                if not re.fullmatch(r"[0-9a-fA-F]{%d}" % width, digits):
                    self._fail(f"a bad \\{e} escape in a string", pos + 1 + k)
                out.append(chr(int(digits, 16)))
                k += 2 + width
            else:
                self._fail(f"an unknown escape \\{e} in a string", pos + 1 + k)
        return "".join(out)

    @staticmethod
    def _param_name(token: str) -> str:
        name = token[1:]
        return name[1:-1].replace("``", "`") if name.startswith("`") else name

    # --- expressions ----------------------------------------------------------
    #
    # From the loosest binding to the tightest: OR, XOR, AND, NOT, comparisons, the string, list
    # and null predicates, `+` and `-`, `*`, `/` and `%`, `^`, unary minus and plus, then
    # property lookups, subscripts, slices and label tests. The arithmetic operators group from the left, `^` too
    # (so `2 ^ 3 ^ 2` is 64.0), and `-2 ^ 2` is 4.0, as in openCypher.

    def _expr(self) -> Expr:
        return self._bool_op("OR", self._xor)

    def _xor(self) -> Expr:
        return self._bool_op("XOR", self._and)

    def _and(self) -> Expr:
        return self._bool_op("AND", self._not)

    def _bool_op(self, op: str, operand) -> Expr:
        pos = self._pos()
        operands = [operand()]
        while self._accept_keyword(op):
            operands.append(operand())
        return operands[0] if len(operands) == 1 else BoolOp(op, operands, pos)

    def _not(self) -> Expr:
        pos = self._pos()
        if self._accept_keyword("NOT"):
            return Not(self._not(), pos)
        return self._comparison()

    def _comparison(self) -> Expr:
        first = left = self._predicate()
        parts: list[Expr] = []
        while self._peek() in _COMPARISONS and self.tokens[self.i][0] == "punct":
            op, pos = self.tokens[self.i][1], self.tokens[self.i][2]
            self.i += 1
            right = self._predicate()
            parts.append(Compare(op, left, right, pos))
            left = right
        if not parts:
            return first
        return parts[0] if len(parts) == 1 else BoolOp("AND", parts, first.pos)

    def _predicate(self) -> Expr:
        operand = self._additive()
        while True:
            pos = self._pos()
            if self._accept_keyword("IS"):
                negated = self._accept_keyword("NOT")
                self._expect_keyword("NULL")
                operand = IsNull(operand, negated, pos)
            elif self._accept_keyword("IN"):
                operand = Compare("IN", operand, self._additive(), pos)
            elif self._at_keyword("STARTS") or self._at_keyword("ENDS"):
                word = self.tokens[self.i][1].upper()
                self.i += 1
                self._expect_keyword("WITH")
                operand = Compare(f"{word} WITH", operand, self._additive(), pos)
            elif self._accept_keyword("CONTAINS"):
                operand = Compare("CONTAINS", operand, self._additive(), pos)
            else:
                return operand

    def _additive(self) -> Expr:
        return self._arith(("+", "-"), self._multiplicative)

    def _multiplicative(self) -> Expr:
        return self._arith(("*", "/", "%"), self._power)

    def _power(self) -> Expr:
        return self._arith(("^",), self._unary)

    def _arith(self, ops: tuple[str, ...], operand) -> Expr:
        expr = operand()
        while self._peek() in ops and self.tokens[self.i][0] == "punct":
            op, pos = self.tokens[self.i][1], self.tokens[self.i][2]
            self.i += 1
            expr = Arith(op, expr, operand(), pos)
        return expr

    def _unary(self) -> Expr:
        pos = self._pos()
        if self._peek() in ("-", "+") and self.tokens[self.i][0] == "punct":
            op = self.tokens[self.i][1]
            self.i += 1
            operand = self._unary()
            if (isinstance(operand, Literal) and isinstance(operand.value, (int, float))
                    and not isinstance(operand.value, bool)):
                return Literal(-operand.value if op == "-" else operand.value, pos)
            return Unary(op, operand, pos)
        return self._postfix()

    def _postfix(self) -> Expr:
        expr = self._atom()
        while True:
            pos = self._pos()
            if self._accept("."):
                key_pos = self._pos()
                expr = Prop(expr, self._name("a property name"), expr.pos, key_pos)
            elif self._accept("["):
                start = None if self._peek() == ".." else self._expr()
                if self._accept(".."):
                    end = None if self._peek() == "]" else self._expr()
                    self._expect("]", "']' to close the slice")
                    expr = Slice(expr, start, end, pos)
                else:
                    self._expect("]", "'..' or ']' after the subscript")
                    if isinstance(start, Literal) and isinstance(start.value, str):
                        expr = Prop(expr, start.value, expr.pos, start.pos, subscript=True)
                    else:
                        expr = Index(expr, start, pos)
            elif self._peek() == ":":
                labels, label_pos, test = self._labels(create=False, expression=True)
                expr = HasLabels(expr, labels, pos, label_pos, test)
            else:
                return expr

    def _atom(self) -> Expr:
        if self._starts_pattern():
            pos = self._pos()
            pattern = self._chain(create=False)
            pattern.pos = pos
            query = Query([Clause([pattern], pos=pos)])
            return Subquery("pattern", query, _query_names(query), pos=pos, end=self._end())
        kind, value, pos = self._next("an expression")
        if kind == "string":
            return Literal(self._unquote(value, pos), pos)
        if kind == "number":
            return Literal(_number(value), pos)
        if kind == "param":
            return Param(self._param_name(value), pos)
        if kind == "quoted":
            return Var(value[1:-1].replace("``", "`"), pos)
        if kind == "name":
            upper = value.upper()
            if upper in ("TRUE", "FALSE", "NULL"):
                return Literal({"TRUE": True, "FALSE": False, "NULL": None}[upper], pos)
            if upper in ("COUNT", "EXISTS", "COLLECT") and self._peek() == "{":
                return self._subquery(value, pos)
            if upper == "CASE":
                return self._case(pos)
            if upper in _LIST_PREDICATES and self._accept("("):
                return self._comprehension(upper.lower(), value, pos)
            if upper == "REDUCE" and self._accept("("):
                return self._reduce(value, pos)
            value = self._namespace(value)
            if self._accept("("):
                if value.lower() in _AGGREGATES:
                    return self._aggregate(value, pos)
                args: list[Expr] = []
                if not self._accept(")"):
                    args.append(self._expr())
                    while self._accept(","):
                        args.append(self._expr())
                    self._expect(")", "',' or ')' in the arguments")
                if len(args) == 1 and isinstance(args[0], Subquery) and args[0].form == "pattern":
                    pattern = args[0]
                    if value.lower() == "exists":
                        return replace(pattern, form="exists", pos=pos, end=self._end())
                    if value.lower() in ("size", "length"):
                        self._fail(f"{value}() of a pattern isn't supported, since a pattern in "
                                   "an expression is true or false; to count its matches, write "
                                   f"COUNT {{ {self.text[pattern.pos:pattern.end]} }}", pos)
                return Call(value, args, pos)
            if upper in _RESERVED:
                self._fail(f"expected an expression, found {value!r}", pos)
            if self._peek() == "{" and self.tokens[self.i][0] == "punct":
                return self._map_projection(Var(value, pos))
            return Var(value, pos)
        if value == "(":
            expr = self._expr()
            self._expect(")", "')' to close the parenthesis")
            return expr
        if value == "[":
            tokens, k = self.tokens, self.i
            if (self._at_name() and k + 1 < len(tokens) and tokens[k + 1][0] == "name"
                    and tokens[k + 1][1].upper() == "IN"):
                return self._comprehension("list", "a list comprehension", pos)
            if self._starts_pattern() or (
                    self._at_name() and k + 1 < len(tokens) and tokens[k + 1][:2] == ("punct", "=")
                    and self._starts_pattern(k + 2)):
                return self._pattern_comprehension(pos)
            items: list[Expr] = []
            if not self._accept("]"):
                items.append(self._expr())
                while self._accept(","):
                    items.append(self._expr())
                self._expect("]", "',' or ']' in the list")
            return ListExpr(items, pos)
        if value == "{":
            entries: dict[str, Expr] = {}
            if not self._accept("}"):
                while True:
                    key_pos = self._pos()
                    key = self._name("a key")
                    self._expect(":", "':' after the key")
                    if key in entries:
                        self._fail(f"the key {key!r} is given twice", key_pos)
                    entries[key] = self._expr()
                    if self._accept(","):
                        continue
                    self._expect("}", "',' or '}' in the map")
                    break
            return MapExpr(entries, pos)
        self._fail(f"expected an expression, found {value!r}", pos)

    def _map_projection(self, subject: Var) -> MapProjection:
        """The rest of a map projection of `subject`, from its `{`."""
        pos = self._pos()
        self.i += 1  # the `{`
        items: list[tuple[Optional[str], Optional[Expr]]] = []
        if self._accept("}"):
            return MapProjection(subject, items, pos)
        while True:
            key_pos = self._pos()
            if self._accept("."):
                if self._accept("*"):
                    items.append((None, None))
                else:
                    key_pos = self._pos()
                    key = self._name("a property name, or '*' for all of them")
                    items.append((key, Prop(subject, key, subject.pos, key_pos)))
            else:
                key = self._name("'.key', 'key: value', a variable or '.*' in the map projection")
                if self._accept(":"):
                    items.append((key, self._expr()))
                elif key.upper() in _RESERVED:
                    self._fail(f"expected an expression, found {key!r}", key_pos)
                else:
                    items.append((key, Var(key, key_pos)))
            if self._accept(","):
                continue
            self._expect("}", "',' or '}' in the map projection")
            return MapProjection(subject, items, pos)

    def _case(self, pos: int) -> Case:
        """The rest of a `CASE` expression, after `CASE`."""
        start = self.i
        subject = None if self._at_keyword("WHEN") else self._expr()
        whens: list[tuple[Expr, Expr]] = []
        while self._accept_keyword("WHEN"):
            when = self._expr()
            self._expect_keyword("THEN")
            whens.append((when, self._expr()))
        if not whens:
            if isinstance(subject, Var) and subject.name.upper() == "END":
                # `CASE END`: the `END` was read as a variable named `end`
                self.i = start
            found = ("but the text ended" if self.i >= len(self.tokens)
                     else f"found {self._peek()!r}")
            self._fail(f"expected WHEN, {found}; a CASE has at least one WHEN ... THEN ...")
        default = self._expr() if self._accept_keyword("ELSE") else None
        if not self._accept_keyword("END"):
            found = ("but the text ended" if self.i >= len(self.tokens)
                     else f"found {self._peek()!r}")
            options = "WHEN, ELSE or END" if default is None else "END"
            self._fail(f"expected {options} to close the CASE, {found}")
        return Case(subject, whens, default, pos)

    def _over(self, what: str, parse):
        """`parse()`, for an expression that runs for each item of a list, in `what`, which
        can't use an aggregating function (see `_aggregate()`)."""
        outside, self._over_list = self._over_list, what
        expr = parse()
        self._over_list = outside
        return expr

    def _comprehension(self, form: str, written: str, pos: int) -> Comprehension:
        """The rest of a list comprehension (`form` `"list"`), after its `[`, or of the list
        predicate `form`, as `written`, after its `(`."""
        what = "a list comprehension" if form == "list" else f"{written}()"
        variable = self._name("a variable")
        if not self._accept_keyword("IN"):
            example = ("[x IN list WHERE x > 0 | x * 2]" if form == "list"
                       else f"{written}(x IN list WHERE x > 0)")
            found = ("but the text ended" if self.i >= len(self.tokens)
                     else f"found {self._peek()!r}")
            self._fail(f"expected IN after the variable of {what}, as in {example}, {found}")
        source = self._expr()
        where = self._over(what, self._expr) if self._accept_keyword("WHERE") else None
        if form != "list":
            if where is None:
                self._fail(f"{written}() needs a WHERE, as in {written}(x IN list WHERE x > 0)")
            self._expect(")", f"')' to close {written}()")
            return Comprehension(form, variable, source, where, pos=pos)
        result = self._over(what, self._expr) if self._accept("|") else None
        options = "'|' or ']'" if where is not None else "WHERE, '|' or ']'"
        self._expect("]", f"{options if result is None else repr(']')} in the list comprehension")
        return Comprehension(form, variable, source, where, result, pos)

    def _reduce(self, written: str, pos: int) -> Reduce:
        """The rest of `reduce(accumulator = init, variable IN source | result)`, after its
        `(`."""
        accumulator = self._name("the accumulator of reduce(), as in reduce(total = 0, x IN "
                                 "list | total + x)")
        self._expect("=", f"'=' and a start value after the accumulator of {written}()")
        init = self._expr()
        self._expect(",", f"',' after the start value of {written}()")
        variable = self._name("a variable")
        self._expect_keyword("IN")
        source = self._expr()
        self._expect("|", f"'|' and an expression after the list of {written}()")
        result = self._over(f"{written}()", self._expr)
        self._expect(")", f"')' to close {written}()")
        return Reduce(accumulator, init, variable, source, result, pos)

    def _pattern_comprehension(self, pos: int) -> Subquery:
        """The rest of a pattern comprehension, `[[p =] pattern [WHERE where] | result]`, after
        its `[`: the list of `result` for each match of the pattern, a `COLLECT { }` of it."""
        start = self._pos()
        pattern = self._pattern(create=False)
        where = None
        if self._accept_keyword("WHERE"):
            where = self._over("a pattern comprehension", self._expr)
        if not self._accept("|"):
            options = "WHERE or '|'" if where is None else "'|'"
            found = ("but the text ended" if self.i >= len(self.tokens)
                     else f"found {self._peek()!r}")
            self._fail(f"expected {options} in the pattern comprehension, {found}; it gives a "
                       "list of an expression for each match, as in [(a)-->(b) | b.name]")
        item = self._pos()
        result = self._over("a pattern comprehension", self._expr)
        returns = Return([ReturnItem(result, self.text[item:self._end()], item)], pos=item)
        self._expect("]", "']' to close the pattern comprehension")
        query = Query([Clause([pattern], where, pos=start)], returns)
        return Subquery("collect", query, _query_names(query), pos=pos, end=self._end())

    def _namespace(self, name: str) -> str:
        """`name`, or for a function in a namespace, as in `duration.between(`, its whole
        name, after reading the rest of it."""
        tokens, k = self.tokens, self.i
        while (k + 1 < len(tokens) and tokens[k][:2] == ("punct", ".")
               and tokens[k + 1][0] == "name"):
            k += 2
        if k == self.i or k >= len(tokens) or tokens[k][:2] != ("punct", "("):
            return name
        parts = [name] + [tokens[j][1] for j in range(self.i + 1, k, 2)]
        self.i = k
        return ".".join(parts)

    def _starts_pattern(self, start: Optional[int] = None) -> bool:
        """Whether the next tokens (or those from `start`) are a node and then the start of a
        relationship, as in `(a:Person)-->` or `()<-[`, which makes them a pattern rather than a
        parenthesized expression."""
        tokens = self.tokens
        i = self.i if start is None else start

        def punct(k: int, text: str) -> bool:
            return k < len(tokens) and tokens[k][:2] == ("punct", text)

        def name(k: int) -> bool:
            return k < len(tokens) and tokens[k][0] in ("name", "quoted")

        if not punct(i, "("):
            return False
        i += 1 + name(i + 1)
        if punct(i, ":"):
            # a label expression (see `_labels()`), with its parentheses balanced
            depth = 0
            while i < len(tokens):
                if name(i) or any(punct(i, p) for p in (":", "|", "&", "!", "%")):
                    i += 1
                elif punct(i, "("):
                    depth += 1
                    i += 1
                elif punct(i, ")") and depth > 0:
                    depth -= 1
                    i += 1
                else:
                    break
        if punct(i, "{"):
            depth = 0
            while i < len(tokens):
                depth += punct(i, "{") - punct(i, "}")
                i += 1
                if depth == 0:
                    break
        if not punct(i, ")"):
            return False
        i += 1
        if punct(i, "<"):
            i += 1
        elif not punct(i, "-"):
            return False
        return punct(i, "-") and (punct(i + 1, "-") or punct(i + 1, "["))

    def _subquery(self, written: str, pos: int) -> Subquery:
        """The rest of `COUNT { ... }`, `EXISTS { ... }` or `COLLECT { ... }`, from its `{`:
        patterns with an optional `WHERE`, or a query (see `_query()`).
        Its parts are checked later (see `_resolve()`)."""
        form = written.lower()
        self.i += 1  # the `{`
        outside = self._projecting, self._aggregating, self._over_list
        self._projecting, self._aggregating, self._over_list = False, None, None
        if self._at_start():
            query = self._union(nested=True)
        else:
            word = self._peek() if self._at_name() else None
            follows = self.tokens[self.i + 1][1] if self.i + 1 < len(self.tokens) else None
            if self._peek() != "(" and not (word is not None and (
                    follows == "=" or follows == "(" and word.lower() in _SHORTEST)):
                if self.i >= len(self.tokens):
                    self._fail(f"expected a pattern or MATCH in {written} {{ }}, but the text "
                               "ended")
                kind, word, _ = self.tokens[self.i]
                reason = _unsupported(word.upper()) if kind == "name" else None
                self._fail(reason or f"{written} {{ }} holds a pattern, or a query that starts "
                                     f"with {_STARTS}, not {word!r}")
            start = self._pos()
            patterns = [self._pattern(create=False)]
            while self._accept(","):
                patterns.append(self._pattern(create=False))
            where = self._expr() if self._accept_keyword("WHERE") else None
            query = Query([Clause(patterns, where, pos=start)])
            if self._peek() != "}":
                options = "',', WHERE or '}'" if where is None else "'}'"
                if self.i >= len(self.tokens):
                    self._fail(f"expected {options} to close the subquery, but the text ended")
                self._fail(f"expected {options} to close the subquery, found {self._peek()!r}; "
                           "a subquery with more than patterns and a WHERE starts with MATCH")
        self._expect("}", "'}' to close the subquery")
        self._projecting, self._aggregating, self._over_list = outside
        if form == "collect" and any(q.returns is None for q in branches(query)):
            what = "each query of its UNION" if isinstance(query, UnionQuery) else "it"
            self._fail(f"COLLECT {{ }} gives a list of the values of one column, so {what} needs "
                       "a RETURN, as in COLLECT { MATCH (a)-->(b) RETURN b.name }", pos)
        return Subquery(form, query, _query_names(query), pos=pos, end=self._end())

    def _aggregate(self, written: str, pos: int) -> Aggregate:
        """The rest of an aggregating function call, after its `(`."""
        name = written.lower()
        if not self._projecting:
            self._fail(f"{written}() is an aggregating function, which only RETURN, WITH and "
                       "ORDER BY can use", pos)
        if self._over_list == "a pattern comprehension":
            self._fail(f"{written}() is an aggregating function, so it can't be used inside a "
                       "pattern comprehension, which works on one match at a time; for the "
                       "number of matches, write COUNT { (a)-->(b) }", pos)
        if self._over_list is not None:
            self._fail(f"{written}() is an aggregating function, so it can't be used inside "
                       f"{self._over_list}, which works on one item of a list at a time; "
                       "aggregate the list itself, as in [x IN collect(n.k) WHERE x > 0]", pos)
        if self._aggregating is not None:
            self._fail(f"aggregating functions can't be nested, as {written}() is in "
                       f"{self._aggregating}()", pos)
        distinct = self._accept_keyword("DISTINCT")
        if self._accept("*"):
            if name != "count":
                self._fail(f"only count() takes *, as count(*); {written}() takes an expression",
                           pos)
            if distinct:
                self._fail("count(*) counts rows, so it can't be DISTINCT; count(DISTINCT x) "
                           "counts the different values of x", pos)
            self._expect(")", "')' to close count(*)")
            return Aggregate(name, None, False, pos)
        arguments = ("two arguments, the values and a percentile from 0.0 to 1.0"
                     if name in _PERCENTILES else "one argument")
        if self._peek() == ")":
            self._fail(f"{written}() takes {arguments}" +
                       (", or * to count the rows" if name == "count" else ""), pos)
        self._aggregating = written
        arg = self._expr()
        percentile = None
        if name in _PERCENTILES:
            if not self._accept(","):
                self._fail(f"{written}() takes {arguments}")
            percentile = self._expr()
            for sub in _free(percentile):
                self._fail(f"the percentile of {written}() is the same for every row, so it "
                           f"can't read the variable `{sub.name}`; give a number or a parameter",
                           sub.pos)
        self._aggregating = None
        if self._peek() == ",":
            self._fail(f"{written}() takes {arguments}")
        self._expect(")", f"')' to close {written}()")
        return Aggregate(name, arg, distinct, pos, percentile)


def _number(text: str) -> Union[int, float]:
    return float(text) if any(c in text for c in ".eE") else int(text)


def parse_create(text: str) -> list[Pattern]:
    """Parse a script of `CREATE` clauses (and `;`s) into its patterns, in order."""
    return _CypherParser(text).parse_create()


def parse_query(text: str) -> Union[Query, UnionQuery]:
    """Parse a query: `[OPTIONAL] MATCH ... [WHERE ...]` clauses, then `[RETURN ... [ORDER BY
    ...] [SKIP ...] [LIMIT ...]]`, with any number of `WITH ... [ORDER BY ...] [SKIP ...]
    [LIMIT ...] [WHERE ...]` between them that split it into parts (see `Query`), and feeds
    before the clauses of any part: `UNWIND ... AS ...`, `[OPTIONAL] CALL [(scope)] { ... }`
    and `[OPTIONAL] CALL procedure(...) [YIELD ...]` (see `_PROCEDURES`). A query may start
    with any of them, or with `WITH` or `RETURN`, which see one empty row. This gives the last
    part, or for queries joined by `UNION` or `UNION ALL`, a `UnionQuery` of them, with the
    parser's `notes` (see `Query.notes`)."""
    return _CypherParser(text).parse_query()


# =============================================================================
# The data model
# =============================================================================


def labels_of(type_value: Any) -> Optional[list[str]]:
    """The Cypher labels a node's `type` attribute holds: a string is one label and a non-empty
    list of strings is several. Any other value (a number, an empty list) isn't labels, and
    gives `None`: the node has no labels, and `type` is an ordinary property."""
    if isinstance(type_value, str):
        return [type_value]
    if (isinstance(type_value, (list, tuple)) and type_value
            and all(isinstance(t, str) for t in type_value)):
        return list(type_value)
    return None


@dataclass(frozen=True)
class NodeRef:
    """A node as a value in an expression (what a node variable evaluates to)."""

    id: int


@dataclass(frozen=True)
class RelRef:
    """A relationship as a value in an expression."""

    id: int


@dataclass(frozen=True)
class PathRef:
    """A path as a value in an expression: its node IDs, and the IDs of the relationships
    between them (one fewer)."""

    nodes: tuple[int, ...]
    rels: tuple[int, ...]


class TimeStage(str):
    """A stage of ordinal time (`set_time(order=)`) as a query reads it: its label, which is a
    string, ordered by its place in `stages`, the labels in order. It compares with another
    stage, or with a string that is one of the labels, by place, so that `r.t < 'pupa'` holds
    for the stages before the pupal one, and has no order with any other string."""

    stages: tuple[str, ...]
    rank: int
    _places: dict[str, int]

    def _place(self, other: Any) -> int:
        if isinstance(other, TimeStage) and other.stages != self.stages:
            raise TypeError("stages of different orders have no order")
        place = self._places.get(other) if isinstance(other, str) else None
        if place is None:
            raise TypeError(f"{other!r} isn't one of the stages {self.stages}")
        return place

    # (and so `str`'s comparisons, for a string on the left, give way to these)
    def __lt__(self, other: Any) -> bool:
        return self.rank < self._place(other)

    def __le__(self, other: Any) -> bool:
        return self.rank <= self._place(other)

    def __gt__(self, other: Any) -> bool:
        return self.rank > self._place(other)

    def __ge__(self, other: Any) -> bool:
        return self.rank >= self._place(other)


def _time_stages(order: list[str]) -> dict[str, TimeStage]:
    """The `TimeStage` of each label of `order`."""
    order = tuple(order)
    places = {label: rank for rank, label in enumerate(order)}
    found = {}
    for label, rank in places.items():
        stage = found[label] = TimeStage(label)
        stage.stages, stage.rank, stage._places = order, rank, places
    return found


class GraphView:
    """The node and edge data of a Rust graph as the query evaluator sees it.

    - `n.key` is the attribute, or the node's label when `key` is `label_key` and there is no
      such attribute (`from_cypher()` moves `name` into the label).
    - `r.weight` is the edge weight, or a `weight` attribute when the edge has no weight.
    - Missing attributes are `None` (Cypher's `null`).
    - The labels of a node come from its `type` attribute (see `labels_of()`), and the type of
      a relationship is its `rel` attribute when that's a string.
    - With ordinal time, a time attribute (an edge's start or end, or a node's) that holds one
      of the stages is read as its `TimeStage`. `time_stages` gives the `TimeStage` of each
      label for each of these attributes, as `({key: {label: stage}}, {key: {label: stage}})`
      for nodes and for edges.

    Nodes and edges are read once and cached, so a view belongs to one query run, and it keeps
    what's shared by the whole run: its clock, `now()`, `clash`, the first comparison of a
    date or time with a value of another type, as `(position, message)`, for a warning, and
    `vectors`, the node IDs and `Vector`s of each attribute that `db.index.vector.queryNodes()`
    searched, and `similarity_values`, the lists that the vector functions have read (see
    `_read_once()`).
    """

    def __init__(self, graph: Any, label_key: Optional[str] = "name"):
        self._graph = graph
        self.label_key = label_key
        self._nodes: dict[int, tuple[Optional[str], dict]] = {}
        self._edges: dict[int, tuple[int, int, Optional[float], dict]] = {}
        self.vectors: dict[str, tuple[list[int], list[Vector]]] = {}
        self.similarity_values: dict[int, tuple[list, Any]] = {}
        self._now: Optional[datetime.datetime] = None
        self.clash: Optional[tuple[int, str]] = None
        self.time_stages: tuple[dict, dict] = ({}, {})
        config = graph._time_config() if hasattr(graph, "_time_config") else None
        if config is not None and config["order"] is not None:
            stages = _time_stages(config["order"])
            self.time_stages = tuple(
                {key: stages for key in keys if key is not None}
                for keys in ((config["node_time"], config["node_end"]),
                             (config["start"], config["end"])))

    def now(self) -> datetime.datetime:
        """The time the query runs, in UTC, the same for all of it (as for `date()`)."""
        if self._now is None:
            self._now = datetime.datetime.now(datetime.timezone.utc)
        return self._now

    def node(self, node_id: int) -> tuple[Optional[str], dict]:
        """`(label, attributes)`."""
        found = self._nodes.get(node_id)
        if found is None:
            node = self._graph.get_node(node_id)
            found = self._nodes[node_id] = (node.label,
                                            self._staged(node.attributes, self.time_stages[0]))
        return found

    def edge(self, edge_id: int) -> tuple[int, int, Optional[float], dict]:
        """`(source, target, weight, attributes)`."""
        found = self._edges.get(edge_id)
        if found is None:
            edge = self._graph.get_edge(edge_id)
            found = self._edges[edge_id] = (edge.source, edge.target, edge.weight,
                                            self._staged(edge.attributes, self.time_stages[1]))
        return found

    @staticmethod
    def _staged(attrs: Optional[dict], stages: dict) -> dict:
        """A copy of `attrs`, with the labels in the attributes of `stages` as their
        `TimeStage`s."""
        attrs = dict(attrs or {})
        for key, found in stages.items():
            value = attrs.get(key)
            if type(value) is str and value in found:
                attrs[key] = found[value]
        return attrs

    def node_prop(self, node_id: int, key: str) -> Any:
        label, attrs = self.node(node_id)
        if key in attrs:
            return attrs[key]
        return label if key == self.label_key else None

    def edge_prop(self, edge_id: int, key: str) -> Any:
        _, _, weight, attrs = self.edge(edge_id)
        if key == "weight" and weight is not None:
            return weight
        return attrs.get(key)

    def node_properties(self, node_id: int) -> dict:
        """The properties of a node as `n.key` reads them, for `properties(n)`: the label as
        `label_key` when there's no such attribute, then the attributes, without the `type` that
        holds the labels or any null ones."""
        label, attrs = self.node(node_id)
        found = {}
        if self.label_key is not None and self.label_key not in attrs and label is not None:
            found[self.label_key] = label
        labels_in_type = labels_of(attrs.get("type")) is not None
        for key, value in attrs.items():
            if value is not None and not (key == "type" and labels_in_type):
                found[key] = value
        return found

    def edge_properties(self, edge_id: int) -> dict:
        """The properties of an edge as `r.key` reads them, for `properties(r)`: the weight
        when the edge has one, then the attributes, without the `rel` that holds the type or any
        null ones."""
        _, _, weight, attrs = self.edge(edge_id)
        found = {} if weight is None else {"weight": weight}
        for key, value in attrs.items():
            if value is None or key == "rel" and isinstance(value, str):
                continue
            if not (key == "weight" and weight is not None):
                found[key] = value
        return found

    def node_labels(self, node_id: int) -> list[str]:
        return labels_of(self.node(node_id)[1].get("type")) or []

    def edge_type(self, edge_id: int) -> Optional[str]:
        rel = self.edge(edge_id)[3].get("rel")
        return rel if isinstance(rel, str) else None


# =============================================================================
# Evaluation
# =============================================================================

# Values follow Cypher's rules: `None` is `null`, and anything that meets a `null` (a missing
# property, say) is `null` too, apart from `IS NULL`, `OR` with a true side and `AND` with a
# false side. `WHERE` keeps a row only when its condition is `true`.


def _kind(value: Any) -> str:
    kind = _KINDS.get(type(value))
    if kind is not None:
        return kind
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, numbers.Real):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, tuple, Vector)):
        return "list"
    if isinstance(value, dict):
        return "map"
    if isinstance(value, NodeRef):
        return "node"
    if isinstance(value, RelRef):
        return "relationship"
    if isinstance(value, PathRef):
        return "path"
    # "date", "localdatetime", "datetime", "localtime", "time" or "duration"
    return temporal.kind(value) or "other"


# the kinds of the most common types, looked up first (a datetime or time is local or not by its
# time zone, and a subclass by the checks of _kind()). A `Vector` is a list of its floats.
_KINDS = {
    type(None): "null", bool: "boolean", int: "number", float: "number", str: "string",
    list: "list", tuple: "list", Vector: "list", dict: "map", NodeRef: "node",
    RelRef: "relationship", PathRef: "path", datetime.date: "date", datetime.timedelta: "duration",
    temporal.Duration: "duration", TimeStage: "string",
}


def _param_value(value: Any) -> Any:
    """A parameter's value as a query reads it: a NumPy array or a Polars series as a list (an
    embedding often comes as one), and anything else as it is."""
    kind = type(value)
    if kind.__name__ == "ndarray" and kind.__module__ == "numpy":
        return value.tolist()
    if kind.__name__ == "Series" and kind.__module__.startswith("polars"):
        return value.to_list()
    return value


def _describe(value: Any) -> str:
    kind = _kind(value)
    if kind in ("node", "relationship", "path"):
        return f"a {kind}"
    if kind == "list" and value and all(isinstance(v, RelRef) for v in value):
        return "a list of relationships"
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if kind in temporal.NAMES:
        return temporal.describe(value)
    text = repr(value.tolist() if isinstance(value, Vector) else value)
    return text if len(text) <= 40 else text[:37] + "..."


def _all_equal(pairs) -> Optional[bool]:
    """`true` if every pair is equal, `false` if any isn't, else `null`."""
    result: Optional[bool] = True
    for a, b in pairs:
        same = equals(a, b)
        if same is False:
            return False
        if same is None:
            result = None
    return result


def equals(a: Any, b: Any) -> Optional[bool]:
    """Cypher's `a = b`: `null` if either side is `null`, `false` for different types, and
    numbers compare by value (so `1 = 1.0`). Lists and maps compare item by item, date-times
    with time zones (and times) as moments, so `12:00Z` is `13:00+01:00`, and durations by
    their months, days and seconds, so `P1M` isn't `P30D`."""
    ka, kb = _kind(a), _kind(b)
    if ka == "null" or kb == "null":
        return None
    if ka != kb:
        return False
    if ka == "list":
        return False if len(a) != len(b) else _all_equal(zip(a, b))
    if ka == "map":
        return False if a.keys() != b.keys() else _all_equal((a[k], b[k]) for k in a)
    if ka == "duration":
        return temporal.as_duration(a) == temporal.as_duration(b)
    try:
        return bool(a == b)
    except Exception:  # an odd attribute value that can't be compared
        return False


def order(a: Any, b: Any) -> Optional[int]:
    """Negative, zero or positive as `a` sorts before, with or after `b`, or `None` when they
    can't be ordered (a `null`, different types, NaN, or types without an order, durations
    among them)."""
    ka, kb = _kind(a), _kind(b)
    if ka != kb or ka in ("null", "map", "node", "relationship", "path", "duration", "other"):
        return None
    if ka == "list":
        for x, y in zip(a, b):
            c = order(x, y)
            if c is None or c != 0:
                return c
        return len(a) - len(b)
    if ka == "number" and (a != a or b != b):
        return None
    try:
        return bool(a > b) - bool(a < b)
    except Exception:  # an odd attribute value that can't be ordered
        return None


_ORDERINGS = {
    "<": lambda c: c < 0, "<=": lambda c: c <= 0, ">": lambda c: c > 0, ">=": lambda c: c >= 0,
}


def _is_nan(value: Any) -> bool:
    return _kind(value) == "number" and value != value


class Evaluator:
    """Compiles the expressions of one query into Python functions of a binding.

    A binding maps variable names to node or edge IDs, a tuple of edge IDs for a variable-length
    relationship, a pair of tuples `(node IDs, edge IDs)` for a path, the value itself for a
    `"value"` variable (a column of `WITH`, say), or `None` for an `OPTIONAL MATCH` that found
    nothing. `variables` gives the kind of each variable (as in `Query.variables`), `params`
    the values of the `$name` parameters, and `view` reads the graph. Errors point at the
    query `text`. A list comprehension, list predicate or `reduce()` runs its expressions on a
    copy of the binding with its variables added (a node or relationship as its ID).

    An aggregating function call reads its value from the binding, under the key
    `("aggregate", k)` for the call that equals `aggregates[k]` (see `Projection`). A subquery
    is compiled by `subqueries`, a function that `Matcher` gives.
    """

    def __init__(self, text: str, variables: dict[str, str], params: Optional[dict],
                 view: GraphView):
        self.text = text
        self.variables = variables
        self.params = {} if params is None else params
        self.view = view
        self.aggregates: list[Aggregate] = []
        self.subqueries = None

    def _fail(self, pos: int, message: str):
        raise cypher_error(self.text, pos, message)

    def condition(self, expr: Expr):
        """A function of a binding that is `True` when `expr` is `true` (`false` and `null` both
        reject the row). A value that isn't a boolean or `null` is an error."""
        run = self.compile(expr)

        def test(binding):
            value = run(binding)
            if value is True:
                return True
            if value is None or value is False:
                return False
            self._fail(expr.pos, f"WHERE needs true, false or null, not {_describe(value)}")
        return test

    def compile(self, expr: Expr):
        """A function of a binding that returns the value of `expr`."""
        method = getattr(self, "_" + type(expr).__name__.lower())
        return method(expr)

    # --- operands -------------------------------------------------------------

    def _literal(self, expr: Literal):
        value = expr.value
        return lambda binding: value

    def _param(self, expr: Param):
        params = self.params
        if expr.name in params:
            value = params[expr.name]
        elif expr.name.isdigit() and int(expr.name) in params:
            value = params[int(expr.name)]
        else:
            self._fail(expr.pos, f"the parameter ${expr.name} isn't given in params=")
        value = _param_value(value)
        return lambda binding: value

    def _var(self, expr: Var):
        name, kind = expr.name, self.variables[expr.name]
        if kind == "node":
            return lambda binding: None if binding[name] is None else NodeRef(binding[name])
        if kind == "relationships":
            return lambda binding: (None if binding[name] is None
                                    else [RelRef(edge) for edge in binding[name]])
        if kind == "path":
            return lambda binding: None if binding[name] is None else PathRef(*binding[name])
        if kind == "value":
            return lambda binding: binding[name]
        return lambda binding: None if binding[name] is None else RelRef(binding[name])

    def _aggregate(self, expr: Aggregate):
        if expr not in self.aggregates:
            self._fail(expr.pos, f"{expr.name}() is an aggregating function, which only RETURN, "
                                 "WITH and ORDER BY can use")
        key = ("aggregate", self.aggregates.index(expr))
        return lambda binding: binding[key]

    def _subquery(self, expr: Subquery):
        return self.subqueries(expr)

    def _listexpr(self, expr: ListExpr):
        items = [self.compile(item) for item in expr.items]
        return lambda binding: [item(binding) for item in items]

    def _mapexpr(self, expr: MapExpr):
        items = [(key, self.compile(item)) for key, item in expr.items.items()]
        return lambda binding: {key: item(binding) for key, item in items}

    def _mapprojection(self, expr: MapProjection):
        subject, view = self.compile(expr.subject), self.view
        items = [(key, None if value is None else self.compile(value))
                 for key, value in expr.items]

        def run(binding):
            value = subject(binding)
            if value is None:
                return None
            if not isinstance(value, (NodeRef, RelRef, dict)):
                self._fail(expr.pos, f"a map projection reads a node, a relationship or a map, "
                                     f"not {_describe(value)}")
            found = {}
            for key, item in items:
                if item is None:
                    found.update(_fn_properties(view, value))
                else:
                    found[key] = item(binding)
            return found
        return run

    def _prop(self, expr: Prop):
        key, view = expr.key, self.view
        if isinstance(expr.subject, Var) and self.variables[expr.subject.name] != "value":
            # the usual case, without making a NodeRef or RelRef first
            name, kind = expr.subject.name, self.variables[expr.subject.name]
            if kind == "relationships":
                self._fail(expr.pos, f"`{name}` is a variable-length relationship, a list of "
                                     "relationships, so it has no properties; to require a "
                                     "property of every relationship on the path, put it in "
                                     "the pattern, as in -[r*1..3 {key: value}]->")
            if kind == "path":
                self._fail(expr.pos, f"`{name}` is a path, so it has no properties; read them "
                                     "from the nodes and relationships of its pattern")
            if kind == "node":
                return lambda binding: (None if binding[name] is None
                                        else view.node_prop(binding[name], key))
            return lambda binding: (None if binding[name] is None
                                    else view.edge_prop(binding[name], key))
        subject = self.compile(expr.subject)

        def run(binding):
            value = subject(binding)
            if isinstance(value, NodeRef):
                return view.node_prop(value.id, key)
            if isinstance(value, RelRef):
                return view.edge_prop(value.id, key)
            if isinstance(value, dict):
                return value.get(key)
            if value is None:
                return None
            if expr.subscript and _kind(value) == "list":
                self._fail(expr.key_pos, f"a list's index is an integer, not {key!r}")
            if expr.subscript and temporal.kind(value) is None:
                self._fail(expr.pos, f"only a list, map, node or relationship has a subscript, "
                                     f"not {_describe(value)}")
            k = temporal.kind(value)
            if k is not None:
                found = temporal.field(value, key)
                if found is None:
                    self._fail(expr.key_pos, _no_field(k, key))
                return found
            self._fail(expr.pos, f"can't read the property {key!r} of {_describe(value)}")
        return run

    def _index(self, expr: Index):
        subject, index, view = self.compile(expr.subject), self.compile(expr.index), self.view

        def run(binding):
            value, at = subject(binding), index(binding)
            if value is None or at is None:
                return None
            kind = _kind(value)
            if kind == "list":
                if not _is_integer(at):
                    self._fail(expr.index.pos, f"a list's index is an integer, not "
                                               f"{_describe(at)}")
                at = int(at)
                return value[at] if -len(value) <= at < len(value) else None
            if kind in ("map", "node", "relationship"):
                if not isinstance(at, str):
                    self._fail(expr.index.pos, f"the key of a {kind} is a string, not "
                                               f"{_describe(at)}")
                if kind == "map":
                    return value.get(at)
                return (view.node_prop(value.id, at) if kind == "node"
                        else view.edge_prop(value.id, at))
            self._fail(expr.pos, f"only a list, map, node or relationship has a subscript, not "
                                 f"{_describe(value)}")
        return _once(run) if _constant(expr) else run

    def _slice(self, expr: Slice):
        subject = self.compile(expr.subject)
        bounds = [(None, None) if e is None else (self.compile(e), e.pos)
                  for e in (expr.start, expr.end)]

        def run(binding):
            value = subject(binding)
            ends = []
            for bound, pos in bounds:
                at = None if bound is None else bound(binding)
                if bound is not None and at is None:
                    return None
                if at is not None and not _is_integer(at):
                    self._fail(pos, f"a slice's bounds are integers, not {_describe(at)}")
                ends.append(None if at is None else int(at))
            if value is None:
                return None
            if _kind(value) != "list":
                self._fail(expr.pos, f"only a list can be sliced, not {_describe(value)}")
            return list(value[ends[0]:ends[1]])
        return _once(run) if _constant(expr) else run

    def _items(self, source: Expr, what: str):
        """A function of a binding that returns the items of the list `source` (`None` for
        `null`), for `what`, which runs over them."""
        run = self.compile(source)

        def items(binding):
            value = run(binding)
            if value is None or _kind(value) == "list":
                return value
            self._fail(source.pos, f"{what} needs a list after IN, not {_describe(value)}")
        return items

    def _scope(self, names: dict[str, str], exprs: list[Optional[Expr]]) -> list:
        """`exprs` compiled where the variables `names`, of their kinds, are defined too, and
        hide any of the same names outside."""
        outside = self.variables
        self.variables = {**outside, **names}
        try:
            return [None if e is None else self.compile(e) for e in exprs]
        finally:
            self.variables = outside

    def _comprehension(self, expr: Comprehension):
        what = "a list comprehension" if expr.form == "list" else f"{expr.form}()"
        items, name = self._items(expr.source, what), expr.variable
        where, result = self._scope({name: expr.kind}, [expr.where, expr.result])
        # a node or relationship variable holds its ID
        bound = (lambda item: item) if expr.kind == "value" else (
            lambda item: None if item is None else item.id)

        def test(inner):
            value = where(inner)
            if value is not None and not isinstance(value, bool):
                self._fail(expr.where.pos, f"the WHERE of {what} needs true, false or null, not "
                                           f"{_describe(value)}")
            return value

        if expr.form == "list":
            def run(binding):
                values = items(binding)
                if values is None or where is None and result is None:
                    return None if values is None else list(values)
                inner, found = dict(binding), []
                for item in values:
                    inner[name] = bound(item)
                    if where is None or test(inner) is True:
                        found.append(item if result is None else result(inner))
                return found
            return run

        form = expr.form

        def run(binding):
            values = items(binding)
            if values is None:
                return None
            inner, trues, nulls = dict(binding), 0, 0
            for item in values:
                inner[name] = bound(item)
                value = test(inner)
                if value is True:
                    trues += 1
                    if form == "any":
                        return True
                    if form == "none":
                        return False
                    if form == "single" and trues > 1:
                        return False
                elif value is False:
                    if form == "all":
                        return False
                else:
                    nulls += 1
            if nulls:
                return None
            return {"any": False, "all": True, "none": True, "single": trues == 1}[form]
        return run

    def _reduce(self, expr: Reduce):
        init = self.compile(expr.init)
        items = self._items(expr.source, "reduce()")
        [result] = self._scope({expr.accumulator: "value", expr.variable: expr.kind},
                               [expr.result])
        accumulator, name = expr.accumulator, expr.variable
        bound = (lambda item: item) if expr.kind == "value" else (
            lambda item: None if item is None else item.id)

        def run(binding):
            values = items(binding)
            if values is None:
                return None
            inner = dict(binding)
            inner[accumulator] = init(binding)
            for item in values:
                inner[name] = bound(item)
                inner[accumulator] = result(inner)
            return inner[accumulator]
        return run

    def _haslabels(self, expr: HasLabels):
        subject, groups, test, view = self.compile(expr.subject), expr.labels, expr.test, self.view

        def run(binding):
            value = subject(binding)
            if isinstance(value, NodeRef):
                have = view.node_labels(value.id)
            elif isinstance(value, RelRef):
                # a relationship has one type, so `r:A|B` asks whether it is either
                rel_type = view.edge_type(value.id)
                have = [] if rel_type is None else [rel_type]
            elif value is None:
                return None
            else:
                self._fail(expr.pos, f"only nodes and relationships have labels, not "
                                     f"{_describe(value)}")
            if test is not None:
                return has_labels(test, have)
            return all(any(label in have for label in group) for group in groups)
        return run

    # --- functions ------------------------------------------------------------

    def _call(self, expr: Call):
        name = expr.name.lower()
        if name not in _FUNCTIONS:
            self._fail(expr.pos, _unknown_function(expr.name))
        least, most, apply = _FUNCTIONS[name]
        if not least <= len(expr.args) <= most:
            self._fail(expr.pos, f"{_FUNCTION_NAMES[name]}() takes {_arity(least, most)}, not "
                                 f"{len(expr.args)}")
        if name == "exists":
            if not isinstance(expr.args[0], Prop):
                self._fail(expr.args[0].pos, "exists() takes a property or a pattern, such as "
                                             "exists(n.age) or exists((n)-->())")
            prop = self.compile(expr.args[0])
            return lambda binding: prop(binding) is not None
        args, view = [self.compile(arg) for arg in expr.args], self.view
        if name == "coalesce":
            def run(binding):
                for arg in args:
                    value = arg(binding)
                    if value is not None:
                        return value
                return None
            return run
        if len(args) == 1:
            [arg] = args

            def run(binding):
                value = arg(binding)
                if value is None:
                    return None
                try:
                    return apply(view, value)
                except _ArgumentError as e:
                    self._fail(expr.pos, f"{expr.name}() {e}")
        else:
            def run(binding):
                values = [arg(binding) for arg in args]
                if any(value is None for value in values):
                    return None
                try:
                    return apply(view, *values)
                except _ArgumentError as e:
                    self._fail(expr.pos, f"{expr.name}() {e}")
        if name in _TEMPORAL_FUNCTIONS and all(map(_constant, expr.args)):
            # the same for every row, as the clock is, so it's made once, when first needed
            return _once(run)
        return run

    # --- operators ------------------------------------------------------------

    def _boolean(self, value: Any, pos: int) -> Optional[bool]:
        if value is None or isinstance(value, bool):
            return value
        self._fail(pos, f"expected true, false or null, not {_describe(value)}")

    def _not(self, expr: Not):
        operand = self.compile(expr.operand)

        def run(binding):
            value = self._boolean(operand(binding), expr.operand.pos)
            return None if value is None else not value
        return run

    def _unary(self, expr: Unary):
        operand, apply = self.compile(expr.operand), _UNARY[expr.op]

        def run(binding):
            value = operand(binding)
            if value is None:
                return None
            try:
                return apply(value)
            except _OperandError as e:
                self._fail(expr.pos, str(e))
        return _once(run) if _constant(expr) else run

    def _arith(self, expr: Arith):
        left, right, op = self.compile(expr.left), self.compile(expr.right), expr.op
        apply = _ARITHMETIC[op]

        def run(binding):
            a, b = left(binding), right(binding)
            if a is None or b is None:
                return None
            try:
                return apply(a, b)
            except _OperandError as e:
                self._fail(expr.pos, str(e) + _arith_hint(expr, a, b))
            except temporal.TemporalError as e:
                self._fail(expr.pos, f"{_describe(a)} {op} {_describe(b)} {e}")
        return _once(run) if _constant(expr) else run

    def _case(self, expr: Case):
        whens = [(self.compile(when), self.compile(then), when.pos) for when, then in expr.whens]
        default = (self.compile(expr.default) if expr.default is not None
                   else lambda binding: None)
        if expr.subject is not None:
            subject = self.compile(expr.subject)

            def run(binding):
                value = subject(binding)
                for when, then, _ in whens:
                    if equals(value, when(binding)) is True:
                        return then(binding)
                return default(binding)
            return run

        def run(binding):
            for when, then, pos in whens:
                value = when(binding)
                if value is True:
                    return then(binding)
                if value is not None and value is not False:
                    self._fail(pos, f"a WHEN of CASE needs true, false or null, not "
                                    f"{_describe(value)}; to compare a value with each WHEN, "
                                    "write CASE value WHEN ... THEN ... END")
            return default(binding)
        return run

    def _boolop(self, expr: BoolOp):
        parts = [(self.compile(e), e.pos) for e in expr.operands]
        boolean = self._boolean

        if expr.op == "AND":
            def run(binding):
                result: Optional[bool] = True
                for part, pos in parts:
                    value = boolean(part(binding), pos)
                    if value is False:
                        return False
                    if value is None:
                        result = None
                return result
        elif expr.op == "OR":
            def run(binding):
                result: Optional[bool] = False
                for part, pos in parts:
                    value = boolean(part(binding), pos)
                    if value is True:
                        return True
                    if value is None:
                        result = None
                return result
        else:
            def run(binding):
                result: Optional[bool] = False
                for part, pos in parts:
                    value = boolean(part(binding), pos)
                    if value is None:
                        return None
                    result = result != value
                return result
        return run

    def _isnull(self, expr: IsNull):
        operand, negated = self.compile(expr.operand), expr.negated
        return lambda binding: (operand(binding) is None) != negated

    def _compare(self, expr: Compare):
        left, right, op = self.compile(expr.left), self.compile(expr.right), expr.op
        view = self.view
        if op in ("=", "<>"):
            negate = op == "<>"

            def run(binding):
                a, b = left(binding), right(binding)
                same = equals(a, b)
                if same is False and view.clash is None:
                    self._note_clash(expr, a, b)
                return None if same is None else same != negate
        elif op in _ORDERINGS:
            test = _ORDERINGS[op]

            def run(binding):
                a, b = left(binding), right(binding)
                if _is_nan(a) and _kind(b) == "number" or _is_nan(b) and _kind(a) == "number":
                    return False
                c = order(a, b)
                if c is None and view.clash is None:
                    self._note_clash(expr, a, b)
                return None if c is None else test(c)
        elif op == "IN":
            def run(binding):
                value, items = left(binding), right(binding)
                if items is None:
                    return None
                if _kind(items) != "list":
                    self._fail(expr.pos, f"IN needs a list, not {_describe(items)}")
                result: Optional[bool] = False
                for item in items:
                    same = equals(value, item)
                    if same is True:
                        return True
                    if same is None:
                        result = None
                return result
        elif op == "=~":
            if isinstance(expr.right, Literal) and isinstance(expr.right.value, str):
                pattern = self._regex(expr.right.value, expr.right.pos)
                patterns = None
            else:
                pattern, patterns = None, {}

            def run(binding):
                value = left(binding)
                regex = pattern
                if regex is None:
                    source = right(binding)
                    if not isinstance(source, str):
                        return None
                    regex = patterns.get(source)
                    if regex is None:
                        regex = patterns[source] = self._regex(source, expr.right.pos)
                if not isinstance(value, str):
                    return None
                return regex.fullmatch(value) is not None
        else:
            test = {"STARTS WITH": str.startswith, "ENDS WITH": str.endswith,
                    "CONTAINS": str.__contains__}[op]

            def run(binding):
                a, b = left(binding), right(binding)
                if not isinstance(a, str) or not isinstance(b, str):
                    return None
                return test(a, b)
        return run

    def _regex(self, source: str, pos: int):
        try:
            return re.compile(source)
        except re.error as e:
            self._fail(pos, f"the regular expression {source!r} is invalid: {e}")

    def _note_clash(self, expr: Compare, a: Any, b: Any) -> None:
        """Keep the comparison for a warning (the first of the run, in `view.clash`) when it
        meets a date or time and a string, two dates or times of different kinds, or a stage
        and a string that isn't one of the stages, which are never equal and have no order.
        Such a comparison is likely a mistake."""
        message = _clash(a, b, expr.left, expr.right)
        if message is not None:
            self.view.clash = (expr.pos, f"this {expr.op} {message}")


def _no_field(kind: str, key: str) -> str:
    """The message for a property that a temporal value of `kind` doesn't have."""
    known = list(temporal.FIELDS[kind])
    close = _close_names(key, known)
    hint = f"; did you mean {close[0]!r}?" if close else ""
    return (f"a {temporal.NAMES[kind]} has no property {key!r}{hint} (its properties are "
            f"{', '.join(known)})")


def _written(expr: Expr) -> Optional[str]:
    """The text of a simple expression (a variable, property, parameter, literal string, or a
    function call of them), for a message."""
    if isinstance(expr, Var):
        return expr.name
    if isinstance(expr, Param):
        return "$" + expr.name
    if isinstance(expr, Prop):
        subject = _written(expr.subject)
        return None if subject is None else f"{subject}.{expr.key}"
    if isinstance(expr, Literal) and isinstance(expr.value, str):
        return "'" + expr.value.replace("\\", "\\\\").replace("'", "\\'") + "'"
    if isinstance(expr, Call):
        args = [_written(arg) for arg in expr.args]
        return None if None in args else f"{expr.name}({', '.join(args)})"
    return None


def _clash(a: Any, b: Any, left: Expr, right: Expr) -> Optional[str]:
    """What's wrong with comparing `a` (of `left`) with `b` (of `right`), and how to compare
    them, when one is a date or time and the other a string or a date or time of another kind,
    or one is a stage of ordinal time and the other a string that isn't one of the stages."""
    for stage, other in ((a, b), (b, a)):
        if (type(stage) is TimeStage and isinstance(other, str)
                and type(other) is not TimeStage and other not in stage.stages):
            close = _close_names(other, stage.stages)
            hint = f"; did you mean {close[0]!r}?" if close else ""
            return (f"compares a stage with {_describe(other)}, which isn't one of the stages "
                    f"({', '.join(stage.stages)}), so they're never equal and have no "
                    f"order{hint}")
    ka, kb = _kind(a), _kind(b)
    temporal_a, temporal_b = ka in temporal.NAMES, kb in temporal.NAMES
    if not (temporal_a and (temporal_b or kb == "string")
            or temporal_b and ka == "string") or ka == kb:
        return None
    sides = {ka: left, kb: right}
    found = (f"compares a {temporal.NAMES.get(ka, ka)} with a {temporal.NAMES.get(kb, kb)}, "
             "which are never equal and have no order, since they're of different types")

    def call(fn: str, kind: str) -> str:
        text = _written(sides[kind])
        noun = temporal.NAMES.get(kind, kind)
        return f"{fn}({text})" if text else f"{fn}() around the {noun}"

    kinds = {ka, kb}
    if "string" in kinds:
        [k] = kinds - {"string"}
        return found + f"; to read the string as a {temporal.NAMES[k]}, write {call(k, 'string')}"
    dated, timed = kinds & {"localdatetime", "datetime"}, kinds & {"localtime", "time"}
    if "date" in kinds and dated:
        return found + f"; to compare their dates, write {call('date', dated.pop())}"
    if kinds == {"localdatetime", "datetime"}:
        return found + ("; to read the local date-time in UTC, write "
                        f"{call('datetime', 'localdatetime')}")
    if kinds == {"localtime", "time"}:
        return found + f"; to read the local time in UTC, write {call('time', 'localtime')}"
    if dated and timed:
        [k] = timed
        return found + f"; to compare their times, write {call(k, dated.pop())}"
    return found


def _constant(expr: Expr) -> bool:
    """Whether `expr` has the same value for every row: a literal, a parameter, or a list or
    map of them, or arithmetic, a `CASE`, a subscript or a slice of them."""
    if isinstance(expr, (Literal, Param)):
        return True
    return (isinstance(expr, (ListExpr, MapExpr, Unary, Arith, Case, Index, Slice))
            and all(map(_constant, _children(expr))))


def _once(run):
    """`run`, called for the first row only, its value kept for the others."""
    found = []

    def once(binding):
        if not found:
            found.append(run(binding))
        return found[0]
    return once


# --- arithmetic ---------------------------------------------------------------
#
# As in Neo4j: integers stay integers (and raise when they leave 64 bits), a float beside an
# integer makes a float, and integer division rounds toward zero. Strings concatenate, with a
# number, boolean or temporal value beside one written as toString() writes it, and lists
# concatenate, or take a value at either end. Dates and times move by durations, and durations
# add, subtract, and scale by numbers. Anything else raises.


class _OperandError(Exception):
    """An operand that an operator can't take; the message is the whole of it."""


def _plain_number(value: Any) -> Union[int, float]:
    # as a Python number, so that numpy integers neither wrap around nor overflow
    return int(value) if _is_integer(value) else float(value)


def _fits(value: int, written: str) -> int:
    """`value`, the integer that `written` gives, unless it doesn't fit in 64 bits."""
    if -2**63 <= value < 2**63:
        return value
    raise _OperandError(f"{written} is {value}, which doesn't fit in a 64-bit integer; for a "
                        "float, make a side of it a float, as in toFloat(x)")


def _truncated(a: int, b: int) -> tuple[int, int]:
    """`a / b` rounded toward zero, as Java divides integers, and its remainder, which has the
    sign of `a`."""
    q = abs(a) // abs(b)
    q = q if (a >= 0) == (b > 0) else -q
    return q, a - b * q


_VERBS = {"+": "add {a} and {b}", "-": "subtract {b} from {a}", "*": "multiply {a} by {b}",
          "/": "divide {a} by {b}", "%": "take the remainder of {a} divided by {b}",
          "^": "raise {a} to the power {b}"}


def _mismatch(op: str, a: Any, b: Any) -> _OperandError:
    return _OperandError("can't " + _VERBS[op].format(a=_describe(a), b=_describe(b)))


def _numbers(a: Any, b: Any) -> bool:
    return _kind(a) == "number" and _kind(b) == "number"


# the kinds that `+` writes as text beside a string
_TEXT_KINDS = frozenset({"string", "number", "boolean", *temporal.NAMES})


def _plus(a: Any, b: Any) -> Any:
    if _numbers(a, b):
        a, b = _plain_number(a), _plain_number(b)
        total = a + b
        return _fits(total, f"{a} + {b}") if isinstance(total, int) else total
    ka, kb = _kind(a), _kind(b)
    if ka == "list" or kb == "list":
        return (list(a) if ka == "list" else [a]) + (list(b) if kb == "list" else [b])
    if ka == "string" or kb == "string":
        if ka in _TEXT_KINDS and kb in _TEXT_KINDS:
            return _fn_tostring(None, a) + _fn_tostring(None, b)
    elif ka == kb == "duration":
        return temporal.add_durations(temporal.as_duration(a), temporal.as_duration(b))
    elif kb == "duration" and ka in temporal.NAMES:
        return temporal.add(a, temporal.as_duration(b))
    elif ka == "duration" and kb in temporal.NAMES:
        return temporal.add(b, temporal.as_duration(a))
    raise _mismatch("+", a, b)


def _minus(a: Any, b: Any) -> Any:
    if _numbers(a, b):
        a, b = _plain_number(a), _plain_number(b)
        difference = a - b
        return _fits(difference, f"{a} - {b}") if isinstance(difference, int) else difference
    ka, kb = _kind(a), _kind(b)
    if kb == "duration" and ka in temporal.NAMES:
        back = temporal.negate(temporal.as_duration(b))
        if ka == "duration":
            return temporal.add_durations(temporal.as_duration(a), back)
        return temporal.add(a, back)
    raise _mismatch("-", a, b)


def _times(a: Any, b: Any) -> Any:
    if _numbers(a, b):
        a, b = _plain_number(a), _plain_number(b)
        product = a * b
        return _fits(product, f"{a} * {b}") if isinstance(product, int) else product
    ka, kb = _kind(a), _kind(b)
    if {ka, kb} == {"duration", "number"}:
        duration, factor = (a, b) if ka == "duration" else (b, a)
        factor = _plain_number(factor)
        if math.isfinite(factor):
            return temporal.scale(temporal.as_duration(duration), factor)
    raise _mismatch("*", a, b)


def _divide(a: Any, b: Any) -> Any:
    if _numbers(a, b):
        a, b = _plain_number(a), _plain_number(b)
        if isinstance(a, int) and isinstance(b, int):
            if b == 0:
                raise _OperandError(f"can't divide the integer {a} by 0; for Infinity or NaN, "
                                    "divide a float, as in toFloat(x) / 0")
            return _fits(_truncated(a, b)[0], f"{a} / {b}")
        try:
            return a / b
        except ZeroDivisionError:
            if a == 0 or a != a:
                return math.nan
            return math.copysign(math.inf, a) * math.copysign(1.0, b)
    if _kind(a) == "duration" and _kind(b) == "number":
        divisor = _plain_number(b)
        if math.isfinite(divisor) and divisor != 0:
            return temporal.divide(temporal.as_duration(a), divisor)
    raise _mismatch("/", a, b)


def _modulo(a: Any, b: Any) -> Any:
    if not _numbers(a, b):
        raise _mismatch("%", a, b)
    a, b = _plain_number(a), _plain_number(b)
    if isinstance(a, int) and isinstance(b, int):
        if b == 0:
            raise _OperandError(f"can't take the remainder of the integer {a} divided by 0; for "
                                "NaN, divide a float, as in toFloat(x) % 0")
        return _truncated(a, b)[1]
    try:
        return math.fmod(a, b)
    except ValueError:  # a division by 0, or of an infinity
        return math.nan


def _power(a: Any, b: Any) -> float:
    if not _numbers(a, b):
        raise _mismatch("^", a, b)
    x, y = float(a), float(b)
    odd = y.is_integer() and y % 2 == 1
    try:
        return math.pow(x, y)
    except OverflowError:
        return -math.inf if x < 0 and odd else math.inf
    except ValueError:
        if x == 0:  # 0 to a negative power
            return -math.inf if math.copysign(1.0, x) < 0 and odd else math.inf
        return math.nan  # a negative number to a fraction


_ARITHMETIC = {"+": _plus, "-": _minus, "*": _times, "/": _divide, "%": _modulo, "^": _power}


def _negate(value: Any) -> Any:
    kind = _kind(value)
    if kind == "number":
        value = _plain_number(value)
        return _fits(-value, f"-({value})") if isinstance(value, int) else -value
    if kind == "duration":
        return temporal.negate(temporal.as_duration(value))
    raise _OperandError(f"unary - takes a number or a duration, not {_describe(value)}")


def _positive(value: Any) -> Any:
    kind = _kind(value)
    if kind == "number":
        return _plain_number(value)
    if kind == "duration":
        return temporal.as_duration(value)
    raise _OperandError(f"unary + takes a number or a duration, not {_describe(value)}")


_UNARY = {"-": _negate, "+": _positive}


def _arith_hint(expr: Arith, a: Any, b: Any) -> str:
    """How to write what an arithmetic operator that can't take `a` and `b` may have meant, for
    the end of its message (or `""`)."""
    ka, kb = _kind(a), _kind(b)
    dated = [k in temporal.NAMES and k != "duration" for k in (ka, kb)]
    timed = [k in temporal.NAMES for k in (ka, kb)]
    op = expr.op
    if op == "-" and all(dated):
        return (f"; for the duration from one to the other, write duration.between("
                f"{_written(expr.right) or 'earlier'}, {_written(expr.left) or 'later'})")
    if op == "+" and all(dated):
        return "; add a duration to a date or time, as in d + duration({days: 1})"
    if timed[0] and kb == "number" and op in "+-" or timed[1] and ka == "number" and op == "+":
        number = _plain_number(b if kb == "number" else a)
        return (f"; a number has no unit, so {'add' if op == '+' else 'subtract'} a duration, "
                f"as in duration({{days: {number!r}}})")
    if op != "+":
        for value, side, other in ((a, expr.left, kb), (b, expr.right, ka)):
            if isinstance(value, str) and other == "number" and _parse_float(value) is not None:
                text = _written(side) or "x"
                return (f"; to read the string as a number, write toInteger({text}) or "
                        f"toFloat({text})")
    return ""

class _ArgumentError(Exception):
    """A function argument of the wrong type or value. The message follows the function's name,
    as in "can't take 1964"."""


def _cant_take(value: Any) -> _ArgumentError:
    return _ArgumentError(f"can't take {_describe(value)}")


def _is_integer(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _number_arg(value: Any) -> Union[int, float]:
    """`value` as a Python number, for the first argument of a number function."""
    if _kind(value) != "number":
        raise _cant_take(value)
    return int(value) if _is_integer(value) else float(value)


def _count_arg(value: Any, what: str) -> int:
    """`value` as an `int` 0 or more, for a start or length."""
    if not _is_integer(value) or value < 0:
        raise _ArgumentError(f"needs {what} to be a whole number 0 or more, not "
                             f"{_describe(value)}")
    return int(value)


def _fn_id(view, value):
    if isinstance(value, (NodeRef, RelRef)):
        return value.id
    raise _cant_take(value)


def _fn_type(view, value):
    if isinstance(value, RelRef):
        return view.edge_type(value.id)
    raise _cant_take(value)


def _fn_labels(view, value):
    if isinstance(value, NodeRef):
        return view.node_labels(value.id)
    raise _cant_take(value)


def _fn_properties(view, value):
    if isinstance(value, NodeRef):
        return view.node_properties(value.id)
    if isinstance(value, RelRef):
        return view.edge_properties(value.id)
    if isinstance(value, dict):
        return value
    raise _cant_take(value)


def _fn_keys(view, value):
    return list(_fn_properties(view, value))


def _fn_startnode(view, value):
    if isinstance(value, RelRef):
        return NodeRef(view.edge(value.id)[0])
    raise _cant_take(value)


def _fn_endnode(view, value):
    if isinstance(value, RelRef):
        return NodeRef(view.edge(value.id)[1])
    raise _cant_take(value)


def _fn_size(view, value):
    if isinstance(value, (str, list, tuple, Vector)):
        return len(value)
    raise _cant_take(value)


def _fn_length(view, value):
    if isinstance(value, PathRef):
        return len(value.rels)
    raise _cant_take(value)


def _fn_nodes(view, value):
    if isinstance(value, PathRef):
        return [NodeRef(n) for n in value.nodes]
    raise _cant_take(value)


def _fn_relationships(view, value):
    if isinstance(value, PathRef):
        return [RelRef(r) for r in value.rels]
    raise _cant_take(value)


def _fn_head(view, value):
    if _kind(value) != "list":
        raise _cant_take(value)
    return value[0] if value else None


def _fn_last(view, value):
    if _kind(value) != "list":
        raise _cant_take(value)
    return value[-1] if value else None


def _fn_range(view, start, end, step=1):
    for value in (start, end, step):
        if not _is_integer(value):
            raise _ArgumentError(f"needs whole numbers, not {_describe(value)}")
    if step == 0:
        raise _ArgumentError("needs a step other than 0")
    return list(range(int(start), int(end) + (1 if step > 0 else -1), int(step)))


# the numbers toFloat() and toInteger() read from strings, as Java writes them
_FLOAT_TEXT = re.compile(
    r"[+-]?(?:NaN|Infinity|(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)")
_INTEGER_TEXT = re.compile(r"[+-]?[0-9]+")


def _parse_float(text: str) -> Optional[float]:
    text = text.strip()
    return float(text) if _FLOAT_TEXT.fullmatch(text) else None


def _int64(value: int) -> Optional[int]:
    """`value`, or `None` when it doesn't fit in a 64-bit integer."""
    return value if -2**63 <= value < 2**63 else None


def _fn_tofloat(view, value):
    if isinstance(value, str):
        return _parse_float(value)
    number = _number_arg(value)
    try:
        return float(number)
    except OverflowError:
        raise _ArgumentError(f"can't take {_describe(value)}, which is too large for a float")


def _fn_tointeger(view, value):
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if _INTEGER_TEXT.fullmatch(text):
            return _int64(int(text))
        number = _parse_float(text)
        if number is None:
            return None
    else:
        number = _number_arg(value)
        if isinstance(number, int):
            return number
    # a float rounds toward zero, as in Java
    return _int64(int(number)) if math.isfinite(number) else None


def _fn_tostring(view, value):
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if not isinstance(value, (int, float)) and temporal.kind(value) is not None:
        return temporal.text(value)
    number = _number_arg(value)
    return str(number) if isinstance(number, int) else _float_text(number)


def _float_text(x: float) -> str:
    """`x` as Java (and so Cypher's toString()) writes a double: like `repr()` from 0.001 up to
    10 million, and as in "1.0E7" or "1.5E-4" outside that, with "NaN" and "Infinity"."""
    if x != x:
        return "NaN"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    if x == 0 or 1e-3 <= abs(x) < 1e7:
        return repr(x)
    sign, digits, exponent = decimal.Decimal(repr(x)).as_tuple()
    exponent += len(digits) - 1
    digits = "".join(map(str, digits)).rstrip("0") or "0"
    return f"{'-' if sign else ''}{digits[0]}.{digits[1:] or '0'}E{exponent}"


def _fn_lower(view, value):
    if isinstance(value, str):
        return value.lower()
    raise _cant_take(value)


def _fn_upper(view, value):
    if isinstance(value, str):
        return value.upper()
    raise _cant_take(value)


def _fn_split(view, value, delimiter):
    if not isinstance(value, str):
        raise _cant_take(value)
    if isinstance(delimiter, str):
        delimiters = [delimiter]
    elif _kind(delimiter) == "list" and all(isinstance(d, str) for d in delimiter):
        delimiters = list(delimiter)
    else:
        raise _ArgumentError(f"needs the delimiter to be a string or a list of strings, not "
                             f"{_describe(delimiter)}")
    found = [d for d in delimiters if d]
    if not found:
        # an empty delimiter splits the string into its characters
        return list(value) if delimiters else [value]
    if len(found) == 1:
        return value.split(found[0])
    return re.split("|".join(map(re.escape, sorted(found, key=len, reverse=True))), value)


def _fn_substring(view, value, start, length=None):
    if not isinstance(value, str):
        raise _cant_take(value)
    start = _count_arg(start, "the start")
    if length is None:
        return value[start:]
    return value[start:start + _count_arg(length, "the length")]


def _fn_left(view, value, length):
    if not isinstance(value, str):
        raise _cant_take(value)
    return value[:_count_arg(length, "the length")]


def _fn_right(view, value, length):
    if not isinstance(value, str):
        raise _cant_take(value)
    return value[max(len(value) - _count_arg(length, "the length"), 0):]


def _fn_abs(view, value):
    return abs(_number_arg(value))


def _fn_floor(view, value):
    x = float(_number_arg(value))
    return float(math.floor(x)) if math.isfinite(x) else x


def _fn_ceil(view, value):
    x = float(_number_arg(value))
    return float(math.ceil(x)) if math.isfinite(x) else x


def _fn_sqrt(view, value):
    x = float(_number_arg(value))
    return math.sqrt(x) if x >= 0 else math.nan


# the rounding modes of round(x, precision, mode), as Java names them
_ROUNDING_MODES = {mode: getattr(decimal, f"ROUND_{mode}") for mode in (
    "UP", "DOWN", "CEILING", "FLOOR", "HALF_UP", "HALF_DOWN", "HALF_EVEN")}


def _fn_round(view, value, precision=None, mode=None):
    x = float(_number_arg(value))
    if precision is None:
        # to the nearest whole number, with halves toward positive infinity
        if not math.isfinite(x):
            return x
        whole = math.floor(x)
        return float(whole + 1 if x - whole >= 0.5 else whole)
    if not _is_integer(precision):
        raise _ArgumentError(f"needs the precision to be a whole number, not "
                             f"{_describe(precision)}")
    rounding = decimal.ROUND_HALF_UP
    if mode is not None:
        rounding = _ROUNDING_MODES.get(mode.upper()) if isinstance(mode, str) else None
        if rounding is None:
            modes = [f"'{m}'" for m in _ROUNDING_MODES]
            modes = ", ".join(modes[:-1]) + " or " + modes[-1]
            raise _ArgumentError(f"needs the rounding mode to be one of {modes}, not "
                                 f"{_describe(mode)}")
    if not math.isfinite(x):
        return x
    # a double has no digits beyond 400 places either side of the point
    places = min(max(int(precision), -400), 400)
    exact = decimal.Decimal(repr(x))
    return float(exact.quantize(decimal.Decimal(1).scaleb(-places), rounding=rounding,
                                context=decimal.Context(prec=1000)))


def _fn_temporal(fn: str):
    """The implementation of `date()`, `datetime()` and the rest (see `temporal.make()`)."""
    def apply(view, value=None):
        if not (value is None or isinstance(value, (str, dict)) or temporal.kind(value)):
            raise _cant_take(value)
        try:
            return temporal.make(fn, value, view.now)
        except temporal.TemporalError as e:
            raise _ArgumentError(str(e)) from None
    return apply


def _fn_timestamp(view):
    epoch = datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)
    return (view.now() - epoch) // datetime.timedelta(milliseconds=1)


def _fn_between(unit: Optional[str]):
    """The implementation of `duration.between()` (no `unit`), `duration.inMonths()`,
    `duration.inDays()` and `duration.inSeconds()`."""
    def apply(view, a, b):
        try:
            return temporal.between(a, b, unit)
        except temporal.TemporalError as e:
            raise _ArgumentError(str(e)) from None
    return apply


def _fn_similarity(metric: str):
    """The implementation of `vector.similarity.cosine()` and `vector.similarity.euclidean()`,
    which score as Neo4j does, from 0 to 1: (1 + cos) / 2, null for a zero vector, and
    1 / (1 + d²) for the distance d. They take `Vector`s or lists of numbers, in `f64`."""
    def apply(view, a, b):
        try:
            return vector_similarity(_read_once(view, a), _read_once(view, b), metric)
        except ValueError:
            raise _ArgumentError(_not_vectors(a, b)) from None
    return apply


def _read_once(view: "GraphView", value: Any) -> Any:
    """A list of numbers as `vector_similarity()` reads it, read once while the same list comes
    again, as a parameter's does on every row (a `Vector` needs no reading). The view keeps the
    list, so its ID stays its own, and keeps up to 64 of them."""
    if type(value) is not list:
        return value
    found = view.similarity_values.get(id(value))
    if found is not None and found[0] is value:
        return found[1]
    read = read_similarity_values(value)
    if read is None:
        return value
    if len(view.similarity_values) >= 64:
        view.similarity_values.clear()
    view.similarity_values[id(value)] = (value, read)
    return read


def _not_vectors(a: Any, b: Any) -> str:
    """Why `a` and `b` aren't two lists of finite numbers of the same length, for
    `_fn_similarity()`."""
    for which, value in (("first", a), ("second", b)):
        problem = _not_numbers(value, f"the {which} argument")
        if problem is not None:
            return f"takes two lists of {problem}"
    return f"takes two lists of the same length, not of {len(a)} and {len(b)} numbers"


def _not_numbers(value: Any, what: str) -> Optional[str]:
    """Why `value`, which is `what`, isn't a non-empty list of finite numbers, as in "numbers,
    but `what` is empty", or `None` when it is one."""
    if _kind(value) != "list":
        return f"numbers, but {what} is {_describe(value)}"
    if not len(value):
        return f"numbers, but {what} is empty"
    for i, item in enumerate(value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return f"numbers, but item {i} of {what} is {_describe(item)}"
        try:
            finite = math.isfinite(item)
        except OverflowError:  # an int too large for a float
            finite = False
        if not finite:
            return f"finite numbers, but item {i} of {what} is {_describe(item)}"
    return None


# the functions that make temporal values, whose value for constant arguments is computed once
_TEMPORAL_FUNCTIONS = frozenset(temporal.FUNCTIONS)


# lower-cased name -> (fewest arguments, most arguments, implementation); an implementation
# takes the view and the argument values, which aren't null, and raises an _ArgumentError for a
# value it can't take. `exists()` and `coalesce()` are handled by the evaluator itself.
_FUNCTIONS = {
    "id": (1, 1, _fn_id), "type": (1, 1, _fn_type), "labels": (1, 1, _fn_labels),
    "properties": (1, 1, _fn_properties), "keys": (1, 1, _fn_keys),
    "startnode": (1, 1, _fn_startnode), "endnode": (1, 1, _fn_endnode),
    "size": (1, 1, _fn_size), "length": (1, 1, _fn_length), "nodes": (1, 1, _fn_nodes),
    "relationships": (1, 1, _fn_relationships), "head": (1, 1, _fn_head),
    "last": (1, 1, _fn_last), "range": (2, 3, _fn_range),
    "tofloat": (1, 1, _fn_tofloat), "tointeger": (1, 1, _fn_tointeger),
    "tostring": (1, 1, _fn_tostring), "tolower": (1, 1, _fn_lower),
    "toupper": (1, 1, _fn_upper), "split": (2, 2, _fn_split),
    "substring": (2, 3, _fn_substring), "left": (2, 2, _fn_left), "right": (2, 2, _fn_right),
    "abs": (1, 1, _fn_abs), "floor": (1, 1, _fn_floor), "ceil": (1, 1, _fn_ceil),
    "round": (1, 3, _fn_round), "sqrt": (1, 1, _fn_sqrt),
    "coalesce": (1, math.inf, None), "exists": (1, 1, None),
    **{fn: (0, 1, _fn_temporal(fn)) for fn in temporal.FUNCTIONS if fn != "duration"},
    "duration": (1, 1, _fn_temporal("duration")), "timestamp": (0, 0, _fn_timestamp),
    "duration.between": (2, 2, _fn_between(None)),
    "duration.inmonths": (2, 2, _fn_between("months")),
    "duration.indays": (2, 2, _fn_between("days")),
    "duration.inseconds": (2, 2, _fn_between("seconds")),
    "vector.similarity.cosine": (2, 2, _fn_similarity("cosine")),
    "vector.similarity.euclidean": (2, 2, _fn_similarity("euclidean")),
}
# lower-cased name -> the name as documented
_FUNCTION_NAMES = {f.lower(): f for f in (
    "id", "type", "labels", "properties", "keys", "startNode", "endNode", "size", "length",
    "nodes", "relationships", "head", "last", "range", "toFloat", "toInteger", "toString",
    "toLower", "toUpper", "split", "substring", "left", "right", "abs", "floor", "ceil", "round",
    "sqrt", "coalesce", "exists", "date", "datetime", "localdatetime", "time", "localtime",
    "timestamp", "duration", "duration.between", "duration.inMonths", "duration.inDays",
    "duration.inSeconds", "vector.similarity.cosine", "vector.similarity.euclidean")}
_AGGREGATE_NAMES = ("avg", "collect", "count", "max", "min", "percentileCont", "percentileDisc",
                    "stDev", "stDevP", "sum")
_AGGREGATE_WRITTEN = {name.lower(): name for name in _AGGREGATE_NAMES}


def _arity(least: int, most: float) -> str:
    """How many arguments a function takes, as in "two or three arguments"."""
    words = ["no", "one", "two", "three"]
    if most == math.inf:
        return f"at least {words[least]} argument{'s' if least > 1 else ''}"
    if least == most:
        return f"{words[least]} argument{'s' if least > 1 else ''}"
    joiner = " or " if most == least + 1 else " to "
    return f"{words[least]}{joiner}{words[int(most)]} arguments"


def _unknown_function(written: str) -> str:
    over_lists = ["all", "any", "none", "single", "reduce"]
    close = _close_names(written, [*_FUNCTION_NAMES.values(), *_AGGREGATE_NAMES, *over_lists])
    if close:
        close = [f"{name}()" for name in close]
        options = close[0] if len(close) == 1 else ", ".join(close[:-1]) + " or " + close[-1]
        return f"the function {written}() isn't supported; did you mean {options}?"
    known = ", ".join(f"{name}()" for name in _FUNCTION_NAMES.values())
    aggregates = ", ".join(f"{name}()" for name in _AGGREGATE_NAMES)
    return (f"the function {written}() isn't supported (the supported ones are {known}, the "
            f"aggregating {aggregates}, and all(), any(), none(), single() and reduce(), which "
            "take a variable over a list)")


def conjuncts(expr: Optional[Expr]) -> list[Expr]:
    """The parts of a top-level `AND` (the whole expression if it isn't one, none for `None`)."""
    if expr is None:
        return []
    if isinstance(expr, BoolOp) and expr.op == "AND":
        return [part for operand in expr.operands for part in conjuncts(operand)]
    return [expr]


def variables_in(expr: Expr) -> set[str]:
    """The variables an expression reads."""
    return {sub.name for sub in _free(expr)}


def element_conditions(variable: str, element: Union[NodePattern, RelPattern]) -> list[Expr]:
    """The conditions a pattern element puts on its variable, as `WHERE` expressions: `(n:A:B)`
    is `n:A AND n:B`, `-[r:A|B]-` is `r:A|B`, and `{k: v}` is `n.k = v`."""
    var = Var(variable, element.pos)
    conditions: list[Expr] = []
    if element.test is not None:
        conditions.append(HasLabels(var, [], element.pos, test=element.test))
    elif isinstance(element, NodePattern):
        conditions += [HasLabels(var, [group], element.pos) for group in element.labels]
    elif element.types:
        conditions.append(HasLabels(var, [tuple(element.types)], element.pos))
    for key, value in element.props.items():
        conditions.append(Compare("=", Prop(var, key, value.pos), value, value.pos))
    return conditions


# =============================================================================
# Planning
# =============================================================================


@dataclass
class Step:
    """One step of a `Stage`. It binds one node, or one relationship and the node at its far end.

    - `"scan"` binds `node` to each node of the graph. With a `seed` (the operator and value
      side of an `id(node) = value` or `id(node) IN value` condition), it binds only those IDs.
    - `"expand"` binds `rel` to each edge at the bound node `start`, as
      `_incident_edges(start, direction)` lists them, and `node` to the edge's other end.
    - `"connect"` is the same, for edges whose other end is the already bound `node`.

    A variable-length relationship has `hops` (its `(min, max)`), and binds `rel` to each path
    of edges from `start` instead, each edge passing `edge_conditions` (which read the plan's
    `edge_slot`). With `reverse`, the path runs from `node` to `start` in the pattern, so its
    edges are bound in the opposite order. A `fixed` relationship was bound by an earlier clause,
    so the step only checks that edge.
    - `"shortest"` binds the variable-length `rel` of `shortestPath()` (with `shortest` `"one"`)
      or `allShortestPaths()` (`"all"`) to the shortest paths from the bound node `start` to
      the bound `node` (see `Matcher._extend()`).

    `paths` lists the path variables the step completes, which are bound with its slots.
    `conditions` are checked as soon as the step has bound its slots.
    """

    kind: str
    node: str
    rel: Optional[str] = None
    start: Optional[str] = None
    direction: Optional[str] = None
    seed: Optional[tuple[str, Expr]] = None
    conditions: list[Expr] = field(default_factory=list)
    hops: Optional[tuple[int, Optional[int]]] = None
    edge_conditions: list[Expr] = field(default_factory=list)
    reverse: bool = False
    fixed: bool = False
    paths: list[str] = field(default_factory=list)
    shortest: Optional[str] = None

    def __str__(self) -> str:
        if self.kind == "scan":
            return f"scan {self.node}" + (" by id" if self.seed else "")
        rel = self.rel
        if self.hops is not None:
            low, high = self.hops
            rel += f"*{low}" if low == high else f"*{low}..{'' if high is None else high}"
        arrow = {"out": "-[{}]->", "in": "<-[{}]-", "both": "-[{}]-"}[self.direction]
        kind = "all shortest" if self.shortest == "all" else self.kind
        return f"{kind} ({self.start}){arrow.format(rel)}({self.node})"


@dataclass
class Stage:
    """The plan of one `MATCH` clause.

    `entry` holds the conditions that read only slots bound by earlier clauses (or none at all),
    checked before the clause's `steps`. `new` lists the slots the clause binds, and `joined`
    the slots of earlier clauses that its patterns use again. `paths` lists the path variables
    whose patterns earlier clauses bound entirely, bound before `entry` is checked.
    """

    optional: bool
    steps: list[Step]
    entry: list[Expr]
    new: list[str]
    joined: list[str]
    paths: list[str] = field(default_factory=list)


def _id_seed(condition: Expr, slot: str) -> Optional[tuple[str, Expr]]:
    """`("=", value)` or `("IN", value)` when `condition` is `id(slot) = value` (either way round)
    or `id(slot) IN value`, and `value` reads no variable."""
    if not isinstance(condition, Compare) or condition.op not in ("=", "IN"):
        return None
    sides = [(condition.left, condition.right)]
    if condition.op == "=":
        sides.append((condition.right, condition.left))
    for call, value in sides:
        if (isinstance(call, Call) and call.name.lower() == "id" and call.args == [Var(slot)]
                and not variables_in(value)):
            return condition.op, value
    return None


def _selectivity(conditions: list[Expr], slot: str) -> int:
    """A rough measure of how few nodes the conditions on `slot` alone let through: an ID
    beats a property value, which beats a label, which beats any other test."""
    score = 0
    for condition in conditions:
        if _id_seed(condition, slot):
            score += 100
        elif isinstance(condition, Compare) and condition.op == "=":
            score += 4
        elif isinstance(condition, HasLabels):
            score += 2
        else:
            score += 1
    return score


_FLIP = {"out": "in", "in": "out", "either": "both"}
# a step's direction, followed backwards
_BACK = {"out": "in", "in": "out", "both": "both"}


class Plan:
    """The order in which to bind the slots of a query, and where each condition is checked.

    - **Slots:** a slot is a node or relationship of the patterns. Each named variable is one
      slot, however often it appears. Each anonymous element gets a slot of its own, named so
      that no variable clashes with it (`" 0"`, `" 1"`, ...). `slots` maps every slot to its
      kind (as in `Query.variables`), in the order they first appear. `paths` maps each
      variable-length relationship to its left and right node slots.
    - **Path variables:** a path variable is a slot too, just before those of its pattern, and
      `walks` maps it to the slots it's made of: the first node, then each relationship. It's
      bound by the step that binds the last of those (or before the stage's entry conditions,
      when earlier clauses bound them all).
    - **Shortest paths:** the relationship of `shortestPath()` or `allShortestPaths()` is never
      followed to reach a node. Its two nodes are bound first, like any others, and a
      `"shortest"` step after the clause's other steps finds the paths between them.
    - **Stages:** each `MATCH` clause is a `Stage`, planned with the slots of the clauses before
      it already bound. The inputs of a part after `WITH` (`Query.inputs`), and then the
      variables of its `UNWIND`s, are the first slots, bound before the first stage
      (`Query.starts`).
    - **Conditions:** the patterns' labels, types and properties (`element_conditions()`) and
      the parts of the clause's `WHERE` (`conjuncts()`). Each is checked at the first step that
      has bound every slot it reads. Those of a variable-length relationship are checked on
      each of its edges instead, through the slot `edge_slot`, unless they read other
      variables too, as in `(a)-[* {k: a.k}]->(b)`: those are an `all()` over the edges of the
      path, checked once its slots and theirs are bound. Those that read a shortest
      path's relationship (or its path variable) go to its `"shortest"` step, so they decide
      which paths are the shortest.
    - **Order:** each connected group of patterns starts at its most constrained node (by
      `_selectivity()`, ties going to the first), or at a node bound by an earlier clause. It
      then grows along relationships, closing a cycle (`"connect"`) whenever it can, so that
      every later node is reached through an edge rather than by a scan. Groups that share no
      variable are scanned one after another, which gives their cross product.
    - **Directions:** on an undirected graph every relationship is followed with `"both"`, so
      `-->`, `<--` and `--` mean the same.
    """

    def __init__(self, query: Query, directed: bool = True):
        self.slots: dict[str, str] = dict(query.starts)
        self.paths: dict[str, tuple[str, str]] = {}
        self.walks: dict[str, list[str]] = {}
        self.edge_slot = " edge"
        while self.edge_slot in query.variables:
            self.edge_slot += "_"
        self._counter = 0
        self.stages = [self._stage(clause, query, directed) for clause in query.clauses]

    def _stage(self, clause: Clause, query: Query, directed: bool) -> Stage:
        before = set(self.slots)
        used: dict[str, str] = {}  # the slots of this clause, in order
        rels = []  # (slot, left node, right node, arrow, hops)
        conditions: list[Expr] = []
        per_edge: dict[str, list[Expr]] = {}

        def slot(element: Union[NodePattern, RelPattern], kind: str) -> str:
            name = element.variable
            while name is None or (element.variable is None and name in query.variables):
                name, self._counter = f" {self._counter}", self._counter + 1
            self.slots.setdefault(name, kind)
            used.setdefault(name, kind)
            if kind == "relationships":
                edge = per_edge[name] = []
                for condition in element_conditions(self.edge_slot, element):
                    if variables_in(condition) <= {self.edge_slot}:
                        edge.append(condition)
                        continue
                    # one that reads other variables holds for every edge, once they're bound
                    every = Comprehension("all", self.edge_slot, Var(name, element.pos),
                                          condition, pos=condition.pos)
                    every.kind = "relationship"
                    conditions.append(every)
            else:
                conditions.extend(element_conditions(name, element))
            return name

        shortest = []  # the rels of shortestPath() patterns, as in `rels`, then the mode
        for pattern in clause.patterns:
            if pattern.variable is not None:
                self.slots[pattern.variable] = used[pattern.variable] = "path"
            left = slot(pattern.nodes[0], "node")
            walk = [left]
            for rel, node in zip(pattern.rels, pattern.nodes[1:]):
                rel_slot = slot(rel, "relationship" if rel.length is None else "relationships")
                right = slot(node, "node")
                found = (rel_slot, left, right, rel.direction, rel.length)
                if pattern.shortest is None:
                    rels.append(found)
                else:
                    shortest.append((*found, pattern.shortest))
                if rel.length is not None:
                    self.paths[rel_slot] = (left, right)
                walk.append(rel_slot)
                left = right
            if pattern.variable is not None:
                self.walks[pattern.variable] = walk
        conditions += conjuncts(clause.where)

        # the path variables whose patterns earlier clauses bound entirely
        pending = [p for p in used if used[p] == "path"]
        early = [p for p in pending if set(self.walks[p]) <= before]
        pending = [p for p in pending if p not in early]
        ready = before | set(early)

        needs = [variables_in(c) for c in conditions]
        new = [s for s in used if s not in before]
        entry = [c for c, n in zip(conditions, needs) if n <= ready]
        alone = {s: [c for c, n in zip(conditions, needs) if n == {s}] for s in new}
        score = {s: _selectivity(alone[s], s) for s in new}
        score.update({s: 10**9 for s in used if s in before})

        steps: list[Step] = []
        placed = [n <= ready for n in needs]
        bound = set(ready)

        def add(step: Step) -> None:
            bound.update(s for s in (step.node, step.rel) if s is not None)
            for p in list(pending):
                if set(self.walks[p]) <= bound:
                    pending.remove(p)
                    step.paths.append(p)
                    bound.add(p)
            for i, n in enumerate(needs):
                if not placed[i] and n <= bound:
                    placed[i] = True
                    step.conditions.append(conditions[i])
            steps.append(step)

        nodes = [s for s, kind in used.items() if kind == "node"]
        todo = list(rels)
        while todo or len(bound & set(nodes)) < len(nodes):
            ready = [r for r in todo if r[1] in bound or r[2] in bound]
            if not ready:
                start = max((s for s in nodes if s not in bound), key=score.__getitem__)
                seed = next(filter(None, (_id_seed(c, start) for c in alone[start])), None)
                add(Step("scan", start, seed=seed))
                continue
            closing = [r for r in ready if r[1] in bound and r[2] in bound]
            if closing:
                rel = closing[0]
            else:
                rel = max(ready, key=lambda r: score[r[2] if r[1] in bound else r[1]])
            todo.remove(rel)
            rel_slot, left, right, arrow, hops = rel
            if left in bound:
                start, node, direction = left, right, "both" if arrow == "either" else arrow
            else:
                start, node, direction = right, left, _FLIP[arrow]
            add(Step("connect" if closing else "expand", node, rel_slot, start,
                     direction if directed else "both", hops=hops,
                     edge_conditions=per_edge.get(rel_slot, []), reverse=start != left,
                     fixed=rel_slot in before))
        # a shortest path joins two nodes bound by now, and is never followed to reach one
        for rel_slot, left, right, arrow, hops, mode in shortest:
            direction = "both" if arrow == "either" or not directed else arrow
            add(Step("shortest", right, rel_slot, left, direction, hops=hops,
                     edge_conditions=per_edge[rel_slot], shortest=mode))
        return Stage(clause.optional, steps, entry, new, [s for s in used if s in before], early)

    @property
    def steps(self) -> list[Step]:
        """The steps of every stage, in order."""
        return [step for stage in self.stages for step in stage.steps]

    def __str__(self) -> str:
        lines = []
        for i, stage in enumerate(self.stages):
            if i or stage.optional:
                lines.append("optional match" if stage.optional else "match")
            lines += [str(step) for step in stage.steps]
        return "\n".join(lines)


# =============================================================================
# Matching
# =============================================================================

_SCALARS = (bool, int, float, str)
_MIRROR = {"=": "=", "<>": "<>", "<": ">", "<=": ">=", ">": "<", ">=": "<="}


def _native(expr: Expr, kinds: dict[str, str], index: dict[str, int],
            evaluator: Evaluator) -> Optional[tuple]:
    """The native form of a condition, which the Rust search checks without calling Python (see
    `src/cypher.rs`), or `None` when it has none. Slots are given by position (`index`).

    The forms are label and type tests on a variable, comparisons of a property or an `id()`
    with a constant scalar or with another property or `id()`, `IN` a list of constant scalars,
    `IS NULL` and `exists()` on a property or variable, comparisons of two IDs (`id(a) <
    id(b)`, or `a = b` for two variables of the same kind), `STARTS WITH`, `ENDS WITH` and
    `CONTAINS` on properties, IDs and constants, and `AND` and `OR` of native forms. A constant
    is a literal or parameter, or arithmetic of them, whose value is exactly `None`, a `bool`,
    an `int`, a `float` or a `str`, so that Rust reads it as Python does.

    A time property of ordinal time is read as a `TimeStage` in Rust too (see `_compile()`),
    which orders by its stage. Comparing one with a string that isn't a stage, or with another
    property, has no native form, so that Python notes it for a warning (see `_clash()`).
    """

    def single(e: Expr) -> Optional[int]:
        # a node or relationship variable (not a variable-length one)
        if isinstance(e, Var) and kinds[e.name] in ("node", "relationship"):
            return index[e.name]
        return None

    def stages(e: Expr) -> Optional[dict]:
        # the `TimeStage`s of a time property of ordinal time
        if isinstance(e, Prop) and single(e.subject) is not None:
            nodes, edges = evaluator.view.time_stages
            return (nodes if kinds[e.subject.name] == "node" else edges).get(e.key)
        return None

    def operand(e: Expr) -> Optional[tuple]:
        if isinstance(e, Prop) and single(e.subject) is not None:
            return ("prop", single(e.subject), e.key)
        if (isinstance(e, Call) and e.name.lower() == "id" and len(e.args) == 1
                and single(e.args[0]) is not None):
            return ("id", single(e.args[0]))
        return None

    def constant(e: Expr) -> tuple[bool, Any]:
        # `(True, value)` for a literal or parameter scalar, or arithmetic of them
        if isinstance(e, (Literal, Param)) or isinstance(e, (Unary, Arith)) and _constant(e):
            try:
                value = evaluator.compile(e)({})
            except ValueError:  # as 1 / 0, raised by the row that reaches it
                return False, None
            if value is None or type(value) in _SCALARS:
                return True, value
        return False, None

    def constants(e: Expr) -> Optional[list]:
        if isinstance(e, ListExpr):
            found = [constant(item) for item in e.items]
            return [v for _, v in found] if all(ok for ok, _ in found) else None
        if isinstance(e, (Literal, Param)):
            value = evaluator.compile(e)({})
            if (type(value) in (list, tuple)
                    and all(v is None or type(v) in _SCALARS for v in value)):
                return list(value)
        return None

    if isinstance(expr, BoolOp) and expr.op in ("AND", "OR"):
        parts = [_native(e, kinds, index, evaluator) for e in expr.operands]
        return None if any(p is None for p in parts) else (expr.op.lower(), parts)
    if isinstance(expr, HasLabels):
        # (a label expression other than groups is tested in Python)
        slot = None if expr.test is not None else single(expr.subject)
        return None if slot is None else ("labels", slot, [list(g) for g in expr.labels])
    if isinstance(expr, IsNull):
        if isinstance(expr.operand, Var):
            return ("null", index[expr.operand.name], None, expr.negated)
        found = operand(expr.operand)
        if found is not None and found[0] == "prop":
            return ("null", found[1], found[2], expr.negated)
        return None
    if isinstance(expr, Call) and expr.name.lower() == "exists" and len(expr.args) == 1:
        found = operand(expr.args[0])
        if found is not None and found[0] == "prop":
            return ("null", found[1], found[2], True)
        return None
    if not isinstance(expr, Compare):
        return None
    op, left, right = expr.op, expr.left, expr.right
    if op == "IN":
        lhs, items = operand(left), constants(right)
        return None if lhs is None or items is None else ("in", lhs, items)
    if op in ("STARTS WITH", "ENDS WITH", "CONTAINS"):
        terms = []
        for e in (left, right):
            ok, value = constant(e)
            terms.append(("const", value) if ok else operand(e))
        return None if None in terms else ("text", op, *terms)
    if op not in _MIRROR:
        return None
    lhs, rhs = operand(left), operand(right)
    if lhs is not None and rhs is not None:
        if lhs[0] == rhs[0] == "id":
            return ("ids", lhs[1], rhs[1], op)
        if (stages(left) is None) != (stages(right) is None):
            return None
        return ("cmp2", lhs, op, rhs)
    if lhs is not None or rhs is not None:
        ok, value = constant(right if lhs is not None else left)
        if not ok:
            return None
        found = stages(left if lhs is not None else right)
        if found is not None and isinstance(value, str) and value not in found:
            return None
        return ("cmp", lhs, op, value) if lhs is not None else ("cmp", rhs, _MIRROR[op], value)
    a, b = single(left), single(right)
    if (op in ("=", "<>") and a is not None and b is not None
            and kinds[left.name] == kinds[right.name]):
        return ("ids", a, b, op)
    return None


def _input_key(values: tuple, kinds: list[str]) -> Optional[tuple]:
    """A key for the values a subquery imports (as a binding holds them, for variables of
    `kinds`), under which to keep its result, or `None` when they can't make one. A `"value"`
    keeps its type, so that `1` and `1.0` (and `true`) aren't the same, and only a `null`, a
    boolean, an integer, a string or a float other than NaN can make one."""
    key = []
    for value, kind in zip(values, kinds):
        if kind == "value":
            if type(value) not in _SIMPLE and type(value) is not bool or value != value:
                return None
            value = (type(value), value)
        key.append(value)
    return tuple(key)


def _as_shortest(query: Query) -> Query:
    """`query`, a subquery that only needs to know whether it has a match, with its pattern
    made a shortest path when that has the same matches and is faster to search: the pattern
    is one variable-length relationship of at least 0 or 1 hops, without a variable, between
    two nodes that the query around it binds. A walk can then reach the far node in some
    number of hops exactly when a shortest path can."""
    if query.previous is not None or query.feeds or len(query.clauses) != 1:
        return query
    clause = query.clauses[0]
    if len(clause.patterns) != 1:
        return query
    pattern = clause.patterns[0]
    if pattern.variable is not None or pattern.shortest is not None or len(pattern.rels) != 1:
        return query
    rel, ends = pattern.rels[0], pattern.nodes
    if (rel.length is None or rel.length[0] > 1 or rel.variable is not None
            or any(node.variable not in query.inputs for node in ends)):
        return query
    shortest = replace(pattern, shortest="one")
    return replace(query, clauses=[replace(clause, patterns=[shortest])])


def _schema_visualization(graph: Any, view: GraphView, args: list, fail) -> list[dict]:
    """The rows of `CALL db.schema.visualization()`: one, with `nodes`, a map `{"name": label}`
    for each node label, and `relationships`, a map `{"start": label, "type": type, "end":
    label}` for each relationship type and pair of labels of the nodes it joins (every pair,
    for nodes of several labels), sorted by label, and by type and then labels. An edge without
    a type, or one that joins a node without labels, adds none. In an undirected graph, `start`
    is the label first in alphabetical order, as in `Graph.get_schema()`."""
    labels: set[str] = set()
    for node in graph.get_node_ids():
        labels.update(view.node_labels(node))
    found: set[tuple[str, str, str]] = set()
    for edge in graph.edge_ids():
        rel = view.edge_type(edge)
        if rel is None:
            continue
        source, target, _, _ = view.edge(edge)
        for start in view.node_labels(source):
            for end in view.node_labels(target):
                ends = (end, start) if not graph.is_directed and end < start else (start, end)
                found.add((ends[0], rel, ends[1]))
    nodes = [{"name": label} for label in sorted(labels)]
    rels = [{"start": start, "type": rel, "end": end}
            for start, rel, end in sorted(found, key=lambda t: (t[1], t[0], t[2]))]
    return [{"nodes": nodes, "relationships": rels}]


def _query_nodes(graph: Any, view: GraphView, args: list, fail) -> list[dict]:
    """The rows of `CALL db.index.vector.queryNodes(index, k, query)`: the `k` nodes whose
    `Vector`s in the attribute `index` (which stands for a Neo4j vector index) are the most
    similar to `query`, a `Vector` or a list of numbers, each as `{"node": id, "score": score}`,
    with Neo4j's cosine score, (1 + cos) / 2, highest first and ties in ID order. As in a Neo4j
    index, nodes without a vector and those with a zero vector (which has no cosine) are left
    out."""
    name = "db.index.vector.queryNodes()"
    index, k, query = args
    if not isinstance(index, str):
        fail(0, f"{name} takes the index name as a string, the attribute that holds the "
                f"vectors, not {_describe(index)}")
    if not _is_integer(k) or k < 1:
        fail(1, f"{name} takes the number of nodes as a positive integer, not {_describe(k)}")
    problem = None if isinstance(query, Vector) else _not_numbers(query, "the query vector")
    if problem is not None:
        fail(2, f"{name} takes a list of {problem}")
    try:
        query = Vector(query)
    except (TypeError, ValueError) as e:  # a value too large for a 32-bit float
        fail(2, f"the query vector of {name} can't be a Vector: {e}")
    if not any(query):
        fail(2, f"the query vector of {name} is all zeros, so it has no cosine similarity")
    found = view.vectors.get(index)
    if found is None:
        try:
            found = view.vectors[index] = node_vectors(graph, index)
        except (TypeError, ValueError) as e:  # not a Vector, or vectors of two lengths
            fail(0, str(e))
    ids, vectors = found
    if not ids:
        fail(0, _no_vectors(graph, view, index))
    if len(vectors[0]) != len(query):
        fail(2, f"the query vector has {len(query)} values, but the {index!r} vectors have "
                f"{len(vectors[0])}")
    return [{"node": ids[i], "score": score} for i, score in vector_index_query(vectors, query, k)]


def _no_vectors(graph: Any, view: GraphView, index: str) -> str:
    """Why `db.index.vector.queryNodes()` has no vectors to search in the attribute `index`."""
    held = sorted({key for node in graph.get_node_ids()
                   for key, value in view.node(node)[1].items() if isinstance(value, Vector)})
    message = f"no node has a vector in the attribute {index!r}, which the index name stands for"
    if held:
        return f"{message}; the attributes with vectors are {_listing(held)}"
    return f"{message}; set_node_vectors() gives nodes vectors"


# how to find the rows of each procedure of `_PROCEDURES`, from the graph, its view, the values
# of the arguments, and `fail(i, message)`, which raises an error at argument `i`
_RUN_PROCEDURE = {"db.schema.visualization": _schema_visualization,
                  "db.index.vector.queryNodes": _query_nodes}


class Matcher:
    """Finds the matches of a parsed query in a Rust graph, by a backtracking search over its
    `Plan`.

    - **Matches:** `rows()` gives each match as a tuple with a value for every slot of the plan,
      anonymous ones included, in the order of `plan.slots`; `binding()` turns one into a dict
      of slot → value, and `matches()` yields those dicts. A node or relationship slot holds an
      ID, a variable-length relationship a tuple of edge IDs in pattern order, a path variable a
      tuple `(node IDs, edge IDs)` in pattern order, and a slot that an `OPTIONAL MATCH` found
      nothing for holds `None`. Matches come in search order, which is fixed for a given graph
      and query.
    - **Shortest paths:** a `"shortest"` step first measures the distance of each node to the
      far end by a breadth-first search (backwards from it, and only as far as needed), then
      searches the trails from the near end for each length in turn, from the lower bound up,
      following only edges that keep the far end within reach. The first length with a trail
      that passes the step's conditions is the shortest: `allShortestPaths()` gives every such
      trail, `shortestPath()` the first. The distances skip the edges (and, with
      `distinct_nodes=True`, the nodes) that the rest of the clause uses, but not those of the
      trail itself, so they're lower bounds that only prune the search; a longer length is tried
      only while some branch was cut off by its length. When the two ends are the same node,
      this finds the shortest cycle through it.
    - **Clauses:** each `MATCH` extends the matches of the clauses before it, and drops those it
      can't extend. An `OPTIONAL MATCH` keeps them instead, with its new slots `None`. A pattern
      that uses a `None` slot again matches nothing.
    - **Distinctness:** the relationships of one clause are distinct edges, which is Cypher's
      rule, while nodes may repeat. With `distinct_nodes=True`, the nodes of one clause must be
      distinct too (the inner nodes of variable-length paths included), as in a subgraph
      isomorphism. Different clauses may reuse edges and nodes.
    - **Parts:** for a part after `WITH`, the matcher also makes the `Matcher` and `Projection`
      of the part before it (and so on back), and runs them when it first searches. Each row
      of the `WITH` that passes its `WHERE` becomes one of `inputs`, a tuple of values (as a
      binding holds them) for the first slots, and the search runs once for each input in
      turn. `limit` counts the matches of all of them. A part's feeds then make each input
      rows of their own, in order, which bind their variables as the next slots (a feed at the
      start of a query extends a single empty row): an `UNWIND` a row for each item of its
      list, a `CALL { }` a row for each row of its subquery, whose matchers run once for each
      different set of values it imports, and a procedure a row for each of its rows, found
      once for each different set of argument values.
    - **Subqueries:** a pattern or subquery in an expression has a matcher of its own (and a
      `Projection`, when it has a `RETURN`), which shares the graph's `view` and settings, and
      runs once for each different set of values it imports (`Subquery.imports`), as the
      input of its first part (a `UNION` has a matcher for each of its queries, and gives each
      the values it imports). A pattern, or `EXISTS`, stops at the first row, and one that is
      a single variable-length relationship between two imported nodes, as in `EXISTS
      ((a)-[*]-(b))`, is searched as a shortest path, which has the same matches when it
      only needs one.
    - **When errors are raised:** conditions are compiled when the matcher is made, so a missing
      parameter or an unknown function raises then, even on an empty graph. Errors in values
      (`WHERE n.name`, say) raise when a row meets them.
    - **Engines:** with `engine="rust"`, the search runs in Rust (`src/cypher.rs`), which checks
      the conditions that have a native form (`_native()`) itself and calls the compiled Python
      function for the rest. With `engine="python"`, it runs here, as the reference: both give
      the same matches in the same order, and raise the same errors. The Rust search finds all
      the matches (or the first `limit`) before giving any, while the Python one is lazy.
    """

    def __init__(self, query: Query, text: str, graph: Any, params: Optional[dict] = None,
                 label_key: Optional[str] = "name", distinct_nodes: bool = False,
                 engine: str = "rust", view: Optional[GraphView] = None):
        if engine not in ("rust", "python"):
            raise ValueError(f"engine must be 'rust' or 'python', not {engine!r}")
        self.view = GraphView(graph, label_key) if view is None else view
        # how to make the matcher of a subquery
        self._settings = (text, graph, params, label_key, distinct_nodes, engine)
        self.inputs: Optional[list[tuple]] = None
        self._source: Optional[Projection] = None
        if query.previous is not None:
            before = Matcher(query.previous, *self._settings, view=self.view)
            self._source = Projection(query.previous, before)
        self.plan = plan = Plan(query, graph.is_directed)
        self.graph = graph
        self.distinct_nodes = distinct_nodes
        self.engine = engine
        kinds = {**plan.slots, plan.edge_slot: "relationship"}
        self.evaluator = evaluator = Evaluator(text, kinds, params, self.view)
        evaluator.subqueries = self._subquery
        self._input_kinds = list(query.inputs.values())
        where = None if query.previous is None else query.previous.returns.where
        self._where = None if where is None else evaluator.condition(where)
        # the inputs `_restart()` gives a first part
        self._given: Optional[list[tuple]] = None
        self._stages = [(
            stage,
            [evaluator.condition(c) for c in stage.entry],
            [[evaluator.condition(c) for c in step.conditions] for step in stage.steps],
            [[evaluator.condition(c) for c in step.edge_conditions] for step in stage.steps],
            [step.seed and (step.seed[0], evaluator.compile(step.seed[1]))
             for step in stage.steps],
        ) for stage in plan.stages]
        self._all_nodes: Optional[list[int]] = None
        self._names = list(plan.slots)
        # for each feed, a function of the rows before it that gives the rows after it
        self._feeds = [self._feeder(feed) for feed in query.feeds]
        index = {name: i for i, name in enumerate(kinds)}
        self._node_slots = [index[s] for s, kind in plan.slots.items() if kind == "node"]
        self._edge_slots = [(index[s], kind == "relationships")
                            for s, kind in plan.slots.items() if kind in ("relationship",
                                                                          "relationships")]
        self._paths = [(index[rel], index[left]) for rel, (left, _) in plan.paths.items()]
        # each path variable's first node, then its relationships (and whether each is a list)
        self._walks = {p: (walk[0], [(s, plan.slots[s] == "relationships") for s in walk[1:]])
                       for p, walk in plan.walks.items()}
        self._program = self._compile(kinds, index, label_key) if engine == "rust" else None

    def _compile(self, kinds: dict[str, str], index: dict[str, int],
                 label_key: Optional[str]) -> tuple:
        """The plan as a program for the Rust search (`src/cypher.rs`), with slots given by
        their position in `kinds` (the plan's slots, then its `edge_slot`):

        - program: `(names, kinds, label_key, distinct_nodes, stages, time_stages)`, with the
          `TimeStage`s of the view (`GraphView.time_stages`), which Rust reads the time
          properties of ordinal time as;
        - stage: `(optional, entry, new, joined, steps, paths)`;
        - step: `(kind, node, rel, start, direction, seed, conditions, hops, edge_conditions,
          reverse, fixed, paths)`, where `kind` is `"scan"`, `"expand"`, `"connect"`,
          `"shortest"` or `"all_shortest"`, and `seed` is `None` or a function of no arguments
          that gives the sorted IDs a scan tries;
        - paths: a list of `(path, walk)`, a path variable's slot and those of `Plan.walks`;
        - condition: `(native, fallback)`, a form from `_native()` (or `None`) and the
          compiled function of a binding dict.
        """
        evaluator = self.evaluator

        def conds(exprs, fns):
            return [(_native(e, kinds, index, evaluator), fn) for e, fn in zip(exprs, fns)]

        def paths(names):
            return [(index[p], [index[s] for s in self.plan.walks[p]]) for p in names]

        stages = []
        for stage, entry, checks, edge_checks, seeds in self._stages:
            steps = []
            for step, tests, edge_tests, seed in zip(stage.steps, checks, edge_checks, seeds):
                kind = "all_shortest" if step.shortest == "all" else step.kind
                steps.append((
                    kind, index[step.node],
                    None if step.rel is None else index[step.rel],
                    None if step.start is None else index[step.start],
                    step.direction,
                    None if seed is None else (lambda seed=seed: self._candidates(seed)),
                    conds(step.conditions, tests), step.hops,
                    conds(step.edge_conditions, edge_tests), step.reverse, step.fixed,
                    paths(step.paths),
                ))
            stages.append((stage.optional, conds(stage.entry, entry),
                           [index[s] for s in stage.new], [index[s] for s in stage.joined],
                           steps, paths(stage.paths)))
        return (list(kinds), list(kinds.values()), label_key, self.distinct_nodes, stages,
                self.view.time_stages)

    def _candidates(self, seed) -> list[int]:
        """The nodes a scan tries: all of them, or those an `id()` condition names."""
        if seed is not None:
            op, value = seed[0], seed[1]({})
            if op == "=" or _kind(value) == "list":
                # anything else is left to the condition itself, which knows how to fail
                ids = {int(v) for v in ([value] if op == "=" else value)
                       if _kind(v) == "number" and math.isfinite(v) and v == int(v)
                       and 0 <= v < 2**64}
                return sorted(i for i in ids if self.graph.has_node_id(i))
            if value is None:
                return []
        if self._all_nodes is None:
            self._all_nodes = sorted(self.graph.get_node_ids())
        return self._all_nodes

    def _feed(self) -> None:
        """Find the inputs, once: the rows of the parts before this one that pass the `WHERE`
        of their `WITH` (or for the first part, those `_restart()` gave), then the rows each
        of the part's feeds makes of them, in turn."""
        if self.inputs is not None or (self._source is None and self._given is None
                                       and not self._feeds):
            return
        if self._source is not None:
            rows = self._source.carry(self._input_kinds)
            if self._where is not None:
                names = self._names[:len(self._input_kinds)]
                rows = [row for row in rows if self._where(dict(zip(names, row)))]
        else:
            rows = [()] if self._given is None else self._given
        for feed in self._feeds:
            rows = feed(rows)
        self.inputs = rows

    def _feeder(self, feed: Feed):
        """A function that gives the rows `feed` makes of the rows before it (as tuples of the
        values of the first slots, as a binding holds them), each followed by the values of
        the variables it defines."""
        if isinstance(feed, CallSubquery):
            return self._call(feed)
        if isinstance(feed, ProcedureCall):
            return self._procedure(feed)
        run, kind = self.evaluator.compile(feed.expr), self.plan.slots[feed.variable]

        def unwind(rows):
            unwound = []
            for row in rows:
                value = run(dict(zip(self._names, row)))
                if value is None:
                    continue
                for item in value if _kind(value) == "list" else [value]:
                    # a node or relationship variable holds its ID
                    unwound.append((*row, item if kind == "value" or item is None else item.id))
            return unwound
        return unwind

    def _call(self, call: CallSubquery):
        """The feed of `call` (see `_feeder()`), which runs a matcher (and projection) of each
        query in it once for each different set of values it imports."""
        queries = branches(call.query)
        imports = call.imports
        index = {name: i for i, name in enumerate(self._names)}
        at = [index[name] for name in imports]
        kinds = [self.plan.slots[name] for name in imports]
        columns = list(call.columns)
        runs = []
        for query in queries:
            matcher = Matcher(query, *self._settings, view=self.view)
            own, _ = _carried_kinds(query)
            places = [list(own).index(name) for name in columns]
            runs.append((matcher, Projection(query, matcher),
                         [imports.index(name) for name in query.parts[0].inputs],
                         list(own.values()), places))
        compare = isinstance(call.query, UnionQuery) and not call.query.all
        cache: dict[tuple, list[tuple]] = {}

        def rows_for(values: tuple) -> list[tuple]:
            key = _input_key(values, kinds)
            if key is not None and key in cache:
                return cache[key]
            found, seen = [], set()
            for matcher, projection, given, own, places in runs:
                matcher._restart([tuple([values[i] for i in given])])
                for row in projection.carry(own):
                    # each column as the query around it holds it, a node of a column that
                    # can hold any value as a NodeRef, say
                    row = tuple([row[p] if call.columns[name] == own[p]
                                 else _as_value(own[p], row[p])
                                 for name, p in zip(columns, places)])
                    if compare:
                        same = hashable(tuple([_as_value(call.columns[name], cell)
                                               for name, cell in zip(columns, row)]))
                        if same in seen:
                            continue
                        seen.add(same)
                    found.append(row)
            if key is not None:
                cache[key] = found
            return found

        def feed(rows):
            out = []
            for row in rows:
                found = rows_for(tuple([row[i] for i in at]))
                if not found and call.optional:
                    found = [(None,) * len(columns)]
                out += [(*row, *new) for new in found]
            return out
        return feed

    def _procedure(self, call: ProcedureCall):
        """The feed of `call` (see `_feeder()`), whose rows are found once for each different
        set of argument values."""
        where = None if call.where is None else self.evaluator.condition(call.where)
        args = [self.evaluator.compile(arg) for arg in call.args]
        run = _RUN_PROCEDURE[call.name]
        cache: dict[tuple, list[tuple]] = {}

        def fail(i: int, message: str):
            self.evaluator._fail(call.args[i].pos, message)

        def rows_for(values: list) -> list[tuple]:
            # each value with its type, so that 1 and 1.0 (or true) don't share a result
            key = tuple([(type(value), hashable(value)) for value in values])
            if key not in cache:
                records = run(self.graph, self.view, values, fail)
                cache[key] = [tuple([record[column] for column, _, _ in call.yields])
                              for record in records]
            return cache[key]

        def feed(rows):
            out = []
            for row in rows:
                binding = dict(zip(self._names, row)) if args else {}
                new = rows_for([arg(binding) for arg in args])
                if where is not None:
                    new = [values for values in new
                           if where(dict(zip(self._names, (*row, *values))))]
                if not new and call.optional:
                    new = [(None,) * len(call.yields)]
                out += [(*row, *values) for values in new]
            return out
        return feed

    def _restart(self, inputs: list[tuple]) -> None:
        """Make `inputs` those of the first part, for the next search, and have the later
        parts find theirs again."""
        matcher = self
        while matcher._source is not None:
            matcher.inputs = None
            matcher = matcher._source.matcher
        matcher._given, matcher.inputs = inputs, None

    def _subquery(self, expr: Subquery):
        """A function of a binding that gives the value of the subquery `expr` (see
        `Subquery`), from a matcher of its own that runs once for each different set of values
        it imports. Each query of a `UNION` imports the values it uses."""
        form, names = expr.form, [var.name for var in expr.imports]
        queries = branches(expr.query)
        kinds_of = {name: kind for query in queries for name, kind in query.parts[0].inputs.items()}
        kinds = [kinds_of[name] for name in names]
        matchers, places = [], []
        for query in queries:
            places.append([names.index(name) for name in query.parts[0].inputs])
            if form in ("pattern", "exists") and query.returns is None:
                query = _as_shortest(query)
            matchers.append(Matcher(query, *self._settings, view=self.view))
        if isinstance(expr.query, UnionQuery):
            result: Any = UnionProjection(expr.query, UnionMatcher(matchers))
        else:
            result = matchers[0] if query.returns is None else Projection(query, matchers[0])
        cache: dict[tuple, Any] = {}

        def run(binding):
            values = tuple([binding[name] for name in names])
            key = _input_key(values, kinds)
            if key is not None and key in cache:
                found = cache[key]
                return list(found) if form == "collect" else found
            for matcher, at in zip(matchers, places):
                matcher._restart([tuple([values[i] for i in at])])
            if form == "collect":
                found = result.values()
            elif form == "count":
                found = result.count()[0]
            elif isinstance(result, Matcher):
                found = bool(result.rows(1))
            elif isinstance(result, Projection):
                found = result.count()[0] > 0
            else:
                found = result.exists()
            if key is not None:
                cache[key] = found
            return list(found) if form == "collect" else found
        return run

    def rows(self, limit: Optional[int] = None) -> list[tuple]:
        """The matches, or the first `limit` of them, as tuples."""
        if limit == 0:
            return []
        self._feed()
        if self._program is not None:
            return self.graph._cypher_match(self._program, limit, False, None, self.inputs)
        return list(itertools.islice(self._search(), limit))

    def count(self) -> tuple[int, Optional[tuple]]:
        """The number of matches, and the first one (or `None`)."""
        self._feed()
        if self._program is not None:
            return self.graph._cypher_match(self._program, None, True, None, self.inputs)
        n, first = 0, None
        for row in self._search():
            if first is None:
                first = row
            n += 1
        return n, first

    def table(self, columns: list[tuple], sort: Optional[list[str]] = None,
              limit: Optional[int] = None) -> tuple[int, list[list], Optional[tuple]]:
        """The matches, or the first `limit` of them, as columns: `(count, columns, first)`,
        where `first` is the first match in search order (as from `rows()`), or `None`.

        Each column is `("slot", name)`, the slot's values (a list of edge IDs for a
        variable-length relationship, and a dict `{"nodes": [...], "relationships": [...]}` of
        IDs for a path variable), `("label", name)`, the labels of a node slot (or a path's dict
        with the labels of its nodes), `("prop", name, key)`, a property of a node or
        relationship slot as `GraphView` reads it, or `("input",)`, the place in `inputs` of
        the input each row comes from (0 without inputs). With `sort`, the rows are sorted by
        their inputs and then the IDs of those slots (a variable-length relationship compares
        as its list of edge IDs, a path as its node IDs and then its edge IDs, and `None` sorts
        last), keeping search order for ties; without it, they stay in search order. The Rust
        engine builds the columns without making a tuple per match.
        """
        index = {name: i for i, name in enumerate(self._names)}
        if limit == 0:
            return 0, [[] for _ in columns], None
        self._feed()
        if self._program is not None:
            table = (None if sort is None else [index[name] for name in sort],
                     [c if c[0] == "input" else (c[0], index[c[1]], *c[2:]) for c in columns])
            return self.graph._cypher_match(self._program, limit, False, table, self.inputs)
        found = list(itertools.islice(self._indexed(), limit))
        first = found[0][1] if found else None
        if sort is not None:
            keys = [index[name] for name in sort]
            found.sort(key=lambda pair: (pair[0], tuple((1, 0) if pair[1][i] is None
                                                        else (0, pair[1][i]) for i in keys)))
        rows = [row for _, row in found]
        slots, view = self.plan.slots, self.view
        cells = []
        for column in columns:
            if column[0] == "input":
                cells.append([place for place, _ in found])
                continue
            i, kind = index[column[1]], slots[column[1]]
            values = [row[i] for row in rows]
            if kind == "path":
                label = (lambda n: view.node(n)[0]) if column[0] == "label" else (lambda n: n)
                cells.append([None if v is None else
                              {"nodes": [label(n) for n in v[0]], "relationships": list(v[1])}
                              for v in values])
            elif column[0] == "slot":
                cells.append([v if v is None or kind != "relationships" else list(v)
                              for v in values])
            elif column[0] == "label":
                cells.append([None if v is None else view.node(v)[0] for v in values])
            else:
                read = view.node_prop if kind == "node" else view.edge_prop
                cells.append([None if v is None else read(v, column[2]) for v in values])
        return len(rows), cells, first

    def binding(self, row: tuple) -> dict[str, Any]:
        """A match as a dict of slot → value."""
        return dict(zip(self._names, row))

    def matches(self):
        """The matches as dicts (see `binding()`), lazily with the Python engine."""
        self._feed()
        rows = self._search() if self._program is None else self.rows()
        for row in rows:
            yield self.binding(row)

    def _search(self):
        """The Python search, yielding each match as a tuple."""
        for _, row in self._indexed():
            yield row

    def _indexed(self):
        """The Python search, yielding each match as `(input, row)`: the place of its input in
        `inputs` (0 without inputs), and the match as a tuple."""
        binding: dict[str, Any] = {}
        stages, names = self._stages, self._names
        last = len(stages)

        def run(s):
            if s == last:
                yield tuple([binding[name] for name in names])
                return
            stage = stages[s][0]
            found = False
            for _ in self._extend(stages[s], binding):
                found = True
                yield from run(s + 1)
            if stage.optional and not found:
                for slot in stage.new:
                    binding[slot] = None
                yield from run(s + 1)

        for place, values in enumerate([()] if self.inputs is None else self.inputs):
            binding.clear()
            binding.update(zip(names, values))
            for row in run(0):
                yield place, row

    def _extend(self, compiled, binding: dict[str, Any]):
        """Bind the slots of one stage in every way that matches, yielding after each."""
        stage, entry, checks, edge_checks, seeds = compiled
        self._bind_paths(stage.paths, binding)
        if not all(check(binding) for check in entry):
            return
        slots, distinct = self.plan.slots, self.distinct_nodes
        used_nodes: set[int] = set()
        used_edges: set[int] = set()
        for slot in stage.joined:
            value = binding[slot]
            if value is None:
                return
            if slots[slot] == "node":
                if distinct and value in used_nodes:
                    return
                used_nodes.add(value)
            elif value in used_edges:
                return
            else:
                used_edges.add(value)
        if not distinct:
            used_nodes.clear()
        steps, graph = stage.steps, self.graph
        candidates = [self._candidates(seed) if step.kind == "scan" else None
                      for step, seed in zip(steps, seeds)]
        last = len(steps)
        bind_paths = self._bind_paths

        def search(k):
            if k == last:
                yield
                return
            step, tests = steps[k], checks[k]
            if step.kind == "scan":
                for node in candidates[k]:
                    if distinct and node in used_nodes:
                        continue
                    binding[step.node] = node
                    bind_paths(step.paths, binding)
                    if all(test(binding) for test in tests):
                        used_nodes.add(node)
                        yield from search(k + 1)
                        used_nodes.discard(node)
                return
            if step.kind == "shortest":
                yield from shortest(k, step, tests)
                return
            if step.hops is not None:
                yield from paths(k, step, tests)
                return
            connect = step.kind == "connect"
            target = binding[step.node] if connect else None
            fixed = binding[step.rel] if step.fixed else None
            for edge, other in graph._incident_edges(binding[step.start], step.direction):
                if fixed is not None:
                    if edge != fixed:
                        continue
                elif edge in used_edges:
                    continue
                if connect:
                    if other != target:
                        continue
                elif distinct and other in used_nodes:
                    continue
                else:
                    binding[step.node] = other
                binding[step.rel] = edge
                bind_paths(step.paths, binding)
                if all(test(binding) for test in tests):
                    if fixed is None:
                        used_edges.add(edge)
                    fresh = distinct and not connect
                    if fresh:
                        used_nodes.add(other)
                    yield from search(k + 1)
                    if fixed is None:
                        used_edges.discard(edge)
                    if fresh:
                        used_nodes.discard(other)

        def paths(k, step, tests):
            # a depth-first walk over the paths from `start`, each edge used once per clause
            low, high = step.hops
            connect = step.kind == "connect"
            target = binding[step.node] if connect else None
            edge_tests, probe, edge_slot = edge_checks[k], {}, self.plan.edge_slot
            path: list[int] = []

            def found(node):
                if not connect:
                    binding[step.node] = node
                binding[step.rel] = tuple(reversed(path)) if step.reverse else tuple(path)
                bind_paths(step.paths, binding)
                if all(test(binding) for test in tests):
                    yield from search(k + 1)

            def walk(node, depth):
                if depth >= low:
                    if connect:
                        if node == target:
                            yield from found(node)
                    elif not (distinct and depth == 0):  # the end would be the start
                        yield from found(node)
                if depth == high or (distinct and connect and depth and node == target):
                    return  # (with distinct nodes, a path can end at `target`, not pass it)
                for edge, other in graph._incident_edges(node, step.direction):
                    if edge in used_edges:
                        continue
                    mark = distinct and other not in used_nodes
                    if distinct and not mark and not (connect and other == target):
                        continue
                    probe[edge_slot] = edge
                    if not all(test(probe) for test in edge_tests):
                        continue
                    used_edges.add(edge)
                    path.append(edge)
                    if mark:
                        used_nodes.add(other)
                    yield from walk(other, depth + 1)
                    used_edges.discard(edge)
                    path.pop()
                    if mark:
                        used_nodes.discard(other)

            yield from walk(binding[step.start], 0)

        def shortest(k, step, tests):
            # the paths from `a` to `b` with the fewest edges among those that pass the step's
            # conditions: for each length from the least on, a depth-first walk over the
            # paths of that length, cut short by each node's distance to `b`
            low, high = step.hops
            a, b = binding[step.start], binding[step.node]
            edge_tests, probe, edge_slot = edge_checks[k], {}, self.plan.edge_slot
            one = step.shortest == "one"

            def passes(edge):
                probe[edge_slot] = edge
                return all(test(probe) for test in edge_tests)

            # the distances to `b`, found by a breadth-first search backwards from it, one
            # layer at a time, as far as the walk needs them
            dist, frontier, depth = {b: 0}, [b], 0
            back = _BACK[step.direction]

            def grow():
                nonlocal frontier, depth
                layer = []
                for node in frontier:
                    for edge, other in graph._incident_edges(node, back):
                        if (other in dist or edge in used_edges
                                or (distinct and other in used_nodes and other != a)
                                or not passes(edge)):
                            continue
                        dist[other] = depth + 1
                        layer.append(other)
                frontier, depth = layer, depth + 1

            path: list[int] = []
            state = {"found": False, "cut": False}  # a path passed; a longer one might

            def walk(node, at, length):
                if at == length:
                    state["cut"] = True
                    if node == b:
                        binding[step.rel] = tuple(path)
                        bind_paths(step.paths, binding)
                        if all(test(binding) for test in tests):
                            state["found"] = True
                            yield from search(k + 1)
                    return
                left = length - at - 1  # the edges still to take after this one
                for edge, other in graph._incident_edges(node, step.direction):
                    if edge in used_edges:
                        continue
                    mark = distinct and other not in used_nodes
                    if distinct and not mark and not (left == 0 and other == b):
                        continue  # (`b` itself is used, so a path ends there)
                    d = dist.get(other)
                    if d is None or d > left:
                        if d is not None or frontier:
                            state["cut"] = True
                        continue
                    if not passes(edge):
                        continue
                    used_edges.add(edge)
                    path.append(edge)
                    if mark:
                        used_nodes.add(other)
                    yield from walk(other, at + 1, length)
                    used_edges.discard(edge)
                    path.pop()
                    if mark:
                        used_nodes.discard(other)
                    if one and state["found"]:
                        return

            length = low
            while high is None or length <= high:
                while depth < length and frontier:
                    grow()
                if a not in dist:
                    if not frontier:
                        return  # `b` can't be reached from `a`
                    length += 1
                    continue
                state["found"] = state["cut"] = False
                yield from walk(a, 0, length)
                if state["found"] or not state["cut"]:
                    return
                length += 1

        yield from search(0)

    def _bind_paths(self, paths: list[str], binding: dict[str, Any]) -> None:
        """Bind each of the path variables `paths`, whose slots are all bound."""
        for p in paths:
            binding[p] = self._path_value(p, binding)

    def _path_value(self, p: str, binding: dict[str, Any]) -> Optional[tuple]:
        """The value of path variable `p`: `(node IDs, edge IDs)`, or `None` if a slot of its
        pattern is `None`. Each edge leads from the node before it to its other end."""
        first, parts = self._walks[p]
        node = binding[first]
        if node is None:
            return None
        nodes, edges = [node], []
        for slot, many in parts:
            value = binding[slot]
            if value is None:
                return None
            for edge in value if many else (value,):
                source, target = self.view.edge(edge)[:2]
                node = target if source == node else source
                nodes.append(node)
                edges.append(edge)
        return tuple(nodes), tuple(edges)

    def nodes_of(self, row: tuple) -> list[int]:
        """The nodes of a match: its node slots, then the inner nodes of its variable-length
        paths, skipping `None` slots."""
        nodes = [row[i] for i in self._node_slots if row[i] is not None]
        for rel, left in self._paths:
            edges, node = row[rel], row[left]
            if not edges:
                continue
            for edge in edges[:-1]:
                source, target = self.view.edge(edge)[:2]
                node = target if source == node else source
                nodes.append(node)
        return nodes

    def edges_of(self, row: tuple) -> list[int]:
        """The edges of a match, those of its variable-length paths included, skipping `None`
        slots."""
        edges = []
        for i, path in self._edge_slots:
            value = row[i]
            if value is not None:
                edges.extend(value if path else [value])
        return edges


# =============================================================================
# Results
# =============================================================================

# the kinds of value some expressions always give (or `null`), by function name
_CALL_KINDS = {
    "id": "integer", "size": "integer", "length": "integer", "type": "string",
    "tolower": "string", "toupper": "string", "labels": "strings", "exists": "boolean",
    "nodes": "nodes", "relationships": "relationships", "tofloat": "float",
    "tointeger": "integer", "tostring": "string", "split": "strings", "substring": "string",
    "left": "string", "right": "string", "floor": "float", "ceil": "float", "round": "float",
    "sqrt": "float", "keys": "strings", "startnode": "node", "endnode": "node",
    **{fn: fn for fn in temporal.FUNCTIONS}, "timestamp": "integer",
    "duration.between": "duration", "duration.inmonths": "duration",
    "duration.indays": "duration", "duration.inseconds": "duration",
    "vector.similarity.cosine": "float", "vector.similarity.euclidean": "float",
}
# the kind of an item of a list of each kind, for head() and last()
_ITEM_KINDS = {"nodes": "node", "relationships": "relationship", "strings": "string"}
# and the kind of a list of items of each kind
_LIST_KINDS = {item: kind for kind, item in _ITEM_KINDS.items()}


def _known(kinds: dict[str, str], lists: dict[str, str]) -> dict[str, str]:
    """The kinds of the variables `kinds`, for `_column_kind()`, with the `"value"` columns that
    `lists` names (see `Query.lists`) as lists of nodes or relationships."""
    return {**kinds, **{name: kind for name, kind in lists.items() if kinds.get(name) == "value"}}


def _carried_kinds(part: Query) -> tuple[dict[str, str], dict[str, str]]:
    """The columns of the `RETURN` or `WITH` of `part`, as the next part (or the query around a
    `CALL { }`) has them: their kinds, and those of its lists of nodes or relationships (see
    `Query.inputs` and `Query.lists`)."""
    carried, lists = {}, {}
    known = _known(part.variables, part.lists)
    for item in part.returns.items:
        kind = _column_kind(item.expr, known)
        if isinstance(item.expr, Var):
            carried[item.name] = part.variables[item.expr.name]
        else:
            carried[item.name] = kind if kind in ("node", "relationship") else "value"
        if carried[item.name] == "value" and kind in ("nodes", "relationships"):
            lists[item.name] = kind
    return carried, lists


def _item_kind(source: Expr, kinds: dict[str, str], lists: dict[str, str]) -> str:
    """The kind of a variable that takes each item of the list `source`, in `UNWIND`, a list
    comprehension, a list predicate or `reduce()`, where the query around it has the variables
    `kinds` and the lists `lists`: `"node"` or `"relationship"` when the list can only hold
    those (or `null`), and else `"value"`."""
    kind = _ITEM_KINDS.get(_column_kind(source, _known(kinds, lists)))
    return kind if kind in ("node", "relationship") else "value"


def _column_kind(expr: Expr, variables: dict[str, str]) -> str:
    """What a `RETURN` column holds: a kind of `Query.variables` for a variable, `"property"`
    for `v.key`, `"nodes"` for a list of nodes, `"integer"`, `"float"`, `"string"`,
    `"boolean"` or `"strings"` (a list of strings), or a temporal kind (`"date"`, `"duration"`
    and the rest, as `temporal.kind()` names them), when the expression can only give those (or
    `null`), `"average"` for an `avg()` of values of no known kind (a float, unless they are
    durations), and `"value"` for anything else. (`"relationships"`, the kind of a
    variable-length relationship, is any list of relationships, as from `collect(r)`.)"""
    if isinstance(expr, Var):
        # (an ORDER BY key may name a column of RETURN, of no known kind)
        return variables.get(expr.name, "value")
    if isinstance(expr, Prop) and isinstance(expr.subject, Var):
        return "property"
    if isinstance(expr, (Compare, BoolOp, Not, IsNull, HasLabels)):
        return "boolean"
    if isinstance(expr, Comprehension):
        if expr.form != "list":
            return "boolean"
        if expr.result is None:
            kind = _column_kind(expr.source, variables)
            return kind if kind in _ITEM_KINDS else "value"
        inner = {**variables, expr.variable: expr.kind}
        return _LIST_KINDS.get(_column_kind(expr.result, inner), "value")
    if isinstance(expr, Index):
        return _ITEM_KINDS.get(_column_kind(expr.subject, variables), "value")
    if isinstance(expr, Slice):
        kind = _column_kind(expr.subject, variables)
        return kind if kind in _ITEM_KINDS else "value"
    if isinstance(expr, ListExpr) and expr.items:
        return _LIST_KINDS.get(_merge_kinds([_column_kind(e, variables) for e in expr.items]),
                               "value")
    if isinstance(expr, Literal):
        return next((kind for t, kind in ((bool, "boolean"), (int, "integer"), (float, "float"),
                                          (str, "string")) if isinstance(expr.value, t)),
                    "value")
    if isinstance(expr, Subquery):
        if expr.form != "collect":
            return "integer" if expr.form == "count" else "boolean"
        inner = _merge_kinds([_column_kind(query.returns.items[0].expr, query.variables)
                              for query in branches(expr.query)])
        return {"node": "nodes", "relationship": "relationships",
                "string": "strings"}.get(inner, "value")
    if isinstance(expr, Call):
        name = expr.name.lower()
        if name in ("head", "last") and len(expr.args) == 1:
            return _ITEM_KINDS.get(_column_kind(expr.args[0], variables), "value")
        return _CALL_KINDS.get(name, "value")
    if isinstance(expr, Case):
        results = [then for _, then in expr.whens]
        results += [] if expr.default is None else [expr.default]
        return _merge_kinds([_column_kind(e, variables) for e in results])
    if isinstance(expr, Unary):
        kind = _column_kind(expr.operand, variables)
        return kind if kind in ("integer", "float", "duration") else "value"
    if isinstance(expr, Arith):
        return _arith_kind(expr.op, _column_kind(expr.left, variables),
                           _column_kind(expr.right, variables))
    if isinstance(expr, Aggregate):
        if expr.name in ("count", "stdev", "stdevp", "percentilecont"):
            return "integer" if expr.name == "count" else "float"
        inner = _column_kind(expr.arg, variables)
        if expr.name == "avg":
            # (of durations, a duration; of values that may be either, "average", which is a
            # float column unless the values are durations)
            return "float" if inner in ("integer", "float") else (
                "duration" if inner == "duration" else "average")
        if expr.name == "percentiledisc":
            return inner if inner in ("integer", "float") else "value"
        if expr.name == "collect":
            return {"node": "nodes", "relationship": "relationships",
                    "string": "strings"}.get(inner, "value")
        if expr.name == "sum":
            return inner if inner in ("integer", "duration") else "value"
        return inner if inner in ("node", "relationship", "integer", "string", "boolean") else (
            "value")
    return "value"


def _arith_kind(op: str, left: str, right: str) -> str:
    """The kind of `left op right`, of operands of the kinds `left` and `right` (see
    `_column_kind()`), when the operator can only give one."""
    kinds = {left, right}
    if op == "^":
        return "float"
    if kinds <= {"integer", "float"}:
        return "integer" if kinds == {"integer"} else "float"
    if op == "+" and "string" in kinds and kinds <= {"string", "integer", "float", "boolean",
                                                     *temporal.NAMES}:
        return "string"
    if op in "+-" and kinds == {"duration"}:
        return "duration"
    if right == "duration" and left in temporal.NAMES and op in "+-":
        return left  # a date or time moved by a duration
    if left == "duration" and right in temporal.NAMES and op == "+":
        return right
    numeric = {"integer", "float"}
    if (left == "duration" and right in numeric and op in "*/"
            or right == "duration" and left in numeric and op == "*"):
        return "duration"
    return "value"


def _merge_kinds(kinds: list[str]) -> str:
    """The kind of a column of a `UNION` whose queries give it `kinds` (see `_column_kind()`):
    their kind when they agree, `"float"` for integers and floats, and else `"value"`."""
    if len(set(kinds)) == 1:
        return kinds[0]
    return "float" if set(kinds) == {"integer", "float"} else "value"


def _bound(kind: str, cell: Any) -> Any:
    """A slot's cell from `Matcher.table()` as a binding holds it."""
    if cell is None:
        return None
    if kind == "relationships":
        return tuple(cell)
    if kind == "path":
        return tuple(cell["nodes"]), tuple(cell["relationships"])
    return cell


def _as_value(kind: str, value: Any) -> Any:
    """A value of a slot of `kind` (as a binding holds it) as an expression's value, as a slot of
    kind `"value"` holds it."""
    if value is None:
        return None
    if kind == "node":
        return NodeRef(value)
    if kind == "relationship":
        return RelRef(value)
    if kind == "relationships":
        return [RelRef(edge) for edge in value]
    if kind == "path":
        return PathRef(tuple(value[0]), tuple(value[1]))
    return value


def _cypher_value(kind: str, cell: Any) -> Any:
    """A slot's cell from `Matcher.table()` as an expression's value."""
    if cell is None:
        return None
    if kind == "node":
        return NodeRef(cell)
    if kind == "relationship":
        return RelRef(cell)
    if kind == "relationships":
        return [RelRef(edge) for edge in cell]
    if kind == "path":
        return PathRef(tuple(cell["nodes"]), tuple(cell["relationships"]))
    return cell


def plain(value: Any, label=None, inner: bool = False) -> Any:
    """An expression's value as a cell of a table: nodes and relationships as IDs (or nodes as
    `label(id)`, given `label`), a path as a dict `{"nodes": [...], "relationships": [...]}`,
    and lists and maps item by item. A `Vector` stays one (so that a column of them is an
    `Array` column), but one in a list or map (`inner`) becomes a list of its floats."""
    if isinstance(value, NodeRef):
        return value.id if label is None else label(value.id)
    if isinstance(value, RelRef):
        return value.id
    if isinstance(value, PathRef):
        return {"nodes": [n if label is None else label(n) for n in value.nodes],
                "relationships": list(value.rels)}
    if isinstance(value, (list, tuple)):
        return [plain(v, label, True) for v in value]
    if isinstance(value, dict):
        return {k: plain(v, label, True) for k, v in value.items()}
    if inner and type(value) is Vector:
        return value.tolist()
    return value


def record_value(view: GraphView, value: Any) -> Any:
    """An expression's value as the Neo4j driver's `Record.data()` gives it, which LangChain's
    graph stores return from a query: a node as the dict of its properties (as `properties()`
    gives them), a relationship as a tuple `(start, type, end)` with the properties of its
    ends, a path as a list of the properties of its nodes with the types of its relationships
    between them, a `Vector` as a list of its floats, a `TimeStage` as its label, and lists and
    maps item by item."""
    if isinstance(value, NodeRef):
        return {k: record_value(view, v) for k, v in view.node_properties(value.id).items()}
    if isinstance(value, RelRef):
        source, target, _, _ = view.edge(value.id)
        return (record_value(view, NodeRef(source)), view.edge_type(value.id),
                record_value(view, NodeRef(target)))
    if isinstance(value, PathRef):
        path = [record_value(view, NodeRef(value.nodes[0]))]
        for rel, node in zip(value.rels, value.nodes[1:]):
            path += [view.edge_type(rel), record_value(view, NodeRef(node))]
        return path
    if isinstance(value, (list, tuple)):
        return [record_value(view, v) for v in value]
    if isinstance(value, dict):
        return {k: record_value(view, v) for k, v in value.items()}
    if type(value) is Vector:
        return value.tolist()
    if type(value) is TimeStage:
        return str(value)
    return value


class _Other:
    """A stand-in for an odd attribute value (one of no Cypher type) in `hashable()`, equal to
    another only when they're of the same type and compare equal, as `equals()` has it."""

    __slots__ = ("value",)

    def __init__(self, value: Any):
        self.value = value

    def __hash__(self) -> int:
        try:
            return hash(self.value)
        except TypeError:
            return hash(repr(self.value))

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, _Other) or type(self.value) is not type(other.value):
            return False
        try:
            return bool(self.value == other.value)
        except Exception:  # a value that can't be compared
            return False


def hashable(value: Any) -> Any:
    """A hashable stand-in for a cell, for `RETURN DISTINCT` and grouping. Booleans are kept
    apart from the numbers they would hash as, every NaN is the same (as Cypher's grouping has
    it, though `NaN = NaN` is false), lists and maps compare by their contents, temporal values
    as `equals()` compares them, and values of no Cypher type (such as a `Decimal`) equal no
    number, string or boolean."""
    if isinstance(value, bool):
        return ("bool", value)
    k = temporal.kind(value)
    if k is not None:
        return ("duration", temporal.as_duration(value)) if k == "duration" else (k, value)
    if isinstance(value, numbers.Real) and value != value:
        return ("nan",)
    if isinstance(value, (list, tuple, Vector)):
        return ("list", tuple(hashable(v) for v in value))
    if isinstance(value, dict):
        return ("map", tuple(sorted((k, hashable(v)) for k, v in value.items())))
    if value is None or isinstance(value, (numbers.Real, str)):
        return value
    return _Other(value)


def sort_key(value: Any) -> tuple:
    """A key that sorts values in Cypher's order for `ORDER BY`: maps, nodes, relationships,
    lists, paths, temporal values, stages, strings, booleans, numbers, then `null`. Nodes and
    relationships sort by ID, the stages of ordinal time (`TimeStage`s) in their order, lists item
    by item (a list before the longer lists it starts), paths as the alternating list of their
    nodes and relationships, `false` before `true`, and NaN after every other number. Temporal
    values sort by kind (date-times with time zones, local date-times, dates, times with time
    zones, local times, then durations), and then in time, durations by their length with a month
    of 30.436875 days. Values of other types (odd attribute values) sort after them, by type name
    and then as text."""
    kind = _kind(value)
    if kind == "null":
        return (10,)
    if kind == "number":
        return (9, (1, 0) if value != value else (0, value))
    if kind == "boolean":
        return (8, value)
    if kind == "string":
        return (6, value.stages, value.rank) if type(value) is TimeStage else (7, value)
    if kind == "node":
        return (1, value.id)
    if kind == "relationship":
        return (2, value.id)
    if kind == "list":
        return (3, tuple(sort_key(v) for v in value))
    if kind == "path":
        steps = [(1, value.nodes[0])]
        for rel, node in zip(value.rels, value.nodes[1:]):
            steps += [(2, rel), (1, node)]
        return (4, tuple(steps))
    if kind == "map":
        return (0, tuple(sorted((str(k), sort_key(v)) for k, v in value.items())))
    if kind in temporal.NAMES:
        return (5, _TEMPORAL_RANKS[kind], temporal.sort_value(value))
    return (5, len(_TEMPORAL_RANKS), type(value).__name__, repr(value))


# the order of the temporal kinds in ORDER BY
_TEMPORAL_RANKS = {kind: rank for rank, kind in enumerate(
    ("datetime", "localdatetime", "date", "time", "localtime", "duration"))}


_SIMPLE = frozenset({int, float, str, type(None)})


def _distinct_column(values: list) -> list:
    """Hashable stand-ins for the cells of a column, which compare as `hashable(plain(v))`
    does (numbers but NaN, strings and `null` stand for themselves)."""
    types = set(map(type, values))
    if types <= _SIMPLE and (float not in types or all(v == v for v in values)):
        return values
    return [hashable(plain(v)) for v in values]


def _sort_column(values: list) -> list:
    """Keys that sort the values of a column as `sort_key()` does, but faster for a column of
    numbers or of strings (with or without `null`)."""
    types = set(map(type, values))
    nulls = type(None) in types
    types.discard(type(None))
    if not (types <= {int, float} or types == {str}) or (
            float in types and any(v != v for v in values)):
        return [sort_key(v) for v in values]
    if not nulls:
        return values
    return [(True, 0) if v is None else (False, v) for v in values]


class Projection:
    """The table a query returns, made from the matches of its `Matcher`: the columns of
    `RETURN` (every named variable, without one), then `DISTINCT`, `ORDER BY`, `SKIP` and
    `LIMIT`, in that order.

    - **Columns:** `columns` lists each column's `(name, kind)`, with the kinds of
      `_column_kind()`. Nodes and relationships are IDs (nodes are labels with
      `use_labels=True`, wherever they are in a value), a variable-length relationship is a
      list of edge IDs, and a path is a dict `{"nodes": [...], "relationships": [...]}`.
    - **Evaluation:** variables and their properties are columns of `Matcher.table()` (which
      the Rust engine builds itself), and any other expression is evaluated here, for every
      match with `DISTINCT` (which compares the rows) and else only for the rows returned. An
      `ORDER BY` key is evaluated for every row (every distinct one, with `DISTINCT`). Rows
      are evaluated in their order before `ORDER BY`, a column at a time, so both engines meet
      a value error at the same row.
    - **Aggregation:** when a column uses an aggregating function, the other columns are the
      grouping keys, and the rows that agree on all of them (as `DISTINCT` compares rows) make
      one row of the table, or all the rows make one when there are no keys (even if there are
      no matches). A map projection with an aggregation adds grouping keys of its own (see
      `implicit_keys()`). Every aggregation is computed for every group (see `_fold()`), and
      then the aggregating columns and the `ORDER BY` keys are evaluated once per group,
      reading variables from the group's first row.
    - **Order:** rows are sorted by the IDs of the named variables (see `Matcher.table()`), and
      in a part after `WITH` or with `UNWIND`, by their inputs first (the rows of `UNWIND` in
      the order of their lists), and then by the variables the part adds.
      `DISTINCT` keeps the first of each set of equal rows, at the place of the one that sorts
      first, and a group takes the place of its first row. `ORDER BY` then sorts them by its
      keys (see `sort_key()`), keeping that order for ties, and `SKIP` and `LIMIT` take a
      slice of the result.
    - **WITH:** the projection of a part before `WITH` gives its rows to the next part with
      `carry()`.
    - **Errors:** the expressions are compiled, and the `SKIP` and `LIMIT` counts checked, when
      the projection is made, so those errors don't depend on the matches.
    """

    def __init__(self, query: Query, matcher: Matcher):
        self.matcher = matcher
        starts = query.starts
        self.named = [name for name in query.variables if name not in starts]
        self.piped = query.previous is not None or bool(query.feeds)
        returns = query.returns
        items = ([ReturnItem(Var(name), name) for name in query.variables] if returns is None
                 else returns.items)
        order = [] if returns is None else returns.order
        self.columns = [(item.name, _column_kind(item.expr, query.variables)) for item in items]
        # every different aggregation of the columns and the ORDER BY keys
        self.aggregates: list[Aggregate] = []
        for expr in [*(item.expr for item in items), *(key.expr for key in order)]:
            self.aggregates += [a for a in aggregates_in(expr) if a not in self.aggregates]
        self.grouping = any(aggregates_in(item.expr) for item in items)
        if self.grouping:
            matcher.evaluator.aggregates = self.aggregates
            self._args = [None if a.arg is None else self._spec(a.arg) for a in self.aggregates]
            self._percentiles = [self._percentile(a) for a in self.aggregates]
            self._specs = [self._group_spec(item.expr) if aggregates_in(item.expr)
                           else self._spec(item.expr) for item in items]
            self._order = [(self._group_spec(key.expr), key.descending) for key in order]
            implicit = [key for item in items for key in implicit_keys(item.expr)]
            self._implicit = [self._spec(key) for i, key in enumerate(implicit)
                              if key not in implicit[:i]]
        else:
            self._specs = [self._spec(item.expr) for item in items]
            self._order = [(self._spec(key.expr), key.descending) for key in order]
        self.distinct = returns is not None and returns.distinct
        self.skip = None if returns is None else self._count("SKIP", returns.skip)
        self.limit = None if returns is None else self._count("LIMIT", returns.limit)

    def _spec(self, expr: Expr) -> tuple:
        """How to read `expr`: `("slot", v)` or `("prop", v, key)`, columns of
        `Matcher.table()`, or `("expr", run, names)` for the compiled `run` of a binding of the
        variables `names`."""
        run = self.matcher.evaluator.compile(expr)
        slots = self.matcher.plan.slots
        if isinstance(expr, Var) and slots[expr.name] != "value":
            return ("slot", expr.name)
        if (isinstance(expr, Prop) and isinstance(expr.subject, Var)
                and slots[expr.subject.name] in ("node", "relationship")):
            return ("prop", expr.subject.name, expr.key)
        return ("expr", run, sorted(variables_in(expr)))

    def _group_spec(self, expr: Expr) -> tuple:
        """`("group", run, names)`: an expression evaluated once per group, from a binding of
        the variables `names` it reads outside its aggregations and of the aggregations."""
        return ("group", self.matcher.evaluator.compile(expr), sorted(_outside(expr)))

    def _percentile(self, aggregate: Aggregate) -> Optional[float]:
        """The percentile of `percentileCont()` or `percentileDisc()`, checked."""
        if aggregate.percentile is None:
            return None
        value = self.matcher.evaluator.compile(aggregate.percentile)({})
        if _kind(value) != "number" or not 0 <= value <= 1:
            self.matcher.evaluator._fail(
                aggregate.percentile.pos, f"{_AGGREGATE_WRITTEN[aggregate.name]}() needs a "
                                          f"percentile from 0.0 to 1.0, not {_describe(value)}")
        return float(value)

    def _count(self, what: str, expr: Optional[Expr]) -> Optional[int]:
        if expr is None:
            return None
        value = self.matcher.evaluator.compile(expr)({})
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 0:
            self.matcher.evaluator._fail(expr.pos, f"{what} needs a non-negative integer, not "
                                                   f"{_describe(value)}")
        return int(value)

    def table(self, limit: Optional[int] = None,
              use_labels: bool = False) -> tuple[list[list], Optional[tuple]]:
        """The cells, as one list per column, and the first match in search order (or `None`).
        `limit` stops the search after that many matches (or distinct rows, with `DISTINCT`),
        before `ORDER BY`, `SKIP` and `LIMIT`; with aggregation, the groups are made from the
        matches it found."""
        matcher, specs = self.matcher, self._specs
        if (not self.distinct and not self.grouping and not self._order and self.skip is None
                and self.limit is None and all(spec[0] != "expr" for spec in specs)):
            # the common case, which `Matcher.table()` builds whole
            columns = [("label", spec[1]) if use_labels and kind in ("node", "path") else spec
                       for (_, kind), spec in zip(self.columns, specs)]
            _, cells, first = matcher.table(columns, self.named, limit)
            return cells, first
        _, values, first = (self._groups(limit, True) if self.grouping
                            else self._rows(limit, True))
        return self._cells(values, use_labels), first

    def _cells(self, values: list[list], use_labels: bool) -> list[list]:
        """The cells of the table, from the `values` of `_rows()` or `_groups()`."""
        view = self.matcher.view
        label = (lambda n: view.node(n)[0]) if use_labels else None
        cells = []
        for (_, kind), spec, column in zip(self.columns, self._specs, values):
            if spec[0] in ("expr", "group"):
                cells.append([plain(v, label) for v in column])
            elif use_labels and kind == "node":
                cells.append([None if v is None else label(v) for v in column])
            elif use_labels and kind == "path":
                cells.append([None if v is None else
                              {"nodes": [label(n) for n in v["nodes"]],
                               "relationships": v["relationships"]} for v in column])
            else:
                cells.append(column)
        return cells

    def carry(self, kinds: list[str]) -> list[tuple]:
        """The rows of the table as the inputs of the next part (see `Matcher`): a tuple per
        row, with each value as a binding holds a variable of its column's kind in `kinds`."""
        n, values, _ = self._groups(None, True) if self.grouping else self._rows(None, True)
        if not self._specs:
            # (an UNWIND after a MATCH that names no variables)
            return [()] * n
        slots, columns = self.matcher.plan.slots, []
        for spec, kind, column in zip(self._specs, kinds, values):
            if spec[0] == "slot":
                columns.append([_bound(slots[spec[1]], v) for v in column])
            elif spec[0] != "prop" and kind in ("node", "relationship"):
                columns.append([None if v is None else v.id for v in column])
            else:
                columns.append(column)
        return list(zip(*columns))

    def value_columns(self) -> list[list]:
        """The table's columns, one list each, with the cells as an expression's values, in
        order: nodes, relationships and paths as `NodeRef`s, `RelRef`s and `PathRef`s, where
        `table()` gives IDs (see `record_value()`)."""
        _, values, _ = self._groups(None, True) if self.grouping else self._rows(None, True)
        slots = self.matcher.plan.slots
        return [[_cypher_value(slots[spec[1]], v) for v in column] if spec[0] == "slot"
                else column for spec, column in zip(self._specs, values)]

    def values(self) -> list:
        """The values of the table's first column, as an expression's values, in order (for
        `COLLECT { }`)."""
        return self.value_columns()[0]

    def count(self) -> tuple[int, Optional[tuple]]:
        """The number of rows of the table, and the first match in search order (or `None`).
        Only `DISTINCT` evaluates the columns, and aggregation only the grouping keys."""
        if self.grouping:
            n, _, first = self._groups(None, False)
            return n, first
        if self.distinct:
            n, _, first = self._rows(None, False)
            return n, first
        n, first = self.matcher.count()
        n = max(0, n - (self.skip or 0))
        return (n if self.limit is None else min(n, self.limit)), first

    def _fetch(self, specs: list) -> dict[tuple, int]:
        """The columns of `Matcher.table()` that `specs` read, by position."""
        fetch: dict[tuple, int] = {}
        for spec in specs:
            for column in ([("slot", name) for name in spec[2]] if spec[0] in ("expr", "group")
                           else [spec]):
                fetch.setdefault(column, len(fetch))
        return fetch

    def _reader(self, fetch: dict[tuple, int], cells: list[list]):
        """A function `read(spec, rows, value=False)` that gives the cells of `spec` for `rows`
        of `cells` (the table of `fetch`): table cells as `Matcher.table()` gives them, or with
        `value`, as an expression's values, and the values of an expression."""
        slots = self.matcher.plan.slots

        def read(spec, rows, value=False):
            if spec[0] == "expr":
                run = spec[1]
                parts = [(name, slots[name], cells[fetch[("slot", name)]]) for name in spec[2]]
                return [run({name: _bound(kind, column[r]) for name, kind, column in parts})
                        for r in rows]
            column = cells[fetch[spec]]
            if value and spec[0] == "slot":
                kind = slots[spec[1]]
                return [_cypher_value(kind, column[r]) for r in rows]
            return [column[r] for r in rows]
        return read

    def _sorted(self, keys: list[list]) -> list[int]:
        """The places of the rows, sorted by the `ORDER BY` keys (one list of values per key),
        keeping their order for ties."""
        places = list(range(len(keys[0]) if keys else 0))
        for key, (_, descending) in reversed(list(zip(keys, self._order))):
            column = _sort_column(key)
            places.sort(key=column.__getitem__, reverse=descending)
        return places

    def _rows(self, limit: Optional[int], ordered: bool) -> tuple[int, list[list], Any]:
        """The rows of the table: `(count, values, first)`, with `values` one list per column
        of the cells of table columns (as `Matcher.table()` gives them) and the values of
        expressions. Without `ordered`, `ORDER BY` is left out."""
        matcher, named, slots = self.matcher, self.named, self.matcher.plan.slots
        fetch = self._fetch([*self._specs, *(spec for spec, _ in self._order)])
        if self.distinct:
            for name in named:
                fetch.setdefault(("slot", name), len(fetch))
            if self.piped:
                fetch.setdefault(("input",), len(fetch))
        if limit == 0:
            n, cells, first = 0, [[] for _ in fetch], None
        elif self.distinct and limit is not None:
            # the limit counts distinct rows in search order, so the search can't stop at it
            n, cells, first = matcher.table(list(fetch))
        else:
            n, cells, first = matcher.table(list(fetch), named, limit)
        read = self._reader(fetch, cells)

        rows = range(n)
        values = None
        if self.distinct:
            values = [read(spec, rows) for spec in self._specs]
            row_keys = list(zip(*[_distinct_column(column) for column in values])) or [()] * n
            if limit is None:
                # in ID order, so the first of each set of equal rows is the one that sorts first
                seen: set = set()
                rows = [r for r, key in enumerate(row_keys)
                        if not (key in seen or seen.add(key))]
            else:
                ids = [(slots[name], cells[fetch[("slot", name)]]) for name in named]
                places = cells[fetch[("input",)]] if self.piped else None
                kept, keys, index = [], [], {}
                for r in rows:
                    row = row_keys[r]
                    # after WITH, by the place of the input row first; nulls sort last, and
                    # paths as their node IDs and then their edge IDs
                    key = (0 if places is None else places[r],) + tuple(
                        (1, 0) if column[r] is None else
                        (0, (tuple(column[r]["nodes"]), tuple(column[r]["relationships"])))
                        if kind == "path" else (0, column[r]) for kind, column in ids)
                    # a repeated row keeps the place of its first match in ID order
                    i = index.setdefault(row, len(kept))
                    if i < len(kept):
                        keys[i] = min(keys[i], key)
                        continue
                    kept.append(r)
                    keys.append(key)
                    if len(kept) >= limit:
                        break
                rows = [kept[i] for i in sorted(range(len(kept)), key=keys.__getitem__)]
        if ordered and self._order:
            # node and relationship IDs sort as the nodes and relationships do
            places = self._sorted([read(spec, rows, spec[0] != "slot" or
                                        slots[spec[1]] not in ("node", "relationship"))
                                   for spec, _ in self._order])
            rows = [rows[i] for i in places]
        start = self.skip or 0
        rows = rows[start:None if self.limit is None else start + self.limit]
        if values is None:
            values = [read(spec, rows) for spec in self._specs]
        else:
            values = [[column[r] for r in rows] for column in values]
        return len(rows), values, first

    def _groups(self, limit: Optional[int], evaluate: bool) -> tuple[int, Optional[list], Any]:
        """The rows of an aggregating table, as `_rows()` gives them, one per group. Without
        `evaluate`, only the grouping keys are evaluated, `ORDER BY` is left out, and `values`
        is `None`."""
        matcher, named, slots = self.matcher, self.named, self.matcher.plan.slots
        keys = [(i, spec) for i, spec in enumerate(self._specs) if spec[0] != "group"]
        keys += [(("implicit", k), spec) for k, spec in enumerate(self._implicit)]
        groups = [spec for spec in [*self._specs, *(spec for spec, _ in self._order)]
                  if spec[0] == "group"]
        fetch = self._fetch([spec for _, spec in keys] + (
            [spec for spec in self._args if spec is not None] + groups if evaluate else []))
        if limit == 0:
            n, cells, first = 0, [[] for _ in fetch], None
        elif not fetch and limit is None:
            (n, first), cells = matcher.count(), []
        else:
            n, cells, first = matcher.table(list(fetch), named, limit)
        read = self._reader(fetch, cells)

        # the rows of each group, in the order of their first rows
        key_values = {i: read(spec, range(n)) for i, spec in keys}
        if keys:
            members: dict = {}
            row_keys = zip(*[_distinct_column(column) for column in key_values.values()])
            for r, key in enumerate(row_keys):
                members.setdefault(key, []).append(r)
            rows = list(members.values())
        else:
            rows = [range(n)]
        if not evaluate:
            n = max(0, len(rows) - (self.skip or 0))
            return (n if self.limit is None else min(n, self.limit)), None, first

        folded = []
        for aggregate, spec, p in zip(self.aggregates, self._args, self._percentiles):
            # count() only tells values apart, so it can count the cells of the table (IDs for
            # nodes and relationships), where the other aggregations need the values
            args = None if spec is None else read(spec, range(n), aggregate.name != "count")
            folded.append([self._fold(aggregate, group if args is None else
                                      [args[r] for r in group], p) for group in rows])
        names = sorted({name for spec in groups for name in spec[2]})
        bindings = []
        for g, group in enumerate(rows):
            binding = {name: _bound(slots[name], cells[fetch[("slot", name)]][group[0]])
                       for name in names}
            binding.update({("aggregate", k): column[g] for k, column in enumerate(folded)})
            bindings.append(binding)

        places = list(range(len(rows)))
        if self._order:
            places = self._sorted([[spec[1](b) for b in bindings] for spec, _ in self._order])
        start = self.skip or 0
        places = places[start:None if self.limit is None else start + self.limit]
        values = []
        for i, spec in enumerate(self._specs):
            if spec[0] == "group":
                values.append([spec[1](bindings[g]) for g in places])
            else:
                values.append([key_values[i][rows[g][0]] for g in places])
        return len(places), values, first

    def _fold(self, aggregate: Aggregate, values: Any,
              percentile: Optional[float] = None) -> Any:
        """The value of `aggregate` over a group: `values` holds the group's rows for `count(*)`
        and the values of the argument for any other (its cells of `Matcher.table()` for
        `count()`), and `percentile` the percentile of `percentileCont()` and
        `percentileDisc()`.

        `null`s are skipped, and `DISTINCT` keeps the first of each set of equal values (as
        `RETURN DISTINCT` compares them). `count()` counts the values, `collect()` lists them
        in row order, `sum()` adds numbers (giving 0 for none, and an integer for integers),
        `avg()` is their mean as a float, both take durations instead (adding and dividing them
        as `+` and `/` do), and `min()` and `max()` take the first of the smallest or largest
        values in `ORDER BY`'s order (see `sort_key()`). `stDev()` and
        `stDevP()` are the standard deviation of a sample (dividing by n - 1) and of a whole
        population (dividing by n), as floats, and 0.0 for fewer than two values or one.
        `percentileCont()` interpolates between the two values nearest the percentile, as a
        float, and `percentileDisc()` takes the value at the nearest rank, as it is (both as
        Neo4j computes them). Without values, `avg()`, `min()`, `max()` and the percentiles are
        `null`."""
        name = aggregate.name
        if aggregate.arg is None:
            return len(values)
        values = [v for v in values if v is not None]
        if aggregate.distinct:
            seen: set = set()
            values = [v for v, key in zip(values, _distinct_column(values))
                      if not (key in seen or seen.add(key))]
        if name == "count":
            return len(values)
        if name == "collect":
            return values
        if name in ("min", "max"):
            if not values:
                return None
            keys = [sort_key(v) for v in values]
            best = (min if name == "min" else max)(range(len(values)), key=keys.__getitem__)
            return values[best]
        written = _AGGREGATE_WRITTEN[name]
        what = "numbers or durations" if name in ("sum", "avg") else "numbers"
        if name in ("sum", "avg") and any(_kind(v) == "duration" for v in values):
            for value in values:
                if _kind(value) == "number":
                    self.matcher.evaluator._fail(
                        aggregate.pos, f"{written}() takes numbers or durations, not a mix of "
                                       f"them, as {_describe(value)} beside a duration")
                if _kind(value) != "duration":
                    self.matcher.evaluator._fail(
                        aggregate.pos, f"{written}() needs {what}, not {_describe(value)}")
            total = functools.reduce(temporal.add_durations, map(temporal.as_duration, values))
            return total if name == "sum" else temporal.divide(total, len(values))
        for value in values:
            if _kind(value) != "number":
                self.matcher.evaluator._fail(
                    aggregate.pos, f"{written}() needs {what}, not {_describe(value)}")
        # as Python numbers, so that numpy integers neither wrap around nor overflow
        values = [int(v) if isinstance(v, numbers.Integral) else float(v) for v in values]
        if name == "sum":
            return sum(values)
        if name == "avg":
            return sum(values) / len(values) if values else None
        if name in ("stdev", "stdevp"):
            if len(values) < 2:
                return 0.0
            mean = math.fsum(values) / len(values)
            spread = math.fsum((v - mean) ** 2 for v in values)
            return math.sqrt(spread / (len(values) - (name == "stdev")))
        if not values:
            return None
        values.sort(key=sort_key)
        if name == "percentiledisc":
            if percentile == 1.0 or len(values) == 1:
                return values[-1]
            at = percentile * len(values)
            return values[max(math.ceil(at) - 1, 0)]
        at = percentile * (len(values) - 1)
        below, above = math.floor(at), math.ceil(at)
        if below == above:
            return float(values[below])
        return values[below] * (above - at) + values[above] * (at - below)


class UnionMatcher:
    """The matchers of the queries of a `UNION` (see `Matcher`), one each, which share the
    graph's `view`. A match is `(i, row)`, a row of the matcher of the `i`th query."""

    def __init__(self, matchers: list[Matcher]):
        self.matchers = matchers
        self.view = matchers[0].view

    def rows(self, limit: Optional[int] = None) -> list[tuple]:
        """The matches of each query in turn, or the first `limit` of them."""
        found: list[tuple] = []
        for i, matcher in enumerate(self.matchers):
            if limit is not None and len(found) >= limit:
                break
            left = None if limit is None else limit - len(found)
            found += [(i, row) for row in matcher.rows(left)]
        return found

    def nodes_of(self, match: tuple) -> list[int]:
        i, row = match
        return self.matchers[i].nodes_of(row)

    def edges_of(self, match: tuple) -> list[int]:
        i, row = match
        return self.matchers[i].edges_of(row)


def make_matcher(query: Union[Query, UnionQuery], text: str, graph: Any,
                 params: Optional[dict] = None, label_key: Optional[str] = "name",
                 distinct_nodes: bool = False, engine: str = "rust") -> Any:
    """The matcher of a parsed query: a `Matcher`, or for a `UNION`, a `UnionMatcher`."""
    settings = (text, graph, params, label_key, distinct_nodes, engine)
    if not isinstance(query, UnionQuery):
        return Matcher(query, *settings)
    first = Matcher(query.queries[0], *settings)
    return UnionMatcher([first] + [Matcher(q, *settings, view=first.view)
                                   for q in query.queries[1:]])


def make_projection(query: Union[Query, UnionQuery], matcher: Any) -> Any:
    """The table of a parsed query, from the matcher of `make_matcher()`: a `Projection`, or
    for a `UNION`, a `UnionProjection`."""
    if isinstance(query, UnionQuery):
        return UnionProjection(query, matcher)
    return Projection(query, matcher)


class UnionProjection:
    """The table of a `UNION`: the tables of its queries (see `Projection`), one after the
    other, with the columns in the order of the first query's.

    - **Rows:** `UNION ALL` keeps every row, and `UNION` the first of each set of equal rows.
      They compare as `DISTINCT` compares them, but where the queries give a column different
      kinds (see `_merge_kinds()`), or it can hold any value, a node or relationship doesn't
      equal its ID. The `ORDER BY`, `SKIP` and `LIMIT` of each query sort and cut its own
      rows.
    - **Columns:** `columns` lists each column's `(name, kind)`, with the kinds merged by
      `_merge_kinds()`.
    - **Matches:** the first match is `(i, row)`, as `UnionMatcher` gives them.
    """

    def __init__(self, union: UnionQuery, matcher: UnionMatcher):
        self.matcher = matcher
        self.all = union.all
        self.queries = union.queries
        self.projections = [Projection(query, m) for query, m in zip(union.queries,
                                                                     matcher.matchers)]
        names = union.columns
        # where each column is in the table of each query, and the kind each gives it
        self._places = [[[name for name, _ in p.columns].index(name) for name in names]
                        for p in self.projections]
        self._kinds = [[p.columns[places[c]][1] for p, places in zip(self.projections,
                                                                     self._places)]
                       for c in range(len(names))]
        self.columns = [(name, _merge_kinds(kinds)) for name, kinds in zip(names, self._kinds)]

    def _agree(self, c: int) -> bool:
        """Whether the queries give column `c` the same kind, other than `"value"`."""
        kinds = self._kinds[c]
        return len(set(kinds)) == 1 and kinds[0] != "value"

    @staticmethod
    def _values(projection: Projection) -> tuple[int, list[list], Any]:
        return (projection._groups(None, True) if projection.grouping
                else projection._rows(None, True))

    def _keys(self, i: int, n: int, values: list[list]) -> list[tuple]:
        """Hashable stand-ins for the `n` rows of the `values` of the `i`th query's table, in
        the order of the columns of the union."""
        projection = self.projections[i]
        slots = projection.matcher.plan.slots
        columns = []
        for c, place in enumerate(self._places[i]):
            column, spec = values[place], projection._specs[place]
            if self._agree(c):
                columns.append(_distinct_column(column))
                continue
            if spec[0] == "slot":
                column = [_cypher_value(slots[spec[1]], v) for v in column]
            columns.append([hashable(v) for v in column])
        return list(zip(*columns)) or [()] * n

    def table(self, limit: Optional[int] = None,
              use_labels: bool = False) -> tuple[list[list], Optional[tuple]]:
        """The cells, as one list per column, and the first match (or `None`), as
        `Projection.table()` gives them. `limit` stops at that many rows of the union."""
        cells: list[list] = [[] for _ in self.columns]
        first, n, seen = None, 0, set()
        for i, (projection, places) in enumerate(zip(self.projections, self._places)):
            if limit is not None and n >= limit:
                break
            left = None if limit is None else limit - n
            if self.all:
                part, row = projection.table(left, use_labels)
                rows: Any = range(len(part[0]) if part else 0)
            else:
                k, values, row = self._values(projection)
                part = projection._cells(values, use_labels)
                rows = [r for r, key in enumerate(self._keys(i, k, values))
                        if not (key in seen or seen.add(key))]
            rows = rows[:left]
            if first is None and row is not None:
                first = (i, row)
            for c, place in enumerate(places):
                column = part[place]
                cells[c].extend(column[:len(rows)] if self.all else [column[r] for r in rows])
            n += len(rows)
        return cells, first

    def count(self) -> tuple[int, Optional[tuple]]:
        """The number of rows of the table, and the first match (or `None`)."""
        first, n, seen = None, 0, set()
        for i, projection in enumerate(self.projections):
            if self.all:
                k, row = projection.count()
                n += k
            else:
                k, values, row = self._values(projection)
                seen.update(self._keys(i, k, values))
            if first is None and row is not None:
                first = (i, row)
        return (n if self.all else len(seen)), first

    def value_columns(self) -> list[list]:
        """The table's columns as an expression's values, as `Projection.value_columns()` gives
        them, with the rows of a `UNION` compared as `table()` compares them."""
        columns: list[list] = [[] for _ in self.columns]
        seen: set = set()
        agree = [self._agree(c) for c in range(len(self.columns))]
        for projection, places in zip(self.projections, self._places):
            own = projection.value_columns()
            for row in zip(*(own[place] for place in places)):
                if not self.all:
                    key = tuple(hashable(plain(v)) if a else hashable(v)
                                for v, a in zip(row, agree))
                    if key in seen:
                        continue
                    seen.add(key)
                for column, value in zip(columns, row):
                    column.append(value)
        return columns

    def values(self) -> list:
        """The values of the table's one column, as an expression's values, in order (for
        `COLLECT { }`)."""
        return self.value_columns()[0]

    def exists(self) -> bool:
        """Whether the table has a row, from the first match of a query without `RETURN`."""
        for query, matcher, projection in zip(self.queries, self.matcher.matchers,
                                              self.projections):
            if matcher.rows(1) if query.returns is None else projection.count()[0] > 0:
                return True
        return False


# =============================================================================
# The schema check
# =============================================================================


def _schema_uses(query: Union[Query, UnionQuery]) -> tuple[dict, dict, dict, dict]:
    """The node labels, relationship types, node properties and relationship properties that
    `query` names, each at the position where it first appears.

    A property is keyed by `(labels, key)`, where `labels` are the labels (or types) its
    variable must have one of, sorted, or `None` when the variable can be any node (or
    relationship). That is every label a pattern gives the variable, as a superset of the
    labels a match can have: a node in `(m:Movie)` and `(m:Film)` is both, and one in
    `(m:Movie|Film)` either. A label that an `OPTIONAL MATCH` gives a variable bound before it
    doesn't count, since the row stays when the node doesn't have it, and a label test in
    `WHERE` doesn't count either. A variable that `WITH` carries keeps its labels, and a column
    computed from others (`max(m)`) can be any node. The patterns and subqueries in expressions
    count too, as do the queries in `CALL { }`, and a variable that one imports keeps its labels
    inside it.
    """
    labels: dict[str, int] = {}
    types: dict[str, int] = {}
    node_keys: dict[tuple[Optional[tuple[str, ...]], str], int] = {}
    rel_keys: dict[tuple[Optional[tuple[str, ...]], str], int] = {}

    def note(table: dict, name: Any, pos: int) -> None:
        if name not in table or pos < table[name]:
            table[name] = pos

    def group(names) -> Optional[tuple[str, ...]]:
        return tuple(sorted(names)) if names else None

    def visit(expr: Optional[Expr], kinds: dict[str, str], context: dict) -> None:
        if expr is None:
            return
        if isinstance(expr, Subquery):
            # its imports keep the labels they have where it's used
            uses(expr.query, {var.name: context[var.name] for var in expr.imports
                              if var.name in context})
            return
        if isinstance(expr, (Prop, HasLabels)) and isinstance(expr.subject, Var):
            kind = kinds.get(expr.subject.name)
            if isinstance(expr, Prop) and kind in ("node", "relationship"):
                keys = node_keys if kind == "node" else rel_keys
                note(keys, (group(context.get(expr.subject.name)), expr.key), expr.key_pos)
            elif kind in ("node", "relationship"):
                names = label_names(expr.labels, expr.test)
                for name, pos in zip(names, expr.label_pos):
                    note(labels if kind == "node" else types, name, pos)
        for sub, hidden in _scoped(expr):
            if not hidden:
                visit(sub, kinds, context)
                continue
            # the variable of a list comprehension (of no known labels), or an accumulator
            inner = {**kinds, **{name: "value" for name in hidden}, expr.variable: expr.kind}
            visit(sub, inner, {k: v for k, v in context.items() if k not in hidden})

    def uses(query: Union[Query, UnionQuery], carried: dict[str, frozenset]) -> None:
        # the parts of `query` (of each query of a UNION), whose first part has inputs with the
        # labels in `carried` (when it's a subquery)
        if isinstance(query, UnionQuery):
            for branch in query.queries:
                uses(branch, carried)
            return
        for i, part in enumerate(query.parts):
            inherited = {name: carried[name] for name in part.inputs if name in carried}
            context = dict(inherited)
            bound = set(part.starts)
            for clause in part.clauses:
                mentions: dict[str, set[str]] = {}
                named = set()
                for pattern in clause.patterns:
                    for node in pattern.nodes:
                        names = label_names(node.labels, node.test)
                        for name, pos in zip(names, node.label_pos):
                            note(labels, name, pos)
                        if node.variable is not None:
                            named.add(node.variable)
                            # (a label expression other than groups can be any node)
                            mentions.setdefault(node.variable, set()).update(
                                names if node.test is None else ())
                    for rel in pattern.rels:
                        for name, pos in zip(label_names(rel.types, rel.test), rel.type_pos):
                            note(types, name, pos)
                        if rel.variable is not None:
                            named.add(rel.variable)
                            mentions.setdefault(rel.variable, set()).update(rel.types)
                for name, names in mentions.items():
                    if names and not (clause.optional and name in bound):
                        context[name] = frozenset(names | context.get(name, frozenset()))
                bound |= named
            for pattern in part.patterns:
                for node in pattern.nodes:
                    own = [name for alternatives in node.labels for name in alternatives]
                    labelled = own if node.variable is None else context.get(node.variable)
                    for key, pos in node.prop_pos.items():
                        note(node_keys, (group(labelled), key), pos)
                for rel in pattern.rels:
                    typed = rel.types if rel.variable is None else context.get(rel.variable)
                    for key, pos in rel.prop_pos.items():
                        note(rel_keys, (group(typed), key), pos)
                for element in [*pattern.nodes, *pattern.rels]:
                    for value in element.props.values():
                        visit(value, part.variables, context)
            if i > 0:
                # the WHERE of the WITH before this part, which sees the columns it carries
                visit(part.previous.returns.where, part.inputs, inherited)
            for feed in part.feeds:
                if isinstance(feed, CallSubquery):
                    # its imports keep their labels inside it, as a subquery's do
                    uses(feed.query, {name: context[name] for name in feed.imports
                                      if name in context})
                elif isinstance(feed, ProcedureCall):
                    for expr in [*feed.args, feed.where]:
                        visit(expr, part.variables, context)
                else:
                    visit(feed.expr, part.variables, context)
            for clause in part.clauses:
                visit(clause.where, part.variables, context)
            if part.returns is not None:
                for item in part.returns.items:
                    visit(item.expr, part.variables, context)
                for item in part.returns.order:
                    visit(item.expr, part.variables, context)
                carried = {item.name: context[item.expr.name] for item in part.returns.items
                           if isinstance(item.expr, Var) and item.expr.name in context}

    uses(query, {})
    return labels, types, node_keys, rel_keys


def _fold(name: str) -> str:
    """`name` without case, spaces, underscores or hyphens, to compare spellings."""
    return re.sub(r"[\s_-]", "", name).casefold()


def _close_names(name: str, known) -> list[str]:
    """The names in `known` that `name` may be a misspelling of: those that differ from it
    only in case or separators, or else up to three close ones, closest first."""
    known = sorted(known)
    same = [other for other in known if _fold(other) == _fold(name)]
    if same:
        return same[:3]
    by_fold: dict[str, str] = {}
    for other in known:
        by_fold.setdefault(_fold(other), other)
    close = difflib.get_close_matches(_fold(name), list(by_fold), n=3, cutoff=0.6)
    return [by_fold[folded] for folded in close]


def _listing(names, word: str = "and") -> str:
    """The names in backticks, as in "`a`, `b` and `c`"."""
    quoted = [f"`{name}`" for name in names]
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + f" {word} " + quoted[-1]


def _schema_messages(nodes: bool, names: dict[str, int], keys: dict, vocabulary: list
                     ) -> list[tuple[int, str]]:
    """The problems with the labels (or types) and properties a query names, from the
    vocabulary of the graph's nodes (or edges) that `_cypher_schema_names()` gives."""
    vocab = {label: set(keys_of) for label, keys_of in vocabulary}
    known = sorted(label for label in vocab if label is not None)
    if nodes:
        element, plural, word = "node", "nodes", "node label"
        unlabelled = ("no node has a label (EdgeCase reads a node's labels from its `type` "
                      "attribute)")
    else:
        element, plural, word = "relationship", "relationships", "relationship type"
        unlabelled = ("no edge has a type (EdgeCase reads a relationship's type from the edge's "
                      "`rel` attribute)")
    empty = f"the graph has no {'nodes' if nodes else 'edges'}"
    out = []
    for name, pos in names.items():
        if name in vocab:
            continue
        message = f"the graph has no {word} `{name}`"
        close = _close_names(name, known)
        if close:
            message += f"; did you mean {_listing(close, 'or')}?"
        elif not vocab:
            message += f"; {empty}"
        elif not known:
            message += f"; {unlabelled}"
        elif len(known) == 1:
            message += f"; its only {word} is `{known[0]}`"
        elif len(known) <= 10:
            message += f"; its {word}s are {_listing(known)}"
        else:
            message += f"; get_schema() lists its {len(known)} {word}s"
        out.append((pos, message))
    for (labels, key), pos in keys.items():
        if labels is None:
            have = set().union(*vocab.values())
            message = f"no {element} has the property `{key}`"
            whose = plural
        else:
            # a label the graph doesn't have is a problem of its own
            labels = [label for label in labels if label in vocab]
            if not labels:
                continue
            have = set().union(*(vocab[label] for label in labels))
            message = f"no {_listing(labels, 'or')} {element} has the property `{key}`"
            whose = f"{_listing(labels)} {plural}"
            elsewhere = [label for label in known if label not in labels and key in vocab[label]]
            if len(elsewhere) > 3:
                message += f", though the {plural} of {len(elsewhere)} other {word}s do"
            elif elsewhere:
                message += f", though {_listing(elsewhere)} {plural} do"
        if key in have:
            continue
        close = _close_names(key, have)
        if close:
            message += f"; did you mean {_listing(close, 'or')}?"
        elif not vocab:
            message += f"; {empty}"
        elif not have:
            message += f"; {whose} have no properties"
        elif len(have) <= 10:
            message += f"; {whose} have {_listing(sorted(have))}"
        else:
            message += f"; get_schema() lists the {len(have)} properties of {whose}"
        out.append((pos, message))
    return out


def schema_problems(query: Union[Query, UnionQuery], graph: Any,
                    label_key: Optional[str]) -> list[tuple[int, str]]:
    """The node labels, relationship types and properties that `query` names and no node or
    edge of `graph` (a Rust graph) has, each as its position in the text and a message, in the
    order they appear.

    A property counts when some node with one of the labels its variable may have (see
    `_schema_uses()`) has it with a value other than `None`, as get_schema() counts them, and
    `label_key` and `weight` count as the query reads them. A first scan of the graph only
    looks for the names the query uses, and stops once it has found them all; only when
    something is missing does a second one read everything the graph has, for the messages.
    """
    labels, types, node_keys, rel_keys = _schema_uses(query)
    problems = []
    for nodes, names, keys in ((True, labels, node_keys), (False, types, rel_keys)):
        if not names and not keys:
            continue
        groups: dict[Optional[tuple[str, ...]], list[str]] = {}
        for group, key in keys:
            groups.setdefault(group, []).append(key)
        found_names, found_keys = graph._cypher_schema_found(
            nodes, label_key, list(names),
            [(None if group is None else list(group), wanted) for group, wanted in groups.items()],
        )
        if all(found_names) and all(map(all, found_keys)):
            continue
        vocabulary = graph._cypher_schema_names(nodes, label_key)
        problems += _schema_messages(nodes, names, keys, vocabulary)
    return sorted(problems)
