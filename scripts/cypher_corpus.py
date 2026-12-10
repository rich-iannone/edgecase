"""
Measure how much of a public corpus of text-to-Cypher queries EdgeCase's Cypher can read, and
which missing features stop the rest.

The corpus is Neo4j's text2cypher-2025v1 (https://huggingface.co/datasets/neo4j/text2cypher-2025v1):
about 40,000 questions, each with a Cypher query, gathered from many sources. Some were written
by people, some by language models, and some by rules. The sources have different terms, so the
corpus stays on this machine. `scripts/cypher_corpus/` holds the download and the result for each
query. Git ignores it all except `report.md`, which has only aggregate counts.

Run it from the repository root, with EdgeCase's environment:

    python scripts/cypher_corpus.py download
    python scripts/cypher_corpus.py measure
    python scripts/cypher_corpus.py report

- `download` fetches the two Parquet files (train and test) at a fixed revision of the dataset.
- `measure` runs each distinct query through `Graph.match()` on an empty graph, which parses the
  query and plans it. Planning is where an unknown function or a parameter is found. It also
  finds every feature the query uses that EdgeCase's Cypher doesn't have, with a scanner of its
  own that reads more of Cypher than EdgeCase does. It writes `results.jsonl`, a line per query.
- `report` writes `report.md`. It says how many queries run, and lists the missing features in
  the order that lets the most queries run: each feature in turn is the one that unblocks the
  most more queries, given the ones before it. It also checks the scanner against the parser:
  - a query that fails with no feature found is "unclassified";
  - a query that runs with a feature found is a "false positive";
  - a query whose error comes before the first feature found (or before the end of the item,
    in `RETURN`, `WITH` or a call, that the feature is in) is "error before the features".

The scanner sorts the features it finds into three kinds:

- the features EdgeCase's Cypher could add, which the order ranks;
- the features it leaves out on purpose: writing (decision C of `GRAPHRAG_PLAN.md`), `LOAD CSV`,
  the APOC and GDS plugins, and administration commands;
- what isn't Cypher at all, such as `!=` and string escapes that Neo4j rejects.

The corpus writes some line breaks as the two characters `\\n`. Before a query is read, each one
becomes a real line break.
"""

import argparse
import collections
import hashlib
import json
import re
import sys
import urllib.request
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent / "cypher_corpus"
REVISION = "d88b8a7d477c8c1809218f6c566bd31f1ad1e504"
URL = "https://huggingface.co/datasets/neo4j/text2cypher-2025v1/resolve/{revision}/data/{split}.parquet"
SPLITS = ("train", "test")
RESULTS = HERE / "results.jsonl"
REPORT = HERE / "report.md"

# =============================================================================
# Tokens
# =============================================================================

_TOKEN = re.compile(
    r"""
      (?P<space>\s+|//[^\n]*|/\*.*?\*/)
    | (?P<string>'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")
    | (?P<quoted>`(?:[^`]|``)*`)
    | (?P<number>0[xX][0-9a-fA-F]+|(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)
    | (?P<param>\$(?:[^\W\d]\w*|\d+|`(?:[^`]|``)*`))
    | (?P<name>[^\W\d]\w*)
    | (?P<punct>\|\||<>|<=|>=|=~|!=|==|\+=|\.\.|::|[()\[\]{}:,;<>\-.=|*+/%^!&$])
    """,
    re.VERBOSE | re.DOTALL,
)

# the escapes Neo4j's strings allow, after the backslash (\u and \U take hex digits)
_ESCAPES = set("tbnrf'\"\\uU")


def tokens(text: str) -> list[tuple[str, str, int]]:
    """The tokens of `text`, as (kind, text, position), leaving out spaces and comments. A
    character that starts no token (an unclosed quote, a stray backslash) is an `"other"`
    token of its own."""
    out, pos = [], 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if m is None:
            out.append(("other", text[pos], pos))
            pos += 1
            continue
        if m.lastgroup != "space":
            out.append((m.lastgroup, m.group(), pos))
        pos = m.end()
    return out


# =============================================================================
# Features
# =============================================================================

# key -> what the report calls it; functions are "fn:" and procedures "proc:" with their names
FEATURES = {
    "case_when_list": "several values in a `WHEN` of a simple `CASE` (`WHEN 1, 2 THEN`)",
    "case_when_comparison": "comparisons in a `WHEN` of a simple `CASE` (`WHEN > 1 THEN`)",
    "unwind": "`UNWIND`",
    "list_comprehension": "list comprehensions (`[x IN list WHERE ... | ...]`)",
    "pattern_comprehension": "pattern comprehensions (`[(a)-->(b) | b.name]`)",
    "call_subquery": "`CALL { }` subqueries",
    "map_projection": "map projections (`n {.name, .born}`)",
    "list_index": "list and map subscripts (`list[0]`, `n['key']`)",
    "list_slice": "list slices (`list[1..3]`)",
    "concat_bars": "`||` concatenation",
    "type_predicate": "type predicates (`IS :: INTEGER`)",
    "label_expression": "label expressions with `&`, `!`, `%` or parentheses",
    "both_arrows": "relationships with both arrowheads (`<-[r]->`, the same as `-[r]-`)",
    "pattern_where": "`WHERE` inside a node or relationship pattern",
    "property_expression": "pattern properties that aren't literals or parameters "
    "(`(n {born: x})`)",
    "path_pattern": "parenthesized and quantified path patterns (`((a)-->(b)){1,3}`)",
    "path_selector": "path selectors (`SHORTEST 1`, `ANY`, `ALL SHORTEST`)",
    "shortest_fixed": "`shortestPath()` over a relationship that isn't variable-length",
    "shortest_expression": "`shortestPath()` in an expression",
    "leading_projection": "a query that starts with `WITH` or `RETURN`",
    "several_statements": "several statements separated by `;`",
    "offset": "`OFFSET` (for `SKIP`)",
}
# the features left out on purpose
OUT_OF_SCOPE = {
    "writes": "writing (`CREATE`, `MERGE`, `SET`, `DELETE`, `REMOVE`, `FOREACH`)",
    "load_csv": "`LOAD CSV`",
    "plugin:apoc": "the APOC plugin (`apoc.*` functions and procedures)",
    "plugin:gds": "the Graph Data Science plugin (`gds.*`)",
    "admin": "administration commands (`SHOW`, `USE`, `EXPLAIN`, `PROFILE`)",
}
# what Neo4j rejects too
NOT_CYPHER = {
    "invalid:not_equal": "`!=` (Cypher writes `<>`)",
    "invalid:double_equal": "`==` (Cypher writes `=`)",
    "invalid:escape": "an unknown string escape, such as `\\d` (Cypher writes `\\\\d`)",
    "invalid:rel_types": "a relationship with two types (`[:A:B]`)",
    "invalid:shortest_rels": "`shortestPath()` over more than one relationship",
    "invalid:skip_limit_variable": "a variable in `SKIP` or `LIMIT` (they take constants and "
    "parameters)",
}

# the functions EdgeCase's Cypher has, lower-cased, with the aggregating ones
SUPPORTED_FUNCTIONS = frozenset(
    {
        "id",
        "type",
        "labels",
        "size",
        "tolower",
        "toupper",
        "length",
        "nodes",
        "relationships",
        "exists",
        "properties",
        "keys",
        "startnode",
        "endnode",
        "head",
        "last",
        "range",
        "tofloat",
        "tointeger",
        "tostring",
        "split",
        "substring",
        "left",
        "right",
        "abs",
        "floor",
        "ceil",
        "round",
        "sqrt",
        "coalesce",
        "count",
        "collect",
        "sum",
        "avg",
        "min",
        "max",
        "stdev",
        "stdevp",
        "percentilecont",
        "percentiledisc",
        "date",
        "datetime",
        "localdatetime",
        "time",
        "localtime",
        "timestamp",
        "duration",
        "duration.between",
        "duration.inmonths",
        "duration.indays",
        "duration.inseconds",
    }
)

# Neo4j's built-in functions, lower-cased -> as documented, to name each the same way however
# it was written
_NEO4J_FUNCTIONS = {
    f.lower(): f
    for f in """
    abs acos all any asin atan atan2 avg ceil char_length character_length coalesce collect cos
    cosh cot coth count date date.realtime date.statement date.transaction date.truncate datetime
    datetime.fromepoch datetime.fromepochmillis datetime.realtime datetime.statement
    datetime.transaction datetime.truncate degrees duration duration.between duration.inDays
    duration.inMonths duration.inSeconds e elementId endNode exists exp floor haversin head id
    isEmpty isNaN keys labels last left length localdatetime localdatetime.truncate localtime
    localtime.truncate log log10 lower ltrim max min nodes none normalize nullIf percentileCont
    percentileDisc pi point point.distance point.withinBBox properties radians rand randomUUID
    range reduce relationships replace reverse right round rtrim sign sin single sinh size split
    sqrt startNode stDev stDevP substring sum tail tan tanh time time.truncate timestamp
    toBoolean toBooleanList toBooleanOrNull toFloat toFloatList toFloatOrNull toInteger
    toIntegerList toIntegerOrNull toLower toString toStringList toStringOrNull toUpper trim
    btrim type upper valueType vector.similarity.cosine vector.similarity.euclidean
    vector_dimension_count vector_distance vector_norm extract filter
""".split()
}

_CLAUSES = frozenset(
    {
        "MATCH",
        "OPTIONAL",
        "WHERE",
        "WITH",
        "RETURN",
        "UNWIND",
        "CALL",
        "UNION",
        "CREATE",
        "MERGE",
        "SET",
        "DELETE",
        "DETACH",
        "REMOVE",
        "FOREACH",
        "ORDER",
        "SKIP",
        "LIMIT",
        "OFFSET",
        "LOAD",
        "USE",
        "ON",
        "YIELD",
        "SHOW",
        "EXPLAIN",
        "PROFILE",
        "FINISH",
    }
)
# the keywords that the scanner doesn't read as a variable
_NOT_VARIABLES = frozenset(
    {
        "MATCH",
        "OPTIONAL",
        "WHERE",
        "WITH",
        "RETURN",
        "UNWIND",
        "UNION",
        "CALL",
        "CREATE",
        "MERGE",
        "AS",
        "WHEN",
        "THEN",
        "ELSE",
    }
)
_COMPARISONS = frozenset({"=", "<>", "<", "<=", ">", ">=", "=~"})
_ARITHMETIC = frozenset({"+", "-", "*", "/", "%", "^"})
_KEYWORD_OPERATORS = frozenset({"AND", "OR", "XOR", "IN", "CONTAINS"})
_SUBQUERY_WORDS = frozenset({"COUNT", "EXISTS", "COLLECT"})
_LIST_PREDICATES = frozenset({"any", "all", "none", "single", "reduce", "extract", "filter"})


def function_key(name: str) -> str:
    """The feature key of the function `name`, as written (`"fn:toFloat"`), or a plugin's."""
    lower = name.lower()
    if lower.startswith("apoc."):
        return "plugin:apoc"
    if lower.startswith("gds."):
        return "plugin:gds"
    return "fn:" + _NEO4J_FUNCTIONS.get(lower, name)


def describe(key: str) -> str:
    """What the report calls the feature `key`."""
    if key.startswith("fn:"):
        return f"`{key[3:]}()`"
    if key.startswith("proc:"):
        return f"`CALL {key[5:]}()`"
    return FEATURES.get(key) or OUT_OF_SCOPE.get(key) or NOT_CYPHER[key]


def kind(key: str) -> str:
    """`"feature"`, `"out of scope"` or `"not Cypher"`."""
    if key in OUT_OF_SCOPE:
        return "out of scope"
    if key in NOT_CYPHER:
        return "not Cypher"
    return "feature"


class _Stuck(Exception):
    """The scanner can't read on from here."""


class Scanner:
    """Read a Cypher query, leniently, and keep each feature EdgeCase's Cypher lacks with the
    position where it first appears.

    It reads much more than EdgeCase does, but checks nothing: it only has to find its way
    through the query. Where it can't, it keeps the position in `stuck` and goes on from the
    next clause.
    """

    def __init__(self, text: str):
        self.text = text
        self.toks = tokens(text)
        self.i = 0
        self.features: dict[str, int] = {}
        self.stuck: list[int] = []

    # --- helpers --------------------------------------------------------------

    def found(self, key: str, pos: int) -> None:
        if key not in self.features or pos < self.features[key]:
            self.features[key] = pos

    def uses_variable(self, start: int, end: int) -> bool:
        """Whether the tokens from `start` to `end` name a variable: a name that isn't a key
        (after `.`), a function (before `(`, perhaps through a namespace, as in `date.truncate(`)
        or a literal."""
        toks = self.toks
        for k in range(start, end):
            kind, text, _ = toks[k]
            if kind not in ("name", "quoted") or text.upper() in ("TRUE", "FALSE", "NULL"):
                continue
            if k > start and toks[k - 1][:2] == ("punct", "."):
                continue
            j = k
            while j + 2 < end and toks[j + 1][:2] == ("punct", ".") and toks[j + 2][0] == "name":
                j += 2
            if j + 1 < end and toks[j + 1][:2] == ("punct", "("):
                continue
            return True
        return False

    def peek(self, ahead: int = 0) -> tuple[str, str, int]:
        k = self.i + ahead
        if k < len(self.toks):
            return self.toks[k]
        return ("end", "", len(self.text))

    def word(self, ahead: int = 0) -> str:
        """The upper-cased name at `ahead`, or `""`."""
        kind, text, _ = self.peek(ahead)
        return text.upper() if kind == "name" else ""

    def at(self, punct: str, ahead: int = 0) -> bool:
        kind, text, _ = self.peek(ahead)
        return kind == "punct" and text == punct

    def accept(self, punct: str) -> bool:
        if self.at(punct):
            self.i += 1
            return True
        return False

    def accept_word(self, word: str) -> bool:
        if self.word() == word:
            self.i += 1
            return True
        return False

    def expect(self, punct: str) -> None:
        if not self.accept(punct):
            raise _Stuck()

    def name(self) -> str:
        kind, text, _ = self.peek()
        if kind not in ("name", "quoted"):
            raise _Stuck()
        self.i += 1
        return text

    def at_clause(self) -> bool:
        return self.word() in _CLAUSES

    def skip_clause(self) -> None:
        """Skip to the next clause outside brackets (or a closing bracket of the enclosing
        ones)."""
        depth = 0
        while self.i < len(self.toks):
            kind, text, _ = self.toks[self.i]
            if kind == "punct" and text in "([{":
                depth += 1
            elif kind == "punct" and text in ")]}":
                if depth == 0:
                    return
                depth -= 1
            elif depth == 0 and (self.at_clause() or text == ";") and kind in ("name", "punct"):
                return
            self.i += 1

    def balanced(self) -> None:
        """Skip a bracketed group, from its opening bracket."""
        depth = 0
        while self.i < len(self.toks):
            kind, text, _ = self.toks[self.i]
            self.i += 1
            if kind == "punct" and text in "([{":
                depth += 1
            elif kind == "punct" and text in ")]}":
                depth -= 1
                if depth == 0:
                    return
        raise _Stuck()

    # --- queries --------------------------------------------------------------

    def scan(self) -> "Scanner":
        """Scan the whole query."""
        for kind, text, pos in self.toks:
            if kind == "string":
                body = text[1:-1]
                for m in re.finditer(r"\\(.)", body, re.DOTALL):
                    if m.group(1) not in _ESCAPES:
                        self.found("invalid:escape", pos + 1 + m.start())
                        break
            elif kind == "other" and text in "'\"`":
                self.stuck.append(pos)
        self.query(sub=False)
        return self

    def query(self, sub: bool) -> None:
        """The clauses of a query, or of a subquery up to its closing brace."""
        first = True
        while self.i < len(self.toks):
            if sub and self.at("}"):
                return
            pos = self.peek()[2]
            try:
                if self.accept(";"):
                    if self.i < len(self.toks) and not (sub and self.at("}")):
                        self.found("several_statements", pos)
                    first = True
                    continue
                if sub and first and self.at("("):
                    # COUNT { (a)-->(b) WHERE ... }
                    self.patterns()
                else:
                    self.clause(first, sub)
            except _Stuck:
                self.stuck.append(self.peek()[2])
                start = self.i
                self.skip_clause()
                if self.i == start:
                    self.i += 1
            first = False

    def clause(self, first: bool, sub: bool) -> None:
        kind, text, pos = self.peek()
        word = self.word()
        if first and word in ("WITH", "RETURN") and not sub:
            self.found("leading_projection", pos)
        if word == "OPTIONAL":
            self.i += 1
            word = self.word()
            if word != "MATCH":
                raise _Stuck()
        if word == "MATCH":
            self.i += 1
            self.patterns()
        elif word == "WHERE":
            self.i += 1
            self.expr()
        elif word in ("WITH", "RETURN"):
            self.i += 1
            self.projection()
        elif word in ("ORDER", "SKIP", "LIMIT", "OFFSET"):
            self.tail()
        elif word == "UNWIND":
            self.found("unwind", pos)
            self.i += 1
            self.expr()
            if not self.accept_word("AS"):
                raise _Stuck()
            self.name()
        elif word == "UNION":
            self.i += 1
            self.accept_word("ALL") or self.accept_word("DISTINCT")
        elif word == "CALL":
            self.call(pos)
        elif word in ("CREATE", "MERGE"):
            self.found("writes", pos)
            self.i += 1
            self.patterns()
        elif word == "ON":
            # ON CREATE SET or ON MATCH SET, after MERGE, where the SET is a clause of its own;
            # or ON ERROR, after CALL { } IN TRANSACTIONS
            self.found("writes", pos)
            self.i += 1
            if not (self.accept_word("CREATE") or self.accept_word("MATCH")):
                self.skip_clause()
        elif word in ("SET", "DELETE", "DETACH", "REMOVE", "FOREACH", "FINISH"):
            self.found("writes", pos)
            self.i += 1
            self.skip_clause()
        elif word == "LOAD":
            self.found("load_csv", pos)
            self.i += 1
            self.skip_clause()
        elif word in ("USE", "SHOW", "EXPLAIN", "PROFILE"):
            self.found("admin", pos)
            self.i += 1
            if word in ("USE", "SHOW"):
                self.skip_clause()
        elif word == "YIELD":
            self.i += 1
            self.skip_clause()
        else:
            raise _Stuck()

    def call(self, pos: int) -> None:
        self.i += 1  # CALL
        if self.at("("):
            # CALL (a, b) { ... }
            self.balanced()
        if self.accept("{"):
            self.found("call_subquery", pos)
            self.query(sub=True)
            self.expect("}")
            if self.accept_word("IN"):
                self.skip_clause()
            return
        parts = [self.name()]
        while self.accept("."):
            parts.append(self.name())
        name = ".".join(parts)
        lower = name.lower()
        key = (
            "plugin:apoc"
            if lower.startswith("apoc.")
            else "plugin:gds"
            if lower.startswith("gds.")
            else "proc:" + name
        )
        self.found(key, pos)
        if self.at("("):
            self.args()
        if self.accept_word("YIELD"):
            if not self.accept("*"):
                while True:
                    self.name()
                    if self.accept_word("AS"):
                        self.name()
                    if not self.accept(","):
                        break

    def projection(self) -> None:
        self.accept_word("DISTINCT")
        if not self.accept("*") or self.accept(","):
            while True:
                self.expr()
                if self.accept_word("AS"):
                    self.name()
                if not self.accept(","):
                    break
        self.tail()

    def tail(self) -> None:
        """`ORDER BY`, `SKIP` and `LIMIT`, in any order."""
        while True:
            pos = self.peek()[2]
            if self.accept_word("ORDER"):
                if not self.accept_word("BY"):
                    raise _Stuck()
                while True:
                    self.expr()
                    for word in ("ASC", "ASCENDING", "DESC", "DESCENDING"):
                        if self.accept_word(word):
                            break
                    if not self.accept(","):
                        break
            elif self.word() in ("SKIP", "LIMIT", "OFFSET"):
                if self.word() == "OFFSET":
                    self.found("offset", pos)
                self.i += 1
                start = self.i
                self.expr()
                if self.uses_variable(start, self.i):
                    self.found("invalid:skip_limit_variable", pos)
            else:
                return

    # --- patterns -------------------------------------------------------------

    def patterns(self) -> None:
        self.pattern()
        while self.accept(","):
            self.pattern()

    def pattern(self) -> None:
        if self.peek()[0] in ("name", "quoted") and self.at("=", 1):
            self.i += 2  # p =
        pos = self.peek()[2]
        word = self.word()
        if word in ("SHORTESTPATH", "ALLSHORTESTPATHS") and self.at("(", 1):
            self.i += 2
            rels = self.chain()
            self.expect(")")
            if len(rels) > 1:
                self.found("invalid:shortest_rels", pos)
            elif rels and not rels[0]:
                self.found("shortest_fixed", pos)
            return
        if word in ("SHORTEST", "ANY", "ALL"):
            self.found("path_selector", pos)
            self.i += 1
            while self.peek()[0] == "number" or self.word() in (
                "SHORTEST",
                "PATH",
                "PATHS",
                "GROUPS",
            ):
                self.i += 1
        self.chain()

    def chain(self) -> list[bool]:
        """A chain of nodes and relationships; whether each relationship is variable-length."""
        rels = []
        self.element()
        while self.at("-") or (self.at("<") and self.at("-", 1)):
            rels.append(self.rel())
            self.element()
        return rels

    def element(self) -> None:
        pos = self.peek()[2]
        self.expect("(")
        if self.at("(") or (self.peek()[0] in ("name", "quoted") and self.at("=", 1)):
            # a parenthesized path pattern, which can have a quantifier after it
            self.found("path_pattern", pos)
            if not self.at("("):
                self.i += 2
            self.chain()
            if self.accept_word("WHERE"):
                self.expr()
            self.expect(")")
            self.quantifier()
            return
        if self.peek()[0] in ("name", "quoted"):
            self.i += 1
        self.labels()
        self.properties()
        if self.word() == "WHERE":
            self.found("pattern_where", self.peek()[2])
            self.i += 1
            self.expr()
        self.expect(")")

    def labels(self, rel: bool = False) -> None:
        """`:A:B`, `:A|B` or a label expression, as far as it goes."""
        count = 0
        while (
            self.at(":")
            or self.at("|")
            or self.at("&")
            or (count == 0 and self.word() == "IS" and not rel)
        ):
            kind, text, pos = self.peek()
            if text in ("&",) or self.word() == "IS":
                self.found("label_expression", pos)
            if text == "|" and not (
                (self.peek(1)[0] in ("name", "quoted") and self.peek(2)[1] not in (".", "(", "["))
                or self.at(":", 1)
                or self.at("!", 1)
                or self.at("(", 1)
            ):
                return
            if text == ":" and count and rel:
                self.found("invalid:rel_types", pos)
            self.i += 1
            self.accept(":")  # `:A|:B`
            while self.at("!"):
                self.found("label_expression", self.peek()[2])
                self.i += 1
            if self.at("%"):
                self.found("label_expression", self.peek()[2])
                self.i += 1
            elif self.at("("):
                self.found("label_expression", self.peek()[2])
                self.balanced()
            else:
                self.name()
            count += 1

    def properties(self) -> None:
        kind, text, pos = self.peek()
        if kind == "param":
            self.found("property_expression", pos)
            self.i += 1
            return
        if not self.accept("{"):
            return
        if self.accept("}"):
            return
        while True:
            self.name()
            self.expect(":")
            start = self.i
            self.expr()
            if not self.literal(start, self.i):
                self.found("property_expression", self.toks[start][2])
            if not self.accept(","):
                break
        self.expect("}")

    def literal(self, start: int, end: int) -> bool:
        """Whether the tokens from `start` to `end` are a literal, a parameter, or a list of
        literals."""
        part = self.toks[start:end]
        scalar = ("string", "number", "param")

        def one(k):
            kind, text, _ = part[k]
            if kind in scalar or (kind == "name" and text.upper() in ("TRUE", "FALSE", "NULL")):
                return k + 1
            if text == "-" and k + 1 < len(part) and part[k + 1][0] == "number":
                return k + 2
            return None

        if part and part[0][1] == "[" and part[-1][1] == "]":
            k = 1
            while k < len(part) - 1:
                k = one(k)
                if k is None:
                    return False
                if part[k][1] == ",":
                    k += 1
            return True
        return bool(part) and one(0) == len(part)

    def rel(self) -> bool:
        """A relationship; whether it's variable-length."""
        pos = self.peek()[2]
        back = self.accept("<")
        self.expect("-")
        variable = False
        if self.accept("["):
            if self.peek()[0] in ("name", "quoted"):
                self.i += 1
            self.labels(rel=True)
            if self.accept("*"):
                variable = True
                if self.peek()[0] == "number":
                    self.i += 1
                if self.accept(".."):
                    if self.peek()[0] == "number":
                        self.i += 1
            self.properties()
            if self.word() == "WHERE":
                self.found("pattern_where", self.peek()[2])
                self.i += 1
                self.expr()
            self.expect("]")
        self.expect("-")
        if self.accept(">") and back:
            self.found("both_arrows", pos)
        self.quantifier()
        return variable

    def quantifier(self) -> None:
        kind, text, pos = self.peek()
        if self.at("+") or self.at("*"):
            self.found("path_pattern", pos)
            self.i += 1
        elif self.at("{") and (self.peek(1)[0] == "number" or self.at(",", 1)):
            self.found("path_pattern", pos)
            self.balanced()

    def looks_like_pattern(self) -> bool:
        """Whether a pattern of at least one relationship starts here, at `(`."""
        k = self.i + 1
        if k < len(self.toks) and self.toks[k][0] in ("name", "quoted"):
            k += 1
        while (
            k + 1 < len(self.toks)
            and self.toks[k][1] in (":", "|", "&", "!")
            and self.toks[k + 1][0] in ("name", "quoted")
        ):
            k += 2
        if k < len(self.toks) and self.toks[k][1] == "{":
            depth = 0
            while k < len(self.toks):
                if self.toks[k][1] in "([{" and self.toks[k][0] == "punct":
                    depth += 1
                elif self.toks[k][1] in ")]}" and self.toks[k][0] == "punct":
                    depth -= 1
                    if depth == 0:
                        break
                k += 1
            k += 1
        if not (k < len(self.toks) and self.toks[k][1] == ")"):
            return False
        nxt = [t[1] for t in self.toks[k + 1 : k + 3]]
        return nxt[:2] in (["-", "["], ["-", "-"], ["-", ">"], ["<", "-"])

    # --- expressions ----------------------------------------------------------

    def expr(self) -> None:
        """An expression, with every operator Cypher has (precedence doesn't matter here)."""
        self.operand()
        while True:
            kind, text, pos = self.peek()
            word = self.word()
            if kind == "punct" and text in _COMPARISONS:
                self.i += 1
            elif kind == "punct" and text in _ARITHMETIC:
                self.i += 1
            elif kind == "punct" and text == "||":
                self.found("concat_bars", pos)
                self.i += 1
            elif kind == "punct" and text == "!=":
                self.found("invalid:not_equal", pos)
                self.i += 1
            elif kind == "punct" and text == "==":
                self.found("invalid:double_equal", pos)
                self.i += 1
            elif word in _KEYWORD_OPERATORS:
                self.i += 1
            elif word in ("STARTS", "ENDS"):
                self.i += 1
                if not self.accept_word("WITH"):
                    raise _Stuck()
            elif word == "IS":
                self.i += 1
                self.accept_word("NOT")
                if self.accept_word("NULL"):
                    continue
                self.found("type_predicate", pos)
                if self.accept("::") or self.accept_word("TYPED"):
                    self.typename()
                    continue
                self.accept_word("NFC") or self.accept_word("NFD")
                self.accept_word("NORMALIZED")
                continue
            elif kind == "punct" and text == "::":
                self.found("type_predicate", pos)
                self.i += 1
                self.typename()
                continue
            else:
                return
            self.operand()

    def typename(self) -> None:
        self.name()
        while self.peek()[0] == "name" and self.word() in ("NOT", "NULL", "LIST", "OF"):
            self.i += 1
        if self.accept("<"):
            self.typename()
            self.expect(">")

    def operand(self) -> None:
        while True:
            kind, text, pos = self.peek()
            if self.word() == "NOT":
                self.i += 1
            elif kind == "punct" and text in "-+":
                self.i += 1
            else:
                break
        self.atom()
        self.postfix()

    def postfix(self) -> None:
        while True:
            kind, text, pos = self.peek()
            if self.at(".") and self.peek(1)[0] in ("name", "quoted"):
                self.i += 2
            elif self.at("["):
                self.i += 1
                key = "list_slice" if self.at("..") else None
                if not self.at(".."):
                    self.expr()
                if self.accept(".."):
                    key = "list_slice"
                    if not self.at("]"):
                        self.expr()
                self.found(key or "list_index", pos)
                self.expect("]")
            elif self.at(":") and self.peek(1)[0] in ("name", "quoted"):
                self.labels()
            elif self.at("{") and self.peek(-1)[0] in ("name", "quoted"):
                # n {.name, .born}
                self.found("map_projection", pos)
                self.map()
            else:
                return

    def atom(self) -> None:
        kind, text, pos = self.peek()
        if kind in ("string", "number", "param", "quoted"):
            self.i += 1
            return
        if kind == "name":
            word = text.upper()
            if word == "CASE":
                self.i += 1
                simple = self.word() != "WHEN"
                if simple:
                    self.expr()
                while self.accept_word("WHEN"):
                    kind, text, pos = self.peek()
                    if simple and (kind == "punct" and text in _COMPARISONS
                                   or self.word() in ("IS", "STARTS", "ENDS", "IN", "CONTAINS")):
                        # WHEN > 1, WHEN IS NULL: the subject is the left side
                        self.found("case_when_comparison", pos)
                        self.i += 1
                        self.accept_word("NOT")  # IS NOT NULL
                        self.accept_word("WITH")  # STARTS WITH, ENDS WITH
                        if not self.accept_word("NULL"):
                            self.expr()
                    else:
                        self.expr()
                    while simple and self.at(","):
                        self.found("case_when_list", self.peek()[2])
                        self.i += 1
                        self.expr()
                    if not self.accept_word("THEN"):
                        raise _Stuck()
                    self.expr()
                if self.accept_word("ELSE"):
                    self.expr()
                if not self.accept_word("END"):
                    raise _Stuck()
                return
            if word in _SUBQUERY_WORDS and self.at("{", 1):
                self.i += 2
                self.query(sub=True)
                self.expect("}")
                return
            if word in ("SHORTESTPATH", "ALLSHORTESTPATHS") and self.at("(", 1):
                self.found("shortest_expression", pos)
                self.pattern()
                return
            # a function, perhaps with a namespace: name(...) or a.b.c(...)
            k, parts = self.i, [text]
            while (
                k + 2 < len(self.toks)
                and self.toks[k + 1][1] == "."
                and self.toks[k + 2][0] == "name"
            ):
                k += 2
                parts.append(self.toks[k][1])
            if k + 1 < len(self.toks) and self.toks[k + 1][1] == "(":
                name = ".".join(parts)
                if name.lower() not in SUPPORTED_FUNCTIONS:
                    self.found(function_key(name), pos)
                self.i = k + 1
                self.args()
                return
            self.i += 1
            # most keywords can be variables too, as `order` and `end` often are
            if word in _NOT_VARIABLES:
                raise _Stuck()
            return
        if self.at("("):
            if self.looks_like_pattern():
                self.chain()
                return
            self.i += 1
            self.expr()
            self.expect(")")
            return
        if self.at("["):
            self.list(pos)
            return
        if self.at("{"):
            self.map()
            return
        raise _Stuck()

    def args(self) -> None:
        """The arguments of a function or procedure, from `(`: expressions, and the
        `x IN list WHERE ... | ...` of `any()`, `reduce()` and their kind."""
        self.expect("(")
        if self.accept(")"):
            return
        self.accept_word("DISTINCT")
        if self.accept("*"):
            self.expect(")")
            return
        while True:
            self.expr()
            if self.accept_word("WHERE"):
                self.expr()
            if self.accept("|"):
                self.expr()
            if not self.accept(","):
                break
        self.expect(")")

    def list(self, pos: int) -> None:
        self.expect("[")
        if self.accept("]"):
            return
        if self.peek()[0] in ("name", "quoted") and self.word(1) == "IN":
            self.found("list_comprehension", pos)
            self.i += 2
            self.expr()
            if self.accept_word("WHERE"):
                self.expr()
            if self.accept("|"):
                self.expr()
            self.expect("]")
            return
        path = self.peek()[0] in ("name", "quoted") and self.at("=", 1) and self.at("(", 2)
        if path or (self.at("(") and self.looks_like_pattern()):
            self.found("pattern_comprehension", pos)
            if path:
                self.i += 2
            self.chain()
            if self.accept_word("WHERE"):
                self.expr()
            self.expect("|")
            self.expr()
            self.expect("]")
            return
        while True:
            self.expr()
            if not self.accept(","):
                break
        self.expect("]")

    def map(self) -> None:
        """A map, or the inside of a map projection, from `{`."""
        self.expect("{")
        if self.accept("}"):
            return
        while True:
            if self.accept("."):
                if not self.accept("*"):
                    self.name()
            else:
                self.name()
                if self.accept(":"):
                    self.expr()
            if not self.accept(","):
                break
        self.expect("}")


def features(text: str) -> tuple[dict[str, int], list[int]]:
    """The features of the query `text` that EdgeCase's Cypher lacks, each with the position
    where it first appears, and the positions where the scanner got stuck."""
    s = Scanner(text).scan()
    return s.features, s.stuck


def item_end(text: str, pos: int) -> int:
    """Where the item of a list (in `RETURN`, `WITH` or a call) that has `pos` in it ends: at
    the first `,`, `AS` or clause outside brackets after `pos`, or a closing bracket."""
    depth = 0
    for kind, tok, at in tokens(text):
        if at < pos:
            continue
        if kind == "punct" and tok in "([{":
            depth += 1
        elif kind == "punct" and tok in ")]}":
            if depth == 0:
                return at
            depth -= 1
        elif depth == 0 and (
            tok == "," or (kind == "name" and (tok.upper() == "AS" or tok.upper() in _CLAUSES))
        ):
            if at > pos:
                return at
    return len(text)


# =============================================================================
# Measuring
# =============================================================================

_POSITION = re.compile(r" \(line (\d+), column (\d+)\)$")


def run(text: str) -> tuple[bool, str, int]:
    """Run `text` on an empty graph: whether it ran, and if not, the error and its position (-1
    when the error doesn't give one). Each parameter is given as `null`, except one after SKIP or
    LIMIT, which is given as 1."""
    import edgecase as ec

    params = {name: None for name in re.findall(r"\$(\w+)", text)}
    params.update(dict.fromkeys(re.findall(r"(?i)\b(?:SKIP|LIMIT)\s+\$(\w+)", text), 1))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ec.Graph().match(text, params=params)
    except Exception as e:  # every error is a result here
        message = f"{type(e).__name__}: {e}"
        m = _POSITION.search(message)
        if m is None:
            return False, message, -1
        line, column = int(m.group(1)), int(m.group(2))
        starts = [0] + [k + 1 for k, c in enumerate(text) if c == "\n"]
        pos = starts[line - 1] + column - 1 if line <= len(starts) else -1
        return False, message[: m.start()], pos
    return True, "", -1


def normalize(text: str) -> str:
    """The query as it's measured: the corpus's `\\n` written out as line breaks."""
    return text.replace("\\n", "\n")


def generalize(message: str) -> str:
    """An error message with the names from its query taken out, to group errors by."""
    # a quote right after a letter is an apostrophe, as in "isn't"
    message = re.sub(r"(?<!\w)(?:'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\")", "'…'", message)
    message = re.sub(r"`[^`]*`", "`…`", message)
    message = re.sub(r"\b[\w.]+\(\)", "…()", message)
    message = re.sub(r"\\.", "\\…", message)
    message = re.sub(r"\$\w+", "$…", message)
    return re.sub(r"\d+", "N", message)


def family(source: str) -> str:
    """The group of a corpus source, for the coverage table."""
    for prefix, name in [
        ("neo4jLabs_synthetic_", "synthetic, by language models"),
        ("neo4jLabs_functional_cypher", "functional, by templates"),
        ("neo4j_text2cypher2023", "text2cypher 2023"),
        ("neo4j_crowdsourced", "crowdsourced"),
        ("neo4j_rageval", "RAG evaluation"),
        ("cyspider", "Cy-Spider"),
        ("hf_", "other Hugging Face sets"),
    ]:
        if source.startswith(prefix):
            return name
    return "other"


def measure(rows) -> list[dict]:
    """A result for each distinct query among `rows` of (query, source)."""
    seen: dict[str, dict] = {}
    for query, source in rows:
        text = normalize(query)
        if text in seen:
            if source not in seen[text]["sources"]:
                seen[text]["sources"].append(source)
            continue
        ok, error, error_pos = run(text)
        found, stuck = features(text)
        seen[text] = {
            "id": len(seen),
            "sources": [source],
            "runs": ok,
            "error": error,
            "error_pos": error_pos,
            "features": dict(sorted(found.items(), key=lambda kv: kv[1])),
            "stuck": stuck,
            # the error is explained when a feature comes before the end of its item
            "explained": (
                ok or not found or error_pos < 0 or min(found.values()) < item_end(text, error_pos)
            ),
        }
    return list(seen.values())


# =============================================================================
# The report
# =============================================================================


def greedy(blocked: list[set]) -> list[tuple[str, int, int]]:
    """The features of `blocked` (each query's set of features) in the order that unblocks the
    most queries: (feature, queries it unblocks, queries that use it). When no one feature
    unblocks another query, the next is the one the most blocked queries use."""
    uses = collections.Counter(f for fs in blocked for f in fs)
    added: set = set()
    left = [fs for fs in blocked if fs]
    order = []
    while left:
        gains = collections.Counter()
        need = collections.Counter()
        for fs in left:
            missing = fs - added
            if len(missing) == 1:
                gains[next(iter(missing))] += 1
            for f in missing:
                need[f] += 1
        candidates = gains or need
        best = max(candidates, key=lambda f: (candidates[f], need[f], uses[f], f))
        added.add(best)
        now = [fs for fs in left if not fs <= added]
        order.append((best, len(left) - len(now), uses[best]))
        left = now
    return order


def summarize(results: list[dict]) -> dict:
    """The aggregate counts of the report."""
    total = len(results)
    runs = [r for r in results if r["runs"]]
    failing = [r for r in results if not r["runs"]]

    def keys(r, which):
        return {f for f in r["features"] if kind(f) == which}

    groups_of = {}
    for r in failing:
        groups_of[r["id"]] = (
            "not Cypher"
            if keys(r, "not Cypher")
            else "out of scope"
            if keys(r, "out of scope")
            else "blocked"
            if r["features"]
            else "unclassified"
        )
    not_cypher = [r for r in failing if groups_of[r["id"]] == "not Cypher"]
    out = [r for r in failing if groups_of[r["id"]] == "out of scope"]
    blocked = [r for r in failing if groups_of[r["id"]] == "blocked"]
    unclassified = [r for r in failing if groups_of[r["id"]] == "unclassified"]
    order = greedy([keys(r, "feature") for r in blocked])

    false_positives = collections.Counter(f for r in runs for f in r["features"])
    early = [r for r in failing if not r["explained"]]
    together = collections.Counter(
        tuple(sorted(keys(r, "feature"))) for r in blocked if len(keys(r, "feature")) > 1
    )
    groups = collections.Counter(generalize(r["error"]) for r in unclassified)
    early_groups = collections.Counter(generalize(r["error"]) for r in early)
    stuck = [r for r in results if r["stuck"]]

    families = collections.defaultdict(lambda: [0, 0, 0, 0, 0])
    for r in results:
        for name in {family(s) for s in r["sources"]}:
            row = families[name]
            group = "runs" if r["runs"] else groups_of[r["id"]]
            row[0] += 1
            row[1] += group == "runs"
            row[2] += group == "blocked"
            row[3] += group == "out of scope"
            row[4] += group in ("not Cypher", "unclassified")
    counts = collections.Counter(f for r in failing for f in r["features"])
    return {
        "total": total,
        "runs": len(runs),
        "blocked": len(blocked),
        "out": len(out),
        "not_cypher": len(not_cypher),
        "unclassified": len(unclassified),
        "order": order,
        "false_positives": false_positives,
        "early": len(early),
        "early_groups": early_groups,
        "groups": groups,
        "stuck": len(stuck),
        "families": dict(families),
        "counts": counts,
        "together": together,
    }


def _pct(n: int, total: int) -> str:
    return f"{100 * n / total:.1f}%" if total else "0%"


def report(results: list[dict], rows: int, version: str) -> str:
    """The Markdown of the report."""
    s = summarize(results)
    total = s["total"]
    lines = [
        "# Cypher corpus coverage",
        "",
        "Written by `python scripts/cypher_corpus.py report`; see the script's docstring.",
        "",
        f"- Corpus: neo4j/text2cypher-2025v1, revision `{REVISION[:12]}`, the train and test "
        f"splits: {rows:,} rows, {total:,} distinct queries.",
        f"- EdgeCase {version}: each query parsed and planned by `Graph.match()` on an empty "
        "graph.",
        "",
        "## Coverage",
        "",
        "| | queries | share |",
        "|---|--:|--:|",
        f"| run | {s['runs']:,} | {_pct(s['runs'], total)} |",
        f"| blocked by missing features | {s['blocked']:,} | {_pct(s['blocked'], total)} |",
        f"| need a feature left out on purpose | {s['out']:,} | {_pct(s['out'], total)} |",
        f"| not Cypher | {s['not_cypher']:,} | {_pct(s['not_cypher'], total)} |",
        f"| fail with no feature found | {s['unclassified']:,} | "
        f"{_pct(s['unclassified'], total)} |",
        "",
        "A query that needs a feature left out on purpose, or that isn't Cypher, is counted "
        "there even if it lacks other features as well.",
        "",
        "By source (a query in several sources counts in each):",
        "",
        "| source | queries | run | blocked | left out | other |",
        "|---|--:|--:|--:|--:|--:|",
    ]
    for name, (n, ok, blocked, out, other) in sorted(
        s["families"].items(), key=lambda kv: -kv[1][0]
    ):
        lines.append(
            f"| {name} | {n:,} | {_pct(ok, n)} | {_pct(blocked, n)} | {_pct(out, n)} "
            f"| {_pct(other, n)} |"
        )
    lines += [
        "",
        "## The order",
        "",
        "Each feature in turn is the one that lets the most more blocked queries run, given "
        'the ones above it. "Unblocks" counts those queries, "run" is the share of all '
        'queries that would run then, and "used by" counts the blocked queries that use the '
        "feature at all.",
        "",
        "| # | feature | unblocks | run | used by |",
        "|--:|---|--:|--:|--:|",
    ]
    running = s["runs"]
    for k, (feature, gain, uses) in enumerate(s["order"], 1):
        running += gain
        lines.append(
            f"| {k} | {describe(feature)} | {gain:,} | {_pct(running, total)} | {uses:,} |"
        )
    multi = sum(s["together"].values())
    lines += [
        "",
        "One feature at a time misses those that are only used together: a query that needs "
        "two features is unblocked by neither alone. Of the blocked queries, "
        f"{multi:,} ({_pct(multi, s['blocked'])}) need more than one feature. The sets they "
        "need most often:",
        "",
        "| features | queries |",
        "|---|--:|",
    ]
    for features_, n in s["together"].most_common(15):
        lines.append(f"| {'; '.join(describe(f) for f in features_)} | {n:,} |")
    lines += [
        "",
        "## Left out on purpose, and not Cypher",
        "",
        "The failing queries that use each:",
        "",
        "| feature | kind | queries |",
        "|---|---|--:|",
    ]
    for feature, n in sorted(s["counts"].items(), key=lambda kv: (-kv[1], kv[0])):
        if kind(feature) != "feature":
            lines.append(f"| {describe(feature)} | {kind(feature)} | {n:,} |")
    lines += [
        "",
        "## Checks of the scanner",
        "",
        f"- False positives (a query that runs, with a feature found): "
        f"{sum(1 for r in results if r['runs'] and r['features']):,} queries.",
    ]
    for feature, n in s["false_positives"].most_common():
        lines.append(f"  - {describe(feature)}: {n:,}")
    lines += [
        f"- Error before the features (a failing query whose error comes before the end of "
        f"the item, in `RETURN`, `WITH` or a call, that the first feature found is in): "
        f"{s['early']:,} queries.",
    ]
    for message, n in s["early_groups"].most_common(15):
        lines.append(f"  - {n:,}: {message}")
    lines += [
        f"- Queries where the scanner got stuck somewhere: {s['stuck']:,}.",
        f"- Unclassified (failing with no feature found): {s['unclassified']:,} queries, by "
        "error (with the query's names taken out):",
    ]
    for message, n in s["groups"].most_common(30):
        lines.append(f"  - {n:,}: {message}")
    rest = sum(s["groups"].values()) - sum(n for _, n in s["groups"].most_common(30))
    if rest:
        lines.append(f"  - {rest:,}: other errors")
    return "\n".join(lines) + "\n"


# =============================================================================
# Steps
# =============================================================================


def do_download(args) -> None:
    HERE.mkdir(exist_ok=True)
    for split in SPLITS:
        path = HERE / f"{split}.parquet"
        url = URL.format(revision=REVISION, split=split)
        print(f"downloading {url}")
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        path.write_bytes(data)
        print(f"  {path.name}: {len(data):,} bytes, sha256 {hashlib.sha256(data).hexdigest()}")


def _corpus():
    import polars as pl

    paths = [HERE / f"{split}.parquet" for split in SPLITS]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        sys.exit(f"{', '.join(missing)} missing; run `python scripts/cypher_corpus.py download`")
    return pl.concat([pl.read_parquet(p, columns=["cypher", "data_source"]) for p in paths])


def do_measure(args) -> None:
    corpus = _corpus()
    rows = [(q, src) for q, src in corpus.iter_rows() if q is not None]
    results = measure(rows)
    with open(RESULTS, "w", encoding="utf-8") as f:
        f.write(json.dumps({"rows": len(rows), "revision": REVISION}) + "\n")
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ok = sum(r["runs"] for r in results)
    print(
        f"{len(rows):,} rows, {len(results):,} distinct queries, {ok:,} run "
        f"({_pct(ok, len(results))}); wrote {RESULTS.relative_to(HERE.parent.parent)}"
    )


def do_report(args) -> None:
    import edgecase as ec

    if not RESULTS.exists():
        sys.exit("results.jsonl missing; run `python scripts/cypher_corpus.py measure`")
    with open(RESULTS, encoding="utf-8") as f:
        head = json.loads(f.readline())
        results = [json.loads(line) for line in f]
    text = report(results, head["rows"], ec.__version__)
    REPORT.write_text(text, encoding="utf-8")
    print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("download", help="download the corpus")
    steps.add_parser("measure", help="run each query and find the features it lacks")
    steps.add_parser("report", help="write the aggregate report")
    args = parser.parse_args(argv)
    {"download": do_download, "measure": do_measure, "report": do_report}[args.step](args)


if __name__ == "__main__":
    main()
