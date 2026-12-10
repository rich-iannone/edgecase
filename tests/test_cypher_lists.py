"""Tests for lists in Cypher queries: subscripts and slices, list comprehensions, the list
predicates `any()`, `all()`, `none()` and `single()`, `reduce()`, pattern comprehensions and
`UNWIND`, with lists of nodes and relationships that patterns can use again, the errors and their
hints, and the columns they give."""

import warnings

import edgecase as ec
import polars as pl
import pytest
from edgecase.cypher import make_matcher, make_projection, parse_query

GRAPH = """
CREATE (a:P {name: 'A', k: 1, tags: ['x', 'y']}),
       (b:P {name: 'B', k: 2, tags: []}),
       (c:P {name: 'C', k: 3}),
       (a)-[:K {w: 2}]->(b), (b)-[:K {w: 3}]->(c)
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
    """The value of `expr` for the node A, from both engines."""
    return table(g, f"MATCH (n:P {{name: 'A'}}) RETURN {expr} AS x", params)[0][0]


def fails(g, text, message, params=None):
    """Check that the query `text` raises `message` on both engines."""
    for engine in ("rust", "python"):
        with pytest.raises(ValueError, match=r"^Cypher: .*" + message):
            query = parse_query(text)
            matcher = make_matcher(query, text, g._graph, params, engine=engine)
            make_projection(query, matcher).table(None, True)


# =============================================================================
# Subscripts and slices
# =============================================================================


@pytest.mark.parametrize("expr, expected", [
    ("n.tags[0]", "x"),
    ("n.tags[1]", "y"),
    ("n.tags[-1]", "y"),
    ("n.tags[-2]", "x"),
    # an index out of range gives null, as does a null list or index
    ("n.tags[2]", None),
    ("n.tags[-3]", None),
    ("n.missing[0]", None),
    ("n.tags[null]", None),
    ("n.tags[n.k]", "y"),
    ("n.tags[$i]", "y"),
    ("[[1, 2], [3]][0][1]", 2),
    ("{a: 1}['a']", 1),
    ("{a: 1}['b']", None),
    ("{a: {b: 2}}['a']['b']", 2),
    ("{a: 1}[$key]", 1),
    ("n['name']", "A"),
    ("n[$name]", "A"),
    ("n['missing']", None),
    ("date('2020-01-02')['year']", 2020),
    ("[1, 2, 3, 4][1..3]", [2, 3]),
    ("[1, 2, 3, 4][..2]", [1, 2]),
    ("[1, 2, 3, 4][2..]", [3, 4]),
    ("[1, 2, 3, 4][..-1]", [1, 2, 3]),
    ("[1, 2, 3, 4][-2..]", [3, 4]),
    ("[1, 2, 3, 4][3..1]", []),
    ("[1, 2, 3, 4][1..10]", [2, 3, 4]),
    ("[1, 2, 3, 4][null..2]", None),
    ("n.missing[1..]", None),
    ("n.tags[1..][0]", "y"),
    ("size(n.tags[..1])", 1),
])
def test_subscripts_and_slices(g, expr, expected):
    assert value(g, expr, {"i": 1, "key": "a", "name": "name"}) == expected


def test_subscripts_of_relationships_and_lists_of_nodes(g):
    rows = table(g, "MATCH (a)-[r]->(b) RETURN a.name, r['w'] AS w ORDER BY w")
    assert rows == [("A", 2), ("B", 3)]
    rows = table(g, "MATCH (n:P) WITH n ORDER BY n.k RETURN collect(n)[-1].name AS last, "
                    "collect(n.name)[0] AS first, size(collect(n)[1..]) AS rest")
    assert rows == [("C", "A", 2)]


def test_subscript_column_names(g):
    df = g.match("MATCH (n:P {name: 'A'}) RETURN n['name'], n.tags[0], n.tags[0..1]")
    assert df.columns == ["n['name']", "n.tags[0]", "n.tags[0..1]"]
    assert df.row(0) == ("A", "x", ["x"])


# =============================================================================
# List comprehensions
# =============================================================================


@pytest.mark.parametrize("expr, expected", [
    ("[x IN [1, 2, 3] WHERE x > 1]", [2, 3]),
    ("[x IN [1, 2, 3] | x * 10]", [10, 20, 30]),
    ("[x IN [1, 2, 3] WHERE x <> 2 | x * 10]", [10, 30]),
    ("[x IN [1, 2, 3]]", [1, 2, 3]),
    ("[x IN [] | x]", []),
    ("[x IN null | x]", None),
    # a WHERE that gives null drops the item, as false does
    ("[x IN [1, null, 3] WHERE x > 1]", [3]),
    ("[x IN [1, null] | x]", [1, None]),
    ("[t IN n.tags | t + '!']", ["x!", "y!"]),
    ("[t IN n.tags WHERE t > 'x']", ["y"]),
    ("[x IN range(1, 3) | x * n.k]", [1, 2, 3]),
    ("[x IN [1, 2] | [y IN [10, 20] | x + y]]", [[11, 21], [12, 22]]),
    ("[x IN [[1, 2], [3]] | size(x)]", [2, 1]),
    ("[x IN [1, 2, 3] WHERE x > 1][0]", 2),
    ("size([x IN [1, 2, 3] WHERE x % 2 = 1])", 2),
    ("[x IN [{a: 1}, {a: 2}] | x.a]", [1, 2]),
])
def test_list_comprehensions(g, expr, expected):
    assert value(g, expr) == expected


def test_comprehension_variables(g):
    # a comprehension's variable may hide one of the query, inside the comprehension only
    rows = table(g, "MATCH (n:P) RETURN n.name, [n IN [1, 2] | n * 2] AS x ORDER BY n.name")
    assert rows == [("A", [2, 4]), ("B", [2, 4]), ("C", [2, 4])]
    rows = table(g, "MATCH (n:P) RETURN [x IN [1, 2, 3] WHERE x > n.k | x * n.k] AS y "
                    "ORDER BY n.k")
    assert rows == [([2, 3],), ([6],), ([],)]
    rows = table(g, "MATCH (n:P) RETURN [x IN [1, 2] | [y IN [x] | y + n.k]] AS z ORDER BY n.k")
    assert rows == [([[2], [3]],), ([[3], [4]],), ([[4], [5]],)]


def test_comprehensions_in_clauses(g):
    rows = table(g, "MATCH (n:P) WITH n, [x IN range(1, n.k) | x * x] AS sq "
                    "WHERE size(sq) > 1 RETURN n.name, sq ORDER BY n.name")
    assert rows == [("B", [1, 4]), ("C", [1, 4, 9])]
    rows = table(g, "MATCH (n:P) WHERE size([t IN n.tags WHERE t = 'y']) > 0 RETURN n.name")
    assert rows == [("A",)]
    rows = table(g, "MATCH (n:P) RETURN n.name ORDER BY [x IN n.tags | x][0], n.name DESC")
    assert rows == [("A",), ("C",), ("B",)]
    # over an aggregate, and beside one
    rows = table(g, "MATCH (n:P) RETURN [x IN collect(n.k) WHERE x > 1] AS z")
    assert rows == [([2, 3],)]
    rows = table(g, "MATCH (n:P) RETURN n.k AS k, [x IN collect(n.name) | x + '!'] AS names "
                    "ORDER BY k")
    assert rows == [(1, ["A!"]), (2, ["B!"]), (3, ["C!"])]


# =============================================================================
# any(), all(), none() and single()
# =============================================================================


@pytest.mark.parametrize("expr, expected", [
    ("any(x IN [1, 2] WHERE x = 2)", True),
    ("any(x IN [1, 2] WHERE x = 3)", False),
    ("all(x IN [1, 2] WHERE x > 0)", True),
    ("all(x IN [1, 2] WHERE x > 1)", False),
    ("none(x IN [1, 2] WHERE x = 3)", True),
    ("none(x IN [1, 2] WHERE x = 2)", False),
    ("single(x IN [1, 2] WHERE x = 2)", True),
    ("single(x IN [2, 2] WHERE x = 2)", False),
    ("single(x IN [1, 3] WHERE x = 2)", False),
    # an empty list
    ("any(x IN [] WHERE x = 1)", False),
    ("all(x IN [] WHERE x = 1)", True),
    ("none(x IN [] WHERE x = 1)", True),
    ("single(x IN [] WHERE x = 1)", False),
    # null in the list: a null test counts as unknown
    ("any(x IN [null, 1] WHERE x = 1)", True),
    ("any(x IN [null, 2] WHERE x = 1)", None),
    ("all(x IN [null, 2] WHERE x = 1)", False),
    ("all(x IN [null, 1] WHERE x = 1)", None),
    ("none(x IN [null, 1] WHERE x = 1)", False),
    ("none(x IN [null, 2] WHERE x = 1)", None),
    ("single(x IN [null, 1] WHERE x = 1)", None),
    ("single(x IN [null, 1, 1] WHERE x = 1)", False),
    ("single(x IN [null, 2] WHERE x = 1)", None),
    # and a null list
    ("any(x IN null WHERE x = 1)", None),
    ("all(x IN n.missing WHERE x = 1)", None),
    ("any(t IN n.tags WHERE t = 'y')", True),
    ("all(t IN n.tags WHERE t STARTS WITH 'x')", False),
    ("any(x IN [1, 2] WHERE x = n.k)", True),
])
def test_list_predicates(g, expr, expected):
    assert value(g, expr) is expected


def test_list_predicates_in_where(g):
    rows = table(g, "MATCH (n:P) WHERE any(t IN n.tags WHERE t = 'x') RETURN n.name")
    assert rows == [("A",)]
    rows = table(g, "MATCH (n:P) WHERE all(t IN n.tags WHERE t = 'x') RETURN n.name")
    assert rows == [("B",)]
    rows = table(g, "MATCH (n:P) WHERE NOT any(t IN n.tags WHERE t = 'x') RETURN n.name")
    assert rows == [("B",)]


# =============================================================================
# reduce()
# =============================================================================


@pytest.mark.parametrize("expr, expected", [
    ("reduce(s = 0, x IN [1, 2, 3] | s + x)", 6),
    ("reduce(s = '', t IN n.tags | s + t)", "xy"),
    ("reduce(s = n.k, x IN [1, 2] | s * 10 + x)", 112),
    ("reduce(s = 0, x IN [] | s + x)", 0),
    ("reduce(s = 0, x IN null | s + x)", None),
    ("reduce(s = [], x IN [1, 2] | [x] + s)", [2, 1]),
    ("reduce(s = 1, x IN [2, 3] | reduce(t = s, y IN [x] | t * y))", 6),
])
def test_reduce(g, expr, expected):
    assert value(g, expr) == expected


# =============================================================================
# Pattern comprehensions
# =============================================================================


def test_pattern_comprehensions(g):
    rows = table(g, "MATCH (n:P) RETURN n.name, [(n)-->(m) | m.name] AS out, "
                    "[(n)-[r]->(m) WHERE r.w > 2 | r.w] AS w ORDER BY n.name")
    assert rows == [("A", ["B"], []), ("B", ["C"], [3]), ("C", [], [])]
    rows = table(g, "MATCH (n:P) RETURN n.name, [p = (n)-->()-->() | length(p)] AS ls "
                    "ORDER BY n.name")
    assert rows == [("A", [2]), ("B", []), ("C", [])]
    rows = table(g, "MATCH (n:P) RETURN n.name, [(n)-->(m) WHERE m.k > n.k | m.k * n.k] AS x "
                    "ORDER BY n.name")
    assert rows == [("A", [2]), ("B", [6]), ("C", [])]
    rows = table(g, "MATCH (n:P) WHERE size([(n)-->() | 1]) > 0 RETURN n.name ORDER BY n.name")
    assert rows == [("A",), ("B",)]


def test_a_label_test_before_the_bar(g):
    # in a WHERE, `b:X | b.name` is a label test and then the result, not two labels
    rows = table(g, "MATCH (n:P {name: 'A'}) RETURN [(n)-->(m) WHERE m:P | m.name] AS a, "
                    "[(n)-->(m) WHERE m:P|Q | m.name] AS b, [x IN [n] WHERE x:Q | x.k] AS c, "
                    "[x IN [n] WHERE x:P | 1] AS d")
    assert rows == [(["B"], ["B"], [], [1])]
    assert table(g, "MATCH (n:P) WHERE n:P|Q RETURN count(*) AS c") == [(3,)]


# =============================================================================
# UNWIND
# =============================================================================


@pytest.mark.parametrize("text, expected", [
    ("UNWIND [1, 2, 3] AS x RETURN x", [(1,), (2,), (3,)]),
    ("UNWIND [1, 2] AS x UNWIND ['a', 'b'] AS y RETURN x, y",
     [(1, "a"), (1, "b"), (2, "a"), (2, "b")]),
    ("UNWIND [[1, 2], [3]] AS xs UNWIND xs AS x RETURN x", [(1,), (2,), (3,)]),
    # null and an empty list give no rows, and a value that isn't a list one
    ("UNWIND null AS x RETURN x", []),
    ("UNWIND [] AS x RETURN x", []),
    ("UNWIND 5 AS x RETURN x", [(5,)]),
    ("UNWIND [null, 1] AS x RETURN x", [(None,), (1,)]),
    ("UNWIND $xs AS x RETURN x * 2 AS y", [(2,), (6,)]),
    ("UNWIND range(1, 3) AS x RETURN sum(x) AS s", [(6,)]),
    ("UNWIND [{k: 1, xs: [1, 2]}] AS row UNWIND row.xs AS x RETURN row.k, x", [(1, 1), (1, 2)]),
    ("UNWIND [3, 1, 2] AS x RETURN x ORDER BY x", [(1,), (2,), (3,)]),
    ("UNWIND [3, 1, 2] AS x RETURN x ORDER BY x DESC SKIP 1 LIMIT 1", [(2,)]),
    ("UNWIND [1, 1, 2] AS x RETURN x, count(*) AS c ORDER BY x", [(1, 2), (2, 1)]),
    ("UNWIND [1, 1, 2] AS x RETURN DISTINCT x ORDER BY x", [(1,), (2,)]),
    ("UNWIND [3, 1, 2] AS x WITH x WHERE x > 1 RETURN x ORDER BY x", [(2,), (3,)]),
    ("UNWIND [1, 2] AS x WITH * RETURN x", [(1,), (2,)]),
    ("UNWIND [1, 2] AS x WITH x ORDER BY x DESC LIMIT 1 UNWIND [x, x + 1] AS y RETURN y",
     [(2,), (3,)]),
    ("UNWIND [1, 2, 3, 4] AS x WITH x % 2 AS odd, collect(x) AS xs RETURN odd, xs ORDER BY odd",
     [(0, [2, 4]), (1, [1, 3])]),
    ("UNWIND [1, 2] AS x RETURN x UNION UNWIND [2, 3] AS x RETURN x", [(1,), (2,), (3,)]),
])
def test_unwind(g, text, expected):
    assert table(g, text, {"xs": [1, 3]}) == expected


def test_unwind_and_match(g):
    rows = table(g, "UNWIND [1, 3] AS x MATCH (n:P) WHERE n.k = x RETURN x, n.name ORDER BY x")
    assert rows == [(1, "A"), (3, "C")]
    rows = table(g, "UNWIND [1, 2] AS x OPTIONAL MATCH (n:P) WHERE n.k = x * 2 RETURN x, n.name "
                    "ORDER BY x")
    assert rows == [(1, "B"), (2, None)]
    rows = table(g, "MATCH (n:P) UNWIND n.tags AS t RETURN n.name, t ORDER BY t")
    assert rows == [("A", "x"), ("A", "y")]
    rows = table(g, "MATCH (n:P) WITH n WHERE n.k > 1 UNWIND [n.k, n.k * 10] AS v "
                    "RETURN n.name, v ORDER BY v DESC")
    assert rows == [("C", 30), ("B", 20), ("C", 3), ("B", 2)]
    # the variables before UNWIND keep their kinds, so a pattern can use them again
    rows = table(g, "MATCH (n:P) UNWIND [1] AS x MATCH (n)-->(m) RETURN n.name, m.name, x "
                    "ORDER BY n.name")
    assert rows == [("A", "B", 1), ("B", "C", 1)]
    rows = table(g, "MATCH (n:P)-[r]->() UNWIND [1, 2] AS x MATCH ()-[r]->(m) "
                    "RETURN m.name, x ORDER BY m.name, x")
    assert rows == [("B", 1), ("B", 2), ("C", 1), ("C", 2)]
    rows = table(g, "MATCH (n:P)-[r*1..2]->(m) UNWIND [1] AS x "
                    "RETURN n.name, size(r) AS s, m.name ORDER BY n.name, s")
    assert rows == [("A", 1, "B"), ("A", 2, "C"), ("B", 1, "C")]


@pytest.mark.parametrize("text", [
    "MATCH (n:P) WITH collect(n) AS ns UNWIND ns AS m MATCH (m)-->(o) RETURN m.name, o.name",
    "MATCH (n:P) WITH [n] AS ns UNWIND ns AS m MATCH (m)-->(o) RETURN m.name, o.name",
    "MATCH (n:P) UNWIND [n] AS m MATCH (m)-->(o) RETURN m.name, o.name",
    "MATCH (n:P) WITH collect(n) AS ns WITH [x IN ns WHERE x.k < 3] AS f UNWIND f AS m "
    "MATCH (m)-->(o) RETURN m.name, o.name",
    "MATCH (n:P) WITH collect(n) AS ns WITH ns[0..2] AS f UNWIND f AS m "
    "MATCH (m)-->(o) RETURN m.name, o.name",
    "MATCH (n:P) WITH n ORDER BY n.k WITH collect(n) AS ns UNWIND [ns[0], ns[1]] AS m "
    "MATCH (m)-->(o) RETURN m.name, o.name",
    "MATCH p = ()-->() WITH nodes(p) AS ns UNWIND ns AS m MATCH (m)-->(o) "
    "RETURN DISTINCT m.name, o.name",
])
def test_lists_of_nodes(g, text):
    # a list that can only hold nodes gives nodes, which a pattern can use
    assert sorted(table(g, text)) == [("A", "B"), ("B", "C")]


def test_lists_of_nodes_in_comprehensions(g):
    rows = table(g, "MATCH (n:P) WITH collect(n) AS ns RETURN [m IN ns WHERE (m)-->() | m.name] "
                    "AS a")
    assert sorted(rows[0][0]) == ["A", "B"]
    rows = table(g, "MATCH p = (:P {name: 'A'})-->()-->() RETURN [x IN nodes(p) | x.name] AS a, "
                    "[r IN relationships(p) | r.w] AS b, [x IN nodes(p) WHERE "
                    "(x)-->(:P {name: 'C'}) | x.name] AS c, [r IN relationships(p) WHERE "
                    "()-[r]->(:P {name: 'B'}) | r.w] AS d")
    assert rows == [(["A", "B", "C"], [2, 3], ["B"], [2])]


def test_unwind_in_subqueries(g):
    rows = table(g, "MATCH (n:P) WHERE EXISTS { UNWIND n.tags AS t WITH t WHERE t = 'y' "
                    "RETURN t } RETURN n.name")
    assert rows == [("A",)]
    rows = table(g, "MATCH (n:P) RETURN n.name, COUNT { UNWIND n.tags AS t RETURN t } AS c "
                    "ORDER BY n.name")
    assert rows == [("A", 2), ("B", 0), ("C", 0)]
    rows = table(g, "MATCH (n:P) RETURN n.name, COLLECT { UNWIND [n.k, n.k * 2] AS t "
                    "RETURN t } AS c ORDER BY n.name")
    assert rows == [("A", [1, 2]), ("B", [2, 4]), ("C", [3, 6])]
    rows = table(g, "MATCH (n:P) RETURN n.name, COUNT { UNWIND [1, 2] AS t MATCH (n)-->(m) "
                    "RETURN m } AS c ORDER BY n.name")
    assert rows == [("A", 2), ("B", 2), ("C", 0)]


# =============================================================================
# Errors
# =============================================================================


@pytest.mark.parametrize("text, message", [
    ("UNWIND [1, 2] AS x",
     r"a query can't end with UNWIND; finish it with RETURN \(or MATCH\) \(line 1, column 1\)"),
    ("MATCH (n) UNWIND [1] AS x", r"a query can't end with UNWIND; .* \(line 1, column 11\)"),
    ("UNWIND [1, 2] AS x WHERE x > 1 RETURN x",
     r"UNWIND has no WHERE; to keep only some rows, follow it with WITH \* WHERE \.\.\. "
     r"\(line 1, column 20\)"),
    ("UNWIND [1] x RETURN x", r"expected AS"),
    ("MATCH (n:P) UNWIND [1] AS n RETURN n",
     r"the variable `n` is already defined, so UNWIND can't define it again; name it "
     r"differently \(line 1, column 13\)"),
    ("UNWIND [1] AS x RETURN y", r"the variable `y` isn't defined in MATCH or UNWIND"),
    ("UNWIND y AS x RETURN x", r"the variable `y` isn't defined"),
    ("RETURN 1", r"a query starts with MATCH or UNWIND, found 'RETURN'"),
    ("UNWIND [1, 2] AS x MATCH (x)-->(m) RETURN m",
     r"`x` takes the items of a list that may hold values other than nodes or relationships, so "
     r"it can't be used in a pattern \(line 1, column 26\)"),
    ("MATCH (n:P) WITH collect(n) + [1] AS ns UNWIND ns AS m MATCH (m)-->(o) RETURN o",
     r"`m` takes the items of a list that may hold values other than nodes"),
    ("MATCH (n:P) WITH collect(n.name) AS ns UNWIND ns AS m MATCH (m)-->(o) RETURN o",
     r"`m` takes the items of a list"),
    ("MATCH (n:P) RETURN [x IN n.tags | count(x)] AS c",
     r"count\(\) is an aggregating function, so it can't be used inside a list comprehension, "
     r"which works on one item of a list at a time; aggregate the list itself, as in "
     r"\[x IN collect\(n.k\) WHERE x > 0\] \(line 1, column 35\)"),
    ("MATCH (n:P) RETURN any(x IN n.tags WHERE count(*) > 1) AS c",
     r"count\(\) is an aggregating function, so it can't be used inside any\(\)"),
    ("MATCH (n:P) RETURN reduce(s = 0, x IN [1] | sum(x)) AS s",
     r"sum\(\) is an aggregating function, so it can't be used inside reduce\(\)"),
    ("MATCH (n:P) RETURN [(n)-->(m) | count(m)] AS c",
     r"count\(\) is an aggregating function, so it can't be used inside a pattern "
     r"comprehension, which works on one match at a time; for the number of matches, write "
     r"COUNT \{ \(a\)-->\(b\) \}"),
    ("MATCH (n:P) RETURN any(x IN n.tags) AS c",
     r"any\(\) needs a WHERE, as in any\(x IN list WHERE x > 0\) \(line 1, column 35\)"),
    ("MATCH (n:P) RETURN single(x n.tags WHERE x) AS c",
     r"expected IN after the variable of single\(\), as in single\(x IN list WHERE x > 0\), "
     r"found 'n'"),
    ("MATCH (n:P) RETURN [x IN n.tags WHERE x > 1 x] AS c",
     r"expected '\|' or '\]' in the list comprehension, found 'x'"),
    ("MATCH (n:P) RETURN [x IN n.tags x] AS c",
     r"expected WHERE, '\|' or '\]' in the list comprehension, found 'x'"),
    ("MATCH (n:P) RETURN [(n)-->(m)] AS c",
     r"expected WHERE or '\|' in the pattern comprehension, found '\]'; it gives a list of an "
     r"expression for each match, as in \[\(a\)-->\(b\) \| b.name\]"),
    ("MATCH (n:P) RETURN reduce(s = 0, x IN [1]) AS s",
     r"expected '\|' and an expression after the list of reduce\(\), found '\)'"),
    ("MATCH (n:P) RETURN reduce(s, x IN [1] | s) AS s",
     r"expected '=' and a start value after the accumulator of reduce\(\)"),
    ("MATCH (n:P) RETURN [x IN [1] | x] AS c, x", r"the variable `x` isn't defined"),
    ("MATCH (n:P) RETURN [x IN [1] WHERE y > 1] AS c", r"the variable `y` isn't defined"),
    ("MATCH (n:P) RETURN [1, 2][0 AS c",
     r"expected '\.\.' or '\]' after the subscript, found 'AS'"),
    ("MATCH (n:P) RETURN [1, 2][0..2 AS c", r"expected '\]' to close the slice, found 'AS'"),
    # at run time
    ("MATCH (n:P) RETURN n.tags['a'] AS c",
     r"a list's index is an integer, not 'a' \(line 1, column 27\)"),
    ("MATCH (n:P) RETURN n.tags[1.5] AS c", r"a list's index is an integer, not 1.5"),
    ("MATCH (n:P) RETURN n[0] AS c", r"the key of a node is a string, not 0 \(line 1, column 22\)"),
    ("MATCH ()-[r]->() RETURN r[0] AS c", r"the key of a relationship is a string, not 0"),
    ("MATCH (n:P) RETURN {a: 1}[0] AS c", r"the key of a map is a string, not 0"),
    ("MATCH (n:P) RETURN 'abc'[0] AS c",
     r"only a list, map, node or relationship has a subscript, not 'abc' \(line 1, column 25\)"),
    ("MATCH (n:P) RETURN 'x'['a'] AS c",
     r"only a list, map, node or relationship has a subscript, not 'x'"),
    ("MATCH (n:P) RETURN 'abc'[0..1] AS c", r"only a list can be sliced, not 'abc'"),
    ("MATCH (n:P) RETURN [1, 2]['a'..2] AS c", r"a slice's bounds are integers, not 'a'"),
    ("MATCH (n:P) RETURN [x IN n.k | x] AS c",
     r"a list comprehension needs a list after IN, not 1"),
    ("MATCH (n:P) RETURN all(x IN 'ab' WHERE x) AS c", r"all\(\) needs a list after IN, not 'ab'"),
    ("MATCH (n:P) RETURN any(x IN [1] WHERE x) AS c",
     r"the WHERE of any\(\) needs true, false or null, not 1"),
    ("MATCH (n:P) RETURN [x IN [1] WHERE x] AS c",
     r"the WHERE of a list comprehension needs true, false or null, not 1"),
])
def test_errors(g, text, message):
    fails(g, text, message)


def test_unwind_after_a_union_must_be_finished(g):
    fails(g, "UNWIND [1, 2] AS x UNION UNWIND [2, 3] AS x RETURN x",
          r"a query can't end with UNWIND")


# =============================================================================
# Columns and schema warnings
# =============================================================================


def test_column_dtypes(g):
    df = g.match("MATCH (n:P) RETURN [t IN n.tags | t] AS a, any(t IN n.tags WHERE t = 'x') AS b, "
                 "split('a,b', ',')[0] AS c, [x IN split('a', ',') | x] AS d, "
                 "split('a,b', ',')[0..1] AS e, n.tags[0] AS f, "
                 "reduce(s = 0, x IN [1] | s + x) AS h")
    assert df.dtypes == [pl.List(pl.String), pl.Boolean, pl.String, pl.List(pl.String),
                         pl.List(pl.String), pl.String, pl.Int64]
    df = g.match("MATCH (n:P) RETURN collect(n)[0] AS a, [x IN collect(n) | x] AS b, "
                 "[(n)-->(m) | m] AS c, [n] AS d")
    assert df.dtypes == [pl.Int64, pl.List(pl.Int64), pl.List(pl.Int64), pl.List(pl.Int64)]
    # with no rows, a column of a known kind still has its dtype
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = g.match("MATCH (n:Nope) RETURN any(t IN n.tags WHERE t = 'x') AS a, "
                     "[x IN split(n.s, ',') | toUpper(x)] AS b, [(n)-->(m) | m] AS c, [n] AS d")
    assert df.dtypes == [pl.Boolean, pl.List(pl.String), pl.List(pl.Int64), pl.List(pl.Int64)]
    assert g.match("UNWIND [1, 2] AS x RETURN x").dtypes == [pl.Int64]
    df = g.match("MATCH (n:P) WITH collect(n) AS ns UNWIND ns AS m RETURN m ORDER BY m")
    assert df.dtypes == [pl.Int64] and df["m"].to_list() == [1, 2, 3]


def test_star_after_unwind(g):
    assert g.match("UNWIND [1] AS x RETURN *").columns == ["x"]
    assert g.match("MATCH (n:P {name: 'A'}) UNWIND [1] AS x RETURN *").columns == ["n", "x"]


@pytest.mark.parametrize("text, warning", [
    ("MATCH (n:P) WITH collect(n) AS ns RETURN [m IN ns | m.nope] AS a",
     r"no node has the property `nope`; nodes have `k`, `name` and `tags` \(line 1, column 55\)"),
    ("MATCH (n:P) WITH collect(n) AS ns UNWIND ns AS m RETURN m.nope",
     r"no node has the property `nope`"),
    ("MATCH (n:P) RETURN [(n)-[:NOPE]->(m) | m] AS a",
     r"the graph has no relationship type `NOPE`"),
    ("MATCH (n:P) RETURN [x IN [1] | n.nope] AS a", r"no `P` node has the property `nope`"),
    ("MATCH (n:P) RETURN reduce(s = n.nope, x IN [1] | s) AS a",
     r"no `P` node has the property `nope`"),
    ("UNWIND [1] AS x MATCH (n:Nope) RETURN n", r"the graph has no node label `Nope`"),
])
def test_schema_warnings(g, text, warning):
    with pytest.warns(ec.CypherSchemaWarning, match=r"^Cypher: " + warning):
        g.match(text)


@pytest.mark.parametrize("text", [
    # the comprehension's `n` is a map, which hides the node `n`
    "MATCH (n:P) RETURN [n IN [{nope: 1}] | n.nope] AS a",
    "MATCH (n:P) RETURN reduce(n = {}, x IN [1] | n.nope) AS a",
])
def test_no_schema_warning_for_hidden_variables(g, text):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g.match(text)
