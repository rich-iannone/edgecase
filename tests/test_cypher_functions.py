"""Tests for the Cypher functions on values, nodes and maps (`properties()`, `toFloat()`,
`split()`, `round()`, `startNode()` and the rest), the aggregating `stDev()`, `stDevP()`,
`percentileCont()` and `percentileDisc()`, and the Struct columns that maps make."""

import math

import edgecase as ec
import polars as pl
import pytest
from edgecase.cypher import Evaluator, GraphView, Matcher, NodeRef, Projection, parse_query

GRAPH = """
CREATE (keanu:Person:Actor {name: 'Keanu Reeves', born: 1964, nick: null, height: '1.86'}),
       (matrix:Movie {title: 'The Matrix', released: 1999, rating: 8.7}),
       (keanu)-[:ACTED_IN {roles: ['Neo'], weight: 2}]->(matrix)
"""


@pytest.fixture(scope="module")
def g():
    return ec.from_cypher(GRAPH)


@pytest.fixture(scope="module")
def binding(g):
    [acted] = g.get_edge_ids(limit=None)
    return {"a": g.get_id_from_label("Keanu Reeves"), "r": acted,
            "b": g.get_id_from_label("matrix")}


def run(g, binding, expr, params=None, label_key="name"):
    """The value of an expression over `(a)-[r]->(b)`."""
    text = f"MATCH (a)-[r]->(b) WHERE {expr}"
    query = parse_query(text)
    evaluator = Evaluator(text, query.variables, params, GraphView(g._graph, label_key))
    return evaluator.compile(query.clauses[0].where)(binding)


def fails(g, binding, expr, message, params=None):
    with pytest.raises(ValueError, match=r"^Cypher: " + message):
        run(g, binding, expr, params)


def same(a, b):
    """Equal, and of the same type (so 1.0 isn't 1), with NaN equal to itself."""
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a):
        return math.isnan(b)
    return type(a) is type(b) and a == b


# =============================================================================
# Nodes, relationships and maps
# =============================================================================


class TestProperties:
    def test_node(self, g, binding):
        # `name` is the label from_cypher() moved it to, and `type` holds the labels
        assert run(g, binding, "properties(a)") == {
            "name": "Keanu Reeves", "born": 1964, "height": "1.86",
        }
        assert run(g, binding, "keys(b)") == ["name", "title", "released", "rating"]

    def test_without_label_key(self, g, binding):
        assert "name" not in run(g, binding, "properties(a)", label_key=None)

    def test_name_attribute_wins(self, binding):
        graph = ec.Graph().add_node("x", name="Ann", type="Person")
        assert run(graph, {"a": graph.get_id_from_label("x")}, "properties(a)") == {"name": "Ann"}

    def test_relationship(self, g, binding):
        # the weight, but not the `rel` that holds the type
        assert run(g, binding, "properties(r)") == {"roles": ["Neo"], "weight": 2}
        assert run(g, binding, "keys(r)") == ["weight", "roles"]

    def test_edge_weight_first(self):
        graph = (ec.Graph(directed=True).add_nodes(["x", "y"])
                 .add_edge("x", "y", weight=1.5, rel="R", since=2020))
        [r] = graph.get_edge_ids(limit=None)
        assert run(graph, {"r": r}, "properties(r)") == {
            "weight": 1.5, "since": 2020,
        }

    def test_type_that_isnt_labels_is_a_property(self):
        graph = ec.Graph().add_node("x", type=3)
        found = run(graph, {"a": graph.get_id_from_label("x")}, "properties(a)")
        assert found == {"name": "x", "type": 3}

    def test_maps(self, g, binding):
        assert run(g, binding, "properties($m)", {"m": {"k": 1}}) == {"k": 1}
        assert run(g, binding, "keys($m)", {"m": {"k": 1, "j": None}}) == ["k", "j"]
        assert run(g, binding, "properties(a).born") == 1964

    @pytest.mark.parametrize("expr, message", [
        ("properties(a.born)", r"properties\(\) can't take 1964"),
        ("keys('x')", r"keys\(\) can't take 'x'"),
    ])
    def test_errors(self, g, binding, expr, message):
        fails(g, binding, expr, message)


class TestStartAndEndNode:
    def test_nodes(self, g, binding):
        assert run(g, binding, "startNode(r)") == NodeRef(binding["a"])
        assert run(g, binding, "endNode(r) = b") is True
        assert run(g, binding, "startNode(r).born") == 1964

    def test_stored_direction_of_an_undirected_edge(self):
        graph = ec.Graph().add_nodes(["x", "y"]).add_edge("x", "y")
        [r] = graph.get_edge_ids(limit=None)
        assert run(graph, {"r": r}, "startNode(r)") == NodeRef(graph.get_id_from_label("x"))

    def test_errors(self, g, binding):
        fails(g, binding, "startNode(a)", r"startNode\(\) can't take a node")
        fails(g, binding, "endNode([r])", r"endNode\(\) can't take a list of relationships")

    def test_in_a_later_pattern(self, g):
        df = g.match("MATCH ()-[r]->() WITH startNode(r) AS s MATCH (s)-->(m) "
                     "RETURN s.name AS s, m.title AS m")
        assert df.rows() == [("Keanu Reeves", "The Matrix")]


class TestLists:
    @pytest.mark.parametrize("expr, expected", [
        ("head([1, 2])", 1), ("last([1, 2])", 2), ("head([])", None), ("last([])", None),
        ("head([null, 1])", None), ("last(r.roles)", "Neo"),
        ("range(1, 4)", [1, 2, 3, 4]), ("range(0, 6, 2)", [0, 2, 4, 6]),
        ("range(0, 5, 2)", [0, 2, 4]), ("range(3, 1, -1)", [3, 2, 1]), ("range(3, 1)", []),
        ("range(1, 1)", [1]), ("range(1, null)", None),
    ])
    def test_values(self, g, binding, expr, expected):
        assert run(g, binding, expr) == expected

    @pytest.mark.parametrize("expr, message", [
        ("head('ab')", r"head\(\) can't take 'ab'"),
        ("last(1)", r"last\(\) can't take 1"),
        ("range(0, 3, 0)", r"range\(\) needs a step other than 0"),
        ("range(0, 2.5)", r"range\(\) needs whole numbers, not 2.5"),
        ("range(0, true)", r"range\(\) needs whole numbers, not true"),
        ("range(1)", r"range\(\) takes two or three arguments, not 1"),
    ])
    def test_errors(self, g, binding, expr, message):
        fails(g, binding, expr, message)


class TestCoalesce:
    @pytest.mark.parametrize("expr, expected", [
        ("coalesce(a.nick, a.name)", "Keanu Reeves"), ("coalesce(null, null)", None),
        ("coalesce(a.born)", 1964), ("coalesce(null, 0, 1)", 0),
    ])
    def test_values(self, g, binding, expr, expected):
        assert run(g, binding, expr) == expected

    def test_needs_an_argument(self, g, binding):
        fails(g, binding, "coalesce()", r"coalesce\(\) takes at least one argument, not 0")

    def test_of_an_aggregation(self, g):
        assert g.match("MATCH (n:Person) RETURN coalesce(sum(n.nick), 0) AS s").item() == 0


# =============================================================================
# Conversions
# =============================================================================


class TestConversions:
    @pytest.mark.parametrize("expr, expected", [
        ("toFloat(1)", 1.0), ("toFloat(2.5)", 2.5), ("toFloat('2.5')", 2.5),
        ("toFloat(' -1e3 ')", -1000.0), ("toFloat('.5')", 0.5), ("toFloat('5.')", 5.0),
        ("toFloat('NaN')", math.nan), ("toFloat('-Infinity')", -math.inf),
        ("toFloat('1,5')", None), ("toFloat('one')", None), ("toFloat('')", None),
        ("toFloat('inf')", None), ("toFloat(a.height)", 1.86),
        ("toInteger(2.9)", 2), ("toInteger(-2.9)", -2), ("toInteger('42')", 42),
        ("toInteger(' 7 ')", 7), ("toInteger('2.9')", 2), ("toInteger('1e3')", 1000),
        ("toInteger('x')", None), ("toInteger(true)", 1), ("toInteger(false)", 0),
        ("toInteger(5)", 5), ("toInteger('NaN')", None),
        ("toInteger('99999999999999999999')", None), ("toInteger(1e300)", None),
        ("toString(1964)", "1964"), ("toString('x')", "x"), ("toString(true)", "true"),
        ("toString(false)", "false"), ("toString(2.5)", "2.5"), ("toString(3.0)", "3.0"),
        ("toString(0.001)", "0.001"), ("toString(0.0001)", "1.0E-4"),
        ("toString(1234567.0)", "1234567.0"), ("toString(1e7)", "1.0E7"),
        ("toString(-12345678.9)", "-1.23456789E7"), ("toString(0.0)", "0.0"),
        ("toString(-0.0)", "-0.0"), ("toString(1.5e300)", "1.5E300"),
        ("toString(toFloat('NaN'))", "NaN"), ("toString(toFloat('Infinity'))", "Infinity"),
    ])
    def test_values(self, g, binding, expr, expected):
        assert same(run(g, binding, expr), expected)

    @pytest.mark.parametrize("expr", ["toFloat(null)", "toInteger(a.nick)", "toString(a.x)"])
    def test_null(self, g, binding, expr):
        assert run(g, binding, expr) is None

    def test_numpy_numbers(self, g, binding):
        import numpy as np

        assert same(run(g, binding, "toString($x)", {"x": np.float32(0.5)}), "0.5")
        assert same(run(g, binding, "toInteger($x)", {"x": np.int64(3)}), 3)

    @pytest.mark.parametrize("expr, message", [
        ("toFloat(true)", r"toFloat\(\) can't take true"),
        ("toFloat([1])", r"toFloat\(\) can't take \[1\]"),
        ("toInteger(a)", r"toInteger\(\) can't take a node"),
        ("toString([1])", r"toString\(\) can't take \[1\]"),
    ])
    def test_errors(self, g, binding, expr, message):
        fails(g, binding, expr, message)

    def test_too_large_for_a_float(self, g, binding):
        fails(g, binding, "toFloat($x)", r"toFloat\(\) can't take 1000+\.\.\., which is too "
                                         r"large for a float", {"x": 10**400})


# =============================================================================
# Strings
# =============================================================================


class TestStrings:
    @pytest.mark.parametrize("expr, expected", [
        ("split(a.name, ' ')", ["Keanu", "Reeves"]),
        ("split('a,b,,c,', ',')", ["a", "b", "", "c", ""]), ("split('abc', 'x')", ["abc"]),
        ("split('', ',')", [""]), ("split('abc', '')", ["a", "b", "c"]),
        ("split('a-b_c', ['-', '_'])", ["a", "b", "c"]),
        ("split('a--b-c', ['-', '--'])", ["a", "b", "c"]), ("split('a.b', '.')", ["a", "b"]),
        ("split('ab', [])", ["ab"]), ("split('ab', ['', ''])", ["a", "b"]),
        ("substring('hello', 1)", "ello"), ("substring('hello', 1, 3)", "ell"),
        ("substring('hello', 0, 0)", ""), ("substring('hello', 9)", ""),
        ("substring('hello', 3, 9)", "lo"),
        ("left('hello', 2)", "he"), ("left('hello', 0)", ""), ("left('hi', 5)", "hi"),
        ("right('hello', 2)", "lo"), ("right('hello', 0)", ""), ("right('hi', 5)", "hi"),
        ("substring(a.nick, 1)", None), ("substring('abc', null)", None),
        ("left('abc', null)", None), ("split('abc', null)", None),
    ])
    def test_values(self, g, binding, expr, expected):
        assert run(g, binding, expr) == expected

    @pytest.mark.parametrize("expr, message", [
        ("split(1, ',')", r"split\(\) can't take 1"),
        ("split('a', 1)", r"split\(\) needs the delimiter to be a string or a list of strings, "
                          r"not 1"),
        ("split('a', ['x', 1])", r"split\(\) needs the delimiter to be a string"),
        ("substring('abc', -1)", r"substring\(\) needs the start to be a whole number 0 or more, "
                                 r"not -1"),
        ("substring('abc', 0, -1)", r"substring\(\) needs the length to be a whole number"),
        ("substring('abc', 1.5)", r"substring\(\) needs the start to be a whole number"),
        ("left('abc', -1)", r"left\(\) needs the length to be a whole number 0 or more"),
        ("right(1, 1)", r"right\(\) can't take 1"),
        ("substring('abc')", r"substring\(\) takes two or three arguments, not 1"),
        ("left('abc')", r"left\(\) takes two arguments, not 1"),
    ])
    def test_errors(self, g, binding, expr, message):
        fails(g, binding, expr, message)


# =============================================================================
# Numbers
# =============================================================================


class TestNumbers:
    @pytest.mark.parametrize("expr, expected", [
        ("abs(-3)", 3), ("abs(-2.5)", 2.5), ("abs(a.born)", 1964),
        ("floor(2.7)", 2.0), ("floor(-2.1)", -3.0), ("floor(3)", 3.0), ("ceil(2.1)", 3.0),
        ("ceil(-2.7)", -2.0), ("ceil(3)", 3.0),
        ("floor(toFloat('Infinity'))", math.inf), ("ceil(toFloat('NaN'))", math.nan),
        ("sqrt(16)", 4.0), ("sqrt(2.25)", 1.5), ("sqrt(-1)", math.nan),
        ("round(2.5)", 3.0), ("round(-2.5)", -2.0), ("round(2.4)", 2.0), ("round(-2.6)", -3.0),
        ("round(3)", 3.0), ("round(0.49999999999999994)", 0.0),
        ("round(2.345, 2)", 2.35), ("round(-2.345, 2)", -2.35), ("round(1.005, 2)", 1.01),
        ("round(8.7, 0)", 9.0), ("round(1234.5, -2)", 1200.0), ("round(1250, -2)", 1300.0),
        ("round(2.5, 0, 'HALF_EVEN')", 2.0), ("round(2.5, 0, 'half_down')", 2.0),
        ("round(2.1, 0, 'UP')", 3.0), ("round(-2.1, 0, 'UP')", -3.0),
        ("round(2.9, 0, 'DOWN')", 2.0), ("round(-2.1, 0, 'CEILING')", -2.0),
        ("round(2.1, 0, 'FLOOR')", 2.0), ("round(2.5, 0, 'HALF_UP')", 3.0),
        ("round(1.0, 500)", 1.0), ("round(toFloat('Infinity'), 2)", math.inf),
    ])
    def test_values(self, g, binding, expr, expected):
        assert same(run(g, binding, expr), expected)

    @pytest.mark.parametrize("expr", ["abs(a.nick)", "round(null, 2)", "round(2.5, null)",
                                      "round(2.5, 1, null)", "sqrt(a.x)"])
    def test_null(self, g, binding, expr):
        assert run(g, binding, expr) is None

    @pytest.mark.parametrize("expr, message", [
        ("abs('3')", r"abs\(\) can't take '3'"),
        ("floor(true)", r"floor\(\) can't take true"),
        ("sqrt(a)", r"sqrt\(\) can't take a node"),
        ("round(2.5, 1.5)", r"round\(\) needs the precision to be a whole number, not 1.5"),
        ("round(2.5, 0, 'NEAREST')", r"round\(\) needs the rounding mode to be one of 'UP', "
                                     r"'DOWN', 'CEILING', 'FLOOR', 'HALF_UP', 'HALF_DOWN' or "
                                     r"'HALF_EVEN', not 'NEAREST'"),
        ("round(2.5, 0, 1)", r"round\(\) needs the rounding mode to be one of"),
        ("round(1, 2, 'UP', 4)", r"round\(\) takes one to three arguments, not 4"),
        ("abs()", r"abs\(\) takes one argument, not 0"),
    ])
    def test_errors(self, g, binding, expr, message):
        fails(g, binding, expr, message)


# =============================================================================
# Aggregating functions
# =============================================================================


@pytest.fixture(scope="module")
def scores():
    """Five nodes with scores 1, 2, 3, 4 and 10, one with a null score, and one with a name."""
    graph = ec.Graph()
    for k, score in enumerate([4, 1, 10, 3, 2, None]):
        graph.add_node(f"n{k}", type="S", score=score, grade="ab"[k % 2])
    return graph.add_node("odd", type="T", score="x")


def aggregate(graph, call, params=None):
    return graph.match(f"MATCH (n:S) RETURN {call} AS x", params=params).item()


class TestAggregates:
    @pytest.mark.parametrize("call, expected", [
        ("stDev(n.score)", math.sqrt(12.5)), ("stDevP(n.score)", math.sqrt(10.0)),
        ("stdev(DISTINCT n.score)", math.sqrt(12.5)),
        ("percentileCont(n.score, 0.5)", 3.0), ("percentileCont(n.score, 0.9)", 7.6),
        ("percentileCont(n.score, 0)", 1.0), ("percentileCont(n.score, 1)", 10.0),
        ("percentileCont(n.score, 0.3)", 2.2),
        ("percentileDisc(n.score, 0.5)", 3), ("percentileDisc(n.score, 0.9)", 10),
        ("percentileDisc(n.score, 0)", 1), ("percentileDisc(n.score, 1)", 10),
        ("percentileDisc(n.score, 0.4)", 2), ("percentileDisc(n.score, 0.41)", 3),
        ("percentileDisc(toFloat(n.score), 0.5)", 3.0),
    ])
    def test_values(self, scores, call, expected):
        value = aggregate(scores, call)
        assert type(value) is type(expected) and value == pytest.approx(expected)

    @pytest.mark.parametrize("call, expected", [
        ("stDev(n.nope)", 0.0), ("stDevP(n.nope)", 0.0), ("percentileCont(n.nope, 0.5)", None),
        ("percentileDisc(n.nope, 0.5)", None),
    ])
    def test_without_values(self, scores, call, expected):
        with pytest.warns(ec.CypherSchemaWarning):
            assert aggregate(scores, call) == expected

    def test_one_value(self):
        graph = ec.Graph().add_node("a", type="S", score=5)
        assert aggregate(graph, "stDev(n.score)") == 0.0
        assert aggregate(graph, "stDevP(n.score)") == 0.0
        assert aggregate(graph, "percentileCont(n.score, 0.3)") == 5.0
        assert aggregate(graph, "percentileDisc(n.score, 0.3)") == 5

    def test_by_group(self, scores):
        df = scores.match("MATCH (n:S) RETURN n.grade AS g, percentileCont(n.score, 0.5) AS p, "
                          "stDev(n.score) AS s ORDER BY g")
        assert df.schema == {"g": pl.String, "p": pl.Float64, "s": pl.Float64}
        assert df["p"].to_list() == [4.0, 2.0]
        assert df["s"].to_list() == pytest.approx([math.sqrt(52 / 3), math.sqrt(2)])

    def test_percentile_parameter(self, scores):
        assert aggregate(scores, "percentileCont(n.score, $p)", {"p": 0.5}) == 3.0

    def test_column_kinds(self, scores):
        df = scores.match("MATCH (n:S) RETURN percentileDisc(n.score, 0.5) AS i, "
                          "percentileDisc(toFloat(n.score), 0.5) AS f, "
                          "percentileCont(n.score, 0.5) AS c, stDevP(n.score) AS s")
        assert df.schema == {"i": pl.Int64, "f": pl.Float64, "c": pl.Float64, "s": pl.Float64}

    @pytest.mark.parametrize("call, message", [
        ("percentileCont(n.score, 1.5)", r"percentileCont\(\) needs a percentile from 0.0 to "
                                         r"1.0, not 1.5"),
        ("percentileDisc(n.score, -0.1)", r"percentileDisc\(\) needs a percentile"),
        ("percentileCont(n.score, '0.5')", r"percentileCont\(\) needs a percentile from 0.0 to "
                                           r"1.0, not '0.5'"),
        ("percentileCont(n.score, null)", r"percentileCont\(\) needs a percentile from 0.0 to "
                                          r"1.0, not None"),
        ("percentileCont(n.score)", r"percentileCont\(\) takes two arguments, the values and a "
                                    r"percentile from 0.0 to 1.0"),
        ("percentileCont(n.score, 0.5, 1)", r"percentileCont\(\) takes two arguments"),
        ("percentileDisc()", r"percentileDisc\(\) takes two arguments"),
        ("stDev(n.score, 1)", r"stDev\(\) takes one argument"),
        ("percentileCont(n.score, n.score)", r"the percentile of percentileCont\(\) is the same "
                                             r"for every row, so it can't read the variable `n`; "
                                             r"give a number or a parameter \(line 1, column 44\)"),
        ("stDev(n.grade)", r"stDev\(\) needs numbers, not 'a'"),
        ("percentileDisc(n.grade, 0.5)", r"percentileDisc\(\) needs numbers"),
    ])
    def test_errors(self, scores, call, message):
        with pytest.raises(ValueError, match=r"^Cypher: " + message):
            aggregate(scores, call)

    def test_percentile_error_without_matches(self):
        # the percentile is checked when the query is set up, so it fails without matches too
        with pytest.raises(ValueError, match="needs a percentile"):
            ec.Graph().match("MATCH (n) RETURN percentileCont(n.x, 2) AS p")

    def test_only_where_aggregation_is(self, scores):
        with pytest.raises(ValueError, match=r"stDev\(\) is an aggregating function"):
            scores.match("MATCH (n) WHERE stDev(n.score) > 1 RETURN n")


# =============================================================================
# Columns
# =============================================================================


class TestColumns:
    def test_dtypes(self, g):
        df = g.match(
            "MATCH (a:Person)-[r]->(m) RETURN toFloat(a.height) AS f, toInteger(a.height) AS i, "
            "toString(a.born) AS s, split(a.name, ' ') AS parts, substring(a.name, 0, 5) AS sub, "
            "left(a.name, 1) AS l, right(a.name, 1) AS rt, floor(m.rating) AS fl, "
            "ceil(m.rating) AS c, round(m.rating) AS ro, sqrt(m.rating) AS sq, keys(a) AS k, "
            "startNode(r) AS start, endNode(r) AS end, abs(a.born) AS ab, head(r.roles) AS h"
        )
        assert df.schema == {
            "f": pl.Float64, "i": pl.Int64, "s": pl.String, "parts": pl.List(pl.String),
            "sub": pl.String, "l": pl.String, "rt": pl.String, "fl": pl.Float64,
            "c": pl.Float64, "ro": pl.Float64, "sq": pl.Float64, "k": pl.List(pl.String),
            "start": pl.Int64, "end": pl.Int64, "ab": pl.Int64, "h": pl.String,
        }
        assert df.row(0)[:9] == (1.86, 1, "1964", ["Keanu", "Reeves"], "Keanu", "K", "s", 8.0,
                                 9.0)

    def test_nodes_with_use_labels(self, g):
        df = g.match("MATCH ()-[r]->() RETURN startNode(r) AS s, endNode(r) AS e",
                     use_labels=True)
        assert df.rows() == [("Keanu Reeves", "matrix")]

    def test_head_of_nodes_is_a_node(self, g):
        df = g.match("MATCH (a)-->(b) WITH head(collect(b)) AS first MATCH (first)<--(x) "
                     "RETURN x.name AS x")
        assert df.rows() == [("Keanu Reeves",)]

    def test_properties_struct(self, g):
        df = g.match("MATCH (n) RETURN properties(n) AS p ORDER BY n.name")
        assert df.schema["p"] == pl.Struct({
            "name": pl.String, "born": pl.Int64, "height": pl.String, "title": pl.String,
            "released": pl.Int64, "rating": pl.Float64,
        })
        assert df["p"].to_list()[1] == {"name": "matrix", "born": None, "height": None,
                                        "title": "The Matrix", "released": 1999, "rating": 8.7}

    def test_struct_has_keys_beyond_the_first_100_rows(self):
        graph = ec.Graph()
        for k in range(150):
            graph.add_node(f"n{k}", k=k)
        graph.add_node("late", k=1, late="here")
        df = graph.match("MATCH (n) RETURN properties(n) AS p")
        assert "late" in df.schema["p"].to_schema()
        assert df["p"].struct.field("late").drop_nulls().to_list() == ["here"]

    def test_list_of_maps(self):
        graph = ec.Graph()
        for k in range(150):
            graph.add_node(f"n{k}", type="T", k=k)
        graph.add_node("late", type="T", late=1.5)
        df = graph.match("MATCH (n:T) RETURN collect(properties(n)) AS ps")
        assert df.schema["ps"] == pl.List(pl.Struct({"name": pl.String, "k": pl.Int64,
                                                     "late": pl.Float64}))
        assert df["ps"][0].to_list()[-1] == {"name": "late", "k": None, "late": 1.5}

    def test_maps_that_cant_be_a_struct(self):
        graph = ec.Graph().add_node("a", x=1).add_node("b", x="one")
        df = graph.match("MATCH (n) RETURN properties(n) AS p")
        assert df.schema["p"] == pl.Object
        assert df["p"].to_list() == [{"name": "a", "x": 1}, {"name": "b", "x": "one"}]

    def test_null_maps(self, g):
        df = g.match("MATCH (n) OPTIONAL MATCH (n)-[r]->() RETURN properties(r) AS p "
                     "ORDER BY n.name")
        assert df["p"].to_list() == [{"roles": ["Neo"], "weight": 2}, None]

    def test_empty_maps(self):
        df = ec.Graph().add_node("a").match("MATCH (n) RETURN properties(n) AS p",
                                            label_key=None)
        assert df.schema["p"] == pl.Struct({}) and df["p"].to_list() == [{}]

    def test_node_df_dict_attributes(self):
        # get_node_df() builds dict attributes the same way, so later keys are kept there too
        graph = ec.Graph()
        for k in range(150):
            graph.add_node(f"n{k}", meta={"k": k})
        graph.add_node("late", meta={"k": 0, "late": True})
        meta = graph.get_node_df()["meta"]
        assert meta.dtype == pl.Struct({"k": pl.Int64, "late": pl.Boolean})


# =============================================================================
# Both engines
# =============================================================================


@pytest.mark.parametrize("text", [
    "MATCH (a)-[r]->(b) RETURN properties(a) AS p, keys(r) AS k, startNode(r) AS s",
    "MATCH (a)-[r]->(b) WHERE toFloat(a.height) > 1.5 AND left(a.name, 1) = 'K' RETURN b",
    "MATCH (a)-[r]->(b) WHERE abs(b.rating) > 8 RETURN round(b.rating, 0) AS x, "
    "split(a.name, ' ') AS y",
    "MATCH (a)-[r]->(b) WITH endNode(r) AS e MATCH (e)<--(x) RETURN x",
    "MATCH (n) RETURN stDev(n.born) AS s, percentileCont(n.released, 0.5) AS p, "
    "percentileDisc(n.born, 1) AS d",
])
def test_engines_agree(g, text):
    query = parse_query(text)
    tables = []
    for engine in ("rust", "python"):
        projection = Projection(query, Matcher(query, text, g._graph, engine=engine))
        tables.append(projection.table(None, False))
    assert tables[0] == tables[1]
