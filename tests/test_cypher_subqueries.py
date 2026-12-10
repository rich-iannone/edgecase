"""Tests for patterns and subqueries in Cypher expressions: `WHERE (a)-->(b)`, `exists((a)-->())`,
and `COUNT { }`, `EXISTS { }` and `COLLECT { }`, with their parsing, scoping, values, caching and
schema check."""

import math
import warnings

import edgecase as ec
import pytest
from edgecase.cypher import (
    Matcher,
    Projection,
    Subquery,
    Var,
    _as_shortest,
    _input_key,
    parse_query,
    walk,
)

GRAPH = """
CREATE (ann:Person {name: 'Ann', age: 30})-[:KNOWS]->(bob:Person {name: 'Bob', age: 40}),
       (bob)-[:KNOWS]->(cy:Person {name: 'Cy'}),
       (ann)-[:WROTE]->(x:Book {title: 'X'}),
       (bob)-[:WROTE]->(y:Book {title: 'Y'}),
       (cy)-[:WROTE]->(x),
       (di:Person {name: 'Di', age: 30})
"""


@pytest.fixture(scope="module")
def g():
    return ec.from_cypher(GRAPH)


def table(g, text, params=None, distinct_nodes=False):
    """The rows of `text`, with nodes as their labels, from both engines, which must give the
    same ones (or raise the same error)."""
    query = parse_query(text)
    found = []
    for engine in ("rust", "python"):
        try:
            matcher = Matcher(query, text, g._graph, params, distinct_nodes=distinct_nodes,
                              engine=engine)
            cells, _ = Projection(query, matcher).table(None, True)
            found.append(list(zip(*cells)))
        except ValueError as e:
            found.append(e)
    rust, python = found
    if isinstance(rust, Exception) or isinstance(python, Exception):
        assert str(rust) == str(python), (rust, python)
        raise rust
    assert rust == python, text
    return rust


def names(g, text, params=None, distinct_nodes=False):
    """The first column of `text`, from both engines."""
    return [row[0] for row in table(g, text, params, distinct_nodes)]


def subqueries(text):
    """The subqueries of a parsed query's first WHERE."""
    where = parse_query(text).parts[0].clauses[0].where
    return [e for e in walk(where) if isinstance(e, Subquery)]


def fails(g, text, message):
    with pytest.raises(ValueError, match=r"^Cypher: " + message):
        g.match(text)


# =============================================================================
# Parsing
# =============================================================================


class TestParsing:
    def test_pattern(self):
        [sub] = subqueries("MATCH (a) WHERE (a)-[:KNOWS]->(b) RETURN a")
        assert sub.form == "pattern"
        assert sub.imports == [Var("a")]
        assert sub.names == {"a", "b"}

    def test_forms(self):
        text = ("MATCH (a) WHERE exists((a)-->()) AND COUNT { (a)--() } > 1 "
                "AND EXISTS { MATCH (a)-->(b) WHERE b.x = 1 } "
                "AND size(COLLECT { MATCH (a)-->(b) RETURN b.x }) > 0 RETURN a")
        assert [s.form for s in subqueries(text)] == ["exists", "count", "exists", "collect"]

    def test_inner_patterns_are_subqueries_of_their_own(self):
        # `(b)-->()` in the EXISTS's WHERE is a pattern inside it
        [outer] = subqueries("MATCH (a) WHERE EXISTS { MATCH (a)-->(b) WHERE (b)-->() }")
        [inner] = [e for e in walk(outer.query.clauses[0].where) if isinstance(e, Subquery)]
        assert (outer.form, inner.form) == ("exists", "pattern")
        assert outer.imports == [Var("a")]
        assert inner.imports == [Var("b")]

    def test_keywords_in_any_case(self):
        assert [s.form for s in subqueries(
            "MATCH (a) WHERE count { (a)-->() } > 0 AND exists { (a)-->() } RETURN a"
        )] == ["count", "exists"]

    def test_count_and_collect_are_still_aggregations(self, g):
        assert table(g, "MATCH (p:Person) RETURN count(p), collect(p.name)") == [
            (4, ["Ann", "Bob", "Cy", "Di"])
        ]

    def test_parentheses_arent_patterns(self, g):
        assert subqueries("MATCH (a) WHERE (a.age) = 30 AND (a:Person) AND (a) = (a)") == []
        assert names(g, "MATCH (a) WHERE (a.age) = 30 AND (a:Person) RETURN a.name") == [
            "Ann", "Di"
        ]

    @pytest.mark.parametrize("pattern", [
        "(a)<--(b)", "(a)--()", "(a)-[:KNOWS*1..2]->()", "(:Person)-->(a)",
        "(a {age: 30})-[{x: 1}]-()", "(a:Person|Book)<-[:KNOWS|WROTE]-(:Person)",
    ])
    def test_kinds_of_pattern(self, pattern):
        [sub] = subqueries(f"MATCH (a) WHERE {pattern} RETURN a")
        assert sub.form == "pattern"

    def test_a_label_test_after_a_pattern(self):
        [sub] = subqueries("MATCH (a) WHERE (a)-->(b:Book) AND a:Person RETURN a")
        assert sub.names == {"a", "b"}


# =============================================================================
# Variables
# =============================================================================


class TestVariables:
    def test_new_variables_are_local(self, g):
        # `b` is a new variable in each pattern, so each may match a different node
        assert names(
            g, "MATCH (a:Person) WHERE (a)-[:KNOWS]->(b) AND (a)-[:WROTE]->(b) RETURN a.name"
        ) == ["Ann", "Bob"]

    @pytest.mark.parametrize("text", [
        "MATCH (a) WHERE (a)-->(b) RETURN b",
        "MATCH (a) WHERE EXISTS { MATCH (a)-->(b) } RETURN b",
        "MATCH (a) WHERE (a)-[r]->() AND r.x = 1 RETURN a",
        "MATCH (a) RETURN COUNT { (a)-->(b) } AS n, b",
    ])
    def test_a_local_variable_isnt_defined_outside(self, g, text):
        fails(g, text, r"the variable `\w` isn't defined .*; a new variable in a pattern or "
                       r"subquery in an expression, as `\w` is, is only defined inside it")

    def test_outer_variables_of_each_kind(self, g):
        text = ("MATCH w = (a:Person)-[r:WROTE]->(b) WITH a, r, w, b.title AS title "
                "WHERE EXISTS { MATCH (c)-[s]->(d) WHERE s = r AND c IN nodes(w) "
                "AND d.title = title } RETURN a.name")
        assert names(g, text) == ["Ann", "Bob", "Cy"]

    def test_a_relationship_list(self, g):
        text = ("MATCH (a:Person)-[rs:KNOWS*1..2]->(b) "
                "WHERE EXISTS { MATCH ()-[s]->(b) WHERE s IN rs } "
                "RETURN a.name, b.name")
        assert table(g, text) == [("Ann", "Bob"), ("Ann", "Cy"), ("Bob", "Cy")]

    def test_later_inner_parts_see_only_what_with_carries(self, g):
        fails(g, "MATCH (a) WHERE EXISTS { MATCH (a)-->(b) WITH b MATCH (b)-->(c) "
                 "WHERE c = a } RETURN a",
              r"the variable `a` isn't carried over by the WITH before it")
        text = ("MATCH (a:Person) WHERE EXISTS { MATCH (a)-->(b) WITH a, b MATCH (b)-->(c) "
                "WHERE c <> a } RETURN a.name")
        assert names(g, text) == ["Ann", "Bob"]

    def test_order_by_reads_variables_not_columns(self, g):
        assert names(g, "MATCH (a:Person) RETURN a.name ORDER BY COUNT { (a)-->() } DESC, "
                        "a.name") == ["Ann", "Bob", "Cy", "Di"]
        # a column that is the variable itself is fine
        assert names(g, "MATCH (a:Person) RETURN a ORDER BY COUNT { (a)-[:WROTE]->() }, "
                        "a.name") == ["Di", "Ann", "Bob", "Cy"]

    @pytest.mark.parametrize("text", [
        "MATCH (a) RETURN a.name AS a ORDER BY COUNT { (a)-->() }",
        "MATCH (a) RETURN a.name AS b ORDER BY COUNT { (b)-->() }",
        "MATCH (a) WITH a.name AS a ORDER BY COUNT { (a)-->() } RETURN a",
    ])
    def test_order_by_a_subquery_that_names_a_column(self, g, text):
        fails(g, text, r"a subquery in ORDER BY reads the variables of the query, not the "
                       r"columns of (RETURN|WITH), and `\w` is a column; sort by the column, or "
                       r"name it differently")

    def test_after_an_aggregation(self, g):
        fails(g, "MATCH (a) RETURN a.name, count(*) AS n ORDER BY COUNT { (a)-->() }",
              r"after an aggregation, ORDER BY can only use the returned columns, and `a` "
              r"isn't one")


# =============================================================================
# Values
# =============================================================================


class TestPatterns:
    def test_where(self, g):
        assert names(g, "MATCH (p:Person) WHERE (p)-[:KNOWS]->() RETURN p.name") == [
            "Ann", "Bob"
        ]

    def test_not(self, g):
        assert names(g, "MATCH (p:Person) WHERE NOT (p)-->() RETURN p.name") == ["Di"]

    def test_anonymous_start(self, g):
        assert names(g, "MATCH (p:Person) WHERE NOT ()-[:KNOWS]->(p) RETURN p.name") == [
            "Ann", "Di"
        ]

    def test_between_two_variables(self, g):
        text = ("MATCH (a:Person), (b:Person) WHERE a <> b AND NOT (a)--(b) "
                "RETURN a.name, b.name ORDER BY a.name, b.name")
        assert table(g, text)[:3] == [("Ann", "Cy"), ("Ann", "Di"), ("Bob", "Di")]

    def test_properties_and_labels(self, g):
        assert names(g, "MATCH (p:Person) WHERE (p)-[:WROTE]->(:Book {title: 'X'}) "
                        "RETURN p.name") == ["Ann", "Cy"]

    def test_parameters(self, g):
        assert names(g, "MATCH (p:Person) WHERE (p)-->({title: $t}) RETURN p.name",
                     {"t": "Y"}) == ["Bob"]

    def test_as_a_value(self, g):
        assert table(g, "MATCH (p:Person) RETURN p.name, (p)-[:WROTE]->() AS w, "
                        "exists((p)<-[:KNOWS]-()) AS known") == [
            ("Ann", True, False), ("Bob", True, True), ("Cy", True, True), ("Di", False, False),
        ]

    def test_variable_length(self, g):
        assert names(g, "MATCH (p:Person) WHERE (p)-[:KNOWS*2]->() RETURN p.name") == ["Ann"]

    def test_outer_and_inner_relationships_may_repeat(self, g):
        # the pattern finds the edge `r` itself
        assert len(table(g, "MATCH (a)-[r]->(b) WHERE (a)-->(b) RETURN r")) == 5

    def test_distinct_nodes_inside(self, g):
        # Ann, Bob, Cy and X make a cycle of four, which goes back to where it started, and
        # distinct_nodes rules that out; Ann's and Cy's other paths end at Y
        text = "MATCH (p:Person) RETURN p.name, COUNT { (p)--()--()--()--() } AS n"
        assert table(g, text) == [("Ann", 3), ("Bob", 2), ("Cy", 3), ("Di", 0)]
        assert table(g, text, distinct_nodes=True) == [("Ann", 1), ("Bob", 0), ("Cy", 1),
                                                       ("Di", 0)]

    def test_size_of_a_pattern(self, g):
        fails(g, "MATCH (a) RETURN size((a)-->())",
              r"size\(\) of a pattern isn't supported, since a pattern in an expression is "
              r"true or false; to count its matches, write COUNT \{ \(a\)-->\(\) \}")
        fails(g, "MATCH (a) RETURN length((a)-[*]->())", r"length\(\) of a pattern isn't")

    def test_exists_of_something_else(self, g):
        fails(g, "MATCH (a) WHERE exists(a) RETURN a",
              r"exists\(\) takes a property or a pattern, such as exists\(n.age\) or "
              r"exists\(\(n\)-->\(\)\)")


class TestCount:
    def test_return(self, g):
        assert table(g, "MATCH (p:Person) RETURN p.name, COUNT { (p)--() } AS n") == [
            ("Ann", 2), ("Bob", 3), ("Cy", 2), ("Di", 0),
        ]

    def test_with_and_where(self, g):
        text = ("MATCH (p:Person) WITH p, COUNT { (p)-->() } AS out WHERE out > 1 "
                "RETURN p.name, out")
        assert table(g, text) == [("Ann", 2), ("Bob", 2)]

    def test_in_where(self, g):
        assert names(g, "MATCH (p:Person) WHERE COUNT { (p)--(:Person) } = 1 "
                        "RETURN p.name") == ["Ann", "Cy"]

    def test_a_query(self, g):
        text = ("MATCH (p:Person) RETURN p.name, "
                "COUNT { MATCH (p)-->(q) RETURN DISTINCT labels(q) } AS kinds")
        assert table(g, text) == [("Ann", 2), ("Bob", 2), ("Cy", 1), ("Di", 0)]

    def test_optional_match_inside(self, g):
        text = ("MATCH (p:Person) RETURN p.name, "
                "COUNT { MATCH (p) OPTIONAL MATCH (p)-[:WROTE]->(b) RETURN b } AS n")
        assert table(g, text) == [("Ann", 1), ("Bob", 1), ("Cy", 1), ("Di", 1)]

    def test_aggregating_inside_and_out(self, g):
        assert table(g, "MATCH (p:Person) RETURN sum(COUNT { (p)-->() }) AS s") == [(5,)]
        text = "MATCH (p:Person) RETURN COUNT { MATCH (p)-->(b) RETURN count(b) } AS n"
        assert table(g, text) == [(1,)] * 4

    def test_needs_a_boolean_in_where(self, g):
        fails(g, "MATCH (a) WHERE COUNT { (a)-->() } RETURN a", r"WHERE needs true, false or null")

    def test_skip_and_limit(self, g):
        # a subquery in SKIP or LIMIT imports nothing
        assert names(g, "MATCH (p:Person) RETURN p.name SKIP COUNT { MATCH (b:Book) } "
                        "LIMIT 1") == ["Cy"]


class TestExists:
    def test_match_where(self, g):
        text = ("MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:KNOWS]->(q) WHERE q.name = 'Cy' } "
                "RETURN p.name")
        assert names(g, text) == ["Bob"]

    def test_patterns_and_where(self, g):
        text = ("MATCH (p:Person) WHERE EXISTS { (p)-->(b:Book), (q)-->(b) WHERE q <> p } "
                "RETURN p.name")
        assert names(g, text) == ["Ann", "Cy"]

    def test_ending_with_with(self, g):
        text = ("MATCH (p:Person) WHERE EXISTS { MATCH (p)-->(q) WITH q "
                "WHERE q.name STARTS WITH 'B' } RETURN p.name")
        assert names(g, text) == ["Ann"]

    def test_return_order_and_skip(self, g):
        # Cy has one row, which SKIP drops
        text = ("MATCH (p:Person) WHERE EXISTS { MATCH (p)-->(q) RETURN q.age AS age "
                "ORDER BY age SKIP 1 } RETURN p.name")
        assert names(g, text) == ["Ann", "Bob"]

    def test_nested(self, g):
        text = ("MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:KNOWS]->(q) "
                "WHERE EXISTS { MATCH (q)-[:WROTE]->(b) WHERE b.title = 'X' } } RETURN p.name")
        assert names(g, text) == ["Bob"]

    def test_outer_values_in_nested(self, g):
        # the inner one reads `p` from two levels up
        text = ("MATCH (p:Person) WHERE EXISTS { MATCH (p)-->(b:Book) "
                "WHERE COUNT { (q)-->(b) WHERE q <> p } > 0 } RETURN p.name")
        assert names(g, text) == ["Ann", "Cy"]

    def test_a_with_value(self, g):
        text = ("MATCH (p:Person) WITH p, p.age AS age "
                "WHERE EXISTS { MATCH (p)-->(q) WHERE q.age > age } RETURN p.name")
        assert names(g, text) == ["Ann"]

    @pytest.mark.parametrize("text, message", [
        ("MATCH (a) RETURN COUNT { ORDER BY a }",
         r"COUNT \{ \} holds a pattern, or a query that starts with MATCH, UNWIND, WITH, RETURN "
         r"or CALL, not 'ORDER'"),
        ("MATCH (a) RETURN EXISTS { a.x }",
         r"EXISTS \{ \} holds a pattern, or a query that starts with MATCH, UNWIND, WITH, "
         r"RETURN or CALL, not 'a'"),
        ("MATCH (a) RETURN COUNT { CREATE (x) }", r"CREATE isn't supported"),
        ("MATCH (a) WHERE EXISTS { (a)-->(b) RETURN b } RETURN a",
         r"expected ',', WHERE or '\}' to close the subquery, found 'RETURN'; a subquery with "
         r"more than patterns and a WHERE starts with MATCH"),
        ("MATCH (a) WHERE EXISTS { MATCH (a)-->(b) RETURN b",
         r"expected ORDER BY, SKIP, LIMIT or '\}' to close the subquery, but the text ended"),
        ("MATCH (a) WHERE EXISTS { (a)-->(b)",
         r"expected ',', WHERE or '\}' to close the subquery, but the text ended"),
        ("MATCH (a) WHERE EXISTS {", r"expected a pattern or MATCH in EXISTS \{ \}, but the "
                                     r"text ended"),
    ])
    def test_errors(self, g, text, message):
        fails(g, text, message)


class TestCollect:
    def test_property(self, g):
        text = "MATCH (p:Person) RETURN p.name, COLLECT { MATCH (p)-[:KNOWS]->(q) RETURN q.name }"
        assert table(g, text) == [("Ann", ["Bob"]), ("Bob", ["Cy"]), ("Cy", []), ("Di", [])]

    def test_nodes(self, g):
        text = "MATCH (p:Person) RETURN p.name, COLLECT { MATCH (p)-->(q) RETURN q } AS qs"
        assert table(g, text) == [
            ("Ann", ["Bob", "x"]), ("Bob", ["Cy", "y"]), ("Cy", ["x"]), ("Di", []),
        ]

    def test_keeps_nulls_and_order(self, g):
        text = ("MATCH (b:Book {title: 'X'}) "
                "RETURN COLLECT { MATCH (p)-->(b) RETURN p.age ORDER BY p.name DESC } AS ages")
        assert table(g, text) == [([None, 30],)]

    def test_distinct(self, g):
        text = "MATCH (b:Book) RETURN COLLECT { MATCH (p:Person) RETURN DISTINCT p.age } AS a"
        assert table(g, text) == [([30, 40, None],)] * 2

    def test_a_copy_each_time(self, g):
        [(first,), (second,)] = table(
            g, "MATCH (b:Book) RETURN COLLECT { MATCH (p:Person) RETURN p.name } AS xs")
        assert first == second and first is not second

    def test_needs_return(self, g):
        fails(g, "MATCH (a) RETURN COLLECT { (a)-->(b) }",
              r"COLLECT \{ \} gives a list of the values of one column, so it needs a RETURN, "
              r"as in COLLECT \{ MATCH \(a\)-->\(b\) RETURN b.name \}")

    def test_one_column(self, g):
        fails(g, "MATCH (a) RETURN COLLECT { MATCH (a)-->(b) RETURN a, b }",
              r"COLLECT \{ \} gives a list of the values of one column, but its RETURN has 2")


class TestNullImports:
    def test_false_zero_and_empty(self, g):
        # a pattern that uses a null node matches nothing, but a WHERE can test for it
        text = ("MATCH (p:Person) OPTIONAL MATCH (p)-[:WROTE]->(b) "
                "RETURN p.name, exists((b)<--()) AS e, COUNT { (b)--() } AS n, "
                "COLLECT { MATCH (b)--(x) RETURN x.name } AS xs, "
                "EXISTS { MATCH (x) WHERE b IS NULL } AS null_b")
        assert table(g, text)[-1] == ("Di", False, 0, [], True)


# =============================================================================
# Running
# =============================================================================


class TestCache:
    def test_once_per_set_of_imports(self, g, monkeypatch):
        runs = []
        restart = Matcher._restart
        monkeypatch.setattr(Matcher, "_restart",
                            lambda self, inputs: runs.append(inputs) or restart(self, inputs))
        for engine in ("rust", "python"):
            runs.clear()
            text = "MATCH (p:Person), (b:Book) WHERE (p)-[:WROTE]->() RETURN p, b"
            query = parse_query(text)
            matcher = Matcher(query, text, g._graph, engine=engine)
            assert len(matcher.rows()) == 6
            assert len(runs) == 4  # one per person, not per row

    def test_input_key(self):
        assert _input_key((1, 3), ["value", "node"]) == ((int, 1), 3)
        keys = [_input_key((v,), ["value"]) for v in (1, 1.0, True, None, "1")]
        assert len(set(keys)) == 5
        assert _input_key((math.nan,), ["value"]) is None
        assert _input_key(([1],), ["value"]) is None
        assert _input_key(({"a": 1},), ["value"]) is None


class TestAsShortest:
    def query(self, text):
        [sub] = subqueries(text)
        return sub.query

    def test_between_two_imported_nodes(self):
        for rel in ("-[*]->", "<-[:KNOWS*0..3]-", "-[*1..]-", "-[*..2 {x: 1}]-"):
            query = self.query(f"MATCH (a), (b) WHERE EXISTS {{ (a){rel}(b) }} RETURN a")
            assert _as_shortest(query).clauses[0].patterns[0].shortest == "one", rel

    @pytest.mark.parametrize("text", [
        "MATCH (a), (b) WHERE EXISTS { (a)-[*2..]->(b) } RETURN a",
        "MATCH (a), (b) WHERE EXISTS { (a)-[r*]->(b) } RETURN a",
        "MATCH (a), (b) WHERE EXISTS { p = (a)-[*]->(b) } RETURN a",
        "MATCH (a) WHERE EXISTS { (a)-[*]->(b) } RETURN a",
        "MATCH (a), (b) WHERE EXISTS { (a)-->(b) } RETURN a",
        "MATCH (a), (b) WHERE EXISTS { (a)-[*]->()-[*]->(b) } RETURN a",
        "MATCH (a), (b) WHERE EXISTS { (a)-[*]->(b), (b)-->() } RETURN a",
        "MATCH (a), (b) WHERE EXISTS { MATCH (a)-[*]->(b) MATCH (b)-->() } RETURN a",
    ])
    def test_otherwise_unchanged(self, text):
        query = self.query(text)
        assert _as_shortest(query) is query

    def test_the_same_answers(self, g):
        shortest = ("MATCH (a), (b) RETURN a, b, EXISTS { (a)-[:KNOWS*]->(b) } AS x, "
                    "exists((a)-[*..2]-(b)) AS y")
        walks = ("MATCH (a), (b) RETURN a, b, EXISTS { MATCH (a)-[:KNOWS*]->(b) RETURN 1 } AS x, "
                 "EXISTS { MATCH (a)-[*..2]-(b) RETURN 1 } AS y")
        assert table(g, shortest) == table(g, walks)
        assert sum(row[2] for row in table(g, shortest)) == 3


# =============================================================================
# The query methods and the schema check
# =============================================================================


class TestQueryMethods:
    def test_match(self, g):
        df = g.match("MATCH (p:Person) RETURN p.name, COLLECT { MATCH (p)-->(q) RETURN q } AS qs")
        assert df["qs"].to_list() == [
            [g.get_id_from_label(n) for n in labels] for labels in
            (["Bob", "x"], ["Cy", "y"], ["x"], [])
        ]
        assert str(df.schema["qs"]) == "List(Int64)"

    def test_kinds_of_columns(self, g):
        df = g.match("MATCH (p:Person) RETURN COUNT { (p)-->() } AS n, (p)-->() AS e, "
                     "COLLECT { MATCH (p)-->(q) RETURN q.name } AS s")
        assert [str(t) for t in df.schema.values()] == ["Int64", "Boolean", "List(String)"]
        empty = g.match("MATCH (p:Person) WHERE p.age > 50 RETURN COUNT { (p)-->() } AS n, "
                        "(p)-->() AS e")
        assert [str(t) for t in empty.schema.values()] == ["Int64", "Boolean"]

    def test_select_match_leaves_out_subquery_nodes(self):
        g = ec.from_cypher(GRAPH)
        g.select_match("MATCH (p:Person) WHERE (p)-[:WROTE]->(:Book {title: 'X'})")
        assert sorted(g.get_label_from_id(n) for n in g.get_selected_node_ids()) == ["Ann", "Cy"]

    def test_count_matches(self, g):
        assert g.count_matches("MATCH (p:Person) WHERE NOT (p)-->()") == 1
        assert g.count_matches("MATCH (p) WHERE COUNT { (p)--() } >= 2") == 4


class TestSchema:
    def caught(self, g, text):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            g.match(text)
        return [str(w.message) for w in seen if issubclass(w.category, ec.CypherSchemaWarning)]

    def test_inside_patterns(self, g):
        [message] = self.caught(g, "MATCH (p:Person) WHERE (p)-[:WROTEX]->() RETURN p")
        assert "no relationship type `WROTEX`; did you mean `WROTE`?" in message

    def test_imports_keep_their_labels(self, g):
        [message] = self.caught(
            g, "MATCH (p:Person) WHERE EXISTS { MATCH (p) WHERE p.title = 'X' } RETURN p")
        assert "no `Person` node has the property `title`, though `Book` nodes do" in message

    def test_nested(self, g):
        [message] = self.caught(g, "MATCH (p) WHERE EXISTS { MATCH (p)-->(b:Book) "
                                   "WHERE COUNT { (b)-->(:Nope) } > 0 } RETURN p")
        assert message.startswith("Cypher: the graph has no node label `Nope`")
        assert message.endswith("(line 1, column 69)")

    def test_strict(self, g):
        with pytest.raises(ec.CypherSchemaError):
            g.match("MATCH (p) WHERE (p)-[:WROTEX]->() RETURN p", strict=True)
