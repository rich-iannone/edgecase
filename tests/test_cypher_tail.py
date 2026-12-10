"""Tests for the last of the features the text2cypher corpus uses: pattern properties that read
other variables, relationships with both arrowheads, queries that start with `WITH` or `RETURN`,
`CALL { }` subqueries and their scopes, `CALL db.schema.visualization()`, label expressions, map
projections and quantified path patterns, on both engines, with the errors and warnings."""

import warnings

import edgecase as ec
import pytest
from edgecase.cypher import make_matcher, make_projection, parse_query

# A and C are Q, A and B are P, and D has no label: A -K-> B -L-> C -K-> D -M-> A
GRAPH = """
CREATE (a:P:Q {name: 'A'})-[:K {w: 2}]->(b:P {name: 'B'}),
       (b)-[:L {w: 3}]->(c:Q {name: 'C'}), (c)-[:K]->(d {name: 'D'}), (d)-[:M]->(a)
"""


@pytest.fixture(scope="module")
def g():
    return ec.from_cypher(GRAPH)


def rows(g, text, params=None):
    """The rows of `text`, from both engines, which must agree, sorted."""
    query = parse_query(text)
    found = []
    for engine in ("rust", "python"):
        matcher = make_matcher(query, text, g._graph, params, engine=engine)
        cells, _ = make_projection(query, matcher).table(None, True)
        found.append(sorted(zip(*cells), key=repr))
    assert found[0] == found[1], text
    return found[0]


def column(g, text, params=None):
    """The one column of `text`, from both engines, sorted."""
    return [row[0] for row in rows(g, text, params)]


def fails(g, text, message):
    """Check that the query `text` raises `message` on both engines."""
    for engine in ("rust", "python"):
        with pytest.raises(ValueError, match=r"^Cypher: .*" + message):
            query = parse_query(text)
            matcher = make_matcher(query, text, g._graph, None, engine=engine)
            make_projection(query, matcher).table(None, True)


def caught(g, text, **kwargs):
    """The warnings that `match()` gives for `text`."""
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        g.match(text, **kwargs)
    return [w.message for w in found]


# =============================================================================
# Pattern properties
# =============================================================================


class TestPatternProperties:
    def test_a_variable_of_an_earlier_match(self, g):
        assert rows(g, "MATCH ()-[r:K]->() MATCH (x)-[s {w: r.w}]->(y) "
                       "RETURN x.name, y.name") == [("A", "B")]

    def test_a_variable_of_the_same_pattern(self, g):
        assert rows(g, "MATCH (a)-[r]->(b)-[s {w: r.w + 1}]->(c) RETURN a.name, c.name") == [
            ("A", "C")]

    def test_a_with_value(self, g):
        assert column(g, "WITH 'B' AS name MATCH (n {name: name}) RETURN n.name") == ["B"]

    def test_a_function_and_a_parameter(self, g):
        assert column(g, "MATCH (n {name: toUpper('a')}) RETURN n.name") == ["A"]
        assert column(g, "MATCH (n {name: $names[1]}) RETURN n.name",
                      {"names": ["A", "C"]}) == ["C"]

    def test_a_null_value_matches_nothing(self, g):
        # the K from C has no w, so r.w is null for it
        assert rows(g, "MATCH (c {name: 'C'})-[r:K]->() MATCH (x)-[s {w: r.w}]->(y) "
                       "RETURN x.name") == []

    def test_variable_length(self, g):
        # every relationship of the list has to have it
        assert rows(g, "WITH 2 AS w MATCH (a)-[r:K*1..2 {w: w}]->(b) RETURN a.name, b.name") == [
            ("A", "B")]

    def test_an_aggregation_fails(self, g):
        fails(g, "MATCH (a {x: count(*)}) RETURN a", r"count\(\) is an aggregating function")

    def test_a_parameter_for_every_property_fails(self, g):
        fails(g, "MATCH (a $props) RETURN a",
              r"a parameter can't stand for the properties in a pattern")


# =============================================================================
# Both arrowheads
# =============================================================================


def test_both_arrowheads_match_either_way(g):
    found = rows(g, "MATCH (a {name: 'A'})<-[r]->(b) RETURN b.name, type(r)")
    assert found == [("B", "K"), ("D", "M")]
    assert found == rows(g, "MATCH (a {name: 'A'})-[r]-(b) RETURN b.name, type(r)")


def test_both_arrowheads_in_create_fail():
    with pytest.raises(ValueError, match="can't point both ways"):
        ec.from_cypher("CREATE (a)<-[:R]->(b)")


# =============================================================================
# A query that starts with WITH or RETURN
# =============================================================================


@pytest.mark.parametrize("text, expected", [
    ("RETURN 1 + 1 AS x", [(2,)]),
    ("RETURN count(*) AS n", [(1,)]),
    ("WITH 'B' AS name MATCH (n {name: name}) RETURN n.name", [("B",)]),
    ("WITH [1, 2] AS xs UNWIND xs AS x RETURN x", [(1,), (2,)]),
    ("WITH 1 AS x WHERE x > 1 RETURN x", []),
])
def test_leading_projection(g, text, expected):
    assert rows(g, text) == expected


def test_leading_with_must_be_followed(g):
    fails(g, "WITH 1 AS x", r"a query can't end with WITH")


# =============================================================================
# CALL { }
# =============================================================================


class TestCallSubquery:
    @pytest.mark.parametrize("text", [
        "MATCH (p:P) CALL (p) { MATCH (p)-->(f) RETURN f } RETURN p.name, f.name",
        "MATCH (p:P) CALL { WITH p MATCH (p)-->(f) RETURN f } RETURN p.name, f.name",
        "MATCH (p:P) CALL (*) { MATCH (p)-->(f) RETURN f } RETURN p.name, f.name",
    ])
    def test_imports(self, g, text):
        assert rows(g, text) == [("A", "B"), ("B", "C")]

    def test_imports_nothing(self, g):
        assert rows(g, "MATCH (p:P) CALL () { MATCH (n) RETURN count(n) AS total } "
                       "RETURN p.name, total") == [("A", 4), ("B", 4)]

    def test_aggregates_for_each_row(self, g):
        assert rows(g, "MATCH (p) CALL (p) { MATCH (p)-->(f) RETURN count(f) AS out } "
                       "RETURN p.name, out") == [("A", 1), ("B", 1), ("C", 1), ("D", 1)]
        assert column(g, "MATCH (p {name: 'A'}) CALL (p) { MATCH (p)-[*1..2]->(f) "
                         "RETURN collect(f.name) AS names } RETURN names") == [["B", "C"]]

    def test_a_row_with_no_rows_inside_is_dropped(self, g):
        assert rows(g, "MATCH (p) CALL (p) { MATCH (p)-[:K]->(f) RETURN f.name AS f } "
                       "RETURN p.name, f") == [("A", "B"), ("C", "D")]

    def test_optional_keeps_it(self, g):
        assert rows(g, "MATCH (p) OPTIONAL CALL (p) { MATCH (p)-[:K]->(f) RETURN f.name AS f } "
                       "RETURN p.name, f") == [("A", "B"), ("B", None), ("C", "D"), ("D", None)]

    def test_union_inside(self, g):
        assert column(g, "MATCH (p {name: 'B'}) CALL (p) { MATCH (p)-->(x) RETURN x.name AS n "
                         "UNION MATCH (p)<--(x) RETURN x.name AS n } RETURN n") == ["A", "C"]

    def test_starts_a_query(self, g):
        assert column(g, "CALL { MATCH (n:Q) RETURN n.name AS name } RETURN name") == ["A", "C"]
        assert column(g, "CALL { MATCH (n:Q) RETURN n.name AS name } "
                         "WITH name WHERE name > 'B' RETURN name") == ["C"]

    def test_its_columns_are_variables(self, g):
        # a node it returns can be matched again, and a list of relationships measured
        assert column(g, "MATCH (p {name: 'A'}) CALL (p) { MATCH (p)-->(f) RETURN f } "
                         "MATCH (f)-->(g) RETURN g.name") == ["C"]
        assert column(g, "MATCH (p {name: 'A'}) CALL (p) { MATCH (p)-[rs*1..2]->(f) RETURN rs } "
                         "RETURN size(rs)") == [1, 2]

    def test_after_unwind(self, g):
        assert rows(g, "UNWIND [1, 2] AS x CALL (x) { RETURN x * 10 AS y } RETURN x, y") == [
            (1, 10), (2, 20)]

    def test_a_name_it_doesnt_import_is_new(self, g):
        # as in Neo4j: `p` inside is every node with an edge out, for each `p` outside
        assert len(rows(g, "MATCH (p:P) CALL { MATCH (p)-->(f) RETURN f } "
                           "RETURN p.name, f.name")) == 8

    @pytest.mark.parametrize("text, message", [
        ("MATCH (p) CALL (q) { RETURN 1 AS x } RETURN x",
         r"the variable `q` isn't defined in MATCH, CALL or WITH \(line 1, column 17\)"),
        ("MATCH (p) CALL (p, p) { RETURN 1 AS x } RETURN x", r"CALL imports `p` twice"),
        ("MATCH (p) CALL (p) { MATCH (p)-->(f) } RETURN p",
         r"CALL \{ \} gives rows of the columns of its RETURN, so it needs one"),
        ("MATCH (p) CALL (p) { RETURN 1 AS x UNION MATCH (p)-->(q) } RETURN x",
         r"so each query of its UNION needs one"),
        ("MATCH (p) CALL (p) { RETURN 1 AS p } RETURN p",
         r"the variable `p` is already defined, so CALL \{ \} can't return a column of that "
         r"name"),
        ("MATCH (p) CALL (p) { RETURN 1 AS x } IN TRANSACTIONS RETURN x",
         r"CALL \{ \} IN TRANSACTIONS writes in batches, and a query only reads the graph"),
        ("MATCH (p) CALL (p) { RETURN 1 AS x }",
         r"a query can't end with CALL \{ \}; finish it with RETURN"),
        ("MATCH (p) CALL (p) { RETURN 1 AS x } WHERE x = 1 RETURN x",
         r"CALL \{ \} has no WHERE; to keep only some rows, follow it with WITH \* WHERE"),
        ("MATCH (p) CALL { ORDER BY p }",
         r"CALL \{ \} holds a query that starts with MATCH, UNWIND, WITH, RETURN or CALL, "
         r"found 'ORDER'"),
    ])
    def test_errors(self, g, text, message):
        fails(g, text, message)


class TestScopeWarning:
    def test_warns_for_a_name_it_doesnt_import(self, g):
        [w] = caught(g, "MATCH (p:P) CALL { MATCH (p)-->(f) RETURN f } RETURN p.name, f.name")
        assert isinstance(w, ec.CypherScopeWarning)
        assert str(w) == (
            "Cypher: `p` in this CALL { } is a new variable, not the `p` of the query around "
            "it, since the subquery doesn't import it; to import it, write CALL (p) { ... } "
            "(line 1, column 13)")
        assert (w.line, w.column) == (1, 13)

    def test_the_scope_it_suggests_keeps_the_imports(self, g):
        [w] = caught(g, "MATCH (p:P), (q) CALL (p) { MATCH (p)-->(q) RETURN q AS f } "
                        "RETURN p.name, f.name")
        assert "write CALL (p, q) { ... }" in str(w)

    def test_strict_doesnt_make_it_an_error(self, g):
        [w] = caught(g, "MATCH (p:P) CALL { MATCH (p)-->(f) RETURN f } RETURN p.name, f.name",
                     strict=True)
        assert isinstance(w, ec.CypherScopeWarning)

    @pytest.mark.parametrize("text", [
        "MATCH (p:P) CALL (p) { MATCH (p)-->(f) RETURN f } RETURN p.name, f.name",
        "MATCH (p:P) CALL { WITH p MATCH (p)-->(f) RETURN f } RETURN p.name, f.name",
        "MATCH (p:P) CALL { MATCH (x)-->(f) RETURN f } RETURN p.name, f.name",
    ])
    def test_no_warning_when_it_imports_them(self, g, text):
        assert caught(g, text) == []


# =============================================================================
# CALL db.schema.visualization()
# =============================================================================


class TestSchemaVisualization:
    NODES = [{"name": "P"}, {"name": "Q"}]
    RELS = [{"start": "P", "type": "K", "end": "P"}, {"start": "Q", "type": "K", "end": "P"},
            {"start": "P", "type": "L", "end": "Q"}]

    def test_alone(self, g):
        # D has no label, so the K to it and the M from it add nothing
        assert rows(g, "CALL db.schema.visualization()") == [(self.NODES, self.RELS)]
        assert rows(g, "call DB.Schema.Visualization") == [(self.NODES, self.RELS)]

    def test_columns(self, g):
        table = g.match("CALL db.schema.visualization()")
        assert table.columns == ["nodes", "relationships"]
        assert str(table.schema["relationships"]) == (
            "List(Struct({'start': String, 'type': String, 'end': String}))")

    def test_yield(self, g):
        assert column(g, "CALL db.schema.visualization() YIELD nodes "
                         "RETURN [n IN nodes | n.name] AS names") == [["P", "Q"]]
        assert column(g, "CALL db.schema.visualization() YIELD relationships AS rels "
                         "RETURN size(rels) AS n") == [3]
        assert rows(g, "CALL db.schema.visualization() YIELD *") == [(self.NODES, self.RELS)]

    def test_where(self, g):
        assert rows(g, "CALL db.schema.visualization() YIELD nodes WHERE size(nodes) > 5 "
                       "RETURN nodes") == []

    def test_in_a_larger_query(self, g):
        assert rows(g, "MATCH (n:Q) CALL db.schema.visualization() YIELD nodes "
                       "RETURN n.name, size(nodes) AS k") == [("A", 2), ("C", 2)]

    def test_undirected(self):
        g = (ec.Graph(directed=False).add_node("x", type="Town").add_node("y", type="City")
             .add_node("z").add_edge("x", "y", rel="ROAD").add_edge("y", "z", rel="ROAD"))
        # the labels of an undirected edge are in alphabetical order
        assert g.match("CALL db.schema.visualization()").rows() == [
            ([{"name": "City"}, {"name": "Town"}],
             [{"start": "City", "type": "ROAD", "end": "Town"}])]

    @pytest.mark.parametrize("text, message", [
        ("CALL db.labels()", r"the procedure db.labels\(\) isn't supported; CALL only runs "
                             r"db.schema.visualization\(\) or db.index.vector.queryNodes\(\); "
                             r"for the same rows, write MATCH"),
        ("CALL apoc.meta.schema()", r"apoc.meta.schema\(\) is an APOC procedure"),
        ("CALL db.schema.visualization(1)", r"takes no arguments"),
        ("CALL db.schema.visualization() YIELD nope RETURN nope",
         r"db.schema.visualization\(\) has no column `nope`; its columns are `nodes` and "
         r"`relationships` \(line 1, column 38\)"),
        ("MATCH (n) CALL db.schema.visualization() RETURN n",
         r"in a larger query needs YIELD to name the columns it uses \(not YIELD \*\), as in "
         r"CALL db.schema.visualization\(\) YIELD nodes, relationships \(line 1, column 11\)"),
        ("CALL db.schema.visualization() YIELD * RETURN nodes", r"\(not YIELD \*\)"),
        ("MATCH (n) CALL db.schema.visualization() YIELD nodes AS n RETURN n",
         r"the variable `n` is already defined, so YIELD can't define it again"),
    ])
    def test_errors(self, g, text, message):
        fails(g, text, message)


# =============================================================================
# Label expressions
# =============================================================================


class TestLabelExpressions:
    @pytest.mark.parametrize("labels, expected", [
        ("P&Q", ["A"]),
        ("P:Q", ["A"]),
        ("P|Q", ["A", "B", "C"]),
        ("!P", ["C", "D"]),
        ("%", ["A", "B", "C"]),
        ("!%", ["D"]),
        ("(P|Q)&!Q", ["B"]),
        ("!(P&Q)", ["B", "C", "D"]),
    ])
    def test_nodes(self, g, labels, expected):
        assert column(g, f"MATCH (n:{labels}) RETURN n.name") == expected
        assert column(g, f"MATCH (n) WHERE n:{labels} RETURN n.name") == expected

    @pytest.mark.parametrize("types, expected", [
        ("K|L", ["K", "K", "L"]),
        ("!K", ["L", "M"]),
        ("!(K|L)", ["M"]),
        ("%", ["K", "K", "L", "M"]),
    ])
    def test_relationships(self, g, types, expected):
        assert column(g, f"MATCH ()-[r:{types}]->() RETURN type(r)") == expected
        assert column(g, f"MATCH ()-[r]->() WHERE r:{types} RETURN type(r)") == expected

    def test_two_types_fail(self, g):
        fails(g, "MATCH ()-[r:K:L]->() RETURN r",
              r"a relationship has a single type; write :A\|B to match either")

    def test_schema_warnings(self, g):
        [w] = caught(g, "MATCH (n:P&Nope) RETURN n")
        assert isinstance(w, ec.CypherSchemaWarning) and "no node label `Nope`" in str(w)
        [w] = caught(g, "MATCH ()-[r:K|Nope]->() RETURN r")
        assert "no relationship type `Nope`" in str(w)

    def test_create(self):
        g = ec.from_cypher("CREATE (:A&B {name: 'x'})")
        assert g.match("MATCH (n:A:B) RETURN n.name AS name").rows() == [("x",)]

    @pytest.mark.parametrize("text, message", [
        ("CREATE (:A|B)", r"a node in CREATE needs plain labels \(:A:B\), not alternatives"),
        ("CREATE (:!A)", r"a node in CREATE needs plain labels \(:A:B\), not a label "
                         r"expression"),
        ("CREATE ()-[:A|B]->()", r"a relationship in CREATE needs exactly one type"),
        ("CREATE ()-[:A&B]->()", r"a relationship in CREATE needs exactly one type"),
    ])
    def test_create_errors(self, text, message):
        with pytest.raises(ValueError, match=message):
            ec.from_cypher(text)


# =============================================================================
# Map projections
# =============================================================================


class TestMapProjections:
    @pytest.mark.parametrize("projection, expected", [
        ("n {.name, x: 1}", {"name": "A", "x": 1}),
        ("n {.*}", {"name": "A"}),
        ("n {.name, k}", {"name": "A", "k": 5}),
        ("n {.nope}", {"nope": None}),
        # a later key wins
        ("n {.*, name: 'Z'}", {"name": "Z"}),
        ("n {name: 'Z', .*}", {"name": "A"}),
        ("n {}", {}),
    ])
    def test_node(self, g, projection, expected):
        assert column(g, f"MATCH (n {{name: 'A'}}) WITH n, 5 AS k RETURN {projection} AS m") == [
            expected]

    def test_relationship_and_map(self, g):
        assert column(g, "MATCH ()-[r:K {w: 2}]->() RETURN r {.w} AS m") == [{"w": 2}]
        assert column(g, "WITH {a: 1} AS m RETURN m {.a, .b} AS m") == [{"a": 1, "b": None}]

    def test_null(self, g):
        assert column(g, "MATCH (n {name: 'A'}) OPTIONAL MATCH (n)-[:L]->(m) "
                         "RETURN m {.name} AS m") == [None]

    def test_aggregation_groups_by_the_subject(self, g):
        # as in Neo4j, the subject (and any other value in it) is a grouping key
        assert column(g, "MATCH (p)-->(f) RETURN p {.name, n: count(f)} AS m") == [
            {"name": name, "n": 1} for name in "ABCD"]
        assert column(g, "MATCH (p:P)-[*1..2]->(f) RETURN p {.name, fs: collect(f.name)} AS m") == [
            {"name": "A", "fs": ["B", "C"]}, {"name": "B", "fs": ["C", "D"]}]

    @pytest.mark.parametrize("text, message", [
        ("WITH 1 AS x RETURN x {.a} AS m",
         r"a map projection reads a node, a relationship or a map, not 1"),
        ("MATCH (n) RETURN n {.name, 1} AS m",
         r"expected '.key', 'key: value', a variable or '.\*' in the map projection, found '1'"),
        ("MATCH (n) RETURN n {.name AS m", r"expected ',' or '\}' in the map projection"),
    ])
    def test_errors(self, g, text, message):
        fails(g, text, message)


# =============================================================================
# Quantified path patterns
# =============================================================================


class TestQuantified:
    @pytest.mark.parametrize("pattern, expected", [
        ("(a {name: 'A'}) (()-[:K|L]->()){1,2} (b)", ["B", "C"]),
        ("(a {name: 'A'})-[:K|L]->+(b)", ["B", "C", "D"]),
        ("(a {name: 'A'})-->{2}(b)", ["C"]),
        # relationships can't repeat, so the cycle back to A is the longest
        ("(a {name: 'A'})-->*(b)", ["A", "A", "B", "C", "D"]),
        ("(a {name: 'A'})-->{,2}(b)", ["A", "B", "C"]),
        ("(a {name: 'A'})-->{3,}(b)", ["A", "D"]),
        ("(a {name: 'A'}) (()-->()){2} (()-->()){1} (b)", ["D"]),
    ])
    def test_reach(self, g, pattern, expected):
        assert column(g, f"MATCH {pattern} RETURN b.name") == expected

    def test_the_same_as_variable_length(self, g):
        assert rows(g, "MATCH (a) (()-[r:K|L]->()){1,2} (b) RETURN a.name, b.name") == rows(
            g, "MATCH (a)-[r:K|L*1..2]->(b) RETURN a.name, b.name")

    def test_its_relationships_are_a_list(self, g):
        assert rows(g, "MATCH (a {name: 'A'}) (()-[r:K|L]->()){1,2} (b) "
                       "RETURN b.name, [x IN r | type(x)] AS types") == [
            ("B", ["K"]), ("C", ["K", "L"])]

    def test_anonymous_ends(self, g):
        assert column(g, "MATCH p = (a {name: 'A'}) (()-->()){2} RETURN length(p)") == [2]

    @pytest.mark.parametrize("text, message", [
        ("MATCH (a) (()-[:R]->() WHERE a.x > 1){1,3} (b) RETURN a",
         r"a WHERE inside a quantified path pattern isn't supported"),
        ("MATCH (a) ((x)-[:R]->()){1,3} (b) RETURN a",
         r"a quantified path pattern is supported for one relationship between bare nodes, as "
         r"in \(a\) \(\(\)-\[:R\]->\(\)\)\{1,3\} \(b\)"),
        ("MATCH (a) (()-->()-->()){1,3} (b) RETURN a", r"one relationship between bare nodes"),
        ("MATCH (a) (()-[:R*1..2]->()){1,3} (b) RETURN a",
         r"a quantified path pattern can't hold a variable-length relationship"),
        ("MATCH (a)-[*1..2]->+(b) RETURN a",
         r"a relationship can't be both variable-length and quantified"),
        ("MATCH (a)-->{3,1}(b) RETURN a",
         r"a quantifier's least count, 3, can't be more than its most, 1; write \{1,3\}"),
        ("MATCH (a)-->((b)-->(c)) RETURN a",
         r"a relationship ends at a node, not a parenthesized path"),
        ("MATCH ((a)-->(b)) (c) RETURN a",
         r"a parenthesized path that isn't quantified is a whole pattern"),
    ])
    def test_errors(self, g, text, message):
        fails(g, text, message)


class TestParenthesizedPath:
    def test_with_where(self, g):
        assert rows(g, "MATCH ((a)-[r]->(b) WHERE r.w > 2) RETURN a.name, b.name") == [
            ("B", "C")]

    def test_with_a_path_variable(self, g):
        assert rows(g, "MATCH p = ((a)-[:K]->(b)) RETURN a.name, length(p)") == [
            ("A", 1), ("C", 1)]

    def test_where_joins_the_clause(self, g):
        assert rows(g, "MATCH ((a)-[r]->(b) WHERE r.w > 1) WHERE b:Q RETURN a.name") == [("B",)]


# =============================================================================
# !=
# =============================================================================


def test_not_equal_has_a_hint(g):
    fails(g, "MATCH (a) WHERE a.name != 'A' RETURN a",
          r"Cypher writes <> for not equal, not != \(line 1, column 24\)")
