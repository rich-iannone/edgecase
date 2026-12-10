"""Tests for `UNION` and `UNION ALL` in Cypher queries: parsing, how the columns line up, which
rows are kept, `ORDER BY` and `LIMIT` in the last query, the query methods, subqueries and the
schema check."""

import warnings

import edgecase as ec
import polars as pl
import pytest
from edgecase.cypher import UnionQuery, make_matcher, make_projection, parse_query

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


def table(g, text, params=None, limit=None, use_labels=True):
    """The rows of `text` (nodes as their labels), from both engines, which must agree."""
    query = parse_query(text)
    found = []
    for engine in ("rust", "python"):
        matcher = make_matcher(query, text, g._graph, params, engine=engine)
        cells, _ = make_projection(query, matcher).table(limit, use_labels)
        found.append(list(zip(*cells)))
    assert found[0] == found[1], text
    return found[0]


def column(g, text, params=None, limit=None):
    return [row[0] for row in table(g, text, params, limit)]


def counts(g, text):
    """The number of rows of `text`, from both engines."""
    query = parse_query(text)
    found = [make_projection(query, make_matcher(query, text, g._graph, engine=engine)).count()[0]
             for engine in ("rust", "python")]
    assert found[0] == found[1], text
    return found[0]


def fails(g, text, message):
    with pytest.raises(ValueError, match=r"^Cypher: " + message):
        g.match(text)


PEOPLE = "MATCH (p:Person) RETURN p.name AS name"
BOOKS = "MATCH (b:Book) RETURN b.title AS name"
WRITERS = "MATCH (p:Person)-[:WROTE]->() RETURN p.name AS name"


# =============================================================================
# Parsing
# =============================================================================


class TestParsing:
    def test_queries(self):
        query = parse_query(f"{PEOPLE} UNION {BOOKS}")
        assert isinstance(query, UnionQuery)
        assert len(query.queries) == 2 and not query.all
        assert query.columns == ["name"]
        assert query.positions == [len(PEOPLE) + 1]
        assert [q.returns.items[0].name for q in query.queries] == ["name", "name"]

    def test_all(self):
        assert parse_query(f"{PEOPLE} UNION ALL {BOOKS}").all

    def test_distinct_is_the_default(self):
        assert parse_query(f"{PEOPLE} UNION DISTINCT {BOOKS}") == parse_query(
            f"{PEOPLE} UNION {BOOKS}")

    def test_any_case(self):
        assert parse_query(f"{PEOPLE} union all {BOOKS}").all

    def test_three_queries(self):
        query = parse_query(f"{PEOPLE} UNION ALL {BOOKS} UNION ALL {WRITERS}")
        assert len(query.queries) == 3 and len(query.positions) == 2

    def test_one_query_isnt_a_union(self):
        assert not isinstance(parse_query(PEOPLE), UnionQuery)

    def test_each_query_may_have_parts(self, g):
        text = ("MATCH (p:Person) WITH p WHERE p.age > 35 RETURN p.name AS name "
                "UNION MATCH (b:Book) WITH b.title AS t RETURN t AS name")
        assert column(g, text) == ["Bob", "X", "Y"]

    def test_a_semicolon_at_the_end(self, g):
        assert column(g, f"{PEOPLE} UNION {BOOKS};") == column(g, f"{PEOPLE} UNION {BOOKS}")

    def test_each_query_has_its_own_variables(self, g):
        fails(g, "MATCH (a) RETURN a AS x UNION MATCH (b) RETURN a AS x",
              "the variable `a` isn't defined")

    def test_mixing_union_and_union_all(self, g):
        fails(g, f"{PEOPLE} UNION {BOOKS} UNION ALL {WRITERS}",
              "a query can't mix UNION and UNION ALL")
        fails(g, f"{PEOPLE} UNION ALL {BOOKS} UNION DISTINCT {WRITERS}",
              "a query can't mix UNION and UNION ALL")

    @pytest.mark.parametrize("tail,found", [
        ("", "but the text ended"), (" ORDER BY name", "found 'ORDER'"),
        (" ALL", "but the text ended"), (" UNION " + BOOKS, "found 'UNION'"),
    ])
    def test_a_query_must_follow(self, g, tail, found):
        fails(g, f"{PEOPLE} UNION{tail}",
              "expected a query that starts with MATCH, UNWIND, WITH, RETURN or CALL after "
              f"UNION, {found}")

    def test_a_union_cant_start_a_query(self, g):
        fails(g, f"UNION {BOOKS}",
              "a query starts with MATCH, UNWIND, WITH, RETURN or CALL, found 'UNION'")

    def test_after_a_semicolon(self, g):
        fails(g, f"{PEOPLE}; UNION {BOOKS}", "UNION joins two queries, so it can't follow")

    def test_a_query_cant_end_with_with(self, g):
        fails(g, f"MATCH (p:Person) WITH p.name AS name UNION {BOOKS}",
              "a query can't end with WITH")
        fails(g, f"{BOOKS} UNION MATCH (p:Person) WITH p.name AS name",
              "a query can't end with WITH")

    def test_order_by_before_union(self, g):
        text = f"{PEOPLE} ORDER BY name UNION {BOOKS}"
        assert column(g, text) == ["Ann", "Bob", "Cy", "Di", "X", "Y"]


class TestColumns:
    def test_by_name_in_the_first_order(self, g):
        text = ("MATCH (p:Person {name: 'Ann'}) RETURN p.name AS name, p.age AS age "
                "UNION MATCH (b:Book {title: 'X'}) RETURN 0 AS age, b.title AS name")
        assert g.match(text).columns == ["name", "age"]
        assert table(g, text) == [("Ann", 30), ("X", 0)]

    @pytest.mark.parametrize("second,returns", [
        ("RETURN b.title AS title", "returns `title`"),
        ("RETURN b.title AS name, b AS b", "returns `name` and `b`"),
        ("", "names `b`"),
    ])
    def test_must_be_the_same(self, g, second, returns):
        fails(g, f"{PEOPLE} UNION MATCH (b:Book) {second}",
              "the queries of a UNION must return the same columns, in any order: the first "
              f"returns `name`, but this one {returns}")

    def test_the_error_points_at_the_return(self, g):
        text = f"{PEOPLE} UNION MATCH (b:Book) RETURN b"
        with pytest.raises(ValueError, match=f"column {text.index('RETURN b') + 1}\\)"):
            g.match(text)

    def test_without_return(self, g):
        text = "MATCH (p:Person)-[:WROTE]->(b) UNION MATCH (b:Book)<-[:WROTE]-(p {name: 'Bob'})"
        assert g.match(text).columns == ["p", "b"]
        assert len(table(g, text)) == 3

    def test_without_return_the_variables_must_agree(self, g):
        fails(g, "MATCH (p:Person) UNION MATCH (b:Book)",
              "the queries of a UNION must return the same columns, in any order: the first "
              "names `p`, but this one names `b`")

    def test_return_beside_a_query_without(self, g):
        text = "MATCH (p:Person {name: 'Di'}) UNION MATCH (b:Book {title: 'X'}) RETURN b AS p"
        assert column(g, text) == ["Di", "x"]

    def test_no_columns(self, g):
        with pytest.raises(ValueError, match="names no variables"):
            g.match("MATCH (:Person) UNION MATCH (:Book)")


# =============================================================================
# Rows
# =============================================================================


class TestRows:
    def test_union_all_keeps_every_row(self, g):
        assert column(g, f"{WRITERS} UNION ALL {WRITERS}") == ["Ann", "Bob", "Cy"] * 2

    def test_union_keeps_the_first_of_equal_rows(self, g):
        text = f"MATCH (p:Person)--() RETURN p.name AS name UNION {PEOPLE}"
        assert column(g, text) == ["Ann", "Bob", "Cy", "Di"]

    def test_union_drops_repeats_within_a_query(self, g):
        text = "MATCH (p:Person) RETURN p.age AS age UNION MATCH (b:Book) RETURN null AS age"
        assert column(g, text) == [30, 40, None]

    def test_one_row_per_query_in_order(self, g):
        text = f"{BOOKS} UNION ALL {PEOPLE}"
        assert column(g, text) == ["X", "Y", "Ann", "Bob", "Cy", "Di"]

    def test_order_by_sorts_the_last_query(self, g):
        text = f"{BOOKS} UNION ALL {PEOPLE} ORDER BY name DESC LIMIT 2"
        assert column(g, text) == ["X", "Y", "Di", "Cy"]

    def test_order_by_in_the_first_query(self, g):
        text = f"MATCH (b:Book) RETURN b.title AS name ORDER BY name DESC UNION ALL {WRITERS}"
        assert column(g, text) == ["Y", "X", "Ann", "Bob", "Cy"]

    def test_skip(self, g):
        assert column(g, f"{BOOKS} UNION {PEOPLE} SKIP 3") == ["X", "Y", "Di"]

    def test_distinct_and_aggregation(self, g):
        text = ("MATCH (p:Person) RETURN DISTINCT p.age AS n "
                "UNION ALL MATCH (p:Person)-[:WROTE]->() RETURN count(*) AS n")
        assert column(g, text) == [30, 40, None, 3]

    def test_counts_of_each_query(self, g):
        text = ("MATCH (p:Person) RETURN count(*) AS n UNION "
                "MATCH (p:Person)-[:WROTE]->() RETURN count(*) AS n")
        assert column(g, text) == [4, 3]

    def test_nodes(self, g):
        text = ("MATCH (p:Person)-[:WROTE]->(b) RETURN b UNION "
                "MATCH (b:Book) RETURN b")
        assert column(g, text) == ["x", "y"]

    def test_a_node_isnt_its_id(self, g):
        # a column with nodes in one query and integers in the other compares by type
        query = "MATCH (p:Person {name: 'Ann'}) RETURN _ AS x"
        ann = g.get_id_from_label("Ann")
        text = f"{query.replace('_', 'p')} UNION {query.replace('_', 'id(p)')}"
        assert table(g, text, use_labels=False) == [(ann,), (ann,)]
        assert g.match(text)["x"].to_list() == [ann, ann]
        assert counts(g, text) == 2

    def test_nodes_from_variables_and_expressions(self, g):
        # nodes compare as nodes, however they're found
        text = ("MATCH (p:Person {name: 'Ann'}) RETURN p AS x UNION "
                "MATCH (p:Person {name: 'Bob'})<-[r]-() RETURN startNode(r) AS x")
        assert column(g, text) == ["Ann"]

    def test_integers_and_floats(self, g):
        text = ("MATCH (p:Person {name: 'Ann'}) RETURN p.age AS x UNION "
                "MATCH (p:Person {name: 'Di'}) RETURN toFloat(p.age) AS x")
        assert column(g, text) == [30]
        df = g.match(text.replace("UNION", "UNION ALL"))
        assert df.schema["x"] == pl.Float64 and df["x"].to_list() == [30.0, 30.0]

    def test_kinds_of_columns(self, g):
        text = ("MATCH (p:Person {name: 'Ann'})-[r:KNOWS]->(q) RETURN p, r, q.name AS s, "
                "toLower(q.name) AS t UNION MATCH (p:Person {name: 'Cy'})-[r]->(q) "
                "RETURN p, r, q.title AS s, q.title AS t")
        df = g.match(text, use_labels=True)
        assert df.schema == {"p": pl.String, "r": pl.Int64, "s": pl.String, "t": pl.String}
        assert df.rows() == [("Ann", 1, "Bob", "bob"), ("Cy", 5, "X", "X")]

    def test_paths_and_lists(self, g):
        text = ("MATCH p = (a:Person {name: 'Ann'})-->(b:Book) RETURN p, collect(b) AS bs "
                "UNION MATCH p = (a:Person {name: 'Ann'})-[:WROTE]->(b) RETURN p, collect(b) AS bs")
        assert len(table(g, text)) == 1
        assert len(table(g, text.replace("UNION", "UNION ALL"))) == 2

    def test_limit_counts_rows_of_the_union(self, g):
        assert column(g, f"{BOOKS} UNION ALL {PEOPLE}", limit=3) == ["X", "Y", "Ann"]
        assert column(g, f"{WRITERS} UNION {PEOPLE}", limit=4) == ["Ann", "Bob", "Cy", "Di"]
        assert column(g, f"{WRITERS} UNION {PEOPLE}", limit=0) == []

    def test_errors_in_any_query(self, g):
        with pytest.raises(ValueError, match="LIMIT needs a non-negative integer"):
            g.match(f"{PEOPLE} UNION {BOOKS} LIMIT -1")
        with pytest.raises(ValueError, match="parameter"):
            g.match(f"{PEOPLE} UNION MATCH (b:Book) WHERE b.title = $t RETURN b.title AS name")


# =============================================================================
# The query methods
# =============================================================================


class TestQueryMethods:
    def test_match(self, g):
        df = g.match(f"{WRITERS} UNION {PEOPLE}")
        assert df["name"].to_list() == ["Ann", "Bob", "Cy", "Di"]

    def test_match_limit(self, g):
        assert g.match(f"{BOOKS} UNION ALL {PEOPLE}", limit=3).height == 3

    def test_match_records_the_first_match(self):
        graph = ec.from_cypher(GRAPH)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            graph.match("MATCH (p:Nobody) RETURN p UNION MATCH (b:Book {title: 'Y'}) RETURN b AS p")
        assert graph.steps[-1].delta.nodes_selected == ["y"]

    def test_count_matches(self, g):
        assert g.count_matches(f"{WRITERS} UNION {PEOPLE}") == 4
        assert g.count_matches(f"{WRITERS} UNION ALL {PEOPLE}") == 7
        assert counts(g, f"{WRITERS} UNION {PEOPLE}") == 4

    def test_count_matches_with_order_and_limit(self, g):
        assert g.count_matches(f"{PEOPLE} UNION {WRITERS} ORDER BY name LIMIT 1") == 4
        assert g.count_matches(f"{PEOPLE} UNION ALL {WRITERS} ORDER BY name LIMIT 1") == 5

    def test_select_match(self):
        graph = ec.from_cypher(GRAPH)
        graph.select_match("MATCH (p:Person)-[:KNOWS]->(:Person {name: 'Cy'}) "
                           "UNION MATCH (p:Book {title: 'Y'})", select="p")
        assert sorted(graph.get_selected_node_ids()) == sorted(
            graph.get_id_from_label(v) for v in ["Bob", "y"])

    def test_select_match_every_node(self):
        graph = ec.from_cypher(GRAPH)
        graph.select_match("MATCH (p {name: 'Di'}) UNION ALL MATCH (p)-[:WROTE]->({title: 'Y'})")
        assert sorted(graph.get_selected_node_ids()) == sorted(
            graph.get_id_from_label(v) for v in ["Bob", "Di", "y"])

    def test_select_match_edges(self):
        graph = ec.from_cypher(GRAPH)
        # Ann's two edges, and Bob's path to X
        graph.select_match("MATCH ({name: 'Ann'})-[r]->() UNION MATCH ({name: 'Bob'})-[r*2]->()",
                           select="r")
        assert graph.count_selected_edges() == 4

    def test_select_match_rejects_return(self, g):
        with pytest.raises(ValueError, match="select_match\\(\\) doesn't take RETURN"):
            g.select_match(f"MATCH (name:Person) UNION {BOOKS}")

    def test_select_match_names_a_variable_of_every_query(self, g):
        with pytest.raises(ValueError, match="select= names 'q', which the query doesn't bind"):
            g.select_match("MATCH (p:Person) UNION MATCH (p:Book)", select="q")

    def test_select_match_one_kind_of_variable(self, g):
        with pytest.raises(ValueError, match="which is a node in one query of the UNION and a "
                                             "relationship in another"):
            g.select_match("MATCH (p:Person) UNION MATCH ()-[p]->()", select="p")


# =============================================================================
# Subqueries
# =============================================================================


class TestSubqueries:
    def test_exists(self, g):
        text = ("MATCH (p:Person) WHERE EXISTS { MATCH (p)-[:KNOWS]->(q) WHERE q.age > 35 "
                "UNION MATCH (p)-[:WROTE]->(q:Book {title: 'X'}) } RETURN p.name")
        assert column(g, text) == ["Ann", "Cy"]

    def test_count(self, g):
        inner = ("MATCH (p)-[:WROTE]->(b) RETURN b.title AS t {} "
                 "MATCH (b:Book {{title: 'X'}}) RETURN b.title AS t")
        text = "MATCH (p:Person) RETURN p.name, COUNT {{ {} }} AS n"
        assert table(g, text.format(inner.format("UNION"))) == [
            ("Ann", 1), ("Bob", 2), ("Cy", 1), ("Di", 1)]
        assert table(g, text.format(inner.format("UNION ALL"))) == [
            ("Ann", 2), ("Bob", 2), ("Cy", 2), ("Di", 1)]

    def test_collect(self, g):
        text = ("MATCH (p:Person) RETURN p.name, COLLECT { MATCH (p)-->(q) RETURN q "
                "UNION MATCH (q:Person {name: 'Di'}) RETURN q } AS qs")
        df = g.match(text, use_labels=True)
        assert df.schema["qs"] == pl.List(pl.String)
        assert df["qs"].to_list() == [["Bob", "x", "Di"], ["Cy", "y", "Di"], ["x", "Di"], ["Di"]]

    def test_collect_union_all(self, g):
        text = ("MATCH (p:Person {name: 'Ann'}) RETURN COLLECT { MATCH (p)-->(q) RETURN q.name "
                "AS n UNION ALL MATCH (p)-->(q) RETURN q.name AS n } AS ns")
        # (a book's name is its label)
        assert column(g, text) == [["Bob", "x", "Bob", "x"]]

    def test_each_query_imports_what_it_uses(self, g):
        text = ("MATCH (p:Person), (b:Book) RETURN p.name, b.title, COUNT { "
                "MATCH (p)-[:KNOWS]->(q) RETURN q UNION MATCH (b)<-[:WROTE]-(q) RETURN q } AS n")
        rows = {(p, b): n for p, b, n in table(g, text)}
        assert rows["Ann", "X"] == 3 and rows["Bob", "Y"] == 2 and rows["Di", "Y"] == 1

    def test_without_return_every_query_names_the_same_variables(self, g):
        fails(g, "MATCH (p) WHERE EXISTS { MATCH (p)-->(q) UNION MATCH (p)<--() } RETURN p",
              "the queries of a UNION must return the same columns, in any order: the first "
              "names `p` and `q`, but this one names `p`")

    def test_collect_needs_return_in_each_query(self, g):
        fails(g, "MATCH (p) RETURN COLLECT { MATCH (p)-->(q) RETURN q UNION MATCH (p)<--(q) }",
              "COLLECT \\{ \\} gives a list of the values of one column, so each query of its "
              "UNION needs a RETURN")

    def test_collect_one_column(self, g):
        fails(g, "MATCH (p) RETURN COLLECT { MATCH (p)-->(q) RETURN q, p UNION "
                 "MATCH (p)<--(q) RETURN q, p }",
              "COLLECT \\{ \\} gives a list of the values of one column, but its RETURN has 2")

    def test_the_kind_of_collect(self, g):
        text = ("MATCH (p:Person {name: 'Ann'}) RETURN COLLECT { MATCH (p)-->(q) RETURN q "
                "UNION MATCH (p)-->(q) RETURN q.name AS q } AS qs")
        # nodes and strings, which a node's label doesn't equal
        assert column(g, text) == [["Bob", "x", "Bob", "x"]]

    def test_cached_for_each_set_of_imports(self, g):
        text = ("MATCH (p:Person)-->() RETURN p.name, COUNT { MATCH (p)-->(q) RETURN q "
                "UNION MATCH (p)<--(q) RETURN q } AS n")
        assert table(g, text) == [("Ann", 2), ("Ann", 2), ("Bob", 3), ("Bob", 3), ("Cy", 2)]


# =============================================================================
# The schema check
# =============================================================================


class TestSchema:
    def test_every_query_is_checked(self, g):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            g.match(f"{PEOPLE} UNION MATCH (b:Bok) RETURN b.title AS name")
        assert [str(w.message) for w in caught] == [
            "Cypher: the graph has no node label `Bok`; did you mean `Book`? (line 1, "
            f"column {len(PEOPLE) + 17})"]

    def test_inside_a_subquery(self, g):
        with pytest.raises(ec.CypherSchemaError, match="titel"):
            g.match("MATCH (p) WHERE EXISTS { MATCH (p)-->(b) UNION MATCH (p)<--(b) "
                    "WHERE b.titel = 'X' } RETURN p", strict=True)
