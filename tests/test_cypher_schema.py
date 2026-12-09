"""Tests for the schema check of the Cypher query methods: the labels, relationship types and
properties a query names that the graph doesn't have, the `CypherSchemaWarning` for each one, and
the `CypherSchemaError` of `strict=True`."""

import warnings

import edgecase as ec
import pytest
from edgecase.cypher import parse_query, schema_problems

MOVIES = """
CREATE (keanu:Person {name: 'Keanu Reeves', born: 1964}),
       (carrie:Person {name: 'Carrie-Anne Moss', born: 1967}),
       (matrix:Movie {title: 'The Matrix', released: 1999}),
       (wick:Movie {title: 'John Wick', released: 2014}),
       (keanu)-[:ACTED_IN {roles: ['Neo']}]->(matrix),
       (carrie)-[:ACTED_IN {roles: ['Trinity']}]->(matrix),
       (keanu)-[:ACTED_IN {roles: ['John Wick']}]->(wick),
       (keanu)-[:KNOWS]->(carrie)
"""


@pytest.fixture
def g():
    return ec.from_cypher(MOVIES)


@pytest.fixture
def films():
    """A graph built without from_cypher(): people with names, and films without them."""
    return (
        ec.Graph(directed=True)
        .add_node("ann", type="Person", name="Ann", born=1990)
        .add_node("bo", type=["Person", "Actor"], name="Bo", born=None, agent="Cy")
        .add_node("x", type="Film", title="X", released=1999)
        .add_node("loose", size=3)
        .add_edge("ann", "x", rel="ACTED_IN", roles=["a"])
        .add_edge("bo", "x", rel="ACTED_IN", weight=2.0)
    )


def problems(graph, query, label_key="name"):
    """The messages of the schema check, without positions."""
    return [m for _, m in schema_problems(parse_query(query), graph._graph, label_key)]


def caught(call):
    """The CypherSchemaWarnings that `call()` gives."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        call()
    return [w for w in seen if issubclass(w.category, ec.CypherSchemaWarning)]


class TestNoProblems:
    @pytest.mark.parametrize("query", [
        "MATCH (p:Person)-[r:ACTED_IN]->(m:Movie) RETURN p.name, p.born, r.roles, m.title",
        "MATCH (p:Person {born: 1964})-[:KNOWS|ACTED_IN]->(x) RETURN x",
        "MATCH (n) WHERE n:Person OR n:Movie RETURN n.released",
        "MATCH (a)-[r]->(b) WHERE r:KNOWS RETURN type(r)",
        # m.name reads the label from_cypher() gave the movie
        "MATCH (m:Movie) RETURN m.name",
        "MATCH (p:Person) WITH p, count(*) AS n WHERE p.born > 1 RETURN p.name, n",
        "MATCH (a)-[r:ACTED_IN*1..2 {roles: ['Neo']}]-(b) RETURN b",
        "MATCH (n) RETURN n",
    ])
    def test_valid_queries(self, g, query):
        assert problems(g, query) == []
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            g.match(query)

    def test_multiple_labels(self, films):
        assert problems(films, "MATCH (a:Actor) RETURN a.agent, a.name") == []
        assert problems(films, "MATCH (a:Actor:Person) RETURN a.agent") == []

    def test_weight_counts_for_weighted_edges(self, films, g):
        assert problems(films, "MATCH ()-[r:ACTED_IN]->() RETURN r.weight") == []
        # the edges of from_cypher() have no weight
        assert problems(g, "MATCH ()-[r]->() RETURN r.weight") == [
            "no relationship has the property `weight`; relationships have `roles`"
        ]

    def test_label_key(self, films):
        # `loose` has a label, so it has a `name` too, as the query reads it
        assert problems(films, "MATCH (n) WHERE n.size > 1 RETURN n.name") == []
        assert problems(films, "MATCH (f:Film) RETURN f.name") == []
        assert problems(films, "MATCH (f:Film) RETURN f.name", label_key=None) == [
            "no `Film` node has the property `name`, though `Actor` and `Person` nodes do; "
            "`Film` nodes have `released` and `title`"
        ]

    def test_none_values_dont_count(self):
        graph = ec.Graph().add_node("a", type="T", x=None)
        assert problems(graph, "MATCH (n:T) RETURN n.x") == [
            "no `T` node has the property `x`; `T` nodes have `name`"
        ]

    def test_labels_and_types_attributes_are_present(self, films):
        assert problems(films, "MATCH (n:Person)-[r]->() RETURN n.type, r.rel") == []


class TestLabelsAndTypes:
    def test_misspelled_label(self, g):
        assert problems(g, "MATCH (p:Persn) RETURN p") == [
            "the graph has no node label `Persn`; did you mean `Person`?"
        ]

    def test_case_and_separators(self, g):
        assert problems(g, "MATCH (m:movie)-[:ACTEDIN]->() RETURN m") == [
            "the graph has no node label `movie`; did you mean `Movie`?",
            "the graph has no relationship type `ACTEDIN`; did you mean `ACTED_IN`?",
        ]

    def test_misspelled_type(self, g):
        assert problems(g, "MATCH ()-[:KNOW|ACTED_IN]->() RETURN 1 AS x") == [
            "the graph has no relationship type `KNOW`; did you mean `KNOWS`?"
        ]

    def test_lists_the_labels_when_none_is_close(self, g):
        assert problems(g, "MATCH (r:Robot) RETURN r") == [
            "the graph has no node label `Robot`; its node labels are `Movie` and `Person`"
        ]
        assert problems(g, "MATCH ()-[:LIKES]->() RETURN 1 AS x") == [
            "the graph has no relationship type `LIKES`; its relationship types are "
            "`ACTED_IN` and `KNOWS`"
        ]

    def test_only_label(self):
        graph = ec.Graph().add_node("a", type="City")
        assert problems(graph, "MATCH (r:Robot) RETURN r") == [
            "the graph has no node label `Robot`; its only node label is `City`"
        ]

    def test_many_labels(self):
        graph = ec.Graph()
        for k in range(12):
            graph.add_node(f"n{k}", type=f"Kind{k}")
        assert problems(graph, "MATCH (r:Robot) RETURN r") == [
            "the graph has no node label `Robot`; get_schema() lists its 12 node labels"
        ]

    def test_graph_without_labels(self):
        graph = ec.Graph(directed=True).add_nodes(["a", "b"]).add_edge("a", "b")
        assert problems(graph, "MATCH (p:Person)-[:KNOWS]->() RETURN p") == [
            "the graph has no node label `Person`; no node has a label (EdgeCase reads a "
            "node's labels from its `type` attribute)",
            "the graph has no relationship type `KNOWS`; no edge has a type (EdgeCase reads a "
            "relationship's type from the edge's `rel` attribute)",
        ]

    def test_empty_graph(self):
        assert problems(ec.Graph(), "MATCH (p:Person)-[r:KNOWS]->() RETURN p.name, r.x") == [
            "the graph has no node label `Person`; the graph has no nodes",
            "the graph has no relationship type `KNOWS`; the graph has no edges",
        ]
        assert problems(ec.Graph(), "MATCH (p) RETURN p.name") == [
            "no node has the property `name`; the graph has no nodes"
        ]

    def test_label_tests_in_where(self, g):
        assert problems(g, "MATCH (n)-[r]->() WHERE NOT n:Robot AND r:LIKES RETURN n") == [
            "the graph has no node label `Robot`; its node labels are `Movie` and `Person`",
            "the graph has no relationship type `LIKES`; its relationship types are "
            "`ACTED_IN` and `KNOWS`",
        ]

    def test_label_test_on_a_value_isnt_checked(self, g):
        assert problems(g, "MATCH (n) WITH n.name AS s WHERE s:Robot RETURN s") == []


class TestProperties:
    def test_by_label(self, g):
        assert problems(g, "MATCH (p:Person) WHERE p.title = 'x' RETURN p") == [
            "no `Person` node has the property `title`, though `Movie` nodes do; `Person` nodes "
            "have `born` and `name`"
        ]

    def test_suggestion(self, g):
        assert problems(g, "MATCH (p:Person) RETURN p.bron") == [
            "no `Person` node has the property `bron`; did you mean `born`?"
        ]

    def test_without_labels_every_node(self, g):
        assert problems(g, "MATCH (n) RETURN n.title, n.year") == [
            "no node has the property `year`; nodes have `born`, `name`, `released` and `title`"
        ]

    def test_label_alternatives(self, g):
        assert problems(g, "MATCH (n:Person|Movie) RETURN n.title, n.colour") == [
            "no `Movie` or `Person` node has the property `colour`; `Movie` and `Person` nodes "
            "have `born`, `name`, `released` and `title`"
        ]

    def test_labels_from_several_patterns(self, g):
        # m must be a Movie, from the second pattern
        assert problems(g, "MATCH (p)-->(m) MATCH (m:Movie) RETURN m.born") == [
            "no `Movie` node has the property `born`, though `Person` nodes do; `Movie` nodes "
            "have `name`, `released` and `title`"
        ]

    def test_optional_match_doesnt_narrow_a_bound_variable(self, g):
        assert problems(g, "MATCH (n) OPTIONAL MATCH (n:Movie)-->() RETURN n.born") == []
        # but it does narrow the variables it binds
        assert problems(g, "MATCH (n) OPTIONAL MATCH (n)-->(m:Movie) RETURN m.born") != []

    def test_pattern_properties(self, g):
        assert problems(g, "MATCH (p:Person {nmae: 'x'})-[:ACTED_IN {role: 'Neo'}]->() "
                           "RETURN p") == [
            "no `Person` node has the property `nmae`; did you mean `name`?",
            "no `ACTED_IN` relationship has the property `role`; did you mean `roles`?",
        ]

    def test_anonymous_node_uses_its_own_labels(self, g):
        assert problems(g, "MATCH (:Movie {born: 1})-->() RETURN 1 AS x") == [
            "no `Movie` node has the property `born`, though `Person` nodes do; `Movie` nodes "
            "have `name`, `released` and `title`"
        ]

    def test_relationship_properties(self, g):
        assert problems(g, "MATCH ()-[r:KNOWS]->() RETURN r.roles") == [
            "no `KNOWS` relationship has the property `roles`, though `ACTED_IN` relationships "
            "do; `KNOWS` relationships have no properties"
        ]
        assert problems(g, "MATCH ()-[r]->() RETURN r.since") == [
            "no relationship has the property `since`; relationships have `roles`"
        ]

    def test_variable_length_relationship_properties(self, g):
        assert problems(g, "MATCH (a)-[r:ACTED_IN*1..2 {rolls: 1}]-(b) RETURN b") == [
            "no `ACTED_IN` relationship has the property `rolls`; did you mean `roles`?"
        ]

    def test_unknown_label_skips_its_properties(self, g):
        assert problems(g, "MATCH (p:Persn) RETURN p.nmae") == [
            "the graph has no node label `Persn`; did you mean `Person`?"
        ]
        # the labels the graph has still count
        assert problems(g, "MATCH (p:Persn|Person) RETURN p.nmae") == [
            "the graph has no node label `Persn`; did you mean `Person`?",
            "no `Person` node has the property `nmae`; did you mean `name`?",
        ]

    def test_many_properties(self):
        graph = ec.Graph().add_node("a", type="T", **{f"p{k}": k for k in range(12)})
        assert problems(graph, "MATCH (n:T) RETURN n.zzz") == [
            "no `T` node has the property `zzz`; get_schema() lists the 13 properties of `T` "
            "nodes"
        ]

    def test_many_labels_have_it(self):
        graph = ec.Graph()
        for k in range(5):
            graph.add_node(f"n{k}", type=f"K{k}", x=1)
        graph.add_node("t", type="T", y=1)
        assert problems(graph, "MATCH (n:T) RETURN n.x", label_key=None) == [
            "no `T` node has the property `x`, though the nodes of 5 other node labels do; "
            "`T` nodes have `y`"
        ]

    def test_properties_of_values_arent_checked(self, g):
        assert problems(g, "MATCH p = (a)-->(b) WITH p, a.name AS s RETURN s") == []

    def test_once_per_name(self, g):
        query = "MATCH (p:Person) WHERE p.bron > 1 AND p.bron < 3 RETURN p.bron"
        found = schema_problems(parse_query(query), g._graph, "name")
        assert found == [(query.index("bron"), "no `Person` node has the property `bron`; did "
                                                "you mean `born`?")]

    def test_in_the_order_they_appear(self, g):
        query = "MATCH (m:Movie) WHERE m.year > 1 MATCH (p:Persn) RETURN m.yr"
        assert [pos for pos, _ in schema_problems(parse_query(query), g._graph, "name")] == [
            query.index("year"), query.index("Persn"), query.index("yr"),
        ]


class TestWith:
    def test_carried_variable_keeps_its_labels(self, g):
        assert problems(g, "MATCH (p:Person) WITH p MATCH (p)-->(m) RETURN p.title") == [
            "no `Person` node has the property `title`, though `Movie` nodes do; `Person` nodes "
            "have `born` and `name`"
        ]

    def test_renamed_variable_keeps_its_labels(self, g):
        assert problems(g, "MATCH (p:Person) WITH p AS q RETURN q.title") != []

    def test_where_of_with(self, g):
        assert problems(g, "MATCH (p:Person) WITH p WHERE p.bron > 1 RETURN p") == [
            "no `Person` node has the property `bron`; did you mean `born`?"
        ]

    def test_computed_column_can_be_any_node(self, g):
        assert problems(g, "MATCH (p:Person) WITH max(p) AS q RETURN q.title") == []
        assert problems(g, "MATCH (p:Person) WITH max(p) AS q RETURN q.year") == [
            "no node has the property `year`; nodes have `born`, `name`, `released` and `title`"
        ]

    def test_order_by(self, g):
        assert problems(g, "MATCH (p:Person) RETURN p ORDER BY p.bron") == [
            "no `Person` node has the property `bron`; did you mean `born`?"
        ]

    def test_names_in_later_parts(self, g):
        assert problems(g, "MATCH (p:Person) WITH p MATCH (p)-[:ACTS_IN]->(m:Movi) RETURN m") == [
            "the graph has no relationship type `ACTS_IN`; did you mean `ACTED_IN`?",
            "the graph has no node label `Movi`; did you mean `Movie`?",
        ]


class TestWarnings:
    def test_warning(self, g):
        query = "MATCH (p:Person)\nRETURN p.bron"
        [w] = caught(lambda: g.match(query))
        assert issubclass(w.category, UserWarning)
        assert str(w.message) == (
            "Cypher: no `Person` node has the property `bron`; did you mean `born`? "
            "(line 2, column 10)"
        )
        assert (w.message.line, w.message.column) == (2, 10)
        # it points at the line that called match()
        assert w.filename == __file__

    def test_one_warning_each(self, g):
        seen = caught(lambda: g.match("MATCH (p:Persn)-[:KNOW]->(q) RETURN q.year"))
        assert [str(w.message).split(";")[0] for w in seen] == [
            "Cypher: the graph has no node label `Persn`",
            "Cypher: the graph has no relationship type `KNOW`",
            "Cypher: no node has the property `year`",
        ]

    def test_query_still_runs(self, g):
        with pytest.warns(ec.CypherSchemaWarning):
            df = g.match("MATCH (p:Person) RETURN p.name, p.bron")
        assert df.height == 2 and df["p.bron"].null_count() == 2

    @pytest.mark.parametrize("method", ["select_match", "count_matches"])
    def test_other_methods(self, g, method):
        [w] = caught(lambda: getattr(g, method)("MATCH (p:Persn)"))
        assert "`Persn`" in str(w.message)
        assert w.filename == __file__

    def test_no_warning_for_a_valid_query(self, g):
        assert caught(lambda: g.count_matches("MATCH (p:Person)")) == []

    def test_filter(self, g):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            warnings.simplefilter("ignore", ec.CypherSchemaWarning)
            assert g.count_matches("MATCH (p:Persn)") == 0


class TestStrict:
    def test_raises_every_problem(self, g):
        query = "MATCH (p:Persn)-[:KNOW]->(q)\nRETURN q.year"
        with pytest.raises(ec.CypherSchemaError) as info:
            g.match(query, strict=True)
        e = info.value
        assert isinstance(e, ValueError)
        assert str(e).splitlines() == [
            "Cypher: the graph has no node label `Persn`; did you mean `Person`? "
            "(line 1, column 10)",
            "Cypher: the graph has no relationship type `KNOW`; did you mean `KNOWS`? "
            "(line 1, column 19)",
            "Cypher: no node has the property `year`; nodes have `born`, `name`, `released` "
            "and `title` (line 2, column 10)",
        ]
        assert (e.line, e.column) == (1, 10)
        assert [(line, column) for line, column, _ in e.problems] == [(1, 10), (1, 19), (2, 10)]

    def test_no_warnings_with_strict(self, g):
        assert caught(lambda: pytest.raises(ec.CypherSchemaError, g.match, "MATCH (p:Persn)",
                                            strict=True)) == []

    def test_valid_query_runs(self, g):
        assert g.count_matches("MATCH (p:Person)", strict=True) == 2

    def test_select_match_leaves_the_selection(self, g):
        g.select_match("MATCH (p:Person)")
        before = g.get_selected_node_ids()
        with pytest.raises(ec.CypherSchemaError):
            g.select_match("MATCH (m:Movi)", set_op="replace", strict=True)
        assert g.get_selected_node_ids() == before

    def test_count_matches(self, g):
        with pytest.raises(ec.CypherSchemaError, match="`Persn`"):
            g.count_matches("MATCH (p:Persn)", strict=True)

    def test_errors_in_the_query_come_first(self, g):
        with pytest.raises(ValueError) as info:
            g.match("MATCH (p:Persn) RETURN q", strict=True)
        assert not isinstance(info.value, ec.CypherSchemaError)

    def test_in_the_step_code(self, g):
        g.count_matches("MATCH (p:Person)", strict=True)
        assert g.steps[-1].code == "G.count_matches('MATCH (p:Person)', strict=True)"


class TestScan:
    """The Rust helpers that the check reads the graph with."""

    def test_found(self, films):
        found = films._graph._cypher_schema_found(
            True, "name", ["Person", "Actor", "Robot"],
            [(["Film"], ["title", "name"]), (None, ["agent", "born", "size", "nope"])],
        )
        assert found == ([True, True, False], [[True, True], [True, True, True, False]])
        assert films._graph._cypher_schema_found(True, None, [], [(["Film"], ["name"])]) == (
            [], [[False]]
        )

    def test_found_edges(self, films):
        assert films._graph._cypher_schema_found(
            False, "name", ["ACTED_IN", "KNOWS"], [(["ACTED_IN"], ["weight", "roles", "rel"])],
        ) == ([True, False], [[True, True, True]])

    def test_names(self, films):
        assert films._graph._cypher_schema_names(True, "name") == [
            (None, ["name", "size"]),
            ("Actor", ["agent", "name"]),
            ("Film", ["name", "released", "title"]),
            ("Person", ["agent", "born", "name"]),
        ]
        assert films._graph._cypher_schema_names(False, "name") == [
            ("ACTED_IN", ["roles", "weight"]),
        ]

    def test_names_without_label_key(self, films):
        assert films._graph._cypher_schema_names(True, None)[0] == (None, ["size"])

    def test_labels_need_strings(self):
        graph = ec.Graph().add_node("a", type=["A", 1]).add_node("b", type=("B",))
        assert graph._graph._cypher_schema_found(True, "name", ["A", "B"], []) == (
            [False, True], []
        )
