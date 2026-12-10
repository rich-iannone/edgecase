"""Tests for vectors in Cypher: `vector.similarity.cosine()` and `vector.similarity.euclidean()`,
`CALL db.index.vector.queryNodes()`, and stored `Vector`s as lists of floats, on both engines,
with the errors."""

import math

import edgecase as ec
import polars as pl
import pytest
from edgecase import Vector
from edgecase.cypher import make_matcher, make_projection, parse_query

# A cites B, which cites C; D's vector is all zeros, and E has none
GRAPH = """
CREATE (a:Doc {name: 'A', text: 'alpha'})-[:CITES]->(b:Doc {name: 'B', text: 'beta'}),
       (b)-[:CITES]->(c:Doc {name: 'C', text: 'gamma'}), (d:Doc {name: 'D'}),
       (e:Note {name: 'E'})
"""
VECTORS = {"A": [1.0, 0.0, 0.0], "B": [0.5, 0.5, 0.0], "C": [0.0, 1.0, 0.0], "D": [0.0, 0.0, 0.0]}


@pytest.fixture(scope="module")
def g():
    g = ec.from_cypher(GRAPH)
    g.set_node_vectors("emb", VECTORS)
    return g


def rows(g, text, params=None):
    """The rows of `text`, from both engines, which must agree, in order."""
    query = parse_query(text)
    found = []
    for engine in ("rust", "python"):
        matcher = make_matcher(query, text, g._graph, params, engine=engine)
        cells, _ = make_projection(query, matcher).table(None, True)
        found.append(list(zip(*cells)))
    assert found[0] == found[1], text
    return found[0]


def value(g, text, params=None):
    """The one value of `text`, from both engines."""
    [(found,)] = rows(g, text, params)
    return found


def fails(g, text, message, params=None):
    """Check that the query `text` raises `message` on both engines."""
    for engine in ("rust", "python"):
        with pytest.raises(ValueError, match=r"^Cypher: .*" + message):
            query = parse_query(text)
            matcher = make_matcher(query, text, g._graph, params, engine=engine)
            make_projection(query, matcher).table(None, True)


# =============================================================================
# vector.similarity.cosine() and vector.similarity.euclidean()
# =============================================================================


class TestSimilarity:
    @pytest.mark.parametrize("a, b, expected", [
        ("[1, 0]", "[1, 0]", 1.0),
        ("[1, 0]", "[0, 1]", 0.5),
        ("[1, 0]", "[-1, 0]", 0.0),
        ("[3, 4]", "[4.0, 3.0]", 0.98),
        ("[1, 1]", "[2, 2]", 1.0),
    ])
    def test_cosine_scores_as_neo4j_does(self, g, a, b, expected):
        # (1 + cos) / 2, from 0 to 1
        assert value(g, f"RETURN vector.similarity.cosine({a}, {b})") == pytest.approx(expected)

    @pytest.mark.parametrize("a, b, expected", [
        ("[1, 2]", "[1, 2]", 1.0),
        ("[0, 0]", "[3, 4]", 1 / 26),
        ("[1.5]", "[0.5]", 0.5),
    ])
    def test_euclidean_scores_as_neo4j_does(self, g, a, b, expected):
        # 1 / (1 + d²)
        assert value(g, f"RETURN vector.similarity.euclidean({a}, {b})") == pytest.approx(
            expected)

    def test_of_stored_vectors(self, g):
        assert rows(g, "MATCH (n:Doc) RETURN n.name, vector.similarity.cosine(n.emb, [1, 0, 0]), "
                       "vector.similarity.euclidean(n.emb, [1, 0, 0]) ORDER BY n.name") == [
            ("A", 1.0, 1.0), ("B", pytest.approx((1 + math.sqrt(0.5)) / 2), 1 / 1.5),
            ("C", 0.5, 1 / 3), ("D", None, 0.5)]

    def test_a_zero_vector_has_no_cosine(self, g):
        assert value(g, "RETURN vector.similarity.cosine([0, 0], [1, 2])") is None
        assert value(g, "RETURN vector.similarity.cosine([0.0], [0.0])") is None

    def test_null_gives_null(self, g):
        assert rows(g, "MATCH (n:Note) RETURN vector.similarity.cosine(n.emb, [1, 0, 0]), "
                       "vector.similarity.euclidean(null, [1])") == [(None, None)]

    def test_parameters(self, g):
        np = pytest.importorskip("numpy")
        q = [1.0, 0.0, 0.0]
        for given in (q, Vector(q), np.array(q), np.array(q, dtype=np.float32), pl.Series(q)):
            assert rows(g, "MATCH (n:Doc) RETURN vector.similarity.cosine(n.emb, $q) AS s "
                           "ORDER BY n.name", {"q": given}) == [(1.0,), (
                pytest.approx((1 + math.sqrt(0.5)) / 2),), (0.5,), (None,)]

    def test_lists_read_once(self, g):
        # a parameter's list is read once for every row; two of them, and a new list on each
        # row (more than the view keeps), each give their own scores
        assert rows(g, "MATCH (n:Doc) WHERE n.name IN ['A', 'C'] "
                       "RETURN vector.similarity.cosine(n.emb, $a), "
                       "vector.similarity.cosine($b, n.emb) ORDER BY n.name",
                       {"a": [1.0, 0.0, 0.0], "b": [0.0, 1.0, 0.0]}) == [(1.0, 0.5), (0.5, 1.0)]
        found = rows(g, "UNWIND range(0, 199) AS i "
                        "RETURN vector.similarity.euclidean([i, 0], [0, 0])")
        assert found == [(1 / (1 + i * i),) for i in range(200)]
        fails(g, "MATCH (n:Doc) RETURN vector.similarity.cosine(n.emb, $q)",
              r"takes two lists of the same length, not of 3 and 2 numbers", {"q": [1.0, 0.0]})

    def test_the_cosine_is_that_of_vector_search(self, g):
        # vector_search() scores the cosine itself; the two agree exactly
        q = Vector([0.25, 0.5, 1.0])
        search = g.vector_search(q, name="emb")
        expected = {label: (1 + score) / 2 for label, score in zip(search["label"],
                                                                     search["score"])}
        found = dict(rows(g, "MATCH (n:Doc) WHERE n.name <> 'D' "
                             "RETURN n.name, vector.similarity.cosine(n.emb, $q)", {"q": q}))
        assert found == {label: expected[label] for label in "ABC"}

    def test_very_large_and_small_values(self, g):
        # values whose squares overflow or vanish still have a cosine
        assert value(g, "RETURN vector.similarity.cosine([1e200, 1e200], [1e200, 0])") == (
            pytest.approx((1 + math.sqrt(0.5)) / 2))
        assert value(g, "RETURN vector.similarity.cosine([1e-200], [3e-200])") == 1.0
        assert value(g, "RETURN vector.similarity.euclidean([1e200], [-1e200])") == 0.0

    def test_case_and_order_by(self, g):
        assert rows(g, "MATCH (n:Doc) WHERE n.name <> 'D' RETURN n.name "
                       "ORDER BY Vector.Similarity.Cosine(n.emb, [0, 1, 0]) DESC LIMIT 2") == [
            ("C",), ("B",)]

    def test_a_float_column(self, g):
        df = g.match("MATCH (n:Doc) RETURN vector.similarity.euclidean(n.emb, [1, 0, 0]) AS s")
        assert df.schema["s"] == pl.Float64

    @pytest.mark.parametrize("text, message", [
        ("RETURN vector.similarity.cosine([1, 2])",
         r"vector.similarity.cosine\(\) takes two arguments, not 1"),
        ("RETURN vector.similarity.cosine([1, 2], [1])",
         r"vector.similarity.cosine\(\) takes two lists of the same length, not of 2 and 1 "
         r"numbers \(line 1, column 8\)"),
        ("RETURN vector.similarity.euclidean([], [1])",
         r"vector.similarity.euclidean\(\) takes two lists of numbers, but the first argument "
         r"is empty"),
        ("RETURN Vector.Similarity.Cosine([1, 2], 3)",
         r"Vector.Similarity.Cosine\(\) takes two lists of numbers, but the second argument is "
         r"3"),
        ("RETURN vector.similarity.cosine('ab', [1, 2])", r"the first argument is 'ab'"),
        ("RETURN vector.similarity.cosine([1, true], [1, 2])",
         r"takes two lists of numbers, but item 1 of the first argument is true"),
        ("RETURN vector.similarity.cosine([1, 2], [1, null])",
         r"item 1 of the second argument is null"),
        ("RETURN vector.similarity.cosine([1, 2], ['x', 2])",
         r"item 0 of the second argument is 'x'"),
        ("RETURN vector.similarity.cosine([1, 0.0 / 0.0], [1, 2])",
         r"takes two lists of finite numbers, but item 1 of the first argument is nan"),
        ("RETURN vector.similarity.euclidean([1, 2], [1, 10 ^ 400])",
         r"takes two lists of finite numbers, but item 1 of the second argument is inf"),
    ])
    def test_errors(self, g, text, message):
        fails(g, text, message)

    def test_an_int_too_large_for_a_float(self, g):
        fails(g, "RETURN vector.similarity.cosine([1, 2], $q)",
              r"takes two lists of finite numbers, but item 0 of the second argument is",
              {"q": [10 ** 400, 1]})


# =============================================================================
# Stored vectors as lists
# =============================================================================


class TestVectorsAsLists:
    def test_size_subscripts_and_slices(self, g):
        assert rows(g, "MATCH (n {name: 'B'}) RETURN size(n.emb), n.emb[0], n.emb[-2], "
                       "n.emb[1..], n.emb[5], head(n.emb), last(n.emb)") == [
            (3, 0.5, 0.5, [0.5, 0.0], None, 0.5, 0.0)]

    def test_comprehensions_predicates_and_reduce(self, g):
        assert rows(g, "MATCH (n {name: 'B'}) RETURN [x IN n.emb WHERE x > 0 | x * 2], "
                       "any(x IN n.emb WHERE x > 0.4), all(x IN n.emb WHERE x > 0), "
                       "reduce(s = 0.0, x IN n.emb | s + x), 0.5 IN n.emb") == [
            ([1.0, 1.0], True, False, 1.0, True)]

    def test_unwind(self, g):
        assert rows(g, "MATCH (n {name: 'A'}) UNWIND n.emb AS x RETURN x") == [
            (1.0,), (0.0,), (0.0,)]

    def test_equal_to_a_list(self, g):
        assert rows(g, "MATCH (n) WHERE n.emb = [0, 1, 0] RETURN n.name") == [("C",)]
        assert rows(g, "MATCH (n) WHERE n.emb = $v RETURN n.name", {"v": [1.0, 0.0, 0.0]}) == [
            ("A",)]
        assert rows(g, "MATCH (n) WHERE n.emb IN [[0.5, 0.5, 0.0]] RETURN n.name") == [("B",)]

    def test_concatenation(self, g):
        assert value(g, "MATCH (n {name: 'C'}) RETURN n.emb + [2.0]") == [0.0, 1.0, 0.0, 2.0]

    def test_distinct_and_grouping(self, g):
        # a vector and the list of its values are the same
        assert value(g, "MATCH (n {name: 'A'}) UNWIND [n.emb, [1.0, 0.0, 0.0]] AS v "
                        "RETURN count(DISTINCT v)") == 1

    def test_a_list_index_is_an_integer(self, g):
        fails(g, "MATCH (n {name: 'A'}) RETURN n.emb['x']", r"a list's index is an integer")
        fails(g, "MATCH (n {name: 'A'}) RETURN n.emb.x",
              r"can't read the property 'x' of \[1.0, 0.0, 0.0\]")

    def test_a_column_of_vectors_is_an_array_column(self, g):
        df = g.match("MATCH (n:Doc) RETURN n.emb AS e")
        assert df.schema["e"] == pl.Array(pl.Float32, 3)

    def test_beside_lists_vectors_are_lists(self, g):
        df = g.match("MATCH (n:Doc) RETURN CASE n.name WHEN 'A' THEN [9.0] ELSE n.emb END AS e "
                     "ORDER BY n.name")
        assert df.schema["e"] == pl.List(pl.Float64)
        assert df["e"].to_list() == [[9.0], [0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]

    def test_in_lists_and_maps_vectors_are_lists(self, g):
        found = rows(g, "MATCH (n {name: 'C'}) RETURN [n.emb], {e: n.emb}, collect(n.emb), "
                        "properties(n).emb")
        assert found == [([[0.0, 1.0, 0.0]], {"e": [0.0, 1.0, 0.0]}, [[0.0, 1.0, 0.0]],
                          Vector([0.0, 1.0, 0.0]))]
        assert all(type(v) is list for v in (found[0][0][0], found[0][1]["e"], found[0][2][0]))


# =============================================================================
# CALL db.index.vector.queryNodes()
# =============================================================================


def query_nodes(g, k, q, rest="RETURN node.name, score"):
    """The rows of `queryNodes()` over `emb`, with the `k` nodes closest to `q`."""
    return rows(g, f"CALL db.index.vector.queryNodes('emb', {k}, $q) YIELD node, score {rest}",
                {"q": q})


class TestQueryNodes:
    def test_the_closest_nodes(self, g):
        assert query_nodes(g, 2, [1, 0.25, 0]) == [
            ("A", pytest.approx((1 + 1 / math.sqrt(1.0625)) / 2)),
            ("B", pytest.approx((1 + 1.25 / math.sqrt(2 * 1.0625)) / 2))]

    def test_zero_vectors_and_nodes_without_one_are_left_out(self, g):
        assert [name for name, _ in query_nodes(g, 10, [1, 1, 1])] == ["B", "A", "C"]

    def test_ties_go_in_id_order(self, g):
        # A and C are as close to [1, 1, 0] as each other
        assert [name for name, _ in query_nodes(g, 3, [1, 1, 0])] == ["B", "A", "C"]

    def test_standalone(self, g):
        df = g.match("CALL db.index.vector.queryNodes('emb', 1, [0, 1, 0])")
        assert df.columns == ["node", "score"]
        assert df.schema["node"] == pl.Int64 and df.schema["score"] == pl.Float64
        assert df.rows() == [(g.get_node("C").id, 1.0)]
        df = g.match("CALL db.index.vector.queryNodes('emb', 1, [0, 1, 0]) YIELD *")
        assert df.rows() == [(g.get_node("C").id, 1.0)]

    def test_the_scores_are_those_of_the_functions(self, g):
        q = Vector([0.25, 0.5, 1.0])
        found = dict(query_nodes(g, 3, q))
        expected = dict(rows(g, "MATCH (n:Doc) WHERE n.name <> 'D' "
                                "RETURN n.name, vector.similarity.cosine(n.emb, $q)", {"q": q}))
        assert found == expected
        search = g.vector_search(q, name="emb", k=3)
        assert list(found) == search["label"].to_list()
        assert list(found.values()) == [(1 + s) / 2 for s in search["score"]]

    def test_yield_as_and_where(self, g):
        assert rows(g, "CALL db.index.vector.queryNodes('emb', 3, [1, 0, 0]) "
                       "YIELD node AS doc, score AS s WHERE s < 1 RETURN doc.name, s") == [
            ("B", pytest.approx((1 + math.sqrt(0.5)) / 2)), ("C", 0.5)]

    def test_the_node_is_a_node(self, g):
        assert query_nodes(g, 1, [1, 0, 0], "MATCH (node)-[:CITES]->(m) "
                                            "RETURN labels(node), node:Doc, m.name") == [
            (["Doc"], True, "B")]

    def test_arguments_of_each_row(self, g):
        assert rows(g, "MATCH (n:Doc) WHERE n.name IN ['A', 'C'] "
                       "CALL db.index.vector.queryNodes('emb', 2, n.emb) YIELD node "
                       "RETURN n.name, node.name ORDER BY n.name, node.name") == [
            ("A", "A"), ("A", "B"), ("C", "B"), ("C", "C")]

    def test_in_a_subquery(self, g):
        assert rows(g, "MATCH (n:Doc) WHERE n.name IN ['A', 'C'] CALL (n) { "
                       "CALL db.index.vector.queryNodes('emb', 2, n.emb) YIELD node, score "
                       "WHERE node <> n RETURN node.name AS other } "
                       "RETURN n.name, other ORDER BY n.name") == [("A", "B"), ("C", "B")]

    def test_optional(self, g):
        assert rows(g, "MATCH (n:Note) OPTIONAL CALL db.index.vector.queryNodes('emb', 3, "
                       "[1, 0, 0]) YIELD node, score WHERE score > 2 RETURN n.name, node, "
                       "score") == [("E", None, None)]

    def test_more_than_there_are(self, g):
        assert len(query_nodes(g, 100, [0, 0, 1])) == 3

    def test_parameters(self, g):
        np = pytest.importorskip("numpy")
        for q in ([0, 1, 0], (0, 1, 0), Vector([0, 1, 0]), np.array([0.0, 1.0, 0.0]),
                  pl.Series([0.0, 1.0, 0.0])):
            assert query_nodes(g, 1, q) == [("C", 1.0)]
        assert rows(g, "CALL db.index.vector.queryNodes($index, $k, $q) YIELD node "
                       "RETURN node.name", {"index": "emb", "k": 1, "q": [0, 1, 0]}) == [("C",)]

    def test_a_langchain_retrieval_query(self, g):
        # as langchain-neo4j's Neo4jVector retrieves, with its default retrieval query
        text = ("CALL db.index.vector.queryNodes($index, $k, $embedding) YIELD node, score "
                "WITH node, score ORDER BY score DESC LIMIT $k "
                "RETURN node.`text` AS text, score, "
                "node {.*, `text`: Null, `emb`: Null, id: Null } AS metadata")
        df = g.match(text, params={"index": "emb", "k": 2, "embedding": [1.0, 0.0, 0.0]})
        assert df["text"].to_list() == ["alpha", "beta"]
        assert df["metadata"].to_list() == [
            {"name": "A", "text": None, "emb": None, "id": None},
            {"name": "B", "text": None, "emb": None, "id": None}]

    @pytest.mark.parametrize("args, message", [
        ("'emb', 2", r"db.index.vector.queryNodes\(\) takes three arguments, the index name, "
                     r"the number of nodes and the query vector, not 2 \(line 1, column 1\)"),
        ("1, 2, [1, 0, 0]", r"db.index.vector.queryNodes\(\) takes the index name as a string, "
                            r"the attribute that holds the vectors, not 1 \(line 1, column 33\)"),
        ("'emb', 0, [1, 0, 0]", r"takes the number of nodes as a positive integer, not 0 "
                                r"\(line 1, column 40\)"),
        ("'emb', 2.0, [1, 0, 0]", r"as a positive integer, not 2.0"),
        ("'emb', true, [1, 0, 0]", r"as a positive integer, not true"),
        ("'emb', null, [1, 0, 0]", r"as a positive integer, not null"),
        ("'emb', 2, null", r"takes a list of numbers, but the query vector is null"),
        ("'emb', 2, 'x'", r"takes a list of numbers, but the query vector is 'x'"),
        ("'emb', 2, []", r"takes a list of numbers, but the query vector is empty"),
        ("'emb', 2, [1, 'x', 0]", r"but item 1 of the query vector is 'x' \(line 1, column 43\)"),
        ("'emb', 2, [1, 0.0 / 0.0, 0]",
         r"takes a list of finite numbers, but item 1 of the query vector is nan"),
        ("'emb', 2, [1e300, 0, 0]", r"the query vector of db.index.vector.queryNodes\(\) can't "
                                    r"be a Vector: .*too large"),
        ("'emb', 2, [0, 0, 0]", r"the query vector of db.index.vector.queryNodes\(\) is all "
                                r"zeros, so it has no cosine similarity"),
        ("'emb', 2, [1, 0]", r"the query vector has 2 values, but the 'emb' vectors have 3"),
        ("'vector', 2, [1, 0, 0]", r"no node has a vector in the attribute 'vector', which the "
                                   r"index name stands for; the attributes with vectors are "
                                   r"`emb` \(line 1, column 33\)"),
    ])
    def test_errors(self, g, args, message):
        fails(g, f"CALL db.index.vector.queryNodes({args})", message)

    def test_a_graph_without_vectors(self):
        g = ec.from_cypher("CREATE (a {name: 'A', emb: [1.0, 0.0]})")
        fails(g, "CALL db.index.vector.queryNodes('other', 1, [1, 0])",
              r"no node has a vector in the attribute 'other', which the index name stands for; "
              r"set_node_vectors\(\) gives nodes vectors")
        # a list isn't a vector
        fails(g, "CALL db.index.vector.queryNodes('emb', 1, [1, 0])",
              r"""node "A"'s "emb" is a list, not a Vector; set_node_vectors\(\) stores """
              r"vectors \(line 1, column 33\)")

    @pytest.mark.parametrize("text, message", [
        ("MATCH (n) CALL db.index.vector.queryNodes('emb', 1, [1, 0, 0]) RETURN n",
         r"CALL db.index.vector.queryNodes\(...\) in a larger query needs YIELD to name the "
         r"columns it uses \(not YIELD \*\), as in CALL db.index.vector.queryNodes\(...\) YIELD "
         r"node, score"),
        ("CALL db.index.vector.queryNodes('emb', 1, [1, 0, 0]) YIELD nodes RETURN nodes",
         r"db.index.vector.queryNodes\(\) has no column `nodes`; its columns are `node` and "
         r"`score`"),
        ("MATCH (node) CALL db.index.vector.queryNodes('emb', 1, [1, 0, 0]) YIELD node "
         "RETURN node", r"the variable `node` is already defined"),
        ("CALL db.index.vector.queryNodes('emb', 1, m.emb) YIELD node RETURN node",
         r"`m` isn't defined"),
        ("CALL db.index.vector.queryRelationships('emb', 1, [1, 0, 0])",
         r"the procedure db.index.vector.queryRelationships\(\) isn't supported; CALL only runs "
         r"db.schema.visualization\(\) or db.index.vector.queryNodes\(\); for the same rows, "
         r"write MATCH \(\)-\[r\]->\(\) WITH r, vector.similarity.cosine\(r.embedding, \$query\) "
         r"AS score WHERE score IS NOT NULL RETURN r, score ORDER BY score DESC LIMIT 10"),
    ])
    def test_query_errors(self, g, text, message):
        fails(g, text, message)
