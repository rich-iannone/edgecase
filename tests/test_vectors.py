"""Tests for node vectors: the Vector class, set_node_vectors(), get_node_vectors(),
vector_search(), add_knn_edges() and find_duplicate_nodes(method="vector")."""

import ast
import copy
import inspect
import json
import math
import pickle
from pathlib import Path

import edgecase as ec
import edgecase.vectors as ec_vectors
import numpy as np
import polars as pl
import pytest
from edgecase._core import vector_knn_pairs, vector_top_k
from edgecase.errors import NodeNotFoundError
from hypothesis import given, settings
from hypothesis import strategies as st

CHARACTERS = ["Scrooge", "Marley", "Ghost of Christmas Past", "Bob Cratchit", "Tiny Tim", "Fred"]
EMBEDDINGS = [
    [0.9, 0.3, 0.1],
    [0.6, 0.9, 0.0],
    [0.1, 1.0, 0.2],
    [0.3, 0.0, 0.9],
    [0.0, 0.1, 1.0],
    [0.2, 0.1, 0.8],
]


def _carol(directed=False):
    g = ec.Graph(directed=directed).add_nodes(CHARACTERS)
    g.set_node_vectors("embedding", EMBEDDINGS)
    return g


def _random_graph(n, dim, seed, directed=False):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(n, dim)).astype(np.float32)
    g = ec.Graph(directed=directed).add_nodes([f"n{i}" for i in range(n)])
    g.set_node_vectors("emb", matrix)
    return g, matrix.astype(np.float64)


# Brute-force references, in float64 from the float32 values


def _scores(matrix, query, metric):
    if metric == "dot":
        return matrix @ query
    if metric == "euclidean":
        return np.sqrt(((matrix - query) ** 2).sum(axis=1))
    # As Rust has it, so that vectors with equal cosines tie exactly
    norms = np.sqrt((matrix**2).sum(axis=1) * (query**2).sum())
    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = np.where(norms == 0, 0.0, (matrix @ query) / norms)
    return np.clip(cosine, -1.0, 1.0)


def _ranked(scores, metric, skip=None, threshold=None, k=None):
    order = [i for i in range(len(scores)) if i != skip]
    if threshold is not None:
        if metric == "euclidean":
            order = [i for i in order if scores[i] <= threshold]
        else:
            order = [i for i in order if scores[i] >= threshold]
    sign = 1 if metric == "euclidean" else -1
    order.sort(key=lambda i: (sign * scores[i], i))
    return order if k is None else order[:k]


def _knn_pairs(matrix, k, metric, threshold=None):
    pairs = {}
    for i in range(len(matrix)):
        scores = _scores(matrix, matrix[i], metric)
        for j in _ranked(scores, metric, skip=i, threshold=threshold, k=k):
            pairs[(min(i, j), max(i, j))] = scores[j]
    return pairs


def _vector_attr(g, label, name="embedding"):
    return g.get_node(label).attributes.get(name)


# The Vector class


class TestVector:
    def test_values_read_back_as_the_shortest_decimal(self):
        v = ec.Vector([0.1, 0.2, 0.3])
        assert v.tolist() == [0.1, 0.2, 0.3]
        assert v[0] == 0.1
        assert repr(v) == "Vector([0.1, 0.2, 0.3])"

    def test_values_are_stored_as_float32(self):
        v = ec.Vector([1 / 3])
        assert v[0] != 1 / 3
        assert float(np.float32(v[0])) == float(np.float32(1 / 3))

    def test_construction_from_iterables(self):
        assert ec.Vector((1, 2)) == ec.Vector([1.0, 2.0])
        assert ec.Vector(range(3)).tolist() == [0.0, 1.0, 2.0]
        assert ec.Vector(x for x in [4, 5]).tolist() == [4.0, 5.0]
        assert ec.Vector(np.array([0.5, 0.25], dtype=np.float32)).tolist() == [0.5, 0.25]
        v = ec.Vector([1, 2])
        assert ec.Vector(v) is not None and ec.Vector(v) == v

    @pytest.mark.parametrize("bad", ["abc", b"abc", 3, None, 1.5])
    def test_not_an_iterable_of_numbers(self, bad):
        with pytest.raises(TypeError):
            ec.Vector(bad)

    def test_non_numbers_inside(self):
        with pytest.raises(TypeError):
            ec.Vector([1, "a"])

    @pytest.mark.parametrize("bad", [[], [math.nan], [1.0, math.inf], [-math.inf], [1e40], [-1e39]])
    def test_empty_or_not_finite(self, bad):
        with pytest.raises(ValueError):
            ec.Vector(bad)

    def test_too_large_says_so(self):
        with pytest.raises(ValueError, match="too large"):
            ec.Vector([1.0, 1e40])

    def test_len_index_slice_iter(self):
        v = ec.Vector([1, 2, 3, 4])
        assert len(v) == 4
        assert v[-1] == 4.0
        assert v[1:3] == [2.0, 3.0]
        assert v[::-1] == [4.0, 3.0, 2.0, 1.0]
        assert list(v) == [1.0, 2.0, 3.0, 4.0]
        with pytest.raises(IndexError):
            v[4]
        with pytest.raises(IndexError):
            v[-5]
        with pytest.raises(TypeError):
            v["a"]

    def test_long_repr(self):
        assert repr(ec.Vector(range(10))) == "Vector([0.0, 1.0, 2.0, ..., 9.0], dim=10)"
        assert repr(ec.Vector(range(6))) == "Vector([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])"

    def test_equality_and_hash(self):
        a, b = ec.Vector([1, 2]), ec.Vector([1.0, 2.0])
        assert a == b and hash(a) == hash(b)
        assert a != ec.Vector([1, 2, 0])
        assert a != [1.0, 2.0]
        assert ec.Vector([0.0]) == ec.Vector([-0.0])
        assert hash(ec.Vector([0.0])) == hash(ec.Vector([-0.0]))
        assert len({a, b, ec.Vector([2, 1])}) == 2

    def test_immutable(self):
        v = ec.Vector([1, 2])
        with pytest.raises((TypeError, AttributeError)):
            v[0] = 5
        with pytest.raises(AttributeError):
            v.extra = 1

    def test_pickle_and_copy(self):
        v = ec.Vector([0.1, -2.5, 3e-8])
        assert pickle.loads(pickle.dumps(v)) == v
        assert copy.copy(v) is v
        assert copy.deepcopy(v) is v

    def test_numpy(self):
        v = ec.Vector([0.1, 0.2])
        array = np.asarray(v)
        assert array.dtype == np.float32
        assert array.tolist() == pytest.approx([0.1, 0.2])
        assert np.asarray(v, dtype=np.float64).dtype == np.float64
        assert np.array([v, v]).shape == (2, 2)

    def test_docstring_matches_the_stub(self):
        stub = Path(ec_vectors.__file__).parent / "_core.pyi"
        tree = ast.parse(stub.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Vector")
        assert inspect.cleandoc(ec.Vector.__doc__) == ast.get_docstring(cls)


# Conversions


class TestConversions:
    def test_as_vectors_from_numpy_lists_and_series(self):
        rows = [[1, 2], [3, 4]]
        expected = [ec.Vector([1, 2]), ec.Vector([3, 4])]
        assert ec_vectors.as_vectors(np.array(rows)) == expected
        assert ec_vectors.as_vectors(np.array(rows, dtype=np.float64)) == expected
        assert ec_vectors.as_vectors(rows) == expected
        series = pl.Series(rows, dtype=pl.Array(pl.Float32, 2))
        assert ec_vectors.as_vectors(series) == expected
        assert ec_vectors.as_vectors(pl.Series(rows)) == expected
        assert ec_vectors.as_vectors([[1, 2], None]) == [ec.Vector([1, 2]), None]

    def test_as_vectors_rejects(self):
        with pytest.raises(ValueError):
            ec_vectors.as_vectors(np.zeros(3))
        with pytest.raises(ValueError):
            ec_vectors.as_vectors(np.zeros((2, 0)))
        with pytest.raises(TypeError):
            ec_vectors.as_vectors(np.array([["a", "b"]]))
        with pytest.raises(TypeError):
            ec_vectors.as_vectors("ab")
        with pytest.raises(TypeError):
            ec_vectors.as_vectors(ec.Vector([1]))
        with pytest.raises(ValueError):
            ec_vectors.as_vectors(np.array([[1.0, np.nan]]))

    def test_without_numpy(self, monkeypatch):
        monkeypatch.setattr(ec_vectors, "_numpy", lambda: None)
        g = ec.Graph().add_nodes(["a", "b"])
        g.set_node_vectors("v", [[1, 2], [3, 4]])
        assert _vector_attr(g, "b", "v") == ec.Vector([3, 4])
        df = g.get_node_vectors("v")
        assert df.schema["v"] == pl.Array(pl.Float32, 2)
        assert df["v"].to_list() == [[1.0, 2.0], [3.0, 4.0]]
        series = pl.Series([[1, 2]], dtype=pl.Array(pl.Float32, 2))
        assert ec_vectors.as_vectors(series) == [ec.Vector([1, 2])]

    def test_vector_series(self):
        series = ec_vectors.vector_series("v", [ec.Vector([1, 2]), None])
        assert series.dtype == pl.Array(pl.Float32, 2)
        assert series.to_list() == [[1.0, 2.0], None]
        mixed = ec_vectors.vector_series("v", [ec.Vector([1, 2]), ec.Vector([1])])
        assert mixed.dtype == pl.List(pl.Float32)


# set_node_vectors() and get_node_vectors()


class TestSetAndGet:
    def test_rows_pair_with_sorted_ids(self):
        g = _carol()
        for label, row in zip(CHARACTERS, EMBEDDINGS):
            assert _vector_attr(g, label) == ec.Vector(row)

    def test_rows_pair_with_nodes(self):
        g = ec.Graph().add_nodes(["a", "b", "c"])
        g.set_node_vectors("v", [[1, 0], [0, 1]], nodes=["c", 1])
        assert _vector_attr(g, "c", "v") == ec.Vector([1, 0])
        assert _vector_attr(g, "a", "v") == ec.Vector([0, 1])
        assert "v" not in (g.get_node("b").attributes or {})

    def test_dict(self):
        g = _carol()
        g.set_node_vectors("embedding", {"Scrooge": [0.3, 0.6, 0.8], 2: None})
        assert _vector_attr(g, "Scrooge") == ec.Vector([0.3, 0.6, 0.8])
        assert _vector_attr(g, "Marley") == ec.Vector(EMBEDDINGS[1])

    def test_none_rows_are_skipped(self):
        g = ec.Graph().add_nodes(["a", "b"])
        g.set_node_vectors("v", [[1, 2], None])
        assert "v" not in (g.get_node("b").attributes or {})

    def test_errors(self):
        g = ec.Graph().add_nodes(["a", "b"])
        with pytest.raises(ValueError, match="each of the 2 nodes"):
            g.set_node_vectors("v", [[1, 2]])
        with pytest.raises(ValueError, match="same length"):
            g.set_node_vectors("v", [[1, 2], [1, 2, 3]])
        with pytest.raises(ValueError, match="dict names its own nodes"):
            g.set_node_vectors("v", {"a": [1]}, nodes=["a"])
        with pytest.raises(TypeError):
            g.set_node_vectors(1, [[1], [2]])
        with pytest.raises(NodeNotFoundError):
            g.set_node_vectors("v", {"zzz": [1]})
        assert "v" not in (g.get_node("a").attributes or {})

    def test_get_node_vectors(self):
        g = _carol()
        g.set_node_attrs("embedding", None, nodes=["Fred"])
        df = g.get_node_vectors("embedding")
        assert df.columns == ["id", "label", "embedding"]
        assert df["label"].to_list() == CHARACTERS[:5]
        assert df.schema["embedding"] == pl.Array(pl.Float32, 3)
        np.testing.assert_allclose(df["embedding"].to_numpy(), EMBEDDINGS[:5], rtol=1e-6)

    def test_get_node_vectors_errors(self):
        g = ec.Graph().add_nodes(["a", "b"])
        with pytest.raises(ValueError, match="no node has a vector"):
            g.get_node_vectors("v")
        g.set_node_attrs("v", {"a": [1, 2]})
        with pytest.raises(TypeError, match="set_node_vectors"):
            g.get_node_vectors("v")

    def test_get_node_df_has_an_array_column(self):
        df = _carol().get_node_df()
        assert df.schema["embedding"] == pl.Array(pl.Float32, 3)

    def test_step(self):
        g = _carol()
        step = g.steps[-1]
        assert step.method == "set_node_vectors"
        assert "6 node(s), 3 values each" in step.code


# vector_search()


class TestVectorSearch:
    @pytest.mark.parametrize("metric", ["cosine", "dot", "euclidean"])
    @pytest.mark.parametrize("seed", range(4))
    def test_matches_brute_force(self, metric, seed):
        g, matrix = _random_graph(60, 16, seed)
        rng = np.random.default_rng(seed + 100)
        query = rng.normal(size=16).astype(np.float32)
        found = g.vector_search(query, "emb", k=7, metric=metric)
        scores = _scores(matrix, query.astype(np.float64), metric)
        expected = _ranked(scores, metric, k=7)
        assert found["id"].to_list() == [i + 1 for i in expected]
        column = "distance" if metric == "euclidean" else "score"
        assert found[column].to_list() == pytest.approx(scores[expected], rel=1e-9, abs=1e-12)

    @pytest.mark.parametrize("metric", ["cosine", "dot", "euclidean"])
    def test_node_query_leaves_the_node_out(self, metric):
        g, matrix = _random_graph(40, 8, 7)
        found = g.vector_search("n5", "emb", k=None, metric=metric)
        expected = _ranked(_scores(matrix, matrix[5], metric), metric, skip=5)
        assert found["id"].to_list() == [i + 1 for i in expected]
        assert 6 not in found["id"].to_list()

    def test_node_query_by_id(self):
        g = _carol()
        assert g.vector_search(5, "embedding", k=2)["label"].to_list() == [
            "Fred",
            "Bob Cratchit",
        ]

    @pytest.mark.parametrize("metric,threshold", [("cosine", 0.9), ("euclidean", 0.5)])
    def test_threshold(self, metric, threshold):
        g, matrix = _random_graph(50, 4, 3)
        found = g.vector_search("n0", "emb", k=None, metric=metric, threshold=threshold)
        expected = _ranked(_scores(matrix, matrix[0], metric), metric, skip=0, threshold=threshold)
        assert found["id"].to_list() == [i + 1 for i in expected]

    def test_example_scores(self):
        found = _carol().vector_search([0.4, 0.9, 0.0], "embedding", k=3)
        assert found["label"].to_list() == ["Marley", "Ghost of Christmas Past", "Scrooge"]
        assert found["score"].round(4).to_list() == [0.9856, 0.9314, 0.6706]

    def test_types_and_nodes(self):
        g = _carol()
        g.set_node_attrs("type", {"Marley": "Ghost", "Fred": "Person"})
        g.set_node_attrs("type", {"Ghost of Christmas Past": ["Person", "Ghost"]})
        ghosts = g.vector_search("Scrooge", "embedding", types="Ghost")
        assert sorted(ghosts["label"].to_list()) == ["Ghost of Christmas Past", "Marley"]
        some = g.vector_search("Scrooge", "embedding", nodes=["Tiny Tim", "Fred", "Scrooge"])
        assert some["label"].to_list() == ["Fred", "Tiny Tim"]
        both = g.vector_search("Scrooge", "embedding", types=["Person"], nodes=["Fred", "Marley"])
        assert both["label"].to_list() == ["Fred"]
        none = g.vector_search("Scrooge", "embedding", types="Ghost", nodes=[])
        assert none.height == 0

    def test_nodes_without_vectors_are_left_out(self):
        g = _carol()
        g.add_node("Belle")
        found = g.vector_search("Scrooge", "embedding", k=None)
        assert "Belle" not in found["label"].to_list()
        assert found.height == 5

    def test_more_k_than_nodes(self):
        assert _carol().vector_search("Scrooge", "embedding", k=100).height == 5

    def test_zero_vector_scores_zero(self):
        g = ec.Graph().add_nodes(["a", "b"])
        g.set_node_vectors("v", [[0, 0], [1, 0]])
        assert g.vector_search([1, 0], "v")["score"].to_list() == [1.0, 0.0]
        assert g.vector_search([0, 0], "v")["score"].to_list() == [0.0, 0.0]

    def test_ties_go_to_the_smaller_id(self):
        g = ec.Graph().add_nodes(["a", "b", "c"])
        g.set_node_vectors("v", [[1, 0], [1, 0], [1, 0]])
        assert g.vector_search([1, 0], "v", k=2)["id"].to_list() == [1, 2]

    def test_columns(self):
        found = _carol().vector_search("Scrooge", "embedding", metric="euclidean")
        assert found.columns == ["id", "label", "distance"]
        assert found.schema["distance"] == pl.Float64
        assert _carol().vector_search("Scrooge", "embedding").columns == ["id", "label", "score"]

    def test_errors(self):
        g = _carol()
        g.add_node("Belle")
        with pytest.raises(NodeNotFoundError, match="embed it"):
            g.vector_search("a miser", "embedding")
        with pytest.raises(NodeNotFoundError):
            g.vector_search(99, "embedding")
        with pytest.raises(ValueError, match="no vector"):
            g.vector_search("Belle", "embedding")
        with pytest.raises(ValueError, match="no node has a vector"):
            g.vector_search([1, 0, 0], "other")
        with pytest.raises(ValueError):
            g.vector_search([1, 0], "embedding")
        with pytest.raises(ValueError):
            g.vector_search([1, 0, 0], "embedding", metric="manhattan")
        for k in [0, -1, 1.5, True]:
            with pytest.raises(ValueError):
                g.vector_search([1, 0, 0], "embedding", k=k)
        with pytest.raises(TypeError):
            g.vector_search([1, 0, 0], "embedding", threshold="high")
        with pytest.raises(TypeError, match="a vector or a node"):
            g.vector_search({"a": 1}, "embedding")

    def test_step(self):
        g = _carol()
        g.vector_search("Tiny Tim", "embedding", k=2)
        step = g.steps[-1]
        assert step.method == "vector_search"
        assert step.code == "G.vector_search('Tiny Tim', 'embedding', k=2)"
        assert step.delta.nodes_selected == ["Fred", "Bob Cratchit"]
        g.vector_search([1, 0, 0], "embedding", nodes=["Fred", "Marley"], types="x")
        assert g.steps[-1].code == (
            "G.vector_search(<vector>, 'embedding', types='x', nodes=<2 nodes>)"
        )


# add_knn_edges()


def _edge_set(g):
    return {
        (min(s, t), max(s, t)): (w, attrs)
        for s, t, w, attrs in (
            (e.source, e.target, e.weight, e.attributes) for e in map(g.get_edge, g.get_edge_ids())
        )
    }


class TestAddKnnEdges:
    @pytest.mark.parametrize("metric", ["cosine", "dot", "euclidean"])
    @pytest.mark.parametrize("k", [1, 3])
    def test_matches_brute_force(self, metric, k):
        g, matrix = _random_graph(40, 8, k)
        g.add_knn_edges("emb", k=k, metric=metric)
        expected = _knn_pairs(matrix, k, metric)
        edges = _edge_set(g)
        assert set(edges) == {(i + 1, j + 1) for i, j in expected}
        for (i, j), score in expected.items():
            weight, attrs = edges[(i + 1, j + 1)]
            assert weight == pytest.approx(score, rel=1e-9, abs=1e-12)
            assert attrs == {"rel": "SIMILAR_TO"}

    def test_threshold(self):
        g, matrix = _random_graph(40, 4, 11)
        g.add_knn_edges("emb", k=4, threshold=0.8)
        expected = _knn_pairs(matrix, 4, "cosine", threshold=0.8)
        assert set(_edge_set(g)) == {(i + 1, j + 1) for i, j in expected}

    def test_example(self):
        g = _carol()
        g.add_knn_edges("embedding", k=1)
        pairs = {(g.get_label_from_id(s), g.get_label_from_id(t)) for s, t in _edge_set(g)}
        assert pairs == {
            ("Scrooge", "Marley"),
            ("Marley", "Ghost of Christmas Past"),
            ("Bob Cratchit", "Fred"),
            ("Tiny Tim", "Fred"),
        }

    def test_joined_pairs_get_no_extra_edge(self):
        g = _carol(directed=True)
        g.add_edge("Marley", "Scrooge", rel="HAUNTS")
        g.add_knn_edges("embedding", k=1)
        edges = [g.get_edge(e) for e in g.get_edge_ids()]
        between = [e for e in edges if {e.source, e.target} == {1, 2}]
        assert len(between) == 1 and between[0].attributes["rel"] == "HAUNTS"
        assert g.count_edges() == 4
        # A second call adds nothing new
        g.add_knn_edges("embedding", k=1)
        assert g.count_edges() == 4

    def test_edges_go_from_the_smaller_id(self):
        g = _carol(directed=True)
        g.add_knn_edges("embedding", k=2)
        assert all(e.source < e.target for e in map(g.get_edge, g.get_edge_ids()))

    def test_rel_none(self):
        g = _carol()
        g.add_knn_edges("embedding", k=1, rel=None)
        assert all(not (attrs or {}).get("rel") for _, attrs in _edge_set(g).values())

    def test_nodes_without_vectors_are_left_out(self):
        g = _carol()
        g.add_node("Belle")
        g.add_knn_edges("embedding", k=3)
        assert g.get_degree("Belle") == 0

    def test_errors(self):
        g = _carol()
        for k in [0, 2.0, False, None]:
            with pytest.raises(ValueError):
                g.add_knn_edges("embedding", k=k)
        with pytest.raises(TypeError):
            g.add_knn_edges("embedding", threshold="0.5")
        with pytest.raises(TypeError):
            g.add_knn_edges("embedding", rel=5)
        with pytest.raises(ValueError):
            g.add_knn_edges("embedding", metric="nope")
        with pytest.raises(ValueError, match="no node has a vector"):
            g.add_knn_edges("other")
        assert g.count_edges() == 0

    def test_step(self):
        g = _carol()
        g.add_knn_edges("embedding", k=1)
        step = g.steps[-1]
        assert step.method == "add_knn_edges"
        assert step.code == "G.add_knn_edges('embedding', k=1)"
        assert len(step.delta.edges_added) == 4
        assert step.narration == "add_knn_edges() joined 4 pairs of similar nodes."

    @settings(max_examples=40, deadline=None)
    @given(
        rows=st.lists(
            st.lists(st.integers(-3, 3), min_size=3, max_size=3), min_size=2, max_size=12
        ),
        k=st.integers(1, 4),
        metric=st.sampled_from(["cosine", "dot", "euclidean"]),
    )
    def test_knn_pairs_property(self, rows, k, metric):
        # Small integer vectors give many ties, which must break by index
        vectors = [ec.Vector(row) for row in rows]
        matrix = np.array(rows, dtype=np.float64)
        expected = _knn_pairs(matrix, k, metric)
        got = vector_knn_pairs(vectors, k, metric)
        assert [(i, j) for i, j, _ in got] == sorted(expected)
        assert [s for _, _, s in got] == pytest.approx(
            [expected[(i, j)] for i, j, _ in got], rel=1e-9, abs=1e-12
        )

    @settings(max_examples=40, deadline=None)
    @given(
        rows=st.lists(
            st.lists(st.integers(-3, 3), min_size=2, max_size=2), min_size=1, max_size=12
        ),
        query=st.lists(st.integers(-3, 3), min_size=2, max_size=2),
        k=st.one_of(st.none(), st.integers(1, 5)),
        metric=st.sampled_from(["cosine", "dot", "euclidean"]),
    )
    def test_top_k_property(self, rows, query, k, metric):
        vectors = [ec.Vector(row) for row in rows]
        scores = _scores(np.array(rows, dtype=np.float64), np.array(query, float), metric)
        got = vector_top_k(vectors, ec.Vector(query), k, metric)
        assert [i for i, _ in got] == _ranked(scores, metric, k=k)


# find_duplicate_nodes(method="vector")


class TestFindDuplicates:
    def _graph(self):
        g = ec.Graph().add_nodes(["Scrooge", "the old miser", "Marley", "Fred"])
        g.set_node_vectors(
            "embedding",
            [[0.9, 0.3, 0.1], [0.85, 0.2, 0.15], [0.6, 0.9, 0.0], [0.2, 0.1, 0.8]],
        )
        return g

    def test_pairs(self):
        found = self._graph().find_duplicate_nodes("vector", by="embedding")
        assert found.columns == ["id_1", "id_2", "label_1", "label_2", "score"]
        assert found.select("label_1", "label_2").rows() == [("Scrooge", "the old miser")]
        assert found["score"].round(6).to_list() == [0.993857]

    def test_matches_brute_force(self):
        g, matrix = _random_graph(30, 3, 5)
        found = g.find_duplicate_nodes("vector", by="emb", threshold=0.95)
        expected = {
            (i + 1, j + 1)
            for i in range(30)
            for j in range(i + 1, 30)
            if _scores(matrix[[j]], matrix[i], "cosine")[0] >= 0.95
        }
        assert set(zip(found["id_1"], found["id_2"])) == expected

    def test_threshold_and_same_type(self):
        g = self._graph()
        assert g.find_duplicate_nodes("vector", by="embedding", threshold=0.5).height > 1
        g.set_node_attrs("type", "alias", nodes=["the old miser"])
        assert g.find_duplicate_nodes("vector", by="embedding").height == 0
        assert g.find_duplicate_nodes("vector", by="embedding", same_type=False).height == 1

    def test_groups(self):
        groups = self._graph().find_duplicate_nodes("vector", by="embedding", groups=True)
        assert groups == [["Scrooge", "the old miser"]]

    def test_errors(self):
        g = self._graph()
        with pytest.raises(ValueError, match="by="):
            g.find_duplicate_nodes("vector")
        g.set_node_attrs("note", "x", nodes=["Fred"])
        with pytest.raises(TypeError, match="compares vectors"):
            g.find_duplicate_nodes("vector", by="note")
        with pytest.raises(ValueError):
            g.find_duplicate_nodes("vector", by="embedding", threshold=1.5)
        g.set_node_vectors("embedding", {"Fred": [1, 0]})
        with pytest.raises(ValueError):
            g.find_duplicate_nodes("vector", by="embedding")

    def test_step(self):
        g = self._graph()
        g.find_duplicate_nodes("vector", by="embedding")
        assert g.steps[-1].code == "G.find_duplicate_nodes('vector', by='embedding')"
        g.find_duplicate_nodes("vector", by="embedding", threshold=0.5)
        assert g.steps[-1].code.endswith("threshold=0.5)")


# Vectors go wherever attributes go


def _base():
    g = ec.Graph().add_nodes(["A", "B", "C", "D"])
    g.add_edges([("A", "B"), ("B", "C"), ("C", "D"), ("A", "C")])
    g.set_node_vectors("emb", [[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0, 0, 1]])
    return g


A = ec.Vector([1, 0, 0])

COPIES = {
    "subgraph": lambda g: g.subgraph([1, 2, 3]),
    "to_directed": lambda g: g.to_directed(),
    "to_undirected": lambda g: g.to_directed().to_undirected(),
    "reverse": lambda g: g.to_directed().reverse(),
    "relabel_nodes": lambda g: g.relabel_nodes(lambda s: s),
    "ego_graph": lambda g: g.ego_graph("A"),
    "k_core": lambda g: g.k_core(2),
    "complement": lambda g: g.complement(),
    "union": lambda g: g.union(ec.Graph().add_nodes(["Z"])),
    "intersection": lambda g: g.intersection(g),
    "difference": lambda g: g.difference(ec.Graph().add_nodes(["A"])),
    "edge_subgraph": lambda g: g.edge_subgraph([1, 2]),
    "networkx": lambda g: ec.from_networkx(ec.to_networkx(g)),
}


@pytest.mark.parametrize("name", sorted(COPIES))
def test_vectors_carry_through(name):
    if name == "networkx":
        pytest.importorskip("networkx")
    copied = COPIES[name](_base())
    assert copied.get_node("A").attributes["emb"] == A


def test_vectors_carry_through_igraph():
    pytest.importorskip("igraph")
    copied = ec.from_igraph(ec.to_igraph(_base()))
    assert copied.get_node("A").attributes["emb"] == A


def test_vectors_carry_through_disjoint_union():
    copied = _base().disjoint_union(ec.Graph().add_nodes(["Z"]))
    assert copied.get_node(1).attributes["emb"] == A


def test_vectors_carry_through_contract_and_merge():
    g = _base()
    g.contract_nodes("A", "B")
    assert g.get_node("A").attributes["emb"] == A
    g = _base()
    g.merge_nodes(["A", "B"])
    assert g.get_node_df().filter(pl.col("emb").is_not_null()).height == 3
    assert A in [g.get_node(i).attributes.get("emb") for i in g.get_node_ids()]


def test_vectors_through_upserts_and_dataframes():
    g = _base()
    g.upsert_nodes([("A", {"x": 1})])
    assert g.get_node("A").attributes["emb"] == A
    nodes = _base().get_node_df().select("label", "emb")
    g = ec.Graph().add_nodes(["A", "E"])
    g.upsert_nodes(nodes)
    assert g.get_node("A").attributes["emb"] == A
    assert isinstance(g.get_node("D").attributes["emb"], ec.Vector)
    built = ec.Graph(nodes_df=nodes.rename({"label": "id"}))
    assert built.get_node("A").attributes["emb"] == A
    # Lists of floats in a DataFrame stay lists: only Array(Float32) columns are vectors
    frame = pl.DataFrame({"id": ["a"], "xs": [[1.0, 2.0]]})
    assert ec.Graph(nodes_df=frame).get_node("a").attributes["xs"] == [1.0, 2.0]


def test_vectors_round_trip_through_parquet(tmp_path):
    g = _base()
    g.add_node("E", emb=ec.Vector([1, 2]))  # a different length: a List column
    g.set_edge_attrs("emb", ec.Vector([0.5]), edge_ids=[1])
    ec.to_parquet(g, tmp_path / "n.parquet", tmp_path / "e.parquet")
    back = ec.from_parquet(tmp_path / "n.parquet", tmp_path / "e.parquet")
    assert back.get_node("A").attributes["emb"] == A
    assert back.get_node("E").attributes["emb"] == ec.Vector([1, 2])
    assert back.get_edge(1).attributes["emb"] == ec.Vector([0.5])
    # The same file, read as a plain table, is a column of 32-bit floats
    assert pl.read_parquet(tmp_path / "n.parquet").schema["emb"].inner == pl.Float32


def test_text_writers_write_lists(tmp_path):
    g = _base()
    ec.to_node_link(g, tmp_path / "g.json")
    data = json.loads((tmp_path / "g.json").read_text())
    assert data["nodes"][0]["emb"] == [1.0, 0.0, 0.0]
    ec.to_graphml(g, tmp_path / "g.graphml")
    assert ec.from_graphml(tmp_path / "g.graphml").get_node("A").attributes["emb"] == [
        1.0,
        0.0,
        0.0,
    ]
    ec.to_gexf(g, tmp_path / "g.gexf")
    assert ec.from_gexf(tmp_path / "g.gexf").get_node("A").attributes["emb"] == [1.0, 0.0, 0.0]
    assert "emb: [1.0, 0.0, 0.0]" in ec.to_cypher(g)


def test_cypher_match_returns_an_array_column():
    found = _base().match("MATCH (n) RETURN n.emb")
    assert found.schema["n.emb"] == pl.Array(pl.Float32, 3)
