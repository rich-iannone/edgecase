"""Tests for building graphs a column at a time: the Rust core's `add_nodes_from()` and
`add_edges_from()`, `Graph(nodes_df=, edges_df=)`, `from_matrix_market()` and the step log's
`LabelPairs`."""

import copy
import math
import pickle
from array import array

import polars as pl
import pytest

import edgecase as ec
from edgecase import _core as rust
from edgecase import graph as graph_module
from edgecase.errors import NodeNotFoundError
from edgecase.steps import LabelPairs


def _edges(g):
    """`(source label, target label, weight, attributes)` for every edge, in edge ID order."""
    out = []
    for e in sorted(g.get_edge_ids(limit=None)):
        x = g.get_edge(e)
        s, t = g.get_label_from_id(x.source), g.get_label_from_id(x.target)
        out.append((s, t, x.weight, x.attributes))
    return out


# =============================================================================
# The Rust core's bulk methods
# =============================================================================


class TestAddNodesFrom:
    def test_labels_attributes_and_ids(self):
        g = rust.Graph()
        g.add_nodes_from(["a", "b", None], [{"k": 1}, None, {"k": 3}])
        assert g.next_node_id == 4
        assert [g.label_from_id(i) for i in (1, 2, 3)] == ["a", "b", None]
        assert g.get_node(1).attributes == {"k": 1} and g.get_node(2).attributes is None
        g.add_nodes_from(["x", "y", "z"], ids=[10, 0, 5])
        # 0 takes the next ID, as one at a time
        assert [g.id_from_label(label) for label in "xyz"] == [10, 11, 5]
        assert g.next_node_id == 12

    @pytest.mark.parametrize(
        "labels, ids, message",
        [
            (["a", "q"], None, "label 'a' already exists"),
            (["p", "p"], None, "label 'p' already exists"),
            (["p", "q"], [1, 0], "ID 1 already exists"),
            # the first takes ID 2 (the next free one), which the second then asks for
            (["p", "q"], [0, 2], "ID 2 already exists"),
        ],
    )
    def test_nothing_is_added_on_a_clash(self, labels, ids, message):
        g = rust.Graph()
        g.add_nodes_from(["a"])
        with pytest.raises(ValueError, match=message):
            g.add_nodes_from(labels, ids=ids)
        assert g.num_nodes() == 1 and g.next_node_id == 2

    def test_lengths_must_match(self):
        with pytest.raises(ValueError, match="same length"):
            rust.Graph().add_nodes_from(["a", "b"], [None])
        with pytest.raises(ValueError, match="same length"):
            rust.Graph().add_nodes_from(["a"], ids=[1, 2])


class TestAddEdgesFrom:
    def test_ends_weights_attributes_and_ids(self):
        g = rust.Graph(directed=True, weighted=True)
        g.add_nodes_from(["a", "b", "c"])
        g.add_edges_from([1, 2], [2, 3], [0.5, None], [None, {"rel": "r"}])
        g.add_edges_from([3, 1], [1, 3], ids=[7, 0])
        edges = [g.get_edge(e) for e in sorted(g.edge_ids())]
        assert [(e.id, e.source, e.target, e.weight) for e in edges] == [
            (1, 1, 2, 0.5),
            (2, 2, 3, None),
            (7, 3, 1, None),
            (8, 1, 3, None),
        ]
        assert edges[1].attributes == {"rel": "r"}

    def test_undirected_adjacency(self):
        g = ec.Graph()
        g._graph.add_nodes_from(["a", "b", "c"])
        g._graph.add_edges_from([1, 1], [2, 3])
        assert sorted(g.get_neighbors("b")) == [1] and sorted(g.get_neighbors("a")) == [2, 3]
        assert g.get_degree("a") == 2

    @pytest.mark.parametrize(
        "sources, targets, weights, message",
        [
            ([1, 9], [2, 2], None, "Source node 9 does not exist"),
            ([1, 2], [2, 9], None, "Target node 9 does not exist"),
            ([1, 2], [2, 1], [1.0, math.nan], "must not be NaN"),
            ([1, 2], [2], None, "same length"),
        ],
    )
    def test_nothing_is_added_on_an_error(self, sources, targets, weights, message):
        g = rust.Graph(weighted=True)
        g.add_nodes_from(["a", "b"])
        with pytest.raises(ValueError, match=message):
            g.add_edges_from(sources, targets, weights)
        assert g.num_edges() == 0
        g.add_edges_from([1], [2])
        assert g.edge_ids() == [1]


# =============================================================================
# Graph(nodes_df=, edges_df=)
# =============================================================================


class TestGraphFromFrames:
    def test_nodes_are_made_in_sorted_order(self):
        g = ec.Graph(edges_df=pl.DataFrame({"source": [10, 2, 33], "target": [2, 33, 2]}))
        assert [g.get_label_from_id(i) for i in (1, 2, 3)] == ["2", "10", "33"]
        assert g.get_edges_str_repr(use_labels=True) == ["10--2", "2--33", "33--2"]

    def test_attributes(self):
        edges = pl.DataFrame(
            {
                "source": ["a", "b"],
                "target": ["b", "c"],
                "rel": ["r", None],
                "weight": [2, None],
                "id": [100, 200],
                "k": [None, "x"],
            }
        )
        # 'weight' is an attribute of an unweighted graph, None values are left out, 'rel'
        # comes last and 'id' isn't an attribute
        assert _edges(ec.Graph(edges_df=edges)) == [
            ("a", "b", None, {"weight": 2, "rel": "r"}),
            ("b", "c", None, {"k": "x"}),
        ]
        assert _edges(ec.Graph(edges_df=edges, weighted=True)) == [
            ("a", "b", 2.0, {"rel": "r"}),
            ("b", "c", None, {"k": "x"}),
        ]

    def test_nodes_df_labels_types_and_vectors(self):
        nodes = pl.DataFrame(
            {
                "id": [1, 2],
                "label": ["A", "B"],
                "type": ["p", None],
                "age": [30, None],
                "v": pl.Series([[1.0, 2.0], [3.0, 4.0]], dtype=pl.Array(pl.Float32, 2)),
            }
        )
        g = ec.Graph(nodes_df=nodes, edges_df=pl.DataFrame({"source": [2], "target": [1]}))
        a, b = g.get_node(g.get_id_from_label("A")), g.get_node(g.get_id_from_label("B"))
        assert list(a.attributes) == ["age", "v", "type"]
        assert a.attributes["type"] == "p" and a.attributes["v"] == ec.Vector([1.0, 2.0])
        assert b.attributes["age"] is None and "type" not in b.attributes
        assert g.get_edges_str_repr(use_labels=True) == ["B--A"]
        assert ec.Graph(nodes_df=pl.DataFrame({"id": ["x"]})).get_node(1).attributes is None

    def test_unknown_and_missing_ends(self):
        nodes = pl.DataFrame({"id": [1, 2]})
        with pytest.raises(NodeNotFoundError, match="label '3' not found"):
            ec.Graph(nodes_df=nodes, edges_df=pl.DataFrame({"source": [1], "target": [3]}))
        with pytest.raises(ValueError, match="missing values in its 'target' column"):
            ec.Graph(edges_df=pl.DataFrame({"source": [1, 2], "target": [2, None]}))
        with pytest.raises(ValueError, match="label '1' already exists"):
            ec.Graph(nodes_df=pl.DataFrame({"id": [1, 1]}))

    def test_rows_go_in_slices(self, monkeypatch):
        monkeypatch.setattr(graph_module, "_BULK_ROWS", 3)
        edges = pl.DataFrame(
            {
                "source": list(range(10)),
                "target": list(range(1, 11)),
                "k": list(range(10)),
            }
        )
        g = ec.Graph(directed=True, edges_df=edges)
        assert g.count_edges() == 10
        assert [e[3]["k"] for e in _edges(g)] == list(range(10))
        assert list(g.steps[-1].delta.edges_added) == [(str(i), str(i + 1)) for i in range(10)]

    def test_step(self):
        g = ec.Graph(edges_df=pl.DataFrame({"source": ["b", "a"], "target": ["a", "c"]}))
        (step,) = g.steps
        assert step.code == "Graph(edges_df=<2 rows>)"
        assert step.delta.nodes_added == ["a", "b", "c"]
        assert isinstance(step.delta.edges_added, LabelPairs)
        assert step.delta.edges_added == [("b", "a"), ("a", "c")]
        empty = ec.Graph(edges_df=pl.DataFrame({"source": [], "target": []}))
        assert empty.steps[-1].delta.edges_added == []


# =============================================================================
# from_matrix_market()
# =============================================================================


class TestFromMatrixMarket:
    def _read(self, tmp_path, text, **kwargs):
        path = tmp_path / "m.mtx"
        path.write_text(text)
        return ec.from_matrix_market(path, **kwargs)

    def test_lines(self, tmp_path):
        g = self._read(
            tmp_path,
            "%%MatrixMarket matrix coordinate real general\n% comment\n\n  % indented\n"
            "4 4 5\n2 1 0.5\n3\t2   -2e1\r\n4 3\n1 1 1.5 9\n4\n",
        )
        # an entry without a value weighs 1, a complex one its real part, and a line with one
        # field isn't an entry
        assert _edges(g) == [
            ("1", "0", 0.5, None),
            ("2", "1", -20.0, None),
            ("3", "2", 1.0, None),
            ("0", "0", 1.5, None),
        ]
        assert g.is_directed() and g.is_weighted()

    def test_nodes_are_the_numbers_used(self, tmp_path):
        text = "%%MatrixMarket matrix coordinate pattern symmetric\n9 9 2\n9 3\n3 5\n"
        g = self._read(tmp_path, text)
        assert [g.get_label_from_id(i) for i in (1, 2, 3)] == ["2", "4", "8"]
        assert g.get_edges_str_repr(use_labels=True) == ["8--2", "2--4"]
        # numbers far apart are numbered by searching, not through a table over their range
        far = "%%MatrixMarket matrix coordinate pattern general\n1 1 2\n5000000000 7\n1 7\n"
        assert self._read(tmp_path, far).get_edges_str_repr(use_labels=True) == [
            "4999999999->6",
            "0->6",
        ]

    def test_weights_only_when_weighted(self, tmp_path):
        text = "%%MatrixMarket matrix coordinate real general\n2 2 1\n1 2 x\n"
        assert _edges(self._read(tmp_path, text, weighted=False)) == [("0", "1", None, None)]
        with pytest.raises(ValueError, match='isn\'t a number on line 3: "x"'):
            self._read(tmp_path, text)
        pattern = "%%MatrixMarket matrix coordinate pattern general\n2 2 1\n1 2\n"
        assert _edges(self._read(tmp_path, pattern, weighted=True)) == [("0", "1", 1.0, None)]

    def test_errors(self, tmp_path):
        with pytest.raises(ValueError, match="must not be NaN"):
            self._read(tmp_path, "%%MatrixMarket matrix coordinate real general\n1 1 1\n1 1 nan\n")
        with pytest.raises(ValueError, match='line 3: "1.5"'):
            self._read(tmp_path, "% no header\n2 2 1\n1.5 2\n")
        with pytest.raises(FileNotFoundError):
            ec.from_matrix_market(tmp_path / "missing.mtx")

    def test_empty(self, tmp_path):
        g = self._read(tmp_path, "%%MatrixMarket matrix coordinate pattern general\n% none\n")
        assert g.count_nodes() == g.count_edges() == 0
        g = self._read(tmp_path, "%%MatrixMarket matrix coordinate pattern general\n3 3 0\n")
        assert g.count_nodes() == 0 and g.steps[-1].delta.edges_added == []

    def test_step(self, tmp_path):
        text = "%%MatrixMarket matrix coordinate pattern general\n3 3 2\n3 1\n1 2\n"
        g = self._read(tmp_path, text)
        (step,) = g.steps
        assert step.method == "from_matrix_market"
        assert step.code.startswith("from_matrix_market(")
        assert step.delta.nodes_added == ["0", "1", "2"]
        assert step.delta.edges_added == [("2", "0"), ("0", "1")]


# =============================================================================
# LabelPairs
# =============================================================================


class TestLabelPairs:
    pairs = LabelPairs(["a", "b", "c"], array("I", [1, 3, 2]), array("I", [2, 1, 3]), first=1)
    as_list = [("a", "b"), ("c", "a"), ("b", "c")]

    def test_reads_like_a_list(self):
        p = self.pairs
        assert len(p) == 3 and list(p) == self.as_list
        assert p[0] == ("a", "b") and p[-1] == ("b", "c") and p[1:] == self.as_list[1:]
        assert p == self.as_list and p == tuple(self.as_list) and p != self.as_list[:2]
        assert p == LabelPairs(["a", "b", "c"], array("Q", [0, 2, 1]), array("Q", [1, 0, 2]))
        assert p + [("x", "y")] == self.as_list + [("x", "y")]
        assert [("x", "y")] + p == [("x", "y")] + self.as_list
        assert ("c", "a") in p and p.index(("b", "c")) == 2
        with pytest.raises(IndexError):
            p[3]
        with pytest.raises(TypeError):
            hash(p)

    def test_repr(self):
        assert repr(self.pairs) == repr(self.as_list)
        many = LabelPairs(["a"], array("I", [0] * 11), array("I", [0] * 11))
        assert repr(many) == "<11 label pairs>"

    def test_copies(self):
        assert pickle.loads(pickle.dumps(self.pairs)) == self.as_list
        assert copy.deepcopy(self.pairs) == self.as_list

    def test_step_log_uses(self):
        edges = pl.DataFrame({"source": ["a", "b"], "target": ["b", "c"]})
        g = ec.Graph(directed=True, edges_df=edges)
        (row,) = g.steps.to_dicts()
        assert row["edges_added"] == [("a", "b"), ("b", "c")]
        assert g.steps.to_json()
        assert len(g.steps.filter(involves=["c"])) == 1
