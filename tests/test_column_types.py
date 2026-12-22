"""The column types of the tables a graph is read from come back in `get_node_df()` and
`get_edge_df()`: kept through edits that still fit them, carried into derived graphs, and given
up for the wide type where the values no longer fit or where tables disagree."""

import datetime as dt

import edgecase as ec
import pandas as pd
import polars as pl
import pytest
from edgecase.io import from_parquet, to_parquet

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def node_table() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "i32": pl.Series([1, 2, None, 4], dtype=pl.Int32),
            "u8": pl.Series([1, 2, 3, 4], dtype=pl.UInt8),
            "f32": pl.Series([0.5, 1.25, None, 2.0], dtype=pl.Float32),
            "flag": [True, False, None, True],
            "cat": pl.Series(["x", "y", "x", "y"], dtype=pl.Categorical),
            "enum": pl.Series(["lo", "hi", "lo", "lo"], dtype=pl.Enum(["lo", "hi"])),
            "ms": pl.Series(
                [dt.datetime(2020, 1, d) for d in (1, 2, 3, 4)], dtype=pl.Datetime("ms")
            ),
            "ns": pl.Series(
                [dt.datetime(2020, 1, d) for d in (1, 2, 3, 4)], dtype=pl.Datetime("ns")
            ),
            "tz": pl.Series([dt.datetime(2020, 1, 1)] * 4, dtype=pl.Datetime("us", "Europe/Paris")),
            "dur": pl.Series(
                [dt.timedelta(seconds=s) for s in (1, 2, 3, 4)], dtype=pl.Duration("ms")
            ),
            "day": pl.Series([dt.date(2020, 1, d) for d in (1, 2, 3, 4)], dtype=pl.Date),
            "lst": pl.Series([[1], [2, 3], None, []], dtype=pl.List(pl.Int16)),
            "st": pl.Series(
                [{"p": 1, "q": "z"}] * 4, dtype=pl.Struct({"p": pl.Int8, "q": pl.String})
            ),
            "arr": pl.Series([[1, 2]] * 4, dtype=pl.Array(pl.Int32, 2)),
            "dec": pl.Series(["1.25", "2.50", "3.00", "4.75"]).cast(pl.Decimal(10, 2)),
            "nulls": pl.Series([None] * 4, dtype=pl.Int16),
        }
    )


def edge_table() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "source": ["a", "b", "c"],
            "target": ["b", "c", "d"],
            "w": pl.Series([1, 2, 3], dtype=pl.Int16),
            "t": pl.Series([1, 2, 3], dtype=pl.Int32),
            "kind": pl.Series(["p", "q", "p"], dtype=pl.Categorical),
        }
    )


def graph(directed: bool = True) -> ec.Graph:
    return ec.Graph(nodes_df=node_table(), edges_df=edge_table(), directed=directed)


def types(frame: pl.DataFrame, names) -> dict:
    return {name: frame.schema.get(name) for name in names}


NODE_TYPES = {name: dtype for name, dtype in node_table().schema.items() if name != "id"}
EDGE_TYPES = {"w": pl.Int16, "t": pl.Int32, "kind": pl.Categorical}


def test_node_columns_come_back_with_their_types_and_values():
    nodes = graph().get_node_df()
    table = node_table()
    for name, dtype in NODE_TYPES.items():
        assert nodes.schema[name] == dtype, name
        assert nodes[name].equals(table[name], check_dtypes=True), name


def test_edge_columns_come_back_with_their_types():
    edges = graph().get_edge_df()
    assert types(edges, EDGE_TYPES) == EDGE_TYPES
    assert edges["t"].to_list() == [1, 2, 3]


def test_the_tables_of_the_selection_have_the_types_too():
    nodes = graph().select_nodes(lambda node: True).get_node_df_ws()
    assert types(nodes, ["i32", "cat"]) == {"i32": pl.Int32, "cat": pl.Categorical}
    edges = graph().select_edges(lambda edge: True).get_edge_df_ws()
    assert types(edges, EDGE_TYPES) == EDGE_TYPES


def test_columns_of_a_graph_not_read_from_a_table_keep_the_wide_types():
    g = ec.Graph()
    g.add_node(label="a", x=1, y=0.5)
    assert types(g.get_node_df(), ["x", "y"]) == {"x": pl.Int64, "y": pl.Float64}


def test_a_weight_is_a_float_on_a_weighted_graph():
    frame = pl.DataFrame(
        {"source": ["a"], "target": ["b"], "weight": pl.Series([2], dtype=pl.Int8)}
    )
    assert ec.Graph(edges_df=frame, weighted=True).get_edge_df().schema["weight"] == pl.Float64


@pytest.mark.parametrize(
    ("name", "value", "dtype"),
    [
        ("i32", 3, pl.Int32),
        ("i32", 2**40, pl.Int64),
        ("i32", 1.5, pl.Float64),
        ("f32", 0.75, pl.Float32),
        ("f32", 0.1, pl.Float64),
        ("u8", -1, pl.Int64),
        ("cat", "new", pl.Categorical),
        ("enum", "hi", pl.Enum(["lo", "hi"])),
        ("enum", "mid", pl.String),
    ],
)
def test_a_column_keeps_its_type_only_while_its_values_fit_it(name, value, dtype):
    g = graph()
    first = g.get_node_df()["id"][0]
    g.set_node_attrs(name, value, nodes=[first])
    column = g.get_node_df()[name]
    assert column.dtype == dtype
    assert column[0] == value


def test_a_string_in_an_int_column_is_not_cast():
    g = graph()
    first = g.get_node_df()["id"][0]
    g.set_node_attrs("i32", "7", nodes=[first])
    assert g.get_node_df()["i32"].to_list()[0] == "7"


@pytest.mark.parametrize(
    "derive",
    [
        lambda g: g.subgraph(g.get_node_ids()[:3]),
        lambda g: g.edge_subgraph(g.get_edge_ids()[:2]),
        lambda g: g.to_undirected(),
        lambda g: g.to_undirected().to_directed(),
        lambda g: g.reverse(),
        lambda g: g.union(g),
        lambda g: g.intersection(g),
        lambda g: g.compose(g),
        lambda g: g.to_undirected().k_core(1),
    ],
    ids=[
        "subgraph",
        "edge_subgraph",
        "to_undirected",
        "to_directed",
        "reverse",
        "union",
        "intersection",
        "compose",
        "k_core",
    ],
)
def test_derived_graphs_keep_the_types(derive):
    derived = derive(graph())
    assert types(derived.get_node_df(), ["i32", "f32", "cat"]) == {
        "i32": pl.Int32,
        "f32": pl.Float32,
        "cat": pl.Categorical,
    }
    assert types(derived.get_edge_df(), EDGE_TYPES) == EDGE_TYPES


def test_node_types_survive_graphs_derived_in_python():
    g = graph()
    assert g.moral_graph().get_node_df().schema["i32"] == pl.Int32
    nodes = pl.DataFrame({"id": ["a", "b", "x"], "v": pl.Series([1, 2, 3], dtype=pl.Int8)})
    edges = pl.DataFrame({"source": ["a", "b"], "target": ["x", "x"]})
    projection = ec.Graph(nodes_df=nodes, edges_df=edges).bipartite_projection(0)
    assert projection.get_node_df().schema["v"] == pl.Int8


def test_a_time_window_keeps_the_types():
    frame = pl.DataFrame(
        {
            "source": ["a", "b", "c"],
            "target": ["b", "c", "a"],
            "when": [1, 2, 3],
            "x": pl.Series([1, 2, 3], dtype=pl.Int8),
        }
    )
    g = ec.Graph(edges_df=frame).set_time(start="when")
    for view in (g.time.window(1, 3), g.time.at(2), g.time.until(2)):
        assert view.get_edge_df().schema["x"] == pl.Int8


def test_graphs_that_disagree_on_a_column_give_the_wide_type():
    g = graph()
    other = ec.Graph(
        nodes_df=pl.DataFrame({"id": ["a", "z"], "i32": [7, 8]}),
        edges_df=pl.DataFrame({"source": ["a"], "target": ["z"], "t": [9]}),
        directed=True,
    )
    composed = g.compose(other)
    assert composed.get_node_df().schema["i32"] == pl.Int64
    assert composed.get_edge_df().schema["t"] == pl.Int64
    assert g.disjoint_union(other).get_node_df().schema["i32"] == pl.Int64


def test_edges_added_from_a_second_table():
    g = ec.Graph(edges_df=edge_table())
    g.add_edges_from_df(
        pl.DataFrame({"source": ["d"], "target": ["a"], "t": pl.Series([4], dtype=pl.Int32)})
    )
    assert g.get_edge_df().schema["t"] == pl.Int32
    g.add_edges_from_df(
        pl.DataFrame({"source": ["d"], "target": ["b"], "t": pl.Series([5], dtype=pl.Int8)})
    )
    assert g.get_edge_df().schema["t"] == pl.Int64


def test_edges_added_from_a_pandas_table():
    g = ec.Graph(directed=True)
    g.add_edges_from_df(
        pd.DataFrame({"source": ["a"], "target": ["b"], "y": pd.Series([1], dtype="int8")})
    )
    assert g.get_edge_df().schema["y"] == pl.Int8


def test_upserted_rows_merge_their_types_with_the_old_ones():
    g = ec.Graph(nodes_df=pl.DataFrame({"id": ["a", "b"], "v": pl.Series([1, 2], dtype=pl.Int8)}))
    g.upsert_nodes(
        pl.DataFrame({"label": ["b", "c"], "w": pl.Series([1.5, 2.5], dtype=pl.Float32)})
    )
    assert types(g.get_node_df(), ["v", "w"]) == {"v": pl.Int8, "w": pl.Float32}
    # One node's v is now an Int16 and the other's an Int8
    g.upsert_nodes(pl.DataFrame({"label": ["a"], "v": pl.Series([3], dtype=pl.Int16)}))
    assert g.get_node_df().schema["v"] == pl.Int64
    g.upsert_nodes(pl.DataFrame({"label": ["a", "b"], "v": pl.Series([4, 5], dtype=pl.Int16)}))
    assert g.get_node_df().schema["v"] == pl.Int16


def test_upserted_edges_keep_their_types():
    g = ec.Graph(edges_df=edge_table(), directed=True)
    g.upsert_edges(
        pl.DataFrame({"source": ["d"], "target": ["a"], "t": pl.Series([4], dtype=pl.Int32)}),
        auto_create_nodes=True,
    )
    assert g.get_edge_df().schema["t"] == pl.Int32


def test_from_events_keeps_the_types():
    frame = pl.DataFrame(
        {
            "s": ["a", "b"],
            "t": ["b", "c"],
            "time": [1, 2],
            "x": pl.Series([1, 2], dtype=pl.UInt16),
        }
    )
    g = ec.Graph.from_events(frame, "s", "t", time="time")
    assert g.get_edge_df().schema["x"] == pl.UInt16


def test_parquet_files_keep_the_types(tmp_path):
    nodes, edges = tmp_path / "nodes.parquet", tmp_path / "edges.parquet"
    to_parquet(graph(), nodes, edges)
    assert pl.read_parquet_schema(nodes)["i32"] == pl.Int32
    assert pl.read_parquet_schema(edges)["t"] == pl.Int32
    back = from_parquet(nodes, edges)
    kept = ["i32", "u8", "f32", "cat", "enum", "ms", "ns", "tz", "dur", "lst", "arr", "dec"]
    assert types(back.get_node_df(), kept) == {name: NODE_TYPES[name] for name in kept}
    assert types(back.get_edge_df(), EDGE_TYPES) == EDGE_TYPES
