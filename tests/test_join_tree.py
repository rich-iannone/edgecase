"""Tests for join_tree(), against the wide table compliance cases vendored from Apache Ossie
(tests/data/ossie/compliance/wide_table), whose expected lowerings and errors are read from the
case files, and against check_reachability() and join_path() on random models."""

import re
from pathlib import Path

import edgecase as ec
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.test_join_paths import CASES as LINES
from tests.test_join_paths import _lowering_joins
from tests.test_reachability import (
    CASES,
    CODES,
    EARLIER,
    _model,
    _reference_error,
    models,
    queries,
)

LOWERED = {name: _lowering_joins(lines) for name, _, lines in LINES}
MODELS = {path: ec.from_ossie(path) for path in {model for _, model, _, _ in CASES}}

# The cases that lower, with the branches of their lowering
LOWERINGS = [
    (name, model, query, LOWERED[name])
    for name, model, query, error in CASES
    if error is None and LOWERED[name]
]
FAILS = [case for case in CASES if case[3] and case[3][0] in CODES]
RAISES = [case for case in CASES if case[3] and case[3][0] in EARLIER]


def _tree(model, query):
    return MODELS[model].join_tree(**query, model=model)


def _branches(tree):
    """The branches of a tree, as (home, rows) pairs, each without its home row."""
    return [
        (home, tree.filter(pl.col("home") == home).slice(1).to_dicts())
        for home in dict.fromkeys(tree["home"])
    ]


# =============================================================================
# The compliance cases
# =============================================================================


def test_the_cases_are_found():
    assert {"a19", "a21", "a22"} <= {name for name, *_ in LOWERINGS}
    assert {"e15", "e16", "e17", "e22", "e23", "e24", "e25", "e26"} <= {name for name, *_ in FAILS}
    assert {"e03", "e04", "e05", "e06", "e09", "e27"} <= {name for name, *_ in RAISES}


@pytest.mark.parametrize("name, model, query, lowering", LOWERINGS, ids=[c[0] for c in LOWERINGS])
def test_the_branches_are_the_lowerings(name, model, query, lowering):
    # The same branches, each joining the same datasets in the same order and on the same columns
    branches = _branches(_tree(model, query))
    assert [home for home, _ in branches] == [home for home, _ in lowering]
    for (_, rows), (_, joins) in zip(branches, lowering):
        assert [row["target"] for row in rows] == list(joins)
        for row in rows:
            assert {
                (row["source"], a, row["target"], b)
                for a, b in zip(row["source_columns"], row["target_columns"])
            } == joins[row["target"]]


@pytest.mark.parametrize("name, model, query, error", FAILS, ids=[c[0] for c in FAILS])
def test_the_errors_are_the_reference_lowerings(name, model, query, error):
    code, message = error
    with pytest.raises(ec.JoinPathError) as raised:
        _tree(model, query)
    assert raised.value.code == code
    assert str(raised.value) == f"{code}: {message}"


@pytest.mark.parametrize("name, model, query, error", RAISES, ids=[c[0] for c in RAISES])
def test_earlier_errors_raise(name, model, query, error):
    with pytest.raises(ValueError) as raised:
        _tree(model, query)
    assert not isinstance(raised.value, ec.JoinPathError)


# =============================================================================
# Random models, against check_reachability() and join_path()
# =============================================================================


def _homes(model, query):
    """The home datasets of a query's metrics, in their order."""
    metrics = {m["name"]: m for m in model["metrics"]}
    homes = []
    for metric in query["metrics"]:
        if "." in metric:
            homes.append(metric.split(".")[0])
        else:
            homes += re.findall(r"(d\d+)\.", metrics[metric]["expression"]["sql"])
    return list(dict.fromkeys(homes))


@settings(max_examples=300, deadline=None)
@given(st.data())
def test_trees_agree_with_reachability_and_join_path(data):
    model = data.draw(models())
    query = data.draw(queries(model))
    graph = ec.from_ossie(model)
    try:
        tree, raised = graph.join_tree(**query, model=model), None
    except ec.JoinPathError as error:
        tree, raised = None, error

    if (code := _reference_error(model, query)) is not None:
        assert raised is not None and raised.code == code
        return

    needed = [d.split(".")[0] for d in query["dimensions"]]
    filters = query["filters"]
    if filters and filters[0] != "TRUE":
        needed.append(filters[0].split(".")[0])
    needed = list(dict.fromkeys(needed))
    homes = _homes(model, query) if query["metrics"] else None
    if homes is None:
        # The anchor, the one dataset of the dimensions that reaches the others
        datasets = list(dict.fromkeys(d.split(".")[0] for d in query["dimensions"]))
        homes = [
            a
            for a in datasets
            if all(a == d or not graph.join_paths(a, d).is_empty() for d in datasets)
        ]
        assert len(homes) == 1

    # The first pair of a home and a dataset its branch reads with two or more paths
    counts = [
        (home, d, graph.join_paths(home, d)["path"].n_unique()) for home in homes for d in needed
    ]
    ambiguous = next(((h, d, n) for h, d, n in counts if n > 1), None)
    if ambiguous is not None:
        home, dataset, count = ambiguous
        assert raised is not None and raised.code == "E_AMBIGUOUS_PATH"
        assert (raised.source, raised.target) == (home, dataset)
        assert str(raised) == f"E_AMBIGUOUS_PATH: {count} paths lead from {home} to {dataset}"
        assert len(raised.paths) == count
        return

    assert raised is None
    branches = _branches(tree)
    assert [home for home, _ in branches] == homes
    for home, rows in branches:
        # Each dataset is joined once, and the joins are the steps of the one path to each
        targets = [row["target"] for row in rows]
        assert len(set(targets)) == len(targets) and home not in targets
        steps = {(row["source"], row["target"], row["edge"]) for row in rows}
        paths = set()
        for dataset in needed:
            path = graph.join_path(home, dataset)
            paths |= set(zip(path["source"], path["target"], path["edge"]))
        assert steps == paths


# =============================================================================
# The table and the errors
# =============================================================================


def _shop():
    """Orders and returns, each made by a customer, who lives in a region, and a loyalty account
    for each customer."""
    graph = ec.Graph(directed=True).add_nodes(["orders", "customers", "regions", "returns"])
    graph.add_node("loyalty")
    graph.add_edge(
        "orders",
        "customers",
        name="ordered_by",
        from_columns=["customer_id"],
        to_columns=["customer_id"],
    )
    graph.add_edge("customers", "regions", name="lives_in")
    graph.add_edge("returns", "customers", name="returned_by")
    graph.add_edge("customers", "loyalty", name="account_of", cardinality="OneToOne")
    return graph


def test_the_table():
    tree = _shop().join_tree(["regions.name"], ["orders.revenue"], ["loyalty.tier = 'gold'"])
    assert tree.schema == pl.Schema(
        {
            "home": pl.String,
            "source": pl.String,
            "target": pl.String,
            "relationship": pl.String,
            "source_columns": pl.List(pl.String),
            "target_columns": pl.List(pl.String),
            "edge": pl.Int64,
        }
    )
    assert tree.rows() == [
        ("orders", None, "orders", None, None, None, None),
        ("orders", "orders", "customers", "ordered_by", ["customer_id"], ["customer_id"], 1),
        ("orders", "customers", "regions", "lives_in", None, None, 2),
        ("orders", "customers", "loyalty", "account_of", None, None, 4),
    ]


def test_a_dataset_is_joined_once():
    # The customers are on the paths to both the regions and the loyalty accounts, and are a
    # dimension's dataset too
    tree = _shop().join_tree(
        ["customers.segment", "regions.name", "loyalty.tier", "orders.day"], "orders.revenue"
    )
    assert tree["target"].to_list() == ["orders", "customers", "regions", "loyalty"]


def test_a_branch_for_each_home():
    graph = _shop()
    tree = graph.join_tree("regions.name", ["returns.count", "orders.revenue", "returns.sum"])
    assert tree.select("home", "target").rows() == [
        ("returns", "returns"),
        ("returns", "customers"),
        ("returns", "regions"),
        ("orders", "orders"),
        ("orders", "customers"),
        ("orders", "regions"),
    ]
    # A model-scoped metric has a home, and so a branch, in each dataset it reads
    model = _model()
    tree = ec.from_ossie(model).join_tree("customers.region", "net", model=model)
    assert tree.select("home", "target").rows() == [
        ("orders", "orders"),
        ("orders", "customers"),
        ("returns", "returns"),
        ("returns", "customers"),
    ]
    # Metrics alone need no joins
    tree = graph.join_tree(metrics=["orders.revenue", "returns.count"])
    assert tree.select("home", "target").rows() == [("orders", "orders"), ("returns", "returns")]


def test_the_anchor():
    tree = _shop().join_tree(["regions.name", "orders.day"])
    assert tree.select("home", "target").rows() == [
        ("orders", "orders"),
        ("orders", "customers"),
        ("orders", "regions"),
    ]


def test_no_anchor():
    with pytest.raises(ec.JoinPathError) as raised:
        _shop().join_tree(["orders.day", "returns.day"])
    assert str(raised.value) == (
        "E_NO_ANCHOR: none of the datasets orders, returns reaches the others"
    )
    assert (raised.value.source, raised.value.target, raised.value.paths) == (None, None, [])


def test_an_ambiguous_anchor():
    # The customers and their loyalty accounts reach each other
    with pytest.raises(ec.JoinPathError) as raised:
        _shop().join_tree(["customers.segment", "loyalty.tier"])
    assert raised.value.code == "E_AMBIGUOUS_PATH"
    assert str(raised.value) == (
        "E_AMBIGUOUS_PATH: each of the datasets customers, loyalty reaches the others, so the "
        "query's anchor is ambiguous"
    )
    assert (raised.value.source, raised.value.target, raised.value.paths) == (
        "customers",
        "loyalty",
        [],
    )


def test_every_path_of_an_ambiguous_pair():
    graph = _shop()
    graph.add_edge("orders", "regions", name="ships_to")
    graph.add_edge("orders", "regions", name="billed_to")
    with pytest.raises(ec.JoinPathError) as raised:
        graph.join_tree("regions.name", "orders.revenue")
    assert str(raised.value) == "E_AMBIGUOUS_PATH: 3 paths lead from orders to regions"
    assert (raised.value.source, raised.value.target) == ("orders", "regions")
    assert raised.value.paths == [["ordered_by", "lives_in"], ["ships_to"], ["billed_to"]]
    # The returns have the one path
    assert graph.join_tree("regions.name", "returns.count").height == 3


def test_reachability_comes_first():
    # The returns don't reach the orders, and that is the error, though the orders' path to the
    # regions is ambiguous too
    graph = _shop()
    graph.add_edge("orders", "regions", name="ships_to")
    with pytest.raises(ec.JoinPathError) as raised:
        graph.join_tree(["regions.name", "orders.day"], ["orders.revenue", "returns.count"])
    assert str(raised.value) == (
        "E_PARTIAL_DIMENSION_REACHABILITY: metric returns.count does not reach orders, the "
        "dataset of dimension orders.day"
    )
    assert (raised.value.source, raised.value.target) == ("returns", "orders")


def test_the_errors_are_value_errors():
    with pytest.raises(ValueError, match="E_NO_PATH"):
        _shop().join_tree("orders.day", "returns.count")
    with pytest.raises(ValueError, match="at most one"):
        _shop().join_tree("orders.day", "orders.revenue", ["orders.x > 1", "orders.y > 1"])
    with pytest.raises(ValueError, match="directed"):
        ec.Graph(directed=False).add_nodes(["a"]).join_tree("a.x", "a.m")


def test_a_converter_model():
    # The NVIDIA Auto Ontology converter writes every expression as a nonportable dialect, which
    # leaves the datasets a model-scoped metric reads unknown
    nvidia = Path(__file__).parent / "data" / "ossie" / "converters" / "nvidia"
    path = nvidia / "sales.semantic_model.yaml"
    graph = ec.from_ossie(path)
    tree = graph.join_tree(["orders.order_date", "customers.customer_name"])
    assert tree.select("home", "target").rows() == [("orders", "orders"), ("orders", "customers")]
    with pytest.raises(ValueError, match="has no `sql` expression, only nonportable dialects"):
        graph.join_tree("customers.customer_name", "revenue_per_customer", model=path)


def test_a_large_graph():
    # Every dataset resolves, however many the graph has
    graph = ec.Graph(directed=True).add_nodes([f"d{i}" for i in range(1500)])
    graph.add_edge("d1400", "d1450", name="r")
    tree = graph.join_tree("d1450.x", "d1400.m")
    assert tree.select("home", "target").rows() == [("d1400", "d1400"), ("d1400", "d1450")]
    audit = graph.audit_semantic_model()
    assert (audit["kind"] == "unreached").sum() == 1499
