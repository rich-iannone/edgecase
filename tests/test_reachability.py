"""Tests for check_reachability(), against the wide table compliance cases vendored from Apache
Ossie (tests/data/ossie/compliance/wide_table), whose queries and expected errors are read from
the case files, and against a port of the reference lowering's checks on random models."""

import json
import re
from pathlib import Path

import edgecase as ec
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

COMPLIANCE = Path(__file__).parent / "data" / "ossie" / "compliance" / "wide_table"

# The codes of Section 8 that check_reachability() gives, in the order of the table there
CODES = [
    "E_NO_PATH",
    "E_PARTIAL_DIMENSION_REACHABILITY",
    "E_NO_ANCHOR",
    "E_UNSUPPORTED_FILTER_PATH",
    "E_AMBIGUOUS_PATH",
]

# The codes of earlier rows that it raises a ValueError for
EARLIER = {
    "E_EMPTY_AGGREGATION_QUERY",
    "E_NAME_NOT_FOUND",
    "E_METRIC_IN_DIMENSIONS",
    "E_FIELD_IN_METRICS",
    "E_CROSS_DATASET_FILTER",
    "E_DEFERRED_MULTIPLE_FILTERS",
}


# =============================================================================
# The compliance cases
# =============================================================================


def _cases():
    """Each case whose model is vendored, as (name, model path, query, error), the error a
    (code, message) pair or None."""
    cases = []
    for path in sorted(COMPLIANCE.glob("*.ost")):
        text = path.read_text()
        model = re.search(r'modelFile\("\w+", "([^"]+)"\)', text)
        if not (model and (COMPLIANCE / model.group(1)).exists()):
            continue
        query = re.search(r'^execute\w+\("\w+", (\{.*?\})\);$', text, re.M | re.S)
        error = re.search(r"^> error: (\w+): (.*)$", text, re.M)
        cases.append(
            (
                path.stem.split("_")[0],
                COMPLIANCE / model.group(1),
                json.loads(query.group(1)),
                error.groups() if error else None,
            )
        )
    return cases


CASES = _cases()
MODELS = {path: ec.from_ossie(path) for path in {model for _, model, _, _ in CASES}}

SUCCEEDS = [case for case in CASES if case[3] is None]
REACHABILITY = [case for case in CASES if case[3] and case[3][0] in CODES[:4]]
AMBIGUOUS = [case for case in CASES if case[3] and case[3][0] == "E_AMBIGUOUS_PATH"]
RAISES = [case for case in CASES if case[3] and case[3][0] in EARLIER]


def _check(model, query):
    return MODELS[model].check_reachability(**query, model=model)


def _first(table):
    """The code of the first row of Section 8 that the table has, or None."""
    codes = set(table["code"].drop_nulls())
    return next((code for code in CODES if code in codes), None)


def test_the_cases_are_found():
    names = {name for name, *_ in REACHABILITY}
    assert {"e15", "e16", "e17", "e18", "e19", "e22", "e23", "e26"} == names
    assert {name for name, *_ in AMBIGUOUS} == {"e24", "e25"}
    assert {"e03", "e04", "e05", "e06", "e09", "e27"} <= {name for name, *_ in RAISES}
    assert len(SUCCEEDS) >= 25


@pytest.mark.parametrize("name, model, query, error", SUCCEEDS, ids=[c[0] for c in SUCCEEDS])
def test_queries_that_lower_reach_every_dataset(name, model, query, error):
    table = _check(model, query)
    assert table["reaches"].all()
    assert table["code"].null_count() == table.height


@pytest.mark.parametrize(
    "name, model, query, error", REACHABILITY, ids=[c[0] for c in REACHABILITY]
)
def test_unreached_datasets(name, model, query, error):
    # The first code is the case's, and a row with it names what the message does: the metric (or
    # the anchor) and the dataset it doesn't reach, and the dimension or the filter
    code, message = error
    table = _check(model, query)
    assert _first(table) == code
    failing = table.filter(pl.col("code") == code)
    assert not failing["reaches"].any()
    if found := re.fullmatch(
        r"metric (\S+) does not reach (\w+), the dataset of dimension (\S+?)"
        r"(?:, and nor does any other metric)?",
        message,
    ):
        metric, target, dimension = found.groups()
        assert (metric, "dimension", dimension, target) in failing.select(
            "metric", "part", "entry", "target"
        ).rows()
        if code == "E_NO_PATH":
            # No metric reaches the dataset, so each has a home that doesn't
            rows = table.filter(pl.col("entry") == dimension)
            assert set(rows.filter(~pl.col("reaches"))["metric"]) == set(rows["metric"])
    elif found := re.fullmatch(
        r"metric (\S+) does not reach (\w+), the dataset of the filter", message
    ):
        assert (found.group(1), "filter", found.group(2)) in failing.select(
            "metric", "part", "target"
        ).rows()
    elif found := re.fullmatch(
        r"the anchor (\w+) does not reach (\w+), the dataset of the filter", message
    ):
        assert failing.select("metric", "home", "part", "target").rows() == [
            (None, *found.groups()[:1], "filter", found.group(2))
        ]
    else:
        found = re.fullmatch(r"none of the datasets (.+) reaches the others", message)
        datasets = found.group(1).split(", ")
        # Each dimension dataset is a home that fails to reach another
        assert list(dict.fromkeys(table["home"])) == datasets
        assert set(failing["home"]) == set(datasets)
        assert table["metric"].is_null().all()


@pytest.mark.parametrize("name, model, query, error", AMBIGUOUS, ids=[c[0] for c in AMBIGUOUS])
def test_ambiguous_paths_still_reach(name, model, query, error):
    # Two paths are a problem for join_path(), not for reachability
    table = _check(model, query)
    assert table["reaches"].all() and _first(table) is None
    source, target = re.fullmatch(r"\d+ paths lead from (\w+) to (\w+)", error[1]).groups()
    assert (source, target) in table.select("home", "target").rows()


@pytest.mark.parametrize("name, model, query, error", RAISES, ids=[c[0] for c in RAISES])
def test_earlier_errors_raise(name, model, query, error):
    with pytest.raises(ValueError):
        _check(model, query)


# =============================================================================
# Random models, against a port of the reference lowering's checks
# =============================================================================

CARDINALITIES = ["ManyToOne", "OneToMany", "OneToOne"]

# The columns of a relationship of each cardinality, so that its one side is a key
COLUMNS = {"ManyToOne": (["f"], ["k"]), "OneToMany": (["k"], ["f"]), "OneToOne": (["k"], ["k"])}


@st.composite
def models(draw):
    n = draw(st.integers(1, 5))
    datasets = [
        {
            "name": f"d{i}",
            "source": f"d{i}",
            "primary_key": ["k"],
            "fields": [
                {"name": "k", "expression": {"sql": "k"}},
                {"name": "f", "expression": {"sql": "f"}},
            ],
            "metrics": [{"name": "m", "expression": {"sql": "SUM(f)"}}],
        }
        for i in range(n)
    ]
    relationships = []
    for k in range(draw(st.integers(0, 7))):
        source, target = draw(st.integers(0, n - 1)), draw(st.integers(0, n - 1))
        cardinality = draw(st.sampled_from(CARDINALITIES))
        from_columns, to_columns = COLUMNS[cardinality]
        relationships.append(
            {
                "name": f"r{k}",
                "from": f"d{source}",
                "to": f"d{target}",
                "from_columns": from_columns,
                "to_columns": to_columns,
                "cardinality": cardinality,
            }
        )
    metrics = [
        {
            "name": f"mm{j}",
            "expression": {
                "sql": " + ".join(
                    f"SUM(d{i}.f)" for i in draw(st.sets(st.integers(0, n - 1), min_size=1))
                )
            },
        }
        for j in range(draw(st.integers(0, 2)))
    ]
    return {
        "version": "0.3.0.dev0",
        "name": "random",
        "datasets": datasets,
        "relationships": relationships,
        "metrics": metrics,
    }


@st.composite
def queries(draw, model):
    names = [d["name"] for d in model["datasets"]]
    metric_names = [f"{d}.m" for d in names] + [m["name"] for m in model["metrics"]]
    dimensions = draw(st.lists(st.sampled_from([f"{d}.f" for d in names]), max_size=3))
    metrics = draw(st.lists(st.sampled_from(metric_names), max_size=3))
    if not dimensions and not metrics:
        metrics = [metric_names[0]]
    filters = draw(st.sampled_from([[], ["TRUE"], *[[f"{d}.f > 1"] for d in names]]))
    return {"dimensions": dimensions, "metrics": metrics, "filters": filters}


def _reference_error(model, query):
    """The first error of rows 13 to 17 that the reference lowering's check of the paths raises,
    with ambiguity only that of the anchor, or None."""
    out = {}
    for r in model["relationships"]:
        a, b = r["from"], r["to"]
        if a == b:
            continue
        if r["cardinality"] in ("ManyToOne", "OneToOne"):
            out.setdefault(a, []).append(b)
        if r["cardinality"] in ("OneToMany", "OneToOne"):
            out.setdefault(b, []).append(a)

    def reaches(source, target):
        found = set()

        def walk(node, seen):
            found.add(node)
            for step in out.get(node, []):
                if step not in seen:
                    walk(step, seen | {step})

        walk(source, {source})
        return target in found

    model_metrics = {m["name"]: m for m in model["metrics"]}

    def homes(metric):
        if "." in metric:
            return [metric.split(".")[0]]
        return list(
            dict.fromkeys(re.findall(r"(d\d+)\.", model_metrics[metric]["expression"]["sql"]))
        )

    def metric_reaches(metric, target):
        return all(reaches(h, target) for h in homes(metric))

    dims = [d.split(".")[0] for d in query["dimensions"]]
    metrics = query["metrics"]
    filters = query["filters"]
    filter_dataset = filters[0].split(".")[0] if filters and filters[0] != "TRUE" else None
    if metrics:
        for d in dims:
            if not any(metric_reaches(x, d) for x in metrics):
                return "E_NO_PATH"
        for d in dims:
            if not all(metric_reaches(x, d) for x in metrics):
                return "E_PARTIAL_DIMENSION_REACHABILITY"
    else:
        datasets = list(dict.fromkeys(dims))
        candidates = [a for a in datasets if all(reaches(a, d) for d in datasets)]
        if not candidates:
            return "E_NO_ANCHOR"
        if len(candidates) > 1:
            return "E_AMBIGUOUS_PATH"
        if filter_dataset is not None and not reaches(candidates[0], filter_dataset):
            return "E_UNSUPPORTED_FILTER_PATH"
    if filter_dataset is not None:
        for x in metrics:
            if not metric_reaches(x, filter_dataset):
                return "E_UNSUPPORTED_FILTER_PATH"
    return None


@settings(max_examples=300, deadline=None)
@given(st.data())
def test_first_code_agrees_with_the_reference(data):
    model = data.draw(models())
    query = data.draw(queries(model))
    graph = ec.from_ossie(model)
    table = graph.check_reachability(**query, model=model)
    assert _first(table) == _reference_error(model, query)
    # A row fails without a code only where the reachability isn't checked
    assert (
        table.filter(pl.col("code").is_not_null() & pl.col("reaches"))
        .get_column("code")
        .eq("E_AMBIGUOUS_PATH")
        .all()
    )
    assert table.filter(~pl.col("reaches"))["code"].null_count() == 0


# =============================================================================
# References, the table and the errors
# =============================================================================


def _shop():
    """Orders made by customers, each customer with one loyalty account and many visits, and
    returns, which meet orders only at customers."""
    graph = ec.Graph(directed=True).add_nodes(["orders", "customers", "loyalty", "visits"])
    graph.add_node("returns")
    graph.add_edge("orders", "customers", name="ordered_by")
    graph.add_edge("customers", "loyalty", name="account_of", cardinality="OneToOne")
    graph.add_edge("customers", "visits", name="visits_of", cardinality="OneToMany")
    graph.add_edge("returns", "customers", name="returned_by")
    return graph


def test_the_table():
    table = _shop().check_reachability(
        ["customers.region", "visits.day"], ["orders.revenue"], ["loyalty.tier = 'gold'"]
    )
    assert table.schema == pl.Schema(
        {
            "metric": pl.String,
            "home": pl.String,
            "part": pl.String,
            "entry": pl.String,
            "target": pl.String,
            "reaches": pl.Boolean,
            "code": pl.String,
        }
    )
    assert table.rows() == [
        ("orders.revenue", "orders", "dimension", "customers.region", "customers", True, None),
        ("orders.revenue", "orders", "dimension", "visits.day", "visits", False, "E_NO_PATH"),
        ("orders.revenue", "orders", "filter", "loyalty.tier = 'gold'", "loyalty", True, None),
    ]


def test_a_graph_without_fields_takes_any_member():
    # The graph has no fields or metrics attributes to check the references against
    table = _shop().check_reachability("orders.anything", "returns.anything")
    assert table.rows() == [
        (
            "returns.anything",
            "returns",
            "dimension",
            "orders.anything",
            "orders",
            False,
            "E_NO_PATH",
        ),
    ]


def test_metrics_alone_need_no_rows():
    table = _shop().check_reachability(metrics=["orders.revenue", "returns.count"])
    assert table.is_empty()
    assert table.columns == ["metric", "home", "part", "entry", "target", "reaches", "code"]
    # A filter without a dataset needs no check either
    assert _shop().check_reachability(metrics="orders.revenue", filters=["TRUE"]).is_empty()


def test_partial_reachability():
    table = _shop().check_reachability(["visits.day"], ["visits.count", "orders.revenue"])
    assert table.select("metric", "reaches", "code").rows() == [
        ("visits.count", True, None),
        ("orders.revenue", False, "E_PARTIAL_DIMENSION_REACHABILITY"),
    ]


def test_the_anchor():
    graph = _shop()
    # orders reaches customers, and so is the anchor
    table = graph.check_reachability(["customers.region", "orders.day"], filters="visits.day > 1")
    assert table.select("metric", "home", "part", "target", "code").rows() == [
        (None, "orders", "dimension", "customers", None),
        (None, "orders", "dimension", "orders", None),
        (None, "orders", "filter", "visits", "E_UNSUPPORTED_FILTER_PATH"),
    ]
    # orders and returns meet only at customers, so neither is an anchor
    table = graph.check_reachability(["orders.day", "returns.day"], filters="visits.day > 1")
    assert table.select("home", "target", "code").rows() == [
        ("orders", "orders", None),
        ("orders", "returns", "E_NO_ANCHOR"),
        ("returns", "orders", "E_NO_ANCHOR"),
        ("returns", "returns", None),
    ]


def test_two_anchors():
    # customers and loyalty reach each other, so both qualify, and the filter isn't checked
    table = _shop().check_reachability(
        ["customers.region", "loyalty.tier"], filters="visits.day > 1"
    )
    assert table.select("home", "target", "reaches", "code").rows() == [
        ("customers", "customers", True, None),
        ("customers", "loyalty", True, "E_AMBIGUOUS_PATH"),
        ("loyalty", "customers", True, "E_AMBIGUOUS_PATH"),
        ("loyalty", "loyalty", True, None),
    ]


def test_references_compare_as_identifiers():
    graph = _shop()
    graph.add_node("Order Lines")
    graph.add_edge("Order Lines", "orders", name="line_of")
    table = graph.check_reachability(
        [{"field": 'CUSTOMERS."region"', "alias": "r"}],
        [{"metric": '"Order Lines".total'}, "Orders.Revenue"],
        ['"Order Lines".qty > 1 AND \'returns.x\' <> "Order Lines".note -- visits.day'],
    )
    assert table.select("metric", "home", "target").rows() == [
        ('"Order Lines".total', "Order Lines", "customers"),
        ('"Order Lines".total', "Order Lines", "Order Lines"),
        ("Orders.Revenue", "orders", "customers"),
        ("Orders.Revenue", "orders", "Order Lines"),
    ]
    assert table["code"].to_list() == [None, None, None, "E_UNSUPPORTED_FILTER_PATH"]
    # A quoted identifier compares exactly
    with pytest.raises(ec.NodeNotFoundError, match='the graph has no dataset "Customers"'):
        graph.check_reachability('"Customers".region', "orders.revenue")


def _model():
    def dataset(name, *fields, metrics=()):
        return {
            "name": name,
            "source": name,
            "primary_key": [fields[0]],
            "fields": [{"name": f, "expression": {"sql": f}} for f in fields],
            "metrics": [{"name": m, "expression": {"sql": sql}} for m, sql in metrics],
        }

    return {
        "version": "0.3.0.dev0",
        "name": "shop",
        "datasets": [
            dataset(
                "orders", "order_id", "customer_id", "amount", metrics=[("revenue", "SUM(amount)")]
            ),
            dataset("customers", "customer_id", "region"),
            dataset("returns", "return_id", "customer_id", "amount"),
        ],
        "relationships": [
            {
                "name": "ordered_by",
                "from": "orders",
                "to": "customers",
                "from_columns": ["customer_id"],
                "to_columns": ["customer_id"],
            },
            {
                "name": "returned_by",
                "from": "returns",
                "to": "customers",
                "from_columns": ["customer_id"],
                "to_columns": ["customer_id"],
            },
        ],
        "metrics": [
            {"name": "net", "expression": {"sql": "SUM(orders.amount) - SUM(returns.amount)"}},
            {
                "name": "per_customer",
                "expression": {
                    "sql": "AGG(orders.revenue) / COUNT(DISTINCT customers.customer_id)"
                },
            },
            {"name": "rows", "expression": {"sql": "COUNT(*)"}},
            {
                "name": "vendor",
                "expression": {
                    "nonportable_dialects": [{"dialect": "SNOWFLAKE", "expression": "x"}]
                },
            },
        ],
    }


def test_model_scoped_metrics():
    model = _model()
    graph = ec.from_ossie(model)
    table = graph.check_reachability(["customers.region", "orders.amount"], ["net"], model=model)
    # net reads orders and returns, and returns doesn't reach orders
    assert table.select("home", "target", "code").rows() == [
        ("orders", "customers", None),
        ("orders", "orders", None),
        ("returns", "customers", None),
        ("returns", "orders", "E_NO_PATH"),
    ]
    table = graph.check_reachability("customers.region", "PER_CUSTOMER", model=model)
    assert table.select("home", "reaches").rows() == [("orders", True), ("customers", True)]


def test_resolution_errors():
    model = _model()
    graph = ec.from_ossie(model)
    cases = [
        ({"metrics": ["net"]}, "pass the model as `model=`"),
        ({"metrics": ["gross"], "model": model}, "the model has no metric gross"),
        ({"metrics": ["rows"], "model": model}, r"reads no dataset \(COUNT\(\*\)\)"),
        ({"metrics": ["vendor"], "model": model}, "only nonportable dialects"),
        ({"dimensions": ["orders.revenue"]}, "The dimension orders.revenue is a metric"),
        ({"metrics": ["orders.amount"]}, "The metric orders.amount is a field"),
        ({"dimensions": ["orders.colour"]}, "the dataset orders has no field or metric colour"),
        ({"dimensions": ["orders"]}, "orders is not a reference to a field or metric"),
        ({"dimensions": ["orders.a.b"]}, "orders.a.b is not a reference"),
        ({"dimensions": [3]}, "Each entry of `dimensions=` must be a reference"),
        ({"metrics": [{"field": "orders.revenue"}]}, "an object with the reference as 'metric'"),
        (
            {"metrics": "orders.revenue", "filters": ["orders.revenue > 1"]},
            "The filter reads the metric orders.revenue",
        ),
        (
            {"metrics": "orders.revenue", "filters": ["orders.amount > customers.region"]},
            "The filter reads the datasets orders, customers",
        ),
        ({"metrics": "orders.revenue", "filters": ["TRUE", "FALSE"]}, "The query has 2 filters"),
        ({}, "A query needs a dimension or a metric"),
    ]
    for kwargs, message in cases:
        with pytest.raises(ValueError, match=message):
            graph.check_reachability(**kwargs)
    with pytest.raises(TypeError, match="filters= items must each be a string"):
        graph.check_reachability(metrics="orders.revenue", filters=[1])
    with pytest.raises(ec.NodeNotFoundError, match="the graph has no dataset stores"):
        graph.check_reachability("stores.city", "orders.revenue")

    undirected = ec.Graph().add_nodes(["a", "b"]).add_edge("a", "b")
    with pytest.raises(ValueError, match="directed graph"):
        undirected.check_reachability("a.x", "b.y")
