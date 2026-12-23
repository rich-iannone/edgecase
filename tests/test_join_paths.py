"""Tests for join_steps(), join_paths() and join_path(), against the wide table compliance cases
vendored from Apache Ossie (tests/data/ossie/compliance/wide_table), whose expected lowerings and
errors are read from the case files, and against all_simple_edge_paths() on random models."""

import re
from pathlib import Path

import edgecase as ec
import polars as pl
import pytest
from edgecase.steps import KIND_TRANSFORM
from hypothesis import given, settings
from hypothesis import strategies as st

COMPLIANCE = Path(__file__).parent / "data" / "ossie" / "compliance" / "wide_table"

CARDINALITIES = ["ManyToOne", "OneToMany", "OneToOne"]


# =============================================================================
# The compliance cases
# =============================================================================


def _cases():
    """Each case whose model is vendored, as (name, model path, lines from its executeLower() or
    executeJson())."""
    cases = []
    for path in sorted(COMPLIANCE.glob("*.ost")):
        text = path.read_text()
        model = re.search(r'modelFile\("\w+", "([^"]+)"\)', text)
        if model and (COMPLIANCE / model.group(1)).exists():
            body = text[re.search(r"^execute\w+\(", text, re.M).start() :]
            cases.append((path.stem.split("_")[0], COMPLIANCE / model.group(1), body.splitlines()))
    return cases


CASES = _cases()
MODELS = {path: ec.from_ossie(path) for path in {model for _, model, _ in CASES}}


def _lowering_joins(lines):
    """The branches of a case's lowering, as (home, {dataset: ON conditions}) pairs, each
    condition a (source, source column, target, target column) tuple."""
    branches = []
    for n, line in enumerate(lines):
        if found := re.fullmatch(r"\s*FROM \w+\.(\w+)", line):
            branches.append((found.group(1), {}))
        elif found := re.fullmatch(r"\s*LEFT JOIN \w+\.(\w+)", line):
            on = re.fullmatch(r"\s*ON (.+)", lines[n + 1]).group(1)
            branches[-1][1][found.group(1)] = {
                tuple(re.fullmatch(r"(\w+)\.(\w+) = (\w+)\.(\w+)", condition).groups())
                for condition in on.split(" AND ")
            }
    return branches


def _error(lines):
    for line in lines:
        if found := re.fullmatch(r"> error: (\w+): (.*)", line):
            return found.groups()
    return None


LOWERINGS = [
    (name, model, branch)
    for name, model, lines in CASES
    if any(line.startswith(("> {_|", "> {|")) for line in lines)
    for branch in _lowering_joins(lines)
]
ERRORS = [(name, model, *_error(lines)) for name, model, lines in CASES if _error(lines)]
AMBIGUOUS = [
    (name, model, int(found.group(1)), found.group(2), found.group(3))
    for name, model, code, message in ERRORS
    if (found := re.fullmatch(r"(\d+) paths lead from (\w+) to (\w+)", message))
]
UNREACHED = [
    (name, model, found.group(1), found.group(2))
    for name, model, code, message in ERRORS
    if (found := re.match(r"(?:metric |the anchor )(\w+)\S* does not reach (\w+)", message))
]
NO_ANCHOR = [
    (name, model, found.group(1).split(", "))
    for name, model, code, message in ERRORS
    if (found := re.fullmatch(r"none of the datasets (.+) reaches the others", message))
]


def test_the_cases_are_found():
    # The cases of the vendored models that bear on paths, so a change to the files or to the
    # parsing can't leave the tests below with nothing to check
    assert {"a19", "a21", "a22"} <= {name for name, _, _ in LOWERINGS}
    assert {name for name, *_ in AMBIGUOUS} == {"e24", "e25"}
    assert {"e15", "e16", "e18", "e19", "e22", "e26"} <= {name for name, *_ in UNREACHED}
    assert {name for name, *_ in NO_ANCHOR} == {"e17", "e23"}
    assert all(joins for name, _, (_, joins) in LOWERINGS if name in {"a19", "a21", "a22"})


@pytest.mark.parametrize(
    "name, model, branch", LOWERINGS, ids=[f"{n}-{b[0]}" for n, _, b in LOWERINGS]
)
def test_lowerings_join_along_the_one_path(name, model, branch):
    # Each LEFT JOIN of a branch is a step of the one path from the branch's home dataset to a
    # dataset it joins, and each step of those paths is a LEFT JOIN of the branch
    graph = MODELS[model]
    home, joins = branch
    steps = set()
    for dataset in joins:
        path = graph.join_path(home, dataset)
        assert path["target"][-1] == dataset
        steps |= {
            (row["source"], a, row["target"], b)
            for row in path.iter_rows(named=True)
            for a, b in zip(row["source_columns"], row["target_columns"])
        }
    assert steps == set().union(*joins.values())


@pytest.mark.parametrize(
    "name, model, count, source, target", AMBIGUOUS, ids=[case[0] for case in AMBIGUOUS]
)
def test_ambiguous_paths(name, model, count, source, target):
    graph = MODELS[model]
    with pytest.raises(ec.JoinPathError) as raised:
        graph.join_path(source, target)
    assert raised.value.code == "E_AMBIGUOUS_PATH"
    assert (raised.value.source, raised.value.target) == (source, target)
    assert len(raised.value.paths) == 2
    assert graph.join_paths(source, target)["path"].n_unique() == count


@pytest.mark.parametrize(
    "name, model, source, target", UNREACHED, ids=[case[0] for case in UNREACHED]
)
def test_datasets_that_do_not_reach(name, model, source, target):
    with pytest.raises(ec.JoinPathError) as raised:
        MODELS[model].join_path(source, target)
    assert raised.value.code == "E_NO_PATH"
    assert raised.value.paths == []
    assert MODELS[model].join_paths(source, target).is_empty()


@pytest.mark.parametrize("name, model, datasets", NO_ANCHOR, ids=[case[0] for case in NO_ANCHOR])
def test_no_dataset_reaches_the_others(name, model, datasets):
    graph = MODELS[model]
    for source in datasets:
        assert any(
            graph.join_paths(source, target).is_empty() for target in datasets if target != source
        )


# =============================================================================
# Random models, against all_simple_edge_paths() on the steps
# =============================================================================


@st.composite
def models(draw):
    n = draw(st.integers(1, 6))
    graph = ec.Graph(directed=True).add_nodes([f"d{i}" for i in range(n)])
    for k in range(draw(st.integers(0, 10))):
        source, target = draw(st.integers(0, n - 1)), draw(st.integers(0, n - 1))
        attrs = {"name": f"r{k}"}
        if (cardinality := draw(st.sampled_from([None, *CARDINALITIES]))) is not None:
            attrs["cardinality"] = cardinality
        graph.add_edge(f"d{source}", f"d{target}", **attrs)
    return graph


def _edges(graph):
    return [graph.get_edge(eid) for eid in graph.get_edge_ids()]


def _reference_paths(graph, source, target):
    """The paths from `source` to `target`, as (source, target, edge) steps, by the reference
    lowering's walk over the relationships (Layer 3, Section 4)."""
    out = {}
    for edge in _edges(graph):
        attrs = edge.attributes or {}
        a, b = graph.get_label_from_id(edge.source), graph.get_label_from_id(edge.target)
        if a == b:
            continue
        cardinality = attrs.get("cardinality", "ManyToOne")
        if cardinality in ("ManyToOne", "OneToOne"):
            out.setdefault(a, []).append((a, b, edge.id))
        if cardinality in ("OneToMany", "OneToOne"):
            out.setdefault(b, []).append((b, a, edge.id))
    found = []

    def walk(node, path, seen):
        if node == target:
            found.append(path)
            return
        for step in out.get(node, []):
            if step[1] not in seen:
                walk(step[1], [*path, step], seen | {step[1]})

    walk(source, [], {source})
    return found


def _table_paths(table):
    return [
        list(zip(group["source"], group["target"], group["edge"]))
        for _, group in table.group_by("path", maintain_order=True)
    ]


@settings(max_examples=200, deadline=None)
@given(models(), st.data())
def test_paths_agree_with_simple_edge_paths(graph, data):
    names = [graph.get_label_from_id(n) for n in graph.get_node_ids()]
    source, target = data.draw(st.sampled_from(names)), data.draw(st.sampled_from(names))
    steps = graph.join_steps()
    table = graph.join_paths(source, target)
    expected = _reference_paths(graph, source, target)

    if source == target:
        assert table.is_empty() and expected == [[]]
    else:
        step_edges = {e.id: e for e in _edges(steps)}
        simple = [
            [
                (
                    steps.get_label_from_id(step_edges[i].source),
                    steps.get_label_from_id(step_edges[i].target),
                    step_edges[i].attributes["edge"],
                )
                for i in path
            ]
            for path in steps.all_simple_edge_paths(source, target)
        ]
        assert _table_paths(table) == expected
        assert sorted(simple) == sorted(expected)
        assert table["step"].to_list() == [n for path in expected for n in range(1, len(path) + 1)]

    if len(expected) == 1:
        path = graph.join_path(source, target)
        assert path.drop("step").equals(table.filter(pl.col("path") == 1).drop("path", "step"))
    else:
        with pytest.raises(ec.JoinPathError) as raised:
            graph.join_path(source, target)
        assert raised.value.code == ("E_NO_PATH" if not expected else "E_AMBIGUOUS_PATH")
        assert len(raised.value.paths) == min(len(expected), 2)


# =============================================================================
# The steps, the tables and the errors
# =============================================================================


def _shop():
    graph = ec.Graph(directed=True, graph_name="shop").add_nodes(
        ["orders", "customers", "visits", "loyalty"]
    )
    graph.add_node("notes", kind="extra")
    rels = [
        ("ordered_by", "orders", "customers", None),
        ("visits_of", "customers", "visits", "OneToMany"),
        ("account_of", "customers", "loyalty", "OneToOne"),
        ("referred_by", "customers", "customers", "ManyToOne"),
    ]
    for name, source, target, cardinality in rels:
        attrs = {"name": name, "from_columns": [f"{source}_key"], "to_columns": [f"{target}_id"]}
        if cardinality:
            attrs["cardinality"] = cardinality
        graph.add_edge(source, target, **attrs)
    return graph


def test_join_steps():
    graph = _shop()
    steps = graph.join_steps()
    assert steps.is_directed()
    assert steps.get_graph_name() == "shop"
    assert steps.get_node_ids() == graph.get_node_ids()
    assert steps.get_node("notes").attributes == {"kind": "extra"}
    rows = [
        (
            steps.get_label_from_id(e.source),
            steps.get_label_from_id(e.target),
            e.attributes["relationship"],
            e.attributes["source_columns"],
            e.attributes["target_columns"],
            e.attributes["cardinality"],
            e.attributes["edge"],
        )
        for e in _edges(steps)
    ]
    assert rows == [
        ("orders", "customers", "ordered_by", ["orders_key"], ["customers_id"], "ManyToOne", 1),
        ("visits", "customers", "visits_of", ["visits_id"], ["customers_key"], "OneToMany", 2),
        ("customers", "loyalty", "account_of", ["customers_key"], ["loyalty_id"], "OneToOne", 3),
        ("loyalty", "customers", "account_of", ["loyalty_id"], ["customers_key"], "OneToOne", 3),
    ]
    # The graph itself is untouched
    assert graph.count_edges() == 4


def test_from_ossie_models_have_steps():
    for graph in MODELS.values():
        steps = graph.join_steps()
        assert steps.count_edges() == sum(
            0 if e.source == e.target else 2 if e.attributes.get("cardinality") == "OneToOne" else 1
            for e in _edges(graph)
        )


def test_join_paths_columns():
    graph = _shop()
    table = graph.join_paths("orders", "loyalty")
    assert table.schema == pl.Schema(
        {
            "path": pl.Int64,
            "step": pl.Int64,
            "source": pl.String,
            "target": pl.String,
            "relationship": pl.String,
            "source_columns": pl.List(pl.String),
            "target_columns": pl.List(pl.String),
            "edge": pl.Int64,
        }
    )
    assert table.select("path", "step", "source", "target", "relationship").rows() == [
        (1, 1, "orders", "customers", "ordered_by"),
        (1, 2, "customers", "loyalty", "account_of"),
    ]
    path = graph.join_path("orders", "loyalty")
    assert path.columns == table.columns[1:]
    assert path.equals(table.drop("path"))


@pytest.mark.parametrize("method", ["join_paths", "join_path"])
def test_empty_tables(method):
    graph = _shop()
    # The path from a dataset to itself has no steps
    table = getattr(graph, method)("orders", "orders")
    assert table.is_empty()
    assert table.columns[-7:] == [
        "step",
        "source",
        "target",
        "relationship",
        "source_columns",
        "target_columns",
        "edge",
    ]
    assert graph.join_paths("customers", "orders").is_empty()


def test_ids_and_labels():
    graph = _shop()
    orders, loyalty = graph.get_id_from_label("orders"), graph.get_id_from_label("loyalty")
    assert graph.join_paths(orders, loyalty).equals(graph.join_paths("orders", "loyalty"))
    assert graph.join_path(orders, "loyalty").equals(graph.join_path("orders", loyalty))


def test_no_path_message():
    graph = _shop()
    with pytest.raises(ec.JoinPathError) as raised:
        graph.join_path("customers", "orders")
    error = raised.value
    assert isinstance(error, ValueError)
    assert (error.code, error.source, error.target, error.paths) == (
        "E_NO_PATH",
        "customers",
        "orders",
        [],
    )
    assert str(error).startswith("E_NO_PATH: no path leads from customers to orders; one leads")
    with pytest.raises(ec.JoinPathError, match=r"^E_NO_PATH: no path leads from orders to notes$"):
        graph.join_path("orders", "notes")


def test_ambiguous_path_message():
    graph = ec.Graph(directed=True).add_nodes(["sales", "store", "date"])
    graph.add_edge("sales", "date", name="sale_date")
    graph.add_edge("sales", "store", name="sale_store")
    graph.add_edge("store", "date", name="closing_date")
    graph.add_edge("sales", "date")
    with pytest.raises(ec.JoinPathError) as raised:
        graph.join_path("sales", "date")
    assert raised.value.code == "E_AMBIGUOUS_PATH"
    assert raised.value.paths == [["sale_date"], ["sale_store", "closing_date"]]
    assert str(raised.value) == (
        "E_AMBIGUOUS_PATH: two or more paths lead from sales to date, so a join of the two is "
        "ambiguous: sale_date; or sale_store, then closing_date"
    )
    assert graph.join_paths("sales", "date")["path"].n_unique() == 3


def test_errors():
    graph = _shop()
    for method in ("join_paths", "join_path"):
        with pytest.raises(ec.NodeNotFoundError):
            getattr(graph, method)("orders", "nowhere")
        with pytest.raises(ec.NodeNotFoundError):
            getattr(graph, method)(99, "orders")
    assert graph.count_nodes() == 5

    undirected = ec.Graph().add_nodes(["a", "b"]).add_edge("a", "b")
    for call in (undirected.join_steps, lambda: undirected.join_path("a", "b")):
        with pytest.raises(ValueError, match="directed graph"):
            call()

    bad = ec.Graph(directed=True).add_nodes(["a"]).add_edge("a", "a", cardinality="ManyToMany")
    with pytest.raises(ValueError, match="Edge 1 has the cardinality 'ManyToMany'"):
        bad.join_steps()


def test_join_steps_is_recorded():
    graph = _shop()
    steps = graph.join_steps()
    assert (graph.steps[-1].kind, graph.steps[-1].code) == (KIND_TRANSFORM, "G.join_steps()")
    assert steps.steps[0].code == "G.join_steps()"
