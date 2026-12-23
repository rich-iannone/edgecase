"""Tests for audit_semantic_model(), on the models vendored from Apache Ossie
(tests/data/ossie), and against join_paths(), the components, the articulation points and the
simple cycles of random graphs."""

import re
from collections import Counter
from pathlib import Path

import edgecase as ec
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

OSSIE = Path(__file__).parent / "data" / "ossie"

KINDS = [
    "ambiguous_path",
    "duplicate_relationships",
    "cycle",
    "island",
    "search_stopped",
    "self_relationship",
    "bridge",
    "unreached",
]

CARDINALITIES = ["ManyToOne", "OneToMany", "OneToOne"]


def _found(audit):
    return [(row["kind"], row["datasets"], row["relationships"]) for row in audit.to_dicts()]


# =============================================================================
# The vendored models
# =============================================================================


def test_tpcds():
    # A star: the sales, joined to a date, a customer, an item and a store
    audit = ec.from_ossie(OSSIE / "examples" / "tpcds_semantic_model.yaml").audit_semantic_model()
    assert audit.schema == pl.Schema(
        {
            "kind": pl.String,
            "severity": pl.String,
            "datasets": pl.List(pl.String),
            "relationships": pl.List(pl.String),
            "message": pl.String,
        }
    )
    assert audit.select("kind", "severity", "message").rows() == [
        (
            "bridge",
            "info",
            "store_sales is the one link between 4 parts of the model: date_dim; customer; item; "
            "store",
        ),
        (
            "unreached",
            "info",
            "No other dataset reaches store_sales, so a query groups by its fields only if "
            "store_sales is the home of its metrics, or its anchor",
        ),
    ]


def test_the_stores_models():
    stores = OSSIE / "compliance" / "wide_table" / "stores"
    audit = ec.from_ossie(stores / "stores_ambiguous_model.ossie.yaml").audit_semantic_model()
    assert _found(audit) == [
        (
            "ambiguous_path",
            ["store_sales", "date_dim"],
            ["store_sales_to_sale_date", "store_sales_to_store", "store_to_closing_date"],
        ),
        ("bridge", ["store_sales"], []),
        ("unreached", ["store_sales"], []),
        ("unreached", ["store_returns"], []),
    ]
    assert audit["message"][0] == (
        "2 paths lead from store_sales to date_dim, so a query that joins them raises "
        "E_AMBIGUOUS_PATH: store_sales_to_sale_date; or store_sales_to_store, then "
        "store_to_closing_date"
    )
    # The model the ambiguous one is made from has no closing date
    audit = ec.from_ossie(stores / "stores_model.ossie.yaml").audit_semantic_model()
    assert _found(audit) == [
        ("bridge", ["store_sales"], []),
        ("unreached", ["store_sales"], []),
        ("unreached", ["store_returns"], []),
    ]


def test_the_retail_model():
    retail = OSSIE / "compliance" / "wide_table" / "retail" / "retail_model.ossie.yaml"
    audit = ec.from_ossie(retail).audit_semantic_model()
    assert _found(audit)[:3] == [
        (
            "island",
            ["customers", "orders", "returns", "visits"],
            ["orders_to_customers", "returns_to_customers", "customers_to_visits"],
        ),
        ("island", ["tickets"], []),
        ("bridge", ["customers"], []),
    ]
    assert audit["message"][1] == (
        "The model falls into 2 parts that no relationship joins; this one has tickets"
    )
    assert audit["message"][2] == (
        "customers is the one link between 3 parts of the model: orders; returns; visits"
    )
    assert audit.filter(pl.col("kind") == "unreached")["datasets"].list.first().to_list() == [
        "orders",
        "returns",
        "visits",
        "tickets",
    ]


def test_the_converter_models():
    # The models the NVIDIA Auto Ontology converter imports: its own sample, and the TPC-DS model
    # after a round trip through Auto Ontology, which renames the relationships but finds the same
    nvidia = OSSIE / "converters" / "nvidia"
    audit = ec.from_ossie(nvidia / "sales.semantic_model.yaml").audit_semantic_model()
    assert _found(audit) == [("unreached", ["orders"], [])]
    original = ec.from_ossie(OSSIE / "examples" / "tpcds_semantic_model.yaml")
    imported = ec.from_ossie(nvidia / "tpcds.semantic_model.yaml")
    assert original.audit_semantic_model().equals(imported.audit_semantic_model())
    assert [imported.get_edge(e).attributes["name"] for e in imported.get_edge_ids()] == [
        "store_sales_ss_sold_date_sk_to_date_dim",
        "store_sales_ss_customer_sk_to_customer",
        "store_sales_ss_item_sk_to_item",
        "store_sales_ss_store_sk_to_store",
    ]


# =============================================================================
# Random graphs, against join_paths() and the graph's own methods
# =============================================================================


@st.composite
def graphs(draw):
    n = draw(st.integers(1, 5))
    graph = ec.Graph(directed=True).add_nodes([f"d{i}" for i in range(n)])
    for k in range(draw(st.integers(0, 8))):
        source, target = draw(st.integers(0, n - 1)), draw(st.integers(0, n - 1))
        graph.add_edge(
            f"d{source}",
            f"d{target}",
            name=f"r{k}",
            cardinality=draw(st.sampled_from(CARDINALITIES)),
        )
    return graph


def _rotated(cycle):
    """A cycle of datasets, starting at its least."""
    k = cycle.index(min(cycle))
    return tuple(cycle[k:] + cycle[:k])


@settings(max_examples=300, deadline=None)
@given(graphs())
def test_findings_agree_with_the_graph(graph):
    audit = graph.audit_semantic_model()
    label = graph.get_label_from_id
    labels = [label(n) for n in sorted(graph.get_node_ids())]
    rows = audit.to_dicts()
    kinds = [row["kind"] for row in rows]
    assert kinds == sorted(kinds, key=KINDS.index)
    assert "search_stopped" not in kinds
    assert all(
        row["severity"] == ("info" if KINDS.index(row["kind"]) > 4 else "warning") for row in rows
    )

    def of(kind):
        return [row for row in rows if row["kind"] == kind]

    # The ambiguous pairs, with their counts and the relationships on their paths
    ambiguous = {}
    for a in labels:
        for b in labels:
            paths = graph.join_paths(a, b)
            if a != b and paths["path"].n_unique() > 1:
                ambiguous[(a, b)] = (paths["path"].n_unique(), set(paths["relationship"]))
    assert {
        tuple(row["datasets"]): (
            int(re.match(r"(\d+) paths lead", row["message"]).group(1)),
            set(row["relationships"]),
        )
        for row in of("ambiguous_path")
    } == ambiguous
    assert len(of("ambiguous_path")) == len(ambiguous)

    # The islands, the weakly connected components when there are two or more
    components = graph.weakly_connected_components()
    islands = {frozenset(label(n) for n in c) for c in components} if len(components) > 1 else set()
    assert {frozenset(row["datasets"]) for row in of("island")} == islands
    assert len(of("island")) == len(islands)

    # The bridges, the articulation points of the undirected graph
    undirected = graph.to_undirected()
    assert {row["datasets"][0] for row in of("bridge")} == {
        undirected.get_label_from_id(n) for n in undirected.articulation_points()
    }

    # The cycles, the simple cycles of the steps but for the two steps of a OneToOne
    steps = graph.join_steps()
    cycles = Counter(
        _rotated([label(n) for n in cycle]) for cycle in steps.simple_cycles() if len(cycle) > 1
    )
    there_and_back = Counter(
        _rotated([label(e.source), label(e.target)])
        for e in (graph.get_edge(eid) for eid in graph.get_edge_ids())
        if e.attributes["cardinality"] == "OneToOne" and e.source != e.target
    )
    assert Counter(_rotated(row["datasets"]) for row in of("cycle")) + there_and_back == cycles

    # The pairs that two or more relationships join, the relationships to themselves and the
    # datasets no step leads into
    pairs = Counter(
        frozenset((label(e.source), label(e.target)))
        for e in (graph.get_edge(eid) for eid in graph.get_edge_ids())
        if e.source != e.target
    )
    assert {frozenset(row["datasets"]) for row in of("duplicate_relationships")} == {
        pair for pair, count in pairs.items() if count > 1
    }
    assert len(of("self_relationship")) == sum(
        graph.get_edge(eid).source == graph.get_edge(eid).target for eid in graph.get_edge_ids()
    )
    into = {label(steps.get_edge(eid).target) for eid in steps.get_edge_ids()}
    assert [row["datasets"][0] for row in of("unreached")] == [d for d in labels if d not in into]


# =============================================================================
# The findings, one at a time
# =============================================================================


def test_a_clean_model():
    graph = ec.Graph(directed=True).add_nodes(["a", "b"]).add_edge("a", "b", name="r")
    audit = graph.audit_semantic_model()
    assert _found(audit) == [("unreached", ["a"], [])]


def test_duplicates_and_unnamed_relationships():
    graph = ec.Graph(directed=True).add_nodes(["a", "b"])
    graph.add_edge("a", "b").add_edge("a", "b")
    audit = graph.audit_semantic_model()
    assert _found(audit) == [
        ("ambiguous_path", ["a", "b"], ["edge 1", "edge 2"]),
        ("duplicate_relationships", ["a", "b"], ["edge 1", "edge 2"]),
        ("unreached", ["a"], []),
    ]
    assert audit["message"][:2].to_list() == [
        "2 paths lead from a to b, so a query that joins them raises E_AMBIGUOUS_PATH: edge 1; "
        "or edge 2",
        "2 relationships join a and b: edge 1, edge 2",
    ]


def test_more_paths_than_two():
    graph = ec.Graph(directed=True).add_nodes(["a", "b"])
    for name in ("r", "s", "t", "u"):
        graph.add_edge("a", "b", name=name)
    assert graph.audit_semantic_model()["message"][0] == (
        "4 paths lead from a to b, so a query that joins them raises E_AMBIGUOUS_PATH: r; or s; "
        "and 2 more"
    )


def test_cycles():
    graph = ec.Graph(directed=True).add_nodes(["a", "b", "c"])
    graph.add_edge("a", "b", name="r").add_edge("b", "c", name="s").add_edge("c", "a", name="t")
    # A OneToOne relationship's two steps make no cycle of their own, but each makes one with
    # another relationship
    graph.add_edge("a", "b", name="u", cardinality="OneToOne")
    cycles = graph.audit_semantic_model().filter(pl.col("kind") == "cycle")
    assert cycles.select("datasets", "relationships").rows() == [
        (["a", "b", "c"], ["r", "s", "t"]),
        (["a", "b"], ["r", "u"]),
        (["a", "b", "c"], ["u", "s", "t"]),
    ]
    assert (
        cycles["message"][0]
        == "The steps r, then s, then t lead from a back to itself (a → b → c → a)"
    )


def test_self_relationships():
    graph = ec.Graph(directed=True).add_nodes(["employees"])
    graph.add_edge("employees", "employees", name="managed_by")
    audit = graph.audit_semantic_model()
    assert audit.select("kind", "severity", "relationships", "message").rows() == [
        (
            "self_relationship",
            "info",
            ["managed_by"],
            "managed_by joins employees to itself, so it takes no part in join paths",
        ),
        (
            "unreached",
            "info",
            [],
            "No other dataset reaches employees, so a query groups by its fields only if "
            "employees is the home of its metrics, or its anchor",
        ),
    ]


def test_bridges():
    graph = ec.Graph(directed=True).add_nodes(["a", "b", "c", "d"])
    graph.add_edge("a", "b").add_edge("c", "b").add_edge("c", "d")
    bridges = graph.audit_semantic_model().filter(pl.col("kind") == "bridge")
    assert bridges["message"].to_list() == [
        "b is the one link between 2 parts of the model: a; c, d",
        "c is the one link between 2 parts of the model: a, b; d",
    ]


def test_the_search_stops():
    graph = ec.Graph(directed=True).add_nodes(["a", "b", "c"])
    graph.add_edge("a", "b", name="r").add_edge("b", "c", name="s")
    graph.add_edge("a", "c", name="t").add_edge("a", "c", name="u")
    assert graph.audit_semantic_model()["message"][0].startswith("3 paths lead from a to c")
    audit = graph.audit_semantic_model(max_paths=3)
    assert _found(audit) == [
        ("ambiguous_path", ["a", "c"], ["r", "s", "t"]),
        ("duplicate_relationships", ["a", "c"], ["t", "u"]),
        ("search_stopped", ["a"], []),
        ("search_stopped", ["a"], []),
        ("unreached", ["a"], []),
    ]
    messages = audit["message"].to_list()
    assert messages[0] == (
        "at least 2 paths lead from a to c, so a query that joins them raises E_AMBIGUOUS_PATH: "
        "r, then s; or t"
    )
    assert messages[2:4] == [
        "The search for paths from a stopped after 3 paths (`max_paths=`), so the paths it reports "
        "from a may not be all",
        "The search for cycles through a stopped after 3 paths (`max_paths=`), so the cycles it "
        "reports may not be all",
    ]
    assert audit["severity"][2] == "warning"


def test_the_errors():
    graph = ec.Graph(directed=True).add_nodes(["a", "b"]).add_edge("a", "b")
    with pytest.raises(ValueError, match="`max_paths=` must be at least 1; got 0"):
        graph.audit_semantic_model(max_paths=0)
    with pytest.raises(ValueError, match="directed graph"):
        ec.Graph().add_nodes(["a", "b"]).add_edge("a", "b").audit_semantic_model()
    bad = ec.Graph(directed=True).add_nodes(["a"]).add_edge("a", "a", cardinality="ManyToMany")
    with pytest.raises(ValueError, match="Edge 1 has the cardinality 'ManyToMany'"):
        bad.audit_semantic_model()


def test_no_step_is_recorded():
    graph = ec.from_ossie(OSSIE / "examples" / "tpcds_semantic_model.yaml")
    before = len(graph.steps)
    graph.audit_semantic_model()
    assert len(graph.steps) == before


def test_an_empty_graph():
    audit = ec.Graph(directed=True).audit_semantic_model()
    assert audit.is_empty() and audit.columns == [
        "kind",
        "severity",
        "datasets",
        "relationships",
        "message",
    ]
