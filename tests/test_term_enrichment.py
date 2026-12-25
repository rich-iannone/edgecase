"""Tests for term_enrichment(), map_to_slim() and go_slim(), on the terms of
tests/data/obo/cell_death.obo and the annotations of tests/data/gaf/cell_death.gaf. The expected
values are worked out by hand from the hypergeometric distribution; scripts/compare_goatools.py
checks the two methods against goatools on the whole Gene Ontology."""

import itertools
import math
import warnings
from fractions import Fraction
from pathlib import Path

import edgecase as ec
import polars as pl
import pytest
from edgecase.datasets import GO_DIR
from edgecase.enrichment import _adjusted, _p_value

DATA = Path(__file__).parent / "data"
GAF = DATA / "gaf" / "cell_death.gaf"
CELL_DEATH = DATA / "obo" / "cell_death.obo"

ROOT = "GO:0008150"
CELLULAR = "GO:0009987"
DEATH = "GO:0008219"
PROGRAMMED = "GO:0012501"
APOPTOSIS = "GO:0006915"
EXECUTION = "GO:0097194"
NECROTIC = "GO:0097300"
COMPONENT = "GO:0005575"

CASP3 = "UniProtKB:P42574"
BAX = "UniProtKB:Q07812"
CASP8 = "UniProtKB:Q14790"
RIPK3 = "UniProtKB:Q9Y572"
MLKL = "UniProtKB:Q8NB16"
MOUSE_RIPK3 = "MGI:2154952"
TP53 = "UniProtKB:P04637"

# Six of the GAF file's items are under biological_process: three under apoptosis, two under
# its execution phase and three under necrotic death. TP53 is under cellular_component alone
STUDY = [CASP3, BAX, CASP8]

SCHEMA = {
    "term": pl.String,
    "study_count": pl.Int64,
    "study_size": pl.Int64,
    "population_count": pl.Int64,
    "population_size": pl.Int64,
    "fold_enrichment": pl.Float64,
    "p_value": pl.Float64,
    "p_adjusted": pl.Float64,
}


@pytest.fixture(scope="module")
def go():
    return ec.from_obo(CELL_DEATH)


@pytest.fixture(scope="module")
def gaf():
    return ec.read_gaf(GAF)


def quietly(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def by_term(table: pl.DataFrame) -> dict:
    return {row["term"]: row for row in table.rows(named=True)}


def exact(k: int, K: int, n: int, N: int, alternative: str) -> Fraction:
    """The test's p-value, from the exact hypergeometric probabilities."""
    low, high = max(0, n - (N - K)), min(K, n)
    pmf = {
        i: Fraction(math.comb(K, i) * math.comb(N - K, n - i), math.comb(N, n))
        for i in range(low, high + 1)
    }
    if alternative == "greater":
        return sum((p for i, p in pmf.items() if i >= k), Fraction(0))
    if alternative == "less":
        return sum((p for i, p in pmf.items() if i <= k), Fraction(0))
    bound = pmf[k] * (1 + Fraction(1, 10**7))
    return sum((p for p in pmf.values() if p <= bound), Fraction(0))


# --- term_enrichment() -----------------------------------------------------------------------


def test_term_enrichment_table(go, gaf):
    with pytest.warns(UserWarning, match=r"'GO:0070265'"):
        table = go.term_enrichment(STUDY, gaf)
    assert table.schema == SCHEMA
    # Every term that an item of the population is under is tested, by increasing p-value and
    # then in the order of the graph's nodes; regulation and the cell aren't
    order = {label: n for n, label in enumerate(go.get_node_df()["label"])}
    ones = sorted([ROOT, CELLULAR, DEATH, PROGRAMMED, NECROTIC, COMPONENT], key=order.get)
    assert table["term"].to_list() == [APOPTOSIS, EXECUTION, *ones]
    rows = by_term(table)
    # All three of the study's items are among the three of six under apoptosis: 1 in C(6, 3)
    assert rows[APOPTOSIS] == {
        "term": APOPTOSIS,
        "study_count": 3,
        "study_size": 3,
        "population_count": 3,
        "population_size": 6,
        "fold_enrichment": 2.0,
        "p_value": pytest.approx(1 / 20),
        "p_adjusted": pytest.approx(7 / 20),
    }
    # Two of two under the execution phase: C(4, 1) in C(6, 3)
    assert rows[EXECUTION]["p_value"] == pytest.approx(4 / 20)
    assert rows[EXECUTION]["fold_enrichment"] == 2.0
    assert rows[EXECUTION]["p_adjusted"] == pytest.approx(4 / 20 * 7 / 2)
    assert rows[NECROTIC]["study_count"] == 0
    assert rows[NECROTIC]["fold_enrichment"] == 0.0
    for term in (ROOT, CELLULAR, DEATH, PROGRAMMED):
        assert (rows[term]["population_count"], rows[term]["fold_enrichment"]) == (6, 1.0)
        assert rows[term]["p_value"] == rows[term]["p_adjusted"] == 1.0


def test_term_enrichment_per_root(go, gaf):
    # cellular_component is counted apart: its one item, not in the study, is the population
    rows = by_term(quietly(go.term_enrichment, STUDY + [TP53], gaf))
    assert rows[COMPONENT]["population_size"] == 1
    assert rows[COMPONENT]["study_size"] == 1
    assert rows[COMPONENT]["p_value"] == 1.0
    assert rows[APOPTOSIS]["study_size"] == 3
    assert rows[APOPTOSIS]["population_size"] == 6
    rows = by_term(quietly(go.term_enrichment, STUDY, gaf))
    assert (rows[COMPONENT]["study_size"], rows[COMPONENT]["fold_enrichment"]) == (0, 0.0)


def test_term_enrichment_corrected_per_root():
    # Two trees of four items, each with two terms tested: each p-value is corrected among its
    # own tree's two, not all four
    graph = ec.Graph(directed=True).add_edges([("a", "r1"), ("b", "r2")], auto_create_nodes=True)
    annotations = {"x": "a", "z": "b"}
    annotations |= {f"y{i}": "r1" for i in range(3)} | {f"w{i}": "r2" for i in range(3)}
    for correction in ("bonferroni", "holm", "fdr"):
        table = graph.term_enrichment(["x", "z"], annotations, correction=correction, rel=None)
        rows = by_term(table)
        for term in ("a", "b"):
            assert rows[term]["p_value"] == pytest.approx(1 / 4), correction
            assert rows[term]["p_adjusted"] == pytest.approx(1 / 2), correction
            assert rows[term]["population_size"] == 4


def test_term_enrichment_several_roots():
    # a is under two roots, and counted among the items under either
    graph = ec.Graph(directed=True).add_edges([("a", "r1"), ("a", "r2")], auto_create_nodes=True)
    annotations = {"x": "r1", "y": "r2", "z": "a", "v": "r1"}
    rows = by_term(graph.term_enrichment(["z", "x"], annotations, rel=None))
    assert (rows["a"]["population_size"], rows["a"]["study_size"]) == (4, 2)
    assert (rows["a"]["population_count"], rows["a"]["study_count"]) == (1, 1)
    assert rows["a"]["p_value"] == pytest.approx(1 / 2)
    assert (rows["r1"]["population_size"], rows["r1"]["study_size"]) == (3, 2)
    assert (rows["r2"]["population_size"], rows["r2"]["study_size"]) == (2, 1)


@pytest.mark.parametrize(
    "alternative, term, expected",
    [
        ("greater", APOPTOSIS, 1 / 20),
        ("less", APOPTOSIS, 1.0),
        # Counts 0 and 3 are each 1/20 likely, and 1 and 2 are 9/20 each
        ("two-sided", APOPTOSIS, 2 / 20),
        ("greater", NECROTIC, 1.0),
        ("less", NECROTIC, 1 / 20),
        ("two-sided", NECROTIC, 2 / 20),
        ("greater", EXECUTION, 4 / 20),
        ("less", EXECUTION, 1.0),
        # Counts 2 and 0 are 4/20 likely each, and 1 is 12/20
        ("two-sided", EXECUTION, 8 / 20),
    ],
)
def test_term_enrichment_alternatives(go, gaf, alternative, term, expected):
    table = quietly(go.term_enrichment, STUDY, gaf, alternative=alternative, correction=None)
    row = by_term(table)[term]
    assert row["p_value"] == pytest.approx(expected)
    assert row["p_adjusted"] == row["p_value"]


def test_term_enrichment_corrections(go, gaf):
    def adjusted(correction):
        rows = by_term(quietly(go.term_enrichment, STUDY, gaf, correction=correction))
        return rows[APOPTOSIS]["p_adjusted"], rows[EXECUTION]["p_adjusted"]

    # Seven terms tested under biological_process, with p-values 1/20, 4/20 and five of 1
    assert adjusted("bonferroni") == (pytest.approx(7 / 20), 1.0)
    assert adjusted("holm") == (pytest.approx(7 / 20), 1.0)
    assert adjusted("fdr") == (pytest.approx(7 / 20), pytest.approx(14 / 20))
    assert adjusted(None) == (pytest.approx(1 / 20), pytest.approx(4 / 20))


def test_p_values_exact():
    # Every table of up to 14 items, against the exact probabilities
    for N in range(1, 15):
        for K, n in itertools.product(range(N + 1), repeat=2):
            for k in range(max(0, n - (N - K)), min(K, n) + 1):
                for alternative in ("greater", "less", "two-sided"):
                    expected = float(exact(k, K, n, N, alternative))
                    found = _p_value(k, K, n, N, alternative)
                    assert found == pytest.approx(expected, rel=1e-9, abs=1e-15), (
                        k,
                        K,
                        n,
                        N,
                        alternative,
                    )


@pytest.mark.parametrize(
    "k, K, n, N",
    [(40, 50, 100, 20000), (3, 300, 400, 20000), (120, 300, 400, 1000), (0, 500, 500, 2000)],
)
def test_p_values_large(k, K, n, N):
    # Small p-values keep their precision, far into the tails
    for alternative in ("greater", "less", "two-sided"):
        expected = float(exact(k, K, n, N, alternative))
        assert _p_value(k, K, n, N, alternative) == pytest.approx(expected, rel=1e-9)


def test_adjusted():
    values = [0.01, 0.04, 0.03, 0.2, 0.5]
    assert _adjusted(values, "bonferroni") == pytest.approx([0.05, 0.2, 0.15, 1.0, 1.0])
    # Holm's: 5 × 0.01, 4 × 0.03, 3 × 0.04, 2 × 0.2, 1 × 0.5, each at least the one before
    assert _adjusted(values, "holm") == pytest.approx([0.05, 0.12, 0.12, 0.4, 0.5])
    # Benjamini and Hochberg's: 0.01 × 5, 0.04 × 5/3, 0.03 × 5/2, 0.2 × 5/4 and 0.5, each at
    # most the one after
    assert _adjusted(values, "fdr") == pytest.approx([0.05, 0.0666667, 0.0666667, 0.25, 0.5])
    assert _adjusted(values, None) == values
    assert _adjusted([], "fdr") == []


def test_adjusted_against_scipy():
    stats = pytest.importorskip("scipy.stats")
    values = [0.001, 0.2, 0.03, 0.03, 0.9, 0.04, 0.5, 0.0001, 1.0]
    expected = stats.false_discovery_control(values, method="bh")
    assert _adjusted(values, "fdr") == pytest.approx(list(expected))


def test_term_enrichment_population(go, gaf):
    population = [CASP3, BAX, CASP8, RIPK3, "unannotated"]
    rows = by_term(quietly(go.term_enrichment, STUDY, gaf, population=population))
    # The population's annotated items alone count
    assert rows[APOPTOSIS]["population_size"] == 4
    assert rows[APOPTOSIS]["population_count"] == 3
    # Three of the four drawn from four, three of them under apoptosis: 1 in C(4, 3)
    assert rows[APOPTOSIS]["p_value"] == pytest.approx(1 / 4)
    assert NECROTIC in rows and COMPONENT not in rows
    assert rows[NECROTIC]["population_count"] == 1


def test_term_enrichment_study_outside(go, gaf):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = go.term_enrichment([*STUDY, "nobody", CASP3], gaf)
    messages = [str(w.message) for w in caught]
    assert "1 study item (such as 'nobody') isn't in the annotations, and is left out" in messages
    assert by_term(table)[APOPTOSIS]["study_size"] == 3
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        go.term_enrichment([*STUDY, RIPK3, "nobody"], gaf, population=STUDY)
    messages = [str(w.message) for w in caught]
    assert (
        "2 study items (such as 'UniProtKB:Q9Y572') aren't in the population, and are left out"
        in messages
    )


def test_term_enrichment_rel(go, gaf):
    # By is_a alone, caspase-3 isn't under apoptosis: two of the study's three are, of two
    rows = by_term(quietly(go.term_enrichment, STUDY, gaf, rel="EXTENDS"))
    assert (rows[APOPTOSIS]["study_count"], rows[APOPTOSIS]["population_count"]) == (2, 2)
    assert rows[APOPTOSIS]["p_value"] == pytest.approx(4 / 20)


def test_term_enrichment_one_item(go):
    # An item rather than a list, and a term by its alt_id
    table = go.term_enrichment("a", {"a": "GO:0006917", "b": NECROTIC})
    assert by_term(table)[APOPTOSIS]["p_value"] == pytest.approx(1 / 2)


def test_term_enrichment_nothing(go, gaf):
    table = quietly(go.term_enrichment, [], gaf)
    assert table.schema == SCHEMA
    assert table["study_count"].to_list() == [0] * table.height
    assert table["p_value"].to_list() == [1.0] * table.height
    with pytest.warns(UserWarning, match="isn't in the annotations"):
        table = go.term_enrichment(["a"], {})
    assert table.height == 0
    assert table.schema == SCHEMA


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"alternative": "two.sided"}, ValueError, r"alternative= should be one of 'greater', "),
        ({"alternative": None}, ValueError, r"alternative= should be one of"),
        ({"correction": "BH"}, ValueError, r"correction= should be one of 'fdr', 'bonferroni'"),
        ({"rel": ["EXTENDS", 3]}, TypeError, r"rel= should be a string"),
    ],
)
def test_term_enrichment_bad_arguments(go, kwargs, error, match):
    with pytest.raises(error, match=match):
        go.term_enrichment(["a"], {"a": APOPTOSIS}, **kwargs)


def test_term_enrichment_bad_annotations(go):
    with pytest.raises(TypeError, match=r"annotations= should be a dict"):
        go.term_enrichment(["a"], [("a", APOPTOSIS)])
    graph = ec.Graph(directed=False).add_edges([("a", "b")], auto_create_nodes=True)
    with pytest.raises(ValueError, match="propagate over a directed graph"):
        graph.term_enrichment(["x"], {"x": "a"})


# --- map_to_slim() ---------------------------------------------------------------------------

SLIM = [DEATH, PROGRAMMED, APOPTOSIS]


def test_map_to_slim_most_specific(go, gaf):
    table = quietly(go.map_to_slim, gaf, SLIM)
    assert table.schema == {"item": pl.String, "term": pl.String}
    # Caspase-3's execution phase is a part of apoptosis; caspase-8's two terms map to apoptosis
    # once; the cellular_component item maps to none
    assert table.rows() == [
        (CASP3, APOPTOSIS),
        (BAX, APOPTOSIS),
        (CASP8, APOPTOSIS),
        (RIPK3, PROGRAMMED),
        (MLKL, PROGRAMMED),
        (MOUSE_RIPK3, PROGRAMMED),
    ]


def test_map_to_slim_all(go, gaf):
    table = quietly(go.map_to_slim, gaf, SLIM, all=True)
    order = {label: n for n, label in enumerate(go.get_node_df()["label"])}
    pcd = sorted([DEATH, PROGRAMMED], key=order.get)
    apoptosis = sorted(SLIM, key=order.get)
    assert table.rows() == [
        *[(CASP3, term) for term in apoptosis],
        *[(BAX, term) for term in apoptosis],
        *[(CASP8, term) for term in apoptosis],
        *[(item, term) for item in (RIPK3, MLKL, MOUSE_RIPK3) for term in pcd],
    ]


def test_map_to_slim_subset(go, gaf):
    # biological_process is the file's one term of goslim_generic
    table = quietly(go.map_to_slim, gaf, "goslim_generic")
    assert table["term"].unique().to_list() == [ROOT]
    assert table["item"].to_list() == [CASP3, BAX, CASP8, RIPK3, MLKL, MOUSE_RIPK3]


def test_map_to_slim_graph(go, gaf):
    slim = ec.Graph(directed=True).add_edges(
        [(APOPTOSIS, PROGRAMMED), (PROGRAMMED, DEATH)], auto_create_nodes=True
    )
    assert quietly(go.map_to_slim, gaf, slim).equals(quietly(go.map_to_slim, gaf, SLIM))


def test_map_to_slim_term_itself(go):
    # A term of the slim maps to itself, and an alt_id is its term
    table = go.map_to_slim({"a": APOPTOSIS, "b": "GO:0006917"}, ["GO:0008632", DEATH])
    assert table.rows() == [("a", APOPTOSIS), ("b", APOPTOSIS)]


def test_map_to_slim_rel(go, gaf):
    # By is_a alone, the execution phase is a cellular process and under none of the slim
    table = quietly(go.map_to_slim, gaf, SLIM, rel="EXTENDS")
    assert table.filter(pl.col("item") == CASP3).height == 0
    assert table.filter(pl.col("item") == CASP8).rows() == [(CASP8, APOPTOSIS)]


def test_map_to_slim_cycle():
    # a, b and c are each above the others: no one of them is more specific
    graph = ec.Graph(directed=True).add_edges(
        [("a", "b"), ("b", "c"), ("c", "a"), ("d", "a")], auto_create_nodes=True
    )
    table = graph.map_to_slim({"x": "d"}, ["a", "b"], rel=None)
    assert sorted(table["term"].to_list()) == ["a", "b"]


def test_map_to_slim_integer_items(go):
    table = go.map_to_slim({7: APOPTOSIS, 3: NECROTIC}, SLIM)
    assert table.schema["item"] == pl.Int64
    assert table.rows() == [(7, APOPTOSIS), (3, PROGRAMMED)]


def test_map_to_slim_unknown_terms(go):
    with pytest.warns(UserWarning, match=r"2 slim terms that the graph doesn't have \(such as "):
        table = go.map_to_slim({"a": APOPTOSIS}, [DEATH, "GO:9999999", 999])
    assert table.rows() == [("a", DEATH)]
    with pytest.warns(UserWarning, match=r"1 slim term .* is left out"):
        go.map_to_slim({"a": APOPTOSIS}, [DEATH, "GO:9999999"])


def test_map_to_slim_nothing(go):
    table = go.map_to_slim({}, SLIM)
    assert table.height == 0
    assert table.schema == {"item": pl.String, "term": pl.String}
    assert go.map_to_slim({"a": APOPTOSIS}, []).height == 0


def test_map_to_slim_bad_arguments(go):
    with pytest.raises(ValueError, match=r"No term of the graph is in the subset 'goslim_agr'"):
        go.map_to_slim({"a": APOPTOSIS}, "goslim_agr")
    with pytest.raises(TypeError, match=r"slim= should be the name of a subset, .* not int"):
        go.map_to_slim({"a": APOPTOSIS}, 3)
    with pytest.raises(TypeError, match=r"all= should be True or False, not 'yes'"):
        go.map_to_slim({"a": APOPTOSIS}, SLIM, all="yes")
    with pytest.raises(TypeError, match=r"A term should be a string label or an integer"):
        go.map_to_slim({"a": APOPTOSIS}, [1.5])
    with pytest.raises(TypeError, match=r"annotations= should be a dict"):
        go.map_to_slim([("a", APOPTOSIS)], SLIM)


# --- go_slim() -------------------------------------------------------------------------------


def test_go_slim():
    slim = ec.go_slim()
    assert slim.is_directed()
    assert (slim.count_nodes(), slim.count_edges()) == (140, 64)
    nodes = slim.get_node_df()
    counts = dict(nodes.group_by("namespace").len().iter_rows())
    assert counts == {"biological_process": 72, "molecular_function": 40, "cellular_component": 28}
    assert nodes["subset"].list.contains("goslim_generic").all()
    assert PROGRAMMED in nodes["label"].to_list()
    header = ec.read_obo(GO_DIR / "goslim_generic.obo.gz")["header"]
    assert header["data-version"] == "go/releases/2026-07-26/subsets/goslim_generic.owl"


def test_go_slim_as_a_slim(go, gaf):
    # Of the slim's terms, the file has programmed cell death alone
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = go.map_to_slim(gaf, ec.go_slim())
    assert any("139 slim terms that the graph doesn't have" in str(w.message) for w in caught)
    assert table["term"].unique().to_list() == [PROGRAMMED]
    assert table.height == 6
