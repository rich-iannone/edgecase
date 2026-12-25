"""Tests for term_similarity() and item_similarity(), on the terms of
tests/data/obo/cell_death.obo and the annotations of tests/data/gaf/cell_death.gaf. The expected
values are worked out by hand from the measures' definitions; scripts/compare_goatools.py checks
them against goatools on the whole Gene Ontology."""

import math
import warnings
from pathlib import Path

import edgecase as ec
import polars as pl
import pytest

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
REGULATION = "GO:0043067"
COMPONENT = "GO:0005575"
CELL = "CL:0000000"

CASP3 = "UniProtKB:P42574"
BAX = "UniProtKB:Q07812"
CASP8 = "UniProtKB:Q14790"
RIPK3 = "UniProtKB:Q9Y572"
TP53 = "UniProtKB:P04637"

# The information content of the GAF file's annotations: six items under biological_process,
# three of them under apoptosis, two under its execution phase and three under necrotic death
IC_APOPTOSIS = math.log(2)
IC_EXECUTION = math.log(3)
LIN = 2 * IC_APOPTOSIS / (IC_APOPTOSIS + IC_EXECUTION)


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


def score(go, a, b, method, annotations=None, **kwargs):
    table = quietly(go.term_similarity, a, b, annotations, method=method, **kwargs)
    assert table.height == 1
    return table["similarity"][0]


# --- term_similarity() -----------------------------------------------------------------------


def test_term_similarity_table(go, gaf):
    table = quietly(go.term_similarity, [APOPTOSIS, EXECUTION, NECROTIC], annotations=gaf)
    assert table.schema == {"term1": pl.String, "term2": pl.String, "similarity": pl.Float64}
    pairs = [
        (a, b) for a in (APOPTOSIS, EXECUTION, NECROTIC) for b in (APOPTOSIS, EXECUTION, NECROTIC)
    ]
    assert table.select("term1", "term2").rows() == pairs
    expected = {
        (APOPTOSIS, APOPTOSIS): IC_APOPTOSIS,
        (APOPTOSIS, EXECUTION): IC_APOPTOSIS,
        (EXECUTION, EXECUTION): IC_EXECUTION,
        (APOPTOSIS, NECROTIC): 0.0,
        (EXECUTION, NECROTIC): 0.0,
        (NECROTIC, NECROTIC): IC_APOPTOSIS,
    }
    for a, b, value in table.rows():
        assert value == pytest.approx(expected.get((a, b), expected.get((b, a))))


def test_term_similarity_others(go, gaf):
    table = quietly(go.term_similarity, APOPTOSIS, [NECROTIC, EXECUTION], gaf)
    assert table.select("term1", "term2").rows() == [(APOPTOSIS, NECROTIC), (APOPTOSIS, EXECUTION)]
    # A node ID and an alt_id are terms too, given by their labels
    node = go._graph.id_from_label(EXECUTION)
    again = quietly(go.term_similarity, "GO:0006917", [NECROTIC, node], gaf)
    assert again.equals(table)


def test_resnik(go, gaf):
    assert score(go, APOPTOSIS, EXECUTION, "resnik", gaf) == pytest.approx(IC_APOPTOSIS)
    # The most informative common ancestor of apoptosis and necrotic death is programmed cell
    # death, which every item of biological_process is annotated to
    assert score(go, APOPTOSIS, NECROTIC, "resnik", gaf) == 0.0
    # By is_a alone, the execution phase isn't under apoptosis
    assert score(go, APOPTOSIS, EXECUTION, "resnik", gaf, rel="EXTENDS") == 0.0


def test_lin(go, gaf):
    assert score(go, APOPTOSIS, EXECUTION, "lin", gaf) == pytest.approx(LIN)
    assert score(go, APOPTOSIS, APOPTOSIS, "lin", gaf) == 1.0
    assert score(go, APOPTOSIS, NECROTIC, "lin", gaf) == 0.0
    # Two terms of no information content, and a term and itself
    assert score(go, ROOT, CELLULAR, "lin", gaf) == 0.0
    assert score(go, ROOT, ROOT, "lin", gaf) == 1.0


def test_jiang_conrath(go, gaf):
    # The largest information content under biological_process is the execution phase's
    distance = IC_EXECUTION - IC_APOPTOSIS
    expected = 1 - distance / IC_EXECUTION
    assert score(go, APOPTOSIS, EXECUTION, "jiang_conrath", gaf) == pytest.approx(expected)
    # A distance of more than the largest is 0
    assert score(go, APOPTOSIS, NECROTIC, "jiang_conrath", gaf) == 0.0
    assert score(go, EXECUTION, EXECUTION, "jiang_conrath", gaf) == 1.0
    # cellular_component's only term has none
    assert score(go, COMPONENT, COMPONENT, "jiang_conrath", gaf) == 1.0


def test_schlicker(go, gaf):
    # Lin's, by one less the frequency of apoptosis, 1/2
    assert score(go, APOPTOSIS, EXECUTION, "schlicker", gaf) == pytest.approx(LIN / 2)
    assert score(go, EXECUTION, EXECUTION, "schlicker", gaf) == pytest.approx(2 / 3)
    assert score(go, APOPTOSIS, NECROTIC, "schlicker", gaf) == 0.0


def test_wu_palmer(go):
    # Depths, in terms: apoptosis 5 and its execution phase 6, by its part_of edge to it
    assert score(go, APOPTOSIS, EXECUTION, "wu_palmer") == pytest.approx(10 / 11)
    # Programmed cell death is 4 deep, and necrotic death 5
    assert score(go, APOPTOSIS, NECROTIC, "wu_palmer") == pytest.approx(8 / 10)
    # Regulation (3 deep) shares only the root with apoptosis
    assert score(go, REGULATION, APOPTOSIS, "wu_palmer") == pytest.approx(2 / 8)
    assert score(go, ROOT, ROOT, "wu_palmer") == 1.0
    # By is_a alone the execution phase is 3 deep, under cellular process
    assert score(go, APOPTOSIS, EXECUTION, "wu_palmer", rel="EXTENDS") == pytest.approx(4 / 8)
    # Every edge: the execution phase occurs in the cell, a root
    assert score(go, EXECUTION, CELL, "wu_palmer", rel=None) == pytest.approx(2 / 7)


def test_wang(go):
    # Apoptosis's S-values: 1, then 0.8 for each is_a edge up, to the root
    apoptosis = [1, 0.8, 0.64, 0.512, 0.4096]
    # The execution phase's: 1, then 0.6 for apoptosis (by part_of), 0.48 and 0.384 above it,
    # and 0.8 for cellular process (by is_a, more than by apoptosis) and 0.64 for the root
    execution = [1, 0.6, 0.48, 0.384, 0.8, 0.64]
    expected = (sum(apoptosis) + sum(execution[1:])) / (sum(apoptosis) + sum(execution))
    assert score(go, APOPTOSIS, EXECUTION, "wang") == pytest.approx(expected)
    assert score(go, APOPTOSIS, APOPTOSIS, "wang") == 1.0


def test_wang_weights(go):
    apoptosis = [1, 0.5, 0.25, 0.125, 0.0625]
    execution = [1, 0.6, 0.3, 0.15, 0.5, 0.25]
    expected = (sum(apoptosis) + sum(execution[1:])) / (sum(apoptosis) + sum(execution))
    value = score(go, APOPTOSIS, EXECUTION, "wang", weights={"EXTENDS": 0.5})
    assert value == pytest.approx(expected)
    # part_of weighing as much as is_a: the execution phase's S-values are 1, 0.8, 0.64,
    # 0.512, 0.8 and 0.64
    execution = [1, 0.8, 0.64, 0.512, 0.8, 0.64]
    apoptosis = [1, 0.8, 0.64, 0.512, 0.4096]
    expected = (sum(apoptosis) + sum(execution[1:])) / (sum(apoptosis) + sum(execution))
    value = score(go, APOPTOSIS, EXECUTION, "wang", weights={"part_of": 0.8})
    assert value == pytest.approx(expected)
    # Any other relationship weighs 0.7: the cell, a root, is by occurs_in above the execution
    # phase, and the two share only it
    execution = [1, 0.6, 0.48, 0.384, 0.8, 0.64, 0.7]
    value = score(go, EXECUTION, CELL, "wang", rel=None)
    assert value == pytest.approx((0.7 + 1) / (sum(execution) + 1))


def test_null_without_common_ancestors(go, gaf):
    for method in ("resnik", "lin", "jiang_conrath", "schlicker", "wu_palmer", "wang"):
        assert score(go, APOPTOSIS, COMPONENT, method, gaf) is None, method


def test_null_without_annotations(go, gaf):
    # No item is annotated to regulation, whose information content is null
    for method in ("resnik", "lin", "jiang_conrath", "schlicker"):
        assert score(go, REGULATION, APOPTOSIS, method, gaf) is None, method
        assert score(go, REGULATION, REGULATION, method, gaf) is None, method


def test_information_content_table(go, gaf):
    content = quietly(go.information_content, gaf)
    terms = [APOPTOSIS, EXECUTION, NECROTIC, REGULATION]
    for method in ("resnik", "lin", "jiang_conrath", "schlicker"):
        mine = quietly(go.term_similarity, terms, annotations=gaf, method=method)
        assert go.term_similarity(terms, annotations=content, method=method).equals(mine)


def test_term_similarity_warns_once(go, gaf):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        go.term_similarity(APOPTOSIS, annotations=gaf)
    assert len(caught) == 1
    assert "'GO:0070265'" in str(caught[0].message)


def test_term_similarity_nothing(go, gaf):
    table = go.term_similarity([], method="wang")
    assert table.height == 0
    assert table.schema == {"term1": pl.String, "term2": pl.String, "similarity": pl.Float64}
    assert go.term_similarity(APOPTOSIS, [], method="wang").height == 0


def test_cycle():
    graph = ec.Graph(directed=True).add_edges(
        [("a", "b"), ("b", "c"), ("c", "a"), ("d", "c")], auto_create_nodes=True
    )
    for method in ("wu_palmer", "wang"):
        table = graph.term_similarity(["a", "b", "c", "d"], method=method, rel=None)
        assert all(0 < value <= 1 for value in table["similarity"]), method


def test_several_roots():
    graph = ec.Graph(directed=True).add_edges(
        [("a", "r1"), ("a", "r2"), ("b", "r2")], auto_create_nodes=True
    )
    assert graph.term_similarity("a", "b", method="wu_palmer", rel=None)["similarity"][0] == 0.5


def test_jiang_conrath_largest_under_the_root():
    # Two trees: under r1, q (one item of four) and p (two); under r2, t (one of eight)
    graph = ec.Graph(directed=True).add_edges(
        [("q", "p"), ("p", "r1"), ("t", "r2")], auto_create_nodes=True
    )
    annotations = {"x": "q", "y": "p", "z": "r1", "w": "r1", "u": "t"}
    annotations |= {f"v{i}": "r2" for i in range(7)}
    table = graph.term_similarity("p", "q", annotations, method="jiang_conrath", rel=None)
    # The distance, ln 2, is over the largest under r1, ln 4, not the largest of all, ln 8
    assert table["similarity"][0] == pytest.approx(1 - math.log(2) / math.log(4))


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"method": "cosine"}, ValueError, r"method= should be one of 'resnik', 'lin', .* not 'c"),
        ({"method": "lin"}, ValueError, r"method='lin' measures by information content"),
        ({"method": "lin", "weights": {}}, ValueError, r"weights= are the edges' weights of"),
        ({"method": "wang", "weights": [0.5]}, TypeError, r"weights= should be a dict"),
        ({"method": "wang", "weights": {"part_of": 0}}, ValueError, r"above 0 and at most 1"),
        ({"method": "wang", "weights": {"part_of": 1.5}}, ValueError, r"not 1.5 for 'part_of'"),
        ({"method": "wang", "weights": {"part_of": True}}, ValueError, r"not True"),
        ({"method": "wang", "rel": ["EXTENDS", 3]}, TypeError, r"rel= should be a string"),
    ],
)
def test_term_similarity_bad_arguments(go, kwargs, error, match):
    with pytest.raises(error, match=match):
        go.term_similarity(APOPTOSIS, **kwargs)


def test_term_similarity_bad_terms(go, gaf):
    with pytest.raises(ValueError, match=r"The graph has no term 'GO:9999999'"):
        go.term_similarity([APOPTOSIS, "GO:9999999"], method="wang")
    with pytest.raises(ValueError, match=r"The graph has no term 999"):
        go.term_similarity(APOPTOSIS, 999, method="wang")
    with pytest.raises(TypeError, match=r"A term should be a string label or an integer"):
        go.term_similarity([1.5], method="wang")
    with pytest.raises(ValueError, match=r"has no 'term' column"):
        go.term_similarity(APOPTOSIS, annotations=pl.DataFrame({"information_content": [0.0]}))
    with pytest.raises(TypeError, match=r"annotations= should be a dict"):
        go.term_similarity(APOPTOSIS, annotations=[("a", APOPTOSIS)])


def test_term_similarity_undirected():
    graph = ec.Graph(directed=False).add_edges([("a", "b")], auto_create_nodes=True)
    with pytest.raises(ValueError, match="propagate over a directed graph"):
        graph.term_similarity("a", method="wang")


# --- item_similarity() -----------------------------------------------------------------------


def test_item_similarity_table(go, gaf):
    with pytest.warns(UserWarning, match=r"'GO:0070265'"):
        table = go.item_similarity([CASP3, CASP8], gaf, [CASP8, TP53, "nobody"], method="lin")
    assert table.schema == {"item1": pl.String, "item2": pl.String, "similarity": pl.Float64}
    assert table.rows() == [
        # Caspase-3's term against caspase-8's two, by their best matches
        (CASP3, CASP8, pytest.approx((1 + LIN + 1) / 3)),
        # The tumor suppressor's term is of cellular_component, which nothing shares
        (CASP3, TP53, None),
        (CASP3, "nobody", None),
        (CASP8, CASP8, 1.0),
        (CASP8, TP53, None),
        (CASP8, "nobody", None),
    ]


@pytest.mark.parametrize(
    "combine, expected",
    [("bma", (1 + LIN + 1) / 3), ("max", 1.0), ("avg", (LIN + 1) / 2), ("rcmax", 1.0)],
)
def test_item_similarity_combine(go, gaf, combine, expected):
    table = quietly(go.item_similarity, CASP3, gaf, CASP8, method="lin", combine=combine)
    assert table["similarity"][0] == pytest.approx(expected)


def test_item_similarity_rcmax():
    # Two terms of x against one of y: x's best matches average 0.5, y's 1
    graph = ec.Graph(directed=True).add_edges([("a", "r"), ("b", "r")], auto_create_nodes=True)
    annotations = {"x": ["a", "b"], "y": "b"}
    table = graph.item_similarity(
        "x", annotations, "y", method="wu_palmer", combine="rcmax", rel=None
    )
    matches = [2 / 4, 1.0]
    assert table["similarity"][0] == pytest.approx(max(sum(matches) / 2, 1.0))
    table = graph.item_similarity("x", annotations, "y", method="wu_palmer", rel=None)
    assert table["similarity"][0] == pytest.approx((sum(matches) + 1.0) / 3)


def test_item_similarity_leaves_out_nulls(go):
    # x's term of cellular_component has no similarity to y's, and is left out
    annotations = {"x": [APOPTOSIS, COMPONENT], "y": EXECUTION}
    table = go.item_similarity("x", annotations, "y", method="wu_palmer")
    assert table["similarity"][0] == pytest.approx(10 / 11)


def test_item_similarity_each_against_each(go, gaf):
    table = quietly(go.item_similarity, [CASP3, BAX, RIPK3], gaf, method="wang")
    assert table.height == 9
    assert table.filter(pl.col("item1") == pl.col("item2"))["similarity"].to_list() == [1.0] * 3
    matrix = {(a, b): value for a, b, value in table.rows()}
    assert matrix[CASP3, BAX] == matrix[BAX, CASP3]
    assert matrix[CASP3, BAX] > matrix[CASP3, RIPK3]


def test_item_similarity_integer_items(go):
    table = go.item_similarity([1, 2], {1: APOPTOSIS, 2: [EXECUTION]}, method="wu_palmer")
    assert table.schema["item1"] == pl.Int64
    assert table.rows()[1] == (1, 2, pytest.approx(10 / 11))
    frame = pl.DataFrame({"item": [1, 2], "term": [APOPTOSIS, EXECUTION]})
    assert go.item_similarity([1, 2], frame, method="wu_palmer").equals(table)


def test_item_similarity_nothing(go, gaf):
    table = quietly(go.item_similarity, [], gaf)
    assert table.height == 0
    assert table.columns == ["item1", "item2", "similarity"]
    table = go.item_similarity(["a"], {}, method="wang")
    assert table.rows() == [("a", "a", None)]


def test_item_similarity_bad_arguments(go, gaf):
    with pytest.raises(ValueError, match=r"combine= should be one of 'bma', 'max', 'avg', 'rc"):
        go.item_similarity(CASP3, gaf, combine="mean")
    with pytest.raises(ValueError, match=r"method= should be one of"):
        go.item_similarity(CASP3, gaf, method="Lin")
    with pytest.raises(ValueError, match=r"weights= are the edges' weights"):
        go.item_similarity(CASP3, gaf, weights={"part_of": 0.5})
