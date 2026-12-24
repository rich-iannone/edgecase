"""Tests for read_gaf(), propagate_annotations() and information_content(), on a small GAF file
written for them (tests/data/gaf/cell_death.gaf), whose annotations are to the terms of
tests/data/obo/cell_death.obo. The expected values are worked out by hand from the GAF 2.2
format and the true-path rule; scripts/compare_goatools.py checks the three against goatools on
the whole Gene Ontology."""

import gzip
import math
import warnings
from datetime import date
from pathlib import Path

import edgecase as ec
import polars as pl
import pytest

DATA = Path(__file__).parent / "data"
GAF = DATA / "gaf" / "cell_death.gaf"
CELL_DEATH = DATA / "obo" / "cell_death.obo"

CASP3 = "UniProtKB:P42574"
BAX = "UniProtKB:Q07812"
CASP8 = "UniProtKB:Q14790"
RIPK3 = "UniProtKB:Q9Y572"
MLKL = "UniProtKB:Q8NB16"
MOUSE_RIPK3 = "MGI:2154952"
TP53 = "UniProtKB:P04637"
BID = "UniProtKB:P55957"

# The terms above each of the file's terms, in the order of the graph's nodes
ABOVE_APOPTOSIS = ["GO:0008150", "GO:0009987", "GO:0008219", "GO:0012501", "GO:0006915"]
ABOVE_NECROSIS = ["GO:0008150", "GO:0009987", "GO:0008219", "GO:0012501", "GO:0097300"]


@pytest.fixture(scope="module")
def go():
    return ec.from_obo(CELL_DEATH)


@pytest.fixture(scope="module")
def gaf():
    return ec.read_gaf(GAF)


def gaf_line(*columns: str) -> str:
    return "\t".join(columns)


def quietly(function, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return function(*args, **kwargs)


def terms(table: pl.DataFrame, item) -> list[str]:
    return table.filter(pl.col("item") == item)["term"].to_list()


# --- read_gaf() ------------------------------------------------------------------------------


def test_read_gaf_columns(gaf):
    assert gaf.columns == [
        "item",
        "term",
        "db",
        "db_object_id",
        "db_object_symbol",
        "qualifier",
        "go_id",
        "db_reference",
        "evidence_code",
        "with_from",
        "aspect",
        "db_object_name",
        "db_object_synonym",
        "db_object_type",
        "taxon",
        "date",
        "assigned_by",
        "annotation_extension",
        "gene_product_form_id",
    ]
    lists = {"qualifier", "db_reference", "with_from", "db_object_synonym", "taxon"}
    for name, dtype in gaf.schema.items():
        if name in lists:
            assert dtype == pl.List(pl.String), name
        elif name == "date":
            assert dtype == pl.Date
        else:
            assert dtype == pl.String, name


def test_read_gaf_rows(gaf):
    # The NOT annotation is left out; the comments and the blank line are skipped
    assert gaf.select("item", "term").rows() == [
        (CASP3, "GO:0097194"),
        (BAX, "GO:0006915"),
        (CASP8, "GO:0006917"),
        (CASP8, "GO:0097194"),
        (RIPK3, "GO:0097300"),
        (MLKL, "GO:0097300"),
        (MOUSE_RIPK3, "GO:0097300"),
        (TP53, "GO:0005575"),
        (BID, "GO:0070265"),
    ]
    assert gaf.row(0, named=True) == {
        "item": CASP3,
        "term": "GO:0097194",
        "db": "UniProtKB",
        "db_object_id": "P42574",
        "db_object_symbol": "CASP3",
        "qualifier": ["involved_in"],
        "go_id": "GO:0097194",
        "db_reference": ["PMID:0000001"],
        "evidence_code": "IDA",
        "with_from": [],
        "aspect": "P",
        "db_object_name": "Caspase-3",
        "db_object_synonym": ["CASP3", "CPP32"],
        "db_object_type": "protein",
        "taxon": ["taxon:9606"],
        "date": date(2026, 12, 1),
        "assigned_by": "edgecase",
        "annotation_extension": None,
        "gene_product_form_id": "UniProtKB:P42574",
    }


def test_read_gaf_lists_and_empty_columns(gaf):
    by_row = gaf.rows(named=True)
    assert by_row[1]["db_reference"] == ["PMID:0000002", "GO_REF:0000024"]
    # A line of 16 columns, without the last
    assert by_row[1]["gene_product_form_id"] is None
    assert by_row[3]["with_from"] == ["UniProtKB:Q9QZL0", "Ensembl:ENSMUSP00000022830"]
    assert by_row[3]["annotation_extension"] == "occurs_in(CL:0000000)"
    assert by_row[3]["assigned_by"] == "Ensembl"
    assert by_row[4]["taxon"] == ["taxon:9606", "taxon:10090"]
    assert by_row[4]["qualifier"] == ["acts_upstream_of_or_within"]


def test_read_gaf_item_keeps_a_prefixed_id(gaf):
    # MGI's IDs carry their database already, and aren't prefixed twice
    mouse = gaf.filter(pl.col("db") == "MGI").row(0, named=True)
    assert mouse["db_object_id"] == "MGI:2154952"
    assert mouse["item"] == "MGI:2154952"


def test_read_gaf_negated():
    table = ec.read_gaf(GAF, negated=True)
    assert table.height == 10
    negated = table.filter(pl.col("qualifier").list.contains("NOT"))
    assert negated.select("item", "term", "qualifier").rows() == [
        (MLKL, "GO:0006915", ["NOT", "involved_in"])
    ]
    # In the order of the file
    assert table["item"].to_list()[5] == MLKL


def test_read_gaf_sources(gaf, tmp_path):
    data = GAF.read_bytes()
    packed = tmp_path / "cell_death.gaf.gz"
    packed.write_bytes(gzip.compress(data))
    for source in (str(GAF), data, data.decode(), packed, gzip.compress(data)):
        assert ec.read_gaf(source).equals(gaf)


def test_read_gaf_crlf(gaf):
    data = GAF.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    assert ec.read_gaf(data).equals(gaf)


def test_read_gaf_1_0():
    # A GAF 1.0 line has 15 columns, without the last two
    text = (
        "!gaf-version: 1.0\n"
        + gaf_line(
            "UniProtKB",
            "P42574",
            "CASP3",
            "",
            "GO:0097194",
            "PMID:0000001",
            "IDA",
            "",
            "P",
            "Caspase-3",
            "CASP3",
            "protein",
            "taxon:9606",
            "20261201",
            "edgecase",
        )
        + "\n"
    )
    table = ec.read_gaf(text)
    row = table.row(0, named=True)
    assert row["item"] == CASP3
    assert row["qualifier"] == []
    assert row["annotation_extension"] is None
    assert row["gene_product_form_id"] is None


def test_read_gaf_only_comments():
    table = ec.read_gaf("!gaf-version: 2.2\n!generated-by: edgecase\n")
    assert table.height == 0
    assert table.columns[:2] == ["item", "term"]
    assert table.schema["date"] == pl.Date


def test_read_gaf_ragged_line():
    text = "!gaf-version: 2.2\n" + gaf_line("UniProtKB", "P42574", "CASP3", "", "GO:0097194")
    with pytest.raises(ValueError, match=r"Line 2 has 5 tab-separated columns"):
        ec.read_gaf(text + "\n")
    long = gaf_line(*(["x"] * 18))
    with pytest.raises(ValueError, match=r"Line 1 has 18 tab-separated columns"):
        ec.read_gaf(long + "\n")


@pytest.mark.parametrize("column, index", [("db", 0), ("db_object_id", 1), ("go_id", 4)])
def test_read_gaf_empty_required_column(column, index):
    columns = ["UniProtKB", "P42574", "CASP3", "", "GO:0097194"] + ["x"] * 12
    columns[index] = ""
    with pytest.raises(ValueError, match=rf"Line 1 has no {column}"):
        ec.read_gaf(gaf_line(*columns) + "\n")


def test_read_gaf_bad_source():
    with pytest.raises(TypeError, match="a GAF file"):
        ec.read_gaf(3)
    with pytest.raises(FileNotFoundError):
        ec.read_gaf("no_such_file.gaf")


# --- propagate_annotations() -----------------------------------------------------------------


def test_propagate_gaf(go, gaf):
    with pytest.warns(UserWarning, match=r"1 annotation, to 1 term .*'GO:0070265'\), is left"):
        table = go.propagate_annotations(gaf)
    assert table.columns == ["item", "term", "direct"]
    assert table.schema == {"item": pl.String, "term": pl.String, "direct": pl.Boolean}
    # Caspase-3's term is a part of apoptosis, so it's annotated to apoptosis and above
    assert table.filter(pl.col("item") == CASP3).rows() == [
        *[(CASP3, term, False) for term in ABOVE_APOPTOSIS],
        (CASP3, "GO:0097194", True),
    ]
    assert terms(table, BAX) == ABOVE_APOPTOSIS
    # Caspase-8's annotation to an alt_id of apoptosis is to apoptosis
    assert table.filter(pl.col("item") == CASP8).rows() == [
        *[(CASP8, term, False) for term in ABOVE_APOPTOSIS[:-1]],
        (CASP8, "GO:0006915", True),
        (CASP8, "GO:0097194", True),
    ]
    for item in (RIPK3, MLKL, MOUSE_RIPK3):
        assert terms(table, item) == ABOVE_NECROSIS
    assert table.filter(pl.col("item") == TP53).rows() == [(TP53, "GO:0005575", True)]
    # The items are in the order they first come, and the obsolete term's item is left out
    assert table["item"].unique(maintain_order=True).to_list() == [
        CASP3,
        BAX,
        CASP8,
        RIPK3,
        MLKL,
        MOUSE_RIPK3,
        TP53,
    ]
    assert table.select("item", "term").is_unique().all()


def test_propagate_dict(go):
    table = go.propagate_annotations({"a": "GO:0097300", "b": ["GO:0012501", "GO:0097300"]})
    assert table.rows() == [
        *[("a", term, term == "GO:0097300") for term in ABOVE_NECROSIS],
        *[("b", term, term in ("GO:0012501", "GO:0097300")) for term in ABOVE_NECROSIS],
    ]


def test_propagate_integer_items_and_node_ids(go):
    apoptosis = go._graph.id_from_label("GO:0006915")
    table = go.propagate_annotations({7: apoptosis, 3: [apoptosis, "GO:0008219"]})
    assert table.schema["item"] == pl.Int64
    assert table["item"].unique(maintain_order=True).to_list() == [7, 3]
    assert terms(table, 7) == ABOVE_APOPTOSIS
    # The same table, by a Polars table of the same annotations
    frame = pl.DataFrame({"item": [7, 3, 3], "term": ["GO:0006915", "GO:0006915", "GO:0008219"]})
    assert go.propagate_annotations(frame).equals(table)


def test_propagate_table_ignores_nulls_and_repeats(go):
    frame = pl.DataFrame(
        {
            "item": ["a", "a", None, "b", "a"],
            "term": ["GO:0006915", None, "GO:0097300", "GO:0012501", "GO:0006915"],
            "evidence_code": ["IDA", "IDA", "IDA", "IDA", "IMP"],
        }
    )
    table = go.propagate_annotations(frame)
    assert terms(table, "a") == ABOVE_APOPTOSIS
    assert terms(table, "b") == ABOVE_APOPTOSIS[:4]
    assert table.height == 9


def test_propagate_rel(go):
    annotations = {"a": "GO:0097194", "b": "GO:0043067"}
    # By is_a alone, the execution phase of apoptosis is a cellular process and no more
    extends = go.propagate_annotations(annotations, rel="EXTENDS")
    assert terms(extends, "a") == ["GO:0008150", "GO:0009987", "GO:0097194"]
    assert go.propagate_annotations(annotations, rel=["EXTENDS"]).equals(extends)
    # regulates doesn't carry annotations by default
    default = go.propagate_annotations(annotations)
    assert terms(default, "b") == ["GO:0008150", "GO:0043067", "GO:0065007"]
    # Every edge, occurs_in and regulates too
    every = go.propagate_annotations(annotations, rel=None)
    assert terms(every, "a") == [*ABOVE_APOPTOSIS, "GO:0097194", "CL:0000000"]
    assert terms(every, "b") == [
        "GO:0008150",
        "GO:0009987",
        "GO:0008219",
        "GO:0012501",
        "GO:0043067",
        "GO:0065007",
    ]
    # A relationship no edge has follows none
    assert terms(go.propagate_annotations(annotations, rel="is_a"), "a") == ["GO:0097194"]


def test_propagate_rel_bad_type(go):
    with pytest.raises(TypeError, match=r"rel= should be a string or a list of strings"):
        go.propagate_annotations({"a": "GO:0006915"}, rel=["EXTENDS", 3])


def test_propagate_unknown_terms(go):
    with pytest.warns(UserWarning, match=r"3 annotations, to 2 terms .*'GO:9999999'\), are left"):
        table = go.propagate_annotations(
            {"a": ["GO:9999999", "GO:0006915"], "b": ["GO:9999999", 999]}
        )
    assert table["item"].unique().to_list() == ["a"]


def test_propagate_nothing(go):
    for annotations in ({}, pl.DataFrame({"item": [], "term": []})):
        table = go.propagate_annotations(annotations)
        assert table.height == 0
        assert table.schema == {"item": pl.String, "term": pl.String, "direct": pl.Boolean}
    table = quietly(go.propagate_annotations, {"a": "GO:9999999"})
    assert table.height == 0
    assert table.schema["term"] == pl.String


def test_propagate_cycle():
    graph = ec.Graph(directed=True).add_edges(
        [("a", "b"), ("b", "c"), ("c", "a"), ("c", "c")], auto_create_nodes=True
    )
    table = graph.propagate_annotations({"x": "b"}, rel=None)
    assert table.rows() == [("x", "a", False), ("x", "b", True), ("x", "c", False)]


def test_propagate_undirected():
    graph = ec.Graph(directed=False).add_edges([("a", "b")], auto_create_nodes=True)
    with pytest.raises(ValueError, match="propagate over a directed graph"):
        graph.propagate_annotations({"x": "a"})


def test_propagate_bad_annotations(go):
    with pytest.raises(TypeError, match=r"annotations= should be a dict .* not list"):
        go.propagate_annotations([("a", "GO:0006915")])
    with pytest.raises(ValueError, match=r"no 'term' column"):
        go.propagate_annotations(pl.DataFrame({"item": ["a"], "go_id": ["GO:0006915"]}))
    with pytest.raises(ValueError, match=r"no 'item' or 'term' column"):
        go.propagate_annotations(pl.DataFrame({"gene": ["a"]}))
    with pytest.raises(TypeError, match=r"A term should be a string label or an integer"):
        go.propagate_annotations({"a": [1.5]})
    with pytest.raises(TypeError, match=r"not True"):
        go.propagate_annotations({"a": [True]})


# --- information_content() -------------------------------------------------------------------


def test_information_content_gaf(go, gaf):
    table = quietly(go.information_content, gaf)
    assert table.schema == {
        "term": pl.String,
        "count": pl.Int64,
        "frequency": pl.Float64,
        "information_content": pl.Float64,
    }
    rows = {term: (count, frequency, value) for term, count, frequency, value in table.rows()}
    assert table["term"].to_list() == go.get_node_df()["label"].to_list()
    # Six of the items are under biological_process, which every count there is out of
    for term in ABOVE_APOPTOSIS[:4]:
        assert rows[term] == (6, 1.0, 0.0)
    assert rows["GO:0006915"] == (3, 0.5, pytest.approx(math.log(2)))
    assert rows["GO:0097194"] == (2, pytest.approx(1 / 3), pytest.approx(math.log(3)))
    assert rows["GO:0097300"] == (3, 0.5, pytest.approx(math.log(2)))
    # No item is annotated to regulation, so its information content is null
    assert rows["GO:0043067"] == (0, 0.0, None)
    assert rows["GO:0065007"] == (0, 0.0, None)
    # cellular_component is counted apart, its own root
    assert rows["GO:0005575"] == (1, 1.0, 0.0)
    # A root no item is annotated under has no frequency
    assert rows["CL:0000000"] == (0, None, None)


def test_information_content_root_is_zero(go, gaf):
    table = quietly(go.information_content, gaf)
    root = table.filter(pl.col("term") == "GO:0008150")["information_content"][0]
    assert root == 0.0
    assert math.copysign(1, root) == 1


def test_information_content_without_nd(go, gaf):
    table = quietly(go.information_content, gaf.filter(pl.col("evidence_code") != "ND"))
    assert table.filter(pl.col("term") == "GO:0005575").row(0) == ("GO:0005575", 0, None, None)


def test_information_content_rel(go, gaf):
    # By is_a alone, caspase-3 isn't under apoptosis
    table = quietly(go.information_content, gaf, rel="EXTENDS")
    assert table.filter(pl.col("term") == "GO:0006915")["count"][0] == 2
    # Every edge: caspase-3 and caspase-8 are under the cell, of the Cell Ontology, which is a
    # root, and the execution phase is under it and biological_process both
    table = quietly(go.information_content, gaf, rel=None)
    rows = {term: (count, value) for term, count, _, value in table.rows()}
    assert rows["CL:0000000"] == (2, 0.0)
    assert rows["GO:0097194"] == (2, pytest.approx(math.log(3)))


def test_information_content_several_roots():
    # a is under two roots, and its frequency is over the items under either
    graph = ec.Graph(directed=True).add_edges([("a", "r1"), ("a", "r2")], auto_create_nodes=True)
    table = graph.information_content({"x": "r1", "y": "r2", "z": "a"}, rel=None)
    assert table.rows() == [
        ("a", 1, pytest.approx(1 / 3), pytest.approx(math.log(3))),
        ("r1", 2, 1.0, 0.0),
        ("r2", 2, 1.0, 0.0),
    ]


def test_information_content_nothing(go):
    table = go.information_content({})
    assert table.height == go.count_nodes()
    assert table["count"].to_list() == [0] * go.count_nodes()
    assert table["frequency"].null_count() == go.count_nodes()
    assert table["information_content"].null_count() == go.count_nodes()


def test_information_content_empty_graph():
    table = ec.Graph(directed=True).information_content({})
    assert table.height == 0
    assert table.columns == ["term", "count", "frequency", "information_content"]


def test_information_content_undirected():
    graph = ec.Graph(directed=False).add_edges([("a", "b")], auto_create_nodes=True)
    with pytest.raises(ValueError, match="propagate over a directed graph"):
        graph.information_content({"x": "a"})
