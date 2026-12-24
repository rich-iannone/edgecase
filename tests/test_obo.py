"""Tests for read_obo() and from_obo(), on two small OBO files written for them (tests/data/obo):
cell_death.obo, a few terms of the Gene Ontology with a tag of each kind, and traits.obo, made-up
terms laid out as the Human Phenotype Ontology's are. The expected values are written out by hand
from the OBO 1.4 specification."""

import bz2
import gzip
import lzma
from pathlib import Path

import edgecase as ec
import polars as pl
import pytest

OBO = Path(__file__).parent / "data" / "obo"
CELL_DEATH = OBO / "cell_death.obo"
TRAITS = OBO / "traits.obo"
CONCEPT = ["Concept", "EntityType"]


def synonym(text, scope="RELATED", type=None, xrefs=()):
    return {"text": text, "scope": scope, "type": type, "xrefs": list(xrefs)}


def xref(id, description=None):
    return {"id": id, "description": description}


def definition(text, *xrefs):
    return {"text": text, "xrefs": list(xrefs)}


@pytest.fixture(scope="module")
def cell_death():
    return ec.read_obo(CELL_DEATH)


@pytest.fixture(scope="module")
def go():
    return ec.from_obo(CELL_DEATH)


@pytest.fixture(scope="module")
def traits():
    return ec.from_obo(TRAITS)


def edges(graph: ec.Graph) -> list[tuple]:
    return graph.get_edge_df(labels=True).select("source", "target", "rel").rows()


# --- read_obo() ------------------------------------------------------------------------------


def test_read_obo_header(cell_death):
    assert cell_death["header"] == {
        "format-version": "1.4",
        "data-version": "cell_death/2026-12-01",
        "date": "01:12:2026 12:00",
        "saved-by": "edgecase",
        "ontology": "cell_death",
        "default-namespace": "biological_process",
        "subsetdef": [{"name": "goslim_generic", "description": "Generic GO slim"}],
        "synonymtypedef": [
            {"name": "systematic_synonym", "description": "Systematic synonym", "scope": "EXACT"},
            {"name": "layperson", "description": "A name for the general public", "scope": None},
        ],
        "idspace": [
            {
                "prefix": "GO",
                "uri": "http://purl.obolibrary.org/obo/GO_",
                "description": "The Gene Ontology",
            }
        ],
        "remark": [
            "A few terms of the Gene Ontology, about the death of cells, for the tests of "
            "read_obo().",
            "The definitions are the tests' own.",
        ],
        "property_value": [
            {
                "property": "http://purl.org/dc/terms/license",
                "value": "http://creativecommons.org/licenses/by/4.0/",
                "datatype": None,
            }
        ],
    }


def test_read_obo_stanzas_in_file_order(cell_death):
    assert set(cell_death) == {"header", "terms", "typedefs", "instances"}
    assert [t["id"] for t in cell_death["terms"]] == [
        "GO:0008150",
        "GO:0009987",
        "GO:0008219",
        "GO:0012501",
        "GO:0006915",
        "GO:0097194",
        "GO:0043067",
        "GO:0065007",
        "GO:0070265",
        "GO:0097300",
        "GO:0005575",
    ]
    assert [t["id"] for t in cell_death["typedefs"]] == [
        "part_of",
        "has_part",
        "regulates",
        "occurs_in",
    ]


def test_read_obo_definitions_subsets_and_dates(cell_death):
    terms = cell_death["terms"]
    assert terms[0] == {
        "id": "GO:0008150",
        "name": "biological_process",
        "namespace": "biological_process",
        "def": definition("A process that a living thing carries out.", "GOC:edgecase"),
        "subset": ["goslim_generic"],
    }
    assert terms[1] == {
        "id": "GO:0009987",
        "name": "cellular process",
        "def": definition(
            "A process carried out at the level of the cell.",
            "GOC:edgecase",
            "Wikipedia:Cell_(biology)",
        ),
        "is_a": ["GO:0008150"],
        "creation_date": "2026-12-01T12:00:00Z",
    }


def test_read_obo_escapes_comments_and_legacy_tags(cell_death):
    comment = "A cell is dead, by one view, once its membrane is broken."
    assert cell_death["terms"][2] == {
        "id": "GO:0008219",
        "name": "cell death",
        "def": definition(
            "The end of a cell's life: a \"dead\" cell can't carry out its processes."
        ),
        "comment": comment,
        "synonym": [synonym("necrosis"), synonym("death of a cell", "EXACT")],
        "xref": [xref("Wikipedia:Cell_death", "Cell death"), xref("MeSH:D016923")],
        "is_a": ["GO:0009987"],
        "qualifiers": [
            {"tag": "comment", "value": comment, "qualifiers": {"xref": ["PMID:0000001"]}}
        ],
    }


def test_read_obo_synonyms_and_qualifiers(cell_death):
    suicide = synonym("cell suicide", "NARROW", "layperson")
    assert cell_death["terms"][3] == {
        "id": "GO:0012501",
        "name": "programmed cell death",
        "def": definition("A cell death that the cell's own processes carry out.", "GOC:edgecase"),
        "synonym": [
            synonym("PCD", "EXACT"),
            synonym("regulated cell death", "BROAD", xrefs=["GOC:edgecase"]),
            synonym("programmed cell death", "EXACT", "systematic_synonym"),
            suicide,
        ],
        "is_a": ["GO:0008219"],
        "qualifiers": [
            {"tag": "synonym", "value": suicide, "qualifiers": {"comment": ["informal"]}},
            {
                "tag": "is_a",
                "value": "GO:0008219",
                "qualifiers": {"xref": ["PMID:0000002", "PMID:0000003"]},
            },
        ],
    }


def test_read_obo_alt_ids_quotes_and_property_values(cell_death):
    assert cell_death["terms"][4] == {
        "id": "GO:0006915",
        "name": "apoptotic process",
        "def": definition(
            "A cell death from within.\nIt ends in apoptotic bodies.", "Wikipedia:Apoptosis"
        ),
        "alt_id": ["GO:0006917", "GO:0008632"],
        "synonym": [
            synonym("apoptosis", "NARROW"),
            synonym('type I programmed cell death "{apoptotic}"', "NARROW"),
        ],
        "xref": [xref("Reactome:R-HSA-109581", "Apoptosis! Of a cell")],
        "is_a": ["GO:0012501"],
        "property_value": [
            {
                "property": "term_tracker_item",
                "value": "https://example.org/issues/1",
                "datatype": "xsd:anyURI",
            },
            {
                "property": "IAO:0000233",
                "value": "https://example.org/issues/2",
                "datatype": None,
            },
            {"property": "RO:0002161", "value": "NCBITaxon:4896", "datatype": None},
        ],
    }


def test_read_obo_relationships_and_intersections(cell_death):
    terms = cell_death["terms"]
    assert terms[5]["relationship"] == [
        {"type": "part_of", "target": "GO:0006915"},
        {"type": "occurs_in", "target": "CL:0000000"},
    ]
    assert terms[6] == {
        "id": "GO:0043067",
        "name": "regulation of programmed cell death",
        "intersection_of": [
            {"relationship": None, "term": "GO:0065007"},
            {"relationship": "regulates", "term": "GO:0012501"},
        ],
        "relationship": [{"type": "regulates", "target": "GO:0012501"}],
        "is_a": ["GO:0065007"],
    }


def test_read_obo_obsolete_term_and_line_continuation(cell_death):
    assert cell_death["terms"][8] == {
        "id": "GO:0070265",
        "name": "obsolete necrotic cell death",
        "comment": "This term was made obsolete because it was defined as a phenotype.",
        "is_obsolete": True,
        "replaced_by": ["GO:0097300"],
        "consider": ["GO:0008219"],
    }
    assert cell_death["terms"][10]["def"] == definition(
        "A part of a cell {or what surrounds it}.", "GOC:edgecase"
    )


def test_read_obo_typedefs_and_instances(cell_death):
    assert cell_death["typedefs"] == [
        {
            "id": "part_of",
            "name": "part of",
            "xref": [xref("BFO:0000050")],
            "is_transitive": True,
            "inverse_of": ["has_part"],
        },
        {"id": "has_part", "name": "has part", "is_transitive": True},
        {
            "id": "regulates",
            "name": "regulates",
            "transitive_over": ["part_of"],
            "holds_over_chain": [["regulates", "part_of"]],
        },
        {"id": "occurs_in", "name": "occurs in", "domain": "GO:0008150", "range": "GO:0005575"},
    ]
    assert cell_death["instances"] == [
        {"id": "edgecase:cell1", "name": "a cell", "instance_of": "GO:0005575"}
    ]


def test_read_obo_hpo_layout():
    document = ec.read_obo(TRAITS)
    assert document["header"]["synonymtypedef"][2] == {
        "name": "uk_spelling",
        "description": "UK spelling",
        "scope": "EXACT",
    }
    terms = {t["id"]: t for t in document["terms"]}
    assert terms["TR:0000004"]["synonym"] == [
        synonym("Hair color trait", "EXACT", "uk_spelling"),
        synonym("HCT", "EXACT", "abbreviation"),
        synonym("Hair shade"),
    ]
    assert terms["TR:0000004"]["is_a"] == ["TR:0000003", "TR:0000002"]
    assert terms["TR:0000005"] == {
        "id": "TR:0000005",
        "name": "Red hair",
        "synonym": [synonym("Ginger hair", "EXACT", "layperson", ["ORCID:0000-0000-0000-0001"])],
        "xref": [xref("UMLS:C0000001")],
        "is_a": ["TR:0000004"],
        "created_by": "edgecase",
        "creation_date": "2026-12-01T12:00:00Z",
        "qualifiers": [
            {
                "tag": "is_a",
                "value": "TR:0000004",
                "qualifiers": {"xref": ["PMID:0000005"], "source": ["edgecase"]},
            }
        ],
    }
    assert terms["TR:0000006"]["is_obsolete"] is False
    assert document["typedefs"] == [] and document["instances"] == []


@pytest.mark.parametrize(
    "line, value",
    [
        (r"comment: a\Wb\tc\\d\!e", "a b\tc\\d!e"),
        (r"comment: a \"quoted\" word", 'a "quoted" word'),
        ("comment: before ! after", "before"),
        ('comment: "a quoted ! is kept" ! but not this', '"a quoted ! is kept"'),
        ("comment: see {this} here", "see {this} here"),
        ("comment: odd {braces}", "odd {braces}"),
        ("comment: odd{a=b}", "odd{a=b}"),
        (r"comment: an escaped \{a=b\}", "an escaped {a=b}"),
        ("comment:no space", "no space"),
        ("comment: http://example.org/a:b", "http://example.org/a:b"),
    ],
)
def test_read_obo_values(line, value):
    term = ec.read_obo(f"[Term]\nid: A\n{line}\n")["terms"][0]
    assert term["comment"] == value
    assert "qualifiers" not in term


@pytest.mark.parametrize(
    "line, qualifiers",
    [
        ("is_a: B {source=edgecase}", {"source": ["edgecase"]}),
        ('is_a: B {a="1", b = "2" , a=3}', {"a": ["1", "3"], "b": ["2"]}),
        ('is_a: B {a="x, y"} ! B', {"a": ["x, y"]}),
        (r'is_a: B {a="say \"hi\""}', {"a": ['say "hi"']}),
    ],
)
def test_read_obo_qualifiers(line, qualifiers):
    term = ec.read_obo(f"[Term]\nid: A\n{line}\n")["terms"][0]
    assert term["is_a"] == ["B"]
    assert term["qualifiers"] == [{"tag": "is_a", "value": "B", "qualifiers": qualifiers}]


def test_read_obo_legacy_synonym_scopes():
    text = "\n".join(
        [
            "[Term]",
            "id: A",
            'exact_synonym: "e" []',
            'broad_synonym: "b" []',
            'narrow_synonym: "n" []',
            'related_synonym: "r" [X:1]',
            "xref_analog: X:2",
            'xref_unk: X:3 "three"',
        ]
    )
    term = ec.read_obo(text)["terms"][0]
    assert term["synonym"] == [
        synonym("e", "EXACT"),
        synonym("b", "BROAD"),
        synonym("n", "NARROW"),
        synonym("r", xrefs=["X:1"]),
    ]
    assert term["xref"] == [xref("X:2"), xref("X:3", "three")]


def test_read_obo_definition_xrefs_with_descriptions():
    text = '[Term]\nid: A\ndef: "d" [X:1 "one, of two", X:2]\n'
    assert ec.read_obo(text)["terms"][0]["def"] == definition("d", "X:1", "X:2")


def test_read_obo_sources(tmp_path):
    expected = ec.read_obo(CELL_DEATH)
    data = CELL_DEATH.read_bytes()
    assert ec.read_obo(str(CELL_DEATH)) == expected
    assert ec.read_obo(data) == expected
    assert ec.read_obo(data.decode()) == expected
    assert ec.read_obo("\ufeff" + data.decode()) == expected
    assert ec.read_obo(b"\xef\xbb\xbf" + data) == expected
    # A Windows checkout has CRLF endings already
    lf = data.replace(b"\r\n", b"\n")
    assert ec.read_obo(lf) == expected
    assert ec.read_obo(lf.replace(b"\n", b"\r\n")) == expected
    assert ec.read_obo(CELL_DEATH.as_uri()) == expected
    for suffix, compress in [
        (".gz", gzip.compress),
        (".bz2", bz2.compress),
        (".xz", lzma.compress),
    ]:
        path = tmp_path / f"cell_death.obo{suffix}"
        path.write_bytes(compress(data))
        assert ec.read_obo(path) == expected
        assert ec.read_obo(compress(data)) == expected


def test_read_obo_empty():
    assert ec.read_obo("\n") == {"header": {}, "terms": [], "typedefs": [], "instances": []}


def test_read_obo_leaves_out_other_stanzas():
    text = "format-version: 1.4\n\n[Annotation]\nid: X\nodd line\n\n[Term]\nid: A\n"
    with pytest.warns(UserWarning, match=r"Line 3: a \[Annotation\] stanza isn't one of OBO's"):
        document = ec.read_obo(text)
    assert document["terms"] == [{"id": "A"}]


@pytest.mark.parametrize(
    "text, message",
    [
        ("[Term]\nid: A\nnot a tag line\n", "Line 3: 'not a tag line' isn't a `tag: value` line"),
        ("[Term]\nid: A\n: no tag\n", "Line 3: ': no tag' isn't a `tag: value` line"),
        ("[Term]\nname: a\n\n[Term]\nid: B\n", "Line 1: the \\[Term\\] stanza that starts here"),
        ("[Typedef]\nname: a\n", "Line 1: the \\[Typedef\\] stanza that starts here has no id"),
        ("[Term]\nid: A\nname: a\nname: b\n", "Line 4: the \\[Term\\] A has a second name"),
        ("format-version: 1.4\nformat-version: 1.2\n", "Line 2: the header has a second"),
        ("[Term]\nid: A\nis_obsolete: yes\n", "Line 3: is_obsolete is true or false, not 'yes'"),
        ("[Term]\nid: A\ndef: no quotes []\n", "Line 3: can't read the def value"),
        ('[Term]\nid: A\nsynonym: "s" EXACT one two []\n', "can't read the synonym value"),
        ("[Term]\nid: A\nrelationship: part_of\n", "Line 3: can't read the relationship"),
        ("[Term]\nid: A\nintersection_of: a b c\n", "can't read the intersection_of value"),
        ('[Term]\nid: A\ndef: "open\n', "Line 3: can't read the def value"),
    ],
)
def test_read_obo_errors(text, message):
    with pytest.raises(ValueError, match=message):
        ec.read_obo(text)


def test_read_obo_source_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        ec.read_obo(tmp_path / "missing.obo")
    with pytest.raises(TypeError, match="source must be a path, a URL or the text"):
        ec.read_obo(5)


# --- from_obo() ------------------------------------------------------------------------------


def test_from_obo_nodes(go):
    assert go.is_directed()
    assert go.get_graph_name() == "cell_death"
    assert go.get_node_df()["label"].to_list() == [
        "GO:0008150",
        "GO:0009987",
        "GO:0008219",
        "GO:0012501",
        "GO:0006915",
        "GO:0097194",
        "GO:0043067",
        "GO:0065007",
        "GO:0097300",
        "GO:0005575",
        "CL:0000000",
    ]


def test_from_obo_edges(go):
    assert edges(go) == [
        ("GO:0009987", "GO:0008150", "EXTENDS"),
        ("GO:0008219", "GO:0009987", "EXTENDS"),
        ("GO:0012501", "GO:0008219", "EXTENDS"),
        ("GO:0006915", "GO:0012501", "EXTENDS"),
        ("GO:0097194", "GO:0009987", "EXTENDS"),
        ("GO:0097194", "GO:0006915", "part_of"),
        ("GO:0097194", "CL:0000000", "occurs_in"),
        ("GO:0043067", "GO:0065007", "EXTENDS"),
        ("GO:0043067", "GO:0012501", "regulates"),
        ("GO:0065007", "GO:0008150", "EXTENDS"),
        ("GO:0097300", "GO:0012501", "EXTENDS"),
    ]
    qualified = go.get_edge_df(labels=True).filter(pl.col("qualifiers").is_not_null())
    assert qualified.select("source", "target", "qualifiers").rows() == [
        ("GO:0012501", "GO:0008219", {"xref": ["PMID:0000002", "PMID:0000003"]})
    ]


def test_from_obo_node_attributes(go):
    comment = "A cell is dead, by one view, once its membrane is broken."
    assert go.get_node("GO:0008219").attributes == {
        "type": CONCEPT,
        "name": "cell death",
        "def": definition(
            "The end of a cell's life: a \"dead\" cell can't carry out its processes."
        ),
        "comment": comment,
        "synonym": [synonym("necrosis"), synonym("death of a cell", "EXACT")],
        "xref": [xref("Wikipedia:Cell_death", "Cell death"), xref("MeSH:D016923")],
        "namespace": "biological_process",
        "qualifiers": [
            {"tag": "comment", "value": comment, "qualifiers": {"xref": ["PMID:0000001"]}}
        ],
    }
    # The is_a qualifiers are the edge's, the others the node's
    assert go.get_node("GO:0012501").attributes["qualifiers"] == [
        {
            "tag": "synonym",
            "value": synonym("cell suicide", "NARROW", "layperson"),
            "qualifiers": {"comment": ["informal"]},
        }
    ]
    assert go.get_node("GO:0006915").attributes["alt_id"] == ["GO:0006917", "GO:0008632"]
    assert go.get_node("GO:0043067").attributes["intersection_of"] == [
        {"relationship": None, "term": "GO:0065007"},
        {"relationship": "regulates", "term": "GO:0012501"},
    ]
    assert "relationship" not in go.get_node("GO:0097194").attributes
    assert "is_a" not in go.get_node("GO:0097194").attributes


def test_from_obo_namespaces(go):
    namespaces = dict(go.get_node_df().select("label", "namespace").rows())
    assert namespaces["GO:0009987"] == "biological_process"  # the header's default
    assert namespaces["GO:0005575"] == "cellular_component"
    assert namespaces["CL:0000000"] is None


def test_from_obo_a_term_of_another_ontology(go):
    assert go.get_node("CL:0000000").attributes == {"type": CONCEPT}


def test_from_obo_leaves_out_obsolete_terms(traits):
    assert "GO:0070265" not in ec.from_obo(CELL_DEATH).get_node_df()["label"].to_list()
    # The obsolete term that a term extends is a node of only its type
    assert traits.get_node("TR:0000007").attributes == {"type": CONCEPT}
    assert traits.get_node("TR:0000006").attributes == {
        "type": CONCEPT,
        "name": "Hair tint",
        "is_obsolete": False,
    }


def test_from_obo_keeps_obsolete_terms():
    go = ec.from_obo(CELL_DEATH, obsolete=True)
    assert go.count_nodes() == 12
    assert go.get_node("GO:0070265").attributes == {
        "type": CONCEPT,
        "name": "obsolete necrotic cell death",
        "comment": "This term was made obsolete because it was defined as a phenotype.",
        "is_obsolete": True,
        "replaced_by": ["GO:0097300"],
        "consider": ["GO:0008219"],
        "namespace": "biological_process",
    }
    traits = ec.from_obo(TRAITS, obsolete=True)
    assert traits.get_node("TR:0000007").attributes == {
        "type": CONCEPT,
        "name": "obsolete Hair tint",
        "is_obsolete": True,
        "replaced_by": ["TR:0000004"],
    }


def test_from_obo_hpo_layout(traits):
    assert traits.get_graph_name() == "traits"
    assert edges(traits) == [
        ("TR:0000002", "TR:0000001", "EXTENDS"),
        ("TR:0000003", "TR:0000002", "EXTENDS"),
        ("TR:0000004", "TR:0000003", "EXTENDS"),
        ("TR:0000004", "TR:0000002", "EXTENDS"),
        ("TR:0000005", "TR:0000004", "EXTENDS"),
        ("TR:0000006", "TR:0000007", "EXTENDS"),
    ]
    assert traits.get_edge_df(labels=True)["qualifiers"].to_list() == [
        None,
        None,
        {"xref": ["PMID:0000004"], "source": None},
        None,
        {"xref": ["PMID:0000005"], "source": ["edgecase"]},
        None,
    ]
    # No default-namespace, so no namespace
    assert "namespace" not in traits.get_node("TR:0000005").attributes


def test_from_obo_sources_and_name():
    expected = ec.from_obo(CELL_DEATH)
    for source in [str(CELL_DEATH), CELL_DEATH.read_bytes(), ec.read_obo(CELL_DEATH)]:
        graph = ec.from_obo(source)
        # The node qualifiers' values are strings and synonyms, an Object column
        assert graph.get_node_df().to_dicts() == expected.get_node_df().to_dicts()
        assert graph.get_edge_df().equals(expected.get_edge_df())
    assert ec.from_obo(CELL_DEATH, graph_name="go").get_graph_name() == "go"
    assert ec.from_obo("[Term]\nid: A\n").get_graph_name() is None


def test_from_obo_duplicate_term():
    with pytest.raises(ValueError, match="Two \\[Term\\] stanzas have the ID 'A'"):
        ec.from_obo("[Term]\nid: A\n\n[Term]\nid: A\n")
    # An obsolete one left out isn't a duplicate
    graph = ec.from_obo("[Term]\nid: A\nis_obsolete: true\n\n[Term]\nid: A\nname: a\n")
    assert graph.get_node("A").attributes["name"] == "a"


def test_from_obo_parallel_edges():
    graph = ec.from_obo("[Term]\nid: A\nis_a: B\nrelationship: part_of B\nrelationship: has B\n")
    assert edges(graph) == [("A", "B", "EXTENDS"), ("A", "B", "part_of"), ("A", "B", "has")]


# --- the ontology methods on a graph of OBO terms ----------------------------------------------


def test_obo_supertypes_and_subtypes(go, traits):
    assert go.supertypes("GO:0006915") == ["GO:0012501", "GO:0008219", "GO:0009987", "GO:0008150"]
    assert go.supertypes("GO:0097194") == ["GO:0009987", "GO:0008150"]
    assert go.subtypes("GO:0012501") == ["GO:0006915", "GO:0097300"]
    assert go.subtypes("GO:0012501", direct=True) == ["GO:0006915", "GO:0097300"]
    assert traits.supertypes("TR:0000005") == [
        "TR:0000004",
        "TR:0000003",
        "TR:0000002",
        "TR:0000001",
    ]
    assert traits.supertypes("TR:0000004", direct=True) == ["TR:0000003", "TR:0000002"]


def test_obo_concept_hierarchy(traits):
    rows = traits.concept_hierarchy().select("concept", "depth", "parents").rows()
    assert sorted(rows) == [
        ("TR:0000001", 0, []),
        ("TR:0000002", 1, ["TR:0000001"]),
        ("TR:0000003", 2, ["TR:0000002"]),
        ("TR:0000004", 3, ["TR:0000003", "TR:0000002"]),
        ("TR:0000005", 4, ["TR:0000004"]),
        ("TR:0000006", 1, ["TR:0000007"]),
        ("TR:0000007", 0, []),
    ]


def test_obo_match(go):
    found = go.match(
        "MATCH (term)-[:regulates]->(target) RETURN term.name AS term, target.name AS target"
    )
    assert found.rows() == [("regulation of programmed cell death", "programmed cell death")]
    parts = go.match("MATCH (a:Concept)-[:part_of]->(b) RETURN a.name AS a, b.name AS b")
    assert parts.rows() == [("execution phase of apoptosis", "apoptotic process")]


def test_obo_audit(go, traits):
    kinds = ["redundant_extends", "island"]
    islands = go.audit_ontology(kinds=kinds)
    assert islands["kind"].to_list() == ["island", "island"]
    assert sorted(islands["concepts"].to_list(), key=len) == [
        ["GO:0005575"],
        [
            "GO:0008150",
            "GO:0009987",
            "GO:0008219",
            "GO:0012501",
            "GO:0006915",
            "GO:0097194",
            "GO:0043067",
            "GO:0065007",
            "GO:0097300",
            "CL:0000000",
        ],
    ]
    assert traits.audit_ontology(kinds=kinds).select("kind", "concepts").rows() == [
        ("redundant_extends", ["TR:0000004", "TR:0000002", "TR:0000003"]),
        ("island", ["TR:0000001", "TR:0000002", "TR:0000003", "TR:0000004", "TR:0000005"]),
        ("island", ["TR:0000006", "TR:0000007"]),
    ]
