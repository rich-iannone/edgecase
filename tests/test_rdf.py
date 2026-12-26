"""Tests for RDF: read_rdf(), from_rdf() and to_rdf()."""

import datetime as dt
import gzip
import math
import sys
import warnings
from decimal import Decimal
from pathlib import Path

import pytest

import edgecase as ec
from edgecase.rdf import _format, _resolve

DATA = Path(__file__).parent / "data" / "rdf"
CAROL = DATA / "carol.ttl"

C = "http://example.org/carol/"
FOAF = "http://xmlns.com/foaf/0.1/"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
XSD = "http://www.w3.org/2001/XMLSchema#"


def rows(source, **kwargs) -> list[tuple]:
    return ec.read_rdf(source, **kwargs)["triples"].rows()


def edges(graph) -> list[tuple]:
    return sorted(graph.get_edge_df(labels=True).drop("id").rows())


def nodes(graph) -> dict:
    return {label: graph.get_node(label).attributes for label in graph.get_node_df()["label"]}


def quiet(func, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return func(*args, **kwargs)


# =============================================================================
# read_rdf(): Turtle
# =============================================================================


class TestTurtle:
    def test_prefixes_and_triples(self):
        rdf = ec.read_rdf(
            '@prefix ex: <http://example.org/> .\nex:a ex:knows ex:b ; ex:name "A", "Ay" .\n'
        )
        assert rdf["prefixes"] == {"ex": "http://example.org/"}
        assert rdf["base"] is None
        assert rdf["triples"].columns == ["subject", "predicate", "object", "datatype", "language"]
        ex = "http://example.org/"
        assert rdf["triples"].rows() == [
            (ex + "a", ex + "knows", ex + "b", None, None),
            (ex + "a", ex + "name", "A", XSD + "string", None),
            (ex + "a", ex + "name", "Ay", XSD + "string", None),
        ]

    def test_a_is_rdf_type(self):
        assert rows("<http://e/a> a <http://e/T> .\n") == [
            ("http://e/a", RDF + "type", "http://e/T", None, None)
        ]

    def test_sparql_directives_and_case(self):
        text = "prefix ex: <http://e/>\nBase <http://b/>\nex:a ex:p <c> .\n"
        rdf = ec.read_rdf(text)
        assert rdf["prefixes"] == {"ex": "http://e/"}
        assert rdf["base"] == "http://b/"
        assert rdf["triples"].rows() == [("http://e/a", "http://e/p", "http://b/c", None, None)]

    def test_sparql_prefix_takes_no_dot(self):
        with pytest.raises(ValueError, match="Line 1"):
            ec.read_rdf("PREFIX ex: <http://e/> .\nex:a ex:p ex:b .\n")

    def test_relative_iris_resolve_against_base(self):
        text = "@base <http://e/a/b> .\n<c> <#p> <../d> .\n@base <x/> .\n<y> <p> <> .\n"
        assert rows(text) == [
            ("http://e/a/c", "http://e/a/b#p", "http://e/d", None, None),
            ("http://e/a/x/y", "http://e/a/x/p", "http://e/a/x/", None, None),
        ]

    def test_relative_iris_of_text_are_kept(self):
        assert rows("<a> <b> <c> .\n") == [("a", "b", "c", None, None)]

    def test_base_argument(self):
        assert rows("<a> <b> <c> .\n", base="http://e/") == [
            ("http://e/a", "http://e/b", "http://e/c", None, None)
        ]

    def test_a_file_is_its_own_base(self, tmp_path):
        path = tmp_path / "x.ttl"
        path.write_text("<a> <b> <#c> .\n")
        uri = path.resolve().as_uri()
        assert rows(path)[0][0] == uri[: uri.rfind("/") + 1] + "a"
        assert rows(path)[0][2] == uri + "#c"

    def test_literals(self):
        text = (
            "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
            "<http://e/s> <http://e/p> 1, -2.5, 1e3, .5E-1, true, false, 'single', "
            '"x"@en-GB, "7"^^xsd:int, "y"^^<http://e/dt>, """long\n"quote\\"""" .\n'
        )
        found = [(o, d, lang) for _, _, o, d, lang in rows(text)]
        assert found == [
            ("1", XSD + "integer", None),
            ("-2.5", XSD + "decimal", None),
            ("1e3", XSD + "double", None),
            (".5E-1", XSD + "double", None),
            ("true", XSD + "boolean", None),
            ("false", XSD + "boolean", None),
            ("single", XSD + "string", None),
            ("x", RDF + "langString", "en-GB"),
            ("7", XSD + "int", None),
            ("y", "http://e/dt", None),
            ('long\n"quote"', XSD + "string", None),
        ]

    def test_string_escapes(self):
        text = '<http://e/s> <http://e/p> "a\\tb\\n\\u00e9\\U0001F600\\\\\\"" .\n'
        assert rows(text)[0][2] == 'a\tb\né\U0001f600\\"'

    def test_bad_escape(self):
        with pytest.raises(ValueError, match="Line 2:.*isn't an escape"):
            ec.read_rdf('\n<http://e/s> <http://e/p> "a\\qb" .\n')

    def test_iri_escapes(self):
        assert rows("<http://e/\\u00e9> <http://e/p> <http://e/o> .\n")[0][0] == "http://e/é"
        with pytest.raises(ValueError, match="a character an IRI can't have"):
            ec.read_rdf("<http://e/\\u0020> <http://e/p> <http://e/o> .\n")

    def test_local_names(self):
        text = "@prefix e: <http://e/> .\ne:a\\,b e:p%20q e:1.x , e: , e:a:b .\n"
        assert rows(text) == [
            ("http://e/a,b", "http://e/p%20q", "http://e/1.x", None, None),
            ("http://e/a,b", "http://e/p%20q", "http://e/", None, None),
            ("http://e/a,b", "http://e/p%20q", "http://e/a:b", None, None),
        ]

    def test_trailing_dot_ends_the_statement(self):
        assert rows("@prefix e: <http://e/> .\ne:a e:b e:c.\n")[0][2] == "http://e/c"

    def test_blank_nodes_keep_their_labels(self):
        text = "@prefix e: <http://e/> .\n_:b0 e:p [ e:q _:x ] .\n[] e:p [] .\n[ e:q 1 ] .\n"
        assert [(s, o) for s, _, o, _, _ in rows(text)] == [
            ("_:b1", "_:x"),
            ("_:b0", "_:b1"),
            ("_:b2", "_:b3"),
            ("_:b4", "1"),
        ]

    def test_blank_node_property_list_then_predicates(self):
        text = "@prefix e: <http://e/> .\n[ e:p 1 ] e:q 2 .\n"
        assert [(s, p, o) for s, p, o, _, _ in rows(text)] == [
            ("_:b0", "http://e/p", "1"),
            ("_:b0", "http://e/q", "2"),
        ]

    def test_collections(self):
        text = "@prefix e: <http://e/> .\ne:s e:p ( 1 e:o ) , () .\n"
        assert rows(text) == [
            ("_:b0", RDF + "first", "1", XSD + "integer", None),
            ("_:b0", RDF + "rest", "_:b1", None, None),
            ("_:b1", RDF + "first", "http://e/o", None, None),
            ("_:b1", RDF + "rest", RDF + "nil", None, None),
            ("http://e/s", "http://e/p", "_:b0", None, None),
            ("http://e/s", "http://e/p", RDF + "nil", None, None),
        ]

    def test_semicolons_may_repeat_and_trail(self):
        text = "@prefix e: <http://e/> .\ne:a e:p 1 ;; e:q 2 ; .\n"
        assert [p for _, p, _, _, _ in rows(text)] == ["http://e/p", "http://e/q"]

    def test_comments(self):
        text = '# a comment\n<http://e/a#x> <http://e/p> "# not one" . # one\n'
        assert rows(text) == [("http://e/a#x", "http://e/p", "# not one", XSD + "string", None)]

    def test_a_repeated_triple_is_read_once(self):
        text = "<http://e/a> <http://e/p> 1, 1 .\n<http://e/a> <http://e/p> 1 .\n"
        assert len(rows(text)) == 1

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("ex:a ex:b ex:c .\n", "Line 1: the prefix 'ex:' isn't declared"),
            ("<http://e/a> <http://e/b> <http://e/c>\n", "expected '.'"),
            ('"lit" <http://e/b> <http://e/c> .\n', "expected a subject"),
            ("<http://e/a> 1 <http://e/c> .\n", "expected a predicate"),
            ("<http://e/a> <http://e/b> .\n", "expected an object"),
            ("<http://e/a> <http://e/b> ( 1 .\n", "expected an object"),
            ('\n\n<http://e/a> <http://e/b> "open .\n', "Line 3: can't read"),
            ("@prefix e <http://e/> .\n", "expected a prefix"),
            ("@base e:x .\n", "expected the base IRI"),
            ("<http://e/a> <http://e/b> 1 . ]\n", "expected a subject"),
            ("<http://e/a> <http://e/b> ( 1\n", "expected '\\)' to end the collection"),
            ('<http://e/a> <http://e/b> "\\uD800" .\n', "U\\+D800 isn't a character"),
            ("<http://e/\\U00110000> <http://e/b> 1 .\n", "isn't a character"),
        ],
    )
    def test_errors(self, text, message):
        with pytest.raises(ValueError, match=message):
            ec.read_rdf(text, format="turtle")

    def test_carol(self):
        rdf = ec.read_rdf(CAROL)
        assert rdf["base"] == C
        assert rdf["prefixes"] == {
            "": C,
            "foaf": FOAF,
            "rdfs": RDFS,
            "xsd": XSD,
            "ex": "http://example.org/",
        }
        triples = rdf["triples"]
        assert triples.height == 42
        assert (C + "Spirit", RDFS + "label", "Geist", RDF + "langString", "de") in triples.rows()

    def test_bytes_and_gzip(self, tmp_path):
        data = CAROL.read_bytes()
        expected = rows(CAROL, base=C)
        assert rows(data) == expected
        path = tmp_path / "carol.ttl.gz"
        path.write_bytes(gzip.compress(data))
        assert rows(path) == expected

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            ec.read_rdf(tmp_path / "none.ttl")


class TestResolve:
    # RFC 3986, section 5.4
    BASE = "http://a/b/c/d;p?q"

    @pytest.mark.parametrize(
        ("reference", "expected"),
        [
            ("g:h", "g:h"),
            ("g", "http://a/b/c/g"),
            ("./g", "http://a/b/c/g"),
            ("g/", "http://a/b/c/g/"),
            ("/g", "http://a/g"),
            ("//g", "http://g"),
            ("?y", "http://a/b/c/d;p?y"),
            ("g?y", "http://a/b/c/g?y"),
            ("#s", "http://a/b/c/d;p?q#s"),
            ("g#s", "http://a/b/c/g#s"),
            ("g?y#s", "http://a/b/c/g?y#s"),
            (";x", "http://a/b/c/;x"),
            ("g;x", "http://a/b/c/g;x"),
            ("g;x?y#s", "http://a/b/c/g;x?y#s"),
            ("", "http://a/b/c/d;p?q"),
            (".", "http://a/b/c/"),
            ("./", "http://a/b/c/"),
            ("..", "http://a/b/"),
            ("../", "http://a/b/"),
            ("../g", "http://a/b/g"),
            ("../..", "http://a/"),
            ("../../", "http://a/"),
            ("../../g", "http://a/g"),
            ("../../../g", "http://a/g"),
            ("../../../../g", "http://a/g"),
            ("/./g", "http://a/g"),
            ("/../g", "http://a/g"),
            ("g.", "http://a/b/c/g."),
            (".g", "http://a/b/c/.g"),
            ("g..", "http://a/b/c/g.."),
            ("..g", "http://a/b/c/..g"),
            ("./../g", "http://a/b/g"),
            ("./g/.", "http://a/b/c/g/"),
            ("g/./h", "http://a/b/c/g/h"),
            ("g/../h", "http://a/b/c/h"),
            ("g;x=1/./y", "http://a/b/c/g;x=1/y"),
            ("g;x=1/../y", "http://a/b/c/y"),
            ("g?y/./x", "http://a/b/c/g?y/./x"),
            ("g?y/../x", "http://a/b/c/g?y/../x"),
            ("g#s/./x", "http://a/b/c/g#s/./x"),
            ("g#s/../x", "http://a/b/c/g#s/../x"),
            ("http:g", "http:g"),
        ],
    )
    def test_rfc_examples(self, reference, expected):
        assert _resolve(reference, self.BASE) == expected

    def test_a_base_of_no_path(self):
        assert _resolve("g", "http://a") == "http://a/g"

    def test_a_urn_base_is_merged_at_its_last_slash(self):
        # Which is why to_rdf()'s base namespace is the empty prefix, and not @base
        assert _resolve("Scrooge", "urn:edgecase:") == "urn:Scrooge"


# =============================================================================
# read_rdf(): N-Triples and formats
# =============================================================================


class TestNTriples:
    def test_triples(self):
        text = (
            "# a comment\n"
            "\n"
            '<http://e/a> <http://e/p> "x"@en .  # trailing\n'
            '_:n <http://e/p> "1"^^<http://www.w3.org/2001/XMLSchema#integer> .\n'
            "<http://e/a> <http://e/q> _:n .\r\n"
            '<http://e/a> <http://e/r> "tab\\there" .'
        )
        assert rows(text, format="ntriples") == [
            ("http://e/a", "http://e/p", "x", RDF + "langString", "en"),
            ("_:n", "http://e/p", "1", XSD + "integer", None),
            ("http://e/a", "http://e/q", "_:n", None, None),
            ("http://e/a", "http://e/r", "tab\there", XSD + "string", None),
        ]

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("<a> <http://e/p> <http://e/o> .\n", "no relative IRIs"),
            ('<http://e/a> <http://e/p> "x"^^<int> .\n', "no relative IRIs"),
            ("@prefix e: <http://e/> .\n", "Line 1: not a triple"),
            ("<http://e/a> <http://e/p> <http://e/o>\n", "not a triple"),
            ("<http://e/a> a <http://e/o> .\n", "not a triple"),
            ('\n<http://e/a> <http://e/p> "\\z" .\n', "Line 2:.*isn't an escape"),
        ],
    )
    def test_errors(self, text, message):
        with pytest.raises(ValueError, match=message):
            ec.read_rdf(text, format="ntriples")

    def test_by_extension(self, tmp_path):
        path = tmp_path / "x.nt"
        path.write_text("<a> <b> <c> .\n")
        # Read as N-Triples, which has no relative IRIs
        with pytest.raises(ValueError, match="no relative IRIs"):
            ec.read_rdf(path)

    def test_turtle_reads_ntriples(self):
        text = '<http://e/a> <http://e/p> "x" .\n'
        assert rows(text) == rows(text, format="ntriples")


class TestFormats:
    @pytest.mark.parametrize(
        ("name", "format"),
        [
            ("x.rdf", "xml"),
            ("x.owl", "xml"),
            ("x.jsonld", "json-ld"),
            ("x.trig", "trig"),
            ("x.nq", "nquads"),
            ("x.n3", "n3"),
            ("x.NT.gz", "ntriples"),
            ("http://e/x.ttl?v=2", "turtle"),
            ("x.txt", "turtle"),
        ],
    )
    def test_format_of_a_name(self, name, format):
        assert _format(None, name) == format

    def test_unknown_format(self):
        with pytest.raises(ValueError, match="format= should be one of 'turtle'"):
            ec.read_rdf("<a> <b> <c> .\n", format="rdfa")

    @pytest.mark.parametrize(
        "text",
        [
            '<?xml version="1.0"?>\n<rdf:RDF/>\n',
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"/>\n',
            '{"@id": "http://e/a"}\n',
            '[\n{"@id": "http://e/a"}]',
        ],
    )
    def test_rdflib_formats_need_rdflib(self, text, monkeypatch):
        monkeypatch.setitem(sys.modules, "rdflib", None)
        with pytest.raises(ImportError, match=r"pip install 'edgecase\[rdf\]'"):
            ec.read_rdf(text)
        with pytest.raises(ImportError, match="needs rdflib"):
            quiet(ec.to_rdf, ec.Graph().add_edge("a", "b", auto_create_nodes=True), format="xml")


# =============================================================================
# from_rdf()
# =============================================================================


class TestFromRdf:
    @pytest.fixture(scope="class")
    def carol(self):
        return ec.from_rdf(CAROL)

    def test_edges(self, carol):
        assert carol.is_directed()
        assert ("Ghost", "Spirit", "EXTENDS") in edges(carol)
        assert ("Scrooge", "Cratchit", "employs") in edges(carol)
        assert ("_:fezziwig", "Scrooge", "ex:employed") in edges(carol)
        assert ("Cratchit", "_:b3", "children") in edges(carol)
        assert ("_:b2", "rdf:nil", "rdf:rest") in edges(carol)

    def test_types(self, carol):
        found = nodes(carol)
        assert found["Scrooge"]["type"] == "foaf:Person"
        assert found["Marley"]["type"] == ["foaf:Person", "Ghost"]
        assert carol.supertypes("Ghost") == ["Spirit"]

    def test_literals(self, carol):
        found = nodes(carol)
        assert found["Cratchit"]["wage"] == 15
        assert found["Cratchit"]["rooms"] == 4.0
        assert found["Cratchit"]["weight"] == 150.0
        assert found["Cratchit"]["seen"] == dt.datetime(1843, 12, 25, 9, 15, tzinfo=dt.timezone.utc)
        assert found["Marley"]["died"] == dt.date(1836, 12, 24)
        assert found["Scrooge"]["miser"] is True
        assert found["Tim"]["crutch"] is True
        assert found["Scrooge"]["says"] == 'Bah!\n"Humbug!"'
        assert found["Scrooge"]["foaf:nick"] == ["Scrooge", "Ebenezer"]
        assert found["Spirit"]["rdfs:label"] == ["spirit", "Geist"]
        assert found["Tim"]["foaf:nick"] == "Tiny Tim"
        assert found["_:b0"]["rdf:first"] == "cash-boxes"

    @pytest.mark.parametrize(
        ("literal", "value"),
        [
            ('"42"^^xsd:long', 42),
            ('"-0"^^xsd:nonPositiveInteger', 0),
            ('" 7 "^^xsd:int', 7),
            ('"x"^^xsd:integer', "x"),
            ('"1.5"^^xsd:float', 1.5),
            ('"INF"^^xsd:double', math.inf),
            ('"-INF"^^xsd:double', -math.inf),
            ('"1"^^xsd:boolean', True),
            ('"0"^^xsd:boolean', False),
            ('"yes"^^xsd:boolean', "yes"),
            ('"2020-02-30"^^xsd:date', "2020-02-30"),
            (
                '"2020-01-02T03:04:05+01:00"^^xsd:dateTime',
                dt.datetime(2020, 1, 2, 3, 4, 5, tzinfo=dt.timezone(dt.timedelta(hours=1))),
            ),
            ('"2020-01-02T03:04:05"^^xsd:dateTime', dt.datetime(2020, 1, 2, 3, 4, 5)),
            ('"12:00:00"^^xsd:time', "12:00:00"),
            ('"{\\"a\\": [1, 2]}"^^rdf:JSON', {"a": [1, 2]}),
            ('"{oops"^^rdf:JSON', "{oops"),
            ('"P1D"^^xsd:duration', "P1D"),
            ('"http://e/x"^^xsd:anyURI', "http://e/x"),
        ],
    )
    def test_literal_values(self, literal, value):
        text = (
            "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
            "@prefix rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#> .\n"
            f"<http://e/s> <http://e/p> {literal} .\n"
        )
        found = ec.from_rdf(text).get_node("http://e/s").attributes["http://e/p"]
        assert found == value and type(found) is type(value)

    def test_nan(self):
        text = '<http://e/s> <http://e/p> "NaN"^^<http://www.w3.org/2001/XMLSchema#double> .\n'
        assert math.isnan(ec.from_rdf(text).get_node("http://e/s").attributes["http://e/p"])

    def test_names(self):
        text = (
            "@prefix e: <http://e/> .\n"
            "@prefix long: <http://e/long/> .\n"
            "@prefix : <http://e/empty/> .\n"
            "e:a e:p long:b, :c, <http://other/d>, e:x%20y, e:q%2Fr, :http:x, :_:y, e: ."
        )
        targets = [t for _, t, _ in edges(ec.from_rdf(text))]
        assert targets == [
            ":_:y",
            ":http:x",
            "c",
            "e:",
            "e:q%2Fr",
            "e:x y",
            "http://other/d",
            "long:b",
        ]

    def test_default_prefixes_and_their_override(self):
        text = (
            "<http://e/a> <http://www.w3.org/2002/07/owl#sameAs> <urn:edgecase:b> .\n"
            "<http://e/a> <http://www.w3.org/2000/01/rdf-schema#seeAlso> <http://e/c> .\n"
        )
        assert edges(ec.from_rdf(text)) == [
            ("http://e/a", "b", "owl:sameAs"),
            ("http://e/a", "http://e/c", "rdfs:seeAlso"),
        ]
        found = ec.from_rdf(text, prefixes={"": "http://e/", "see": RDFS + "see"})
        assert edges(found) == [("a", "c", "see:Also"), ("a", "urn:edgecase:b", "owl:sameAs")]

    def test_prefixes_name_ntriples(self):
        text = "<http://e/a> <http://e/p> <http://e/b> .\n"
        found = ec.from_rdf(text, format="ntriples", prefixes={"e": "http://e/"})
        assert edges(found) == [("e:a", "e:b", "e:p")]

    def test_reserved_names(self):
        text = (
            '<urn:edgecase:a> <urn:edgecase:type> "t" ; <urn:edgecase:label> "l" ;\n'
            "    <urn:edgecase:EXTENDS> <urn:edgecase:b> .\n"
        )
        g = ec.from_rdf(text)
        assert g.get_node("a").attributes == {":type": "t", ":label": "l"}
        assert edges(g) == [("a", "b", ":EXTENDS")]

    def test_a_literal_type_is_an_attribute(self):
        text = '<http://e/a> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> "T" .\n'
        assert ec.from_rdf(text).get_node("http://e/a").attributes == {"rdf:type": "T"}

    def test_from_the_dict_of_read_rdf(self, carol):
        g = ec.from_rdf(ec.read_rdf(CAROL))
        assert edges(g) == edges(carol)
        assert nodes(g) == nodes(carol)

    def test_a_dict_needs_triples(self):
        with pytest.raises(TypeError, match="what read_rdf\\(\\) gives"):
            ec.from_rdf({"prefixes": {}})

    def test_graph_name(self):
        assert ec.from_rdf(CAROL, graph_name="carol").get_graph_name() == "carol"

    @pytest.mark.parametrize(
        ("prefixes", "error"),
        [({"e": 1}, TypeError), (["e"], TypeError), ({"1e": "http://e/"}, ValueError)],
    )
    def test_bad_prefixes(self, prefixes, error):
        with pytest.raises(error):
            ec.from_rdf(CAROL, prefixes=prefixes)

    def test_empty(self):
        g = ec.from_rdf("# nothing\n")
        assert g.count_nodes() == 0 and g.count_edges() == 0


# =============================================================================
# to_rdf()
# =============================================================================


def carol_graph():
    return (
        ec.Graph()
        .add_node(label="Scrooge", type="Miser", miser=True)
        .add_node(label="Bob Cratchit", type=["Clerk", "foaf:Person"], wage=15, rooms=4.0)
        .add_node(label="Tim", born=dt.date(1838, 1, 1), nick=["Tiny Tim", "Tim"])
        .add_edge("Scrooge", "Bob Cratchit", rel="employs")
        .add_edge("Tim", "Bob Cratchit", rel="child_of")
        .add_edge("Bob Cratchit", "Scrooge")
    )


FOAF_ONLY = {"foaf": FOAF}


class TestToRdf:
    def test_turtle(self):
        assert ec.to_rdf(carol_graph(), prefixes=FOAF_ONLY) == (
            "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .\n"
            "@prefix : <urn:edgecase:> .\n"
            "@prefix foaf: <http://xmlns.com/foaf/0.1/> .\n"
            "\n"
            ":Scrooge a :Miser ;\n"
            "    :miser true ;\n"
            "    :employs :Bob%20Cratchit .\n"
            "\n"
            ":Bob%20Cratchit a :Clerk, foaf:Person ;\n"
            "    :wage 15 ;\n"
            '    :rooms "4.0"^^xsd:double ;\n'
            "    :RELATED_TO :Scrooge .\n"
            "\n"
            ':Tim :born "1838-01-01"^^xsd:date ;\n'
            '    :nick "Tiny Tim", "Tim" ;\n'
            "    :child_of :Bob%20Cratchit .\n"
        )

    def test_ntriples(self):
        text = ec.to_rdf(carol_graph(), format="ntriples", prefixes=FOAF_ONLY)
        lines = text.splitlines()
        assert len(lines) == 12
        assert lines[0] == f"<urn:edgecase:Scrooge> <{RDF}type> <urn:edgecase:Miser> ."
        assert f'<urn:edgecase:Bob%20Cratchit> <urn:edgecase:wage> "15"^^<{XSD}integer> .' in lines
        assert f"<urn:edgecase:Bob%20Cratchit> <{RDF}type> <{FOAF}Person> ." in lines

    def test_round_trip(self):
        g = carol_graph()
        back = ec.from_rdf(ec.to_rdf(g, prefixes=FOAF_ONLY))
        assert edges(back) == [
            ("Bob Cratchit", "Scrooge", "RELATED_TO"),
            ("Scrooge", "Bob Cratchit", "employs"),
            ("Tim", "Bob Cratchit", "child_of"),
        ]
        assert nodes(back) == {
            "Scrooge": {"type": "Miser", "miser": True},
            "Bob Cratchit": {"type": ["Clerk", "foaf:Person"], "wage": 15, "rooms": 4.0},
            "Tim": {"born": dt.date(1838, 1, 1), "nick": ["Tiny Tim", "Tim"]},
        }
        text = ec.to_rdf(g, format="ntriples", prefixes=FOAF_ONLY)
        again = ec.from_rdf(text, prefixes=FOAF_ONLY)
        assert edges(again) == edges(back) and nodes(again) == nodes(back)

    def test_round_trip_of_a_file(self):
        rdf = ec.read_rdf(CAROL)
        g = ec.from_rdf(rdf)
        text = ec.to_rdf(g, prefixes=rdf["prefixes"])
        assert text.startswith("@prefix rdf: <")
        assert "@prefix : <http://example.org/carol/> ." in text
        back = ec.from_rdf(text)
        assert edges(back) == edges(g)
        # A language tag isn't kept, and a datatype from_rdf() doesn't read is a string
        assert nodes(back) == nodes(g)
        written = {row[:3] for row in ec.read_rdf(text)["triples"].rows()}
        assert len(written) == rdf["triples"].height

    def test_literal_types(self):
        g = ec.Graph().add_node(
            label="x",
            flag=False,
            n=-3,
            f=0.1,
            nan=float("nan"),
            inf=float("-inf"),
            when=dt.datetime(2020, 1, 2, 3, 4, 5),
            info={"a": 1},
            nested=[[1, 2], [3]],
            exact=Decimal("1.10"),
            noon=dt.time(12, 30),
            none=None,
            text='say "hi"\n\tthen\x01\\',
        )
        found = ec.to_rdf(g, format="ntriples").splitlines()
        assert [line.split(" ", 2)[2] for line in found] == [
            f'"false"^^<{XSD}boolean> .',
            f'"-3"^^<{XSD}integer> .',
            f'"0.1"^^<{XSD}double> .',
            f'"NaN"^^<{XSD}double> .',
            f'"-INF"^^<{XSD}double> .',
            f'"2020-01-02T03:04:05"^^<{XSD}dateTime> .',
            f'"{{\\"a\\": 1}}"^^<{RDF}JSON> .',
            f'"[1, 2]"^^<{RDF}JSON> .',
            f'"[3]"^^<{RDF}JSON> .',
            f'"1.10"^^<{XSD}decimal> .',
            f'"12:30:00"^^<{XSD}time> .',
            '"say \\"hi\\"\\n\\tthen\\u0001\\\\" .',
        ]
        back = ec.from_rdf(ec.to_rdf(g)).get_node("x").attributes
        assert back["text"] == 'say "hi"\n\tthen\x01\\'
        assert back["info"] == {"a": 1} and back["nested"] == [[1, 2], [3]]
        assert math.isnan(back["nan"]) and back["inf"] == -math.inf

    def test_extends_is_subclass_of(self):
        g = ec.Graph().add_edge("Ghost", "Spirit", rel="EXTENDS", auto_create_nodes=True)
        assert ec.to_rdf(g).splitlines()[-1] == ":Ghost rdfs:subClassOf :Spirit ."

    def test_iris_and_blank_nodes(self):
        g = (
            ec.Graph()
            .add_edge("http://e/a", "_:x", rel="https://schema.org/knows", auto_create_nodes=True)
            .add_edge("_:x", "urn:isbn:0140", rel="_:bad", auto_create_nodes=True)
        )
        g.add_node(type="T")
        assert ec.to_rdf(g, format="ntriples") == (
            "<http://e/a> <https://schema.org/knows> _:x .\n"
            "_:x <urn:edgecase:_:bad> <urn:isbn:0140> .\n"
            "_:n4 <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <urn:edgecase:T> .\n"
        )

    def test_a_blank_label_that_isnt_one_is_renamed(self):
        g = ec.Graph().add_edge("_:n2", "_:a b", rel="p", auto_create_nodes=True)
        assert ec.to_rdf(g, format="ntriples") == "_:n2 <urn:edgecase:p> _:n2_ .\n"

    def test_a_predicate_is_never_a_blank_node(self):
        g = ec.Graph().add_node(label="a", **{"_:x": 1}).add_node(label="b")
        g.add_edge("a", "b", rel="_:p")
        assert ec.to_rdf(g).endswith("\n:a :_:x 1 ;\n    :_:p :b .\n")
        text = ec.to_rdf(g, format="ntriples")
        assert "<urn:edgecase:_:x>" in text and "<urn:edgecase:_:p>" in text
        assert edges(ec.from_rdf(text)) == [("a", "b", ":_:p")]

    def test_unknown_prefix_warns(self):
        g = ec.Graph().add_edge("schema:Person", "geo:x", rel="http://e/p", auto_create_nodes=True)
        with pytest.warns(UserWarning, match="the prefix 'schema:'"):
            text = ec.to_rdf(g, format="ntriples")
        assert text == "<schema:Person> <http://e/p> <geo:x> .\n"
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ec.to_rdf(g, prefixes={"schema": "https://schema.org/"})

    def test_edge_attributes_and_weights_warn(self):
        g = ec.Graph(weighted=True).add_edge(
            "a", "b", weight=2.0, rel="p", since=2020, auto_create_nodes=True
        )
        with pytest.warns(UserWarning, match="the edges' 'weight', 'since' are left out"):
            assert ec.to_rdf(g).endswith(":a :p :b .\n")

    def test_lonely_nodes_warn(self):
        g = ec.Graph().add_nodes(["a", "b", "c"]).add_edge("a", "b")
        with pytest.warns(UserWarning, match="1 node with no type.*'urn:edgecase:c'"):
            ec.to_rdf(g)

    def test_undirected(self):
        g = (
            ec.Graph(directed=False)
            .add_edge("a", "b", auto_create_nodes=True)
            .add_edge("b", "c", auto_create_nodes=True)
        )
        assert ec.to_rdf(g, format="ntriples").count("\n") == 2

    def test_base_and_default_rel(self):
        g = ec.Graph().add_edge("a", "b", auto_create_nodes=True)
        text = ec.to_rdf(g, base="http://e/", default_rel="near")
        assert text == "@prefix : <http://e/> .\n\n:a :near :b .\n"
        assert ec.to_rdf(g, prefixes={"": "http://f/"}) == ec.to_rdf(g, base="http://f/")

    @pytest.mark.parametrize("base", ["edgecase", "http://e/ x", ""])
    def test_bad_base(self, base):
        with pytest.raises(ValueError, match="base= should be an absolute IRI"):
            ec.to_rdf(ec.Graph().add_edge("a", "b", auto_create_nodes=True), base=base)

    def test_bad_default_rel(self):
        with pytest.raises(ValueError, match="default_rel="):
            ec.to_rdf(ec.Graph().add_edge("a", "b", auto_create_nodes=True), default_rel="")

    def test_not_a_graph(self):
        with pytest.raises(TypeError):
            ec.to_rdf("a b")

    def test_filepath(self, tmp_path):
        g = ec.Graph().add_edge("a", "b", auto_create_nodes=True)
        path = tmp_path / "g.nt"
        text = ec.to_rdf(g, path)
        assert text == "<urn:edgecase:a> <urn:edgecase:RELATED_TO> <urn:edgecase:b> .\n"
        assert path.read_text() == text
        assert ec.to_rdf(g, tmp_path / "g.ttl").startswith("@prefix")

    def test_empty(self):
        assert ec.to_rdf(ec.Graph()) == ""

    def test_obo(self):
        go = ec.go_slim()
        prefixes = {"GO": "http://purl.obolibrary.org/obo/GO_"}
        text = quiet(ec.to_rdf, go, prefixes=prefixes)
        assert "\nGO:0000228 a :Concept, :EntityType ;\n" in text
        assert "    rdfs:subClassOf GO:0005694 ;\n    :part_of GO:0005634 .\n" in text
        back = ec.from_rdf(text)
        assert edges(back) == edges(go)
        term, theirs = back.get_node("GO:0000228").attributes, go.get_node("GO:0000228").attributes
        assert term["def"] == theirs["def"] and term["type"] == theirs["type"]


# =============================================================================
# rdflib: the formats it reads and writes, and a check of those read and written here
# =============================================================================


class TestRdflib:
    @pytest.fixture(scope="class")
    def rdflib(self):
        return pytest.importorskip("rdflib")

    def graph_of(self, rdflib, triples):
        graph = rdflib.Graph()

        def term(value):
            return rdflib.BNode(value[2:]) if value.startswith("_:") else rdflib.URIRef(value)

        for s, p, o, datatype, language in triples.iter_rows():
            if datatype is None:
                obj = term(o)
            elif language is not None:
                obj = rdflib.Literal(o, lang=language)
            elif datatype == XSD + "string":
                obj = rdflib.Literal(o)
            else:
                obj = rdflib.Literal(o, datatype=rdflib.URIRef(datatype))
            graph.add((term(s), rdflib.URIRef(p), obj))
        return graph

    def test_turtle_as_rdflib_reads_it(self, rdflib):
        from rdflib.compare import isomorphic

        theirs = rdflib.Graph().parse(CAROL, format="turtle")
        assert isomorphic(self.graph_of(rdflib, ec.read_rdf(CAROL)["triples"]), theirs)

    @pytest.mark.parametrize("format", ["turtle", "ntriples"])
    def test_output_as_rdflib_reads_it(self, rdflib, format):
        from rdflib.compare import isomorphic

        g = ec.from_rdf(CAROL)
        g.set_node_attrs("odd", {g.get_id_from_label("Tim"): 'a "b"\n\\ \x7f é'})
        text = ec.to_rdf(g, format=format, prefixes=ec.read_rdf(CAROL)["prefixes"])
        theirs = rdflib.Graph().parse(data=text, format="nt" if format == "ntriples" else format)
        mine = self.graph_of(rdflib, ec.read_rdf(text, format=format)["triples"])
        assert isomorphic(mine, theirs)

    @pytest.mark.parametrize("format", ["xml", "json-ld", "n3", "trig", "nquads"])
    def test_formats_round_trip(self, rdflib, format):
        prefixes = ec.read_rdf(CAROL)["prefixes"]
        g = ec.from_rdf(CAROL)
        text = ec.to_rdf(g, format=format, prefixes=prefixes)
        back = ec.from_rdf(text, format=format, prefixes=prefixes)

        # rdflib numbers the blank nodes as it reads them
        def named(graph):
            return [e for e in edges(graph) if not (e[0] + e[1]).count("_:")]

        assert named(back) == named(g) and len(edges(back)) == len(edges(g))
        named = {k: v for k, v in nodes(g).items() if not k.startswith("_:")}
        found = {k: v for k, v in nodes(back).items() if not k.startswith("_:")}

        def sets(attributes):
            items = (attributes or {}).items()
            return {k: sorted(v) if isinstance(v, list) else v for k, v in items}

        assert {k: sets(v) for k, v in found.items()} == {k: sets(v) for k, v in named.items()}

    def test_prefixes_are_the_files_own(self, rdflib):
        prefixes = ec.read_rdf(CAROL)["prefixes"]
        text = ec.to_rdf(ec.from_rdf(CAROL), format="xml", prefixes=prefixes)
        found = ec.read_rdf(text)["prefixes"]
        assert found.items() <= {**prefixes, "rdf": RDF}.items()
        assert found["foaf"] == FOAF
        assert (
            ec.read_rdf(ec.to_rdf(ec.from_rdf(CAROL), format="nquads"), format="nquads")["prefixes"]
            == {}
        )

    def test_filepath(self, rdflib, tmp_path):
        path = tmp_path / "carol.jsonld"
        text = ec.to_rdf(ec.from_rdf(CAROL), path)
        assert path.read_text(encoding="utf-8") == text
        assert ec.read_rdf(path)["triples"].height == ec.read_rdf(CAROL)["triples"].height

    def test_named_graphs_are_read_together(self, rdflib):
        text = "@prefix e: <http://e/> .\ne:g { e:a e:p e:b . }\ne:a e:p e:c .\n"
        assert edges(ec.from_rdf(text, format="trig")) == [
            ("e:a", "e:b", "e:p"),
            ("e:a", "e:c", "e:p"),
        ]

    def test_blank_nodes_are_numbered(self, rdflib):
        text = (
            '<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
            'xmlns:e="http://e/"><rdf:Description><e:p>1</e:p></rdf:Description></rdf:RDF>\n'
        )
        assert rows(text) == [("_:b0", "http://e/p", "1", XSD + "string", None)]
