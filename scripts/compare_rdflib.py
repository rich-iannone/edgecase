"""Check `read_rdf()`, `from_rdf()` and `to_rdf()` against rdflib and the W3C's test suites.

Run it by hand, with rdflib installed beside edgecase (the `edgecase[rdf]` extra installs it):

    python scripts/compare_rdflib.py [--tests path/to/rdf-tests] [file-or-url ...]

With `--tests`, the path of a checkout of https://github.com/w3c/rdf-tests, it runs the W3C's
test suites of Turtle and N-Triples (RDF 1.1) with `read_rdf()`: each document of a positive test
should be read, and its triples should be isomorphic to the test's expected N-Triples, as rdflib
reads them; each document of a negative test should raise a ValueError.

Then, for each file (with none given, a few vocabularies of the W3C, schema.org and the Relation
Ontology, in Turtle and RDF/XML), it compares the triples `read_rdf()` reads with those rdflib
reads, and the prefixes; then the round trip of `from_rdf()` and `to_rdf()`, in Turtle and in
N-Triples: the triples between resources should be the file's, and reading the output again
should give the same graph, an attribute's values as a set. Literals lose their language tags and
the datatypes that `from_rdf()` doesn't read into Python values, so only their count is compared:
no more than the file's, as those that differ only by a language tag become one.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import edgecase as ec
import rdflib
from rdflib.compare import isomorphic

FILES = [
    "https://www.w3.org/ns/prov-o.ttl",
    "https://www.w3.org/ns/dcat3.ttl",
    "https://www.w3.org/ns/shacl.ttl",
    "https://www.w3.org/2009/08/skos-reference/skos.rdf",
    "http://xmlns.com/foaf/spec/index.rdf",
    "https://schema.org/version/latest/schemaorg-current-https.ttl",
    "https://raw.githubusercontent.com/oborel/obo-relations/master/ro.owl",
]
MF = rdflib.Namespace("http://www.w3.org/2001/sw/DataAccess/tests/test-manifest#")
SUITES = {"rdf-turtle": "turtle", "rdf-n-triples": "ntriples"}
TESTS = "https://w3c.github.io/rdf-tests/rdf/rdf11/"

failures = 0


def report(name: str, ok: bool, detail: str = "") -> None:
    global failures
    failures += not ok
    print(f"  {'ok' if ok else 'DIFFERS'}  {name}{f': {detail}' if detail else ''}")


def graph_of(triples) -> rdflib.Graph:
    """An rdflib graph of `read_rdf()`'s triples."""
    graph = rdflib.Graph()

    def term(value: str):
        return rdflib.BNode(value[2:]) if value.startswith("_:") else rdflib.URIRef(value)

    for subject, predicate, obj, datatype, language in triples.iter_rows():
        if datatype is None:
            value = term(obj)
        elif language is not None:
            value = rdflib.Literal(obj, lang=language)
        elif datatype == str(rdflib.XSD.string):
            value = rdflib.Literal(obj)
        else:
            value = rdflib.Literal(obj, datatype=rdflib.URIRef(datatype))
        graph.add((term(subject), rdflib.URIRef(predicate), value))
    return graph


def between(document: dict) -> set:
    """The triples between resources, those whose object isn't a literal, of `read_rdf()`. The
    blank nodes keep their labels in Turtle and N-Triples, so they're compared as they are."""
    triples = document["triples"]
    return set(
        triples.filter(triples["datatype"].is_null())
        .select("subject", "predicate", "object")
        .rows()
    )


def suites(root: Path) -> None:
    for suite, format in SUITES.items():
        folder = root / "rdf" / "rdf11" / suite
        manifest = rdflib.Graph().parse(folder / "manifest.ttl", publicID=f"{TESTS}{suite}/")
        passed, wrong = 0, []
        for test in manifest.subjects(rdflib.RDF.type, None):
            kind = str(manifest.value(test, rdflib.RDF.type)).rsplit("#", 1)[1]
            action = manifest.value(test, MF.action)
            if action is None:
                continue
            name = str(action).rsplit("/", 1)[1]
            try:
                document = ec.read_rdf(folder / name, format=format, base=f"{TESTS}{suite}/{name}")
            except ValueError:
                document = None
            if "Negative" in kind:
                ok = document is None
            elif kind.endswith("PositiveSyntax"):
                ok = document is not None
            else:
                result = str(manifest.value(test, MF.result)).rsplit("/", 1)[1]
                expected = rdflib.Graph().parse(folder / result, format="nt")
                ok = document is not None and isomorphic(graph_of(document["triples"]), expected)
            passed += ok
            if not ok:
                wrong.append(name)
        report(f"{suite}: {passed} of {passed + len(wrong)} tests", not wrong, ", ".join(wrong))


def compare(source: str) -> None:
    print(source)
    format = "xml" if source.endswith((".rdf", ".owl")) else "turtle"
    document = ec.read_rdf(source, format=format)
    theirs = rdflib.Graph(bind_namespaces="none").parse(source, format=format)
    mine = graph_of(document["triples"])
    report(f"{len(mine)} triples, as rdflib reads them", isomorphic(mine, theirs))
    prefixes = {prefix: str(space) for prefix, space in theirs.namespaces()}
    if format == "turtle":
        report(f"{len(prefixes)} prefixes", document["prefixes"] == prefixes)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = ec.from_rdf(document)
        for out in ("turtle", "ntriples"):
            text = ec.to_rdf(graph, format=out, prefixes=document["prefixes"])
            written = ec.read_rdf(text, format=out)
            again = ec.from_rdf(written, prefixes=document["prefixes"])
            report(f"{out}: the triples between resources", between(written) == between(document))
            mine, kept = literals(document["triples"]), literals(written["triples"])
            report(f"{out}: {kept} of {mine} literals", kept <= mine)
            report(f"{out}: the graph, read again", same(graph, again))


def literals(triples) -> int:
    return triples.filter(triples["datatype"].is_not_null()).height


def same(a, b) -> bool:
    """Whether two graphs have the same nodes, attributes and edges, an attribute's values as a
    set: the values that differ only by their language tags are one in the output."""

    def rows(graph) -> list:
        out = []
        for row in graph.get_node_df().drop("id", "degree").iter_rows(named=True):
            values = {
                k: sorted({repr(x) for x in (v if isinstance(v, list) else [v])})
                for k, v in row.items()
                if v is not None
            }
            out.append(sorted(values.items()))
        return sorted(out)

    def edges(graph) -> list:
        return sorted(graph.get_edge_df(labels=True).drop("id").rows())

    return rows(a) == rows(b) and edges(a) == edges(b)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tests", type=Path, help="a checkout of w3c/rdf-tests")
    parser.add_argument("files", nargs="*", help="RDF files or URLs")
    args = parser.parse_args()
    if args.tests is not None:
        suites(args.tests)
    for source in args.files or FILES:
        compare(source)
    print("All match." if not failures else f"{failures} differ.")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
