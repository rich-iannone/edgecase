"""
RDF: reading and writing N-Triples and Turtle, and the other RDF formats through rdflib.

An RDF graph is a set of triples, each a subject, a predicate and an object: IRIs, blank nodes
and, as objects, literals. `read_rdf()` reads a file into a table of its triples, with the
prefixes it declares. `from_rdf()` makes a graph of them: a node for each IRI and blank node, an
edge for each triple whose object is one, `rdf:type` as the nodes' `type` and `rdfs:subClassOf`
as `EXTENDS`, and literals as typed node attributes, all named by their prefixes (`foaf:knows`).
`to_rdf()` writes any graph as RDF, a label that isn't an IRI or a prefixed name going under a
base namespace that `from_rdf()` reads back to the same label.

N-Triples and Turtle are read and written here, with no dependency; RDF/XML, JSON-LD, N3, TriG
and N-Quads go through rdflib, in the `edgecase[rdf]` extra.
"""

from __future__ import annotations

import datetime as dt
import itertools
import json
import math
import re
import warnings
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable, Optional, Union

import polars as pl

from edgecase._arguments import check_module, user_stacklevel
from edgecase.cypher import labels_of
from edgecase.graph import Graph
from edgecase.io import _build_graph, _code, _edges_of, _nodes_of, _write_text
from edgecase.obo import _text

__all__ = ["read_rdf", "from_rdf", "to_rdf"]

RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
RDFS = "http://www.w3.org/2000/01/rdf-schema#"
OWL = "http://www.w3.org/2002/07/owl#"
XSD = "http://www.w3.org/2001/XMLSchema#"

_TYPE = RDF + "type"
_SUBCLASS = RDFS + "subClassOf"
_FIRST, _REST, _NIL = RDF + "first", RDF + "rest", RDF + "nil"
_STRING = XSD + "string"
_LANG_STRING = RDF + "langString"
_JSON = RDF + "JSON"

# The namespace of the labels that aren't IRIs or prefixed names, in to_rdf() and back
_BASE = "urn:edgecase:"
_PREFIXES = {"rdf": RDF, "rdfs": RDFS, "owl": OWL, "xsd": XSD}

_BUILT_IN = ("turtle", "ntriples")
_RDFLIB = ("xml", "json-ld", "n3", "trig", "nquads")
_FORMATS = _BUILT_IN + _RDFLIB
_SUFFIXES = {
    ".ttl": "turtle",
    ".turtle": "turtle",
    ".nt": "ntriples",
    ".rdf": "xml",
    ".owl": "xml",
    ".xml": "xml",
    ".jsonld": "json-ld",
    ".json": "json-ld",
    ".n3": "n3",
    ".trig": "trig",
    ".nq": "nquads",
}

# --- The terminals of Turtle and N-Triples -----------------------------------------------------

_PN_CHARS_BASE = (
    "A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u02ff\u0370-\u037d\u037f-\u1fff\u200c-\u200d"
    "\u2070-\u218f\u2c00-\u2fef\u3001-\ud7ff\uf900-\ufdcf\ufdf0-\ufffd\U00010000-\U000effff"
)
_PN_CHARS_U = _PN_CHARS_BASE + "_"
_PN_CHARS = _PN_CHARS_U + "\\-0-9\u00b7\u0300-\u036f\u203f-\u2040"
_PLX = r"%[0-9A-Fa-f]{2}|\\[_~.\-!$&'()*+,;=/?#@%]"
_PN_PREFIX = f"[{_PN_CHARS_BASE}](?:[{_PN_CHARS}.]*[{_PN_CHARS}])?"
_PN_LOCAL = (
    f"(?:[{_PN_CHARS_U}:0-9]|{_PLX})(?:(?:[{_PN_CHARS}.:]|{_PLX})*(?:[{_PN_CHARS}:]|{_PLX}))?"
)
_BLANK = f"_:[{_PN_CHARS_U}0-9](?:[{_PN_CHARS}.]*[{_PN_CHARS}])?"
_IRIREF = r'<(?:[^\x00-\x20<>"{}|^`\\]|\\u[0-9A-Fa-f]{4}|\\U[0-9A-Fa-f]{8})*>'
_QUOTED = r'"(?:[^"\\\n\r]|\\.)*"'
_LANGTAG = r"@[A-Za-z]+(?:-[A-Za-z0-9]+)*"

_TOKEN = re.compile(
    rf"""
      (?P<space>(?:[ \t\r\n]|\#[^\r\n]*)+)
    | (?P<iri>{_IRIREF})
    | (?P<string>\"\"\"(?:(?:\"|\"\")?(?:[^\"\\]|\\.))*\"\"\"
               |'''(?:(?:'|'')?(?:[^'\\]|\\.))*'''
               |{_QUOTED}
               |'(?:[^'\\\n\r]|\\.)*')
    | (?P<blank>{_BLANK})
    | (?P<pname>(?:{_PN_PREFIX})?:(?:{_PN_LOCAL})?)
    | (?P<at>{_LANGTAG})
    | (?P<double>[+-]?(?:[0-9]+\.[0-9]*[eE][+-]?[0-9]+|\.[0-9]+[eE][+-]?[0-9]+
                       |[0-9]+[eE][+-]?[0-9]+))
    | (?P<decimal>[+-]?[0-9]*\.[0-9]+)
    | (?P<integer>[+-]?[0-9]+)
    | (?P<punct>\^\^|[.;,\[\]()])
    | (?P<word>[A-Za-z]+)
    """,
    re.VERBOSE | re.DOTALL,
)

_NTRIPLE = re.compile(
    rf"""[ \t]*(?:
      (?P<s>{_IRIREF}|{_BLANK})[ \t]*(?P<p>{_IRIREF})[ \t]*
      (?:(?P<o>{_IRIREF}|{_BLANK})|(?P<lit>{_QUOTED})(?:[ \t]*\^\^[ \t]*(?P<dt>{_IRIREF})
                                                       |[ \t]*(?P<lang>{_LANGTAG}))?)
      [ \t]*\.[ \t]*)?(?:\#.*)?""",
    re.VERBOSE,
)

_ESCAPES = {"t": "\t", "b": "\b", "n": "\n", "r": "\r", "f": "\f", '"': '"', "'": "'", "\\": "\\"}
_ESCAPE = re.compile(r"\\(?:u([0-9A-Fa-f]{4})|U([0-9A-Fa-f]{8})|(.))", re.DOTALL)
_LOCAL_ESCAPE = re.compile(r"\\([_~.\-!$&'()*+,;=/?#@%])")
_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*")
_ABSOLUTE = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*:")
_NOT_IN_IRI = re.compile(r'[\x00-\x20<>"{}|^`\\]')
# The schemes to_rdf() writes a label of as it is without a warning; another is likely a prefix
_SCHEMES = frozenset(
    {"http", "https", "ftp", "file", "urn", "mailto", "tag", "data", "info", "did", "geo"}
)

_INTEGERS = {
    XSD + name
    for name in (
        "integer",
        "int",
        "long",
        "short",
        "byte",
        "nonNegativeInteger",
        "positiveInteger",
        "nonPositiveInteger",
        "negativeInteger",
        "unsignedLong",
        "unsignedInt",
        "unsignedShort",
        "unsignedByte",
    )
}
_FLOATS = {XSD + "decimal", XSD + "double", XSD + "float"}
_INTEGER = re.compile(r"[+-]?[0-9]+")
_FLOAT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[+-]?INF|NaN")

_Triple = tuple[str, str, str, Optional[str], Optional[str]]


def _unescape(text: str, line: Callable[[], int]) -> str:
    """A string's escapes undone: `\\t` and the rest, `\\uXXXX` and `\\UXXXXXXXX`. `line`
    gives the line, for an error."""

    def replace(match: re.Match) -> str:
        code = match[1] or match[2]
        if code:
            return _character(int(code, 16), line)
        if match[3] not in _ESCAPES:
            raise ValueError(f"Line {line()}: \\{match[3]} isn't an escape in a string")
        return _ESCAPES[match[3]]

    return _ESCAPE.sub(replace, text) if "\\" in text else text


def _character(code: int, line: Callable[[], int]) -> str:
    if code > 0x10FFFF or 0xD800 <= code <= 0xDFFF:
        raise ValueError(f"Line {line()}: U+{code:04X} isn't a character")
    return chr(code)


def _iri_text(token: str, line: Callable[[], int]) -> str:
    """The IRI of an `<...>` token, its `\\u` escapes undone."""
    iri = token[1:-1]
    if "\\" in iri:
        iri = re.sub(
            r"\\u([0-9A-Fa-f]{4})|\\U([0-9A-Fa-f]{8})",
            lambda m: _character(int(m[1] or m[2], 16), line),
            iri,
        )
        if _NOT_IN_IRI.search(iri):
            raise ValueError(f"Line {line()}: <{iri}> has a character an IRI can't have")
    return iri


# --- Resolving relative IRIs, as RFC 3986 gives it --------------------------------------------

_URI = re.compile(r"(?:([^:/?#]+):)?(?://([^/?#]*))?([^?#]*)(?:\?([^#]*))?(?:#(.*))?", re.DOTALL)


def _remove_dots(path: str) -> str:
    out: list[str] = []
    while path:
        if path.startswith("../"):
            path = path[3:]
        elif path.startswith("./"):
            path = path[2:]
        elif path.startswith("/./"):
            path = path[2:]
        elif path == "/.":
            path = "/"
        elif path.startswith("/../"):
            path = path[3:]
            if out:
                out.pop()
        elif path == "/..":
            path = "/"
            if out:
                out.pop()
        elif path in (".", ".."):
            path = ""
        else:
            start = 1 if path.startswith("/") else 0
            end = path.find("/", start)
            end = len(path) if end == -1 else end
            out.append(path[:end])
            path = path[end:]
    return "".join(out)


def _resolve(reference: str, base: Optional[str]) -> str:
    """The IRI that `reference` is, relative to `base`."""
    if base is None:
        return reference
    scheme, authority, path, query, fragment = _URI.fullmatch(reference).groups()
    if scheme is not None:
        path = _remove_dots(path)
    else:
        base_scheme, base_authority, base_path, base_query, _ = _URI.fullmatch(base).groups()
        if authority is not None:
            path = _remove_dots(path)
        else:
            if path == "":
                path = base_path
                query = base_query if query is None else query
            elif path.startswith("/"):
                path = _remove_dots(path)
            else:
                if base_authority is not None and base_path == "":
                    merged = "/" + path
                else:
                    merged = base_path[: base_path.rfind("/") + 1] + path
                path = _remove_dots(merged)
            authority = base_authority
        scheme = base_scheme
    out = f"{scheme}:" if scheme is not None else ""
    if authority is not None:
        out += "//" + authority
    out += path
    if query is not None:
        out += "?" + query
    if fragment is not None:
        out += "#" + fragment
    return out


# --- The parsers ------------------------------------------------------------------------------


class _Blanks:
    """Blank nodes: those of a label keep it (if `keep`, else they're named `_:b0`, `_:b1` and so
    on, in the order they first come), and the others are named `_:b0`, `_:b1` and so on, after
    the document is read, but for the labels it has."""

    def __init__(self, keep: bool) -> None:
        self.keep = keep
        self.names: dict[str, str] = {}
        self.fresh = 0

    def __call__(self, label: Optional[str] = None) -> str:
        if label is None:
            self.fresh += 1
            return f"_:\x00{self.fresh - 1}"
        if label not in self.names:
            self.names[label] = label if self.keep else f"_:b{len(self.names)}"
        return self.names[label]

    def named(self, triples: list[_Triple]) -> list[_Triple]:
        """`triples`, with names for the blank nodes of no label."""
        if not self.fresh:
            return triples
        taken = set(self.names.values())
        names = (f"_:b{n}" for n in itertools.count() if f"_:b{n}" not in taken)
        fresh = [next(names) for _ in range(self.fresh)]

        def name(value: str) -> str:
            return fresh[int(value[3:])] if value.startswith("_:\x00") else value

        return [(name(s), p, o if d else name(o), d, lang) for s, p, o, d, lang in triples]


def _ntriples(text: str) -> list[_Triple]:
    """The triples of an N-Triples document."""
    blanks = _Blanks(keep=True)
    triples = []
    for number, line in enumerate(re.split(r"\r\n?|\n", text), 1):
        match = _NTRIPLE.fullmatch(line)
        if match is None:
            raise ValueError(f"Line {number}: not a triple, as N-Triples gives one: {line!r}")
        if match["s"] is None:
            continue
        at = lambda number=number: number  # noqa: E731
        parts = []
        for term in (match["s"], match["p"], match["o"]):
            if term is None:
                parts.append(None)
            elif term.startswith("_:"):
                parts.append(blanks(term))
            else:
                iri = _iri_text(term, at)
                if not _ABSOLUTE.match(iri):
                    raise ValueError(f"Line {number}: N-Triples has no relative IRIs, as <{iri}>")
                parts.append(iri)
        subject, predicate, obj = parts
        if obj is not None:
            triples.append((subject, predicate, obj, None, None))
            continue
        value = _unescape(match["lit"][1:-1], at)
        lang = match["lang"][1:] if match["lang"] else None
        datatype = _iri_text(match["dt"], at) if match["dt"] else None
        if datatype is not None and not _ABSOLUTE.match(datatype):
            raise ValueError(f"Line {number}: N-Triples has no relative IRIs, as <{datatype}>")
        triples.append((subject, predicate, value, datatype or _datatype(lang), lang))
    return triples


def _datatype(lang: Optional[str]) -> str:
    return _STRING if lang is None else _LANG_STRING


class _Turtle:
    """A Turtle document's triples, by recursive descent over its tokens."""

    def __init__(self, text: str, base: Optional[str]) -> None:
        self.text = text
        self.base = base
        self.prefixes: dict[str, str] = {}
        self.triples: list[_Triple] = []
        self.blanks = _Blanks(keep=True)
        self.tokens: list[tuple[str, str, int]] = []
        pos = 0
        while pos < len(text):
            match = _TOKEN.match(text, pos)
            if match is None:
                raise ValueError(
                    f"Line {self.line(pos)}: can't read {text[pos : pos + 20]!r} as Turtle"
                )
            if match.lastgroup != "space":
                self.tokens.append((match.lastgroup, match[0], pos))
            pos = match.end()
        self.tokens.append(("end", "", len(text)))
        self.k = 0

    def line(self, pos: int) -> int:
        return self.text.count("\n", 0, pos) + 1

    def error(self, message: str) -> ValueError:
        kind, value, pos = self.tokens[self.k]
        found = "the end of the document" if kind == "end" else repr(value)
        return ValueError(f"Line {self.line(pos)}: {message}, not {found}")

    def peek(self) -> tuple[str, str]:
        kind, value, _ = self.tokens[self.k]
        return kind, value

    def take(self, value: str) -> bool:
        kind, found, _ = self.tokens[self.k]
        if kind == "punct" and found == value:
            self.k += 1
            return True
        return False

    def expect(self, value: str, what: str) -> None:
        if not self.take(value):
            raise self.error(f"expected {what}")

    def parse(self) -> list[_Triple]:
        while self.peek()[0] != "end":
            kind, value = self.peek()
            if kind == "at" and value in ("@prefix", "@base"):
                self.k += 1
                self.directive(value[1:])
                self.expect(".", "'.' after the directive")
            elif kind == "word" and value.upper() in ("PREFIX", "BASE"):
                self.k += 1
                self.directive(value.lower())
            else:
                self.statement()
        return self.blanks.named(self.triples)

    def directive(self, which: str) -> None:
        if which == "prefix":
            kind, value = self.peek()
            if kind != "pname" or not value.endswith(":") or value.count(":") != 1:
                raise self.error("expected a prefix, such as 'ex:'")
            self.k += 1
            self.prefixes[value[:-1]] = self.iri_token("the prefix's IRI")
        else:
            self.base = self.iri_token("the base IRI")

    def iri_token(self, what: str) -> str:
        kind, value, pos = self.tokens[self.k]
        if kind != "iri":
            raise self.error(f"expected {what}, as <...>")
        self.k += 1
        return _resolve(_iri_text(value, lambda: self.line(pos)), self.base)

    def statement(self) -> None:
        if self.take("["):
            if self.take("]"):
                subject = self.blanks()
                self.predicate_objects(subject)
            else:
                subject = self.blanks()
                self.predicate_objects(subject)
                self.expect("]", "']' to end the blank node")
                if self.peek() != ("punct", "."):
                    self.predicate_objects(subject)
        else:
            subject = self.subject()
            self.predicate_objects(subject)
        self.expect(".", "'.' to end the triples")

    def subject(self) -> str:
        kind, value, pos = self.tokens[self.k]
        if kind == "iri":
            return self.iri_token("an IRI")
        if kind == "pname":
            self.k += 1
            return self.pname(value, pos)
        if kind == "blank":
            self.k += 1
            return self.blanks(value)
        if self.take("("):
            return self.collection()
        raise self.error("expected a subject: an IRI, a blank node or a collection")

    def pname(self, value: str, pos: int) -> str:
        prefix, _, local = value.partition(":")
        if prefix not in self.prefixes:
            raise ValueError(f"Line {self.line(pos)}: the prefix {prefix + ':'!r} isn't declared")
        if "\\" in local:
            local = _LOCAL_ESCAPE.sub(r"\1", local)
        return self.prefixes[prefix] + local

    def verb(self) -> str:
        kind, value, pos = self.tokens[self.k]
        if kind == "word" and value == "a":
            self.k += 1
            return _TYPE
        if kind == "iri":
            return self.iri_token("a predicate")
        if kind == "pname":
            self.k += 1
            return self.pname(value, pos)
        raise self.error("expected a predicate")

    def predicate_objects(self, subject: str) -> None:
        self.objects(subject, self.verb())
        while self.take(";"):
            kind, value = self.peek()
            if kind == "punct" and value in (".", "]", ";"):
                continue
            self.objects(subject, self.verb())

    def objects(self, subject: str, predicate: str) -> None:
        self.add(subject, predicate, self.object())
        while self.take(","):
            self.add(subject, predicate, self.object())

    def add(self, subject: str, predicate: str, obj: tuple) -> None:
        self.triples.append((subject, predicate, *obj))

    def object(self) -> tuple[str, Optional[str], Optional[str]]:
        kind, value, pos = self.tokens[self.k]
        if kind in ("iri", "pname", "blank") or (kind == "punct" and value == "("):
            return self.subject(), None, None
        if self.take("["):
            node = self.blanks()
            if not self.take("]"):
                self.predicate_objects(node)
                self.expect("]", "']' to end the blank node")
            return node, None, None
        if kind == "string":
            self.k += 1
            return self.literal(value, pos)
        if kind in ("integer", "decimal", "double"):
            self.k += 1
            return value, XSD + kind, None
        if kind == "word" and value in ("true", "false"):
            self.k += 1
            return value, XSD + "boolean", None
        raise self.error("expected an object: an IRI, a blank node, a collection or a literal")

    def literal(self, token: str, pos: int) -> tuple[str, Optional[str], Optional[str]]:
        quotes = 3 if token[:3] in ('"""', "'''") else 1
        text = _unescape(token[quotes:-quotes], lambda: self.line(pos))
        kind, value, _ = self.tokens[self.k]
        if kind == "at":
            self.k += 1
            return text, _LANG_STRING, value[1:]
        if self.take("^^"):
            kind, value, at = self.tokens[self.k]
            if kind == "pname":
                self.k += 1
                return text, self.pname(value, at), None
            return text, self.iri_token("a datatype"), None
        return text, _STRING, None

    def collection(self) -> str:
        items = []
        while not self.take(")"):
            if self.peek()[0] == "end":
                raise self.error("expected ')' to end the collection")
            items.append(self.object())
        if not items:
            return _NIL
        nodes = [self.blanks() for _ in items]
        for n, (node, item) in enumerate(zip(nodes, items)):
            self.add(node, _FIRST, item)
            self.add(node, _REST, (nodes[n + 1] if n + 1 < len(nodes) else _NIL, None, None))
        return nodes[0]


def _rdflib(format: str) -> Any:
    try:
        import rdflib
    except ImportError:
        raise ImportError(
            f"format={format!r} needs rdflib, which the edgecase[rdf] extra installs: "
            "pip install 'edgecase[rdf]'"
        ) from None
    return rdflib


def _by_rdflib(text: str, format: str, base: Optional[str]) -> tuple[list[_Triple], dict]:
    rdflib = _rdflib(format)
    # Without rdflib's own prefixes, which it binds unless told not to
    dataset = rdflib.Dataset()
    for graph in (dataset, dataset.default_context):
        graph.namespace_manager = rdflib.namespace.NamespaceManager(graph, bind_namespaces="none")
    dataset.parse(data=text, format=format, publicID=base)
    blanks = _Blanks(keep=False)
    triples = []

    def term(value: Any) -> str:
        if isinstance(value, rdflib.BNode):
            return blanks(f"_:{value}")
        return str(value)

    for subject, predicate, obj, _ in dataset.quads((None, None, None, None)):
        if isinstance(obj, rdflib.Literal):
            lang = obj.language
            datatype = str(obj.datatype) if obj.datatype else _datatype(lang)
            triples.append((term(subject), str(predicate), str(obj), datatype, lang))
        else:
            triples.append((term(subject), str(predicate), term(obj), None, None))
    # N-Quads has no prefixes, though some versions of rdflib bind their own in reading it
    prefixes = {
        prefix: str(namespace) for prefix, namespace in dataset.namespaces() if format != "nquads"
    }
    return triples, prefixes


def _format(format: Optional[str], source: Any, text: Optional[str] = None) -> str:
    if format is not None:
        if not isinstance(format, str) or format not in _FORMATS:
            listed = ", ".join(repr(f) for f in _FORMATS)
            raise ValueError(f"format= should be one of {listed}, not {format!r}")
        return format
    if isinstance(source, Path) or (isinstance(source, str) and "\n" not in source):
        suffixes = [s.lower() for s in Path(str(source).split("?")[0]).suffixes]
        while suffixes and suffixes[-1] in (".gz", ".bz2", ".xz"):
            suffixes.pop()
        if suffixes and suffixes[-1] in _SUFFIXES:
            return _SUFFIXES[suffixes[-1]]
    if text is None:
        return "turtle"
    start = text.lstrip()
    if start.startswith("<?xml") or re.match(r"<(?:[A-Za-z_][\w.-]*:)?RDF\b", start):
        return "xml"
    if start.startswith("{") or re.match(r"\[\s*[{\]]", start):
        return "json-ld"
    # Turtle reads N-Triples too
    return "turtle"


def _source_base(source: Any) -> Optional[str]:
    """The base IRI of a file: its URL, or the file URI of its path."""
    if isinstance(source, str) and re.match(r"(?i)(?:https?|ftp|file)://", source):
        return source
    if isinstance(source, Path) or (isinstance(source, str) and "\n" not in source):
        try:
            return Path(source).resolve().as_uri()
        except ValueError:
            return None
    return None


def _read(source: Any, format: Optional[str], base: Optional[str]) -> dict:
    text = _text(source, "an RDF file")
    format = _format(format, source, text)
    if base is None:
        base = _source_base(source)
    if format == "ntriples":
        triples, prefixes = _ntriples(text), {}
    elif format == "turtle":
        parser = _Turtle(text, base)
        triples, prefixes = parser.parse(), parser.prefixes
        base = parser.base
    else:
        triples, prefixes = _by_rdflib(text, format, base)
    triples = list(dict.fromkeys(triples))
    table = pl.DataFrame(
        triples,
        schema={
            "subject": pl.String,
            "predicate": pl.String,
            "object": pl.String,
            "datatype": pl.String,
            "language": pl.String,
        },
        orient="row",
    )
    return {"prefixes": prefixes, "base": base, "triples": table}


def read_rdf(
    source: Union[str, bytes, Path],
    format: Optional[str] = None,
    base: Optional[str] = None,
) -> dict:
    """
    Read an RDF file: its triples, as a table, and the prefixes it declares.

    RDF describes resources, each named by an IRI (`http://xmlns.com/foaf/0.1/Person`) or a blank
    node, by triples: a subject, a predicate and an object, which is a resource or a literal
    value (`"Ebenezer Scrooge"`, `15`). `read_rdf()` reads an RDF file into a dict of three keys:

    - `prefixes`: the prefixes the file declares, as a dict from prefix to namespace IRI
      (`{"foaf": "http://xmlns.com/foaf/0.1/"}`), the empty prefix `""` too.
    - `base`: the base IRI that the file's relative IRIs are resolved against, the last that it
      declares if it declares one.
    - `triples`: a table of the triples, in file order, with the columns `subject`,
      `predicate`, `object`, `datatype` and `language`, all strings. The IRIs are written out in
      full. A literal's `object` is its lexical form, its `datatype` the IRI of its datatype
      (`xsd:string` for a plain string, `rdf:langString` for one with a language tag) and its
      `language` its language tag; a resource's `datatype` and `language` are null. A blank node
      is `_:` and its label, and those of no label (Turtle's `[...]` and collections) are named
      `_:b0`, `_:b1` and so on. An RDF graph is a set, so a triple that the file repeats is
      read once.

    Turtle and N-Triples are read here, with no dependency, as the W3C's RDF 1.1
    recommendations give them; the W3C's test suites of the two pass. RDF/XML, JSON-LD, N3,
    TriG and N-Quads are read through rdflib, which the `edgecase[rdf]` extra installs
    (`pip install 'edgecase[rdf]'`); their blank nodes are named `_:b0`, `_:b1` and so on, in the
    order they come, and the triples of a dataset's named graphs are read together.

    Parameters
    ----------
    source
        The RDF file: a path, a URL, its text or its bytes, uncompressed if it's gzip, bzip2 or
        xz. A string with a line break is the text.
    format
        The file's format: `"turtle"`, `"ntriples"`, `"xml"` (RDF/XML), `"json-ld"`, `"n3"`,
        `"trig"` or `"nquads"`. If `None`, it's the one the file's extension gives (`.ttl`,
        `.nt`, `.rdf`, `.owl`, `.jsonld`, `.n3`, `.trig`, `.nq`), or else the one the text looks
        like: RDF/XML if it starts with `<?xml` or `<rdf:RDF`, JSON-LD if it starts with `{` or
        `[`, and Turtle otherwise, which reads N-Triples too.
    base
        The IRI that relative IRIs are resolved against, before the file declares a base of its
        own. If `None`, the file's URL, or the `file:` URI of its path; a relative IRI of text
        is kept as it is.

    Returns
    -------
    dict
        The file's `prefixes`, its `base` and the table of its `triples`.

    Raises
    ------
    ValueError
        If the file isn't RDF of its format, with the line of the error in Turtle and
        N-Triples, or `format` isn't one of those above.
    ImportError
        If the format is read through rdflib and rdflib isn't installed.
    FileNotFoundError
        If `source` is a path to a file that doesn't exist.

    See Also
    --------
    from_rdf : Create a graph of an RDF file's resources and the triples between them.
    to_rdf : Encode a graph as RDF.
    from_triples : Create a graph from subject, predicate, object triples.

    Examples
    --------
    A few people of *A Christmas Carol*, in Turtle, described with the FOAF vocabulary and
    properties of their own:

    ```{python}
    import edgecase as ec

    carol = '''
    @prefix : <http://example.org/carol/> .
    @prefix foaf: <http://xmlns.com/foaf/0.1/> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

    :Ghost rdfs:subClassOf :Spirit .

    :Scrooge a foaf:Person ;
        foaf:name "Ebenezer Scrooge" ;
        :employs :Cratchit ;
        :partner :Marley .

    :Marley a :Ghost ;
        foaf:name "Jacob Marley" ;
        :haunts :Scrooge .

    :Cratchit a foaf:Person ;
        foaf:name "Bob Cratchit" ;
        :wage 15 .

    :Tim a foaf:Person ;
        foaf:name "Tim Cratchit" ;
        foaf:nick "Tiny Tim"@en ;
        :child_of :Cratchit .
    '''
    rdf = ec.read_rdf(carol)

    rdf["prefixes"]
    ```

    The triples, their IRIs in full, and each literal with its datatype (`foaf:nick` has a
    language tag):

    ```{python}
    rdf["triples"].tail(5)
    ```

    N-Triples writes each triple on a line of its own, with no prefixes:

    ```{python}
    nt = '''
    <http://example.org/Fred> <http://xmlns.com/foaf/0.1/name> "Fred" .
    <http://example.org/Fred> <http://example.org/nephew_of> <http://example.org/Scrooge> .
    '''
    ec.read_rdf(nt, format="ntriples")["triples"]
    ```
    """
    return _read(source, format, base)


# --- Names ------------------------------------------------------------------------------------

# The characters that a name's local part can't have in an IRI, percent-encoded in to_rdf() and
# decoded in from_rdf()
_UNSAFE = frozenset(chr(c) for c in range(0x21)) | frozenset('<>"{}|\\^`\x7f')
_DECODE = re.compile(r"%(2[02]|3[CE]|5[CE]|60|7[BCDF]|[01][0-9A-F])")


def _encode(text: str) -> str:
    return "".join(f"%{ord(c):02X}" if c in _UNSAFE else c for c in text)


def _decode(text: str) -> str:
    return _DECODE.sub(lambda m: chr(int(m[1], 16)), text) if "%" in text else text


class _Namespaces:
    """The prefixes of the names, and an IRI from a name and a name from an IRI."""

    def __init__(self, prefixes: dict[str, str]) -> None:
        self.prefixes = prefixes
        self.longest = sorted(
            ((space, prefix) for prefix, space in prefixes.items() if space),
            key=lambda pair: -len(pair[0]),
        )
        self.names: dict[str, str] = {}
        self.unknown: list[str] = []

    def iri(self, name: str) -> str:
        """The IRI of a label: a blank node, a prefixed name, an IRI or a name in the base."""
        if name.startswith("_:"):
            return name
        head, colon, rest = name.partition(":")
        if colon and head in self.prefixes:
            return self.prefixes[head] + _encode(rest)
        if colon and _SCHEME.fullmatch(head) and not _NOT_IN_IRI.search(name):
            if head.lower() not in _SCHEMES and head not in self.unknown:
                self.unknown.append(head)
            return name
        return self.prefixes[""] + _encode(name)

    def name(self, iri: str) -> str:
        """The shortest label whose IRI is `iri`."""
        if iri.startswith("_:"):
            return iri
        found = self.names.get(iri)
        if found is not None:
            return found
        found = iri
        for space, prefix in self.longest:
            if iri.startswith(space):
                local = _decode(iri[len(space) :])
                if _encode(local) != iri[len(space) :]:
                    continue
                if prefix == "":
                    found = local if local and self.iri(local) == iri else ":" + local
                else:
                    found = f"{prefix}:{local}"
                break
        self.names[iri] = found
        return found


def _namespaces(*layers: Optional[dict]) -> _Namespaces:
    prefixes = dict(_PREFIXES)
    prefixes[""] = _BASE
    for layer in layers:
        if layer:
            prefixes.update(layer)
    return _Namespaces(prefixes)


def _check_prefixes(prefixes: Any) -> None:
    if prefixes is None:
        return
    if not isinstance(prefixes, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in prefixes.items()
    ):
        raise TypeError("prefixes= should be a dict from prefix to namespace IRI, both strings")
    for prefix in prefixes:
        if prefix and not re.fullmatch(_PN_PREFIX, prefix):
            raise ValueError(f"{prefix!r} can't be a prefix: it should be a name, such as 'ex'")


# --- Literals ---------------------------------------------------------------------------------


def _value(text: str, datatype: Optional[str]) -> Any:
    """A literal as a Python value: a number, a boolean, a date or a string."""
    if datatype in _INTEGERS and _INTEGER.fullmatch(text.strip()):
        return int(text)
    if datatype in _FLOATS and _FLOAT.fullmatch(text.strip()):
        return float(text)
    if datatype == XSD + "boolean" and text.strip() in ("true", "false", "1", "0"):
        return text.strip() in ("true", "1")
    if datatype == XSD + "date":
        try:
            return dt.date.fromisoformat(text.strip())
        except ValueError:
            return text
    if datatype == XSD + "dateTime":
        stamp = text.strip()
        if stamp.endswith("Z"):
            stamp = stamp[:-1] + "+00:00"
        try:
            return dt.datetime.fromisoformat(stamp)
        except ValueError:
            return text
    if datatype == _JSON:
        try:
            return json.loads(text)
        except ValueError:
            return text
    return text


def _literal(value: Any) -> tuple[str, str]:
    """A Python value as a literal: its lexical form and its datatype."""
    if isinstance(value, bool):
        return ("true" if value else "false"), XSD + "boolean"
    if isinstance(value, int):
        return str(value), XSD + "integer"
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN", XSD + "double"
        if math.isinf(value):
            return ("INF" if value > 0 else "-INF"), XSD + "double"
        return repr(value), XSD + "double"
    if isinstance(value, Decimal):
        return str(value), XSD + "decimal"
    if isinstance(value, dt.datetime):
        return value.isoformat(), XSD + "dateTime"
    if isinstance(value, dt.date):
        return value.isoformat(), XSD + "date"
    if isinstance(value, dt.time):
        return value.isoformat(), XSD + "time"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, default=str), _JSON
    return str(value), _STRING


# --- from_rdf() -------------------------------------------------------------------------------


def from_rdf(
    source: Union[dict, str, bytes, Path],
    format: Optional[str] = None,
    base: Optional[str] = None,
    prefixes: Optional[dict] = None,
    graph_name: Optional[str] = None,
) -> Graph:
    """
    Create a graph of an RDF file's resources and the triples between them.

    ![Read RDF](../assets/graphs/from-rdf.light.svg){.lightbox fig-alt="Before: four lines of Turtle: Scrooge employs Cratchit; Marley is a Ghost and haunts Scrooge, that line in the accent color; and Ghost is an rdfs:subClassOf Spirit, in teal. After from_rdf(), a directed graph of the resources, each labeled by its name: an employs edge from Scrooge to Cratchit, a haunts edge from Marley to Scrooge in the accent color, and an EXTENDS edge from Ghost to Spirit in teal. Marley's type, Ghost, noted under it, is an attribute of the node and not an edge." width="100%"}

    An RDF file describes resources by triples of a subject, a predicate and an object.
    `from_rdf()` reads one, as `read_rdf()` does, into a directed graph of its resources:

    - each IRI and blank node that is a subject or an object becomes a node, in the order they
      first come, labeled with its name: a prefixed name (`foaf:Person`) for an IRI in the
      namespace of a prefix, or the IRI in full for one in none.
    - each `rdf:type` triple adds its object to the subject's `type` attribute: a string, or a
      list for a subject of more than one type, as `match()` reads labels.
    - each `rdfs:subClassOf` triple becomes an `EXTENDS` edge, from the class to the more general
      one, as `supertypes()`, `subtypes()` and `concept_hierarchy()` follow them.
    - each other triple whose object is a resource becomes an edge from the subject to the
      object, with the predicate's name in `rel` (`foaf:knows`).
    - each triple whose object is a literal becomes an attribute of the subject, named by its
      predicate (`foaf:name`), and a list of the values where the subject has more than one.
      The numbers of XML Schema become an `int` (`xsd:integer` and the other integers) or a
      `float` (`xsd:decimal`, `xsd:double` and `xsd:float`), an `xsd:boolean` a `bool`, an
      `xsd:date` a `date`, an `xsd:dateTime` a `datetime` and an `rdf:JSON` literal its value;
      the other literals, and those whose text isn't of their datatype, are strings, which drop
      a language tag.

    The names use the file's prefixes and `prefixes`, and those of RDF, RDF Schema, OWL and XML
    Schema: `rdf:`, `rdfs:`, `owl:` and `xsd:`. Where two fit, the longer namespace wins. The
    empty prefix `:` (the file's, or else `urn:edgecase:`, the base namespace of `to_rdf()`)
    gives a bare name: `:Scrooge` is `Scrooge`. A name's `%20` and the other escapes of the
    characters that an IRI can't have are decoded. So `to_rdf()`, given the same prefixes,
    writes each name back as its IRI. A blank node keeps its label, as `read_rdf()` reads it
    (`_:b0`). An attribute that would be named `type` or `label`, or a `rel` that would be
    `EXTENDS`, is named `:type`, `:label` or `:EXTENDS`, to keep it apart.

    Parameters
    ----------
    source
        The RDF file: a path, a URL, its text or its bytes, as for `read_rdf()`, or the dict
        that `read_rdf()` gives.
    format
        The file's format, as for `read_rdf()`: `"turtle"`, `"ntriples"`, `"xml"`, `"json-ld"`,
        `"n3"`, `"trig"` or `"nquads"`. If `None`, the one the extension or the text gives.
    base
        The IRI that relative IRIs are resolved against, as for `read_rdf()`.
    prefixes
        Prefixes for the names, as a dict from prefix to namespace IRI, beside the file's (and
        over them, for a prefix that both have). They let the names of a format of no prefixes,
        such as N-Triples, be prefixed names.
    graph_name
        Name for the graph.

    Returns
    -------
    Graph
        A directed graph of the resources and the triples between them, built as a single step.

    Raises
    ------
    ValueError
        If the file can't be read, as `read_rdf()` raises, or a prefix of `prefixes` isn't a
        name.
    ImportError
        If the format is read through rdflib and rdflib isn't installed.

    See Also
    --------
    read_rdf : Read an RDF file, as a table of its triples and its prefixes.
    to_rdf : Encode a graph as RDF.
    from_obo : Create a graph of an OBO ontology's terms and the relationships between them.
    from_triples : Create a graph from subject, predicate, object triples.

    Examples
    --------
    A few people of *A Christmas Carol*, in Turtle, described with the FOAF vocabulary and
    properties of their own, in the namespace of the empty prefix:

    ```{python}
    import edgecase as ec

    carol = '''
    @prefix : <http://example.org/carol/> .
    @prefix foaf: <http://xmlns.com/foaf/0.1/> .
    @prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

    :Ghost rdfs:subClassOf :Spirit .

    :Scrooge a foaf:Person ;
        foaf:name "Ebenezer Scrooge" ;
        :employs :Cratchit ;
        :partner :Marley .

    :Marley a :Ghost ;
        foaf:name "Jacob Marley" ;
        :haunts :Scrooge .

    :Cratchit a foaf:Person ;
        foaf:name "Bob Cratchit" ;
        :wage 15 .

    :Tim a foaf:Person ;
        foaf:name "Tim Cratchit" ;
        foaf:nick "Tiny Tim"@en ;
        :child_of :Cratchit .
    '''
    g = ec.from_rdf(carol)

    g.get_edge_df(labels=True)
    ```

    The names of the empty prefix are bare, and those of `foaf:` prefixed. The `rdf:type` of
    each is its `type`, and the literals are its attributes, `:wage` an integer:

    ```{python}
    g.get_node_df()
    ```

    The `type` and `rel` are a Cypher query's labels and relationship types:

    ```{python}
    g.match(
        "MATCH (boss)-[:employs]->(clerk:`foaf:Person`) "
        "RETURN boss.`foaf:name` AS boss, clerk.`foaf:name` AS clerk"
    )
    ```

    The `rdfs:subClassOf` triple is an `EXTENDS` edge, which `supertypes()` follows:

    ```{python}
    g.supertypes("Ghost")
    ```

    N-Triples has no prefixes, so its names are IRIs in full, unless `prefixes` gives some:

    ```{python}
    nt = '''
    <http://example.org/Fred> <http://xmlns.com/foaf/0.1/name> "Fred" .
    <http://example.org/Fred> <http://example.org/nephew_of> <http://example.org/Scrooge> .
    '''
    prefixes = {"": "http://example.org/", "foaf": "http://xmlns.com/foaf/0.1/"}

    ec.from_rdf(nt, prefixes=prefixes).get_edge_df(labels=True)
    ```
    """
    _check_prefixes(prefixes)
    if isinstance(source, dict):
        if not isinstance(source.get("triples"), pl.DataFrame):
            raise TypeError("source= as a dict should be what read_rdf() gives, with 'triples'")
        document = source
    else:
        document = _read(source, format, base)
    names = _namespaces(document.get("prefixes"), prefixes)
    order: dict[str, int] = {}
    attrs: dict[str, dict[str, Any]] = {}
    edges: list[tuple[str, str, Optional[float], dict]] = []

    def node(iri: str) -> str:
        key = names.name(iri)
        if key not in order:
            order[key] = len(order)
            attrs[key] = {}
        return key

    def add(key: str, name: str, value: Any) -> None:
        found = attrs[key]
        if name not in found:
            found[name] = value
        elif isinstance(found[name], _Values):
            found[name].append(value)
        else:
            found[name] = _Values([found[name], value])

    for subject, predicate, obj, datatype, _ in document["triples"].iter_rows():
        key = node(subject)
        if datatype is None and predicate == _TYPE:
            add(key, "type", names.name(obj))
        elif datatype is None:
            target = node(obj)
            rel = "EXTENDS" if predicate == _SUBCLASS else names.name(predicate)
            if rel == "EXTENDS" and predicate != _SUBCLASS:
                rel = ":EXTENDS"
            edges.append((key, target, None, {"rel": rel}))
        else:
            name = names.name(predicate)
            if name in ("type", "label"):
                name = ":" + name
            add(key, name, _value(obj, datatype))
    nodes = [
        (key, key, {name: list(v) if isinstance(v, _Values) else v for name, v in found.items()})
        for key, found in attrs.items()
    ]
    return _build_graph(
        nodes,
        edges,
        directed=True,
        weighted=False,
        graph_name=graph_name,
        code=_code("from_rdf", source),
    )


class _Values(list):
    """An attribute's values, where a predicate has more than one for a subject."""


# --- to_rdf() ---------------------------------------------------------------------------------


def _triples_of(
    graph: Graph, names: _Namespaces, default_rel: str
) -> tuple[list[_Triple], list[str], list[str]]:
    """The graph's triples, with the edge attributes left out and the nodes with no triple."""
    nodes = _nodes_of(graph)
    subject: dict[int, str] = {}
    taken = {label for _, label, _ in nodes if label is not None}
    for nid, label, _ in nodes:
        if label is None or (label.startswith("_:") and not re.fullmatch(_BLANK, label)):
            blank = f"_:n{nid}"
            while blank in taken:
                blank = f"_:n{blank[3:]}_"
            taken.add(blank)
            subject[nid] = blank
        else:
            subject[nid] = names.iri(label)

    def predicate_of(name: str) -> str:
        # A predicate is never a blank node, so one named like a blank node is under the base
        iri = names.iri(name)
        return names.prefixes[""] + name if iri.startswith("_:") else iri

    out: dict[str, list[_Triple]] = {subject[nid]: [] for nid, _, _ in nodes}
    for nid, _, found in nodes:
        triples = out[subject[nid]]
        types = labels_of(found.get("type"))
        if types is not None:
            del found["type"]
            for kind in types:
                triples.append((subject[nid], _TYPE, names.iri(kind), None, None))
        for key, value in found.items():
            predicate = predicate_of(str(key))
            for item in value if isinstance(value, list) else [value]:
                if item is None:
                    continue
                text, datatype = _literal(item)
                triples.append((subject[nid], predicate, text, datatype, None))
    dropped: dict[str, None] = {}
    targets = set()
    weighted = graph.is_weighted()
    for source, target, weight, found in _edges_of(graph):
        rel = found.pop("rel", None)
        if weighted and weight is not None:
            dropped["weight"] = None
        for key, value in found.items():
            if value is not None:
                dropped[key] = None
        rel = default_rel if rel is None else str(rel)
        predicate = _SUBCLASS if rel == "EXTENDS" else predicate_of(rel)
        out[subject[source]].append((subject[source], predicate, subject[target], None, None))
        targets.add(subject[target])
    lonely = [s for s, triples in out.items() if not triples and s not in targets]
    return [t for triples in out.values() for t in triples], list(dropped), lonely


_WRITTEN = {
    **{c: f"\\u{c:04X}" for c in [*range(0x20), 0x7F]},
    **{ord(k): f"\\{v}" for k, v in zip('\b\t\n\f\r"\\', 'btnfr"\\')},
}


def _string(text: str) -> str:
    return '"' + text.translate(_WRITTEN) + '"'


def _write_ntriples(triples: list[_Triple]) -> list[str]:
    def term(value: str) -> str:
        return value if value.startswith("_:") else f"<{value}>"

    lines = []
    for subject, predicate, obj, datatype, _ in triples:
        if datatype is None:
            written = term(obj)
        elif datatype == _STRING:
            written = _string(obj)
        else:
            written = f"{_string(obj)}^^<{datatype}>"
        lines.append(f"{term(subject)} <{predicate}> {written} .")
    return lines


_LOCAL = re.compile(
    f"(?:(?:[{_PN_CHARS_U}:0-9]|%[0-9A-Fa-f]{{2}})"
    f"(?:(?:[{_PN_CHARS}.:]|%[0-9A-Fa-f]{{2}})*(?:[{_PN_CHARS}:]|%[0-9A-Fa-f]{{2}}))?)?"
)


def _write_turtle(triples: list[_Triple], names: _Namespaces) -> list[str]:
    used: dict[str, None] = {}

    def term(value: str) -> str:
        if value.startswith("_:"):
            return value
        for space, prefix in names.longest:
            if value.startswith(space) and _LOCAL.fullmatch(value[len(space) :]):
                used[prefix] = None
                return f"{prefix}:{value[len(space) :]}"
        return f"<{value}>"

    def literal(text: str, datatype: str) -> str:
        if datatype == _STRING:
            return _string(text)
        if datatype == XSD + "integer" and _INTEGER.fullmatch(text):
            return text
        if datatype == XSD + "boolean" and text in ("true", "false"):
            return text
        return f"{_string(text)}^^{term(datatype)}"

    blocks: list[str] = []
    k = 0
    while k < len(triples):
        subject = triples[k][0]
        end = k
        while end < len(triples) and triples[end][0] == subject:
            end += 1
        parts: list[str] = []
        for subject_, predicate, obj, datatype, _ in triples[k:end]:
            verb = "a" if predicate == _TYPE and datatype is None else term(predicate)
            written = term(obj) if datatype is None else literal(obj, datatype)
            if parts and parts[-1][0] == verb:
                parts[-1][1].append(written)
            else:
                parts.append((verb, [written]))
        lines = [f"{term(subject)} " + f"{parts[0][0]} {', '.join(parts[0][1])}"]
        lines += [f"    {verb} {', '.join(objects)}" for verb, objects in parts[1:]]
        blocks.append(" ;\n".join(lines) + " .")
        k = end
    header = [f"@prefix {p}: <{names.prefixes[p]}> ." for p in names.prefixes if p in used]
    body = "\n\n".join(blocks).split("\n") if blocks else []
    return header + ([""] if header and blocks else []) + body


def to_rdf(
    graph: Graph,
    filepath: Union[str, Path, None] = None,
    format: Optional[str] = None,
    prefixes: Optional[dict] = None,
    base: str = _BASE,
    default_rel: str = "RELATED_TO",
) -> str:
    """
    Encode a graph as RDF: Turtle by default, or N-Triples, or another format through rdflib.

    ![Write RDF](../assets/graphs/to-rdf.light.svg){.lightbox fig-alt="Before: a directed graph of three people: an employs edge from Scrooge to Bob Cratchit, in the accent color, and a nephew_of edge from Fred to Scrooge; Bob Cratchit has a wage of 15. After to_rdf(), the Turtle of its triples, each label a name under the empty prefix, urn:edgecase:, with the space in Bob Cratchit percent-encoded: Scrooge employs Bob%20Cratchit, in the accent color; Bob%20Cratchit has a wage of 15; and Fred is the nephew_of Scrooge." width="100%"}

    `to_rdf()` writes a graph's nodes as resources and its edges and attributes as triples, the
    reverse of `from_rdf()`:

    - each node becomes a resource, named by the IRI of its label: a prefixed name
      (`foaf:Person`) of `prefixes`, or of `rdf:`, `rdfs:`, `owl:` and `xsd:`, is expanded to
      its namespace and the rest; an IRI (`https://schema.org/Person`) is kept as it is; a blank
      node's label (`_:b0`) is kept, and a node of no label is a blank node; and any other
      label is put in the namespace `base`, as the empty prefix's name: `Scrooge` is
      `urn:edgecase:Scrooge`. The characters that an IRI can't have, such as spaces, are
      percent-encoded (`%20`).
    - a node's `type` (a string, or a list of strings) becomes an `rdf:type` triple of each,
      to the resource of that name.
    - each edge becomes a triple from its source to its target, with the predicate that its
      `rel` names, `default_rel` for an edge of none, and `rdfs:subClassOf` for `EXTENDS`.
      An undirected graph's edges are written from source to target.
    - each other attribute becomes a triple of a literal, with the predicate its name names, and
      one of each value of a list. A `bool` becomes an `xsd:boolean`, an `int` an `xsd:integer`,
      a `float` an `xsd:double`, a `date` an `xsd:date`, a `datetime` an `xsd:dateTime`, a
      `dict` (or a list in a list) an `rdf:JSON` literal and any other value a string; a `None`
      is left out.

    A triple has no attributes of its own, so an edge's attributes and weights are left out,
    with a warning, as is a node of no `type`, attributes or edges, which makes no triple.

    The Turtle groups each subject's triples, `a` for `rdf:type`, and writes a name in the
    namespace of a prefix as a prefixed name, declaring the prefixes it uses, `base` as the
    empty prefix. `from_rdf()` of it gives the graph back, given the same `prefixes` for a
    format of none (N-Triples, N-Quads and JSON-LD): RDF has no order, and a list of one value
    comes back as the value. RDF/XML, JSON-LD, N3, TriG and N-Quads are written through rdflib,
    which the `edgecase[rdf]` extra installs.

    Parameters
    ----------
    graph
        The graph to encode.
    filepath
        If given, the RDF is also written to this file.
    format
        The format: `"turtle"`, `"ntriples"`, `"xml"` (RDF/XML), `"json-ld"`, `"n3"`, `"trig"` or
        `"nquads"`. If `None`, the one the extension of `filepath` gives, or else Turtle.
    prefixes
        Prefixes for the labels, as a dict from prefix to namespace IRI: a label `GO:0006915`
        with `{"GO": "http://purl.obolibrary.org/obo/GO_"}` is the IRI
        `http://purl.obolibrary.org/obo/GO_0006915`. The `prefixes` that `read_rdf()` gives
        write the names `from_rdf()` gave back as their IRIs. An empty prefix `""` is `base`.
    base
        The namespace of the labels that aren't IRIs or prefixed names, and of the predicates
        of the `rel` and attribute names that aren't.
    default_rel
        The predicate's name for the edges of no `rel`.

    Returns
    -------
    str
        The RDF.

    Raises
    ------
    ValueError
        If `format` isn't one of those above, `base` isn't an absolute IRI, or a prefix of
        `prefixes` isn't a name.
    ImportError
        If the format is written through rdflib and rdflib isn't installed.

    Warns
    -----
    UserWarning
        If an edge has attributes or a weight, or a node makes no triple, which are left out,
        or a label has a prefix that `prefixes` doesn't give and isn't of a common scheme of
        IRIs (`http:`, `urn:` and the like), so it's written as an IRI of that scheme.

    See Also
    --------
    from_rdf : Create a graph of an RDF file's resources and the triples between them.
    read_rdf : Read an RDF file, as a table of its triples and its prefixes.
    to_cypher : Encode a graph as a Cypher `CREATE` statement.

    Examples
    --------
    Any graph can be written. Its labels, `rel` values and attribute names are put in the base
    namespace, `urn:edgecase:`, as the empty prefix's names:

    ```{python}
    import edgecase as ec

    carol = (
        ec.Graph()
        .add_node(label="Scrooge", type="Miser")
        .add_node(label="Bob Cratchit", type="Clerk", wage=15)
        .add_edge("Scrooge", "Bob Cratchit", rel="employs")
    )

    print(ec.to_rdf(carol))
    ```

    `from_rdf()` reads it back, the space in `Bob%20Cratchit` decoded:

    ```{python}
    ec.from_rdf(ec.to_rdf(carol)).get_node_df()
    ```

    `prefixes` expands the prefixed labels of an ontology, such as these terms of the Gene
    Ontology, whose `EXTENDS` edges become `rdfs:subClassOf`:

    ```{python}
    obo = '''
    ontology: cell_death

    [Term]
    id: GO:0012501
    name: programmed cell death

    [Term]
    id: GO:0006915
    name: apoptotic process
    is_a: GO:0012501 ! programmed cell death

    [Term]
    id: GO:0097194
    name: execution phase of apoptosis
    relationship: part_of GO:0006915 ! apoptotic process
    '''
    go = ec.from_obo(obo)
    turtle = ec.to_rdf(go, prefixes={"GO": "http://purl.obolibrary.org/obo/GO_"})

    print(turtle)
    ```

    The Turtle declares the prefix, so `from_rdf()` names the terms by it again:

    ```{python}
    ec.from_rdf(turtle).get_edge_df(labels=True)
    ```

    N-Triples writes each triple on a line of its own, in full:

    ```{python}
    print(ec.to_rdf(carol, format="ntriples"))
    ```
    """
    if not isinstance(graph, Graph):
        raise TypeError(f"graph= should be a Graph, not {type(graph).__name__}")
    _check_prefixes(prefixes)
    if not isinstance(base, str) or not _ABSOLUTE.match(base) or _NOT_IN_IRI.search(base):
        raise ValueError(f"base= should be an absolute IRI, such as 'urn:edgecase:', not {base!r}")
    if not isinstance(default_rel, str) or not default_rel:
        raise ValueError(f"default_rel= should be a non-empty string, not {default_rel!r}")
    format = _format(format, filepath) if format is not None or filepath is not None else "turtle"
    names = _namespaces({"": base}, prefixes)
    triples, dropped, lonely = _triples_of(graph, names, default_rel)
    if names.unknown:
        warnings.warn(
            f"Labels with the prefix {names.unknown[0] + ':'!r}, which prefixes= doesn't give, "
            "are written as IRIs of that scheme; give its namespace in prefixes= to expand them",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    if dropped:
        warnings.warn(
            f"RDF triples have no attributes, so the edges' {', '.join(map(repr, dropped))} "
            f"{'is' if len(dropped) == 1 else 'are'} left out",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    if lonely:
        count = len(lonely)
        warnings.warn(
            f"{count} node{'s' if count != 1 else ''} with no type, attributes or edges (such as "
            f"{lonely[0]!r}) {'make' if count != 1 else 'makes'} no triple, and "
            f"{'are' if count != 1 else 'is'} left out",
            UserWarning,
            stacklevel=user_stacklevel(),
        )
    if format == "ntriples":
        return _write_text(_write_ntriples(triples), filepath)
    if format == "turtle":
        return _write_text(_write_turtle(triples, names), filepath)
    rdflib = _rdflib(format)
    store = rdflib.Dataset() if format in ("trig", "nquads") else rdflib.Graph()
    store.namespace_manager = rdflib.namespace.NamespaceManager(store, bind_namespaces="none")
    store.parse(data="\n".join(_write_ntriples(triples)), format="nt")
    for prefix, space in names.prefixes.items():
        store.bind(prefix, space)
    text = store.serialize(format=format)
    if filepath is not None:
        Path(filepath).write_text(text, encoding="utf-8")
    return text


check_module(__name__)
