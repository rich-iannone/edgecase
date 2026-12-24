"""
OBO ontologies: reading the flat file format of the Gene Ontology, the Human Phenotype Ontology
and the other OBO Foundry ontologies, and making a graph of their terms.

An OBO file is a header, then stanzas: `[Term]`, `[Typedef]` (a relationship type, such as
`part_of`) and `[Instance]`, each a list of `tag: value` lines. `read_obo()` reads one into a dict
of its header and its stanzas, with each tag's value parsed as the OBO 1.4 specification gives
it: a definition as its text and its cross-references, a synonym as its text, scope, type and
cross-references, and so on. `from_obo()` makes a graph of the terms, as `from_ossie()` does of
an ontology's concepts: a node for each term, an `EXTENDS` edge for each `is_a` and an edge for
each `relationship`, which `supertypes()`, `subtypes()`, `concept_hierarchy()` and
`audit_ontology()` follow.
"""

from __future__ import annotations

import bz2
import gzip
import lzma
import re
import warnings
from pathlib import Path
from typing import Any, Optional, Union
from urllib.request import urlopen

from edgecase._arguments import check_module, user_stacklevel
from edgecase.graph import Graph
from edgecase.io import _build_graph, _code

__all__ = ["read_obo", "from_obo"]

# The tags a header or a stanza has at most once, by the OBO 1.4 specification; every other
# tag's values are read into a list
_ONCE = {
    "id",
    "is_anonymous",
    "name",
    "namespace",
    "def",
    "comment",
    "is_obsolete",
    "builtin",
    "created_by",
    "creation_date",
}
_SINGULAR = {
    "header": {
        "format-version",
        "data-version",
        "version",
        "date",
        "saved-by",
        "auto-generated-by",
        "default-namespace",
        "ontology",
        "default-relationship-id-prefix",
        "namespace-id-rule",
    },
    "Term": _ONCE,
    "Typedef": _ONCE
    | {
        "domain",
        "range",
        "is_anti_symmetric",
        "is_cyclic",
        "is_reflexive",
        "is_symmetric",
        "is_transitive",
        "is_functional",
        "is_inverse_functional",
        "is_metadata_tag",
        "is_class_level",
    },
    "Instance": _ONCE | {"instance_of"},
}
_STANZAS = {"Term": "terms", "Typedef": "typedefs", "Instance": "instances"}

_BOOLEAN = {
    "is_anonymous",
    "is_obsolete",
    "builtin",
    "is_anti_symmetric",
    "is_cyclic",
    "is_reflexive",
    "is_symmetric",
    "is_transitive",
    "is_functional",
    "is_inverse_functional",
    "is_metadata_tag",
    "is_class_level",
}

_SCOPES = ("EXACT", "BROAD", "NARROW", "RELATED")

# The synonym and cross-reference tags of OBO 1.0, read as `synonym` and `xref`
_LEGACY = {
    "exact_synonym": ("synonym", "EXACT"),
    "broad_synonym": ("synonym", "BROAD"),
    "narrow_synonym": ("synonym", "NARROW"),
    "related_synonym": ("synonym", "RELATED"),
    "xref_analog": ("xref", None),
    "xref_unk": ("xref", None),
}

_ESCAPES = {"n": "\n", "W": " ", "t": "\t"}
_ESCAPE = re.compile(r"\\(.)", re.S)

# The characters that end a value (an unescaped `!` outside quotes begins a comment) or that
# open and close its trailing modifiers
_SPECIAL = re.compile(r'\\.?|["!{}]', re.S)

# A quoted string, a bracketed list of cross-references, or a word
_TOKEN = re.compile(
    r'\s*(?:"((?:[^"\\]|\\.)*)"|\[((?:[^\]\\"]|\\.|"(?:[^"\\]|\\.)*")*)\]|((?:[^\s\\"\[]|\\.)+))',
    re.S,
)
_ITEM = re.compile(r'(?:[^,"\\]|\\.|"(?:[^"\\]|\\.)*")+', re.S)
_QUALIFIER = re.compile(r'\s*([^\s=,"]+)\s*=\s*(?:"((?:[^"\\]|\\.)*)"|([^,"]*?))\s*(?:,|$)', re.S)

_COMPRESSED = (
    (b"\x1f\x8b", gzip.decompress),
    (b"BZh", bz2.decompress),
    (b"\xfd7zXZ\x00", lzma.decompress),
)


def _unescape(text: str) -> str:
    if "\\" not in text:
        return text
    return _ESCAPE.sub(lambda m: _ESCAPES.get(m[1], m[1]), text)


def _split(rest: str) -> tuple[str, Optional[dict[str, list[str]]]]:
    """A tag's value, still escaped, without its comment, and its trailing modifiers."""
    if "\\" not in rest and '"' not in rest and "{" not in rest:
        bang = rest.find("!")
        return (rest if bang < 0 else rest[:bang]).strip(), None
    quoted = False
    depth = 0
    start = 0
    group = None
    end = len(rest)
    for m in _SPECIAL.finditer(rest):
        c = m[0]
        if c[0] == "\\":
            continue
        if c == '"':
            quoted = not quoted
        elif quoted:
            continue
        elif c == "!":
            end = m.start()
            break
        elif c == "{":
            if not depth:
                start = m.start()
            depth += 1
        elif depth:
            depth -= 1
            if not depth:
                group = (start, m.end())
    value = rest[:end].rstrip()
    if group and group[1] == len(value) and group[0] and value[group[0] - 1].isspace():
        qualifiers = _qualifiers(value[group[0] + 1 : group[1] - 1])
        if qualifiers is not None:
            return value[: group[0]].strip(), qualifiers
    return value.strip(), None


def _qualifiers(text: str) -> Optional[dict[str, list[str]]]:
    """The `name=value` pairs of trailing modifiers, each name's values in a list, or `None` if
    the text isn't a list of them."""
    out: dict[str, list[str]] = {}
    position = 0
    text = text.strip()
    while position < len(text):
        m = _QUALIFIER.match(text, position)
        if not m or m.end() == position:
            return None
        value = m[2] if m[2] is not None else m[3]
        out.setdefault(m[1], []).append(_unescape(value))
        position = m.end()
    return out or None


def _tokens(value: str, number: int, tag: str) -> list[tuple[str, Any]]:
    """The quoted strings (`"q"`), cross-reference lists (`"list"`, of their IDs) and words
    (`"w"`) of a value."""
    out: list[tuple[str, Any]] = []
    position = 0
    while position < len(value):
        m = _TOKEN.match(value, position)
        if not m:
            if value[position:].strip():
                raise ValueError(f"Line {number}: can't read the {tag} value {value!r}")
            break
        if m[1] is not None:
            out.append(("q", _unescape(m[1])))
        elif m[2] is not None:
            items = (item.strip() for item in _ITEM.findall(m[2]))
            out.append(("list", [_xref_id(item) for item in items if item]))
        else:
            out.append(("w", _unescape(m[3])))
        position = m.end()
    return out


def _xref_id(item: str) -> str:
    """The ID of a cross-reference in a list, without its description."""
    m = _TOKEN.match(item)
    return _unescape(m[3] if m and m[3] else item)


def _shape(tokens: list[tuple[str, Any]]) -> str:
    return " ".join(kind for kind, _ in tokens)


def _value(tag: str, value: str, number: int, scope: Optional[str] = None) -> Any:
    """A tag's value as `read_obo()` gives it."""
    if tag in _BOOLEAN:
        if value not in ("true", "false"):
            raise ValueError(f"Line {number}: {tag} is true or false, not {value!r}")
        return value == "true"
    parse = _PARSERS.get(tag)
    if parse is None:
        return _unescape(value)
    tokens = _tokens(value, number, tag)
    parsed = parse(tokens, scope) if tag == "synonym" else parse(tokens)
    if parsed is None:
        raise ValueError(f"Line {number}: can't read the {tag} value {value!r}")
    return parsed


def _definition(tokens: list) -> Optional[dict]:
    if _shape(tokens) in ("q", "q list"):
        return {"text": tokens[0][1], "xrefs": tokens[1][1] if len(tokens) > 1 else []}
    return None


def _synonym(tokens: list, scope: Optional[str]) -> Optional[dict]:
    if not tokens or tokens[0][0] != "q":
        return None
    xrefs = tokens.pop()[1] if len(tokens) > 1 and tokens[-1][0] == "list" else []
    words = [text for kind, text in tokens[1:] if kind == "w"]
    if len(words) < len(tokens) - 1:
        return None
    if scope is None and words and words[0] in _SCOPES:
        scope = words.pop(0)
    if len(words) > 1:
        return None
    return {
        "text": tokens[0][1],
        "scope": scope or "RELATED",
        "type": words[0] if words else None,
        "xrefs": xrefs,
    }


def _xref(tokens: list) -> Optional[dict]:
    if _shape(tokens) in ("w", "w q"):
        return {"id": tokens[0][1], "description": tokens[1][1] if len(tokens) > 1 else None}
    return None


def _property_value(tokens: list) -> Optional[dict]:
    if _shape(tokens) in ("w q", "w q w", "w w", "w w w"):
        return {
            "property": tokens[0][1],
            "value": tokens[1][1],
            "datatype": tokens[2][1] if len(tokens) > 2 else None,
        }
    return None


def _relationship(tokens: list) -> Optional[dict]:
    if _shape(tokens) == "w w":
        return {"type": tokens[0][1], "target": tokens[1][1]}
    return None


def _intersection(tokens: list) -> Optional[dict]:
    if _shape(tokens) == "w":
        return {"relationship": None, "term": tokens[0][1]}
    if _shape(tokens) == "w w":
        return {"relationship": tokens[0][1], "term": tokens[1][1]}
    return None


def _chain(tokens: list) -> Optional[list]:
    if _shape(tokens) == "w w":
        return [tokens[0][1], tokens[1][1]]
    return None


def _subsetdef(tokens: list) -> Optional[dict]:
    if _shape(tokens) == "w q":
        return {"name": tokens[0][1], "description": tokens[1][1]}
    return None


def _synonymtypedef(tokens: list) -> Optional[dict]:
    if _shape(tokens) in ("w q", "w q w"):
        return {
            "name": tokens[0][1],
            "description": tokens[1][1],
            "scope": tokens[2][1] if len(tokens) > 2 else None,
        }
    return None


def _idspace(tokens: list) -> Optional[dict]:
    if _shape(tokens) in ("w w", "w w q"):
        return {
            "prefix": tokens[0][1],
            "uri": tokens[1][1],
            "description": tokens[2][1] if len(tokens) > 2 else None,
        }
    return None


_PARSERS = {
    "def": _definition,
    "synonym": _synonym,
    "xref": _xref,
    "property_value": _property_value,
    "relationship": _relationship,
    "intersection_of": _intersection,
    "holds_over_chain": _chain,
    "equivalent_to_chain": _chain,
    "subsetdef": _subsetdef,
    "synonymtypedef": _synonymtypedef,
    "idspace": _idspace,
}


def _text(source: Union[str, bytes, Path], kind: str = "an OBO file") -> str:
    """The text of an OBO file (or another `kind` of file), from a path, a URL, the text itself
    or its bytes, uncompressed if it's gzip, bzip2 or xz."""
    if isinstance(source, str) and "\n" in source:
        return source.removeprefix("\ufeff")
    if isinstance(source, bytes):
        data = source
    elif isinstance(source, str) and re.match(r"(?i)(?:https?|ftp|file)://", source):
        with urlopen(source) as response:
            data = response.read()
    elif isinstance(source, (str, Path)):
        data = Path(source).read_bytes()
    else:
        raise TypeError(
            f"source must be a path, a URL or the text of {kind}, not {type(source).__name__}"
        )
    for magic, decompress in _COMPRESSED:
        if data.startswith(magic):
            data = decompress(data)
            break
    return data.decode("utf-8-sig")


def read_obo(source: Union[str, bytes, Path]) -> dict:
    """
    Read an OBO file: its header and its term, relationship type and instance stanzas.

    OBO is the flat file format of the Gene Ontology (GO), the Human Phenotype Ontology (HPO)
    and the other ontologies of the OBO Foundry. A file is a header, then stanzas, each a list
    of `tag: value` lines: a `[Term]` for each term, a `[Typedef]` for each relationship type
    (`part_of`, say) and an `[Instance]` for each instance. `read_obo()` reads one, as the OBO
    1.4 specification gives it, into a dict of four keys:

    - `header`: the header's tags, as a dict.
    - `terms`, `typedefs` and `instances`: a list of dicts, one for each stanza, in file order.

    Each dict maps a tag to its value: a single value for a tag that the specification allows
    once (`id`, `name`, `namespace`, `def`, `comment`, `is_obsolete` and others), otherwise a
    list of the tag's values, in file order. A value is a string unless its tag gives it parts,
    which are read into a dict:

    - `def`: `text` and `xrefs`, the list of cross-reference IDs that support it.
    - `synonym`: `text`, `scope` (`EXACT`, `BROAD`, `NARROW` or `RELATED`, the default),
      `type` (a `synonymtypedef` of the header, or `None`) and `xrefs`. The OBO 1.0 tags
      `exact_synonym`, `broad_synonym`, `narrow_synonym` and `related_synonym` are read as
      `synonym`, with their scope, and `xref_analog` and `xref_unk` as `xref`.
    - `xref`: `id` and `description` (or `None`).
    - `property_value`: `property`, `value` and `datatype` (`xsd:string`, say, or `None` for a
      value that's an ID).
    - `relationship`: `type` (a `[Typedef]`'s `id`) and `target`, the ID of the term it relates
      the stanza's to.
    - `intersection_of`: `relationship` (or `None`, for the genus) and `term`.
    - `holds_over_chain` and `equivalent_to_chain`: the two relationship types, as a list.
    - in the header, `subsetdef` (`name` and `description`), `synonymtypedef` (`name`,
      `description` and `scope`) and `idspace` (`prefix`, `uri` and `description`).

    The `is_*` tags and `builtin` are read as `True` or `False`. Escapes are read as the
    characters they stand for (`\\n` as a new line, `\\"` as a quote, `\\!` as an exclamation
    mark), and comments (`! ...`, as after an `is_a` ID) are left out. A value's trailing
    modifiers, such as the `{xref="PMID:3972225"}` that cites the source of an `is_a`, are kept
    in its stanza's `qualifiers`, a list of dicts: the `tag`, the `value` they qualify, and the
    `qualifiers` themselves, each name with a list of its values. A cross-reference's
    description, given in a list of them, is left out. A stanza of another kind than the three
    is left out, with a warning.

    Parameters
    ----------
    source
        The OBO file: a path to it, a URL (`http://`, `https://`, `ftp://` or `file://`), its
        text (a string with a new line in it) or its bytes. A file compressed with gzip, bzip2
        or xz (`go.obo.gz`, say) is read uncompressed.

    Returns
    -------
    dict
        The `header`, `terms`, `typedefs` and `instances` of the file.

    Raises
    ------
    ValueError
        If a line isn't a `tag: value` line, a value can't be read for its tag, a tag that the
        specification allows once is given twice, or a stanza has no `id`.
    FileNotFoundError
        If `source` is a path to a file that doesn't exist.

    See Also
    --------
    from_obo : Create a graph of an OBO ontology's terms.
    read_ossie : Read an Apache Ossie semantic model, ontology or mapping.

    Examples
    --------
    A few terms of the Gene Ontology, about the death of cells:

    ```{python}
    import edgecase as ec

    obo = '''
    format-version: 1.4
    ontology: cell_death
    default-namespace: biological_process
    synonymtypedef: systematic_synonym "Systematic synonym" EXACT

    [Term]
    id: GO:0008219
    name: cell death
    synonym: "necrosis" RELATED []

    [Term]
    id: GO:0012501
    name: programmed cell death
    synonym: "PCD" RELATED []
    synonym: "regulated cell death" BROAD []
    is_a: GO:0008219 ! cell death

    [Term]
    id: GO:0006915
    name: apoptotic process
    def: "A programmed cell death that the cell carries out from within." [Wikipedia:Apoptosis]
    alt_id: GO:0006917
    synonym: "apoptosis" NARROW []
    is_a: GO:0012501 ! programmed cell death

    [Term]
    id: GO:0097194
    name: execution phase of apoptosis
    relationship: part_of GO:0006915 ! apoptotic process

    [Term]
    id: GO:0070265
    name: obsolete necrotic cell death
    is_obsolete: true

    [Typedef]
    id: part_of
    name: part of
    is_transitive: true
    '''
    document = ec.read_obo(obo)

    document["header"]
    ```

    Each term is a dict of its tags, its definition and its synonyms read into their parts:

    ```{python}
    document["terms"][2]
    ```

    The relationship types are in `typedefs`:

    ```{python}
    document["typedefs"]
    ```
    """
    text = _text(source)
    document: dict[str, Any] = {"header": {}, "terms": [], "typedefs": [], "instances": []}
    stanza: Optional[dict] = document["header"]
    kind = "header"
    qualifiers: list[dict] = []
    begun = 0

    def close() -> None:
        if stanza is None:
            return
        if kind != "header" and "id" not in stanza:
            raise ValueError(f"Line {begun}: the [{kind}] stanza that starts here has no id")
        if qualifiers:
            stanza["qualifiers"] = list(qualifiers)

    lines = text.splitlines()
    number = 0
    while number < len(lines):
        line = lines[number]
        number += 1
        at = number
        # A line that ends with an unescaped backslash goes on in the next one
        while (
            line.endswith("\\") and (len(line) - len(line.rstrip("\\"))) % 2 and number < len(lines)
        ):
            line = line[:-1] + lines[number]
            number += 1
        line = line.strip()
        if not line or line[0] == "!":
            continue
        if line[0] == "[":
            close()
            name = line[1:].split("]", 1)[0].strip()
            begun = at
            qualifiers = []
            if name in _STANZAS:
                kind = name
                stanza = {}
                document[_STANZAS[name]].append(stanza)
            else:
                stanza = None
                warnings.warn(
                    f"Line {at}: a [{name}] stanza isn't one of OBO's [Term], [Typedef] or "
                    f"[Instance], so it's left out",
                    stacklevel=user_stacklevel(),
                )
            continue
        if stanza is None:
            continue
        tag, colon, rest = line.partition(":")
        tag = tag.strip()
        if not colon or not tag:
            raise ValueError(f"Line {at}: {line!r} isn't a `tag: value` line")
        tag, scope = _LEGACY.get(tag, (tag, None))
        raw, qualified = _split(rest)
        value = _value(tag, raw, at, scope)
        if tag in _SINGULAR[kind]:
            if tag in stanza:
                where = "the header" if kind == "header" else f"the [{kind}] {stanza.get('id')}"
                raise ValueError(f"Line {at}: {where} has a second {tag}, which OBO allows once")
            stanza[tag] = value
        else:
            stanza.setdefault(tag, []).append(value)
        if qualified:
            qualifiers.append({"tag": tag, "value": value, "qualifiers": qualified})
    close()
    return document


def from_obo(
    source: Union[dict, str, bytes, Path],
    graph_name: Optional[str] = None,
    obsolete: bool = False,
) -> Graph:
    """
    Create a graph of an OBO ontology's terms and the relationships between them.

    ![Read an OBO ontology](../assets/graphs/from-obo.light.svg){.lightbox fig-alt="Before: the stanza of one term in a file of the Gene Ontology: its id, GO:0097194, its name, execution phase of apoptosis, an is_a line to GO:0009987 in teal and a relationship line, part_of GO:0006915, in the accent color. After from_obo(), a directed graph of the file's terms, each labeled with its ID: GO:0008219 extends GO:0009987, GO:0012501 extends GO:0008219 and GO:0006915 extends GO:0012501, and GO:0097194 has an EXTENDS edge to GO:0009987 in teal and a part_of edge to GO:0006915 in the accent color." width="100%"}

    The terms of an ontology such as the Gene Ontology (GO) or the Human Phenotype Ontology
    (HPO) make a graph: each term `is_a` more general one, apoptosis a programmed cell death,
    and some are related to others by relationship types, such as `part_of`. `from_obo()` reads
    an OBO file, as `read_obo()` does, into a directed graph of its terms, built as `from_ossie()`
    builds one of an ontology's concepts:

    - each term becomes a node, labeled with its ID (`GO:0006915`), of type
      `["Concept", "EntityType"]`, with its other tags as attributes, as `read_obo()` reads
      them: `name`, `namespace` (the header's `default-namespace` for a term without one),
      `def`, `synonym`, `xref`, `alt_id`, `subset`, `intersection_of` and the rest.
    - each `is_a` becomes an `EXTENDS` edge, from the term to the more general one.
    - each `relationship` becomes an edge from the term to its target, with the relationship
      type in `rel`: `part_of`, `regulates`.

    So the labels are in `type` and the relationship types in `rel`, as `match()` reads them,
    and `supertypes()`, `subtypes()`, `concept_hierarchy()` and `audit_ontology()` follow the
    `EXTENDS` edges. Of the audit's findings, `redundant_extends` and `island` are the ones that
    fit an OBO ontology, which has no `identify_by` and whose terms narrow the relationships of
    their supertypes: `audit_ontology(kinds=["redundant_extends", "island"])` looks for those
    alone. An edge's trailing modifiers are its `qualifiers` attribute, and a term's other ones
    its node's. An edge to a term that the file doesn't have (one of another ontology, or an
    obsolete one left out) leads to a node of that ID with only its `type`.

    An obsolete term (`is_obsolete: true`) is left out, unless `obsolete` is `True`. The header,
    the relationship types (`[Typedef]`) and the instances aren't the graph's; `read_obo()`
    gives them.

    Parameters
    ----------
    source
        The OBO file: a path, a URL, its text or its bytes, as for `read_obo()`, or the dict
        that `read_obo()` gives.
    graph_name
        Name for the graph. If `None`, the header's `ontology`.
    obsolete
        Whether to keep the obsolete terms, as nodes with `is_obsolete` set to `True`.

    Returns
    -------
    Graph
        A directed graph of the terms and the relationships between them, built as a single
        step.

    Raises
    ------
    ValueError
        If the file can't be read, as `read_obo()` raises, or two terms have the same ID.
    FileNotFoundError
        If `source` is a path to a file that doesn't exist.

    See Also
    --------
    read_obo : Read an OBO file, as a dict of its header and stanzas.
    from_ossie : Create a graph of an Apache Ossie ontology's concepts.
    from_triples : Create a graph from subject, predicate, object triples.
    match : Find the matches of a Cypher `MATCH` pattern, as a table.

    Examples
    --------
    A few terms of the Gene Ontology, about the death of cells:

    ```{python}
    import edgecase as ec

    obo = '''
    format-version: 1.4
    ontology: cell_death
    default-namespace: biological_process

    [Term]
    id: GO:0008150
    name: biological_process

    [Term]
    id: GO:0009987
    name: cellular process
    is_a: GO:0008150 ! biological_process

    [Term]
    id: GO:0008219
    name: cell death
    is_a: GO:0009987 ! cellular process

    [Term]
    id: GO:0012501
    name: programmed cell death
    is_a: GO:0008219 ! cell death

    [Term]
    id: GO:0006915
    name: apoptotic process
    synonym: "apoptosis" NARROW []
    is_a: GO:0012501 ! programmed cell death

    [Term]
    id: GO:0097300
    name: programmed necrotic cell death
    is_a: GO:0012501 ! programmed cell death

    [Term]
    id: GO:0097194
    name: execution phase of apoptosis
    is_a: GO:0009987 ! cellular process
    relationship: part_of GO:0006915 ! apoptotic process

    [Term]
    id: GO:0070265
    name: obsolete necrotic cell death
    is_obsolete: true
    '''
    go = ec.from_obo(obo)

    go.get_edge_df(labels=True)
    ```

    The obsolete term is left out. Each term keeps its tags, its namespace the header's
    default:

    ```{python}
    go.get_node("GO:0006915").attributes
    ```

    The `EXTENDS` edges make the hierarchy of the terms, from the most general:

    ```{python}
    names = go.get_node_df().select("label", "name")
    (
        go.concept_hierarchy()
        .join(names, left_on="concept", right_on="label")
        .select("concept", "name", "depth", "parents")
    )
    ```

    The terms that apoptosis is, nearest first, by the `is_a` edges:

    ```{python}
    go.supertypes("GO:0006915")
    ```

    The names, through `match()`, of the processes that are a part of another:

    ```{python}
    go.match(
        "MATCH (part)-[:part_of]->(whole) RETURN part.name AS part, whole.name AS whole"
    )
    ```

    With `obsolete=True`, the obsolete term is kept, marked by its `is_obsolete`:

    ```{python}
    ec.from_obo(obo, obsolete=True).get_node("GO:0070265").attributes
    ```
    """
    document = source if isinstance(source, dict) else read_obo(source)
    header = document.get("header", {})
    default = header.get("default-namespace")
    concept = ["Concept", "EntityType"]
    nodes: list[tuple[Any, Optional[str], dict]] = []
    edges: list[tuple[Any, Any, Optional[float], dict]] = []
    terms: set[str] = set()
    for term in document.get("terms", []):
        if term.get("is_obsolete") and not obsolete:
            continue
        name = term["id"]
        if name in terms:
            raise ValueError(f"Two [Term] stanzas have the ID {name!r}")
        terms.add(name)
        qualifiers = term.get("qualifiers", [])

        def qualified(tag: str, value: Any) -> Optional[dict]:
            return next(
                (q["qualifiers"] for q in qualifiers if q["tag"] == tag and q["value"] == value),
                None,
            )

        for parent in term.get("is_a", []):
            edges.append(
                (name, parent, None, {"rel": "EXTENDS", "qualifiers": qualified("is_a", parent)})
            )
        for relationship in term.get("relationship", []):
            edges.append(
                (
                    name,
                    relationship["target"],
                    None,
                    {
                        "rel": relationship["type"],
                        "qualifiers": qualified("relationship", relationship),
                    },
                )
            )
        attrs: dict[str, Any] = {"type": concept}
        for key, value in term.items():
            if key == "qualifiers":
                kept = [q for q in value if q["tag"] not in ("is_a", "relationship")]
                if kept:
                    attrs["qualifiers"] = kept
            elif key not in ("id", "is_a", "relationship"):
                attrs[key] = value
        if default is not None and "namespace" not in attrs:
            attrs["namespace"] = default
        nodes.append((name, name, attrs))
    for edge in edges:
        if edge[1] not in terms:
            terms.add(edge[1])
            nodes.append((edge[1], edge[1], {"type": concept}))
    return _build_graph(
        nodes,
        edges,
        directed=True,
        weighted=False,
        graph_name=header.get("ontology") if graph_name is None else graph_name,
        code=_code("from_obo", source),
    )


check_module(__name__)
