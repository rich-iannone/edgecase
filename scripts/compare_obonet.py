"""Check `read_obo()` and `from_obo()` against obonet, on whole ontologies.

Run it by hand, with obonet installed beside edgecase (it isn't a dependency of either the
package or its tests):

    python scripts/compare_obonet.py [file-or-url ...]

With no arguments it reads the Gene Ontology and the Human Phenotype Ontology from their PURLs.
For each file it compares the two graphs' nodes, their edges (obonet's `is_a` key is EdgeCase's
`EXTENDS` rel) and each node's tags. obonet keeps a tag's values as the text of the file, with
its escapes, so they are unescaped and parsed here before the comparison; where `read_obo()`
gives the parts of a value (a definition's text, a synonym's text and scope), those parts are
compared.
"""

from __future__ import annotations

import re
import sys
import tempfile
import urllib.request
from collections import Counter
from pathlib import Path

import edgecase as ec
import obonet

SOURCES = [
    "http://purl.obolibrary.org/obo/go.obo",
    "http://purl.obolibrary.org/obo/hp.obo",
]

_ESCAPE = re.compile(r"\\(.)", re.S)
_QUOTED = re.compile(r'"((?:[^"\\]|\\.)*)"\s*(.*)', re.S)


def unescape(text: str) -> str:
    return _ESCAPE.sub(lambda m: {"n": "\n", "W": " ", "t": "\t"}.get(m[1], m[1]), text)


def words(text: str) -> list[str]:
    return [unescape(w) for w in re.findall(r"(?:[^\s\\]|\\.)+", text)]


def from_obonet(tag: str, raw: str):
    """A tag's value from obonet's text of it, in the form `read_obo()` gives it, or the part
    of that form compared."""
    if tag == "def":
        m = _QUOTED.match(raw)
        return unescape(m[1])
    if tag == "synonym":
        m = _QUOTED.match(raw)
        rest = words(m[2].split("[", 1)[0])
        return (
            unescape(m[1]),
            rest[0] if rest and rest[0] in ("EXACT", "BROAD", "NARROW", "RELATED") else "RELATED",
        )
    if tag == "xref":
        return words(raw)[0]
    if tag == "property_value":
        m = re.match(r"(\S+)\s+(.*)", raw)
        q = _QUOTED.match(m[2])
        return (m[1], unescape(q[1]) if q else words(m[2])[0])
    if tag == "intersection_of":
        parts = words(raw)
        return (None, parts[0]) if len(parts) == 1 else tuple(parts)
    if tag == "is_obsolete":
        return raw == "true"
    return unescape(raw)


def ours(tag: str, value):
    if tag == "def":
        return value["text"]
    if tag == "synonym":
        return (value["text"], value["scope"])
    if tag == "xref":
        return value["id"]
    if tag == "property_value":
        return (value["property"], value["value"])
    if tag == "intersection_of":
        return (value["relationship"], value["term"])
    return value


def compare(source: str) -> None:
    theirs = obonet.read_obo(source)
    graph = ec.from_obo(source)

    label = graph.get_label_from_id
    nodes = set(theirs.nodes)
    labels = {label(n) for n in graph.get_node_ids(limit=None)}
    edges_theirs = Counter(
        (s, t, "EXTENDS" if k == "is_a" else k) for s, t, k in theirs.edges(keys=True)
    )
    edges_ours = Counter(
        (row["source"], row["target"], row["rel"])
        for row in graph.get_edge_df(labels=True).iter_rows(named=True)
    )
    differences: Counter = Counter()
    examples: dict[str, tuple] = {}
    for node, data in theirs.nodes(data=True):
        if node not in labels:
            continue
        attrs = graph.get_node(node).attributes or {}
        for tag, raw in data.items():
            if tag in ("is_a", "relationship"):
                continue
            values = raw if isinstance(raw, list) else [raw]
            mine = attrs.get(tag)
            mine = mine if isinstance(mine, list) else [mine]
            expected = [from_obonet(tag, v) for v in values]
            got = [ours(tag, v) for v in mine]
            if expected != got:
                differences[tag] += 1
                examples.setdefault(tag, (node, expected[:3], got[:3]))
        for tag in attrs:
            if tag not in data and tag not in ("type", "namespace", "qualifiers"):
                differences[f"{tag} (only ours)"] += 1
                examples.setdefault(f"{tag} (only ours)", (node, attrs[tag]))

    print(f"{source}")
    print(
        f"  nodes: obonet {len(nodes):,}, from_obo() {len(labels):,}, the same: {nodes == labels}"
    )
    print(
        f"  edges: obonet {sum(edges_theirs.values()):,}, from_obo() "
        f"{sum(edges_ours.values()):,}, the same: {edges_theirs == edges_ours}"
    )
    for rel, count in sorted(Counter(r for _, _, r in edges_ours.elements()).items()):
        print(f"    {rel}: {count:,}")
    if differences:
        print("  tags that differ, by the nodes they differ on:")
        for tag, count in differences.most_common():
            print(f"    {tag}: {count:,}  e.g. {examples[tag]}")
    else:
        print("  tags: the same on every node")


def main(sources: list[str]) -> None:
    with tempfile.TemporaryDirectory() as directory:
        for source in sources:
            if re.match(r"(?i)https?://", source):
                path = Path(directory) / source.rsplit("/", 1)[-1]
                urllib.request.urlretrieve(source, path)
                source = str(path)
            compare(source)


if __name__ == "__main__":
    main(sys.argv[1:] or SOURCES)
