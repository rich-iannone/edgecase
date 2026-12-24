"""OBO ontologies → graph (`transform`).

from_obo() goes from a term's stanza in a file of the Gene Ontology to the
directed graph of the terms, each labeled with its ID. The stanza's `is_a`
line, and the EXTENDS edge it becomes, are `g2`; its `relationship` line, and
the part_of edge, are `accent`. The term is `soft`, and only its two edges are
labeled; the other EXTENDS edges, from the terms of the file's other stanzas,
point left or up to the more general term.
"""

from core import Scene, figure, place, transform

from figures.ossie import UNIT, _named
from figures.similarity import _name

CELL_DEATH = """\
ontology: cell_death
default-namespace: biological_process

[Term]
id: GO:0009987
name: cellular process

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
is_a: GO:0012501 ! programmed cell death

[Term]
id: GO:0097194
name: execution phase of apoptosis
is_a: GO:0009987 ! cellular process
relationship: part_of GO:0006915 ! apoptotic process
"""

TERMS = {"GO:0009987": (0, 0), "GO:0008219": (1.3, 0), "GO:0012501": (2.6, 0),
         "GO:0097194": (0.65, 1.2), "GO:0006915": (2.6, 1.2)}
TERM_NAMES = {"GO:0009987": "n", "GO:0008219": "n", "GO:0012501": "n", "GO:0097194": "s",
              "GO:0006915": "s"}
REL = {"EXTENDS": "g2", "part_of": "accent"}


@figure("from_obo", "mutation", "Read an OBO ontology",
        "Before: the stanza of one term in a file of the Gene Ontology: its id, GO:0097194, its "
        "name, execution phase of apoptosis, an is_a line to GO:0009987 in teal and a "
        "relationship line, part_of GO:0006915, in the accent color. After from_obo(), a "
        "directed graph of the file's terms, each labeled with its ID: GO:0008219 extends "
        "GO:0009987, GO:0012501 extends GO:0008219 and GO:0006915 extends GO:0012501, and "
        "GO:0097194 has an EXTENDS edge to GO:0009987 in teal and a part_of edge to GO:0006915 "
        "in the accent color.")
def from_obo(s: Scene) -> None:
    import edgecase as ec

    g = ec.from_obo(CELL_DEATH)
    edges = g.get_edge_df(labels=True).select("source", "target", "rel").rows()
    assert sorted(edges) == sorted([
        ("GO:0008219", "GO:0009987", "EXTENDS"), ("GO:0012501", "GO:0008219", "EXTENDS"),
        ("GO:0006915", "GO:0012501", "EXTENDS"), ("GO:0097194", "GO:0009987", "EXTENDS"),
        ("GO:0097194", "GO:0006915", "part_of")])
    term = g.get_node("GO:0097194").attributes
    assert term["name"] == "execution phase of apoptosis"
    assert term["type"] == ["Concept", "EntityType"]

    left, right = transform(s, "go.obo", "ec.from_obo(path)")
    s.card_centered(left, ["[Term]", "id: GO:0097194", "name: execution phase of apoptosis",
                           ("is_a: GO:0009987", REL["EXTENDS"]),
                           ("relationship: part_of GO:0006915", REL["part_of"])])
    s.graph(place(TERMS, _named(right), unit=UNIT),
            [(a, b, {"style": REL[rel], "weight": rel} if a == "GO:0097194" else {})
             for a, b, rel in edges], directed=True, labels=False,
            styles={"GO:0097194": "soft"})
    for k, where in TERM_NAMES.items():
        _name(s, k, k, where)
