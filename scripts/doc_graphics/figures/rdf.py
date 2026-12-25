"""RDF → graph and graph → RDF (`transform`).

from_rdf() goes from a few triples of Turtle about A Christmas Carol to the
directed graph of its resources, each labeled by its name under the file's
empty prefix. The `rdfs:subClassOf` triple, and the EXTENDS edge it becomes,
are `g2`; the `:haunts` triple, and the edge of that name, are `accent`. Marley's
`a :Ghost` is the node's type, not an edge, noted under it.

to_rdf() goes the other way, from a graph of any labels to the Turtle of its
triples, each label a name under the empty prefix of `urn:edgecase:`; the
space in "Bob Cratchit" is percent-encoded. The employs edge and its triple are
`accent`, and Bob Cratchit's wage, a node attribute noted under it, becomes a
literal.
"""

from core import SIZE_NOTE, Scene, figure, place, transform

from figures.ossie import UNIT, _named
from figures.similarity import _name

CAROL = """\
@prefix : <http://example.org/carol/> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .

:Scrooge :employs :Cratchit .
:Marley a :Ghost ;
    :haunts :Scrooge .
:Ghost rdfs:subClassOf :Spirit .
"""

PEOPLE = {"Marley": (0, 0), "Scrooge": (1.3, 0), "Cratchit": (2.6, 0), "Ghost": (0.65, 1.2),
          "Spirit": (1.95, 1.2)}
REL = {"EXTENDS": "g2", "haunts": "accent"}


@figure("from_rdf", "mutation", "Read RDF",
        "Before: four lines of Turtle: Scrooge employs Cratchit; Marley is a Ghost and haunts "
        "Scrooge, that line in the accent color; and Ghost is an rdfs:subClassOf Spirit, in "
        "teal. After from_rdf(), a directed graph of the resources, each labeled by its name: "
        "an employs edge from Scrooge to Cratchit, a haunts edge from Marley to Scrooge in the "
        "accent color, and an EXTENDS edge from Ghost to Spirit in teal. Marley's type, Ghost, "
        "noted under it, is an attribute of the node and not an edge.")
def from_rdf(s: Scene) -> None:
    import edgecase as ec

    g = ec.from_rdf(CAROL)
    edges = g.get_edge_df(labels=True).select("source", "target", "rel").rows()
    assert sorted(edges) == [("Ghost", "Spirit", "EXTENDS"), ("Marley", "Scrooge", "haunts"),
                             ("Scrooge", "Cratchit", "employs")]
    assert g.get_node("Marley").attributes == {"type": "Ghost"}

    left, right = transform(s, "carol.ttl", "ec.from_rdf(path)")
    s.card_centered(left, [":Scrooge :employs :Cratchit .", ":Marley a :Ghost ;",
                           ("    :haunts :Scrooge .", REL["haunts"]),
                           (":Ghost rdfs:subClassOf :Spirit .", REL["EXTENDS"])])
    s.graph(place(PEOPLE, _named(right), unit=UNIT),
            [(a, b, {"weight": rel, **({"style": REL[rel]} if rel in REL else {})})
             for a, b, rel in edges], directed=True, labels=False)
    for k, (_, y) in PEOPLE.items():
        _name(s, k, k, "n" if y == 0 else "s")
    _note(s, "Marley", "type: Ghost")


def _note(s: Scene, node_id: str, text: str) -> None:
    """A node's attribute, set under its circle."""
    n = s.nodes[node_id]
    s.text(n.x, n.y + n.r + 14, text, size=SIZE_NOTE, opacity=0.7, role="card")


CLERKS = {"Fred": (0, 0), "Scrooge": (1.6, 0), "Bob Cratchit": (3.2, 0)}


@figure("to_rdf", "mutation", "Write RDF",
        "Before: a directed graph of three people: an employs edge from Scrooge to Bob "
        "Cratchit, in the accent color, and a nephew_of edge from Fred to Scrooge; Bob "
        "Cratchit has a wage of 15. After to_rdf(), the Turtle of its triples, each label a "
        "name under the empty prefix, urn:edgecase:, with the space in Bob Cratchit "
        "percent-encoded: Scrooge employs Bob%20Cratchit, in the accent color; Bob%20Cratchit "
        "has a wage of 15; and Fred is the nephew_of Scrooge.")
def to_rdf(s: Scene) -> None:
    import edgecase as ec

    g = (
        ec.Graph()
        .add_node(label="Scrooge")
        .add_node(label="Bob Cratchit", wage=15)
        .add_node(label="Fred")
        .add_edge("Scrooge", "Bob Cratchit", rel="employs")
        .add_edge("Fred", "Scrooge", rel="nephew_of")
    )
    lines = [line for line in ec.to_rdf(g).splitlines() if line]
    assert lines == ["@prefix : <urn:edgecase:> .", ":Scrooge :employs :Bob%20Cratchit .",
                     ":Bob%20Cratchit :wage 15 .", ":Fred :nephew_of :Scrooge ."]
    edges = g.get_edge_df(labels=True).select("source", "target", "rel").rows()

    left, right = transform(s, "graph", "ec.to_rdf(graph)")
    s.graph(place(CLERKS, _named(left), unit=UNIT),
            [(a, b, {"weight": rel, **({"style": "accent"} if rel == "employs" else {})})
             for a, b, rel in edges], directed=True, labels=False)
    for k in CLERKS:
        _name(s, k, k, "n")
    _note(s, "Bob Cratchit", "wage: 15")
    s.card_centered(right, [lines[0], (lines[1], "accent"), *lines[2:]])
