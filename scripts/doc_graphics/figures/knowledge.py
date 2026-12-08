"""Knowledge-graph readers: extraction output → graph (`transform`).

from_triples() and from_graph_documents() build on the upserts, so their
figures are drawn as the upserts' are and sit in the mutation family. The
left panel is what a language model wrote out (a table of triples, or two
GraphDocument cards), the right panel the graph read from it, with every
edge carrying its `rel` and the names set beside the nodes. What the reader
merges is `accent` on both sides: the repeated triple's two rows and its one
edge, or the entity both documents found and its combined `text_unit_ids`.
"""

from core import Box, Scene, figure, place, transform

from figures.similarity import _name

UNIT = 80  # the mutation family's density

# from_triples: four characters, and the EMPLOYS triple found twice
TRIPLES = [
    ("Scrooge", "EMPLOYS", "Bob"),
    ("Bob", "FATHER_OF", "Tim"),
    ("Marley", "HAUNTS", "Scrooge"),
    ("Scrooge", "EMPLOYS", "Bob"),
    ("Scrooge", "HELPS", "Tim"),
]
CAROL = {"Marley": (0, 0), "Scrooge": (1.6, 0), "Tim": (0, 1.3), "Bob": (1.6, 1.3)}
CAROL_NAMES = {"Marley": "w", "Scrooge": "e", "Tim": "w", "Bob": "e"}


@figure("from_triples", "mutation", "Read triples",
        "Before: a table of five subject, predicate, object triples: Scrooge EMPLOYS Bob, Bob "
        "FATHER_OF Tim, Marley HAUNTS Scrooge, Scrooge EMPLOYS Bob again and Scrooge HELPS "
        "Tim, with the two EMPLOYS rows in the accent color. After from_triples(), a directed "
        "graph of the four characters with an edge for each relationship, labeled with its "
        "predicate. The repeated triple makes one edge, Scrooge EMPLOYS Bob, drawn in the "
        "accent color.")
def from_triples(s: Scene) -> None:
    import edgecase as ec

    g = ec.from_triples(TRIPLES)
    got = [(a, b, rel) for _, a, b, rel in g.get_edge_df(labels=True).iter_rows()]
    assert got == [(a, b, rel) for a, rel, b in (TRIPLES[i] for i in (0, 1, 2, 4))]

    left, right = transform(s, "triples", "ec.from_triples(triples)")
    repeat = {i + 1 for i, t in enumerate(TRIPLES) if TRIPLES.count(t) > 1}
    rows = [["subject", "predicate", "object"], *[list(t) for t in TRIPLES]]
    s.table_centered(left, rows, [70, 86, 70],
                     highlight={(i, j): "accent" for i in repeat for j in range(3)})
    s.graph(place(CAROL, right, unit=UNIT),
            [(a, b, {"weight": rel, **({"style": "accent"} if rel == "EMPLOYS" else {})})
             for a, b, rel in got], directed=True, labels=False)
    for k, where in CAROL_NAMES.items():
        _name(s, k, k, where)


# from_graph_documents: two chunks of the book, each read into a GraphDocument
DOCS = [
    ("c1", [("Scrooge", "Person"), ("Bob", "Person")], [("Scrooge", "Bob", "EMPLOYS")]),
    ("c2", [("Marley", "Ghost"), ("Scrooge", "Person")], [("Marley", "Scrooge", "HAUNTS")]),
]
CHAIN = {"Marley": (0, 0), "Scrooge": (1.6, 0), "Bob": (3.2, 0)}


@figure("from_graph_documents", "mutation", "Read GraphDocuments",
        "Before: two cards, the GraphDocuments a language model wrote for chunks c1 and c2 of "
        "a book. c1 holds the nodes Scrooge and Bob, both of type Person, and the relationship "
        "Scrooge EMPLOYS Bob; c2 holds Marley, of type Ghost, and Scrooge again, with Marley "
        "HAUNTS Scrooge. After from_graph_documents(), a directed chain Marley HAUNTS Scrooge "
        "EMPLOYS Bob, each node named with its type, the Ghost in a second color, and tagged "
        "with the chunks it was found in: Marley c2, Bob c1, and Scrooge, found in both and "
        "drawn in the accent color, c1, c2.")
def from_graph_documents(s: Scene) -> None:
    import edgecase as ec

    docs = [
        {
            "nodes": [{"id": n, "type": t} for n, t in nodes],
            "relationships": [{"source": a, "target": b, "type": r} for a, b, r in rels],
            "source": {"page_content": "", "metadata": {"id": doc}},
        }
        for doc, nodes, rels in DOCS
    ]
    g = ec.from_graph_documents(docs)
    found = {k: g.get_node(k).attributes for k in CHAIN}
    assert found == {
        "Marley": {"type": "Ghost", "text_unit_ids": ["c2"]},
        "Scrooge": {"type": "Person", "text_unit_ids": ["c1", "c2"]},
        "Bob": {"type": "Person", "text_unit_ids": ["c1"]},
    }
    edges = [(a, b, rel) for _, a, b, rel, _ in g.get_edge_df(labels=True).iter_rows()]
    assert edges == [("Scrooge", "Bob", "EMPLOYS"), ("Marley", "Scrooge", "HAUNTS")]

    left, right = transform(s, "documents", "ec.from_graph_documents(documents)")
    h = (left.h - 8) / 2
    for i, (doc, nodes, rels) in enumerate(DOCS):
        box = Box(left.x0, left.y0 + i * (h + 8), left.x1, left.y0 + i * (h + 8) + h)
        lines = [f"nodes  {', '.join(f'{n}:{t}' for n, t in nodes)}",
                 *[f"rels   {a} {r} {b}" for a, b, r in rels]]
        s.card_centered(box, lines, title=f"GraphDocument {doc}", w=300)
    s.graph(place(CHAIN, right, unit=UNIT),
            [(a, b, {"weight": rel}) for a, b, rel in edges], directed=True, labels=False,
            styles={"Scrooge": "accent", "Marley": "g2"})
    for k, attrs in found.items():
        color = "accent" if k == "Scrooge" else "ink"
        _name(s, k, f"{k}:{attrs['type']}", "n", color)
        s.badge(k, ", ".join(attrs["text_unit_ids"]), where="s", color=color)
