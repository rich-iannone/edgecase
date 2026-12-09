"""Retrieval: finding the nodes a question names, and gathering the part of the graph around
them.

Both figures draw people from *A Christmas Carol*, with each name set just outside its node,
as the vectors figures do, since the names are too long for the circles.

find_nodes() (`compute`, querying) finds "marley" in the labels: the two nodes whose labels
contain it, and their names, are `accent`, and the table scores each by the share of its label
the text covers, so Jacob Marley comes before the firm of Scrooge & Marley. retrieve()
(`compute`, querying) gathers the nodes within two hops of Bob, the seed, `soft` as a query is,
with a budget of four nodes: the three kept besides Bob, and the edges among them, are
`accent`. Fred, two hops away like Marley but with fewer relationships, is left out, and Belle
is three hops away. The table gives the nodes kept, ranked, with their scores and reasons.
"""

from core import Scene, compute, figure, place

from figures.similarity import _name

UNIT = 88


@figure("find_nodes", "querying", "Find nodes by name",
        "Four nodes from A Christmas Carol: Ebenezer Scrooge, the firm of Scrooge & Marley, "
        "and Jacob Marley in a row, joined to the firm in the middle, and Bob Cratchit below "
        "the firm, also joined to it. find_nodes() with the text marley returns a table of the "
        "two nodes whose labels contain it, best first, both in the accent color: Jacob Marley "
        "at 0.500 and Scrooge & Marley at 0.375. The score is the share of the label that the "
        "text covers.")
def find_nodes(s: Scene) -> None:
    import edgecase as ec

    names = ["Ebenezer Scrooge", "Scrooge & Marley", "Jacob Marley", "Bob Cratchit"]
    firm = names[1]
    g = ec.Graph().add_edges([(n, firm) for n in names if n != firm], auto_create_nodes=True)
    found = g.find_nodes("marley")
    rows = [(label, f"{score:.3f}") for label, score in found.select("label", "score").rows()]
    assert rows == [("Jacob Marley", "0.500"), ("Scrooge & Marley", "0.375")]

    left, right = compute(s, "g", 'g.find_nodes("marley")')
    pos = {names[0]: (0, 0), firm: (1.6, 0), names[2]: (3.2, 0), names[3]: (1.6, 1)}
    near = {label for label, _ in rows}
    s.graph(place(pos, left, unit=UNIT), [(n, firm) for n in names if n != firm],
            styles=dict.fromkeys(near, "accent"), labels=False)
    for name in names:
        _name(s, name, name, "s" if name == names[3] else "n",
              "accent" if name in near else "ink")
    s.table_centered(right, [["label", "score"], *[list(r) for r in rows]], [124, 60],
                     highlight={(i, j): "accent" for i in (1, 2) for j in (0, 1)})


@figure("retrieve", "querying", "Gather the graph around some nodes",
        "Six people from A Christmas Carol: Tim, Bob and Scrooge in a row, then Marley and "
        "Fred, both joined to Scrooge, and Belle, joined to Marley. retrieve() from Bob, the "
        "seed, drawn in a light accent stroke, with a budget of four nodes, gathers the nodes "
        "within two hops of him and keeps the best four: Bob, then Scrooge and Tim, one hop "
        "away, then Marley, two hops away. They and the edges among them are in the accent "
        "color, and the table ranks them with their scores and reasons: Bob 1 seed, Scrooge "
        "0.5 1 hop, Tim 0.5 1 hop, Marley 0.33 2 hops. Fred, also two hops away but with "
        "fewer relationships than Marley, is left out, and Belle is three hops away.")
def retrieve(s: Scene) -> None:
    import edgecase as ec

    edges = [("Tim", "Bob"), ("Bob", "Scrooge"), ("Scrooge", "Marley"), ("Scrooge", "Fred"),
             ("Marley", "Belle")]
    g = ec.Graph().add_edges(edges, auto_create_nodes=True)
    found = g.retrieve("Bob", max_nodes=4)
    rows = [(label, f"{score:.2g}", reason)
            for label, score, reason in found.nodes.select("label", "score", "reason").rows()]
    assert rows == [("Bob", "1", "seed"), ("Scrooge", "0.5", "1 hop"), ("Tim", "0.5", "1 hop"),
                    ("Marley", "0.33", "2 hops")]
    assert [g.get_label_from_id(n) for n in found.dropped_nodes] == ["Fred"]
    kept = {label for label, _, _ in rows}

    left, right = compute(s, "g", 'g.retrieve("Bob", max_nodes=4)')
    pos = {"Tim": (0, 0), "Bob": (1, 0), "Scrooge": (2, 0), "Marley": (3, -0.5),
           "Fred": (3, 0.5), "Belle": (4, -0.5)}
    styles = {**dict.fromkeys(kept, "accent"), "Bob": "soft"}
    s.graph(place(pos, left, unit=UNIT),
            [(a, b, {"style": "accent"} if a in kept and b in kept else {}) for a, b in edges],
            styles=styles, labels=False)
    for name in pos:
        _name(s, name, name, "s" if name == "Fred" else "n",
              "accent" if name in kept else "ink")
    s.table_centered(right, [["label", "score", "reason"], *[list(r) for r in rows]],
                     [70, 50, 64])
