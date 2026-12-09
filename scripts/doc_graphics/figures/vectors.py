"""Node vectors: giving nodes vectors, reading them back as a table, searching them, and
joining the nodes whose vectors are nearest.

Every figure draws four people from *A Christmas Carol* with two-number vectors (a real
embedding has hundreds, but two fit in a pill). The nodes are set out in a row in the order of
their vectors' directions, Scrooge's lowest and Tim's highest, so the nearest by cosine are
next to each other and every edge drawn joins neighbors. Each name is set above its node and
its vector in a pill below.

set_node_vectors() (`transform`, in the mutation family) goes from the matrix, one row per
node in ID order, to the graph with a vector on each node; the first row and the node it goes
to are `accent`. get_node_vectors() (`compute`, data family) returns the table of id, label
and vector, with Marley, who has no vector, `muted` and left out, as the data family draws a
missing attribute. vector_search() (`compute`, querying) searches from Tim, `soft` as a query
is, and the two nearest are `accent`, as in the table of scores. add_knn_edges()
(`transform`, similarity) joins each person to the nearest other: the new SIMILAR_TO edges,
with their scores, are `accent`; Bob and Tim, already joined, get no second edge.
"""

from core import Scene, compute, figure, place, transform

from figures.similarity import _name

UNIT = 88

ROW = {"Scrooge": (0, 0), "Marley": (1, 0), "Bob": (2, 0), "Tim": (3, 0)}
VECTORS = {"Scrooge": [1, 0.2], "Marley": [0.8, 0.6], "Bob": [0.5, 0.9], "Tim": [0.1, 1]}


def _show(vector) -> str:
    return "[" + ", ".join(f"{x:g}" for x in vector) + "]"


def _carol(without=()):
    import edgecase as ec

    g = ec.Graph().add_nodes(list(ROW))
    g.set_node_vectors("embedding", {k: v for k, v in VECTORS.items() if k not in without})
    return g


def _draw(s: Scene, box, *, edges=(), styles=None, vectors=VECTORS, accent=(), prefix=""):
    """The row in `box`: names above, vectors in pills below (none where `vectors` has
    none); names and pills in `accent` for the nodes in `accent`."""
    s.graph(place(ROW, box, unit=UNIT), edges, styles=styles or {}, labels=False,
            prefix=prefix)
    for k in ROW:
        color = "accent" if k in accent else "ink"
        _name(s, prefix + k, k, "n", color)
        if k in vectors:
            s.badge(prefix + k, _show(vectors[k]), where="s", color=color)


@figure("set_node_vectors", "mutation", "Give nodes vectors",
        "Before: a matrix of four rows of two numbers each, 1 0.2, 0.8 0.6, 0.5 0.9 and 0.1 1, "
        "with the first row in the accent color. After set_node_vectors(), four people from A "
        "Christmas Carol in a row, Scrooge, Marley, Bob and Tim, each with one row of the "
        "matrix as its vector, in a pill below it. The rows go to the nodes in the order of "
        "their IDs, so the first row is Scrooge's, and Scrooge is in the accent color.")
def set_node_vectors(s: Scene) -> None:
    g = _carol()
    got = {k: g.get_node(k).attributes["embedding"].tolist() for k in ROW}
    assert got == VECTORS
    assert [g.get_label_from_id(i) for i in sorted(g.get_node_ids())] == list(ROW)

    left, right = transform(s, "vectors", 'g.set_node_vectors("embedding", vectors)')
    rows = [[f"{x:g}" for x in v] for v in VECTORS.values()]
    s.table_centered(left, rows, [44, 44], header=False,
                     highlight={(0, 0): "accent", (0, 1): "accent"})
    _draw(s, right, styles={"Scrooge": "accent"}, accent={"Scrooge"})


@figure("get_node_vectors", "data", "Get node vectors",
        "Four people from A Christmas Carol in a row, Scrooge, Marley, Bob and Tim, each with "
        "a two-number vector in a pill below it, except Marley, who has none and is faded. "
        "get_node_vectors() returns a table with the columns id, label and embedding, one row "
        "for each node with a vector, in ID order: 1 Scrooge [1, 0.2], 3 Bob [0.5, 0.9] and 4 "
        "Tim [0.1, 1]. Marley is left out.")
def get_node_vectors(s: Scene) -> None:
    table = _carol(without=("Marley",)).get_node_vectors("embedding")
    rows = [(i, label, [round(x, 6) for x in v]) for i, label, v in table.iter_rows()]
    assert rows == [(i, k, VECTORS[k]) for i, k in ((1, "Scrooge"), (3, "Bob"), (4, "Tim"))]

    left, right = compute(s, "g", 'g.get_node_vectors("embedding")')
    _draw(s, left, styles={"Marley": "muted"},
          vectors={k: v for k, v in VECTORS.items() if k != "Marley"})
    s.table_centered(right, [["id", "label", "embedding"],
                             *[[str(i), k, _show(v)] for i, k, v in rows]], [36, 70, 92])


@figure("vector_search", "querying", "Search by vector",
        "Four people from A Christmas Carol in a row, Scrooge, Marley, Bob and Tim, in the "
        "order of their two-number vectors' directions, each vector in a pill below its node. "
        "vector_search() from Tim, the query, drawn in a light accent stroke, with k equal to "
        "2 returns a table of the two nodes whose vectors are nearest Tim's by cosine "
        "similarity, best first: Bob at 0.918 and Marley at 0.677, both in the accent color. "
        "Tim himself is left out.")
def vector_search(s: Scene) -> None:
    found = _carol().vector_search("Tim", "embedding", k=2)
    rows = [(label, f"{score:.3f}") for label, score in found.select("label", "score").rows()]
    assert rows == [("Bob", "0.918"), ("Marley", "0.677")]

    left, right = compute(s, "g", 'g.vector_search("Tim", "embedding", k=2)')
    near = {label for label, _ in rows}
    _draw(s, left, styles={"Tim": "soft", **dict.fromkeys(near, "accent")}, accent=near)
    s.table_centered(right, [["label", "score"], *[list(r) for r in rows]], [70, 60],
                     highlight={(i, j): "accent" for i in (1, 2) for j in (0, 1)})


@figure("add_knn_edges", "similarity", "Join the nearest nodes",
        "Before: four people from A Christmas Carol in a row, Scrooge, Marley, Bob and Tim, "
        "each with a two-number vector in a pill below it, and one edge, joining Bob and Tim. "
        "After add_knn_edges() with k equal to 1, each person is joined to the one whose "
        "vector is nearest by cosine similarity, and each new edge, in the accent color, has "
        "that similarity as its weight: Scrooge and Marley 0.90, and Marley and Bob 0.91. Bob "
        "and Tim are each other's nearest, but they're already joined, so they get no second "
        "edge.")
def add_knn_edges(s: Scene) -> None:
    g = _carol()
    g.add_edge("Bob", "Tim")
    g.add_knn_edges("embedding", k=1)
    edges = g.get_edge_df(labels=True).select("source", "target", "weight").rows()
    added = [(a, b, f"{w:.2f}") for a, b, w in edges[1:]]
    assert added == [("Scrooge", "Marley", "0.90"), ("Marley", "Bob", "0.91")]

    left, right = transform(s, "g", 'g.add_knn_edges("embedding", k=1)')
    _draw(s, left, edges=[("Bob", "Tim")], prefix="l.")
    _draw(s, right, edges=[("Bob", "Tim"),
                           *[(a, b, {"weight": w, "style": "accent"}) for a, b, w in added]],
          prefix="r.")
