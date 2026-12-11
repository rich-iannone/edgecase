"""Knowledge-graph readers and writers: extraction output ↔ graph (`transform`).

from_triples() and from_graph_documents() build on the upserts, so their
figures are drawn as the upserts' are and sit in the mutation family. The
left panel is what a language model wrote out (a table of triples, or two
GraphDocument cards), the right panel the graph read from it, with every
edge carrying its `rel` and the names set beside the nodes. What the reader
merges is `accent` on both sides: the repeated triple's two rows and its one
edge, or the entity both documents found and its combined `text_unit_ids`.

from_graphrag() and to_graphrag() go between GraphRAG's tables (entities and
relationships, side by side, each titled with its table name) and the
undirected, weighted graph they hold. The row that becomes an edge, or the
edge whose row GraphRAG ranks first, is `accent` on both sides.

save_kg() and load_kg() go between a graph in two communities (set by
cmty_leiden_hierarchical(), each drawn as a region) and the directory that
keeps it, drawn as a card listing its files with their rows. What a saved
knowledge graph keeps beyond to_parquet()'s two tables, its communities and
their reports, is `accent` on both sides.
"""

from core import SIZE_NOTE, Box, Scene, figure, place, transform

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


# from_graphrag and to_graphrag: GraphRAG's entities and relationships tables
GRAPHRAG = {"MARLEY": (0, 0), "SCROOGE": (1.6, 0), "TIM": (0, 1.3), "BOB": (1.6, 1.3)}
GRAPHRAG_NAMES = {"MARLEY": "w", "SCROOGE": "e", "TIM": "w", "BOB": "e"}
ENTITIES = [("SCROOGE", "PERSON"), ("MARLEY", "GHOST"), ("BOB", "PERSON"), ("TIM", "PERSON")]
RELATIONSHIPS = [("MARLEY", "SCROOGE", 8.0), ("SCROOGE", "BOB", 6.0), ("BOB", "TIM", 9.0)]


def _graphrag_tables():
    import polars as pl

    return {
        "entities": pl.DataFrame(ENTITIES, schema=["title", "type"], orient="row"),
        "relationships": pl.DataFrame(
            RELATIONSHIPS, schema=["source", "target", "weight"], orient="row"
        ),
    }


def _titled_tables(s: Scene, box: Box, tables: list) -> None:
    """Tables side by side, centered in `box`, each with its name above it: `(name, rows,
    col_w, highlight)` items."""
    gap = 14
    widths = [sum(col_w) for _, _, col_w, _ in tables]
    x = box.cx - (sum(widths) + gap * (len(tables) - 1)) / 2
    tallest = max(len(rows) for _, rows, _, _ in tables) * 20
    y = box.cy - tallest / 2 + 8
    for (name, rows, col_w, highlight), w in zip(tables, widths):
        s.text(x + w / 2, y - 11, name, size=SIZE_NOTE, opacity=0.6, role="card")
        s.table(x, y, rows, col_w, highlight=highlight)
        x += w + gap


def _graphrag_graph(s: Scene, box: Box, edges: list, accent: tuple) -> None:
    s.graph(place(GRAPHRAG, box, unit=UNIT),
            [(a, b, {"weight": f"{w:g}", **({"style": "accent"} if (a, b) == accent else {})})
             for a, b, w in edges], labels=False, styles={"MARLEY": "g2"})
    for k, where in GRAPHRAG_NAMES.items():
        _name(s, k, k, where)


@figure("from_graphrag", "mutation", "Read GraphRAG tables",
        "Before: GraphRAG's entities table, with the titles SCROOGE, MARLEY, BOB and TIM and "
        "their types, MARLEY a GHOST and the others PERSON, and its relationships table, with "
        "MARLEY to SCROOGE at weight 8, SCROOGE to BOB at 6 and BOB to TIM at 9; the MARLEY to "
        "SCROOGE row is in the accent color. After from_graphrag(), an undirected weighted "
        "graph of the four entities, the ghost in a second color, with an edge for each "
        "relationship labeled with its weight, and the MARLEY to SCROOGE edge in the accent "
        "color.")
def from_graphrag(s: Scene) -> None:
    import edgecase as ec

    g, rest = ec.from_graphrag(_graphrag_tables())
    got = [(a, b, w) for _, a, b, _, w in g.get_edge_df(labels=True).iter_rows()]
    assert got == RELATIONSHIPS and rest == {} and not g.is_directed()
    assert g.get_node("MARLEY").attributes == {"type": "GHOST"}

    left, right = transform(s, "GraphRAG's tables", "ec.from_graphrag(tables)")
    _titled_tables(s, left, [
        ("entities", [["title", "type"], *[list(e) for e in ENTITIES]], [64, 58], {}),
        ("relationships", [["source", "target", "weight"],
                           *[[a, b, f"{w:g}"] for a, b, w in RELATIONSHIPS]], [64, 64, 52],
         {(1, j): "accent" for j in range(3)}),
    ])
    _graphrag_graph(s, right, got, ("MARLEY", "SCROOGE"))


@figure("to_graphrag", "mutation", "Write GraphRAG tables",
        "Before: an undirected weighted graph of four entities, MARLEY joined to SCROOGE at "
        "weight 8, SCROOGE to BOB at 6 and BOB to TIM at 9, with the SCROOGE to BOB edge in "
        "the accent color. After to_graphrag(), GraphRAG's entities table, giving each title "
        "its degree: SCROOGE 2, MARLEY 1, BOB 2 and TIM 1; and its relationships table, giving "
        "each relationship its combined_degree, the sum of its ends' degrees: 3 for MARLEY to "
        "SCROOGE, 4 for SCROOGE to BOB, in the accent color as the highest, which GraphRAG "
        "ranks first, and 3 for BOB to TIM.")
def to_graphrag(s: Scene) -> None:
    import edgecase as ec

    g, _ = ec.from_graphrag(_graphrag_tables())
    tables = ec.to_graphrag(g)
    degrees = tables["entities"].select("title", "degree").rows()
    combined = tables["relationships"].select("source", "target", "combined_degree").rows()
    assert degrees == [("SCROOGE", 2), ("MARLEY", 1), ("BOB", 2), ("TIM", 1)]
    assert combined == [("MARLEY", "SCROOGE", 3), ("SCROOGE", "BOB", 4), ("BOB", "TIM", 3)]

    left, right = transform(s, "graph", "ec.to_graphrag(graph)")
    _graphrag_graph(s, left, RELATIONSHIPS, ("SCROOGE", "BOB"))
    _titled_tables(s, right, [
        ("entities", [["title", "degree"], *[[t, str(d)] for t, d in degrees]], [62, 52], {}),
        ("relationships", [["source", "target", "combined_degree"],
                           *[[a, b, str(c)] for a, b, c in combined]], [60, 52, 106],
         {(2, j): "accent" for j in range(3)}),
    ])


# save_kg and load_kg: a graph with its communities, and the directory that keeps them
KG = {"Marley": (0, 0), "Scrooge": (1.6, 0), "Tim": (0, 1.3), "Bob": (1.6, 1.3)}
KG_NAMES = {"Marley": "w", "Scrooge": "e", "Tim": "w", "Bob": "e"}
KG_TRIPLES = [("Marley", "HAUNTS", "Scrooge"), ("Scrooge", "EMPLOYS", "Bob"),
              ("Bob", "FATHER_OF", "Tim")]
KG_COMMUNITIES = [["Marley", "Scrooge"], ["Bob", "Tim"]]
KG_REPORTS = {0: "Scrooge and his late partner.", 1: "The Cratchits."}


def _kg_saved():
    """The graph, its two communities set by cmty_leiden_hierarchical(), saved with a report
    on each: the graph, the manifest and the graph loaded back."""
    import tempfile

    import edgecase as ec

    g = ec.from_triples(KG_TRIPLES, directed=False)
    g.cmty_leiden_hierarchical(seed=1)
    with tempfile.TemporaryDirectory() as folder:
        manifest = ec.save_kg(g, folder, reports=KG_REPORTS)
        loaded, tables = ec.load_kg(folder)
    assert manifest["tables"] == {"nodes": 4, "edges": 3, "communities": 2, "reports": 2}
    assert list(tables) == ["communities", "reports"]
    for graph in (g, loaded):
        found = graph.get_node_df()
        groups = found.group_by("community").agg("label").sort("community")["label"].to_list()
        assert [sorted(members) for members in groups] == [sorted(c) for c in KG_COMMUNITIES]
    return g, manifest, loaded


def _kg_graph(s: Scene, box: Box, g) -> None:
    edges = [(a, b, rel) for _, a, b, rel in g.get_edge_df(labels=True).iter_rows()]
    s.graph(place(KG, box, unit=UNIT), [(a, b, {"weight": rel}) for a, b, rel in edges],
            labels=False)
    for members in KG_COMMUNITIES:
        s.hull(members, "accent")
    for k, where in KG_NAMES.items():
        _name(s, k, k, where)


def _kg_card(s: Scene, box: Box, manifest: dict) -> None:
    rows = manifest["tables"]
    width = max(len(f"{name}.parquet") for name in rows) + 2
    lines = ["manifest.json"]
    for name, count in rows.items():
        line = f"{f'{name}.parquet':<{width}}{count} rows"
        lines.append((line, "accent") if name in ("communities", "reports") else line)
    s.card_centered(box, lines, title="carol/")


@figure("save_kg", "mutation", "Save a knowledge graph",
        "Before: four people from A Christmas Carol, Marley HAUNTS Scrooge, Scrooge EMPLOYS "
        "Bob and Bob FATHER_OF Tim, in two communities drawn as accent regions: Marley and "
        "Scrooge, and Bob and Tim. After save_kg() with a report on each community, the "
        "directory carol/ lists its files: manifest.json, nodes.parquet with 4 rows, "
        "edges.parquet with 3 rows, and, in the accent color, communities.parquet with 2 rows "
        "and reports.parquet with 2 rows.")
def save_kg(s: Scene) -> None:
    g, manifest, _ = _kg_saved()
    left, right = transform(s, "graph, reports", 'ec.save_kg(graph, "carol", reports=reports)')
    _kg_graph(s, left, g)
    _kg_card(s, right, manifest)


@figure("load_kg", "mutation", "Load a knowledge graph",
        "Before: the directory carol/ that save_kg() wrote, listing manifest.json, "
        "nodes.parquet with 4 rows, edges.parquet with 3 rows, and, in the accent color, "
        "communities.parquet with 2 rows and reports.parquet with 2 rows. After load_kg(), "
        "the graph of four people from A Christmas Carol, Marley HAUNTS Scrooge, Scrooge "
        "EMPLOYS Bob and Bob FATHER_OF Tim, back in its two communities, drawn as accent "
        "regions: Marley and Scrooge, and Bob and Tim.")
def load_kg(s: Scene) -> None:
    _, manifest, loaded = _kg_saved()
    left, right = transform(s, "carol/", 'graph, tables = ec.load_kg("carol")')
    _kg_card(s, left, manifest)
    _kg_graph(s, right, loaded)
