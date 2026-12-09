"""Querying: the matches of a Cypher MATCH pattern, as a table, a selection, or a count,
the schema for writing one, and the graph as prompt text.

Template: `compute` for match() (graph → table) and count_matches() (graph →
card), `transform` for select_match() (no selection → selection), as in the
selection family.

All three figures run one query, `MATCH (a)-->(b)-->(a)` (a 2-cycle), on one
directed graph: the selection family's 2x3 grid (`BASE`) with arrows, where
B and C, and D and E, point at each other and A and F are in no cycle. Each
2-cycle matches twice, once from each end, which is the Cypher rule the
figures teach. match() shows node ids as badges (it returns ids), its first
row and that match in `accent`; select_match() selects every node of every
match in `accent`; count_matches() draws the matched edges in `accent` and
lists the four matches on the card with the count.

get_schema() and schema_text() (both `compute`) share a second graph: two
people (Person) and two shops (Shop, in `g2`), each column headed by its
label, joined by PAYS edges with their amounts. The three payments to a shop
are in `accent`, as is the pattern they make: a row of get_schema()'s pattern
table, beneath its table of labels and types, and a line of schema_text()'s
card.

to_context() (`compute`) draws six people from *A Christmas Carol*, each
with its degree (the rank) in its circle and its `rel` on each edge, and the
card holds the triples that fit the budget. The four top-ranked people and
the edges among them, which the text holds, are in `accent`; the two ranked
last are left out and stay plain.
"""

from core import SIZE_NOTE, Scene, compute, figure, place, transform

from figures.selection import BASE, NODE_ID
from figures.similarity import _name

UNIT = 72  # the selection family's grid step

QUERY = "MATCH (a)-->(b)-->(a)"
EDGES = [("A", "B"), ("B", "C"), ("C", "B"), ("A", "D"), ("B", "E"), ("C", "F"),
         ("D", "E"), ("E", "D"), ("E", "F")]
MUTUAL = {("B", "C"), ("C", "B"), ("D", "E"), ("E", "D")}


def _graph():
    import edgecase as ec

    g = ec.Graph(directed=True).add_nodes(list(BASE))
    g.add_edges(EDGES)
    return g


def _matches() -> list[tuple[str, str]]:
    """The (a, b) labels of each match, in match() row order, checked against edgecase."""
    g = _graph()
    found = [tuple(row) for row in g.match(QUERY, use_labels=True).iter_rows()]
    assert found == [("B", "C"), ("C", "B"), ("D", "E"), ("E", "D")]
    assert g.count_matches(QUERY) == len(found)
    return found


def _draw(s: Scene, box, prefix: str, *, nodes=(), edges=()) -> None:
    """The query graph in `box`, with `nodes` and `edges` in `accent`."""
    items = []
    for e in EDGES:
        kw = {"bend": 14} if e in MUTUAL else {}
        if e in edges:
            kw["style"] = "accent"
        items.append((e[0], e[1], kw))
    s.graph(place(BASE, box, unit=UNIT), items, directed=True,
            styles=dict.fromkeys(nodes, "accent"), prefix=prefix)


@figure("match", "querying", "Match a pattern",
        "A directed six-node grid A to F, each node tagged with its integer id 1 to 6, where "
        "B and C point at each other and so do D and E. The query MATCH (a)-->(b)-->(a) finds "
        "the 2-cycles, and the result is a table with columns a and b holding node ids, one "
        "row per match: 2 3, 3 2, 4 5, and 5 4. Each cycle matches twice, once from each "
        "end. The first row and its match, B and C with both edges, are in the accent color.")
def match(s: Scene) -> None:
    found = _matches()
    left, right = compute(s, "g", f'g.match("{QUERY}")')
    a, b = found[0]
    _draw(s, left, "", nodes=(a, b), edges=((a, b), (b, a)))
    for k in BASE:
        s.badge(k, str(NODE_ID[k]), where="n" if BASE[k][1] == 0 else "s",
                color="accent" if k in (a, b) else "ink")
    rows = [["a", "b"]] + [[str(NODE_ID[x]), str(NODE_ID[y])] for x, y in found]
    s.table_centered(right, rows, [48, 48], highlight={(1, 0): "accent", (1, 1): "accent"})


@figure("select_match", "querying", "Select the matches of a pattern",
        "A directed six-node grid A to F with no selection, where B and C point at each other "
        "and so do D and E. After select_match with MATCH (a)-->(b)-->(a), every node in a "
        "2-cycle is selected: B, C, D, and E, in the accent color. A and F are in no cycle "
        "and stay plain.")
def select_match(s: Scene) -> None:
    found = _matches()
    g = _graph()
    g.select_match(QUERY)
    selected = sorted(g.get_label_from_id(i) for i in g.get_selected_node_ids())
    assert selected == sorted({k for m in found for k in m}) == ["B", "C", "D", "E"]
    left, right = transform(s, "g", f'g.select_match("{QUERY}")')
    _draw(s, left, "l.")
    _draw(s, right, "r.", nodes=selected)


@figure("count_matches", "querying", "Count the matches of a pattern",
        "A directed six-node grid A to F, where B and C point at each other and so do D and "
        "E; those four edges are in the accent color. The query MATCH (a)-->(b)-->(a) "
        "matches each 2-cycle once from each end, so the card lists B→C→B, C→B→C, D→E→D, "
        "and E→D→E, and the count is 4.")
def count_matches(s: Scene) -> None:
    found = _matches()
    left, right = compute(s, "g", f'g.count_matches("{QUERY}")')
    _draw(s, left, "", edges=MUTUAL)
    paths = [f"{a}→{b}→{a}" for a, b in found]
    s.card_centered(right, [f"{paths[0]}  {paths[1]}", f"{paths[2]}  {paths[3]}",
                            (f"count  {len(found)}", "accent")], title="matches")


# get_schema and schema_text: two people and two shops, joined by PAYS edges with an amount.
SHOP = {"Ana": (0, 0), "Ben": (0, 1.4), "Cafe": (2.4, 0), "Grocer": (2.4, 1.4)}
PEOPLE, SHOPS = ["Ana", "Ben"], ["Cafe", "Grocer"]
PAYS = [("Ana", "Cafe", 4), ("Ben", "Cafe", 3), ("Ben", "Grocer", 20), ("Grocer", "Ben", 90)]
TO_SHOP = {(a, b) for a, b, _ in PAYS if b in SHOPS}


def _shops():
    import edgecase as ec

    g = ec.Graph(directed=True)
    g.add_nodes(PEOPLE, type="Person").add_nodes(SHOPS, type="Shop")
    g.add_edges([(a, b, {"rel": "PAYS", "amount": x}) for a, b, x in PAYS])
    return g


def _draw_shops(s: Scene, box) -> None:
    """People (ink) on the left, shops (g2) on the right, each column headed by its label;
    the three payments to a shop are in `accent`, and every edge carries its amount."""
    items = []
    for a, b, x in PAYS:
        kw = {"weight": x}
        if (b, a) in {(p, q) for p, q, _ in PAYS}:
            kw["bend"] = 14
        if (a, b) in TO_SHOP:
            kw["style"] = "accent"
        items.append((a, b, kw))
    nodes = s.graph(place(SHOP, box, unit=UNIT), items, directed=True,
                    styles=dict.fromkeys(SHOPS, "g2"), labels=False)
    for k in SHOP:
        _name(s, k, k, "w" if k in PEOPLE else "e", "ink")
    for label, k in (("Person", "Ana"), ("Shop", "Cafe")):
        n = nodes[k]
        s.text(n.x, n.y - n.r - 16, label, size=SIZE_NOTE, opacity=0.6)


@figure("get_schema", "querying", "Get the schema of a graph",
        "A directed graph of two people, Ana and Ben, labeled Person, and two shops, Cafe and "
        "Grocer, labeled Shop, joined by PAYS edges with an amount: Ana pays Cafe 4, Ben pays "
        "Cafe 3 and Grocer 20, and Grocer pays Ben 90. get_schema returns a table of each "
        "label and relationship type with its count and properties: Person 2 with names Ana "
        "and Ben, Shop 2 with names Cafe and Grocer, and PAYS 4 with amounts from 3 to 90. "
        "Below it, the patterns: Person PAYS Shop 3 times, in the accent color with its "
        "three edges, and Shop PAYS Person once.")
def get_schema(s: Scene) -> None:
    schema = _shops().get_schema()
    nodes, rels = schema["nodes"], schema["relationships"]
    assert {k: v["count"] for k, v in nodes.items()} == {"Person": 2, "Shop": 2}
    assert [nodes[k]["properties"]["name"]["sample"] for k in nodes] == [PEOPLE, SHOPS]
    amount = rels["PAYS"]["properties"]["amount"]
    assert (rels["PAYS"]["count"], amount["type"], amount["min"], amount["max"]) == (
        4, "INTEGER", 3, 90)
    patterns = [(p["source"], p["rel"], p["target"], p["count"]) for p in schema["patterns"]]
    assert patterns == [("Person", "PAYS", "Shop", 3), ("Shop", "PAYS", "Person", 1)]
    left, right = compute(s, "g", "g.get_schema()")
    _draw_shops(s, left)
    groups = [[k, str(nodes[k]["count"]), "name", ", ".join(nodes[k]["properties"]["name"]["sample"])]
              for k in nodes]
    groups.append(["PAYS", str(rels["PAYS"]["count"]), "amount",
                   f"{amount['min']} to {amount['max']}"])
    s.table(right.cx - 123, 14, [["", "count", "property", "values"], *groups], [52, 46, 62, 86])
    s.table(right.cx - 100, 118, [["source", "rel", "target", "count"],
                                  *[[a, r, b, str(n)] for a, r, b, n in patterns]],
            [56, 44, 56, 44], highlight={(1, j): "accent" for j in range(4)})


@figure("schema_text", "querying", "Write the schema as text",
        "The same directed graph of two people labeled Person and two shops labeled Shop, "
        "joined by PAYS edges with an amount. schema_text returns the schema as lines of "
        "text for a language model's prompt: under Node properties, Person and Shop each "
        "with name as a STRING; under Relationship properties, PAYS with amount as an "
        "INTEGER; and under The relationships, the two patterns, a Person PAYS a Shop (in "
        "the accent color, with its three edges) and a Shop PAYS a Person.")
def schema_text(s: Scene) -> None:
    text = _shops().schema_text()
    lines = text.splitlines()
    assert lines == ["Node properties:", "Person {name: STRING}", "Shop {name: STRING}",
                     "Relationship properties:", "PAYS {amount: INTEGER}", "The relationships:",
                     "(:Person)-[:PAYS]->(:Shop)", "(:Shop)-[:PAYS]->(:Person)"]
    left, right = compute(s, "g", "g.schema_text()")
    _draw_shops(s, left)
    s.card_centered(right, [(ln, "accent") if ln == "(:Person)-[:PAYS]->(:Shop)" else ln
                            for ln in lines])


# to_context: six people, the four top-ranked of which fit the budget
CONTEXT = {"Marley": (0, 0), "Scrooge": (1.6, 0), "Belle": (3.2, 0),
           "Fred": (0.6, 1.3), "Bob": (2.6, 1.3), "Tim": (4.2, 1.3)}
CONTEXT_NAMES = {"Marley": "n", "Scrooge": "n", "Belle": "e", "Fred": "w", "Bob": "s",
                 "Tim": "e"}
CONTEXT_EDGES = [("Bob", "Scrooge", "WORKS_FOR"), ("Fred", "Scrooge", "NEPHEW_OF"),
                 ("Fred", "Bob", "HELPS"), ("Marley", "Scrooge", "HAUNTS"),
                 ("Tim", "Bob", "SON_OF"), ("Belle", "Scrooge", "LOVED")]
BUDGET = 25


@figure("to_context", "querying", "Write the graph as prompt text",
        "A directed graph of six people from A Christmas Carol, each with its number of "
        "relationships in its circle and each edge labeled with its relationship type: "
        "Scrooge 4, Bob 3, Fred 2, and Marley, Tim and Belle 1. to_context with a budget of "
        "25 tokens writes the top-ranked people and the edges among them, as lines of "
        "triples: Bob WORKS_FOR Scrooge, Fred NEPHEW_OF Scrooge, Fred HELPS Bob and Marley "
        "HAUNTS Scrooge. Those four people and four edges are in the accent color; Tim and "
        "Belle, ranked last, are left out.")
def to_context(s: Scene) -> None:
    import edgecase as ec

    g = ec.Graph(directed=True).add_nodes(list(CONTEXT))
    g.add_edges([(a, b, {"rel": rel}) for a, b, rel in CONTEXT_EDGES])
    context = g.to_context("triples", max_tokens=BUDGET)
    kept = [g.get_label_from_id(n) for n in context.node_ids]
    assert kept == ["Scrooge", "Bob", "Fred", "Marley"] and context.truncated
    assert context.splitlines() == ["(Bob, WORKS_FOR, Scrooge)", "(Fred, NEPHEW_OF, Scrooge)",
                                    "(Fred, HELPS, Bob)", "(Marley, HAUNTS, Scrooge)"]
    assert context.tokens <= BUDGET
    degree = {k: sum(k in (a, b) for a, b, _ in CONTEXT_EDGES) for k in CONTEXT}

    left, right = compute(s, "g", f'g.to_context("triples", max_tokens={BUDGET})')
    edges = []
    for a, b, rel in CONTEXT_EDGES:
        kw = {"weight": rel}
        if a in kept and b in kept:
            kw["style"] = "accent"
        edges.append((a, b, kw))
    s.graph(place(CONTEXT, left, unit=UNIT), edges, directed=True,
            styles=dict.fromkeys(kept, "accent"), labels={k: str(d) for k, d in degree.items()})
    for k, where in CONTEXT_NAMES.items():
        _name(s, k, k, where, "accent" if k in kept else "ink")
    s.card_centered(right, context.splitlines(), title="context")
