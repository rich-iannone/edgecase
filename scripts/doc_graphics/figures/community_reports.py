"""Community reports: the text a language model reads to write a report on a community, and
the reports written level by level, as Microsoft GraphRAG writes them.

Both figures draw the same six people from *A Christmas Carol*, with each name set just
outside its node, as the retrieval figures do: the Cratchits (community 1) and Fred's party
(community 2), joined by one edge, Fred helping Bob, and together community 0. The
communities are set in the nodes' `communities` attribute, as cmty_leiden_hierarchical()
stores them.

community_context() (`compute`, querying) writes community 0 as triples within a budget the
whole community is too long for, so the report on the Cratchits stands in for them: their
hull and the report's line are `g2`, and Fred's party, written out, and the edges among them,
are `accent`. The edge from Fred to Bob, between the two, is left out. summarize_communities()
(`compute`, querying) writes the reports on the two at level 1 first (`g2` and `g3`), and then
the one on community 0 (`accent`).
"""

from core import Scene, compute, figure, place

from figures.similarity import _name

UNIT = 88

CRATCHITS = ["Bob", "Tim", "Martha"]
PARTY = ["Fred", "Topper", "Belle"]
PEOPLE = {"Tim": (0, 0), "Martha": (0, 1.2), "Bob": (1, 0.6), "Fred": (2.2, 0.6),
          "Topper": (3.2, 0), "Belle": (3.2, 1.2)}
WHERE = {"Tim": "n", "Martha": "s", "Bob": "s", "Fred": "s", "Topper": "n", "Belle": "s"}
EDGES = [("Tim", "Bob", "SON_OF"), ("Martha", "Bob", "DAUGHTER_OF"),
         ("Tim", "Martha", "SIBLING_OF"), ("Topper", "Fred", "FRIEND_OF"),
         ("Belle", "Fred", "GUEST_OF"), ("Topper", "Belle", "DANCES_WITH"),
         ("Fred", "Bob", "HELPS")]
BUDGET = 40


def _carol():
    import edgecase as ec

    g = ec.Graph().add_nodes(
        [(k, {"communities": [0, 1 if k in CRATCHITS else 2]}) for k in PEOPLE])
    return g.add_edges([(a, b, {"rel": rel}) for a, b, rel in EDGES])


def _draw(s: Scene, box, styles: dict, edge_style) -> None:
    s.graph(place(PEOPLE, box, unit=UNIT, pad=14),
            [(a, b, edge_style(a, b)) for a, b, _ in EDGES], styles=styles, labels=False)
    for name, where in WHERE.items():
        _name(s, name, name, where, "accent" if styles.get(name) == "accent" else "ink")


@figure("community_context", "querying", "Write a community for its report",
        "Six people from A Christmas Carol: the Cratchits, Bob, Tim and Martha, in community "
        "1 on the left, and Fred's party, Fred, Topper and Belle, in community 2 on the right, "
        "joined by an edge from Fred to Bob; together they're community 0. "
        "community_context() writes community 0 as triples with a budget of 40 tokens, which "
        "the whole community takes more than, so a report on the Cratchits stands in for "
        "them. Its line, Community 1: The Cratchits, comes first, and the "
        "Cratchits' region is in the same second color. Then come the triples among Fred's "
        "party, Topper FRIEND_OF Fred, Belle GUEST_OF Fred and Topper DANCES_WITH Belle, "
        "which with Fred, Topper and Belle are in the accent color. The edge from Fred to "
        "Bob, between the two, is left out.")
def community_context(s: Scene) -> None:
    g = _carol()
    whole = g.community_context(0, max_tokens=None, format="triples")
    assert whole.tokens > BUDGET
    r = {1: "The Cratchits"}
    context = g.community_context(0, BUDGET, r, "triples")
    lines = [line for line in context.splitlines() if line]
    assert lines == ["Community 1: The Cratchits", "(Topper, FRIEND_OF, Fred)",
                     "(Belle, GUEST_OF, Fred)", "(Topper, DANCES_WITH, Belle)"]
    assert context.report_ids == [1] and not context.truncated
    assert sorted(g.get_label_from_id(n) for n in context.node_ids) == sorted(PARTY)

    left, right = compute(s, "g", f'g.community_context(0, {BUDGET}, r, "triples")')
    _draw(s, left, {**dict.fromkeys(CRATCHITS, "g2"), **dict.fromkeys(PARTY, "accent")},
          lambda a, b: ({"style": "g2"} if a in CRATCHITS and b in CRATCHITS else
                        {"style": "accent"} if a in PARTY and b in PARTY else {}))
    s.hull(CRATCHITS, "g2")
    s.card_centered(right, [(lines[0], "g2"), *[(line, "accent") for line in lines[1:]]],
                    title="context")


@figure("summarize_communities", "querying", "Write a report on each community",
        "The same six people from A Christmas Carol: the Cratchits, Bob, Tim and Martha, in "
        "community 1 (a teal region), and Fred's party, Fred, Topper and Belle, in community "
        "2 (a violet region), joined by an edge from Fred to Bob, and together community 0 "
        "(a wide accent region). summarize_communities() has a language model write a "
        "report on each community, the finest level first. The card lists them in the order "
        "they were written: at level 1, community 1, The Cratchits, and community 2, Fred's "
        "party, then at level 0, community 0, Two households.")
def summarize_communities(s: Scene) -> None:
    g = _carol()
    titles = {frozenset(CRATCHITS): "The Cratchits", frozenset(PARTY): "Fred's party"}
    seen = []

    def llm(context):
        seen.append(list(context.report_ids))
        people = frozenset(g.get_label_from_id(n) for n in context.node_ids)
        return {"title": titles.get(people, "Two households"), "summary": "A family"}

    reports = g.summarize_communities(llm)
    rows = reports.select("community", "level", "title").rows()
    assert rows == [(0, 0, "Two households"), (1, 1, "The Cratchits"), (2, 1, "Fred's party")]
    # The two at level 1 first, then community 0, which is short enough to be written whole
    assert seen == [[], [], []]

    left, right = compute(s, "g", "g.summarize_communities(llm)")
    groups = {**dict.fromkeys(CRATCHITS, "g2"), **dict.fromkeys(PARTY, "g3")}
    _draw(s, left, groups,
          lambda a, b: {"style": groups[a]} if groups[a] == groups[b] else {"style": "accent"})
    s.hull(list(PEOPLE), "accent", pad=19)
    s.hull(CRATCHITS, "g2")
    s.hull(PARTY, "g3")
    s.card_centered(right, ["level 1", ("1 → The Cratchits", "g2"), ("2 → Fred's party", "g3"),
                            "then level 0", ("0 → Two households", "accent")],
                    title="reports")
