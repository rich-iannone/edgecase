"""Traversals and neighborhood queries: what a search reaches from a node.

Template: `compute` for methods that return nodes. Left: the graph, start or
query node `soft`, the edges the search follows `accent`, everything else
plain. Visit orders carry filled badges (1 = start). Right: a card with the
returned nodes, in the order edgecase returns them.

The `trav_*` methods return nothing: they *move the selection* along edges.
They use `transform` instead: the selection (`accent`) on the left, the new
selection on the right. Node-to-node variants select nodes (edges stay ink);
the `*_edge` variants select edges (nodes stay ink), so the two kinds read
differently at a glance.

Shared layouts keep siblings comparable: `bfs`/`dfs` use one undirected graph,
and every `trav_*` method and neighbor query uses one directed graph (`DIR`)
around the node C, which has in-neighbors A and E and out-neighbors B and D.

DAG queries (ancestors, descendants, lowest_common_ancestor,
topological_generations) share one seven-node DAG (`DAG`) laid out left to
right by generation. The query node(s) are `soft`, the returned nodes and
the edges that reach them `accent`; topological_generations instead gives
each generation a group color and hull, with a card listing the layers. all_topological_sorts needs a DAG with only a few orderings, so
it uses a five-node bowtie (`BOWTIE`, two sources, one hub, two sinks) in the
same left-to-right style, with every ordering listed on the card.

Control flow and causal DAGs follow their docstring examples, with the node
names (too long for a circle) set beside the nodes. The dominator pair shares
one if/else control-flow graph (`CFG`) laid out left to right from `entry`
(`soft`). immediate_dominators draws the dominator tree over it: CFG edges
that are tree edges in accent, the two branch-to-merge edges muted, and the
tree edge if -> merge, which is no CFG edge, as a dashed accent (`ghost`)
arrow; the card lists every node's immediate dominator. dominance_frontiers
outlines the two branches and fills their frontier, merge, in accent along
the edges that reach it. The d-separation methods color x `g2` and y `g3`
and name the conditioning set z in a note: the two predicates use
`contrast`, z `soft`, with the open path (or the redundant member of z) in
accent on the False side; find_minimal_d_separator returns z, so it is in
accent. Every figure asserts its result with edgecase.

The later DAG-structure figures also rebuild their docstring examples and
assert the results. antichains uses a diamond (`DIAMOND`, shared with
transforms.dag_to_branching) with the largest antichain in accent and every
antichain on the card. colliders and v_structures draw named causal graphs:
the collider in accent, and on the v_structures side a shielded collider
muted with its shielding edge left in ink. lexicographical_topological_sort
gives the getting-dressed DAG filled order badges, like
topological_sort. all_pairs_lowest_common_ancestor draws its
taxonomy top down, the queried species `soft`, one answer (and the edges
down to its pair) in accent and the other in g2, matching the card.

bfs_beam_edges puts each node's score in an outline badge, the followed edges
in accent and the unreached part muted. dfs_labeled_edges numbers its tree
edges like dfs_edges, dashes the non-tree edge, and groups the labeled pairs
by kind on the card.
antichain_width
draws its docstring DAG left to right with a largest antichain in accent; the
card adds a cover by as many chains, which is why no antichain is larger.

all_lowest_common_ancestors and all_pairs_all_lowest_common_ancestors draw
their docstring families top down with names beside the nodes: the queried
nodes `soft`, every lowest common ancestor and its edges down to the pair
`accent`. is_lowest_common_ancestor contrasts two pairs on `DIAMOND`, the
candidate (left) or the lower common ancestor that disqualifies it (right) in
accent. generic_edge_bfs reuses the dfs_labeled_edges layout, numbering the
visited edges like edge_bfs and dashing the edge its callback leaves out.
"""

from core import SIZE_NOTE, Box, Scene, compute, contrast, figure, place, transform

from figures.similarity import _name

UNIT = 64  # one density for the whole family

# --- bfs / dfs: undirected, columns = BFS depth from A ----------------------

SEARCH = {"A": (0, 0.8), "B": (1.4, 0), "C": (1.4, 1.6), "D": (2.8, 0), "E": (2.8, 1.6),
          "F": (4.2, 0.8)}
SEARCH_EDGES = [("A", "B"), ("A", "C"), ("B", "D"), ("B", "E"), ("C", "E"), ("D", "F"),
                ("E", "F")]


def _search(s: Scene, call: str, order: str, tree: set) -> dict:
    left, right = compute(s, "g", call)
    box = Box(left.x0, left.y0 + 22, left.x1, left.y1)  # leave a row for d= labels
    pos = place(SEARCH, box, unit=UNIT)
    s.graph(pos, [(a, b, {"style": "accent" if (a, b) in tree else "default"})
                  for a, b in SEARCH_EDGES], styles={"A": "soft"})
    for i, k in enumerate(order, 1):
        s.badge(k, str(i), filled=True)
    s.card_centered(right, [("  ".join(order), "accent")], title="visit order")
    return pos


@figure("bfs", "traversal", "Breadth-first search",
        "A six-node graph searched breadth-first from A, with nodes in columns by distance "
        "from A (0 to 3). Numbered badges give the visit order, which finishes each column "
        "before starting the next, and the search tree's edges are in the accent color. "
        "The result card lists the order A, B, C, D, E, F.")
def bfs(s: Scene) -> None:
    pos = _search(s, 'g.bfs(source="A", return_list=True)', "ABCDEF",
                  {("A", "B"), ("A", "C"), ("B", "D"), ("B", "E"), ("D", "F")})
    for depth, k in enumerate("ABDF"):
        s.text(pos[k][0], 20, f"d={depth}", size=SIZE_NOTE, opacity=0.55)


@figure("dfs", "traversal", "Depth-first search",
        "The same six-node graph searched depth-first from A. Numbered badges show the "
        "search running down one branch, A, B, D, F, E, before backing up to reach C last; "
        "the accent edges form a single long path. The result card lists the order A, B, "
        "D, F, E, C.")
def dfs(s: Scene) -> None:
    _search(s, 'g.dfs(source="A", return_list=True)', "ABDFEC",
            {("A", "B"), ("B", "D"), ("D", "F"), ("E", "F"), ("C", "E")})


# --- shared directed graph for trav_* and neighbor queries --------------------

DIR = {"A": (0, 0), "B": (0, 1.6), "C": (1.05, 0.8), "D": (2.1, 0), "E": (2.1, 1.6),
       "F": (3.15, 0.8), "G": (4.2, 0.8)}
DIR_EDGES = [("A", "C"), ("C", "B"), ("C", "D"), ("E", "C"), ("D", "F"), ("F", "E"),
             ("F", "G")]
VALUES = {"A": 6, "B": 2, "C": 1, "D": 3, "E": 4, "F": 7, "G": 9}  # for the *_until pair


def _dir(s: Scene, box: Box, prefix: str, *, nodes=(), edges=(), style="accent",
         extra=()) -> dict:
    """Draw DIR in `box`; `nodes`/`edges` get `style` (edges as (a, b) pairs)."""
    pos = place(DIR, box, unit=UNIT)
    es = [(a, b, {"style": style}) if (a, b) in edges else (a, b) for a, b in DIR_EDGES]
    s.graph(pos, es + list(extra), directed=True, styles={k: style for k in nodes},
            prefix=prefix)
    return pos


def _trav_nodes(s: Scene, call: str, picked: str) -> None:
    left, right = transform(s, "g", call)
    _dir(s, left, "l.", nodes="C")
    _dir(s, right, "r.", nodes=picked)


def _trav_edges(s: Scene, call: str, picked: set) -> None:
    left, right = transform(s, "g", call)
    _dir(s, left, "l.", nodes="C")
    _dir(s, right, "r.", edges=picked)


@figure("trav_out", "traversal", "Outward traversal",
        "Left: in a seven-node directed graph, node C is selected (accent). Right: after "
        "trav_out() the selection has moved one step along C's outgoing edges, to B and D; "
        "C is no longer selected, and A and E, whose edges point into C, are not reached.")
def trav_out(s: Scene) -> None:
    _trav_nodes(s, "g.trav_out()", "BD")


@figure("trav_in", "traversal", "Inward traversal",
        "Left: in a seven-node directed graph, node C is selected (accent). Right: after "
        "trav_in() the selection has moved one step backward along the edges pointing into "
        "C, to A and E; C is no longer selected, and its successors B and D are not reached.")
def trav_in(s: Scene) -> None:
    _trav_nodes(s, "g.trav_in()", "AE")


@figure("trav_both", "traversal", "Bidirectional traversal",
        "Left: in a seven-node directed graph, node C is selected (accent). Right: after "
        "trav_both() the selection is every node one edge away from C in either direction, "
        "A, B, D, and E; C itself and the more distant F and G are not selected.")
def trav_both(s: Scene) -> None:
    _trav_nodes(s, "g.trav_both()", "ABDE")


@figure("trav_out_edge", "traversal", "Traverse to outbound edges",
        "Left: in a seven-node directed graph, node C is selected (accent). Right: after "
        "trav_out_edge() the node selection is gone and the two edges leaving C, C to B and "
        "C to D, are selected instead (accent).")
def trav_out_edge(s: Scene) -> None:
    _trav_edges(s, "g.trav_out_edge()", {("C", "B"), ("C", "D")})


@figure("trav_in_edge", "traversal", "Traverse to inbound edges",
        "Left: in a seven-node directed graph, node C is selected (accent). Right: after "
        "trav_in_edge() the node selection is gone and the two edges pointing into C, A to C "
        "and E to C, are selected instead (accent).")
def trav_in_edge(s: Scene) -> None:
    _trav_edges(s, "g.trav_in_edge()", {("A", "C"), ("E", "C")})


# The *_node pair runs the other way, from two selected edges (one into C, one out) to nodes.
NODE_FROM = {("A", "C"), ("C", "D")}


def _trav_ends(s: Scene, call: str, picked: str) -> None:
    left, right = transform(s, "g", call)
    _dir(s, left, "l.", edges=NODE_FROM)
    _dir(s, right, "r.", nodes=picked)


@figure("trav_out_node", "traversal", "Traverse to the nodes edges point to",
        "Left: in a seven-node directed graph, two edges are selected (accent), A to C and C "
        "to D. Right: after trav_out_node() the edge selection is gone and the nodes those "
        "edges point to, C and D, are selected instead (accent).")
def trav_out_node(s: Scene) -> None:
    _trav_ends(s, "g.trav_out_node()", "CD")


@figure("trav_in_node", "traversal", "Traverse to the nodes edges leave",
        "Left: in a seven-node directed graph, two edges are selected (accent), A to C and C "
        "to D. Right: after trav_in_node() the edge selection is gone and the nodes those "
        "edges leave, A and C, are selected instead (accent).")
def trav_in_node(s: Scene) -> None:
    _trav_ends(s, "g.trav_in_node()", "AC")


@figure("trav_reverse_edge", "traversal", "Traverse to reverse edges",
        "Left: two edges are selected in the accent color, C to D and A to C; C and D are "
        "also joined by a second edge from D back to C. Right: after trav_reverse_edge() "
        "only D to C is selected, the reverse of C to D; A to C has no reverse edge, so it "
        "contributes nothing.")
def trav_reverse_edge(s: Scene) -> None:
    left, right = transform(s, "g", "g.trav_reverse_edge()")
    # The C-D pair is reciprocal: bow both edges apart (same bend, opposite sides).
    for box, p, sel in ((left, "l.", {("A", "C"), ("C", "D")}), (right, "r.", {("D", "C")})):
        pos = place(DIR, box, unit=UNIT)
        es = [(a, b, {"style": "accent" if (a, b) in sel else "default",
                      **({"bend": 9} if {a, b} == {"C", "D"} else {})})
              for a, b in DIR_EDGES + [("D", "C")]]
        s.graph(pos, es, directed=True, prefix=p)


def _until(s: Scene, call: str, picked: str) -> None:
    left, right = transform(s, "g", call)
    pos = _dir(s, left, "l.", nodes="C")
    # Values sit above each node (below for the bottom row) so they read as a set.
    for k, v in VALUES.items():
        s.badge("l." + k, str(v), where="s" if k in "BE" else "n")
    # The condition goes in the free corner under F and G.
    s.text((pos["F"][0] + pos["G"][0]) / 2, 172, "cond: value ≥ 5", size=SIZE_NOTE,
           opacity=0.6)
    _dir(s, right, "r.", nodes=picked)


@figure("trav_out_until", "traversal", "Outward traversal until a condition",
        "Left: node C is selected in a seven-node directed graph whose nodes carry values; "
        "the condition is value at least 5. Right: walking forward from C through B and D, "
        "the first match is F (value 7), which becomes the selection. G also matches but is "
        "never reached, because the walk stops at F; A matches but lies against the arrows.")
def trav_out_until(s: Scene) -> None:
    _until(s, "g.trav_out_until(cond)", "F")


@figure("trav_in_until", "traversal", "Inward traversal until a condition",
        "Left: node C is selected in a seven-node directed graph whose nodes carry values; "
        "the condition is value at least 5. Right: walking backward against the arrows from "
        "C, the walk stops at A (value 6) on one branch and at F (value 7), via E, on the "
        "other, so A and F become the selection.")
def trav_in_until(s: Scene) -> None:
    _until(s, "g.trav_in_until(cond)", "AF")


# --- neighbor queries on DIR ------------------------------------------------


def _query(s: Scene, call: str, found: str, edges: set, title: str) -> None:
    left, right = compute(s, "g", call)
    pos = place(DIR, left, unit=UNIT)
    es = [(a, b, {"style": "accent"}) if (a, b) in edges else (a, b) for a, b in DIR_EDGES]
    s.graph(pos, es, directed=True, styles={"C": "soft", **{k: "accent" for k in found}})
    s.card_centered(right, [("  ".join(found), "accent")], title=title)


@figure("get_neighbors", "traversal", "Neighbors",
        "A seven-node directed graph with the query node C outlined. With mode all, every "
        "node joined to C by an edge in either direction is returned, so B, D, A, and E and "
        "their edges to C are in the accent color. The card lists B, D, A, E: successors "
        "first, then predecessors.")
def get_neighbors(s: Scene) -> None:
    _query(s, 'g.get_neighbors("C", mode="all")', "BDAE",
           {("A", "C"), ("C", "B"), ("C", "D"), ("E", "C")}, "neighbors of C")


@figure("get_successors", "traversal", "Successors",
        "A seven-node directed graph with the query node C outlined. The two edges leaving "
        "C and their targets, B and D, are in the accent color; A and E point into C and "
        "are not successors. The card lists B, D.")
def get_successors(s: Scene) -> None:
    _query(s, 'g.get_successors("C")', "BD", {("C", "B"), ("C", "D")}, "successors of C")


@figure("get_predecessors", "traversal", "Predecessors",
        "A seven-node directed graph with the query node C outlined. The two edges pointing "
        "into C and their sources, A and E, are in the accent color; B and D are targets of "
        "C, not predecessors. The card lists A, E.")
def get_predecessors(s: Scene) -> None:
    _query(s, 'g.get_predecessors("C")', "AE", {("A", "C"), ("E", "C")},
           "predecessors of C")


@figure("get_non_neighbors", "traversal", "Non-neighbors",
        "A seven-node directed graph with the query node C outlined. C is joined to A, B, "
        "D, and E in one direction or the other, so the only nodes returned are F and G, "
        "shown in the accent color. The card lists F, G.")
def get_non_neighbors(s: Scene) -> None:
    _query(s, 'g.get_non_neighbors("C")', "FG", set(), "non-neighbors of C")


# --- reachability and ordering ----------------------------------------------


@figure("reachable_nodes", "traversal", "All connected nodes",
        "A directed graph in two pieces, with the start node A outlined. Ignoring arrow "
        "direction, A reaches B, C, and D, shown in the accent color with the edges used; "
        "the separate pair E and F is not reached. The card lists B, C, D, without A itself.")
def reachable_nodes(s: Scene) -> None:
    left, right = compute(s, "g", 'g.reachable_nodes("A")')
    coords = {"A": (0, 0), "B": (1.4, 0), "C": (1.4, 1.6), "D": (2.8, 1.6),
              "E": (4.2, 0), "F": (4.2, 1.6)}
    pos = place(coords, left, unit=UNIT)
    s.graph(pos, [("A", "B", {"style": "accent"}), ("C", "B", {"style": "accent"}),
                  ("C", "D", {"style": "accent"}), ("E", "F")], directed=True,
            styles={"A": "soft", "B": "accent", "C": "accent", "D": "accent"})
    s.card_centered(right, [("B  C  D", "accent")], title="connected to A")


@figure("topological_sort", "traversal", "Topological sort",
        "A six-node directed acyclic graph laid out left to right. Numbered badges give the "
        "topological order, in which every node comes after all nodes with arrows into it. "
        "The result card lists A, B, D, C, E, F.")
def topological_sort(s: Scene) -> None:
    left, right = compute(s, "g", "g.topological_sort()")
    coords = {"A": (0, 0), "B": (0, 1.6), "C": (1.4, 1.6), "D": (1.4, 0), "E": (2.8, 0.8),
              "F": (4.2, 0.8)}
    pos = place(coords, left, unit=UNIT)
    s.graph(pos, [("A", "C"), ("B", "C"), ("A", "D"), ("C", "E"), ("D", "E"), ("E", "F")],
            directed=True)
    order = "ABDCEF"
    for i, k in enumerate(order, 1):
        s.badge(k, str(i), filled=True)
    s.card_centered(right, [("  ".join(order), "accent")], title="topological order")


# --- DAG queries on one shared DAG -------------------------------------------

# Seven nodes in four topological generations, laid out left to right by
# generation: [A, B], [C, D], [E, F], [G]. Shared with the DAG longest-path
# figures in paths.py (which add durations as weights).
DAG = {"A": (0, 0), "B": (0, 1.4), "C": (1.2, 0), "D": (1.2, 1.4), "E": (2.4, 0),
       "F": (2.4, 1.4), "G": (3.6, 0.7)}
DAG_EDGES = [("A", "C"), ("A", "D"), ("B", "D"), ("C", "E"), ("D", "E"), ("D", "F"),
             ("E", "G"), ("F", "G")]
GENERATIONS = [list("AB"), list("CD"), list("EF"), ["G"]]


def _dag_query(s: Scene, call: str, *, query: str, found: str, edges: set,
               lines: list, title: str) -> None:
    left, right = compute(s, "g", call)
    pos = place(DAG, left, unit=UNIT)
    s.graph(pos, [(a, b, {"style": "accent"}) if (a, b) in edges else (a, b)
                  for a, b in DAG_EDGES], directed=True,
            styles={**{k: "soft" for k in query}, **{k: "accent" for k in found}})
    s.card_centered(right, lines, title=title)


@figure("ancestors", "traversal", "Ancestors",
        "A seven-node DAG flowing left to right, with the query node F outlined. Following "
        "arrows backward from F reaches its parent D and, through D, both A and B, shown in "
        "the accent color with the edges used. C and E cannot reach F. The card lists A, B, D.")
def ancestors(s: Scene) -> None:
    _dag_query(s, 'g.ancestors("F")', query="F", found="ABD",
               edges={("A", "D"), ("B", "D"), ("D", "F")},
               lines=[("A  B  D", "accent")], title="nodes that can reach F")


@figure("descendants", "traversal", "Descendants",
        "A seven-node DAG flowing left to right, with the query node C outlined. Following "
        "arrows forward from C reaches E and then G, shown in the accent color with the edges "
        "used; D and F lie on another branch and are not reached. The card lists E, G.")
def descendants(s: Scene) -> None:
    _dag_query(s, 'g.descendants("C")', query="C", found="EG",
               edges={("C", "E"), ("E", "G")},
               lines=[("E  G", "accent")], title="nodes reachable from C")


@figure("lowest_common_ancestor", "traversal", "Lowest common ancestor",
        "A seven-node DAG with the query nodes E and F outlined. A, B, and D all have paths "
        "to both, but D is the closest, so it is the lowest common ancestor, shown in the "
        "accent color with its edges to E and F. The card lists the common ancestors A, B, D "
        "and the answer D.")
def lowest_common_ancestor(s: Scene) -> None:
    _dag_query(s, 'g.lowest_common_ancestor("E", "F")', query="EF", found="D",
               edges={("D", "E"), ("D", "F")},
               lines=["common  A  B  D", ("lowest  D", "accent")], title="ancestors of E and F")


@figure("topological_generations", "traversal", "Topological generations",
        "A seven-node DAG laid out in four columns, one per generation, each in its own color "
        "and tinted region: the sources A, B (accent), then C, D (teal), E, F (violet), and "
        "finally G (gold). Every arrow points to a later generation. The card lists the "
        "generations 0 to 3.")
def topological_generations(s: Scene) -> None:
    left, right = compute(s, "g", "g.topological_generations()")
    colors = ("accent", "g2", "g3", "g4")
    grp = {k: colors[i] for i, gen in enumerate(GENERATIONS) for k in gen}
    s.graph(place(DAG, left, unit=UNIT), DAG_EDGES, directed=True, styles=grp)
    for i, gen in enumerate(GENERATIONS):
        s.hull(gen, colors[i])
    s.card_centered(right, [(f"{i} → {', '.join(gen)}", colors[i])
                            for i, gen in enumerate(GENERATIONS)], title="generation")


# A bowtie: A and B feed C, which feeds D and E. Only the two pairs can swap,
# so it has exactly 2 x 2 = 4 orderings.
BOWTIE = {"A": (0, 0), "B": (0, 1.4), "C": (1.2, 0.7), "D": (2.4, 0), "E": (2.4, 1.4)}
BOWTIE_EDGES = [("A", "C"), ("B", "C"), ("C", "D"), ("C", "E")]
BOWTIE_SORTS = ["ABCDE", "ABCED", "BACDE", "BACED"]


@figure("all_topological_sorts", "traversal", "All topological sorts",
        "A five-node DAG flowing left to right: A and B both point to C, which points to D "
        "and E. A and B can come in either order, and so can D and E, while C is always "
        "third. The card lists all four orderings in lexicographic order, from A, B, C, D, E "
        "to B, A, C, E, D.")
def all_topological_sorts(s: Scene) -> None:
    left, right = compute(s, "g", "g.all_topological_sorts()")
    s.graph(place(BOWTIE, left, unit=UNIT), BOWTIE_EDGES, directed=True)
    s.card_centered(right, [("  ".join(o), "accent") for o in BOWTIE_SORTS],
                    title="every valid order")


# --- search trees: edges, trees, layers, postorder ------------------------------

# The bfs_edges / dfs_edges docstring graph: a triangle A, B, C with a tail C-D,
# plus a separate pair E-F that only a source-less search reaches. Edge insertion
# order (A-B before A-C) fixes the order neighbors are explored.
TRI = {"A": (0, 0.8), "B": (1.3, 0), "C": (1.3, 1.6), "D": (2.6, 1.6), "E": (4.0, 0),
       "F": (4.0, 1.6)}
TRI_EDGES = [("A", "B"), ("A", "C"), ("B", "C"), ("C", "D"), ("E", "F")]


def _tree_edges(s: Scene, call: str, tree: list, *, start: str = "", unreached: str = "") -> None:
    """TRI with the returned (parent, child) edges numbered in discovery order."""
    left, right = compute(s, "g", call)
    rank = {e: i for i, e in enumerate(tree, 1)}
    edges = []
    for a, b in TRI_EDGES:
        e = (a, b) if (a, b) in rank else (b, a) if (b, a) in rank else None
        if e:
            edges.append((e[0], e[1], {"style": "accent", "weight": str(rank[e])}))
        else:
            edges.append((a, b, {"style": "muted" if a in unreached else "default"}))
    s.graph(place(TRI, left, unit=UNIT), edges,
            styles={**({start: "soft"} if start else {}), **{k: "muted" for k in unreached}})
    s.card_centered(right, [(f"{i}  ({a}, {b})", "accent") for (a, b), i in rank.items()],
                    title="(parent, child) pairs")


@figure("bfs_edges", "traversal", "BFS edges",
        "A triangle A, B, C with a tail C to D, searched breadth-first from A (outlined). "
        "The tree edges are numbered in discovery order: A finds both B and C before moving "
        "on, so C is reached directly from A and the edge B-C is not used; the separate pair "
        "E-F is never reached. The card lists (A, B), (A, C), (C, D).")
def bfs_edges(s: Scene) -> None:
    _tree_edges(s, 'g.bfs_edges("A")', [("A", "B"), ("A", "C"), ("C", "D")], start="A",
                unreached="EF")


@figure("dfs_edges", "traversal", "DFS edges",
        "The same graph searched depth-first with no source. The tree edges are numbered in "
        "discovery order: from A the search dives to B and then C, so C is reached through B "
        "rather than from A, and the edge A-C is not used. It then restarts at E for the "
        "separate pair. The card lists (A, B), (B, C), (C, D), (E, F).")
def dfs_edges(s: Scene) -> None:
    _tree_edges(s, "g.dfs_edges()", [("A", "B"), ("B", "C"), ("C", "D"), ("E", "F")])


def _search_tree(s: Scene, call: str, tree: list, depth: int) -> None:
    """SEARCH → the returned tree on the same layout: tree arcs accent, the rest dropped."""
    left, right = transform(s, "g", call)
    for box, p in ((left, "l."), (right, "r.")):
        gb = Box(box.x0, box.y0 + 22, box.x1, box.y1)  # leave a row for the depth note
        pos = place(SEARCH, gb, unit=UNIT)
        if p == "l.":
            s.graph(pos, SEARCH_EDGES, styles={"A": "soft"}, prefix=p)
            continue
        dropped = [(a, b, {"style": "removed"}) for a, b in SEARCH_EDGES
                   if (a, b) not in tree and (b, a) not in tree]
        s.graph(pos, [(a, b, {"style": "accent", "directed": True}) for a, b in tree] + dropped,
                styles={"A": "soft"}, prefix=p)
        s.text(box.cx, 20, f"tree depth {depth}", size=SIZE_NOTE, opacity=0.6)


@figure("bfs_tree", "traversal", "BFS tree",
        "Left: a six-node graph with the root A outlined. Right: bfs_tree() returns a new "
        "directed graph keeping only the edges the breadth-first search discovered, A to B, "
        "A to C, B to D, B to E, and D to F, as accent arrows; the unused edges C-E and E-F "
        "are dashed. Every root path is a fewest-hops path, so the tree has depth 3.")
def bfs_tree(s: Scene) -> None:
    _search_tree(s, 'g.bfs_tree("A")', [("A", "B"), ("A", "C"), ("B", "D"), ("B", "E"),
                                        ("D", "F")], 3)


@figure("dfs_tree", "traversal", "DFS tree",
        "Left: the same six-node graph with the root A outlined. Right: dfs_tree() keeps the "
        "edges the depth-first search discovered, which snake through the graph as one long "
        "path, A to B, D, F, E, and finally C (accent arrows); A-C and B-E are dashed. The "
        "tree has depth 5, against 3 for the BFS tree.")
def dfs_tree(s: Scene) -> None:
    _search_tree(s, 'g.dfs_tree("A")', [("A", "B"), ("B", "D"), ("D", "F"), ("F", "E"),
                                        ("E", "C")], 5)


# Two sources at opposite ends, so the layers grow inward and meet in the middle.
SPINE = {"A": (0, 0.8), "B": (1, 0), "C": (1, 1.6), "D": (2, 0.8), "E": (3, 0.8),
         "F": (4, 0), "G": (4, 1.6), "H": (5, 0.8)}
SPINE_EDGES = [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D"), ("D", "E"), ("E", "F"),
               ("E", "G"), ("F", "H"), ("G", "H")]
LAYERS = [list("AH"), list("BCFG"), list("DE")]  # g.bfs_layers(["A", "H"])


@figure("bfs_layers", "traversal", "BFS layers",
        "An eight-node graph searched from two sources at opposite ends, A and H. Each node "
        "is colored by its hop distance to the nearer source: A and H form layer 0 (accent), "
        "B, C, F, G layer 1 (teal), and D, E, where the two searches meet, layer 2 (violet). "
        "The card lists the three layers.")
def bfs_layers(s: Scene) -> None:
    left, right = compute(s, "g", 'g.bfs_layers(["A", "H"])')
    colors = ("accent", "g2", "g3")
    grp = {k: colors[i] for i, layer in enumerate(LAYERS) for k in layer}
    s.graph(place(SPINE, left, unit=UNIT), SPINE_EDGES, styles=grp)
    # one tinted region per side: a layer is split between the two sources
    for i, layer in enumerate(LAYERS):
        for side in ("ABCD", "EFGH"):
            part = [k for k in layer if k in side]
            if part:
                s.hull(part, colors[i])
    s.card_centered(right, [(f"{i} → {', '.join(layer)}", colors[i])
                            for i, layer in enumerate(LAYERS)], title="layer")


# A binary tree drawn top-down; postorder lists leaves before their parents.
BTREE = {"A": (1.5, 0), "B": (0.5, 1), "C": (2.5, 1), "D": (0, 2), "E": (1, 2), "F": (2, 2),
         "G": (3, 2)}
BTREE_EDGES = [("A", "B"), ("A", "C"), ("B", "D"), ("B", "E"), ("C", "F"), ("C", "G")]
POSTORDER = "DEBFGCA"  # g.dfs_postorder_nodes("A"); preorder (dfs) is ABDECFG


@figure("dfs_postorder_nodes", "traversal", "DFS postorder",
        "A seven-node tree searched depth-first from the root A (outlined). Numbered badges "
        "give the order nodes finish: D and E finish before their parent B, F and G before C, "
        "and the root A finishes last. The card lists D, E, B, F, G, C, A, beside the "
        "preorder A, B, D, E, C, F, G that dfs() returns.")
def dfs_postorder_nodes(s: Scene) -> None:
    left, right = compute(s, "g", 'g.dfs_postorder_nodes("A")')
    s.graph(place(BTREE, left, unit=UNIT), [(a, b, {"style": "accent"}) for a, b in BTREE_EDGES],
            styles={"A": "soft"})
    for i, k in enumerate(POSTORDER, 1):
        s.badge(k, str(i), filled=True, where="e" if k == "A" else "auto")
    s.card_centered(right, [("  ".join(POSTORDER), "accent"), "dfs()  A B D E C F G"],
                    title="finish order")



# --- search trees as dictionaries ------------------------------------------------
#
# The predecessor / successor maps follow their docstrings' four-node trees, laid out
# left to right by depth from A (`soft`). Every edge is a tree edge, drawn as an
# accent arrow in the direction of the returned mapping: child to parent for the
# *_predecessors maps, parent to child for the *_successors maps. Filled badges
# give the discovery order; the card is the returned dict. Results are asserted.

BFS4 = {"A": (0, 0.6), "B": (1.4, 0), "C": (1.4, 1.2), "D": (2.8, 1.2)}
BFS4_EDGES = [("A", "B"), ("A", "C"), ("C", "D")]
DFS4 = {"A": (0, 0.6), "B": (1.4, 0), "C": (2.8, 0), "D": (1.4, 1.2)}
DFS4_EDGES = [("A", "B"), ("B", "C"), ("A", "D")]


def _labelled(nodes, edges, directed: bool = False):
    import edgecase as ec

    g = ec.Graph(directed=directed).add_nodes(list(nodes))
    g.add_edges(edges)
    return g, g.get_label_from_id


def _tree_map(s: Scene, call: str, coords: dict, edges: list, mapping: dict, *,
              to_parent: bool) -> None:
    left, right = compute(s, "g", call)
    pos = place(coords, left, unit=UNIT)
    arcs = [(b, a) if to_parent else (a, b) for a, b in edges]
    s.graph(pos, [(a, b, {"style": "accent", "directed": True}) for a, b in arcs],
            styles={"A": "soft"})
    for i, k in enumerate(coords, 1):
        s.badge(k, str(i), filled=True)
    if to_parent:
        lines = [(f"{c} → {p}", "accent") for c, p in mapping.items()]
        title = "child → parent"
    else:
        lines = [(f"{p} → [{', '.join(cs)}]", "accent") for p, cs in mapping.items()]
        title = "parent → children"
    s.card_centered(right, lines, title=title)


@figure("bfs_predecessors", "traversal", "BFS predecessors",
        "A four-node tree searched breadth-first from A (outlined): A joins B and C, and C "
        "joins D. Each accent arrow points from a node back to the parent it was discovered "
        "from, and numbered badges give the discovery order. The card maps B to A, C to A, "
        "and D to C.")
def bfs_predecessors(s: Scene) -> None:
    g, lab = _labelled(BFS4, BFS4_EDGES)
    pred = {lab(c): lab(p) for c, p in g.bfs_predecessors("A").items()}
    assert pred == {"B": "A", "C": "A", "D": "C"}
    _tree_map(s, 'g.bfs_predecessors("A")', BFS4, BFS4_EDGES, pred, to_parent=True)


@figure("bfs_successors", "traversal", "BFS successors",
        "The same four-node tree searched breadth-first from A (outlined). Each accent arrow "
        "points from a parent to a child it discovered, and numbered badges give the "
        "discovery order. The card maps A to its children B and C, and C to D; the leaves B "
        "and D are not keys.")
def bfs_successors(s: Scene) -> None:
    g, lab = _labelled(BFS4, BFS4_EDGES)
    succ = {lab(p): [lab(c) for c in cs] for p, cs in g.bfs_successors("A").items()}
    assert succ == {"A": ["B", "C"], "C": ["D"]}
    _tree_map(s, 'g.bfs_successors("A")', BFS4, BFS4_EDGES, succ, to_parent=False)


@figure("dfs_predecessors", "traversal", "DFS predecessors",
        "A four-node tree searched depth-first from A (outlined): A joins B and D, and B "
        "joins C. The search runs A, B, C before backing up to D, as the numbered badges "
        "show, and each accent arrow points from a node back to its parent. The card maps B "
        "to A, C to B, and D to A.")
def dfs_predecessors(s: Scene) -> None:
    g, lab = _labelled(DFS4, DFS4_EDGES)
    pred = {lab(c): lab(p) for c, p in g.dfs_predecessors("A").items()}
    assert pred == {"B": "A", "C": "B", "D": "A"}
    _tree_map(s, 'g.dfs_predecessors("A")', DFS4, DFS4_EDGES, pred, to_parent=True)


@figure("dfs_successors", "traversal", "DFS successors",
        "The same four-node tree searched depth-first from A (outlined). Each accent arrow "
        "points from a parent to a child it discovered, and numbered badges give the visit "
        "order A, B, C, D. The card maps A to its children B and D, and B to C.")
def dfs_successors(s: Scene) -> None:
    g, lab = _labelled(DFS4, DFS4_EDGES)
    succ = {lab(p): [lab(c) for c in cs] for p, cs in g.dfs_successors("A").items()}
    assert succ == {"A": ["B", "D"], "B": ["C"]}
    _tree_map(s, 'g.dfs_successors("A")', DFS4, DFS4_EDGES, succ, to_parent=False)


# descendants_at_distance docstring tree, in columns by hop distance from A.
HOPS = {"A": (0, 0.8), "B": (1.4, 0.8), "C": (2.8, 0), "D": (2.8, 1.6), "E": (4.2, 1.6)}
HOPS_EDGES = [("A", "B"), ("B", "C"), ("B", "D"), ("D", "E")]


@figure("descendants_at_distance", "traversal", "Descendants at distance",
        "A five-node tree laid out in columns by hop distance from A (outlined), from d=0 to "
        "d=3: A joins B, B joins C and D, and D joins E. C and D, exactly two hops away, are "
        "shaded in the accent color with the edges that reach them; E, three hops away, is "
        "faded. The card lists C, D.")
def descendants_at_distance(s: Scene) -> None:
    g, lab = _labelled(HOPS, HOPS_EDGES)
    found = sorted(lab(n) for n in g.descendants_at_distance("A", 2))
    assert found == ["C", "D"]
    left, right = compute(s, "g", 'g.descendants_at_distance("A", 2)')
    pos = place(HOPS, Box(left.x0, left.y0 + 22, left.x1, left.y1), unit=UNIT)
    s.graph(pos, [(a, b, {"style": "muted" if b == "E" else "accent"}) for a, b in HOPS_EDGES],
            styles={"A": "soft", "C": "accent", "D": "accent", "E": "muted"})
    s.hull(found)
    for depth, k in enumerate("ABCE"):
        s.text(pos[k][0], 20, f"d={depth}", size=SIZE_NOTE, opacity=0.55)
    s.card_centered(right, [("  ".join(found), "accent")], title="exactly 2 hops from A")


# edge_bfs / edge_dfs docstrings: a directed triangle (edge_dfs adds A -> C, the
# reverse of C -> A, so that pair is bowed apart). Every edge is visited, so all are
# accent, numbered in visit order; the card sets the tree-only bfs_edges / dfs_edges
# beside the list.
TRI3 = {"A": (0, 0.7), "B": (1.6, 0), "C": (1.6, 1.4)}


def _edge_order(s: Scene, call: str, edges: list, tree_call: str) -> list:
    g, lab = _labelled(TRI3, edges, directed=True)
    method = call.split("(")[0].removeprefix("g.")
    order = [(lab(u), lab(v)) for u, v, _ in getattr(g, method)("A")]
    tree = [(lab(u), lab(v)) for u, v in getattr(g, tree_call)("A")]
    left, right = compute(s, "g", call)
    rank = {e: i for i, e in enumerate(order, 1)}
    pair = {frozenset(e) for e in edges if (e[1], e[0]) in edges}
    s.graph(place(TRI3, left, unit=UNIT * 1.2),
            [(a, b, {"style": "accent", "weight": str(rank[(a, b)]),
                     **({"bend": 10} if frozenset((a, b)) in pair else {})}) for a, b in edges],
            directed=True, styles={"A": "soft"})
    tree_s = " ".join(f"({a}, {b})" for a, b in tree)
    s.card_centered(right, [(f"{i}  ({a}, {b})", "accent") for (a, b), i in rank.items()]
                    + [f"{tree_call}()  {tree_s}"], title="edges in visit order")
    return order


@figure("edge_bfs", "traversal", "Edge BFS",
        "A directed triangle A to B to C and back to A, searched from A (outlined). Every "
        "edge is visited once, numbered in visit order on the accent arrows: 1 A to B, 2 B "
        "to C, and 3 C to A, which closes the cycle. The card lists the three edges beside "
        "bfs_edges, which keeps only the two tree edges (A, B) and (B, C).")
def edge_bfs(s: Scene) -> None:
    order = _edge_order(s, 'g.edge_bfs("A")', [("A", "B"), ("B", "C"), ("C", "A")], "bfs_edges")
    assert order == [("A", "B"), ("B", "C"), ("C", "A")]


@figure("edge_dfs", "traversal", "Edge DFS",
        "The directed triangle A to B to C to A plus a fourth edge A to C, searched "
        "depth-first from A (outlined). The numbered accent arrows give the visit order: the "
        "search dives A to B, B to C and C back to A, then takes the remaining edge A to C "
        "fourth. The card lists the four edges beside dfs_edges, which keeps only (A, B) "
        "and (B, C).")
def edge_dfs(s: Scene) -> None:
    order = _edge_order(s, 'g.edge_dfs("A")',
                        [("A", "B"), ("B", "C"), ("C", "A"), ("A", "C")], "dfs_edges")
    assert order == [("A", "B"), ("B", "C"), ("C", "A"), ("A", "C")]


# --- later additions: beam search and labeled DFS ---------------------------------
#
# bfs_beam_edges docstring: a small tree from A with a score badge on every node.
# Only each node's best-scoring neighbor (width 1) is followed: accent edges, the
# rest of the tree muted.
BEAM = {"A": (0, 0.9), "B": (1.3, 0), "C": (1.3, 1.8), "D": (2.6, 0), "E": (2.6, 1.3),
        "F": (2.6, 2.3)}
BEAM_EDGES = [("A", "B"), ("A", "C"), ("B", "D"), ("C", "E"), ("C", "F")]
BEAM_SCORE = {"A": 0, "B": 1, "C": 5, "D": 9, "E": 2, "F": 3}


@figure("bfs_beam_edges", "traversal", "BFS beam edges",
        "A six-node tree searched from A (outlined) with a beam of width 1; every node "
        "carries its score in a badge. A's best neighbor is C (5), not B (1), and C's best "
        "is F (3), not E (2), so the search follows the accent edges A-C and C-F only. B, "
        "and with it the top-scoring D (9), is never reached. The card lists (A, C) and "
        "(C, F).")
def bfs_beam_edges(s: Scene) -> None:
    g, lab = _labelled(BEAM, BEAM_EDGES)
    g.set_node_attrs("score", BEAM_SCORE)
    tree = [(lab(p), lab(c)) for p, c in g.bfs_beam_edges("A", value="score", width=1)]
    assert tree == [("A", "C"), ("C", "F")]
    left, right = compute(s, "g", 'g.bfs_beam_edges("A", "score", 1)')
    reached = {v for e in tree for v in e}
    s.graph(place(BEAM, left, unit=UNIT),
            [(a, b, {"style": "accent" if (a, b) in tree else "muted"}) for a, b in BEAM_EDGES],
            styles={"A": "soft", **{k: "muted" for k in BEAM if k not in reached}})
    for k, v in BEAM_SCORE.items():
        s.badge(k, str(v), color="accent" if k in reached and k != "A" else "ink")
    s.card_centered(right, [(f"{i}  ({a}, {b})", "accent") for i, (a, b) in enumerate(tree, 1)],
                    title="(parent, child) pairs")


# dfs_labeled_edges docstring: a triangle A, B, C with a tail C-D. Tree edges are
# accent and numbered in discovery order; the one non-tree edge, C-A, is dashed.
# The card groups the 13 labeled edges by kind, each pair written uv.
LABELED = {"A": (0, 0.8), "B": (1.3, 0), "C": (1.3, 1.6), "D": (2.6, 1.6)}
LABELED_EDGES = [("A", "B"), ("B", "C"), ("C", "A"), ("C", "D")]


@figure("dfs_labeled_edges", "traversal", "DFS labeled edges",
        "A triangle A, B, C with a tail C to D, searched depth-first from A (outlined). The "
        "tree edges A-B, B-C and C-D are numbered in the accent color; the dashed edge C-A "
        "leads to a node already visited. The card groups the thirteen labeled edges by "
        "kind: forward for A, A (the root) and the three tree edges, nontree for B-A, C-B, "
        "C-A, D-C and A-C, and reverse as the search backs up from D, C and B and finishes "
        "at A.")
def dfs_labeled_edges(s: Scene) -> None:
    g, lab = _labelled(LABELED, LABELED_EDGES)
    steps = [(lab(u) + lab(v), kind) for u, v, kind in g.dfs_labeled_edges("A")]
    kinds = {k: [p for p, kind in steps if kind == k] for k in ("forward", "nontree", "reverse")}
    assert kinds == {"forward": ["AA", "AB", "BC", "CD"],
                     "nontree": ["BA", "CB", "CA", "DC", "AC"],
                     "reverse": ["CD", "BC", "AB", "AA"]}
    assert len(steps) == 13
    left, right = compute(s, "g", 'g.dfs_labeled_edges("A")')
    rank = {(p[0], p[1]): i for i, p in enumerate(kinds["forward"][1:], 1)}
    s.graph(place(LABELED, left, unit=UNIT),
            [(a, b, {"style": "accent", "weight": str(rank[(a, b)])}) if (a, b) in rank
             else (a, b, {"style": "removed"}) for a, b in LABELED_EDGES],
            styles={"A": "soft"})
    s.card_centered(right, [(f"{k:<8} {' '.join(v)}", "accent" if k == "forward" else "ink")
                            for k, v in kinds.items()], title="(u, v) by label")

# --- later additions: dominators -------------------------------------------
#
# The dominator docstrings' if/else control-flow graph, left to right.
CFG = {"entry": (0, 0.5), "if": (1, 0.5), "then": (2, 0), "else": (2, 1), "merge": (3, 0.5),
       "exit": (4, 0.5)}
CFG_EDGES = [("entry", "if"), ("if", "then"), ("if", "else"), ("then", "merge"),
             ("else", "merge"), ("merge", "exit")]
CFG_NAME_AT = {"then": "n"}  # every other name sits below its node


def _cfg_graph():
    import edgecase as ec

    g = ec.Graph(directed=True).add_nodes(list(CFG))
    g.add_edges(CFG_EDGES)
    return g


def _cfg(s: Scene, box: Box, edges: list, styles: dict) -> None:
    gbox = Box(box.x0, box.y0 + 14, box.x1, box.y1 - 14)  # rows for names above and below
    s.graph(place(CFG, gbox, unit=UNIT * 1.3), edges, directed=True, styles=styles, labels=False)
    for k in CFG:
        st = styles.get(k, "default")
        _name(s, k, k, CFG_NAME_AT.get(k, "s"), "ink" if st == "default" else "accent")


@figure("immediate_dominators", "traversal", "Immediate dominators",
        "An if/else control-flow graph: entry (outlined) leads to if, which branches to then "
        "and else; both rejoin at merge, which leads to exit. The dominator tree is drawn in "
        "the accent color: every path to merge passes through if but through neither branch, "
        "so the dashed accent arrow if to merge replaces the faded branch edges. The card "
        "maps each node to its immediate dominator: if for then, else and merge, merge for "
        "exit.")
def immediate_dominators(s: Scene) -> None:
    g = _cfg_graph()
    idom = {g.get_label_from_id(n): g.get_label_from_id(d)
            for n, d in g.immediate_dominators("entry").items()}
    assert idom == {"entry": "entry", "if": "entry", "then": "if", "else": "if", "merge": "if",
                    "exit": "merge"}
    left, right = compute(s, "g", 'g.immediate_dominators("entry")')
    tree = {(d, n) for n, d in idom.items() if n != d}
    edges = [(a, b, {"style": "accent" if (a, b) in tree else "muted"}) for a, b in CFG_EDGES]
    edges += [(d, n, {"style": "ghost"}) for d, n in sorted(tree) if (d, n) not in CFG_EDGES]
    _cfg(s, left, edges, {"entry": "soft"})
    s.card_centered(right, [(f"{n:<6} {d}", "accent" if n == "merge" else "ink")
                            for n, d in idom.items()], title="node   immediate dominator")


@figure("dominance_frontiers", "traversal", "Dominance frontiers",
        "The same if/else control-flow graph from entry. The branches then and else are "
        "outlined: each dominates only itself, and its edge into merge (accent) leaves its "
        "region, so merge, filled in accent, is the dominance frontier of both. The card "
        "lists every node's frontier: merge for then and else, and empty for the others.")
def dominance_frontiers(s: Scene) -> None:
    g = _cfg_graph()
    df = {g.get_label_from_id(n): sorted(g.get_label_from_id(f) for f in fs)
          for n, fs in g.dominance_frontiers("entry").items()}
    assert df == {"entry": [], "if": [], "then": ["merge"], "else": ["merge"], "merge": [],
                  "exit": []}
    left, right = compute(s, "g", 'g.dominance_frontiers("entry")')
    hot = {("then", "merge"), ("else", "merge")}
    _cfg(s, left, [(a, b, {"style": "accent"}) if (a, b) in hot else (a, b) for a, b in CFG_EDGES],
         {"then": "soft", "else": "soft", "merge": "accent"})
    s.card_centered(right, [(f"{n:<6} {{{', '.join(f)}}}" if f else f"{n:<6} {{}}",
                             "accent" if f else "ink") for n, f in df.items()],
                    title="node   dominance frontier")


# --- later additions: d-separation ------------------------------------------
#
# Causal DAGs from the docstrings; x is g2, y is g3, z is named in a note.
SMOKING = {"smoking": (0, 0), "tar": (1.2, 0), "cancer": (2.4, 0), "fingers": (1.2, 1)}
SMOKING_EDGES = [("smoking", "tar"), ("tar", "cancer"), ("smoking", "fingers")]


def _dag_graph(nodes, edges):
    import edgecase as ec

    g = ec.Graph(directed=True).add_nodes(list(nodes))
    g.add_edges(edges)
    return g


def _named_dag(s: Scene, box: Box, coords: dict, edges: list, styles: dict, prefix: str,
               below: set, unit: float) -> None:
    """A causal DAG with names beside its nodes (`below` under them, the rest above)."""
    gbox = Box(box.x0, box.y0 + 16, box.x1, box.y1 - 16)
    s.graph(place(coords, gbox, unit=unit), edges, directed=True, styles=styles, labels=False,
            prefix=prefix)
    for k in coords:
        st = styles.get(k, "default")
        color = {"g2": "g2", "g3": "g3", "default": "ink"}.get(st, "accent")
        _name(s, prefix + k, k, "s" if k in below else "n", color)


@figure("is_d_separator", "traversal", "Is d-separator",
        "A causal graph: smoking (teal) causes tar, tar causes cancer (violet), and smoking "
        "also causes yellow fingers. Left: conditioning on tar (outlined) blocks the only "
        "path from smoking to cancer, so is_d_separator returns True. Right: with nothing "
        "conditioned on, the chain smoking, tar, cancer (accent) is open, so smoking and "
        "cancer are dependent and is_d_separator returns False.")
def is_d_separator(s: Scene) -> None:
    g = _dag_graph(SMOKING, SMOKING_EDGES)
    assert g.is_d_separator("smoking", "cancer", "tar") is True
    assert g.is_d_separator("smoking", "cancer", []) is False
    left, right = contrast(s, 'g.is_d_separator("smoking", "cancer", z)',
                           'g.is_d_separator("smoking", "cancer", z)')
    xy = {"smoking": "g2", "cancer": "g3"}
    chain = {("smoking", "tar"), ("tar", "cancer")}
    for box, p, z in ((left, "l.", ["tar"]), (right, "r.", [])):
        s.text(box.cx, box.y0 + 8, f"z = [{', '.join(z)}]", size=SIZE_NOTE, opacity=0.6)
        gbox = Box(box.x0, box.y0 + 14, box.x1, box.y1)
        edges = [(a, b, {"style": "accent"}) if not z and (a, b) in chain else (a, b)
                 for a, b in SMOKING_EDGES]
        _named_dag(s, gbox, SMOKING, edges, {**xy, **dict.fromkeys(z, "soft")}, p,
                   below={"fingers"}, unit=UNIT * 1.4)


CHAIN4 = {"A": (0, 0), "B": (1, 0), "C": (2, 0), "D": (3, 0)}
CHAIN4_EDGES = [("A", "B"), ("B", "C"), ("C", "D")]


@figure("is_minimal_d_separator", "traversal", "Is minimal d-separator",
        "The chain A to B to C to D, with A in teal and D in violet. Left: z = [B] (outlined) "
        "blocks the chain, and dropping B would open it, so is_minimal_d_separator returns "
        "True. Right: z = [B, C] also separates A from D, but C (accent) is not needed, since "
        "B alone already blocks the chain, so the set is not minimal and the call returns "
        "False.")
def is_minimal_d_separator(s: Scene) -> None:
    g = _dag_graph(CHAIN4, CHAIN4_EDGES)
    assert g.is_minimal_d_separator("A", "D", ["B"]) is True
    assert g.is_minimal_d_separator("A", "D", ["B", "C"]) is False
    assert g.is_d_separator("A", "D", ["B", "C"]) is True
    left, right = contrast(s, 'g.is_minimal_d_separator("A", "D", z)',
                           'g.is_minimal_d_separator("A", "D", z)')
    for box, p, z in ((left, "l.", "B"), (right, "r.", "BC")):
        s.text(box.cx, box.y0 + 8, f"z = [{', '.join(z)}]", size=SIZE_NOTE, opacity=0.6)
        gbox = Box(box.x0, box.y0 + 22, box.x1, box.y1)
        styles = {"A": "g2", "D": "g3", "B": "soft"}
        if "C" in z:
            styles["C"] = "accent"
        s.graph(place(CHAIN4, gbox, unit=UNIT * 1.3), CHAIN4_EDGES, directed=True, styles=styles,
                prefix=p)


# find_minimal_d_separator docstring: age acts on heart health only through exercise.
HEART = {"age": (0, 0.8), "exercise": (1.3, 0.8), "weight": (2.3, 0), "heart": (3.3, 0.8)}
HEART_EDGES = [("age", "exercise"), ("exercise", "weight"), ("weight", "heart"),
               ("exercise", "heart")]


@figure("find_minimal_d_separator", "traversal", "Find minimal d-separator",
        "A causal graph: age (teal) affects exercise, exercise affects weight, and both "
        "exercise and weight affect heart health (violet). Every path from age to heart "
        "starts with the edge into exercise, so conditioning on exercise alone, in the "
        "accent color, blocks them all. The card returns the minimal separator [exercise].")
def find_minimal_d_separator(s: Scene) -> None:
    g = _dag_graph(HEART, HEART_EDGES)
    z = [g.get_label_from_id(n) for n in g.find_minimal_d_separator("age", "heart")]
    assert z == ["exercise"]
    g.add_edge("age", "heart")
    assert g.find_minimal_d_separator("age", "heart") is None
    left, right = compute(s, "g", 'g.find_minimal_d_separator("age", "heart")')
    _named_dag(s, left, HEART, HEART_EDGES,
               {"age": "g2", "heart": "g3", "exercise": "accent"}, "",
               below={"age", "exercise", "heart"}, unit=UNIT * 1.4)
    s.card_centered(right, [(f"[{', '.join(z)}]", "accent"), "blocks all age–heart paths"],
                    title="minimal separator z")


# --- later additions: DAG structure -------------------------------------------
#
# Docstring examples rebuilt with edgecase; every figure asserts its result.

# The antichains / dag_to_branching diamond: A forks to B and C, which rejoin at D.
DIAMOND = {"A": (0, 0.7), "B": (1.2, 0), "C": (1.2, 1.4), "D": (2.4, 0.7)}
DIAMOND_EDGES = [("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")]


@figure("antichains", "traversal", "Antichains",
        "A diamond DAG: A points to B and C, which both point to D. B and C, in the accent "
        "color, cannot reach each other, so together they form the largest antichain; every "
        "other pair lies on a common path. The card lists all six antichains in the order "
        "returned: the empty set, D, C, B, then B and C (accent), then A.")
def antichains(s: Scene) -> None:
    g = _dag_graph(DIAMOND, DIAMOND_EDGES)
    found = [[g.get_label_from_id(n) for n in a] for a in g.antichains()]
    assert found == [[], ["D"], ["C"], ["B"], ["B", "C"], ["A"]]
    left, right = compute(s, "g", "g.antichains()")
    s.graph(place(DIAMOND, left, unit=UNIT), DIAMOND_EDGES, directed=True,
            styles={"B": "accent", "C": "accent"})
    s.card_centered(right, [(f"[{', '.join(a)}]", "accent" if len(a) == 2 else "ink")
                            for a in found], title="pairwise unreachable sets", w=200)


# colliders docstring: two causes with a common effect.
TALENT = {"talent": (0, 0), "luck": (2, 0), "success": (1, 1)}
TALENT_EDGES = [("talent", "success"), ("luck", "success")]


@figure("colliders", "traversal", "Colliders",
        "A causal graph in which talent and luck both point to success. The two arrows "
        "meeting head to head at success, all in the accent color, form a collider: two "
        "causes with a common effect. The card returns the one collider as the triple "
        "(talent, success, luck), effect in the middle.")
def colliders(s: Scene) -> None:
    g = _dag_graph(TALENT, TALENT_EDGES)
    found = [tuple(g.get_label_from_id(n) for n in t) for t in g.colliders()]
    assert found == [("talent", "success", "luck")]
    left, right = compute(s, "g", "g.colliders()")
    _named_dag(s, left, TALENT, [(a, b, {"style": "accent"}) for a, b in TALENT_EDGES],
               dict.fromkeys(TALENT, "accent"), "", below={"success"}, unit=UNIT * 1.3)
    s.card_centered(right, [(f"({', '.join(t)})", "accent") for t in found],
                    title="colliders (p1, c, p2)")


# v_structures docstring: the talent collider beside x -> z <- y shielded by x -> y.
VSTRUCT = {**TALENT, "x": (3.2, 0), "y": (5.2, 0), "z": (4.2, 1)}
VSTRUCT_EDGES = TALENT_EDGES + [("x", "z"), ("y", "z"), ("x", "y")]


@figure("v_structures", "traversal", "V-structures",
        "Two colliders side by side. Left: talent and luck both point to success and are not "
        "joined to each other, an unshielded collider, drawn in the accent color. Right: x "
        "and y both point to z, but the edge x to y, left in full ink, links the two causes, "
        "so this collider is shielded and faded. The card returns the only v-structure, (talent, success, "
        "luck), and notes that (x, z, y) is shielded by x to y.")
def v_structures(s: Scene) -> None:
    g = _dag_graph(VSTRUCT, VSTRUCT_EDGES)
    lab = g.get_label_from_id
    assert [tuple(map(lab, t)) for t in g.colliders()] == [("talent", "success", "luck"),
                                                            ("x", "z", "y")]
    found = [tuple(map(lab, t)) for t in g.v_structures()]
    assert found == [("talent", "success", "luck")]
    left, right = compute(s, "g", "g.v_structures()")
    edges = [(a, b, {"style": "accent" if a in TALENT else "muted" if b == "z" else "default"})
             for a, b in VSTRUCT_EDGES]
    styles = {**dict.fromkeys(TALENT, "accent"), **dict.fromkeys("xyz", "muted")}
    gbox = Box(left.x0, left.y0 + 16, left.x1, left.y1 - 16)
    s.graph(place(VSTRUCT, gbox, unit=UNIT), edges, directed=True, styles=styles, labels=False)
    for k in VSTRUCT:
        _name(s, k, k, "s" if k in ("success", "z") else "n",
              "accent" if k in TALENT else "ink")
        if k not in TALENT:
            s.texts[-1].opacity = 0.5  # faded like the muted node it names
    s.card_centered(right, [(f"({', '.join(t)})", "accent") for t in found]
                    + ["(x, z, y) shielded by x→y"], title="unshielded colliders")


# lexicographical_topological_sort docstring: getting dressed.
DRESS = {"shirt": (0, 0), "trousers": (1.5, 0), "socks": (3, 0), "tie": (0, 1.2),
         "belt": (1.5, 1.2), "shoes": (3, 1.2)}
DRESS_EDGES = [("socks", "shoes"), ("trousers", "shoes"), ("trousers", "belt"), ("shirt", "tie")]


@figure("lexicographical_topological_sort", "traversal", "Lexicographical topological sort",
        "Getting dressed as a DAG: shirt before tie, trousers before belt and shoes, socks "
        "before shoes. Numbered badges give the order returned, which always takes the "
        "alphabetically first item whose prerequisites are done: 1 shirt, 2 socks, 3 tie, "
        "4 trousers, 5 belt, 6 shoes. The card lists the same order.")
def lexicographical_topological_sort(s: Scene) -> None:
    g = _dag_graph(DRESS, DRESS_EDGES)
    order = [g.get_label_from_id(n) for n in g.lexicographical_topological_sort()]
    assert order == ["shirt", "socks", "tie", "trousers", "belt", "shoes"]
    left, right = compute(s, "g", "g.lexicographical_topological_sort()")
    _named_dag(s, left, DRESS, DRESS_EDGES, {}, "", below={"tie", "belt", "shoes"},
               unit=UNIT * 1.3)
    for i, k in enumerate(order, 1):
        s.badge(k, str(i), filled=True, where="e" if k in ("shirt", "tie") else "auto")
    s.card_centered(right, [(" ".join(f"{i} {k}" for i, k in enumerate(order[:3], 1)), "accent"),
                            (" ".join(f"{i} {k}" for i, k in enumerate(order[3:], 4)), "accent")],
                    title="alphabetical where free")


# all_pairs_lowest_common_ancestor docstring: a small taxonomy, top down.
TAXON = {"Mammalia": (1.75, 0), "Carnivora": (0.7, 1), "Rodentia": (2.8, 1), "cat": (0, 2),
         "dog": (1.4, 2), "mouse": (2.8, 2)}
TAXON_EDGES = [("Mammalia", "Carnivora"), ("Mammalia", "Rodentia"), ("Carnivora", "cat"),
               ("Carnivora", "dog"), ("Rodentia", "mouse")]
TAXON_NAME_AT = {"Mammalia": "e", "Carnivora": "w", "Rodentia": "e"}


@figure("all_pairs_lowest_common_ancestor", "traversal", "All-pairs lowest common ancestor",
        "A taxonomy drawn top down: Mammalia has the orders Carnivora and Rodentia; cat and "
        "dog are carnivores and mouse is a rodent. The queried species are outlined. For the "
        "pair cat, dog the lowest common ancestor is Carnivora (accent color, with its two "
        "edges); for cat, mouse it is Mammalia (teal, with the edges down to both). The card "
        "maps (cat, dog) to Carnivora and (cat, mouse) to Mammalia.")
def all_pairs_lowest_common_ancestor(s: Scene) -> None:
    g = _dag_graph(TAXON, TAXON_EDGES)
    lab = g.get_label_from_id
    found = {tuple(map(lab, p)): lab(a)
             for p, a in g.all_pairs_lowest_common_ancestor([("cat", "dog"), ("cat", "mouse")]).items()}
    assert found == {("cat", "dog"): "Carnivora", ("cat", "mouse"): "Mammalia"}
    left, right = compute(s, "g", "g.all_pairs_lowest_common_ancestor(pairs)")
    accent = {("Carnivora", "cat"), ("Carnivora", "dog")}
    # every other edge lies on Mammalia's paths down to cat and mouse
    edges = [(a, b, {"style": "accent" if (a, b) in accent else "g2"}) for a, b in TAXON_EDGES]
    styles = {"cat": "soft", "dog": "soft", "mouse": "soft", "Carnivora": "accent",
              "Mammalia": "g2"}
    gbox = Box(left.x0, left.y0, left.x1, left.y1 - 16)  # a row for the species names
    s.graph(place(TAXON, gbox, unit=UNIT), edges, directed=True, styles=styles, labels=False)
    for k in TAXON:
        st = styles.get(k, "default")
        _name(s, k, k, TAXON_NAME_AT.get(k, "s"),
              {"g2": "g2", "default": "ink"}.get(st, "accent"))
    s.card_centered(right, [(f"({u}, {v})".ljust(13) + a, "accent" if a == "Carnivora" else "g2")
                            for (u, v), a in found.items()], title="pair → lowest common ancestor")


# antichain_width docstring: A fans out to B, C, D; B and C merge into E; D leads to F.
FAN = {"A": (0, 1.1), "B": (1.4, 0), "C": (1.4, 1.1), "D": (1.4, 2.2), "E": (2.8, 0.55),
       "F": (2.8, 2.2)}
FAN_EDGES = [("A", "B"), ("A", "C"), ("A", "D"), ("B", "E"), ("C", "E"), ("D", "F")]


@figure("antichain_width", "traversal", "Antichain width",
        "A DAG drawn left to right: A points to B, C and D; B and C both point to E, and D "
        "points to F. B, C and D, in the accent color, cannot reach one another, so they "
        "form an antichain of 3 nodes. No larger one exists, because three chains cover the "
        "graph, A to B to E, C alone, and D to F, and an antichain holds at most one node "
        "of each. The width is 3.")
def antichain_width(s: Scene) -> None:
    g = _dag_graph(FAN, FAN_EDGES)
    assert g.antichain_width() == 3
    assert sorted(len(a) for a in g.antichains())[-1] == 3
    left, right = compute(s, "g", "g.antichain_width()")
    s.graph(place(FAN, left, unit=UNIT), FAN_EDGES, directed=True,
            styles=dict.fromkeys("BCD", "accent"))
    s.card_centered(right, [("antichain  B, C, D", "accent"), "chains    A→B→E · C · D→F",
                            ("width     3", "accent")], title="largest antichain = fewest chains")


# --- later additions: every lowest common ancestor and generic_edge_bfs ------------
#
# all_lowest_common_ancestors docstring: ann and bob share both parents, mum and dad,
# and grandma is mum's parent. Top down, names beside the nodes.
FAMILY = {"grandma": (0, 0), "mum": (0, 1), "dad": (1.6, 1), "ann": (0, 2), "bob": (1.6, 2)}
FAMILY_EDGES = [("grandma", "mum"), ("mum", "ann"), ("mum", "bob"), ("dad", "ann"),
                ("dad", "bob")]
FAMILY_NAME_AT = {"dad": "e", "bob": "e"}  # the left column's names sit to the west


@figure("all_lowest_common_ancestors", "traversal", "All lowest common ancestors",
        "A family drawn top down: grandma is mum's parent, and mum and dad are both parents "
        "of ann and bob (outlined). ann and bob have two lowest common ancestors, mum and "
        "dad, in the accent color with the four edges down to the siblings. grandma is a "
        "common ancestor too, but not a lowest one, since her child mum is also common. The "
        "card lists mum and dad, beside lowest_common_ancestor, which returns only mum.")
def all_lowest_common_ancestors(s: Scene) -> None:
    g = _dag_graph(FAMILY, FAMILY_EDGES)
    lab = g.get_label_from_id
    found = [lab(n) for n in g.all_lowest_common_ancestors("ann", "bob")]
    assert found == ["mum", "dad"]
    assert lab(g.lowest_common_ancestor("ann", "bob")) == "mum"
    left, right = compute(s, "g", "g.all_lowest_common_ancestors(a, b)")
    edges = [(a, b, {"style": "accent"}) if a in found else (a, b) for a, b in FAMILY_EDGES]
    styles = {"ann": "soft", "bob": "soft", "mum": "accent", "dad": "accent"}
    s.graph(place(FAMILY, left, unit=UNIT), edges, directed=True, styles=styles, labels=False)
    for k in FAMILY:
        _name(s, k, k, FAMILY_NAME_AT.get(k, "w"),
              "accent" if styles.get(k) == "accent" else "ink")
    s.card_centered(right, [("all  mum, dad", "accent"), "lowest_common_ancestor  mum",
                            "grandma: common, not lowest"], title="ann, bob → lowest ancestors")


# all_pairs_all_lowest_common_ancestors docstring: the same parents without grandma,
# plus eve, who shares no ancestor with anyone.
PARENTS = {"mum": (0, 0), "dad": (1.4, 0), "ann": (0, 1.3), "bob": (1.4, 1.3), "eve": (2.6, 1.3)}
PARENTS_EDGES = [("mum", "ann"), ("mum", "bob"), ("dad", "ann"), ("dad", "bob")]


@figure("all_pairs_all_lowest_common_ancestors", "traversal",
        "All-pairs all lowest common ancestors",
        "Two parents, mum and dad, each with an edge down to both ann and bob, and eve "
        "standing alone. The queried nodes ann, bob and eve are outlined. For the pair ann, "
        "bob both parents are lowest common ancestors (accent color, with their four "
        "edges); ann and eve share no ancestor. The card maps (ann, bob) to mum and dad and "
        "keeps (ann, eve) with an empty list.")
def all_pairs_all_lowest_common_ancestors(s: Scene) -> None:
    g = _dag_graph(PARENTS, PARENTS_EDGES)
    lab = g.get_label_from_id
    found = {tuple(map(lab, p)): [lab(a) for a in lcas] for p, lcas in
             g.all_pairs_all_lowest_common_ancestors([("ann", "bob"), ("ann", "eve")]).items()}
    assert found == {("ann", "bob"): ["mum", "dad"], ("ann", "eve"): []}
    left, right = compute(s, "g", "g.all_pairs_all_lowest_common_ancestors(p)")
    gbox = Box(left.x0, left.y0 + 16, left.x1, left.y1 - 16)  # rows for the names
    s.graph(place(PARENTS, gbox, unit=UNIT), [(a, b, {"style": "accent"}) for a, b in PARENTS_EDGES],
            directed=True, styles={"ann": "soft", "bob": "soft", "eve": "soft", "mum": "accent",
                                   "dad": "accent"}, labels=False)
    for k in PARENTS:
        _name(s, k, k, "n" if k in ("mum", "dad") else "s",
              "accent" if k in ("mum", "dad") else "ink")
    s.card_centered(right, [(f"({u}, {v})  " + (", ".join(a) or "[]"), "accent" if a else "ink")
                            for (u, v), a in found.items()], title="pair → every lowest ancestor")


@figure("is_lowest_common_ancestor", "traversal", "Is lowest common ancestor",
        "The diamond DAG A to B and C, which both point to D. Left: for the pair B, C "
        "(outlined), the top A (accent) is a common ancestor and none of its children is "
        "one, so is_lowest_common_ancestor returns True. Right: for the pair B, D, A is "
        "again a common ancestor, but its child B (accent) is one too, as B reaches D, so A "
        "is not lowest and the call returns False.")
def is_lowest_common_ancestor(s: Scene) -> None:
    g = _dag_graph(DIAMOND, DIAMOND_EDGES)
    assert g.is_lowest_common_ancestor("B", "C", "A") is True
    assert g.is_lowest_common_ancestor("B", "D", "A") is False
    assert g.is_lowest_common_ancestor("B", "D", "B") is True
    left, right = contrast(s, 'g.is_lowest_common_ancestor("B", "C", "A")',
                           'g.is_lowest_common_ancestor("B", "D", "A")')
    for box, p, pair, lower in ((left, "l.", "BC", {("A", "B"), ("A", "C")}),
                                (right, "r.", "BD", {("B", "D")})):
        styles = dict.fromkeys(pair, "soft")
        styles["A" if pair == "BC" else "B"] = "accent"
        s.graph(place(DIAMOND, box, unit=UNIT * 1.2),
                [(a, b, {"style": "accent"}) if (a, b) in lower else (a, b)
                 for a, b in DIAMOND_EDGES], directed=True, styles=styles, prefix=p)


# generic_edge_bfs docstring: the triangle A, B, C with a tail C-D, where a callback
# closes the edge A-C. The open edges are numbered in visit order; A-C is dashed.
OPEN_EDGES = [("A", "B"), ("B", "C"), ("A", "C"), ("C", "D")]


@figure("generic_edge_bfs", "traversal", "Generic edge BFS",
        "A triangle A, B, C with a tail C to D, searched breadth-first from A (outlined) "
        "with a callback that leaves out the edge A-C, drawn dashed. The search still "
        "reaches C, through B, and the visited edges are numbered in the accent color: 1 "
        "A-B, 2 B-C and 3 C-D. The card lists the three edges in visit order and notes that "
        "A-C is never visited.")
def generic_edge_bfs(s: Scene) -> None:
    g, lab = _labelled(LABELED, OPEN_EDGES)
    closed = set(g.find_edge_ids("A", "C"))

    def open_edges(node):
        return [(u, v, e) for e, u, v in g.get_edges_as_tuples()
                if node in (u, v) and e not in closed]

    order = [(lab(u), lab(v)) for u, v, _ in g.generic_edge_bfs("A", edges=open_edges)]
    assert order == [("A", "B"), ("B", "C"), ("C", "D")]
    left, right = compute(s, "g", 'g.generic_edge_bfs("A", edges=open_edges)')
    rank = {e: i for i, e in enumerate(order, 1)}
    s.graph(place(LABELED, left, unit=UNIT),
            [(a, b, {"style": "accent", "weight": str(rank[(a, b)])}) if (a, b) in rank
             else (a, b, {"style": "removed"}) for a, b in OPEN_EDGES],
            styles={"A": "soft"})
    s.card_centered(right, [(f"{i}  ({a}, {b})", "accent") for (a, b), i in rank.items()]
                    + ["(A, C)  closed, never visited"], title="edges in visit order")


# generic_bfs_edges docstring: a callback visits neighbors in reverse alphabetical order.
# A's children come D, C, B, so E is reached from C first and B-E is never a tree edge.
REV = {"A": (0, 0.9), "B": (1.3, 0), "C": (1.3, 0.9), "D": (1.3, 1.8), "E": (2.6, 0.45),
       "F": (2.6, 1.8)}
REV_EDGES = [("A", "B"), ("A", "C"), ("A", "D"), ("B", "E"), ("C", "E"), ("D", "F")]


@figure("generic_bfs_edges", "traversal", "Generic BFS edges",
        "A six-node graph searched breadth-first from A (outlined) with a callback that "
        "lists each node's neighbors in reverse alphabetical order. The tree edges are "
        "numbered in the accent color in discovery order: 1 A-D, 2 A-C, 3 A-B, 4 D-F and "
        "5 C-E. E is reached from C before B, so the edge B-E, drawn dashed, is not in the "
        "tree. The card lists the five (parent, child) pairs.")
def generic_bfs_edges(s: Scene) -> None:
    g, lab = _labelled(REV, REV_EDGES)

    def rev(node):
        return sorted(g.get_neighbors(node), key=lab, reverse=True)

    tree = [(lab(u), lab(v)) for u, v in g.generic_bfs_edges("A", neighbors=rev)]
    assert tree == [("A", "D"), ("A", "C"), ("A", "B"), ("D", "F"), ("C", "E")]
    left, right = compute(s, "g", 'g.generic_bfs_edges("A", neighbors=rev)')
    rank = {frozenset(e): i for i, e in enumerate(tree, 1)}
    s.graph(place(REV, left, unit=UNIT),
            [(a, b, {"style": "accent", "weight": str(rank[frozenset((a, b))])})
             if frozenset((a, b)) in rank else (a, b, {"style": "ghost"}) for a, b in REV_EDGES],
            styles={"A": "soft"})
    s.card_centered(right, [(f"{i}  ({a}, {b})", "accent") for i, (a, b) in enumerate(tree, 1)],
                    title="(parent, child) pairs")
