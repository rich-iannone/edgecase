"""Time: views of windows of time and journeys that respect time, from `Graph.time`.

Views (`window`, `until`, `at`) use `transform`: the docstring's graph on the
left, each edge labeled with its time, and the view on the right on the same
layout, the edges and nodes it keeps `accent` and the rest `removed`
(dashed), as for the extractions in transforms.py.

Journeys use `compute`. Left: the docstring's graph, each edge labeled with its
ID and its time (`1: Jan 2` for an event, `1: 0–10` for a transit span that
departs at 0 and arrives at 10). The node the journeys start from or lead to
is `soft`; the nodes a journey reaches and the edges it takes are `accent`,
everything else `muted`. Right: the returned frame as a table, its `via` and
`edge` columns naming the labeled edges.

- CALLS: the window and earliest_arrival docstrings' phone calls, A -> B on the 2nd,
  B -> C on the 1st, B -> D on the 3rd and C -> D on the 4th. C can't be
  reached (B called C before A called B), so it stays muted. The window of
  Jan 2 and 3 keeps A -> B and B -> D, and drops C, which had no call then.
- LINE: until's path A - B - C - D at times 1, 2, 3; until(2) drops D.
- JOBS: at's jobs as presence spans (Cy's still open); at(2020) keeps only Bo
  at Acme, since Ann's job ended at the start of 2020.
- TRAINS: the latest_departure and path docstrings' trains, in minutes after
  8:00. latest_departure draws the latest journeys to W by 25 as a tree;
  path draws three journeys from U to W in accent / g2 / g3 (with
  min_wait=3, the latest, and the fastest), the edge U -> V shared by two of
  them split into a bowed pair and labeled beside it; V, on two of them,
  keeps the default style.

`communities` uses `multiples`: the docstring's two triangles on each of three
days, apart, all in touch, and apart again, each community behind a hull. A
community's color is its ID, which lasts from day to day: 0 `accent`, 1 `g2`,
2 `g3`. So the merge keeps the accent of community 0, and in the split, A, B
and C keep it while D, E and F take the new ID's g3.

Every figure rebuilds its docstring example and asserts the result.
"""

import datetime as dt
import itertools

from core import SIZE_LABEL, SIZE_NOTE, Box, Scene, compute, figure, multiples, place, transform

UNIT = 72
GAP = 5  # apex offset (px) of each stroke when two journeys share an edge

CALLS = {"A": (0, 0.8), "B": (1.8, 0.8), "C": (3.4, 0), "D": (3.4, 1.6)}
CALLS_EDGES = [("A", "B", "Jan 2"), ("B", "C", "Jan 1"), ("B", "D", "Jan 3"),
               ("C", "D", "Jan 4")]

TRAINS = {"U": (0, 1.3), "V": (1.6, 0), "W": (3.2, 1.3)}
TRAINS_EDGES = [("U", "V", 0, 10), ("V", "W", 11, 20), ("V", "W", 14, 22), ("U", "W", 5, 30)]
BENDS = [0, 18, -18, 0]  # the two trains from V to W bow apart

LINE = {"A": (0, 0), "B": (1.3, 0), "C": (2.6, 0), "D": (3.9, 0)}
LINE_EDGES = [("A", "B", 1), ("B", "C", 2), ("C", "D", 3)]

JOBS = {"Ann": (0, 0), "Bo": (0, 1.3), "Cy": (0, 2.4), "Acme": (2.6, 0.65), "Bolt": (2.6, 2.4)}
JOBS_NAME_AT = {"Ann": "w", "Bo": "w", "Cy": "w", "Acme": "e", "Bolt": "e"}
JOBS_EDGES = [("Ann", "Acme", 2015, 2020), ("Bo", "Acme", 2019, 2023), ("Cy", "Bolt", 2021, None)]

# A hexagon, A, B, C down its left side and D, E, F up its right, so no edge of the six's
# all-pairs day passes through a node
GROUPS = {"A": (-0.6, -0.9), "B": (-1.3, 0), "C": (-0.6, 0.9), "D": (0.6, 0.9), "E": (1.3, 0),
          "F": (0.6, -0.9)}
TRIANGLES = [("A", "B"), ("B", "C"), ("C", "A"), ("D", "E"), ("E", "F"), ("F", "D")]
EVERYONE = list(itertools.combinations("ABCDEF", 2))
IDS = ("accent", "g2", "g3")  # a community's color is its ID


def _calls():
    import edgecase as ec
    import polars as pl

    day = [dt.date(2024, 1, int(w[-1])) for _, _, w in CALLS_EDGES]
    calls = pl.DataFrame({"source": [a for a, _, _ in CALLS_EDGES],
                          "target": [b for _, b, _ in CALLS_EDGES], "day": day})
    return ec.Graph(edges_df=calls, directed=True).set_time("day")


def _trains():
    import edgecase as ec
    import polars as pl

    trains = pl.DataFrame({"source": [a for a, _, _, _ in TRAINS_EDGES],
                           "target": [b for _, b, _, _ in TRAINS_EDGES],
                           "dep": [d for _, _, d, _ in TRAINS_EDGES],
                           "arr": [r for _, _, _, r in TRAINS_EDGES]})
    return ec.Graph(edges_df=trains, directed=True).set_time("dep", end="arr", span="transit")


def _view(s: Scene, coords, edges, view, *, directed: bool, names=None) -> None:
    """Draw `edges` (a, b, label) on the left and `view` (a `Graph`) on the right.

    With `names` (node -> "w" or "e"), the labels are set beside the nodes, dimmed
    on the right for the nodes the view drops.
    """
    frame = view.get_edge_df(labels=True)
    kept = set(zip(frame["source"], frame["target"]))
    nodes = set(view.get_node_df()["label"])
    s.graph(coords[0], [(a, b, {"weight": w}) for a, b, w in edges], directed=directed,
            labels=names is None, prefix="l.")
    s.graph(coords[1], [(a, b, {"weight": w, "style": "accent"} if (a, b) in kept
                         else {"style": "removed"}) for a, b, w in edges],
            directed=directed, styles={k: "accent" if k in nodes else "removed"
                                       for k in coords[1]}, labels=names is None, prefix="r.")
    for p in ("l.", "r.") if names else ():
        for k, where in names.items():
            n = s.nodes[p + k]
            dx = n.r + 5 if where == "e" else -(n.r + 5)
            s.text(n.x + dx, n.y, k, size=SIZE_LABEL, mono=False, weight=600, role="name",
                   anchor="start" if where == "e" else "end",
                   opacity=0.45 if p == "r." and k not in nodes else 1)


def _both(coords, left, right, unit: float = UNIT):
    return place(coords, left, unit=unit), place(coords, right, unit=unit)


@figure("window", "time", "Window of time",
        "Phone calls between A, B, C and D, each edge labeled with its day: A to B on Jan 2, B "
        "to C on Jan 1, B to D on Jan 3 and C to D on Jan 4. The view of Jan 2 and 3 keeps A "
        "to B and B to D (accent color); the calls on Jan 1 and Jan 4 are dropped (dashed), "
        "and so is C, which had no call on those days.")
def window(s: Scene) -> None:
    view = _calls().time.window("2024-01-02", "2024-01-04")
    assert view.get_edge_df()["id"].to_list() == [1, 3]
    left, right = transform(s, "g", 'g.time.window("2024-01-02", "2024-01-04")')
    _view(s, _both(CALLS, left, right), CALLS_EDGES, view, directed=True)


@figure("until", "time", "Up to a time",
        "A path A, B, C, D whose edges are at times 1, 2 and 3. The view up to time 2, "
        "including it, keeps A to B and B to C (accent color); the edge at 3 and D are "
        "dropped (dashed).")
def until(s: Scene) -> None:
    import edgecase as ec
    import polars as pl

    edges = pl.DataFrame({"source": [a for a, _, _ in LINE_EDGES],
                          "target": [b for _, b, _ in LINE_EDGES],
                          "t": [t for *_, t in LINE_EDGES]})
    view = ec.Graph(edges_df=edges).set_time("t").time.until(2)
    assert view.count_edges() == 2
    left, right = transform(s, "g", "g.time.until(2)")
    _view(s, _both(LINE, left, right), LINE_EDGES, view, directed=False)


@figure("at", "time", "At one time",
        "Three jobs as spans of years: Ann at Acme from 2015 to 2020, Bo at Acme from 2019 to "
        "2023, and Cy at Bolt since 2021, still current. The view at 2020 keeps only Bo at Acme "
        "(accent color): Ann's job ended at the start of 2020 and Cy's hadn't begun, so they "
        "are dropped (dashed), with Bolt.")
def at(s: Scene) -> None:
    import edgecase as ec
    import polars as pl

    jobs = pl.DataFrame({"source": [a for a, *_ in JOBS_EDGES],
                         "target": [b for _, b, *_ in JOBS_EDGES],
                         "since": [x for *_, x, _ in JOBS_EDGES],
                         "until": [y for *_, y in JOBS_EDGES]})
    g = ec.Graph(edges_df=jobs, directed=True).set_time("since", end="until")
    view = g.time.at(2020)
    assert view.get_edge_df(labels=True)["source"].to_list() == ["Bo"]
    left, right = transform(s, "g", "g.time.at(2020)")
    edges = [(a, b, f"{x}–{'' if y is None else y}") for a, b, x, y in JOBS_EDGES]
    lb, rb = (Box(b.x0 + 36, b.y0, b.x1 - 44, b.y1) for b in (left, right))  # room for names
    _view(s, _both(JOBS, lb, rb), edges, view, directed=True, names=JOBS_NAME_AT)


def _rows(frame, col: str, fmt) -> list[list[str]]:
    """The table of a journey frame: label, time, hops, via."""
    rows = [["label", col, "hops", "via"]]
    for r in frame.iter_rows(named=True):
        rows.append([r["label"], "·" if r[col] is None else fmt(r[col]), str(r["hops"]),
                     "·" if r["via"] is None else str(r["via"])])
    return rows


@figure("earliest_arrival", "time", "Earliest arrival",
        "Phone calls between A, B, C and D, each edge labeled with its day: A to B on Jan 2, B "
        "to C on Jan 1, B to D on Jan 3 and C to D on Jan 4. From the source A (outlined), B "
        "is reached on Jan 2 by edge 1 and D on Jan 3 by edge 3 (accent color). C stays muted: "
        "B called C on Jan 1, before A called B. The table lists label, arrival, hops and via.")
def earliest_arrival(s: Scene) -> None:
    found = _calls().time.earliest_arrival("A")
    taken = {1, 3}
    assert found["label"].to_list() == ["A", "B", "D"]
    assert found["via"].to_list() == [None, 1, 3]
    assert found["arrival"].to_list() == [None, dt.date(2024, 1, 2), dt.date(2024, 1, 3)]
    left, right = compute(s, "g", 'g.time.earliest_arrival("A")')
    reached = set(found["label"].to_list()) - {"A"}
    pos = place(CALLS, left, unit=UNIT)
    for k, (x, y) in pos.items():
        s.node(k, x, y, style="soft" if k == "A" else "accent" if k in reached else "muted")
    for i, (a, b, w) in enumerate(CALLS_EDGES, 1):
        s.edge(a, b, directed=True, style="accent" if i in taken else "muted", weight=f"{i}: {w}")
    rows = _rows(found, "arrival", lambda d: d.strftime("%b %-d"))
    s.table_centered(right, rows, [48, 64, 44, 40])


@figure("latest_departure", "time", "Latest departure",
        "Trains between stations U, V and W, each edge labeled with its departure and arrival "
        "in minutes: U to V 0 to 10, V to W 11 to 20 and 14 to 22, and U to W 5 to 30. To reach "
        "the target W (outlined) by 25, V can be left as late as 14 by edge 3 and U at 0 by "
        "edge 1 (accent color); the direct train from U arrives at 30, too late. The table "
        "lists label, departure, hops and via.")
def latest_departure(s: Scene) -> None:
    found = _trains().time.latest_departure("W", deadline=25)
    taken = {1, 3}
    assert found["label"].to_list() == ["W", "V", "U"]
    assert found["departure"].to_list() == [25, 14, 0]
    assert found["via"].to_list() == [None, 3, 1]
    left, right = compute(s, "g", 'g.time.latest_departure("W", deadline=25)')
    pos = place(TRAINS, left, unit=UNIT)
    for k, (x, y) in pos.items():
        s.node(k, x, y, style="soft" if k == "W" else "accent")
    for i, ((a, b, d, r), bend) in enumerate(zip(TRAINS_EDGES, BENDS), 1):
        s.edge(a, b, directed=True, style="accent" if i in taken else "muted", bend=bend,
               weight=f"{i}: {d}–{r}")
    s.table_centered(right, _rows(found, "departure", str), [48, 72, 44, 40])


@figure("path", "time", "One journey",
        "Trains between stations U, V and W, each edge labeled with its departure and arrival "
        "in minutes: U to V 0 to 10, V to W 11 to 20 and 14 to 22, and U to W 5 to 30. Three "
        "journeys from U (outlined) to W (outlined): the earliest with at least 3 minutes to "
        "change takes edges 1 and 3 (accent color), the latest takes edge 4 (teal), and the "
        "fastest takes edges 1 and 2 (violet). The table lists each with its edges, departure "
        "and arrival.")
def path(s: Scene) -> None:
    g = _trains()
    calls = [("min_wait=3", dict(min_wait=3)), ("latest", dict(objective="latest")),
             ("fastest", dict(objective="fastest"))]
    found = [(name, g.time.path("U", "W", **kw)) for name, kw in calls]
    assert [f["edge"].to_list() for _, f in found] == [[1, 3], [4], [1, 2]]
    left, right = compute(s, "g", 'g.time.path("U", "W", ...)')
    pos = place(TRAINS, left, unit=UNIT)
    for k, (x, y) in pos.items():
        s.node(k, x, y, style="soft" if k in ("U", "W") else "default")
    colors = ("accent", "g2", "g3")
    users = {i: [c for c, (_, f) in zip(colors, found) if i in f["edge"].to_list()]
             for i in range(1, len(TRAINS_EDGES) + 1)}
    for i, ((a, b, d, r), bend) in enumerate(zip(TRAINS_EDGES, BENDS), 1):
        label = f"{i}: {d}–{r}"
        if len(users[i]) == 2:  # shared: a bowed pair, labeled beside it (outside the triangle)
            s.edge(a, b, directed=True, style=users[i][0], bend=-GAP)
            s.edge(a, b, directed=True, style=users[i][1], bend=GAP)
            (ax, ay), (bx, by) = pos[a], pos[b]
            s.text((ax + bx) / 2 - 12, (ay + by) / 2 - 10, label, size=SIZE_NOTE, anchor="end")
        else:
            s.edge(a, b, directed=True, style=users[i][0] if users[i] else "muted", bend=bend,
                   weight=label)
    rows = [["path(...)", "edges", "dep", "arr"]]
    for name, f in found:
        rows.append([name, ", ".join(map(str, f["edge"])), str(f["departure"][0]),
                     str(f["arrival"][-1])])
    hl = {(i, 0): c for i, c in enumerate(colors, 1)}
    s.table_centered(right, rows, [84, 50, 36, 36], highlight=hl)


@figure("communities", "time", "Communities over time",
        "Six people, A to F, on three days. On day 1, A, B and C message each other, and so do "
        "D, E and F: two communities are born, 0 (accent color) and 1 (teal). On day 2 "
        "everyone is in touch, and the two merge into one community, which keeps the ID 0. On "
        "day 3 they're apart again, and the community splits: A, B and C keep the ID 0, and D, "
        "E and F get a new ID, 2 (violet).")
def communities(s: Scene) -> None:
    import edgecase as ec
    import polars as pl

    days = (TRIANGLES, EVERYONE, TRIANGLES)
    rows = [(a, b, day) for day, pairs in enumerate(days, 1) for a, b in pairs]
    edges = pl.DataFrame(rows, schema=["source", "target", "t"], orient="row")
    evo = ec.Graph(edges_df=edges).set_time("t").time.windows(every=1).communities("cmty_louvain")
    assert evo.events["event"].to_list() == ["birth", "birth", "merge", "merge", "split", "split"]
    boxes = multiples(s, ("day 1: two births", "day 2: a merge", "day 3: a split"))
    for day, (box, pairs) in enumerate(zip(boxes, days), 1):
        found = evo.membership.filter(pl.col("start") == day)
        ids = dict(found.select("label", "community").iter_rows())
        grp = {k: IDS[c] for k, c in ids.items()}
        s.graph(place(GROUPS, box), [(a, b, {"style": grp[a]} if ids[a] == ids[b] else {})
                                     for a, b in pairs], styles=grp, prefix=f"d{day}.")
        for c in sorted(set(ids.values())):
            s.hull([f"d{day}.{k}" for k, v in ids.items() if v == c], IDS[c])
