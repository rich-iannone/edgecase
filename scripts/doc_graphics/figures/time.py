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

The gaps between events and the split use `single`, as timelines: a row per
node, its name on the left, a tick at each of its events, and a shared time
axis under the rows.

- inter_event_times: the docstring's messages, in hours; each gap is an accent
  segment between two ticks, labeled with its length.
- burstiness: the docstring's posts, in minutes: Ann's bursts, Bo's even posts
  and the chat's, each row's burstiness on its right.
- split: the docstring's ratings, a column per day, each rating a node labeled
  with its film's initial. The parts are shaded bands, train `accent`, val
  `g2` and test `g3`, and each rating takes its part's color; u4, new after
  training, is marked under its name.

Motifs and cycles use `compute`: the docstring's graph on the left, each edge labeled with its
ID and its time, and the returned frame as a table on the right.

- motif_counts: the docstring's messages, in minutes, the reply pairs bowed apart, and the
  motifs found within ten minutes, `M12` and `M24`, with a row for the other 34.
- motifs: the same messages, and the three relays (a message from a to b, then one from b to
  c) in accent / g2 / g3, each edge colored by its relay. Edge 2, in two relays, is split
  into a bowed pair and labeled beside it, as in `path`.
- cycles: the docstring's transfers between accounts, in days, the two cycles within a week
  in accent and g2, and the other transfers muted.

Every figure rebuilds its docstring example and asserts the result.
"""

import datetime as dt
import itertools

from core import (
    EMPH_STROKE,
    R_SMALL,
    SIZE_LABEL,
    SIZE_NOTE,
    Box,
    Scene,
    compute,
    figure,
    multiples,
    place,
    single,
    transform,
)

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


# --- gaps between events, and splits --------------------------------------------------------

ROWS_X = (78, 600)  # the time axis of a timeline; the rows' names sit left of it


def _timeline(s: Scene, rows, lo: float, hi: float, ticks, *, x1: float = ROWS_X[1],
              axis_y: float = 160) -> callable:
    """Rows of events (name, y, times) on a shared time axis from `lo` to `hi`, with labeled
    `ticks` under it. Returns the axis's x of a time."""
    x0 = ROWS_X[0]

    def x(t):
        return x0 + (t - lo) / (hi - lo) * (x1 - x0)

    s.line(x0 - 6, axis_y, x1 + 6, axis_y, opacity=0.5, width=1, role="axis")
    for t in ticks:
        s.line(x(t), axis_y, x(t), axis_y + 4, opacity=0.5, width=1, role="axis")
        s.text(x(t), axis_y + 13, str(t), size=SIZE_NOTE, opacity=0.6)
    for name, y, times in rows:
        s.text(x0 - 16, y, name, size=SIZE_LABEL, mono=False, weight=600, anchor="end",
               role="name")
        s.line(x0 - 6, y, x1 + 6, y, opacity=0.18, width=1, role="axis")
        for t in times:
            s.line(x(t), y - 9, x(t), y + 9, width=EMPH_STROKE)
    return x


def _hours():
    import edgecase as ec
    import polars as pl

    messages = pl.DataFrame({
        "source": ["ann", "ann", "ann", "bo", "ann", "bo"],
        "target": ["bo", "cy", "bo", "cy", "bo", "ann"],
        "hour": [1, 2, 3, 10, 20, 21],
    })
    return ec.Graph(edges_df=messages, directed=True).set_time("hour")


@figure("inter_event_times", "time", "Times between events",
        "A timeline of hours 0 to 22 with a row for each of three people, a tick at each hour "
        "they sent or got a message. Ann's ticks are at 1, 2, 3, 20 and 21, Bo's at 1, 3, 10, "
        "20 and 21, and Cy's at 2 and 10. Between each tick and the next is a gap, drawn in the "
        "accent color and labeled with its length: Ann's are 1, 1, 17 and 1, Bo's 2, 7, 10 and "
        "1, and Cy's 8.")
def inter_event_times(s: Scene) -> None:
    g = _hours()
    frame = g.time.inter_event_times()
    assert frame["gap"].to_list() == [1, 1, 17, 1, 2, 7, 10, 1, 8]
    single(s, "g.time.inter_event_times()")
    events = g.get_edge_df(labels=True)
    rows = []
    for i, name in enumerate(("ann", "bo", "cy")):
        mine = events.filter((events["source"] == name) | (events["target"] == name))
        rows.append((name, 44 + 48 * i, sorted(mine["hour"])))
    x = _timeline(s, rows, 0, 22, range(0, 23, 2), x1=730)
    gaps = {name: list(rows["gap"]) for (name,), rows in frame.group_by("label")}
    for name, y, times in rows:
        assert [b - a for a, b in zip(times, times[1:])] == gaps[name]
        for a, b in zip(times, times[1:]):
            s.line(x(a) + 4, y, x(b) - 4, y, color="accent", width=EMPH_STROKE)
            s.text((x(a) + x(b)) / 2, y - 15, str(b - a), size=SIZE_NOTE)


BURSTS = [0, 2, 5, 240, 241, 245, 480, 484, 486]  # ann's posts, in minutes
EVERY_TWO_HOURS = [0, 120, 240, 360, 480, 600]  # bo's


@figure("burstiness", "time", "Burstiness",
        "A timeline of ten hours, in minutes, with three rows. Ann posts in three bursts, three "
        "posts a few minutes apart at the start, at 4 hours and at 8 hours, a burstiness of "
        "0.54. Bo posts every two hours, a burstiness of -1. The chat, with both people's "
        "posts, is between, at 0.23.")
def burstiness(s: Scene) -> None:
    import edgecase as ec
    import polars as pl

    posts = pl.DataFrame({
        "source": ["ann"] * len(BURSTS) + ["bo"] * len(EVERY_TWO_HOURS),
        "target": "chat",
        "minute": BURSTS + EVERY_TWO_HOURS,
    })
    g = ec.Graph(edges_df=posts, directed=True).set_time("minute")
    b = dict(g.time.burstiness().select("label", "burstiness").iter_rows())
    assert b["bo"] == -1 and b["bo"] < b["chat"] < b["ann"]
    single(s, "g.time.burstiness()")
    rows = [("ann", 44, BURSTS), ("bo", 92, EVERY_TWO_HOURS),
            ("chat", 140, sorted(BURSTS + EVERY_TWO_HOURS))]
    _timeline(s, rows, 0, 600, range(0, 601, 120), axis_y=166)
    for name, y, _ in rows:
        value = f"{b[name]:.2f}".replace("-", "−").replace("−1.00", "−1")
        s.text(640, y, f"B = {value}", size=SIZE_LABEL, anchor="start", color="accent",
               weight=600)


@figure("split", "time", "Split in order of time",
        "Ratings of three films (A, B and C) by four people over eight days, a row per person "
        "and a column per day. Days 1 to 4 are shaded as the training part (accent color), "
        "days 5 and 6 as the validation part (teal), and days 7 and 8 as the test part "
        "(violet), and each rating takes the color of its part. u4 is marked new: their "
        "ratings are on days 6 and 8, after training.")
def split(s: Scene) -> None:
    import edgecase as ec
    import polars as pl

    ratings = pl.DataFrame({
        "source": ["u1", "u2", "u1", "u3", "u2", "u4", "u3", "u4"],
        "target": ["Alien", "Brazil", "Clue", "Alien", "Alien", "Alien", "Brazil", "Clue"],
        "day": [1, 2, 3, 4, 5, 6, 7, 8],
    })
    g = ec.Graph(edges_df=ratings, directed=True).set_time("day")
    parts = g.time.split(train_end=5, val_end=7)
    assert [g.get_label_from_id(n) for n in parts.new_nodes] == ["u4"]
    single(s, "g.time.split(train_end=5, val_end=7)")
    x0, cell = ROWS_X[0], 80
    users = ["u1", "u2", "u3", "u4"]
    row_y = {u: 50 + 32 * i for i, u in enumerate(users)}
    names = {"train": "accent", "val": "g2", "test": "g3"}
    for (name, color), (a, b) in zip(names.items(), ((1, 5), (5, 7), (7, 9))):
        left, right = x0 + (a - 1) * cell + 1, x0 + (b - 1) * cell - 1
        s.rect(left, 30, right - left, 140, rx=4, stroke=None, fill="tint", fill_color=color,
               role="region")
        s.text((left + right) / 2, 20, name, size=SIZE_NOTE, weight=600)
    for day in range(1, 9):
        s.text(x0 + (day - 0.5) * cell, 178, str(day), size=SIZE_NOTE, opacity=0.6)
    for u, y in row_y.items():
        s.text(x0 - 16, y, u, size=SIZE_LABEL, mono=False, weight=600, anchor="end",
               role="name")
    s.text(x0 - 16, row_y["u4"] + 14, "new", size=SIZE_NOTE, anchor="end", color="accent")
    for part, color in zip(parts, names.values()):
        for u, film, day in part.get_edge_df(labels=True).select("source", "target", "day").rows():
            s.node(f"{u}{day}", x0 + (day - 0.5) * cell, row_y[u], film[0], style=color,
                   r=R_SMALL)


# --- motifs and cycles ----------------------------------------------------------------------

MESSAGES = {"ann": (1.2, 0), "bo": (0, 1.5), "cy": (2.4, 1.5)}
MESSAGES_EDGES = [("ann", "bo", 0), ("bo", "cy", 4), ("cy", "ann", 9), ("bo", "ann", 15),
                  ("ann", "cy", 18)]
REPLY_BEND = 14  # a message and its reply bow apart

# Two triangles that share B, the transfers between them along the top and bottom
ACCOUNTS = {"A": (0, 0), "B": (1.4, 0.8), "C": (0, 1.6), "D": (2.8, 1.6), "E": (2.8, 0)}
TRANSFERS = [("A", "B", 1), ("B", "C", 2), ("C", "A", 4), ("B", "D", 3), ("D", "E", 5),
             ("E", "B", 6), ("C", "D", 7), ("E", "A", 12)]


def _messages():
    import edgecase as ec
    import polars as pl

    messages = pl.DataFrame({"source": [a for a, _, _ in MESSAGES_EDGES],
                             "target": [b for _, b, _ in MESSAGES_EDGES],
                             "minute": [t for *_, t in MESSAGES_EDGES]})
    return ec.Graph(edges_df=messages, directed=True).set_time("minute")


def _bend(a: str, b: str) -> float:
    pairs = {frozenset(e[:2]) for e in MESSAGES_EDGES}
    replies = [p for p in pairs if sum(frozenset(e[:2]) == p for e in MESSAGES_EDGES) == 2]
    return REPLY_BEND if frozenset((a, b)) in replies else 0


@figure("motif_counts", "time", "Temporal motifs",
        "Messages between ann, bo and cy, each edge labeled with its ID and its minute: ann to "
        "bo at 0, bo to cy at 4, cy to ann at 9, bo to ann at 15 and ann to cy at 18. Within "
        "ten minutes, two motifs of three messages happen once each: M12 (a to b, c to b, b to "
        "a), in minutes 9 to 18, and M24 (a to b, b to c, c to a), in minutes 0 to 9. The table "
        "lists them with their patterns and counts, and the other 34 motifs with a count of 0.")
def motif_counts(s: Scene) -> None:
    import polars as pl

    counts = _messages().time.motif_counts(delta=10)
    found = counts.filter(pl.col("count") > 0)
    assert found.select("motif", "count").rows() == [("M12", 1), ("M24", 1)]
    left, right = compute(s, "g", "g.time.motif_counts(delta=10)")
    pos = place(MESSAGES, left, unit=UNIT)
    for k, (x, y) in pos.items():
        s.node(k, x, y)
    for i, (a, b, t) in enumerate(MESSAGES_EDGES, 1):
        s.edge(a, b, directed=True, bend=_bend(a, b), weight=f"{i}: {t}")
    rows = [["motif", "pattern", "count"]]
    rows += [[m, p, str(c)] for m, p, c in found.select("motif", "pattern", "count").rows()]
    rows.append([f"{counts.height - found.height} others", "", "0"])
    s.table_centered(right, rows, [72, 104, 44], highlight={(1, 0): "accent", (2, 0): "accent"})


@figure("motifs", "time", "Instances of a motif",
        "Messages between ann, bo and cy, each edge labeled with its ID and its minute: ann to "
        "bo at 0, bo to cy at 4, cy to ann at 9, bo to ann at 15 and ann to cy at 18. The "
        "pattern a to b, then b to c, within ten minutes, has three instances: ann, bo, cy by "
        "edges 1 and 2 (accent color), bo, cy, ann by edges 2 and 3 (teal), and bo, ann, cy "
        "by edges 4 and 5 (violet). Edge 2, in two of them, is drawn in both colors. The table "
        "lists each instance's nodes and edges.")
def motifs(s: Scene) -> None:
    found = _messages().time.motifs([("a", "b"), ("b", "c")], delta=10, labels=True)
    assert found["edges"].to_list() == [[1, 2], [2, 3], [4, 5]]
    left, right = compute(s, "g", 'g.time.motifs([("a","b"), ("b","c")], ...)')
    pos = place(MESSAGES, left, unit=UNIT)
    for k, (x, y) in pos.items():
        s.node(k, x, y)
    colors = ("accent", "g2", "g3")
    users = {i: [c for c, edges in zip(colors, found["edges"]) if i in edges]
             for i in range(1, len(MESSAGES_EDGES) + 1)}
    for i, (a, b, t) in enumerate(MESSAGES_EDGES, 1):
        label = f"{i}: {t}"
        if len(users[i]) == 2:  # in two instances: a bowed pair, labeled under it
            s.edge(a, b, directed=True, style=users[i][0], bend=-GAP)
            s.edge(a, b, directed=True, style=users[i][1], bend=GAP)
            (ax, ay), (bx, by) = pos[a], pos[b]
            s.text((ax + bx) / 2, (ay + by) / 2 + 17, label, size=SIZE_NOTE)
        else:
            s.edge(a, b, directed=True, style=users[i][0] if users[i] else "muted",
                   bend=_bend(a, b), weight=label)
    rows = [["a", "b", "c", "edges"]]
    rows += [[a, b, c, ", ".join(map(str, e))] for a, b, c, e in
             found.select("a", "b", "c", "edges").rows()]
    hl = {(i, 0): c for i, c in enumerate(colors, 1)}
    s.table_centered(right, rows, [40, 40, 40, 52], highlight=hl)


@figure("cycles", "time", "Temporal cycles",
        "Transfers between five accounts, A to E, each edge labeled with its ID and its day: A "
        "to B on day 1, B to C on 2, C to A on 4, B to D on 3, D to E on 5, E to B on 6, C to D "
        "on 7 and E to A on 12. Within a week, the money goes around two rings: A, B, C by "
        "edges 1, 2 and 3, on days 1 to 4 (accent color), and B, D, E by edges 4, 5 and 6, on "
        "days 3 to 6 (teal). The other transfers are muted. The table lists each cycle's "
        "nodes, edges, start and end.")
def cycles(s: Scene) -> None:
    import edgecase as ec
    import polars as pl

    transfers = pl.DataFrame({"source": [a for a, _, _ in TRANSFERS],
                              "target": [b for _, b, _ in TRANSFERS],
                              "day": [t for *_, t in TRANSFERS]})
    g = ec.Graph(edges_df=transfers, directed=True).set_time("day")
    found = g.time.cycles(delta=7, labels=True)
    assert found["edges"].to_list() == [[1, 2, 3], [4, 5, 6]]
    left, right = compute(s, "g", "g.time.cycles(delta=7)")
    pos = place(ACCOUNTS, left, unit=UNIT)
    colors = ("accent", "g2")
    edge_color = {i: c for c, edges in zip(colors, found["edges"]) for i in edges}
    for k, (x, y) in pos.items():
        s.node(k, x, y, style="default")
    for i, (a, b, t) in enumerate(TRANSFERS, 1):
        s.edge(a, b, directed=True, style=edge_color.get(i, "muted"), weight=f"{i}: {t}")
    rows = [["nodes", "edges", "start", "end"]]
    rows += [[", ".join(n), ", ".join(map(str, e)), str(a), str(b)] for n, e, a, b in
             found.select("nodes", "edges", "start", "end").rows()]
    hl = {(i, 0): c for i, c in enumerate(colors, 1)}
    s.table_centered(right, rows, [64, 52, 40, 36], highlight=hl)
