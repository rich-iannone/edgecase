"""Playing temporal graphs: `Graph.time.play()`, a frame for each window of time,
`Graph.time.play_arrival()`, a frame for each time journeys from a node reach others, and the
times in the tooltips of `plot()` and of the players."""

import datetime as dt
import html as html_mod
import json
import re

import edgecase as ec
import polars as pl
import pytest
from edgecase._animation import FIELDS
from edgecase.svg_renderer import _unpack_frames

DAYS = (1, 3, 6, 9, 13, 18, 22, 26, 30, 2)


def _calls(directed=True):
    calls = pl.DataFrame(
        {
            "caller": ["ann", "ann", "bo", "cy", "bo", "dee", "cy", "eli", "fay", "ann"],
            "callee": ["bo", "cy", "cy", "dee", "dee", "eli", "eli", "fay", "ann", "bo"],
            "on": [dt.date(2024, 5, d) for d in DAYS],
        }
    )
    return ec.Graph.from_events(
        calls, source="caller", target="callee", time="on", directed=directed
    )


def _spans():
    spans = pl.DataFrame(
        {"s": ["a", "b", "c", "a"], "t": ["b", "c", "d", "d"], "on": [1, 3, 4, 6]}
    ).with_columns(off=pl.Series([5, 4, 9, None]))
    return ec.Graph.from_events(spans, source="s", target="t", time="on", end="off", directed=False)


def _frames(player):
    """A player's frames, as its page rebuilds them."""
    page = player._repr_html_()
    packed = json.loads(re.search(r"var STEPS=(\[.*?\]);\n", page, re.S).group(1))
    return _unpack_frames(packed, FIELDS)


def _time(player):
    """What the page's `TIME` holds: the times, lifetimes and arrivals its tooltips show."""
    page = player._repr_html_()
    return json.loads(re.search(r"var TIME=(.*?), UNIT='", page, re.S).group(1))


def _places(player):
    found = re.findall(
        r'class="step-node" data-label="([^"]+)" cx="([\d.]+)" cy="([\d.]+)"', player.svg
    )
    return {label: (float(x), float(y)) for label, x, y in found}


def _pairs(frame):
    return {tuple(k.split("\0")): frame["pairs"][k][0] for k in map("\0".join, frame["edges"])}


def _tips(svg):
    """The tooltips of the marks of an SVG, in order."""
    found = re.findall(r"""data-attrs=(?:"([^"]+)"|'([^']+)')""", svg)
    return [json.loads(html_mod.unescape(a or b)) for a, b in found]


# --- play(): a frame for each window ----------------------------------------------------------


def test_play_has_a_frame_per_window_with_its_nodes_and_pairs():
    g = _calls()
    windows = g.time.windows(every="1w", nodes="existing")
    frames = _frames(g.time.play(every="1w", seed=1))
    assert len(frames) == len(windows) == 5
    assert [f["title"] for f in frames][:2] == [
        "2024-04-29 – 2024-05-06",
        "2024-05-06 – 2024-05-13",
    ]
    for frame, (_, _, view) in zip(frames, windows):
        labels = view._graph.get_all_labels()
        assert sorted(frame["nodes"]) == sorted(labels[n] for n in view.get_node_ids(limit=None))
        edges = view.get_edge_df().select("source", "target").rows()
        assert sorted(map(list, frame["edges"])) == sorted(
            map(list, {(labels[u], labels[v]) for u, v in edges})
        )
        assert sum(_pairs(frame).values()) == len(edges)


def test_play_puts_each_event_in_one_tumbling_window():
    g = _calls()
    frames = _frames(g.time.play(every="3d", seed=1))
    assert sum(sum(_pairs(f).values()) for f in frames) == g.count_edges()


def test_play_draws_a_pair_once_by_its_count():
    g = _calls()
    first = _frames(g.time.play(every="1w", seed=1))[0]
    # ann called bo twice in the first week, on the 1st and the 2nd
    assert _pairs(first) == {("ann", "bo"): 2, ("ann", "cy"): 1}
    meta = _time(g.time.play(every="1w", seed=1))
    count, earliest, latest = first["pairs"]["ann\0bo"]
    assert count == 2 and meta["most"] == 2
    assert (meta["times"][earliest], meta["times"][latest]) == ("2024-05-01", "2024-05-02")
    # Undirected, a pair's calls either way share a line
    calls = pl.DataFrame({"s": ["a", "b", "a"], "t": ["b", "a", "c"], "at": [1, 2, 3]})
    u = ec.Graph.from_events(calls, source="s", target="t", time="at", directed=False)
    assert _pairs(_frames(u.time.play(every=10, seed=1))[0]) == {("a", "b"): 2, ("a", "c"): 1}


def test_play_shows_spans_in_every_window_they_overlap():
    frames = _frames(_spans().time.play(every=2, seed=1))
    assert [f["title"] for f in frames] == ["0 – 2", "2 – 4", "4 – 6", "6 – 8", "8 – 10"]
    with_ab = [f["title"] for f in frames if ["a", "b"] in f["edges"]]
    # The span from 1 to 5, end not included
    assert with_ab == ["0 – 2", "2 – 4", "4 – 6"]
    # The open span from 6 is in every window from it on
    assert [f["title"] for f in frames if ["a", "d"] in f["edges"]] == ["6 – 8", "8 – 10"]
    times = _time(_spans().time.play(every=2, seed=1))["times"]
    assert "1 to 5" in times and "6 to open" in times


def test_play_shows_untimed_edges_only_when_always_present():
    frame = pl.DataFrame({"source": ["a", "b", "c"], "target": ["b", "c", "d"], "t": [None, 5, 8]})
    never = ec.Graph(edges_df=frame, directed=True).set_time("t")
    assert all(["a", "b"] not in f["edges"] for f in _frames(never.time.play(every=2, seed=1)))
    always = ec.Graph(edges_df=frame, directed=True).set_time("t", untimed="always")
    frames = _frames(always.time.play(every=2, seed=1))
    assert len(frames) == 3
    assert all(["a", "b"] in f["edges"] for f in frames)
    # An untimed edge has no time to show
    assert frames[0]["pairs"]["a\0b"] == [1, -1, -1]


def test_play_cumulative_builds_up():
    g = _calls()
    frames = _frames(g.time.play(every="1w", cumulative=True, seed=1))
    counts = [sum(_pairs(f).values()) for f in frames]
    assert counts == sorted(counts) and counts[-1] == g.count_edges()
    assert frames[-1]["title"] == "to 2024-06-03"
    assert frames[0]["narration"].startswith("3 edges between 2 pairs of nodes")


def test_play_fades_the_nodes_without_edges_in_a_window():
    g = _calls()
    frames = _frames(g.time.play(every="1w", seed=1))
    # ann's lifetime is inferred from the 1st on, so it's in the second week without a call
    assert frames[1]["idle"] == ["ann"]
    assert frames[1]["fresh"] == ["dee"]
    assert "1 node new; 1 node without edges" in frames[1]["narration"]
    active = _frames(g.time.play(every="1w", nodes="active", seed=1))
    assert not any(f["idle"] for f in active)
    assert sorted(active[1]["nodes"]) == ["bo", "cy", "dee"]
    everyone = _frames(g.time.play(every="1w", nodes="all", seed=1))
    assert all(len(f["nodes"]) == 6 for f in everyone)
    assert sorted(everyone[0]["idle"]) == ["dee", "eli", "fay"]


def test_play_follows_declared_lifetimes():
    g = ec.Graph.from_events(pl.DataFrame({"s": ["a"], "t": ["b"], "at": [5]}), "s", "t", "at")
    g.add_node("c")
    ids = {name: g.get_id_from_label(name) for name in "abc"}
    g.set_node_attrs("born", {ids["a"]: 1, ids["b"]: 2, ids["c"]: 3})
    g.set_node_attrs("gone", {ids["a"]: 9, ids["c"]: 4})
    g.set_time("at", node_time="born", node_end="gone")
    player = g.time.play(every=2, start=0, end=10, seed=1)
    frames = _frames(player)
    # c lives from 3 until 4, and a and b call each other at 5
    assert [sorted(f["nodes"]) for f in frames[:3]] == [["a"], ["a", "b", "c"], ["a", "b"]]
    assert sorted(frames[1]["idle"]) == ["a", "b", "c"] and frames[2]["idle"] == []
    assert _time(player)["life"] == {"a": "1 to 9", "b": "2 to open", "c": "3 to 4"}


def test_play_over_stages_names_frames_by_them():
    stages = ["s1", "s2", "s3", "s4"]
    frame = pl.DataFrame({"s": ["a", "b", "c"], "t": ["b", "c", "a"], "at": ["s1", "s2", "s4"]})
    g = ec.Graph.from_events(frame, source="s", target="t", time="at", order=stages)
    frames = _frames(g.time.play(every=1, seed=1))
    assert [f["title"] for f in frames] == stages
    assert frames[2]["narration"].startswith("No edges")
    assert _time(g.time.play(every=1, seed=1))["times"] == ["s1", "s2", "s4"]


def test_play_keeps_the_nodes_in_place_and_follows_the_seed():
    g = _calls()
    one = g.time.play(every="1w", seed=1)
    assert set(_places(one)) == {"ann", "bo", "cy", "dee", "eli", "fay"}
    assert _places(one) == _places(g.time.play(every="1w", seed=1))
    assert _places(one) != _places(g.time.play(every="1w", seed=2))
    # A line for each pair that any window shows, and no more
    lines = re.findall(r'<line class="step-edge" data-src="([^"]+)" data-tgt="([^"]+)"', one.svg)
    assert len(lines) == len(set(lines)) == 9


def test_play_is_a_player_of_windows():
    page = _calls().time.play(every="1w", seed=1)._repr_html_()
    assert "Window 1 / 5" in page
    assert "function drawTime(" in page
    assert "function drawTime(" not in _calls().play()._repr_html_()


def test_play_is_checked():
    g = _calls()
    with pytest.raises(ValueError, match="30 frames, more than max_frames=20; .*every="):
        g.time.play(every="1d", max_frames=20)
    with pytest.raises(TypeError, match="max_frames= must be a whole number"):
        g.time.play(every="1w", max_frames=2.5)
    with pytest.raises(ValueError, match="no windows to play"):
        g.time.play(every="1d", start="2024-05-03", end="2024-05-03")
    with pytest.raises(ValueError, match="nodes="):
        g.time.play(every="1w", nodes="some")
    with pytest.raises(ValueError):
        ec.Graph(edges_df=pl.DataFrame({"source": ["a"], "target": ["b"]})).time.play(every=1)


def test_play_of_200_windows_stays_small():
    n = 60
    events = pl.DataFrame(
        {
            "s": [k % n for k in range(2000)],
            "t": [(k * 7 + 1) % n for k in range(2000)],
            "at": [k % 1000 for k in range(2000)],
        }
    )
    g = ec.Graph.from_events(events, source="s", target="t", time="at")
    player = g.time.play(every=5, seed=1)
    frames = _frames(player)
    assert len(frames) == 200
    packed = re.search(r"var STEPS=(\[.*?\]);\n", player._repr_html_(), re.S).group(1)
    assert len(packed) < 250_000


# --- play_arrival(): a frame for each time of arrival ----------------------------------------


def test_play_arrival_has_a_frame_per_arrival():
    g = _calls()
    table = g.time.earliest_arrival("ann")
    frames = _frames(g.time.play_arrival("ann", seed=1))
    assert [f["title"] for f in frames] == ["ann"] + [
        d.isoformat() for d in table["arrival"].to_list()[1:]
    ]
    assert frames[0]["reached"] == ["ann"] and frames[0]["narration"] == "Leaving ann"
    assert sorted(frames[-1]["reached"]) == sorted(table["label"].to_list())
    for before, after in zip(frames, frames[1:]):
        assert set(before["reached"]) < set(after["reached"])
    # The whole graph, in every frame
    assert all(len(f["nodes"]) == 6 and len(f["edges"]) == 9 for f in frames)
    assert frames[4]["narration"] == "At 2024-05-18: eli reached (5 of 6 so far)"


def test_play_arrival_picks_out_the_hops():
    g = _calls()
    frames = _frames(g.time.play_arrival("ann", seed=1))
    assert sorted(frames[-1]["hops"]) == [
        ["ann", "bo"],
        ["ann", "cy"],
        ["cy", "dee"],
        ["dee", "eli"],
        ["eli", "fay"],
    ]
    meta = _time(g.time.play_arrival("ann", seed=1))
    assert meta["hops"]["cy\0dee"] == "the hop that reaches dee"
    assert meta["reach"]["dee"] == [3, "reached at 2024-05-09, after 2 hops"]
    assert meta["reach"]["ann"] == [0, "the source"]


def test_play_arrival_stops_at_the_deadline():
    g = _calls()
    frames = _frames(g.time.play_arrival("ann", deadline=dt.date(2024, 5, 20), seed=1))
    assert sorted(frames[-1]["reached"]) == ["ann", "bo", "cy", "dee", "eli"]
    assert frames[-1]["narration"].endswith("; 1 node never reached")
    with pytest.raises(ValueError, match="6 frames, more than max_frames=3; .*deadline="):
        g.time.play_arrival("ann", max_frames=3)


def test_play_arrival_from_a_start_and_from_the_beginning():
    g = _calls()
    frames = _frames(g.time.play_arrival("bo", start=dt.date(2024, 5, 4), seed=1))
    assert frames[0]["title"] == "bo, 2024-05-04"
    assert frames[0]["narration"] == "Leaving bo at 2024-05-04"
    frame = pl.DataFrame(
        {"source": ["a", "b", "c"], "target": ["b", "c", "d"], "t": [None, 5, None]}
    )
    always = ec.Graph(edges_df=frame, directed=True).set_time("t", untimed="always")
    frames = _frames(always.time.play_arrival("a", seed=1))
    assert [f["title"] for f in frames] == ["a", "From the beginning", "5", "6"]
    assert sorted(frames[1]["reached"]) == ["a", "b"]


def test_play_arrival_over_spans_and_stages():
    frames = _frames(_spans().time.play_arrival("d", seed=1))
    # b-c ends at 4, before c is reached
    assert [f["title"] for f in frames] == ["d", "4", "6"]
    assert sorted(frames[-1]["reached"]) == ["a", "c", "d"]
    stages = ["s1", "s2", "s3"]
    frame = pl.DataFrame({"s": ["a", "b"], "t": ["b", "c"], "at": ["s1", "s3"]})
    g = ec.Graph.from_events(frame, source="s", target="t", time="at", order=stages)
    assert [f["title"] for f in _frames(g.time.play_arrival("a", seed=1))] == ["a", "s1", "s3"]


def test_play_arrival_needs_a_node():
    with pytest.raises(ec.errors.NodeNotFoundError):
        _calls().time.play_arrival("zed")


# --- Times in the tooltips --------------------------------------------------------------------


def test_plot_tooltips_write_out_the_times():
    tips = _tips(_calls().plot(seed=1).svg)
    edges = [t for t in tips if "edge" in t]
    assert sorted(t["on"] for t in edges)[:2] == ["2024-05-01", "2024-05-02"]
    lives = {t["label"]: t["lifetime"] for t in tips if "lifetime" in t}
    assert lives["dee"] == "2024-05-09 to open, inferred"
    spans = [t for t in _tips(_spans().plot(seed=1).svg) if "edge" in t]
    assert sorted((t["on"], t["off"]) for t in spans) == [
        ("1", "5"),
        ("3", "4"),
        ("4", "9"),
        ("6", "open"),
    ]


def test_plot_tooltips_share_a_precision_and_show_declared_lifetimes():
    at = [dt.datetime(2024, 1, 1, 9, 30), dt.datetime(2024, 1, 1, 10, 15)]
    frame = pl.DataFrame({"s": ["x", "y"], "t": ["y", "z"], "at": at})
    g = ec.Graph.from_events(frame, "s", "t", "at")
    g.set_node_attrs("born", {g.get_id_from_label("x"): dt.datetime(2024, 1, 1, 8)})
    g.set_time("at", node_time="born")
    tips = _tips(g.plot(seed=1).svg)
    assert sorted(t["at"] for t in tips if "edge" in t) == ["2024-01-01 09:30", "2024-01-01 10:15"]
    x = next(t for t in tips if t.get("label") == "x")
    assert x["born"] == "2024-01-01 08:00" and x["lifetime"] == "2024-01-01 08:00 to open"
    # A time to the second makes them all to the second
    seconds = frame.with_columns(pl.Series("at", [at[0], at[1] + dt.timedelta(seconds=5)]))
    tips = _tips(ec.Graph.from_events(seconds, "s", "t", "at").plot(seed=1).svg)
    assert sorted(t["at"] for t in tips if "edge" in t) == [
        "2024-01-01 09:30:00",
        "2024-01-01 10:15:05",
    ]


def test_plot_tooltips_over_stages_and_without_time():
    stages = ["s1", "s2", "s3"]
    frame = pl.DataFrame({"s": ["a", "b"], "t": ["b", "c"], "at": ["s1", "s3"]})
    g = ec.Graph.from_events(frame, source="s", target="t", time="at", order=stages)
    tips = _tips(g.plot(seed=1).svg)
    assert sorted(t["at"] for t in tips if "edge" in t) == ["s1", "s3"]
    assert {t["label"]: t["lifetime"] for t in tips if "lifetime" in t}["c"] == (
        "s3 to open, inferred"
    )
    plain = ec.Graph(edges_df=pl.DataFrame({"source": ["a"], "target": ["b"]}))
    assert not any("lifetime" in t for t in _tips(plain.plot(seed=1).svg))


def test_the_players_tooltips_have_the_lifetimes_and_times():
    meta = _time(_calls().time.play(every="1w", seed=1))
    assert meta["mode"] == "windows"
    assert meta["life"]["fay"] == "2024-05-26 to open, inferred"
    assert meta["times"][:3] == ["2024-05-01", "2024-05-02", "2024-05-03"]
    page = _calls().time.play(every="1w", seed=1)._repr_html_()
    assert "function timeNodeTip(" in page and "function timeEdgeTip(" in page
