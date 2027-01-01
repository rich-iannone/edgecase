"""Drawing temporal graphs: times on `plot()`'s color scales (`color_by=`, `edge_color_by=`,
`edge_color_scale=`) and edges' opacity by an attribute (`edge_opacity_by=`), the timeline of
`Graph.time.plot_timeline()`, and the small multiples of `TimeWindows.plot()`."""

import datetime as dt
import html as html_mod
import json
import re

import edgecase as ec
import polars as pl
import pytest
from edgecase import _timeline
from edgecase.svg_renderer import SEQUENTIAL_STOPS, _scale_color

DAYS = (1, 3, 6, 9, 13, 18, 22, 26, 30)


def _calls(directed=True):
    calls = pl.DataFrame(
        {
            "caller": ["ann", "ann", "bo", "cy", "bo", "dee", "cy", "eli", "fay"],
            "callee": ["bo", "cy", "cy", "dee", "dee", "eli", "eli", "fay", "ann"],
            "on": [dt.date(2024, 5, d) for d in DAYS],
            "kind": ["voice", "text", "voice", "text", "voice", "voice", "text", "text", "voice"],
            "year": [2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009],
        }
    )
    return ec.Graph.from_events(
        calls, source="caller", target="callee", time="on", directed=directed
    )


def _tips(svg):
    """The tooltips of the marks of an SVG, in order."""
    return [json.loads(html_mod.unescape(m)) for m in re.findall(r'data-attrs="([^"]+)"', svg)]


def _edge_tips(svg):
    return [t for t in _tips(svg) if "id" in t and "edge" in t]


def _rows(svg):
    """The labels of a timeline's rows, top to bottom."""
    return [t["node"] for t in _tips(svg) if set(t) <= {"node", "lifetime"}]


# --- plot(): times on color scales, and opacity by an attribute ------------------------------


def test_edge_color_by_times_puts_them_on_the_sequential_scale():
    svg = _calls().plot(edge_color_by="on", seed=1, theme="light").svg
    assert "linearGradient" in svg
    # The legend's ends are the earliest and the latest times
    assert ">2024-05-01<" in svg and ">2024-05-30<" in svg
    # Each edge's stroke, by its time: the earliest lightest, the latest darkest
    strokes = dict(
        (json.loads(html_mod.unescape(tip))["on"], color)
        for color, tip in re.findall(
            r'<g opacity="[\d.]+"><line [^>]*stroke="(#[0-9a-f]+)".*?data-attrs=\'([^\']+)\'',
            svg,
            re.S,
        )
    )
    assert len(strokes) == 9
    assert strokes["2024-05-01"] == _scale_color(SEQUENTIAL_STOPS, 0.0)[0]
    assert strokes["2024-05-30"] == _scale_color(SEQUENTIAL_STOPS, 1.0)[0]


def test_color_by_node_times_labels_the_ramp_with_them():
    g = _calls()
    ids = g.get_node_ids(limit=None)
    joined = {
        n: dt.datetime(2020, 1, 1, 9, 30) + dt.timedelta(days=30 * k) for k, n in enumerate(ids)
    }
    g.set_node_attrs("joined", joined, nodes=ids)
    svg = g.plot(color_by="joined", seed=1, theme="light").svg
    assert "linearGradient" in svg
    assert ">2020-01-01 09:30<" in svg
    assert f">{max(joined.values()):%Y-%m-%d %H:%M}<" in svg


def test_edge_color_scale_puts_whole_numbers_on_a_scale():
    g = _calls()
    assert "linearGradient" not in g.plot(edge_color_by="year", seed=1, theme="light").svg
    svg = g.plot(edge_color_by="year", edge_color_scale="sequential", seed=1, theme="light").svg
    assert "linearGradient" in svg
    assert ">2001<" in svg and ">2009<" in svg


def test_edge_color_scale_is_checked():
    g = _calls()
    with pytest.raises(ValueError, match="Unknown edge_color_scale 'rainbow'"):
        g.plot(edge_color_by="year", edge_color_scale="rainbow")
    with pytest.raises(ValueError, match="edge_color_scale='diverging' needs numbers"):
        g.plot(edge_color_by="on", edge_color_scale="diverging")
    with pytest.raises(ValueError, match="edge_color_scale='sequential' needs numeric values"):
        g.plot(edge_color_by="kind", edge_color_scale="sequential")
    with pytest.raises(ValueError, match="no edge or node has an attribute 'nope'"):
        g.plot(edge_color_by="nope")


def test_edge_opacity_by_runs_from_a_little_to_the_base_opacity():
    g = _calls()
    found = re.findall(r'<g opacity="([\d.]+)">', g.plot(edge_opacity_by="on", seed=1).svg)
    assert len(found) == g.count_edges()
    # Under the default opacity, the latest edge is opaque
    assert min(map(float, found)) == pytest.approx(0.15)
    assert max(map(float, found)) == pytest.approx(1.0)
    svg = g.plot(edge_opacity_by="year", edge_opacity=0.8, seed=1).svg
    found = sorted(map(float, re.findall(r'<g opacity="([\d.]+)">', svg)))
    assert found[0] == pytest.approx(0.12) and found[-1] == pytest.approx(0.8)
    assert found == sorted(found)


def test_edge_opacity_by_gives_edges_without_a_value_the_base():
    g = _calls()
    g.set_edge_attrs("w", {1: 1.0, 2: 3.0})
    svg = g.plot(edge_opacity_by="w", edge_opacity=0.5, seed=1).svg
    found = sorted(map(float, re.findall(r'<g opacity="([\d.]+)">', svg)))
    assert found[0] == pytest.approx(0.075)
    assert found.count(0.5) == len(found) - 1


def test_edge_opacity_by_needs_an_attribute_some_edge_has():
    with pytest.raises(ValueError, match="edge_opacity_by='nope': no edge has an attribute 'nope'"):
        _calls().plot(edge_opacity_by="nope")


# --- The timeline -----------------------------------------------------------------------------


def test_the_timeline_has_a_row_per_node_by_first_appearance():
    svg = _calls().time.plot_timeline(theme="light").svg
    assert _rows(svg) == ["ann", "bo", "cy", "dee", "eli", "fay"]
    assert 'aria-label="A timeline of 6 nodes and 9 timed edges"' in svg
    tips = _edge_tips(svg)
    assert [t["time"] for t in tips] == [f"2024-05-{d:02d}" for d in DAYS]
    assert tips[0]["edge"] == "ann → bo"
    # Each edge's line goes down its column, to an arrowhead
    assert svg.count("<polygon") == 9


def test_the_timeline_orders_rows_by_label_or_attribute():
    g = _calls()
    assert _rows(g.time.plot_timeline(order="label").svg) == sorted(
        _rows(g.time.plot_timeline().svg)
    )
    ids = g.get_node_ids(limit=None)
    labels = g._graph.get_all_labels()
    team = {n: "b" if labels[n] in ("ann", "dee", "fay") else "a" for n in ids}
    g.set_node_attrs("team", team, nodes=ids)
    svg = g.time.plot_timeline(order="team").svg
    assert _rows(svg) == ["bo", "cy", "eli", "ann", "dee", "fay"]
    # A dotted line between the groups
    assert svg.count('stroke-dasharray="1 3"') == 1
    with pytest.raises(ValueError, match="order='nope'"):
        g.time.plot_timeline(order="nope")


def test_the_timeline_shows_a_range_and_chosen_nodes():
    g = _calls()
    svg = g.time.plot_timeline(start=dt.date(2024, 5, 5), end=dt.date(2024, 5, 20)).svg
    assert [t["time"] for t in _edge_tips(svg)] == [
        "2024-05-06",
        "2024-05-09",
        "2024-05-13",
        "2024-05-18",
    ]
    assert _rows(svg) == ["bo", "cy", "dee", "eli"]
    svg = g.time.plot_timeline(nodes=["ann", "bo", "cy"]).svg
    assert _rows(svg) == ["ann", "bo", "cy"]
    assert [t["edge"] for t in _edge_tips(svg)] == ["ann → bo", "ann → cy", "bo → cy"]
    assert _rows(g.time.plot_timeline(nodes="dee").svg) == ["dee"]
    with pytest.raises(TypeError, match="nodes= must be"):
        g.time.plot_timeline(nodes=2.5)
    with pytest.raises(ValueError, match="end= is before start="):
        g.time.plot_timeline(start="2024-05-10", end="2024-05-01")


def test_the_timeline_has_at_most_max_rows():
    with pytest.raises(ValueError, match="6 rows, more than max_rows=5.*nodes="):
        _calls().time.plot_timeline(max_rows=5)
    chain = pl.DataFrame({"s": list(range(12)), "t": list(range(1, 13)), "at": list(range(12))})
    g = ec.Graph.from_events(chain, source="s", target="t", time="at")
    with pytest.raises(ValueError, match="height=120 leaves .* less than 8"):
        g.time.plot_timeline(height=120)


def test_the_timeline_colors_edges_by_an_attribute():
    g = _calls()
    svg = g.time.plot_timeline(edge_color_by="kind", theme="light").svg
    assert ">text<" in svg and ">voice<" in svg
    assert {t["kind"] for t in _edge_tips(svg)} == {"text", "voice"}
    svg = g.time.plot_timeline(edge_color_by="on", theme="light").svg
    assert "linearGradient" in svg and ">2024-05-01<" in svg and ">2024-05-30<" in svg
    with pytest.raises(ValueError, match="edge_color_by='nope'"):
        g.time.plot_timeline(edge_color_by="nope")


def test_the_timeline_highlights_a_journey():
    g = _calls()
    journey = g.time.path("ann", "fay")
    svg = g.time.plot_timeline(highlight=journey, theme="light").svg
    points = re.search(r'<polyline points="([^"]+)"', svg).group(1).split()
    # Two points a hop: down at each departure, and along the rows between
    assert len(points) == 2 * journey.height
    assert svg.count('class="ec-tl-edge"') == 9
    assert len(re.findall(r'class="ec-tl-edge"[^>]*opacity="0.3"', svg)) == 9 - journey.height
    same = g.time.plot_timeline(highlight=journey["edge"].to_list(), theme="light").svg
    assert re.search(r'<polyline points="([^"]+)"', same).group(1).split() == points
    with pytest.raises(ValueError, match="edge 99"):
        g.time.plot_timeline(highlight=[99])
    with pytest.raises(TypeError, match="not str"):
        g.time.plot_timeline(highlight="ann")
    with pytest.raises(ValueError, match="'edge' column"):
        g.time.plot_timeline(highlight=pl.DataFrame({"x": [1]}))


def test_the_timeline_draws_spans_as_bars_and_transit_across():
    spans = pl.DataFrame(
        {
            "s": ["a", "b", "c", "a"],
            "t": ["b", "c", "d", "d"],
            "on": [1, 3, 4, 6],
            "off": [5, 4, 9, None],
        }
    )
    g = ec.Graph.from_events(spans, source="s", target="t", time="on", end="off", directed=False)
    svg = g.time.plot_timeline(theme="light").svg
    # A bar on each endpoint's row, and dots, not arrowheads
    assert svg.count('fill-opacity="0.35"') == 8
    assert "<polygon" not in svg
    tips = _edge_tips(svg)
    assert tips[0]["edge"] == "a – b" and tips[0]["start"] == "1" and tips[0]["end"] == "5"
    assert tips[3]["end"] == "open"
    trains = pl.DataFrame({"s": ["U", "V"], "t": ["V", "W"], "dep": [0, 11], "arr": [10, 20]})
    rail = ec.Graph.from_events(
        trains, source="s", target="t", time="dep", end="arr", span="transit"
    )
    svg = rail.time.plot_timeline(theme="light").svg
    assert 'fill-opacity="0.35"' not in svg
    lines = re.findall(
        r'<g class="ec-tl-edge"[^>]*><line x1="([\d.]+)" y1="[\d.]+" x2="([\d.]+)"', svg
    )
    assert all(float(b) > float(a) + 100 for a, b in lines)


def test_the_timeline_over_stages_has_a_band_each():
    stages = ["s1", "s2", "s3", "s4"]
    frame = pl.DataFrame({"s": ["a", "b", "c"], "t": ["b", "c", "a"], "at": ["s1", "s2", "s4"]})
    g = ec.Graph.from_events(frame, source="s", target="t", time="at", order=stages)
    svg = g.time.plot_timeline(theme="light").svg
    for stage in stages:
        assert f">{stage}<" in svg
    assert [t["time"] for t in _edge_tips(svg)] == ["s1", "s2", "s4"]
    svg = g.time.plot_timeline(start="s2", end="s3").svg
    assert [t["time"] for t in _edge_tips(svg)] == ["s2"]


def test_the_timeline_shows_declared_lifetimes():
    g = ec.Graph.from_events(pl.DataFrame({"s": ["a"], "t": ["b"], "at": [5]}), "s", "t", "at")
    g.add_node("c")
    ids = {name: g.get_id_from_label(name) for name in "abc"}
    g.set_node_attrs("born", {ids["a"]: 1, ids["b"]: 2, ids["c"]: 3})
    g.set_node_attrs("gone", {ids["a"]: 9, ids["c"]: 4})
    g.set_time("at", node_time="born", node_end="gone")
    svg = g.time.plot_timeline(theme="light").svg
    # c has no edges, but its lifetime is declared
    assert _rows(svg) == ["a", "b", "c"]
    lives = {t["node"]: t["lifetime"] for t in _tips(svg) if "lifetime" in t}
    assert lives == {"a": "1 to 9", "b": "2 to open", "c": "3 to 4"}


def test_the_timeline_ticks_suit_the_times():
    hours = _timeline._datetime_ticks("datetime", 0, 6 * 3600e6, 8, None)
    assert [t for _, t in hours] == [
        "01-01 00:00",
        "01:00",
        "02:00",
        "03:00",
        "04:00",
        "05:00",
        "06:00",
    ]
    days = _timeline._datetime_ticks("date", 0, 20, 5, None)
    assert [t for _, t in days] == ["1970-01-05", "1970-01-12", "1970-01-19"]
    months = _timeline._datetime_ticks("date", 0, 200, 8, None)
    assert [t for _, t in months][:3] == ["1970-01", "1970-02", "1970-03"]
    years = _timeline._datetime_ticks("date", 0, 365 * 30, 8, None)
    assert [t for _, t in years] == ["1970", "1975", "1980", "1985", "1990", "1995"]
    assert [t for _, t in _timeline._duration_ticks(0, 30 * 3600e6, 4)] == [
        "0h",
        "10h",
        "20h",
        "30h",
    ]
    assert [t for _, t in _timeline._number_ticks(0.0, 1.0, 5)] == [
        "0.0",
        "0.2",
        "0.4",
        "0.6",
        "0.8",
        "1.0",
    ]


def test_the_timeline_follows_the_theme_and_saves():
    g = _calls()
    assert "var(--ect-" in g.time.plot_timeline(theme="auto").svg
    dark = g.time.plot_timeline(theme="dark").svg
    assert "var(--ect-" not in dark and "#60a5fa" in dark
    with pytest.raises(ValueError, match="Unknown theme"):
        g.time.plot_timeline(theme="sepia")


def test_the_timeline_needs_time(tmp_path):
    g = ec.Graph(edges_df=pl.DataFrame({"source": ["a"], "target": ["b"]}))
    with pytest.raises(ValueError):
        g.time.plot_timeline()
    out = tmp_path / "timeline.svg"
    _calls().time.plot_timeline(output=str(out))
    assert out.read_text().startswith("<svg")


# --- Small multiples of windows ---------------------------------------------------------------


def _panels(svg):
    return [t["window"] for t in _tips(svg) if set(t) == {"window"}]


def test_windows_plot_has_a_panel_per_window():
    g = _calls()
    windows = g.time.windows(every="1w")
    svg = windows.plot(theme="light").svg
    assert len(_panels(svg)) == len(windows) == 5
    assert _panels(svg)[0] == "2024-04-29 – 2024-05-06"
    # The nodes are in the same places in every panel
    places = {}
    for tip, x, y in re.findall(r'data-attrs="([^"]+)"><circle cx="([\d.]+)" cy="([\d.]+)"', svg):
        tip = json.loads(html_mod.unescape(tip))
        if "node" in tip:
            places.setdefault(tip["node"], []).append((float(x), float(y)))
    assert set(places) == {"ann", "bo", "cy", "dee", "eli", "fay"}
    for spots in places.values():
        assert len(spots) == 5
        assert len({round(y, 1) for _, y in spots}) <= 2


def test_windows_plot_fades_the_nodes_not_in_a_window():
    svg = _calls().time.windows(every="1w").plot(theme="light").svg
    idle = [t for t in _tips(svg) if t.get("in the window") == "no"]
    # 30 places for six nodes in five panels, and 3 + 3 + 3 + 3 + 2 nodes in them
    assert len(idle) == 30 - 14
    svg = _calls().time.windows(every="1w", nodes="all").plot(theme="light").svg
    assert not [t for t in _tips(svg) if t.get("in the window") == "no"]


def test_windows_plot_draws_a_pair_once_by_its_count():
    calls = pl.DataFrame({"s": ["a", "a", "a", "b"], "t": ["b", "b", "b", "c"], "t0": [1, 2, 3, 4]})
    g = ec.Graph.from_events(calls, source="s", target="t", time="t0", directed=False)
    svg = g.time.windows(every=10).plot(theme="light").svg
    pairs = [t for t in _tips(svg) if "edges" in t]
    assert sorted((t["edge"], t["edges"]) for t in pairs) == [("a – b", "3"), ("b – c", "1")]
    widths = [float(w) for w in re.findall(r'stroke-width="([\d.]+)" stroke-opacity', svg)]
    assert widths == [1.2, 4.5]
    assert "marker" not in svg


def test_windows_plot_names_cumulative_windows_by_their_ends():
    svg = _calls().time.windows(every="1w", cumulative=True).plot(ncol=5, theme="light").svg
    assert "to 2024-05-27" in svg
    counts = [int(n) for n in re.findall(r">(\d+) edges?<", svg)]
    assert counts == sorted(counts) and counts[-1] == 9


def test_windows_plot_is_checked():
    g = _calls()
    with pytest.raises(ValueError, match="more than max_panels=3.*every="):
        g.time.windows(every="1w").plot(max_panels=3)
    with pytest.raises(ValueError, match="Unknown layout 'grid'"):
        g.time.windows(every="1w").plot(layout="grid")
    with pytest.raises(TypeError, match="labels="):
        g.time.windows(every="1w").plot(labels="yes")
    svg = g.time.windows(every="1w").plot(labels=False, layout="circular", theme="light").svg
    assert ">ann<" not in svg
