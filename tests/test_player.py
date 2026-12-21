"""Tests for the players' frames for the viewer (`edgecase.player`).

The states are checked against what the SVG players draw for small replays, the packing for
round trips and the keyframe rule, and the sampling of long replays for the runs it picks and
what the merged frames say.
"""

import base64
import json
import random
import re

import edgecase as ec
import edgecase.player as pl
import edgecase.svg_renderer as sr
import pytest

np = pytest.importorskip("numpy")


@pytest.fixture
def capture(monkeypatch):
    """Payloads from the arguments the plotting methods give their SVG renderers."""
    calls = {}

    def record(name):
        def stand_in(*args, **kwargs):
            calls[name] = (args, kwargs)

        monkeypatch.setattr(sr, name, stand_in)

    for name in ("render_steps", "render_traversal", "render_traversal_chain"):
        record(name)

    class Capture:
        @staticmethod
        def play(g, max_frames=pl.MAX_FRAMES, **kwargs):
            g.play(**kwargs)
            _, kw = calls["render_steps"]
            return pl.steps_payload(
                kw["graph"],
                kw["steps"],
                kw.get("full_steps"),
                kw.get("baseline"),
                kw.get("highlight"),
                kw.get("highlight_edges"),
                max_frames=max_frames,
            )

        @staticmethod
        def filtered(g, max_frames=pl.MAX_FRAMES, **filters):
            g.steps.filter(**filters).play()
            _, kw = calls["render_steps"]
            return pl.steps_payload(
                kw["graph"], kw["steps"], kw["full_steps"], kw["baseline"], max_frames=max_frames
            )

        @staticmethod
        def traversal(g, max_frames=pl.MAX_FRAMES, **kwargs):
            g.plot_traversal(**kwargs)
            (graph,), kw = calls["render_traversal"]
            return pl.traversal_payload(
                graph, kw["visit_order"], kw["tree_edges"], kw["algorithm"], max_frames
            )

        @staticmethod
        def chain(recorder, max_frames=pl.MAX_FRAMES):
            recorder.plot()
            (graph, chain_steps), _ = calls["render_traversal_chain"]
            return pl.chain_payload(graph, chain_steps, max_frames)

    return Capture


def edge_list(p):
    """The payload's edges, by their ends' keys."""
    e, nodes = p["edges"], p["nodes"]
    return [(nodes[e[2 * j]], nodes[e[2 * j + 1]]) for j in range(len(e) // 2)]


def by_key(p, states):
    """A frame's states as {node: state} and {(src, tgt): state}."""
    n = len(p["nodes"])
    return (
        dict(zip(p["nodes"], states[:n].tolist())),
        dict(zip(edge_list(p), states[n:].tolist())),
    )


def frames_of(p, method):
    """(meta, node states, edge states) of the frames of steps of this method."""
    states = pl.decode_states(p)
    return [(m, *by_key(p, s)) for m, s in zip(p["frames"], states) if m["method"] == method]


def path(labels):
    return ec.Graph().add_nodes(list(labels)).add_edges(list(zip(labels, labels[1:])))


def rand(n, m, seed=1):
    rng = random.Random(seed)
    edges = set()
    while len(edges) < m:
        a, b = rng.randrange(n), rng.randrange(n)
        if a != b:
            edges.add((min(a, b), max(a, b)))
    g = ec.Graph()
    g.add_nodes([str(i) for i in range(n)])
    g.add_edges([(str(a), str(b)) for a, b in sorted(edges)])
    return g


# --- Packing -------------------------------------------------------------------------------------


def pack(frames):
    packed = pl._Frames()
    for states in frames:
        packed.add(np.asarray(states, np.uint8))
    size = len(frames[0])
    payload = {"nodes": [None] * size, "edges": [], "states": packed.packed}
    return packed, payload


class TestPacking:
    def test_round_trip(self):
        rng = np.random.default_rng(1)
        frames = [rng.integers(0, 4, 300, dtype=np.uint8)]
        for _ in range(60):
            nxt = frames[-1].copy()
            k = int(rng.integers(0, 40))
            nxt[rng.integers(0, 300, k)] = rng.integers(0, 256, k, dtype=np.uint8)
            frames.append(nxt)
        _, payload = pack(frames)
        decoded = pl.decode_states(payload)
        assert len(decoded) == len(frames)
        for got, want in zip(decoded, frames):
            np.testing.assert_array_equal(got, want)

    def test_long_runs_and_gaps(self):
        # Runs and gaps of one, two and three varint bytes (gaps of 0, 128, 16,870 and 22,998)
        a = np.zeros(40_000, np.uint8)
        a[20_000:] = 7
        b = a.copy()
        b[[0, 129, 17_000, 39_999]] = [1, 2, 3, 255]
        _, payload = pack([a, b])
        got = pl.decode_states(payload)
        np.testing.assert_array_equal(got[0], a)
        np.testing.assert_array_equal(got[1], b)
        assert len(base64.b64decode(payload["states"][1])) == 1 + (1 + 2 + 3 + 3) + 4

    def test_frame_bytes(self):
        packed, _ = pack([[1, 1, 1, 2], [1, 3, 1, 2]])
        assert base64.b64decode(packed.packed[0]) == bytes([0, 3, 1, 1, 2])
        assert base64.b64decode(packed.packed[1]) == bytes([1, 1, 3])

    def test_keyframes(self):
        # A change of every state is more than a whole frame of one run
        packed, _ = pack([[1] * 50, [1] * 49 + [2], [3] * 50, [3] * 50])
        assert packed.keys == [0, 2]
        kinds = [base64.b64decode(f)[0] for f in packed.packed]
        assert kinds == [0, 1, 0, 1]
        # An unchanged frame is the one byte of its kind
        assert base64.b64decode(packed.packed[3]) == b"\x01"

    def test_keyframe_when_the_changes_add_up(self):
        # Each frame changes 2 of 20 states (5 bytes); a whole frame of 20 runs is 41 bytes, so
        # the changes since the last keyframe pass it in the ninth frame after
        frames = [[10 * i for i in range(20)]]
        for k in range(1, 20):
            nxt = list(frames[-1])
            nxt[k % 20] += 1
            nxt[(k + 7) % 20] += 1
            frames.append(nxt)
        packed, payload = pack(frames)
        assert packed.keys == [0, 9, 18]
        for got, want in zip(pl.decode_states(payload), frames):
            assert got.tolist() == want

    def test_keyframe_of_the_wrong_size(self):
        _, payload = pack([[1, 2, 3]])
        payload["nodes"] = [None] * 4
        with pytest.raises(ValueError, match="a keyframe of 3 states"):
            pl.decode_states(payload)


# --- Runs of frames ------------------------------------------------------------------------------


def check_runs(runs, n):
    assert runs[0][0] == 0 and runs[-1][1] == n - 1
    for (a, b), (c, _) in zip(runs, runs[1:]):
        assert a <= b and c == b + 1


class TestRuns:
    def test_all_shown_within_the_budget(self):
        assert pl._runs([None, 0, 0, None], 4) == [(0, 0), (1, 1), (2, 2), (3, 3)]

    def test_ungrouped_frames_kept_and_groups_sharing_the_rest(self):
        groups = [None] + [0] * 300 + [None, None] + [1] * 100 + [None]
        runs = pl._runs(groups, 100)
        check_runs(runs, len(groups))
        assert len(runs) == 100
        # Each frame of no group stands alone
        for i in (0, 301, 302, 403):
            assert (i, i) in runs
        # The groups share the other 96, three to one, in runs that differ by at most a frame
        first = [r for r in runs if 1 <= r[0] <= 300]
        second = [r for r in runs if 303 <= r[0] <= 402]
        assert (len(first), len(second)) == (72, 24)
        for share in (first, second):
            lengths = {b - a + 1 for a, b in share}
            assert max(lengths) - min(lengths) <= 1

    def test_too_many_runs(self):
        groups = [None] * 1000
        runs = pl._runs(groups, 10)
        check_runs(runs, 1000)
        assert runs[0] == (0, 0)
        assert [b - a + 1 for a, b in runs[1:]] == [111] * 9

    def test_every_group_gets_a_frame(self):
        groups = [None] + [0] * 1000 + [1] * 2 + [2] * 3
        runs = pl._runs(groups, 4)
        assert runs == [(0, 0), (1, 1000), (1001, 1002), (1003, 1005)]

    @pytest.mark.parametrize("total", [4, 10, 57, 100])
    def test_apportion(self, total):
        lengths = [1, 5, 40, 54]
        shares = pl._apportion(lengths, total)
        assert sum(shares) == total
        assert all(1 <= s <= n for s, n in zip(shares, lengths))

    @pytest.mark.parametrize("bad", [1, 0, -5])
    def test_budget_too_small(self, capture, bad):
        with pytest.raises(ValueError, match="at least 2"):
            capture.play(path("ab"), max_frames=bad)

    @pytest.mark.parametrize("bad", [True, 10.0, "10", None])
    def test_budget_not_an_integer(self, capture, bad):
        with pytest.raises(TypeError, match="must be an integer"):
            capture.play(path("ab"), max_frames=bad)


# --- play() --------------------------------------------------------------------------------------


class TestSteps:
    def test_payload(self, capture):
        p = capture.play(path("abc"))
        assert p["v"] == 1 and p["player"] == "steps" and p["directed"] is False
        assert p["nodes"] == ["a", "b", "c"]
        assert edge_list(p) == [("a", "b"), ("b", "c")]
        assert p["steps"] == len(p["frames"]) == len(p["states"])
        assert p["at"] == list(range(p["steps"])) and p["sampled"] is False
        assert p["keys"][0] == 0
        for state in ("0", "1", "2", "10"):
            assert state in p["styles"]["nodes"] and state in p["styles"]["edges"]

    def test_added_and_removed(self, capture):
        g = path("abc").delete_node("c")
        p = capture.play(g)
        states = [by_key(p, s) for s in pl.decode_states(p)]
        kinds = [m["kind"] for m in p["frames"]]
        assert kinds == ["init", "build_nodes", "build_edges", "remove", "done"]
        nodes, edges = states[0]
        assert set(nodes.values()) == {pl.N_HIDDEN} and set(edges.values()) == {pl.E_HIDDEN}
        nodes, edges = states[1]
        assert set(nodes.values()) == {pl.N_ADDED} and set(edges.values()) == {pl.E_HIDDEN}
        nodes, edges = states[2]
        assert set(nodes.values()) == {pl.N_DEFAULT} and set(edges.values()) == {pl.E_ADDED}
        nodes, edges = states[3]
        assert nodes == {"a": pl.N_DEFAULT, "b": pl.N_DEFAULT, "c": pl.N_REMOVED}
        # The edge goes with the node, but the step lists only the node as removed
        assert edges == {("a", "b"): pl.E_DEFAULT, ("b", "c"): pl.E_HIDDEN}
        nodes, edges = states[4]
        assert nodes["c"] == pl.N_HIDDEN
        assert p["frames"][1]["chips"] == [["add", "+ 3 nodes"]]
        assert p["frames"][3]["chips"] == [["rm", "− c"]]

    def test_deleted_and_readded_label(self, capture):
        g = path("abc").delete_node("b").add_node("b")
        p = capture.play(g)
        assert sorted(p["nodes"]) == p["nodes"]
        assert "b" in p["nodes"]
        nodes, _ = by_key(p, pl.decode_states(p)[-1])
        assert nodes["b"] == pl.N_DEFAULT

    def test_traversal(self, capture):
        g = ec.Graph().add_path_graph(n=4).bfs(source="1")
        p = capture.play(g)
        bfs = frames_of(p, "bfs")
        assert [m["badge"] for m, _, _ in bfs] == [f"BFS ({k}/4)" for k in range(1, 5)]
        m, nodes, edges = bfs[1]
        assert nodes == {
            "1": pl.N_VISITED,
            "2": pl.N_CURRENT,
            "3": pl.N_FRONTIER,
            "4": pl.N_UNVISITED,
        }
        assert edges == {("1", "2"): pl.E_CURRENT, ("2", "3"): pl.E_OTHER, ("3", "4"): pl.E_OTHER}
        _, nodes, edges = bfs[3]
        assert edges == {("1", "2"): pl.E_TREE, ("2", "3"): pl.E_TREE, ("3", "4"): pl.E_CURRENT}
        # The group gives the nodes' numbers, by when they were visited
        group = p["groups"][str(m["group"])]
        assert [p["nodes"][i] for i in group["order"]] == ["1", "2", "3", "4"]
        assert group["code"].startswith("G.bfs(")
        assert [m["visits"] for m, _, _ in bfs] == [1, 2, 3, 4]

    def test_selection(self, capture):
        g = path("abcd")
        g.clear_steps()
        g.select_nodes(lambda n: n.label in "abc")
        (m, nodes, edges), *_ = frames_of(p := capture.play(g), "select_nodes")
        assert nodes == {"a": pl.N_SELECTED, "b": pl.N_SELECTED, "c": pl.N_SELECTED, "d": pl.N_DIM}
        assert edges == {("a", "b"): pl.E_BETWEEN, ("b", "c"): pl.E_BETWEEN, ("c", "d"): pl.E_DIM}
        assert m["chips"] == [["sel", "◉ " + ", ".join(sorted("abc", key="bca".index))]]
        assert p["frames"][-1]["kind"] == "done"

    def test_metric(self, capture):
        g = path("abcd")
        g.clear_steps()
        g.degree_centrality()
        (m, nodes, edges), *_ = frames_of(capture.play(g), "degree_centrality")
        # The least value at the start of the ramp, the most at its end
        assert nodes == {"a": 128, "b": 255, "c": 255, "d": 128}
        assert set(edges.values()) == {pl.E_DEFAULT}
        assert m["values"]["name"] == "degree_centrality"
        values = dict(zip(m["values"]["nodes"], m["values"]["v"]))
        assert values == pytest.approx({0: 1 / 3, 1: 2 / 3, 2: 2 / 3, 3: 1 / 3}, abs=1e-4)

    def test_groups(self, capture):
        g = ec.Graph().add_path_graph(n=4)
        g.clear_steps()
        g.is_bipartite()
        (_, nodes, _), *_ = frames_of(capture.play(g), "is_bipartite")
        assert nodes["1"] == nodes["3"] != nodes["2"] == nodes["4"]
        assert {nodes["1"], nodes["2"]} <= set(range(pl.N_GROUP, pl.N_GROUP + 10))

    def test_highlight(self, capture):
        g = path("abcx").bfs("a")
        p = capture.play(g, highlight=["a", "b"], highlight_edges={"soft": [("c", "x")]})
        nodes, edges = by_key(p, pl.decode_states(p)[-1])
        # The ends of soft edges are soft too
        assert nodes == {"a": pl.N_ACCENT, "b": pl.N_ACCENT, "c": pl.N_SOFT, "x": pl.N_SOFT}
        assert edges == {
            ("a", "b"): pl.E_ACCENT,
            ("b", "c"): pl.E_HL_FADED,
            ("c", "x"): pl.E_SOFT,
        }
        # Only the last frame is highlighted
        nodes, _ = by_key(p, pl.decode_states(p)[1])
        assert pl.N_ACCENT not in nodes.values()

    def test_directed_edges_one_way(self, capture):
        g = ec.Graph(directed=True).add_nodes(list("ab")).add_edges([("a", "b"), ("b", "a")])
        p = capture.play(g)
        assert p["directed"] is True
        assert edge_list(p) == [("a", "b"), ("b", "a")]

    def test_filtered_steps(self, capture):
        g = ec.karate_club()
        g.bfs(source=1)
        p = capture.filtered(g, kind="traverse")
        states = [by_key(p, s)[0] for s in pl.decode_states(p)]
        # The replay starts where the log does (karate_club() builds the graph), but the steps
        # shown are only the traversal's, so every node is there from its first frame on
        assert set(states[0].values()) == {pl.N_HIDDEN}
        assert all(m["kind"] == "traverse" for m in p["frames"][1:-1])
        assert all(pl.N_HIDDEN not in nodes.values() for nodes in states[1:])
        assert len(states[-1]) == 34

    def test_sampled(self, capture):
        g = rand(300, 900).bfs(source="0")
        whole = capture.play(g)
        p = capture.play(g, max_frames=50)
        n = whole["steps"]
        assert p["steps"] == n and p["sampled"] is True
        assert len(p["frames"]) == len(p["states"]) == len(p["at"]) == 50
        # The frames of no group (before and after the traversal) are shown as they are
        assert p["at"][:2] == [0, 1] and p["at"][-1] == n - 1
        # A shown frame is the last of its run, and says which frames it stands for
        every = pl.decode_states(whole)
        start = 0
        for k, (meta, states) in enumerate(zip(p["frames"], pl.decode_states(p))):
            end = p["at"][k]
            np.testing.assert_array_equal(states, every[end])
            if start == end:
                assert "span" not in meta
                assert meta["narration"] == whole["frames"][end]["narration"]
            else:
                assert meta["span"] == [start, end]
                assert meta["narration"] == (
                    f"Steps {start + 1:,}–{end + 1:,} of {n:,}, in one frame. "
                    + whole["frames"][end]["narration"]
                )
            start = end + 1
        # A long replay comes with keyframes along the way
        assert p["keys"][0] == 0

    def test_sampled_keeps_notes(self, capture):
        g = rand(200, 600)
        g.note("A search from node 0.")
        g.bfs(source="0")
        g.note("And one from node 1.")
        g.bfs(source="1")
        whole = capture.play(g)
        p = capture.play(g, max_frames=50)
        assert whole["sampled"] is False and p["sampled"] is True
        for note in ["A search from node 0.", "And one from node 1."]:
            # The note leads its traversal's first frame, which is merged with the frames after
            first = [i for i, m in enumerate(whole["frames"]) if note in m["narration"]]
            assert len(first) == 1 and first[0] not in p["at"]
            # The frame shown for the run still says it, after the run and before its own words
            k = next(k for k, end in enumerate(p["at"]) if end >= first[0])
            meta = p["frames"][k]
            assert meta["span"][0] <= first[0] < meta["span"][1]
            assert meta["narration"] == (
                f"Steps {meta['span'][0] + 1:,}–{meta['span'][1] + 1:,} of {p['steps']:,}, "
                f"in one frame. {note} " + whole["frames"][meta["span"][1]]["narration"]
            )
            assert sum(note in m["narration"] for m in p["frames"]) == 1

    def test_step_frames_sources(self):
        g = path("abc").bfs("a")
        steps = list(g._steps)
        rp = sr._replay(g, steps)
        frames, sources = sr._step_frames(g, steps, rp)
        assert len(sources) == len(frames)
        assert sources[0] == 0 and sources[-1] == len(steps) - 1
        assert sources == sorted(sources)
        assert [s for f, s in zip(frames, sources) if f["kind"] == "traverse"] == [2] * 3

    @pytest.mark.parametrize("directed", [True, False])
    def test_parallel_edges_one_line_kept_while_any_is(self, capture, directed):
        g = ec.Graph(directed=directed).add_nodes(list("abc"))
        g.add_edges([("a", "b"), ("a", "b"), ("b", "c")])
        if not directed:
            g.add_edge("b", "a")  # the same pair, the other way round
        g.delete_edge_by_id(1)
        p = capture.play(g)
        assert edge_list(p) == [("a", "b"), ("b", "c")]
        _, edges = by_key(p, pl.decode_states(p)[-1])
        assert edges == {("a", "b"): pl.E_DEFAULT, ("b", "c"): pl.E_DEFAULT}
        for eid in g.find_edge_ids(g.get_id_from_label("a"), g.get_id_from_label("b")):
            g.delete_edge_by_id(eid)
        _, edges = by_key(p := capture.play(g), pl.decode_states(p)[-1])
        assert edges == {("a", "b"): pl.E_HIDDEN, ("b", "c"): pl.E_DEFAULT}

    def test_parallel_edges_before_clear_steps(self, capture):
        g = ec.Graph(directed=True).add_nodes(list("ab")).add_edges([("a", "b"), ("a", "b")])
        g.clear_steps()
        assert g.steps.baseline == (["a", "b"], [("a", "b"), ("a", "b")])
        p = capture.play(g.delete_edge("a", "b"))
        assert "2 edges" in p["frames"][0]["narration"]
        _, edges = by_key(p, pl.decode_states(p)[-1])
        assert edges == {("a", "b"): pl.E_DEFAULT}


def multigraph(directed):
    g = ec.Graph(directed=directed).add_nodes(list("ABCD"))
    return g.add_edges(
        [("A", "B"), ("A", "B"), ("B", "A"), ("B", "C"), ("C", "C"), ("C", "C"), ("C", "D")]
    )


def replayed_pairs(g):
    rp = sr._replay(g, list(g.steps), None, g.steps.baseline)
    edges = rp.step_states[-1]["edges"] if rp.step_states else rp.base_pairs
    return {e if g.is_directed() else tuple(sorted(e)) for e in edges}


def graph_pairs(g):
    pairs = {(g._node_label(s), g._node_label(t)) for _, s, t in g.get_edges_as_tuples()}
    return {e if g.is_directed() else tuple(sorted(e)) for e in pairs}


@pytest.mark.parametrize("directed", [True, False])
@pytest.mark.parametrize(
    "change",
    [
        lambda g: g,
        lambda g: g.add_edge("D", "A").add_edge("D", "A"),
        lambda g: g.add_edge_by_id(1, 2).add_edge_by_id(1, 2),
        lambda g: g.add_edges_by_id([(1, 2), (1, 2)]),
        lambda g: g.delete_edge("A", "B"),
        lambda g: g.delete_edge("B", "A"),
        lambda g: g.delete_edge(id=1),
        lambda g: g.delete_node("B"),
        lambda g: g.remove_selfloops(),
        lambda g: g.remove_duplicate_edges(),
        lambda g: g.remove_duplicate_edges(keep_distinct_attributes=True),
        lambda g: g.simplify(),
        lambda g: g.merge_nodes(["A", "B"]),
        lambda g: g.merge_nodes(["C", "D"]),
        lambda g: g.relabel_nodes({"A": "Z"}),
        lambda g: g.clear_steps(),
        lambda g: g.clear_steps().delete_edge("A", "B"),
    ],
)
def test_replay_counts_parallel_edges(change, directed):
    """After a change to a graph with parallel edges, the replay has the graph's pairs, and keeps
    having them as its edges are deleted one at a time (so it counts each pair's edges right)."""
    g = change(multigraph(directed))
    assert replayed_pairs(g) == graph_pairs(g)
    for eid in g.get_edge_ids(limit=None):
        g.delete_edge_by_id(eid)
        assert replayed_pairs(g) == graph_pairs(g)


def test_removals_listed_once_per_edge():
    g = multigraph(True)
    assert g.delete_edge(id=1).steps[-1].delta.edges_removed == [("A", "B")]
    g.remove_duplicate_edges()
    assert g.steps[-1].delta.edges_removed == [("C", "C")]
    assert g.steps[-1].code == "G.remove_duplicate_edges()  # 1 removed"
    g = multigraph(True).remove_selfloops()
    assert g.steps[-1].delta.edges_removed == [("C", "C"), ("C", "C")]
    assert g.steps[-1].code == "G.remove_selfloops()  # 2 removed"
    g = multigraph(False).simplify()
    assert g.steps[-1].delta.edges_removed == [("A", "B"), ("B", "A"), ("C", "C"), ("C", "C")]


# --- plot_traversal() ----------------------------------------------------------------------------


class TestTraversal:
    def test_states(self, capture):
        g = ec.Graph().add_nodes(list("abcd")).add_edges([("a", "b"), ("a", "c"), ("b", "c")])
        g.add_edge("c", "d")
        p = capture.traversal(g, source=g.get_id_from_label("a"))
        ids = {g.get_id_from_label(v): v for v in "abcd"}
        assert p["player"] == "traversal" and p["algorithm"] == "BFS"
        assert [ids[int(p["nodes"][i])] for i in p["order"]] == list("abcd")
        states = pl.decode_states(p)
        assert len(states) == p["steps"] == 5

        def named(s):
            nodes, edges = by_key(p, s)
            return (
                {ids[int(k)]: v for k, v in nodes.items()},
                {(ids[int(a)], ids[int(b)]): v for (a, b), v in edges.items()},
            )

        nodes, edges = named(states[0])
        # Before the first visit, the source is the frontier
        assert nodes == {
            "a": pl.N_FRONTIER,
            "b": pl.N_UNVISITED,
            "c": pl.N_UNVISITED,
            "d": pl.N_UNVISITED,
        }
        assert set(edges.values()) == {pl.E_OTHER}
        nodes, edges = named(states[2])
        assert nodes == {
            "a": pl.N_VISITED,
            "b": pl.N_CURRENT,
            "c": pl.N_FRONTIER,
            "d": pl.N_UNVISITED,
        }
        assert {"".join(sorted(e)): v for e, v in edges.items()}["ab"] == pl.E_CURRENT
        nodes, edges = named(states[4])
        # b-c joins two visited nodes without being a tree edge
        assert {"".join(sorted(e)): v for e, v in edges.items()} == {
            "ab": pl.E_TREE,
            "ac": pl.E_TREE,
            "bc": pl.E_VISITED,
            "cd": pl.E_CURRENT,
        }
        assert nodes["d"] == pl.N_CURRENT

    def test_sampled(self, capture):
        g = rand(200, 600)
        source = g.get_id_from_label("0")
        p = capture.traversal(g, source=source, max_frames=20)
        whole = capture.traversal(g, source=source)
        assert p["sampled"] and len(p["states"]) == 20 and p["at"][0] == 0
        every = pl.decode_states(whole)
        for k, states in enumerate(pl.decode_states(p)):
            np.testing.assert_array_equal(states, every[p["at"][k]])
        assert p["frames"][1]["span"] == [1, p["at"][1]]
        assert "narration" not in p["frames"][1]


# --- record_traversal().plot() -------------------------------------------------------------------


def chain_frames(p, g):
    """The chain payload's states as ({label: state}, {"ab": state}), frame by frame."""
    label = {str(v): g.get_node(v).label for v in g.get_node_ids(limit=None)}
    out = []
    for s in pl.decode_states(p):
        nodes, edges = by_key(p, s)
        out.append(
            (
                {label[k]: v for k, v in nodes.items()},
                {label[x] + label[y]: v for (x, y), v in edges.items()},
            )
        )
    return out


class TestChain:
    def test_nodes_then_edges(self, capture):
        g = path("abcd")
        r = g.record_traversal()
        r.select_nodes_by_id([g.get_id_from_label("a")]).trav_out().trav_out_edge()
        p = capture.chain(r)
        assert p["player"] == "chain"
        assert [m["sel"] for m in p["frames"]] == ["nodes", "nodes", "edges"]
        assert p["frames"][1]["op"] == "trav_out()"
        (n0, e0), (n1, e1), (n2, e2) = chain_frames(p, g)
        unvisited, other = pl.N_UNVISITED, pl.E_OTHER
        # The selected nodes, and the edges at them
        assert n0 == {"a": pl.N_SELECTED, "b": unvisited, "c": unvisited, "d": unvisited}
        assert e0 == {"ab": pl.E_RELATED, "cb": other, "cd": other}
        # Selected the step before, and not now
        assert n1 == {"a": pl.N_PREV, "b": pl.N_SELECTED, "c": unvisited, "d": unvisited}
        assert e1 == {"ab": pl.E_RELATED, "cb": pl.E_RELATED, "cd": other}
        # The selected edges and their ends; nodes were selected the step before, not edges
        assert n2 == {"a": pl.N_RELATED, "b": pl.N_RELATED, "c": pl.N_RELATED, "d": unvisited}
        assert e2 == {"ab": pl.E_SELECTED, "cb": pl.E_SELECTED, "cd": other}

    def test_selected_before(self, capture):
        g = ec.Graph(directed=True).add_nodes(list("abc"))
        g.add_edges([("a", "b"), ("b", "a"), ("b", "c")])
        r = g.record_traversal()
        r.select_nodes_by_id([g.get_id_from_label("a")]).trav_out().trav_both()
        r.trav_out_edge().trav_reverse_edge()
        p = capture.chain(r)
        assert p["directed"] is True
        frames = chain_frames(p, g)
        # a, then b, then both b's neighbors (a again, and c)
        nodes, _ = frames[2]
        assert nodes == {"a": pl.N_SELECTED, "b": pl.N_PREV, "c": pl.N_SELECTED}
        nodes, edges = frames[3]
        assert edges == {"ab": pl.E_SELECTED, "ba": pl.E_OTHER, "bc": pl.E_OTHER}
        nodes, edges = frames[4]
        assert edges == {"ab": pl.E_PREV, "ba": pl.E_SELECTED, "bc": pl.E_OTHER}
        assert nodes == {"a": pl.N_RELATED, "b": pl.N_RELATED, "c": pl.N_UNVISITED}

    def test_sampled(self, capture):
        g = path("abcd")
        r = g.record_traversal().select_nodes_by_id([g.get_id_from_label("a")])
        for _ in range(9):
            r.trav_out()
        p = capture.chain(r, max_frames=4)
        assert p["steps"] == 10 and p["at"] == [0, 3, 6, 9]
        assert [m.get("span") for m in p["frames"]] == [None, [1, 3], [4, 6], [7, 9]]
        assert p["frames"][1]["op"] == "trav_out()"


class TestTips:
    def test_traversal(self, capture):
        p = capture.traversal(path("abc"), source=1)
        assert p["tips"]["nodes"][pl.N_FRONTIER] == "Frontier"
        assert p["tips"]["edges"][pl.E_TREE] == "Tree edge"

    def test_chain(self, capture):
        g = path("abcd")
        r = g.record_traversal().select_nodes_by_id([g.get_id_from_label("a")])
        r.trav_out().trav_out_edge().select_edges_by_node([g.get_id_from_label("b")])
        p = capture.chain(r)
        assert p["tips"]["nodes"][pl.N_RELATED] == "At a selected edge"
        assert p["tips"]["edges"][pl.E_RELATED] == "At a selected node"
        # The pills' text: selections as "select", and long names cut
        shorts = [m["short"] for m in p["frames"]]
        assert shorts[:3] == ["select", "trav_out", "trav_out_edge"]
        assert len(shorts[3]) == 16 and shorts[3].endswith("..")


# --- The players in the viewer -------------------------------------------------------------------


def frames_in(html):
    """The player's frames, as the page has them, and the viewer's options."""
    found = re.search(r'<script type="application/json" class="ec-frames">(.*?)</script>', html)
    options = re.search(r'<script type="application/json" class="ec-options">(.*?)</script>', html)
    return json.loads(found.group(1)), json.loads(options.group(1))


class TestViewer:
    def test_steps(self):
        g = path("abcd")
        g.note("a < b, at first").bfs("a")
        html = g.play(theme="light", speed=1.5, backend="viewer").as_raw_html()
        assert "<ec-graph" in html and html.count('class="ec-player"') == 1
        assert "--ecp-accent:#4e79a7" in html and "--ecp-badge-bg:" in html
        # Escaped, so that no "</script>" in a step ends the script early
        assert "a \\u003c b" in html
        p, options = frames_in(html)
        assert options["player"] is True
        assert p["player"] == "steps" and len(p["ids"]) == len(p["nodes"])
        assert p["speed"] == 800 and [label for label, _ in p["speeds"]][2] == "1.5×"
        assert p["auto_play"] is False and all(v.startswith("#") for v in p["timeline"].values())
        assert any(m["narration"].startswith("a < b, at first") for m in p["frames"])

    def test_steps_dark(self):
        html = path("abc").bfs("a").play(theme="dark", backend="viewer").as_raw_html()
        assert "--ecp-accent:#60a5fa" in html

    def test_sampled(self):
        g = rand(60, 150)
        for source in ("0", "1", "2"):
            g.bfs(source)
        p, _ = frames_in(g.play(backend="viewer", max_frames=10).as_raw_html())
        assert p["sampled"] and len(p["frames"]) == 10 and p["steps"] > 10

    def test_stored_layout(self, monkeypatch):
        scenes = []
        build = pl.build_scene
        monkeypatch.setattr(
            pl, "build_scene", lambda graph, **kw: scenes.append((graph, kw)) or build(graph, **kw)
        )
        m = ec.metro()
        m.shortest_path("Westgate", "Airport")
        m.delete_node("Market")
        p, _ = frames_in(m.play(layout="pos", backend="viewer").as_raw_html())
        # Each node that any step shows, Market among them though the graph has lost it
        assert "Market" in p["nodes"]
        ((union, kw),) = scenes
        assert kw["layout"] == "xy" and kw["label_by"] == "label"
        placed, _ = sr._stored_layout(m, m.get_node_ids(limit=None), "pos", 700.0, 500.0, dim=2)
        for label in ("Westgate", "Airport"):
            x, y = placed[str(m.get_id_from_label(label))]
            nid = union.get_id_from_label(label)
            assert union.get_node(nid).attributes["xy"] == pytest.approx([x, -y])
        assert len(union.get_node(union.get_id_from_label("Market")).attributes["xy"]) == 2

    def test_checks(self):
        g = path("abc").bfs("a")
        with pytest.raises(ValueError, match="speed"):
            g.play(speed=0, backend="viewer")
        with pytest.raises(ValueError, match="node_size"):
            pl.render_steps_viewer(g, [], node_size=-1)

    def test_no_steps(self):
        # Nothing to lay out: the SVG player says so
        html = pl.render_steps_viewer(ec.Graph(), []).as_raw_html()
        assert "<ec-graph" not in html and "No steps recorded" in html

    def test_traversal(self):
        karate = ec.karate_club()
        html = karate.plot_traversal(source=1, theme="light", backend="viewer").as_raw_html()
        p, options = frames_in(html)
        assert options["player"] is True and "--ecp-accent:#2563eb" in html
        assert p["player"] == "traversal" and p["label"] == "BFS traversal — 34 nodes"
        assert p["speed"] == 600 and [ms for _, ms in p["speeds"]] == [1200, 600, 250, 100]
        assert p["tips"]["nodes"][str(pl.N_VISITED)] == "Visited"

    def test_traversal_sampled(self):
        g = rand(200, 600)
        player = g.plot_traversal(source=g.get_id_from_label("0"), backend="viewer", max_frames=20)
        p, _ = frames_in(player.as_raw_html())
        assert p["sampled"] and len(p["frames"]) == 20
        assert p["label"] == "BFS traversal — 200 nodes"

    def test_chain(self):
        g = path("abcd")
        r = g.record_traversal().select_nodes_by_id([g.get_id_from_label("a")]).trav_out()
        html = r.plot(backend="viewer").as_raw_html()
        p, options = frames_in(html)
        assert p["player"] == "chain" and p["speed"] == 800
        assert [m["short"] for m in p["frames"]] == ["select", "trav_out"]
        assert options["player"] is True


@pytest.fixture
def picked(monkeypatch):
    """The player each plotting method picks, and the arguments it has, without drawing it."""
    calls = []

    def stand_in(name, backend):
        def made(*args, **kwargs):
            calls.append((name, kwargs))
            return backend

        return made

    for name in ("render_steps_viewer", "render_traversal_viewer", "render_chain_viewer"):
        monkeypatch.setattr(pl, name, stand_in(name, "viewer"))
    for name in ("render_steps", "render_traversal", "render_traversal_chain"):
        monkeypatch.setattr(sr, name, stand_in(name, "svg"))
    return calls


def ring(n):
    labels = [str(i) for i in range(n)]
    return ec.Graph().add_nodes(labels).add_edges(list(zip(labels, labels[1:] + labels[:1])))


def unid(markup):
    """`markup` without the IDs that make each player's own."""
    return re.sub(r"\b(?:stv|tv|tc)\d+", "uid", markup)


def chain_of(g):
    return g.record_traversal().select_nodes_by_id(g.get_node_ids(limit=1)).trav_out()


class TestBackend:
    def test_auto_by_nodes(self, picked):
        for n, backend in ((pl.AUTO_NODES, "svg"), (pl.AUTO_NODES + 1, "viewer")):
            g = ring(n)
            assert g.play() == backend
            assert g.plot_traversal(source=g.get_node_ids(limit=1)[0]) == backend
            assert chain_of(g).plot() == backend

    def test_auto_by_edges(self, picked):
        for m, backend in ((pl.AUTO_EDGES, "svg"), (pl.AUTO_EDGES + 1, "viewer")):
            g = rand(100, m)
            assert g.play() == backend
            assert g.plot_traversal(source=g.get_id_from_label("0")) == backend
            assert chain_of(g).plot() == backend

    def test_auto_by_every_step(self, picked):
        # Fewer nodes than the most at the end, but the SVG player draws each that a step shows
        g = ring(300)
        for label in range(100):
            g.delete_node(str(label))
        g.add_nodes([f"n{i}" for i in range(201)])
        assert g.count_nodes() == 401
        assert g.play() == "viewer" and g.steps[-1:].play() == "viewer"
        # The traversals are of the graph as it is
        assert g.plot_traversal(source=g.get_node_ids(limit=1)[0]) == "svg"

    def test_chosen(self, picked):
        small, large = ring(5), ring(pl.AUTO_NODES + 1)
        assert small.play(backend="viewer") == "viewer" and large.play(backend="svg") == "svg"
        assert small.steps.play(backend="viewer") == "viewer"
        source = small.get_node_ids(limit=1)[0]
        assert small.plot_traversal(source=source, backend="viewer") == "viewer"
        assert large.plot_traversal(source=source, backend="svg") == "svg"
        assert chain_of(small).plot(backend="viewer") == "viewer"
        assert chain_of(large).plot(backend="svg") == "svg"

    def test_max_frames(self, picked):
        g = ring(5)
        g.play(backend="viewer", max_frames=7)
        g.steps.play(backend="viewer", max_frames=8)
        g.plot_traversal(source=g.get_node_ids(limit=1)[0], backend="viewer", max_frames=9)
        chain_of(g).plot(backend="viewer", max_frames=10)
        assert [kw["max_frames"] for _, kw in picked] == [7, 8, 9, 10]
        # The SVG players have every step, and aren't given it
        g.play(backend="svg", max_frames=7)
        assert "max_frames" not in picked[-1][1]
        # All of the graph's steps, for a part of them
        g.steps[-1:].play(backend="viewer")
        name, kw = picked[-1]
        assert name == "render_steps_viewer" and len(kw["steps"]) == 1
        assert len(kw["full_steps"]) == len(g.steps)

    def test_checks(self, picked):
        g = ring(5)
        source = g.get_node_ids(limit=1)[0]
        methods = (
            g.play,
            g.steps.play,
            lambda **kw: g.plot_traversal(source=source, **kw),
            chain_of(g).plot,
        )
        for method in methods:
            for backend in ("png", "SVG", None, ["svg"]):
                with pytest.raises(ValueError, match="Unknown backend .*'auto', 'svg', 'viewer'"):
                    method(backend=backend)
            for backend in ("auto", "svg"):
                with pytest.raises(ValueError, match="max_frames must be at least 2"):
                    method(backend=backend, max_frames=1)
                with pytest.raises(TypeError, match="max_frames must be an integer"):
                    method(backend=backend, max_frames=10.0)
        assert picked == []


class TestViewerPlayer:
    def test_save(self, tmp_path):
        g = path("abcd").bfs("a")
        player = g.play(backend="viewer", seed=1)
        player.save(tmp_path / "p.html")
        page = (tmp_path / "p.html").read_text()
        assert 'class="ec-frames"' in page and pl._runtime_js() in page
        # The SVG is the SVG player's, which a .svg file is too
        svg = g.play(backend="svg", seed=1)
        assert unid(player.svg) == unid(svg.svg) and "<ec-graph" not in player.svg
        player.save(tmp_path / "p.svg")
        svg.save(tmp_path / "s.svg")
        saved = unid((tmp_path / "s.svg").read_text())
        assert unid((tmp_path / "p.svg").read_text()) == saved
        g.play(backend="viewer", seed=1, output=str(tmp_path / "o.svg"))
        assert unid((tmp_path / "o.svg").read_text()) == saved
        with pytest.raises(ValueError, match="Only a plot"):
            player.save(tmp_path / "p.png")

    def test_svg_of_each(self):
        g = path("abcd")
        source = g.get_id_from_label("a")
        traversal = g.plot_traversal(source=source, backend="viewer", seed=1)
        svg = g.plot_traversal(source=source, backend="svg", seed=1)
        assert unid(traversal.svg) == unid(svg.svg)
        chain = chain_of(g)
        drawn = [chain.plot(backend=backend, seed=1).svg for backend in ("viewer", "svg")]
        assert unid(drawn[0]) == unid(drawn[1])

    def test_sizes(self, monkeypatch):
        g = path("abcd").bfs("a")
        monkeypatch.setattr(pl, "NOTEBOOK_BYTES_MAX", 1_000)
        with pytest.warns(UserWarning, match="past the 0 MB a notebook output") as caught:
            player = g.play(backend="viewer")
        assert caught[0].filename == __file__
        with pytest.warns(UserWarning, match="which the viewer shows more readily"):
            assert player.svg.startswith("<svg")
        # Too large an SVG is never drawn
        monkeypatch.setattr(pl, "PLOT_BYTES_MAX", 100)
        drawn = []
        monkeypatch.setattr(sr, "render_steps", lambda *a, **kw: drawn.append(a))
        with pytest.warns(UserWarning):
            player = g.play(backend="viewer")
        with pytest.raises(ValueError, match="for 4 nodes and 3 edges.*Save it as .html instead"):
            player.svg
        assert drawn == []

    def test_widget(self, monkeypatch):
        pytest.importorskip("anywidget")
        player = path("abcd").bfs("a").play(backend="viewer")
        monkeypatch.setattr(sr, "_widget_host", lambda: False)
        assert player._repr_mimebundle_() is None
        assert 'class="ec-frames"' in player._repr_html_()
        monkeypatch.setattr(sr, "_widget_host", lambda: True)
        data, _ = player._repr_mimebundle_()
        widget = player.widget
        assert data["application/vnd.jupyter.widget-view+json"]["model_id"] == widget.model_id
        assert widget._esm == pl._runtime_js()
        assert widget.html == player.as_raw_html(runtime="none")
        assert 'class="ec-frames"' in widget.html and player._display_() is widget
        # The SVG player is no widget
        assert path("ab").bfs("a").play(backend="svg").widget is None

    def test_long_code(self):
        g = path("ab")
        g.note("x" * 5_000)
        p, _ = frames_in(g.play(backend="viewer").as_raw_html())
        (code,) = [m["code"] for m in p["frames"] if "x" * 10 in m["code"]]
        assert len(code) == pl.CODE_MAX and code.endswith("…")
