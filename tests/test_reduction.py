"""Tests for `plot(reduce=...)`: the summary graphs it draws (`edgecase.reduction`)."""

import math
import random
import re
from collections import Counter

import edgecase as ec
import pytest
from edgecase._core import block_summary, core_nodes, walk_sample
from edgecase.reduction import reduce_options, reduced


def _counts(graph, block_of):
    """The sizes of the blocks of `block_of` (node ID to block), the edges inside each, the
    edges between each pair of blocks and the edges left out, counted by hand."""
    sizes = Counter(block_of.values())
    inside, between, left_out = Counter(), Counter(), 0
    for _, s, t in graph.get_edges_as_tuples():
        if s not in block_of or t not in block_of:
            left_out += 1
        elif block_of[s] == block_of[t]:
            inside[block_of[s]] += 1
        else:
            a, b = block_of[s], block_of[t]
            between[(a, b) if graph.is_directed() else tuple(sorted((a, b)))] += 1
    return sizes, inside, between, left_out


def _directed():
    graph = ec.Graph(directed=True).add_nodes(["a", "b", "c", "d", "x"])
    graph.add_edges([("a", "b"), ("b", "a"), ("b", "c"), ("c", "a"), ("c", "d"), ("x", "a")])
    graph.set_node_attrs("team", {1: "red", 2: "red", 3: "blue", 4: "blue"})
    return graph


class TestBlockSummary:
    def test_louvain_matches_a_hand_count(self):
        graph = ec.karate_club()
        partition = graph.cmty_louvain(return_dict=True)
        sizes, inside, hubs, links, left_out = block_summary(graph._graph)
        want_sizes, want_inside, want_between, want_left = _counts(graph, partition)
        assert sizes == [want_sizes[b] for b in range(len(sizes))]
        assert inside == [want_inside[b] for b in range(len(sizes))]
        assert links == sorted((a, b, k) for (a, b), k in want_between.items())
        assert left_out == want_left == 0
        assert sum(inside) + sum(k for *_, k in links) == graph.count_edges()

    def test_hub_has_the_most_edge_ends(self):
        graph = ec.karate_club()
        partition = graph.cmty_louvain(return_dict=True)
        _, _, hubs, _, _ = block_summary(graph._graph)
        ends = Counter()
        for _, s, t in graph.get_edges_as_tuples():
            ends[s] += 1
            ends[t] += 1
        for block, hub in enumerate(hubs):
            members = [nid for nid, b in partition.items() if b == block]
            assert partition[hub] == block
            assert ends[hub] == max(ends[nid] for nid in members)
            assert hub == min(nid for nid in members if ends[nid] == ends[hub])

    def test_given_blocks_leave_out_the_other_nodes(self):
        graph = _directed()
        block_of = {1: 0, 2: 0, 3: 1, 4: 1}
        sizes, inside, _, links, left_out = block_summary(
            graph._graph, (list(block_of), list(block_of.values()))
        )
        want_sizes, want_inside, want_between, want_left = _counts(graph, block_of)
        assert sizes == [2, 2] and inside == [want_inside[0], want_inside[1]]
        # Directed, so one entry each way
        assert links == sorted((a, b, k) for (a, b), k in want_between.items())
        assert links == [(0, 1, 1), (1, 0, 1)]
        assert left_out == want_left == 1

    def test_directed_louvain_takes_the_graph_as_undirected(self):
        graph = _directed()
        sizes, inside, _, links, left_out = block_summary(graph._graph)
        assert sum(sizes) == 5 and left_out == 0
        assert sum(inside) + sum(k for *_, k in links) == graph.count_edges()


class TestCommunities:
    def test_summary_of_louvain(self):
        graph = ec.les_miserables()
        summary, note = reduced(graph, "communities")
        partition = graph.cmty_louvain(return_dict=True)
        sizes, inside, between, _ = _counts(graph, partition)
        nodes = summary.get_node_df()
        # The largest first, numbered from 0
        assert nodes["nodes"].to_list() == sorted(sizes.values(), reverse=True)
        assert nodes["community"].to_list() == list(range(len(sizes)))
        assert sorted(nodes["edges"].to_list()) == sorted(inside[b] for b in sizes)
        assert sum(summary.get_edge_attrs("links").values()) == sum(between.values())
        assert summary.count_edges() == len(between)
        assert note == {
            "to": "communities",
            "by": None,
            "nodes": graph.count_nodes(),
            "edges": graph.count_edges(),
            "blocks": len(sizes),
            "shown": len(sizes),
            "shown_nodes": graph.count_nodes(),
            "left_out_edges": 0,
        }

    def test_labels_are_the_hubs(self):
        graph = ec.les_miserables()
        summary, _ = reduced(graph, "communities")
        nodes = summary.get_node_df()
        assert nodes["label"].to_list() == nodes["hub"].to_list()
        assert "Valjean" in nodes["label"].to_list()

    def test_by_an_attribute(self):
        graph = ec.karate_club()
        summary, note = reduced(graph, {"to": "communities", "by": "faction"})
        factions = graph.get_node_attrs("faction")
        nodes = summary.get_node_df()
        counts = Counter(factions.values())
        assert nodes["nodes"].to_list() == sorted(counts.values(), reverse=True)
        assert nodes["label"].to_list() == [str(v) for v in nodes["faction"].to_list()]
        assert "community" not in nodes.columns
        assert note["by"] == "faction" and note["left_out_edges"] == 0

    def test_nodes_without_a_value_are_left_out(self):
        summary, note = reduced(_directed(), {"to": "communities", "by": "team"})
        assert summary.is_directed()
        assert summary.get_node_df()["label"].to_list() == ["red", "blue"]
        edges = summary.get_edge_df(labels=True)
        assert sorted(zip(edges["source"], edges["target"], edges["links"])) == [
            ("blue", "red", 1),
            ("red", "blue", 1),
        ]
        assert note["shown_nodes"] == 4 and note["left_out_edges"] == 1

    def test_max_keeps_the_largest(self):
        graph = ec.les_miserables()
        summary, note = reduced(graph, {"to": "communities", "max": 2})
        _, whole = reduced(graph, "communities")
        assert summary.count_nodes() == 2
        assert note["blocks"] == whole["blocks"] and note["shown"] == 2
        assert note["shown_nodes"] == sum(summary.get_node_attrs("nodes").values())
        assert note["shown_nodes"] < graph.count_nodes()

    def test_resolution(self):
        graph = ec.les_miserables()
        fine, _ = reduced(graph, {"to": "communities", "resolution": 3.0})
        want = len(set(graph.cmty_louvain(resolution=3.0, return_dict=True).values()))
        assert fine.count_nodes() == want

    def test_labels_are_made_unique(self):
        graph = ec.Graph().add_nodes(["a", "b", "c"]).add_edges([("a", "b"), ("b", "c")])
        graph.set_node_attrs("kind", {1: 1, 2: "1", 3: 1})
        summary, _ = reduced(graph, {"to": "communities", "by": "kind"})
        assert summary.get_node_df()["label"].to_list() == ["1", "1 (2)"]

    def test_the_graph_is_left_as_it_was(self):
        graph = ec.karate_club()
        before = graph.get_node_df().columns
        graph.plot(reduce="communities")
        assert graph.get_node_df().columns == before

    @pytest.mark.parametrize(
        ("reduce", "error", "match"),
        [
            (5, TypeError, "a string or a dict"),
            ({"by": "x"}, ValueError, "under 'to'"),
            ("bundles", ValueError, "Unknown reduce 'bundles'"),
            ({"to": "communities", "k": 2}, ValueError, "unknown option 'k'"),
            ({"to": "communities", "max": 0}, ValueError, "'max'"),
            ({"to": "communities", "max": 2.5}, ValueError, "'max'"),
            ({"to": "communities", "resolution": 0}, ValueError, "'resolution'"),
            ({"to": "communities", "resolution": math.nan}, ValueError, "'resolution'"),
            ({"to": "communities", "by": "nope"}, ValueError, "no node has a value of 'nope'"),
            ({"to": "communities", "by": 3}, TypeError, "'by'"),
            ({"to": "core", "by": "x"}, ValueError, "unknown option 'by' for 'core'"),
            ({"to": "core", "k": -1}, ValueError, "'k'"),
            ({"to": "core", "k": 1.5}, ValueError, "'k'"),
            ({"to": "core", "k": 99}, ValueError, "no core has k=99; the largest is k=4"),
            ({"to": "core", "max": 0}, ValueError, "'max'"),
            ({"to": "ego", "radius": -1}, ValueError, "'radius'"),
            ({"to": "ego", "radius": True}, ValueError, "'radius'"),
            ({"to": "ego", "nodes": "nobody"}, ValueError, "no node 'nobody'"),
            ({"to": "ego", "nodes": 99}, ValueError, "no node 99"),
            ({"to": "ego", "nodes": 2.5}, TypeError, "'nodes'"),
            ({"to": "ego", "nodes": []}, TypeError, "'nodes'"),
            ({"to": "ego", "nodes": [1, None]}, TypeError, "'nodes'"),
            ({"to": "sample", "k": 2}, ValueError, "unknown option 'k' for 'sample'"),
            ({"to": "sample", "max": 0}, ValueError, "'max'"),
            ({"to": "sample", "seed": -1}, ValueError, "'seed'"),
            ({"to": "sample", "seed": 1.5}, ValueError, "'seed'"),
            ({"to": "sample", "resolution": -1}, ValueError, "'resolution'"),
            ({"to": "sample", "by": 3}, TypeError, "'by'"),
            ({"to": "sample", "by": "nope"}, ValueError, "no node has a value of 'nope'"),
        ],
    )
    def test_bad_reduce_raises(self, reduce, error, match):
        with pytest.raises(error, match=match):
            ec.karate_club().plot(reduce=reduce)

    def test_options_take_defaults(self):
        assert reduce_options("communities") == (
            "communities",
            {"by": None, "resolution": 1.0, "max": 500},
        )
        assert reduce_options("core") == ("core", {"k": None, "max": 20_000})
        assert reduce_options({"to": "ego", "radius": 2}) == ("ego", {"nodes": None, "radius": 2})
        assert reduce_options("sample") == (
            "sample",
            {"by": None, "resolution": 1.0, "max": 2000, "seed": 42},
        )

    def test_unknown_kind_names_the_kinds(self):
        with pytest.raises(ValueError, match="use 'communities', 'core', 'ego', 'sample'"):
            reduced(ec.karate_club(), "bundles")


def _random_graph(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 60)
    graph = ec.Graph().add_nodes(range(n))
    pairs = {tuple(sorted(rng.sample(range(1, n + 1), 2))) for _ in range(rng.randint(0, 200))}
    return graph.add_edges(sorted(pairs)) if n > 1 else graph


def _core_size(graph, coreness, k):
    core = graph.subgraph(sorted(v for v, c in coreness.items() if c >= k))
    return core.count_nodes() + core.count_edges()


class TestCore:
    @pytest.mark.parametrize("seed", range(10))
    def test_each_core_is_that_of_coreness(self, seed):
        graph = _random_graph(seed)
        coreness = graph.coreness(return_dict=True)
        top = max(coreness.values())
        for k in range(top + 1):
            summary, note = reduced(graph, {"to": "core", "k": k})
            assert sorted(summary.get_node_ids(limit=None)) == sorted(
                v for v, c in coreness.items() if c >= k
            )
            assert note["k"] == k and note["max_k"] == top

    @pytest.mark.parametrize("budget", [12, 30, 100, 200, 400])
    def test_default_k_is_the_smallest_that_fits(self, budget):
        graph = ec.les_miserables()
        coreness = graph.coreness(return_dict=True)
        top = max(coreness.values())
        fits = [k for k in range(top + 1) if _core_size(graph, coreness, k) <= budget]
        summary, note = reduced(graph, {"to": "core", "max": budget})
        # The largest core, of 12 nodes and 62 edges, where none fits
        assert note["k"] == (fits[0] if fits else top)
        assert note["shown_nodes"] + note["shown_edges"] == _core_size(graph, coreness, note["k"])
        assert summary.count_nodes() == note["shown_nodes"]

    def test_the_whole_graph_where_it_fits(self):
        graph = ec.karate_club()
        summary, note = reduced(graph, "core")
        assert note == {
            "to": "core",
            "k": 0,
            "max_k": 4,
            "nodes": 34,
            "edges": 78,
            "shown_nodes": 34,
            "shown_edges": 78,
        }

    def test_none_fits_with_too_many_nodes(self):
        graph = ec.les_miserables()
        with pytest.raises(ValueError, match="the largest core, at k=9, has 12 nodes"):
            reduced(graph, {"to": "core", "max": 11})
        # Unless k is given
        _, note = reduced(graph, {"to": "core", "k": 9, "max": 11})
        assert note["shown_nodes"] == 12

    def test_self_loops_count_toward_the_budget(self):
        graph = ec.Graph().add_nodes(["a", "b", "c"])
        graph.add_edges([("a", "b"), ("b", "c"), ("c", "a"), ("a", "a")])
        # The triangle is the 2-core, of 3 nodes and 4 edges with the loop
        assert core_nodes(graph._graph, None, 7)[0] == 0
        assert core_nodes(graph._graph, None, 6)[0] == 2

    def test_directed_is_taken_as_undirected(self):
        summary, note = reduced(_directed(), {"to": "core", "k": 2})
        assert summary.is_directed()
        assert sorted(summary.get_node_df()["label"].to_list()) == ["a", "b", "c"]
        # a and b's two edges each way count twice
        assert note["max_k"] == 2 and summary.count_edges() == 4

    def test_keeps_ids_attributes_and_labels(self):
        graph = ec.karate_club()
        graph.set_node_attr_to_display("faction")
        summary, _ = reduced(graph, {"to": "core", "k": 4})
        factions = graph.get_node_attrs("faction")
        assert summary.get_node_attrs("faction") == {
            v: factions[v] for v in summary.get_node_ids(limit=None)
        }
        assert summary._display_attr == "faction"

    def test_drawn_as_is(self):
        graph = ec.les_miserables()
        summary, _ = reduced(graph, {"to": "core", "k": 6})
        args = {"seed": 1, "size_by": "degree", "label_by": "label"}
        assert graph.plot(reduce={"to": "core", "k": 6}, **args).svg == summary.plot(**args).svg


class TestEgo:
    @pytest.mark.parametrize("radius", range(4))
    def test_matches_ego_graph_either_way(self, radius):
        graph = _directed()
        summary, note = reduced(graph, {"to": "ego", "nodes": "d", "radius": radius})
        want = graph.ego_graph("d", radius=radius, mode="all")
        assert summary.get_node_ids(limit=None) == want.get_node_ids(limit=None)
        assert summary.get_edges_as_tuples() == want.get_edges_as_tuples()
        assert note["centers"] == [4] and note["radius"] == radius

    def test_around_several_nodes(self):
        graph = ec.les_miserables()
        summary, note = reduced(graph, {"to": "ego", "nodes": ["Myriel", "Javert"]})
        # By hops, though the graph is weighted
        want = set(graph.ego_graph("Myriel", weighted=False).get_node_ids(limit=None))
        want |= set(graph.ego_graph("Javert", weighted=False).get_node_ids(limit=None))
        assert set(summary.get_node_ids(limit=None)) == want
        assert note["shown_nodes"] == len(want)

    def test_default_is_the_node_with_the_most_edges(self):
        graph = ec.les_miserables()
        summary, note = reduced(graph, "ego")
        valjean = graph._resolve_node_id("Valjean")
        ends, around = Counter(), {valjean}
        for _, s, t in graph.get_edges_as_tuples():
            ends.update((s, t))
            if valjean in (s, t):
                around.update((s, t))
        assert note["centers"] == [valjean] and ends[valjean] == max(ends.values())
        assert set(summary.get_node_ids(limit=None)) == around

    @pytest.mark.parametrize("seed", range(5))
    def test_matches_ego_graph_on_random_graphs(self, seed):
        graph = _random_graph(seed)
        for radius in range(3):
            summary, _ = reduced(graph, {"to": "ego", "nodes": 1, "radius": radius})
            want = graph.ego_graph(1, radius=radius)
            assert summary.get_node_ids(limit=None) == want.get_node_ids(limit=None)

    def test_highlights_the_centers(self):
        graph = ec.les_miserables()
        reduce = {"to": "ego", "nodes": "Javert"}
        summary, note = reduced(graph, reduce)
        svg = graph.plot(reduce=reduce, seed=1).svg
        assert svg == summary.plot(seed=1, highlight=set(note["centers"])).svg
        # Unless the call highlights something else
        other = graph.plot(reduce=reduce, seed=1, highlight="Valjean").svg
        assert other == summary.plot(seed=1, highlight="Valjean").svg != svg


def _shares(sizes, budget):
    """Each block's share of `budget`, by hand: one for each block, then the rest by the largest
    remainders, the first block first on a tie; the whole sizes where they fit."""
    if sum(sizes) <= budget:
        return list(sizes)
    share = [1 if len(sizes) <= budget else 0 for _ in sizes]
    rest = budget - sum(share)
    left = [n - f for n, f in zip(sizes, share)]
    pool = sum(left)
    for b, n in enumerate(left):
        share[b] += rest * n // pool
    given = sum(share) - (budget - rest)
    ranked = sorted(range(len(sizes)), key=lambda b: -((rest * left[b]) % pool))
    for b in ranked[: rest - given]:
        share[b] += 1
    return share


def _planted(groups=8, size=60, seed=0):
    """Groups of nodes with dense insides and a few edges between them, the group of each as
    `group`, the sizes uneven."""
    rng = random.Random(seed)
    sizes = [size - 5 * g for g in range(groups)]
    graph = ec.Graph().add_nodes(range(sum(sizes)))
    ids = list(range(1, sum(sizes) + 1))
    group = dict(zip(ids, [g for g, n in enumerate(sizes) for _ in range(n)]))
    pairs = set()
    while len(pairs) < 1500:
        a = rng.choice(ids)
        same = [b for b in ids if group[b] == group[a]] if rng.random() < 0.85 else ids
        b = rng.choice(same)
        if a != b:
            pairs.add(tuple(sorted((a, b))))
    graph.add_edges(sorted(pairs))
    graph.set_node_attrs("group", group)
    return graph


def _grid(side):
    """A `side` by `side` grid, its nodes all of the one `group`."""
    graph = ec.Graph().add_nodes(range(side * side))
    graph.add_edges(
        [(k, k + 1) for k in range(1, side * side) if k % side]
        + [(k, k + side) for k in range(1, side * (side - 1) + 1)]
    )
    graph.set_node_attrs("group", dict.fromkeys(range(1, side * side + 1), 0))
    return graph


class TestSample:
    @pytest.mark.parametrize("budget", [5, 8, 50, 200, 339])
    def test_each_block_keeps_its_share(self, budget):
        graph = _planted()
        summary, note = reduced(graph, {"to": "sample", "by": "group", "max": budget})
        # The groups are numbered in the order of the node IDs, as the blocks are
        got = Counter(summary.get_node_attrs("group").values())
        assert [got[g] for g in range(8)] == _shares([60 - 5 * g for g in range(8)], budget)
        assert note["shown_nodes"] == budget and note["blocks"] == 8

    def test_every_block_shows(self):
        graph = _planted()
        summary, _ = reduced(graph, {"to": "sample", "by": "group", "max": 8})
        assert sorted(summary.get_node_attrs("group").values()) == list(range(8))

    def test_more_blocks_than_nodes(self):
        # 150 paths of 4 nodes, each its own block
        graph = ec.Graph().add_nodes(range(600))
        graph.add_edges([(k, k + 1) for k in range(1, 600) if k % 4])
        graph.set_node_attrs("group", {k: (k - 1) // 4 for k in range(1, 601)})
        summary, note = reduced(graph, {"to": "sample", "by": "group", "max": 100})
        assert note["shown_nodes"] == 100 and note["blocks"] == 150
        assert max(Counter(summary.get_node_attrs("group").values()).values()) == 1

    def test_all_the_nodes_where_they_fit(self):
        graph = ec.les_miserables()
        summary, note = reduced(graph, "sample")
        assert summary.get_node_ids(limit=None) == graph.get_node_ids(limit=None)
        assert summary.get_edges_as_tuples() == graph.get_edges_as_tuples()
        assert note["shown_nodes"] == 77 and note["shown_edges"] == 254
        assert note["left_out_nodes"] == 0

    @pytest.mark.parametrize("seed", range(3))
    def test_the_edges_are_those_among_the_nodes(self, seed):
        graph = _planted(seed=seed)
        summary, _ = reduced(graph, {"to": "sample", "max": 60, "seed": seed})
        ids = summary.get_node_ids(limit=None)
        assert summary.get_edges_as_tuples() == graph.subgraph(ids).get_edges_as_tuples()

    def test_the_walk_keeps_edges(self):
        # 100 of a grid's 2,500 nodes at random would keep about 8 of its 4,900 edges
        graph = _grid(50)
        _, note = reduced(graph, {"to": "sample", "by": "group", "max": 100})
        assert note["shown_nodes"] == 100 and note["shown_edges"] >= 80

    def test_a_block_with_no_edges_inside(self):
        # A grid with a leaf on each of 20 of its nodes, the leaves a block of their own: its
        # walk has no edge to take, and jumps
        graph = _grid(10)
        graph.add_nodes(range(100, 120))
        graph.add_edges([(k, k + 100) for k in range(1, 21)])
        graph.set_node_attrs("group", {k: 1 for k in range(101, 121)})
        summary, _ = reduced(graph, {"to": "sample", "by": "group", "max": 30})
        got = Counter(summary.get_node_attrs("group").values())
        assert [got[0], got[1]] == _shares([100, 20], 30) == [24, 6]

    def test_community_numbers_are_those_of_communities(self):
        graph = ec.les_miserables()
        summary, _ = reduced(graph, {"to": "sample", "max": 40})
        partition = graph.cmty_louvain(return_dict=True)
        sizes = Counter(partition.values())
        rank = {b: r for r, b in enumerate(sorted(sizes, key=lambda b: (-sizes[b], b)))}
        assert summary.get_node_attrs("community") == {
            nid: rank[partition[nid]] for nid in summary.get_node_ids(limit=None)
        }
        hubs, _ = reduced(graph, "communities")
        assert hubs.get_node_df()["nodes"].to_list() == sorted(sizes.values(), reverse=True)

    def test_the_seed(self):
        graph = _planted()

        def nodes(seed):
            summary, _ = reduced(graph, {"to": "sample", "max": 100, "seed": seed})
            return summary.get_node_ids(limit=None)

        assert nodes(1) == nodes(1) != nodes(2)

    def test_keeps_ids_and_attributes(self):
        graph = ec.les_miserables()
        summary, _ = reduced(graph, {"to": "sample", "max": 30})
        weights = graph.get_edge_attrs("weight")
        assert summary.get_edge_attrs("weight") == {
            eid: weights[eid] for eid, _, _ in summary.get_edges_as_tuples()
        }
        labels = summary.get_node_df()
        assert all(
            graph.get_label_from_id(nid) == label
            for nid, label in zip(labels["id"], labels["label"])
        )

    def test_nodes_without_a_value_are_left_out(self):
        graph = _directed()
        summary, note = reduced(graph, {"to": "sample", "by": "team"})
        assert summary.is_directed()
        assert sorted(summary.get_node_df()["label"].to_list()) == ["a", "b", "c", "d"]
        assert note["left_out_nodes"] == 1 and note["shown_edges"] == 5
        ids, ranks, blocks, left_out = walk_sample(
            graph._graph, ([1, 2, 3, 4], [0, 0, 1, 1]), 1.0, 2
        )
        assert (len(ids), blocks, left_out) == (2, 2, 1)
        assert ranks == [0, 1] and ids[0] in (1, 2) and ids[1] in (3, 4)

    def test_drawn_by_community(self):
        graph = ec.les_miserables()
        reduce = {"to": "sample", "max": 60}
        summary, _ = reduced(graph, reduce)
        args = {"seed": 1, "label_by": "label"}
        svg = graph.plot(reduce=reduce, **args).svg
        assert svg == summary.plot(color_by="community", **args).svg
        karate = ec.karate_club()
        faction = {"to": "sample", "by": "faction", "max": 20}
        assert (
            karate.plot(reduce=faction, seed=1).svg
            == reduced(karate, faction)[0].plot(color_by="faction", seed=1).svg
        )


class TestPlot:
    def test_draws_the_summary(self):
        graph = ec.les_miserables()
        summary, _ = reduced(graph, "communities")
        svg = graph.plot(reduce="communities", seed=1).svg
        assert svg.count("<circle") == summary.count_nodes()
        assert "Valjean" in svg

    def test_areas_and_widths_are_in_proportion(self):
        graph = ec.les_miserables()
        summary, _ = reduced(graph, "communities")
        svg = graph.plot(reduce="communities", seed=1, show_labels=False).svg
        radii = sorted(float(r) for r in re.findall(r'<circle[^>]* r="([\d.]+)"', svg))
        sizes = sorted(summary.get_node_attrs("nodes").values())
        top = radii[-1]
        for r, size in zip(radii, sizes):
            assert r == pytest.approx(max(top / 4, top * math.sqrt(size / sizes[-1])), abs=0.06)

    def test_crowded_sizes_are_cut(self):
        # 150 paths of 4 nodes, with no edges between them
        graph = ec.Graph().add_nodes(range(600))
        graph.add_edges([(k, k + 1) for k in range(1, 600) if k % 4])
        graph.set_node_attrs("group", {k: (k - 1) // 4 for k in range(1, 601)})
        svg = graph.plot(reduce={"to": "communities", "by": "group"}, show_labels=False).svg
        radii = [float(r) for r in re.findall(r'<circle[^>]* r="([\d.]+)"', svg)]
        assert len(radii) == 150 and len(set(radii)) == 1
        cover = math.pi * sum(r * r for r in radii) / (700 * 500)
        assert 0.11 < cover <= 0.121

    def test_arguments_apply_to_the_summary(self):
        graph = ec.les_miserables()
        plain = graph.plot(reduce="communities", seed=1, size_by="edges").svg
        default = graph.plot(reduce="communities", seed=1).svg
        assert plain != default
        colored = graph.plot(reduce="communities", seed=1, color_by="community").svg
        assert "community" in colored

    def test_copy_as_code_writes_reduce(self):
        player = ec.karate_club().plot(
            reduce={"to": "communities", "by": "faction"}, backend="viewer"
        )
        assert "reduce" in player._repr_html_()
