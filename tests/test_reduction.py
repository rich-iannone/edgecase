"""Tests for `plot(reduce=...)`: the summary graphs it draws (`edgecase.reduction`)."""

import base64
import gzip
import html
import json
import math
import random
import re
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import edgecase as ec
import edgecase.reduction as reduction
import edgecase.svg_renderer as svg_renderer
import pytest
from edgecase._core import (
    Scene,
    block_summary,
    block_tree,
    core_nodes,
    draw_backdrop,
    walk_sample,
)
from edgecase.reduction import _count, _of, reduce_options, reduced
from edgecase.svg_renderer import BACKDROP_COLORS

from tests.test_raster import FILL, LIGHTS, PAIRS, _decode, _pixel, _rgb
from tests.test_viewer import _options, _payload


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
        sizes, inside, hubs, links, left_out, _ = block_summary(graph._graph)
        want_sizes, want_inside, want_between, want_left = _counts(graph, partition)
        assert sizes == [want_sizes[b] for b in range(len(sizes))]
        assert inside == [want_inside[b] for b in range(len(sizes))]
        assert links == sorted((a, b, k) for (a, b), k in want_between.items())
        assert left_out == want_left == 0
        assert sum(inside) + sum(k for *_, k in links) == graph.count_edges()

    def test_hub_has_the_most_edge_ends(self):
        graph = ec.karate_club()
        partition = graph.cmty_louvain(return_dict=True)
        _, _, hubs, _, _, _ = block_summary(graph._graph)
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
        sizes, inside, _, links, left_out, _ = block_summary(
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
        sizes, inside, _, links, left_out, _ = block_summary(graph._graph)
        assert sum(sizes) == 5 and left_out == 0
        assert sum(inside) + sum(k for *_, k in links) == graph.count_edges()


def _check_tree(graph, tree, members, most):
    """Check each piece of `tree` (from `block_tree()` on `graph`, with the blocks `members`, as
    `(node IDs, block of each)`) against a count by hand."""
    parent, ends, sizes, inside, hubs = tree.blocks()
    ids, homes = tree.homes()
    assert ids == sorted(members[0])
    home = dict(zip(ids, homes))
    pieces = [tree.piece(b) for b in range(len(tree))]

    def chain(nid):
        """The blocks that `nid` is in, its finest first."""
        out = [home[nid]]
        while parent[out[-1]] is not None:
            out.append(parent[out[-1]])
        return out

    in_block = {b: set() for b in range(len(tree))}
    for nid in ids:
        for b in chain(nid):
            in_block[b].add(nid)
    # Preorder: a block's subtree is the blocks from it to its end, its parent before it
    for b, p in enumerate(parent):
        assert ends[b] > b
        if p is not None:
            assert p < b < ends[b] <= ends[p]
    # The top blocks in the order of the summary's, each the nodes given it
    top = tree.top()
    assert [p for p in parent if p is None] == [None] * len(top)
    for t, block in enumerate(top):
        assert in_block[block] == {n for n, b in zip(*members) if b == t}

    ends_of = Counter()
    edges = [(s, t) for _, s, t in graph.get_edges_as_tuples() if s in home and t in home]
    for s, t in edges:
        ends_of[s] += 1
        ends_of[t] += 1
    counted = 0
    for b, (blocks, nodes, among, outside) in enumerate(pieces):
        assert len(nodes) <= most
        assert nodes == sorted(nodes) and all(home[n] == b for n in nodes)
        assert [parent[c] for c in blocks] == [b] * len(blocks)
        assert [sizes[c] for c in blocks] == sorted((sizes[c] for c in blocks), reverse=True)
        assert sizes[b] == len(in_block[b])
        assert inside[b] == sum(1 for s, t in edges if s in in_block[b] and t in in_block[b])
        best = max(ends_of[n] for n in in_block[b])
        assert hubs[b] == min(n for n in in_block[b] if ends_of[n] == best)
        # The children: the blocks, then the nodes
        children = [in_block[c] for c in blocks] + [{n} for n in nodes]
        child_of = {n: i for i, child in enumerate(children) for n in child}
        want = Counter()
        for s, t in edges:
            if s not in child_of or t not in child_of:
                continue
            a, z = child_of[s], child_of[t]
            # A self-loop at a child node, but none inside a child block
            if a != z or a >= len(blocks):
                want[(a, z) if graph.is_directed() else tuple(sorted((a, z)))] += 1
        assert among == sorted((a, z, k) for (a, z), k in want.items())
        counted += sum(k for *_, k in among)
        # Their edges out of the piece, to each finest block, or from a node, to each node
        want = Counter()
        for s, t in edges:
            for x, y, way in [(s, t, 0), (t, s, 1)]:
                if x in child_of and y not in in_block[b]:
                    c = child_of[x]
                    # A child block's to a node directly in a block above, by the node
                    above = home[y] <= b < ends[home[y]]
                    node = y if c >= len(blocks) or above else None
                    want[(c, home[y], node, way if graph.is_directed() else 0)] += 1
        got = Counter()
        for c, block, node, frm, into in outside:
            got[(c, block, node, 0)] += frm
            got[(c, block, node, 1)] += into
        assert +got == want
    # Each edge once: in the finest piece both ends are in, or between top blocks
    across = sum(1 for s, t in edges if chain(s)[-1] != chain(t)[-1])
    assert counted + across == len(edges)


class TestBlockTree:
    @pytest.mark.parametrize("most", [2, 12, 40, 1000])
    def test_pieces_match_a_hand_count(self, most):
        graph = _planted()
        # Two top blocks of four groups each, split down to `most` nodes or fewer
        group = graph.get_node_attrs("group")
        members = (list(group), [g // 4 for g in group.values()])
        tree = block_tree(graph._graph, block_summary(graph._graph, members)[5], level_max=most)
        _check_tree(graph, tree, members, most)
        # No piece has more children than a split gives
        assert all(
            len(blocks) + len(nodes) <= most
            for blocks, nodes, *_ in map(tree.piece, range(len(tree)))
        )
        if most == 1000:
            assert len(tree) == 2
        else:
            assert all(tree.piece(t)[0] for t in tree.top())

    def test_the_top_is_the_summary(self):
        graph = ec.les_miserables()
        sizes, inside, hubs, _, _, blocks = block_summary(graph._graph)
        tree = block_tree(graph._graph, blocks, level_max=5)
        _, _, tree_sizes, tree_inside, tree_hubs = tree.blocks()
        top = tree.top()
        assert [tree_sizes[t] for t in top] == sizes
        assert [tree_inside[t] for t in top] == inside
        assert [tree_hubs[t] for t in top] == hubs
        partition = graph.cmty_louvain(return_dict=True)
        _check_tree(graph, tree, (list(partition), list(partition.values())), 5)

    def test_directed_parallel_and_self_loops(self):
        graph = ec.Graph(directed=True).add_nodes(range(_planted().count_nodes()))
        graph.add_edges([(s, t) for _, s, t in _planted().get_edges_as_tuples()])
        graph.add_edges([(1, 2), (2, 1), (3, 3), (5, 200), (200, 5), (200, 5)])
        tree = block_tree(graph._graph, block_summary(graph._graph)[5], level_max=20)
        # Louvain's blocks, as cmty_louvain() won't take a directed graph
        parent, *_ = tree.blocks()
        ids, homes = tree.homes()
        top = {block: t for t, block in enumerate(tree.top())}
        for i, b in enumerate(homes):
            while parent[b] is not None:
                b = parent[b]
            homes[i] = top[b]
        assert len(top) > 1
        _check_tree(graph, tree, (ids, homes), 20)

    def test_given_levels(self):
        graph = _planted()
        group = graph.get_node_attrs("group")
        members = (list(group), [0] * len(group))
        # The groups as a level below one top block, but for the nodes of the last, in none
        level = [g if g < 7 else None for g in group.values()]
        tree = block_tree(
            graph._graph, block_summary(graph._graph, members)[5], [level], level_max=30
        )
        _check_tree(graph, tree, members, 30)
        blocks, nodes, _, _ = tree.piece(0)
        assert nodes == sorted(n for n, g in group.items() if g == 7)
        _, _, sizes, _, _ = tree.blocks()
        # A group of more than 30 is split again
        assert sorted(sizes[c] for c in blocks) == sorted(
            Counter(g for g in group.values() if g < 7).values()
        )
        for c in blocks:
            if sizes[c] > 30:
                assert not tree.piece(c)[1] and tree.piece(c)[0]
        # A group's links to the nodes left in the top block are to each node
        outside = [o for c in blocks for o in tree.piece(c)[3] if o[1] == 0]
        assert outside and all(o[2] in nodes for o in outside)
        # The level's blocks have their groups, and Louvain's and the top none
        groups = tree.groups()
        assert groups[0] is None
        for c in blocks:
            members = set(tree.piece(c)[1]).union(*(tree.piece(d)[1] for d in tree.piece(c)[0]))
            level, g = groups[c]
            assert level == 0 and {group[v] for v in members} == {g}
            assert all(groups[d] is None for d in tree.piece(c)[0])

    def test_nodes_left_out_of_the_blocks(self):
        graph = _directed()
        members = ([1, 2, 3, 4], [0, 0, 1, 1])
        tree = block_tree(graph._graph, block_summary(graph._graph, members)[5])
        _check_tree(graph, tree, members, 100)
        assert tree.homes() == ([1, 2, 3, 4], [0, 0, 1, 1])

    def test_it_is_the_same_each_time(self):
        graph = _planted(seed=3)
        blocks = block_summary(graph._graph)[5]
        trees = [block_tree(graph._graph, blocks, level_max=15) for _ in range(2)]
        assert [[t.piece(b) for b in range(len(t))] for t in trees] == [
            [trees[0].piece(b) for b in range(len(trees[0]))]
        ] * 2

    def test_its_arguments_are_checked(self):
        graph = _directed()
        blocks = block_summary(graph._graph)[5]
        with pytest.raises(ValueError, match="level_max must be 2 or more, not 1"):
            block_tree(graph._graph, blocks, level_max=1)
        with pytest.raises(ValueError, match="resolution must be a positive number"):
            block_tree(graph._graph, blocks, resolution=0.0)
        with pytest.raises(ValueError, match="for each of the 5 nodes, not 2"):
            block_tree(graph._graph, blocks, [[0, 1]])
        twice = block_summary(graph._graph, ([1, 1], [0, 1]))[5]
        with pytest.raises(ValueError, match="the node 1 is in more than one"):
            block_tree(graph._graph, twice)
        with pytest.raises(IndexError, match="no block 99"):
            block_tree(graph._graph, blocks).piece(99)

    def test_positions_fit_their_discs(self):
        graph = _planted()
        group = graph.get_node_attrs("group")
        members = (list(group), [g // 4 for g in group.values()])
        tree = block_tree(graph._graph, block_summary(graph._graph, members)[5], level_max=12)
        top = ([0.0, 50.0], [0.0, 0.0], [20.0, 10.0])
        offsets, xs, ys, rs = tree.positions(*top, seed=1)
        _, _, sizes, _, _ = tree.blocks()
        assert len(offsets) == len(tree) + 1
        for b in range(len(tree)):
            blocks, nodes, _, _ = tree.piece(b)
            lo, hi = offsets[b], offsets[b + 1]
            assert hi - lo == len(blocks) + len(nodes)
            # Inside the disc less its border, apart, and in proportion to their sizes
            for i in range(lo, hi):
                assert math.hypot(xs[i], ys[i]) + rs[i] <= 0.94 + 1e-9
                for j in range(lo, i):
                    assert math.hypot(xs[i] - xs[j], ys[i] - ys[j]) >= 0.99 * (rs[i] + rs[j])
            kids = [sizes[c] for c in blocks] + [1] * len(nodes)
            for i, n in zip(range(lo, hi), kids):
                assert rs[i] ** 2 == pytest.approx(0.12 * 0.94**2 * n / sizes[b])
        # The same each time, and another seed or other forces give others
        assert tree.positions(*top, seed=1) == (offsets, xs, ys, rs)
        assert tree.positions(*top, seed=2)[1] != xs
        assert tree.positions(*top, seed=1, forces={"gravity": 1.0})[1] != xs

    def test_positions_fit_their_spheres_in_3d(self):
        graph = _planted()
        group = graph.get_node_attrs("group")
        members = (list(group), [g // 4 for g in group.values()])
        tree = block_tree(graph._graph, block_summary(graph._graph, members)[5], level_max=12)
        top = ([0.0, 50.0], [0.0, 0.0], [20.0, 10.0])
        offsets, xs, ys, rs, zs = tree.positions(*top, seed=1, z=[0.0, 5.0])
        _, _, sizes, _, _ = tree.blocks()
        deep = 0.0
        for b in range(len(tree)):
            lo, hi = offsets[b], offsets[b + 1]
            # Inside the sphere less its border, apart in depth too, and by area as in 2D
            for i in range(lo, hi):
                assert math.hypot(xs[i], ys[i], zs[i]) + rs[i] <= 0.94 + 1e-9
                deep = max(deep, abs(zs[i]))
                for j in range(lo, i):
                    apart = math.hypot(xs[i] - xs[j], ys[i] - ys[j], zs[i] - zs[j])
                    assert apart >= 0.99 * (rs[i] + rs[j])
            blocks, nodes, _, _ = tree.piece(b)
            kids = [sizes[c] for c in blocks] + [1] * len(nodes)
            for i, n in zip(range(lo, hi), kids):
                assert rs[i] ** 2 == pytest.approx(0.12 * 0.94**2 * n / sizes[b])
        assert deep > 0.1
        # The same each time, and not as in 2D
        assert tree.positions(*top, seed=1, z=[0.0, 5.0]) == (offsets, xs, ys, rs, zs)
        assert tree.positions(*top, seed=1)[1] != xs

    def test_positions_lean_toward_what_they_link_to(self):
        # Four cliques in a row, each joined to the next by five edges from its last nodes to
        # the next one's first, the first two in one top block and the last two in another
        graph = ec.Graph().add_nodes(range(80))
        pairs = []
        for c in range(4):
            at = 20 * c + 1
            pairs += [(at + i, at + j) for i in range(20) for j in range(i + 1, 20)]
            if c < 3:
                pairs += [(at + 19 - i, at + 20 + i) for i in range(5)]
        graph.add_edges(pairs)
        ids = list(range(1, 81))
        members = (ids, [(v - 1) // 40 for v in ids])
        tree = block_tree(graph._graph, block_summary(graph._graph, members)[5], level_max=25)
        offsets, xs, _, _ = tree.positions([-20.0, 20.0], [0.0, 0.0], [10.0, 10.0], seed=1)

        def x_of(node):
            """The x of the clique of `node` in its top block's disc."""
            for t in tree.top():
                for i, c in enumerate(tree.piece(t)[0]):
                    if node in tree.piece(c)[1]:
                        return xs[offsets[t] + i]

        # The cliques that link across, toward the other top block
        assert x_of(21) > x_of(1)
        assert x_of(41) < x_of(61)
        # In the first clique, the nodes that link to the next, on its side
        first = next(c for c in range(len(tree)) if 1 in tree.piece(c)[1])
        nodes = tree.piece(first)[1]
        at = {v: xs[offsets[first] + i] for i, v in enumerate(nodes)}
        bridged = [at[v] for v in nodes if v > 15]
        rest = [at[v] for v in nodes if v <= 15]
        assert sum(bridged) / len(bridged) > sum(rest) / len(rest)

    def test_positions_arguments_are_checked(self):
        graph = _planted()
        tree = block_tree(graph._graph, block_summary(graph._graph)[5])
        k = len(tree.top())
        with pytest.raises(ValueError, match=f"one for each of the {k} top blocks, not 1, "):
            tree.positions([0.0], [0.0] * k, [1.0] * k)
        with pytest.raises(ValueError, match="x, y, z and r must be finite"):
            tree.positions([math.nan] * k, [0.0] * k, [1.0] * k)
        with pytest.raises(ValueError, match="x, y, z and r must be finite"):
            tree.positions([0.0] * k, [0.0] * k, [1.0] * k, z=[math.inf] * k)
        with pytest.raises(ValueError, match=f"z: one for each of the {k} top blocks, not 1"):
            tree.positions([0.0] * k, [0.0] * k, [1.0] * k, z=[0.0])
        with pytest.raises(ValueError, match="unknown force 'pull'"):
            tree.positions([0.0] * k, [0.0] * k, [1.0] * k, forces={"pull": 1.0})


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
            ({"to": "core", "backdrop": 1}, TypeError, "'backdrop' must be True or False"),
            ({"to": "communities", "backdrop": "yes"}, TypeError, "'backdrop'"),
            ({"to": "communities", "open": 1}, TypeError, "'open' must be True or False"),
            ({"to": "core", "open": True}, ValueError, "'core' has none"),
            ({"to": "sample", "open": False}, ValueError, "'sample' has none"),
            ({"to": "communities", "by": []}, TypeError, "or a list of them"),
            ({"to": "communities", "by": ["faction", 3]}, TypeError, "or a list of them"),
            (
                {"to": "communities", "by": ["faction", "club"]},
                ValueError,
                "with 'open': True; use 'faction' alone",
            ),
        ],
    )
    def test_bad_reduce_raises(self, reduce, error, match):
        with pytest.raises(error, match=match):
            ec.karate_club().plot(reduce=reduce)

    def test_options_take_defaults(self):
        assert reduce_options("communities") == (
            "communities",
            {"by": None, "resolution": 1.0, "max": 500, "open": False, "backdrop": False},
        )
        assert reduce_options("core") == ("core", {"k": None, "max": 20_000, "backdrop": False})
        assert reduce_options({"to": "ego", "radius": 2}) == (
            "ego",
            {"nodes": None, "radius": 2, "backdrop": False},
        )
        assert reduce_options("sample") == (
            "sample",
            {"by": None, "resolution": 1.0, "max": 2000, "seed": 42, "backdrop": False},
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
        # Without the legend, which notes what the core is of the graph
        args = {"seed": 1, "size_by": "degree", "label_by": "label", "legend": False}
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
        args = {"seed": 1, "legend": False}
        svg = graph.plot(reduce=reduce, **args).svg
        assert svg == summary.plot(highlight=set(note["centers"]), **args).svg
        # Unless the call highlights something else
        other = graph.plot(reduce=reduce, highlight="Valjean", **args).svg
        assert other == summary.plot(highlight="Valjean", **args).svg != svg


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
        args = {"seed": 1, "label_by": "label", "legend": False}
        svg = graph.plot(reduce=reduce, **args).svg
        assert svg == summary.plot(color_by="community", **args).svg
        karate = ec.karate_club()
        faction = {"to": "sample", "by": "faction", "max": 20}
        assert (
            karate.plot(reduce=faction, seed=1, legend=False).svg
            == reduced(karate, faction)[0].plot(color_by="faction", seed=1, legend=False).svg
        )
        # The legend's swatches, as for the summary, before the note
        texts = _texts(karate.plot(reduce=faction, seed=1).svg)
        assert texts[: texts.index("Sample")] == _texts(
            reduced(karate, faction)[0].plot(color_by="faction", seed=1).svg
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

    def test_copy_as_code_writes_reduce(self, tmp_path):
        reduce = {"to": "communities", "by": "faction"}
        arg = json.dumps(["reduce", '{"to": "communities", "by": "faction"}'])
        player = ec.karate_club().plot(reduce=reduce, backend="viewer")
        assert arg in player._repr_html_()
        # And the viewer of a figure
        ec.karate_club().plot(reduce=reduce, explore=tmp_path / "explore.html")
        assert arg in (tmp_path / "explore.html").read_text()


def _chunk(data):
    """A chunk's header and columns, a column left out of it filled with its value."""
    header, columns = _payload(data)
    counts = {
        "children": ["x", "y", "z", "r", "size", "fill", "border", "label_color", "label_order"],
        "blocks": ["block"],
        "nodes": ["node_id", "node_id_hi", "member"],
        "edges": ["src", "tgt", "links"],
        "outside": ["out_child", "out_block", "out_node", "out_from", "out_into"],
    }
    for count, names in counts.items():
        for name in names:
            if name in header["constants"]:
                columns[name] = (header["constants"][name],) * header[count]
    return header, columns


def _opened(graph, reduce=None, **arguments):
    """The viewer's plot of `graph`'s summary of communities that opens (with the options of
    `reduce`): its payload's header and columns, with constants filled in, and each block's
    chunk (or None)."""
    reduce = {"to": "communities", "open": True, **(reduce or {})}
    html = graph.plot(reduce=reduce, backend="viewer", **arguments)._repr_html_()
    payload = re.search(r'class="ec-payload">([^<]+)<', html).group(1)
    header, columns = _payload(base64.b64decode(payload))
    for name, value in header["constants"].items():
        columns.setdefault(name, (value,) * header["nodes"])
    in_page = _in_page(html)
    chunks = [
        _chunk(in_page[0][b]) if b in in_page[0] else None
        for b in range(header["levels"]["blocks"])
    ]
    return header, columns, chunks


def _in_page(html):
    """The levels in a page: each block's chunk and its tooltips' table, by the block, and the
    members' table (or None)."""
    chunks = r'class="ec-chunks" data-index="([^"]*)" data-members="([^"]*)">([^<]*)<'
    found = re.search(chunks, html)
    data = found.group(3)
    # Each chunk is a run of the base64 that decodes alone
    chunks = {
        b: base64.b64decode(data[start // 3 * 4 : (start + size) // 3 * 4])
        for b, start, size in json.loads(found.group(1))
    }
    at = json.loads(found.group(2))
    members = at and base64.b64decode(data)[at[0] : at[0] + at[1]]
    found = re.search(r'class="ec-level-tips" data-index="([^"]*)">([^<]*)<', html)
    runs = base64.b64decode(found.group(2))
    tips = {
        b: json.loads(gzip.decompress(runs[start : start + size]))
        for b, start, size in json.loads(found.group(1))
    }
    return chunks, tips, members


def _level_tips(html):
    """Each block's tooltips, as the page has them (or None), and the members' table."""
    header, _ = _payload(base64.b64decode(re.search(r'class="ec-payload">([^<]+)<', html)[1]))
    _, tips, members = _in_page(html)
    return [tips.get(b) for b in range(header["levels"]["blocks"])], members and _payload(members)


def _rows(table, count):
    """A tooltips' table as its rows, each a dict of the values it has."""
    rows = [{} for _ in range(count)]
    for key, column in zip(table["k"], table["c"]):
        cells = column.items() if isinstance(column, dict) else enumerate(column)
        for i, value in cells:
            rows[int(i)][key] = value
    return rows


def _regions():
    """`_planted()`'s groups in 2 regions, of 4 each, with a score of each node's own."""
    graph = _planted()
    group = graph.get_node_attrs("group")
    graph.set_node_attrs("region", {v: f"r{g // 4}" for v, g in group.items()})
    graph.set_node_attrs("score", {v: v / 2 for v in group})
    return graph


def _texts(markup):
    return re.findall(r"<text [^>]*>([^<]*)</text>", markup)


# A disc open, drawn faint
_FAINT = 'fill-opacity="0.08"'


def _figure_nodes(svg):
    """A figure's nodes, each its tooltip and its circle."""
    circles = re.findall(r"<circle [^>]*data-node=[^>]*>", svg)
    return [
        (json.loads(html.unescape(re.search("data-attrs='([^']*)'", c)[1])), c) for c in circles
    ]


def _edge_tips(svg):
    """A figure's edges' tooltips, as its edges have them."""
    tips = re.findall(r" data-edge=\"[^\"]*\" data-attrs='([^']*)'", svg)
    return [json.loads(html.unescape(tip)) for tip in tips]


def _note(texts, title):
    # The legend's note, from its title on
    return texts[texts.index(title) :]


class TestOpen:
    def test_the_chunks_are_the_trees_pieces(self, monkeypatch):
        monkeypatch.setattr(reduction, "LEVEL_MAX", 12)
        graph = ec.les_miserables()
        header, columns, chunks = _opened(graph, seed=1)
        summary, note = reduced(graph, {"to": "communities", "open": True})
        tree = block_tree(graph._graph, note["open"]["blocks"], level_max=12)
        index = header["levels"]
        parent, _, sizes, inside, _ = tree.blocks()
        assert (index["blocks"], index["seed"]) == (len(tree), 1)
        assert (index["parent"], index["sizes"], index["inside"]) == (parent, sizes, inside)
        # The summary's most links, which its edge widths are by
        assert index["links"] == max(summary.get_edge_attrs("links").values())
        assert index["top"] == [tree.top()[b] for b in note["open"]["order"]]
        assert len(tree) > len(tree.top()) and all(chunks)

        # Laid out in the scene's discs, relative to each
        top = [index["top"].index(b) for b in tree.top()]
        discs = [[columns[c][i] for i in top] for c in ("x", "y", "r")]
        offsets, xs, ys, rs = tree.positions(*discs, seed=1)
        ids, homes = tree.homes()
        for b, (chunk, part) in enumerate(chunks):
            blocks, nodes, edges, outside = tree.piece(b)
            lo, hi = offsets[b], offsets[b + 1]
            assert (chunk["block"], chunk["parent"]) == (b, parent[b])
            assert (chunk["size"], chunk["inside"]) == (sizes[b], inside[b])
            assert (chunk["blocks"], chunk["nodes"]) == (len(blocks), len(nodes))
            assert part["block"] == tuple(blocks)
            hi_ids = [v >> 32 for v in nodes]
            assert (part["node_id"], part["node_id_hi"]) == (tuple(nodes), tuple(hi_ids))
            for name, want in (("x", xs), ("y", ys), ("r", rs)):
                assert part[name] == pytest.approx(want[lo:hi], abs=1e-6)
            assert list(zip(part["src"], part["tgt"], part["links"])) == edges
            # The links outside, with a node's place among its finest block's children
            out = list(zip(*(part[c] for c in ("out_child", "out_block", "out_node"))))
            out = [(*o, f, i) for o, f, i in zip(out, part["out_from"], part["out_into"])]
            assert len(out) == len(outside) == chunk["outside"]
            for (c, o, n, f, i), want in zip(out, outside):
                node = want[2]
                if node is None:
                    assert n == 2**32 - 1
                else:
                    home = homes[ids.index(node)]
                    assert node == chunks[home][1]["node_id"][n - len(tree.piece(home)[0])]
                assert (c, o, f, i) == (want[0], want[1], want[3], want[4])
            # The children named, the blocks first by their hubs, with those that link most first
            hubs = [graph.get_label_from_id(tree.blocks()[4][c]) for c in blocks]
            labels = [graph.get_label_from_id(v) for v in nodes]
            assert chunk["names"] == hubs + labels
            order = part["label_order"]
            assert order[: len(blocks)] == tuple(range(len(blocks)))
            assert sorted(order) == list(range(len(blocks) + len(nodes)))

    def test_each_disc_opens_into_its_own_block(self, monkeypatch):
        # The scene has the summary's nodes in the order of their IDs, not as they were added
        monkeypatch.setattr(reduction, "LEVEL_MAX", 5)
        graph = ec.les_miserables()
        summary, _ = reduced(graph, "communities")
        header, columns, chunks = _opened(graph, seed=1)
        index = header["levels"]
        assert list(columns["node_id"]) != sorted(columns["node_id"])
        attrs = {name: summary.get_node_attrs(name) for name in ("nodes", "hub")}
        for i, b in enumerate(index["top"]):
            nid = columns["node_id"][i]
            assert index["sizes"][b] == attrs["nodes"][nid]
            # Its hub is among the members below it
            members, todo = [], [b]
            while todo:
                chunk, part = chunks[todo.pop()]
                members += chunk["names"][chunk["blocks"] :]
                todo += part["block"]
            assert attrs["hub"][nid] in members and len(members) == attrs["nodes"][nid]

    def test_the_children_have_their_top_blocks_colors(self):
        graph = ec.les_miserables()
        header, columns, chunks = _opened(graph, seed=1)
        index = header["levels"]
        top_of = {b: i for i, b in enumerate(index["top"])}
        for b, (_, part) in enumerate(chunks):
            t = b
            while index["parent"][t] is not None:
                t = index["parent"][t]
            for name in ("fill", "border", "label_color"):
                assert set(part[name]) == {columns[name][top_of[t]]}

    def test_levels_of_a_known_hierarchy(self):
        graph = _planted()
        group = graph.get_node_attrs("group")
        graph.set_node_attrs("region", {v: f"r{g // 4}" for v, g in group.items()})
        header, _, chunks = _opened(graph, {"by": ["region", "group"]}, seed=1)
        index = header["levels"]
        tops = sorted(index["top"])
        assert len(tops) == 2
        # Each region opens into its groups, named by their values, and each into its nodes
        names = sorted(n for b in tops for n in chunks[b][0]["names"])
        assert names == [str(g) for g in range(8)]
        for b in tops:
            for c in chunks[b][1]["block"]:
                chunk, part = chunks[c]
                assert chunk["blocks"] == 0
                (g,) = {group[v] for v in part["node_id"]}
                assert chunk["parent"] == b and str(g) in chunks[b][0]["names"]

    def test_links_to_blocks_not_drawn_are_left_out(self):
        graph = ec.les_miserables()
        header, _, chunks = _opened(graph, {"max": 2}, seed=1)
        index = header["levels"]
        drawn = set()
        for b in range(index["blocks"]):
            t = b
            while index["parent"][t] is not None:
                t = index["parent"][t]
            if t in index["top"]:
                drawn.add(b)
        assert len(index["top"]) == 2 and 0 < len(drawn) < index["blocks"]
        assert {b for b, chunk in enumerate(chunks) if chunk} == drawn
        assert all(set(chunks[b][1]["out_block"]) <= drawn for b in drawn)
        assert any(chunks[b][0]["outside"] for b in drawn)

    def test_the_same_with_a_seed(self):
        graph = ec.les_miserables()
        reduce = {"to": "communities", "open": True}
        pages = [graph.plot(reduce=reduce, backend="viewer", seed=3)._repr_html_() for _ in "ab"]
        chunks = [re.search(r'class="ec-chunks"[^>]*>([^<]+)<', page).group(1) for page in pages]
        assert chunks[0] == chunks[1]
        # Without one, a seed is drawn and noted
        seeds = {_opened(graph)[0]["levels"]["seed"] for _ in "ab"}
        assert len(seeds) == 2 and all(0 <= s < 2**53 for s in seeds)

    def test_figures_and_other_viewers_draw_the_top_level(self, tmp_path):
        graph = ec.les_miserables()
        reduce = {"to": "communities", "open": True}
        assert graph.plot(reduce=reduce, seed=1).svg == graph.plot(reduce="communities", seed=1).svg
        assert (
            graph.plot(reduce=reduce, seed=1, backend="png")._repr_png_()
            == graph.plot(reduce="communities", seed=1, backend="png")._repr_png_()
        )
        # A viewer that doesn't open has no levels, nor does the viewer of a figure
        html = graph.plot(reduce="communities", backend="viewer", seed=1)._repr_html_()
        payload = re.search(r'class="ec-payload">([^<]+)<', html).group(1)
        assert _payload(base64.b64decode(payload))[0]["levels"] is None
        assert 'class="ec-chunks"' not in html
        graph.plot(reduce=reduce, seed=1, explore=tmp_path / "explore.html")
        assert 'class="ec-chunks"' not in (tmp_path / "explore.html").read_text()

    def test_in_3d_the_chunks_are_laid_out_in_the_spheres(self, monkeypatch):
        monkeypatch.setattr(reduction, "LEVEL_MAX", 12)
        graph = ec.les_miserables()
        header, columns, chunks = _opened(graph, seed=1, dim=3)
        _, note = reduced(graph, {"to": "communities", "open": True})
        tree = block_tree(graph._graph, note["open"]["blocks"], level_max=12)
        index = header["levels"]
        assert header["space"] and len(tree) > len(tree.top()) and all(chunks)
        # Each piece in its parent's sphere, at the top the scene's nodes
        top = [index["top"].index(b) for b in tree.top()]
        discs = [[columns[c][i] for i in top] for c in ("x", "y", "r", "z")]
        offsets, xs, ys, rs, zs = tree.positions(*discs[:3], seed=1, z=discs[3])
        assert any(zs)
        for b, (_, part) in enumerate(chunks):
            lo, hi = offsets[b], offsets[b + 1]
            for name, want in (("x", xs), ("y", ys), ("z", zs), ("r", rs)):
                assert part[name] == pytest.approx(want[lo:hi], abs=1e-6)
        # A 2D page's chunks have no depths
        _, _, flat = _opened(graph, seed=1)
        assert all("z" not in part for _, part in flat)

    def test_in_3d_the_figures_draw_the_top_level_without_a_view(self):
        graph = ec.les_miserables()
        reduce = {"to": "communities", "open": True}
        plain = graph.plot(reduce="communities", seed=1, dim=3)
        assert graph.plot(reduce=reduce, seed=1, dim=3).svg == plain.svg
        png = graph.plot(reduce=reduce, seed=1, dim=3, backend="png")._repr_png_()
        assert png == graph.plot(reduce="communities", seed=1, dim=3, backend="png")._repr_png_()

    def test_in_3d_blocks_open_by_their_size_as_seen(self):
        # Turned so that Valjean's block is near, it opens, and turned around, far behind the
        # target, it is drawn smaller and stays closed
        graph = ec.les_miserables()
        reduce = {"to": "communities", "open": True}
        valjean = {}
        for yaw in (90, 270):
            svg = graph.plot(reduce=reduce, seed=1, dim=3, view={"zoom": 2, "yaw": yaw}).svg
            (circle,) = [c for t, c in _figure_nodes(svg) if t.get("hub") == "Valjean"]
            valjean[yaw] = (float(re.search(' r="([^"]*)"', circle)[1]), _FAINT in circle)
        assert valjean[270][1] and not valjean[90][1]
        assert valjean[90][0] < valjean[270][0]

    def test_in_3d_the_figures_draw_the_levels_open_at_the_view(self):
        graph = _regions()
        reduce = {"to": "communities", "open": True, "by": ["region", "group"]}
        view = {"open": ["r0", ("r1", 5)]}
        svg = graph.plot(reduce=reduce, seed=1, dim=3, view=view).svg
        nodes = _figure_nodes(svg)
        tops = sorted(t.get("label", t.get("name")) for t, _ in nodes if "score" not in t)
        assert tops == [str(g) for g in range(8)] + ["r0", "r1"]
        assert len(nodes) == 45
        assert sorted(t.get("label", t.get("name")) for t, c in nodes if _FAINT in c) == [
            "5",
            "r0",
            "r1",
        ]
        png = graph.plot(reduce=reduce, seed=1, dim=3, view=view, backend="png")._repr_png_()
        closed = graph.plot(reduce=reduce, seed=1, dim=3, view={}, backend="png")._repr_png_()
        assert png[0] != closed[0]

    def test_in_3d_the_filters_mute_the_figures_blocks(self):
        graph = _regions()
        reduce = {"to": "communities", "open": True, "by": ["region", "group"]}
        filters = [{"attr": "score", "of": "members", "range": (0, 40)}]
        view = {"open": ["r0", "r1"]}

        def fills(**arguments):
            svg = graph.plot(reduce=reduce, seed=1, dim=3, view=view, **arguments).svg
            return {
                t.get("label", t.get("name")): re.search('fill="([^"]*)"', c)[1]
                for t, c in _figure_nodes(svg)
            }

        # Shaded as spheres, the muted blocks in the muted color
        fill, plain = fills(filters=filters), fills()
        assert sorted(fill) == ["0", "1", "2", "3", "r0", "r1"]
        assert fill["2"] == fill["3"] != fill["0"] == fill["1"]
        assert fill["r1"] not in (fill["r0"], plain["r1"]) and fill["r0"] == plain["r0"]
        assert len(plain) == 10

    def test_a_turn_is_of_a_3d_scene(self, monkeypatch):
        open_levels = reduction.rust.open_levels

        def turned(*arguments):
            return open_levels(*arguments[:-1], (10.0, None, None))

        monkeypatch.setattr(reduction.rust, "open_levels", turned)
        with pytest.raises(ValueError, match="a turn is of a 3D scene, with a space"):
            _regions().plot(reduce={"to": "communities", "open": True}, view={"open": ["r0"]})

    def test_each_blocks_children_have_tooltips(self, monkeypatch):
        monkeypatch.setattr(reduction, "LEVEL_MAX", 5)
        graph = ec.les_miserables()
        reduce = {"to": "communities", "open": True}
        html = graph.plot(reduce=reduce, backend="viewer", seed=1)._repr_html_()
        header, _, chunks = _opened(graph, seed=1)
        index = header["levels"]
        tips, _ = _level_tips(html)
        # One table for each block drawn, a row for each child
        assert [t is None for t in tips] == [c is None for c in chunks]
        for (chunk, part), table in ((c, t) for c, t in zip(chunks, tips) if c):
            rows = _rows(table, chunk["children"])
            # A child block's name, nodes, edges inside and hub, as the index has them
            for row, c in zip(rows, part["block"]):
                assert row["name"] == index["names"][c]
                assert (row["nodes"], row["edges"]) == (index["sizes"][c], index["inside"][c])
                assert "hub" in row
            # A node's ID and label, as the chunk names it
            names = chunk["names"][chunk["blocks"] :]
            for row, v, name in zip(rows[chunk["blocks"] :], part["node_id"], names):
                assert row["id"] == str(v) and row.get("label", row["id"]) == name
            if not chunk["blocks"]:
                assert table["k"][:2] == ["id", "label"]
        # The index names each block, as its parent's chunk names it
        for chunk, part in filter(None, chunks):
            assert chunk["names"][: chunk["blocks"]] == [index["names"][c] for c in part["block"]]

    def test_a_blocks_tooltip_has_the_level_that_made_it(self):
        graph = _regions()
        reduce = {"to": "communities", "open": True, "by": ["region", "group"]}
        html = graph.plot(reduce=reduce, backend="viewer", seed=1)._repr_html_()
        header, _, chunks = _opened(graph, {"by": ["region", "group"]}, seed=1)
        tips, _ = _level_tips(html)
        for b in header["levels"]["top"]:
            table, chunk = tips[b], chunks[b][0]
            # The groups in a region, each named by its value of the level that made it
            assert table["k"][:2] == ["name", "group"]
            assert table["c"][0] == table["c"][1] == chunk["names"]
        # And the members' own attributes
        b = chunks[header["levels"]["top"][0]][1]["block"][0]
        assert {"id", "group", "region", "score"} <= set(tips[b]["k"])

    def test_color_by_colors_the_members(self):
        graph = _regions()
        group = graph.get_node_attrs("group")
        reduce = {"to": "communities", "by": ["region", "group"]}
        # By an attribute of the members alone, the discs as without color_by=, and the members
        # of a group alike, those of each group in their own color
        header, columns, chunks = _opened(graph, reduce, seed=1, color_by="group")
        _, plain, _ = _opened(graph, reduce, seed=1)
        assert columns["fill"] == plain["fill"]
        colors = {}
        for chunk, part in filter(None, chunks):
            nb = chunk["blocks"]
            assert set(part["fill"][:nb]) <= set(plain["fill"])
            for v, fill in zip(part["node_id"], part["fill"][nb:]):
                colors.setdefault(group[v], set()).add(fill)
        assert len(colors) == 8 and all(len(c) == 1 for c in colors.values())
        assert len(set.union(*colors.values())) == 8
        # By one the summary has too, on one scale with it: each member as its region's disc
        header, columns, chunks = _opened(graph, reduce, seed=1, color_by="region")
        index = header["levels"]
        assert len(set(columns["fill"])) == 2
        for i, b in enumerate(index["top"]):
            for c in [b, *chunks[b][1]["block"]]:
                chunk, part = chunks[c]
                assert set(part["fill"][chunk["blocks"] :]) <= {columns["fill"][i]}
        # The members' swatches, by their places in the legend plus 1, by the members' places
        # among the tree's nodes, as the chunks have them
        reduce = {**reduce, "open": True}
        html = graph.plot(reduce=reduce, backend="viewer", seed=1, color_by="group")._repr_html_()
        _, (table, members) = _level_tips(html)
        _, _, chunks = _opened(graph, reduce, seed=1, color_by="group")
        assert table["members"] == 340 and len(members["key"]) == 340
        keys = {}
        for _, part in filter(None, chunks):
            for v, m in zip(part["node_id"], part["member"]):
                keys.setdefault(group[v], set()).add(members["key"][m])
        assert sorted(k for (k,) in keys.values()) == list(range(1, 9))

    def test_the_filters_reach_the_members(self):
        graph = _regions()
        reduce = {"to": "communities", "open": True}
        html = graph.plot(reduce=reduce, backend="viewer", seed=1)._repr_html_()
        _, (table, members) = _level_tips(html)
        # Their numeric attributes, less the least, by the members' places among the tree's
        score = {f["name"]: f for f in table["filters"]}["score"]
        assert (score["of"], score["min"], score["max"]) == ("members", 0.5, 170.0)
        assert sorted(members[score["column"]]) == [v / 2 - 0.5 for v in range(1, 341)]
        # filters= takes them, by "of" or by their name alone
        for of in ({"of": "members"}, {}):
            f = [{"attr": "score", "range": [10, 20], **of}]
            html = graph.plot(reduce=reduce, backend="viewer", seed=1, filters=f)._repr_html_()
            assert _options(html)["state"]["filters"] == [
                {"attr": "score", "of": of.get("of"), "range": [10.0, 20.0]}
            ]
        with pytest.raises(ValueError, match="the nodes, edges or members have no attribute 'x'"):
            graph.plot(reduce=reduce, backend="viewer", filters=[{"attr": "x", "range": [1, 2]}])
        with pytest.raises(ValueError, match="the members have no attribute 'x'"):
            f = [{"attr": "x", "of": "members", "range": [1, 2]}]
            graph.plot(reduce=reduce, backend="viewer", filters=f)

    def test_the_view_has_the_blocks_open(self):
        graph = _regions()
        reduce = {"to": "communities", "open": True, "by": ["region", "group"]}
        view = {"x": 1, "open": ["r0", ("r1", 5)]}
        html = graph.plot(reduce=reduce, backend="viewer", seed=1, view=view)._repr_html_()
        assert _options(html)["state"]["view"]["open"] == [["r0"], ["r1", "5"]]
        # The figures draw them open too
        svg = graph.plot(reduce=reduce, seed=1, view=view).svg
        assert svg != graph.plot(reduce=reduce, seed=1, view={"x": 1}).svg
        for value, error in [(5, TypeError), ("r0", TypeError), ([[]], ValueError),
                             ([1.5], TypeError), ([["r0", True]], TypeError)]:  # fmt: skip
            with pytest.raises(error, match=r"view\['open'\] takes a list of blocks"):
                graph.plot(reduce=reduce, backend="viewer", view={"open": value})

    def test_the_figures_draw_the_levels_open_at_the_view(self):
        graph = _regions()
        reduce = {"to": "communities", "open": True, "by": ["region", "group"]}
        view = {"open": ["r0", ("r1", 5)]}
        svg = graph.plot(reduce=reduce, seed=1, view=view).svg
        nodes = _figure_nodes(svg)
        # Both regions open into their groups, and group 5 into its members, the discs open
        # drawn faint
        tops = [t["label"] for t, _ in nodes if "region" in t and "score" not in t]
        groups = [t["name"] for t, _ in nodes if "name" in t]
        members = [t for t, _ in nodes if "score" in t]
        assert sorted(tops) == ["r0", "r1"] and sorted(groups) == [str(g) for g in range(8)]
        assert len(members) == 35 and {t["group"] for t in members} == {5}
        faint = sorted(t.get("label", t.get("name")) for t, c in nodes if _FAINT in c)
        assert faint == ["5", "r0", "r1"]
        # The edges between what is drawn, each with the links it stands for
        edges = _edge_tips(svg)
        assert edges and all(sorted(e) == ["edge", "links"] for e in edges)
        assert {"edge": "0 — 1", "links": 16} in edges
        # The images draw the same levels
        png = graph.plot(reduce=reduce, seed=1, view=view, backend="png")._repr_png_()[0]
        closed = graph.plot(reduce=reduce, seed=1, view={}, backend="png")._repr_png_()[0]
        assert png != closed
        # With the graph behind, placed by the summary's discs
        backed = graph.plot(reduce={**reduce, "backdrop": True}, seed=1, view=view).svg
        assert "<image " in backed and len(_figure_nodes(backed)) == len(nodes)
        # The levels' pieces are laid out in their discs, whatever forces= has for the summary's
        together = graph.plot(reduce=reduce, seed=1, view=view, forces={"pieces": "together"})
        assert len(_figure_nodes(together.svg)) == len(nodes)

    def test_the_figures_open_blocks_large_on_screen(self):
        # Without names, at the view's zoom, as the viewer does, and without a view, none
        graph = ec.les_miserables()
        reduce = {"to": "communities", "open": True}
        zoomed = graph.plot(reduce=reduce, seed=1, view={"zoom": 2.5}).svg
        assert _FAINT in zoomed and len(_figure_nodes(zoomed)) > 6
        home = graph.plot(reduce=reduce, seed=1).svg
        assert _FAINT not in home and len(_figure_nodes(home)) == 6

    def test_the_filters_mute_the_figures_blocks(self):
        # The blocks with none of their members shown are drawn muted, and don't open
        graph = _regions()
        reduce = {"to": "communities", "open": True, "by": ["region", "group"]}
        filters = [{"attr": "score", "of": "members", "range": (0, 40)}]
        view = {"open": ["r0", "r1"]}
        svg = graph.plot(reduce=reduce, seed=1, view=view, filters=filters).svg
        fill = {
            t.get("label", t.get("name")): re.search('fill="([^"]*)"', c)[1]
            for t, c in _figure_nodes(svg)
        }
        assert sorted(fill) == ["0", "1", "2", "3", "r0", "r1"]
        assert fill["r1"] == fill["2"] == fill["3"] != fill["0"] == fill["1"]
        # Without filters, r1 opens
        plain = graph.plot(reduce=reduce, seed=1, view=view).svg
        assert len(_figure_nodes(plain)) == 10

    def test_lean_figures_have_the_levels_edge_tooltips(self, monkeypatch):
        graph = _regions()
        reduce = {"to": "communities", "open": True, "by": ["region", "group"]}
        view = {"open": ["r0", ("r1", 5)]}
        full = graph.plot(reduce=reduce, seed=1, view=view)
        monkeypatch.setattr(svg_renderer, "LEAN_MIN", 10)
        lean = graph.plot(reduce=reduce, seed=1, view=view)
        assert "data-edge=" not in lean.svg and "data-edge=" in full.svg
        # Each edge drawn has its row of the table, the edges gone none drawn
        found = re.search(r'class="ec-edge-tips">(.*?)</script>', lean._repr_html_(), re.S)
        table = json.loads(found.group(1))
        drawn = sorted({int(i) for i in re.findall(r' data-e="(\d+)"', lean.svg)})
        rows = _rows(table, max(drawn) + 1)
        tips = _edge_tips(full.svg)
        assert len(drawn) == len(tips)
        assert sorted(map(str, (rows[i] for i in drawn))) == sorted(map(str, tips))
        # Not lean with the top level alone, which has fewer
        assert "data-edge=" in graph.plot(reduce=reduce, seed=1).svg

    def test_a_large_page_warns_and_hosts_its_levels(self, monkeypatch):
        monkeypatch.setattr(svg_renderer, "NOTEBOOK_BYTES_MAX", 1000)
        reduce = {"to": "communities", "open": True}
        with pytest.warns(UserWarning, match="The plot is 0 MB, past the 0 MB"):
            plot = ec.les_miserables().plot(reduce=reduce, backend="viewer", seed=1)
        assert plot._levels.hosted


def _past(monkeypatch, graph, room, reduce=None, **arguments):
    """The viewer's plot of `graph`'s summary of communities that opens (with the options of
    `reduce`), and the same plot with `room` bytes left in its page for the levels."""
    reduce = {"to": "communities", "open": True, **(reduce or {})}
    plot = graph.plot(reduce=reduce, backend="viewer", **arguments)
    page = svg_renderer.NOTEBOOK_BYTES_MAX - plot._levels._budget
    monkeypatch.setattr(svg_renderer, "NOTEBOOK_BYTES_MAX", page + room)
    return plot, graph.plot(reduce=reduce, backend="viewer", **arguments)


def _host_spec(html):
    found = re.search(
        r'<script type="application/json" class="ec-level-host">([^<]*)</script>', html
    )
    return found and json.loads(found.group(1))


def _deep(monkeypatch):
    # Les Miserables' communities split down to the characters, and a summary with members' values
    monkeypatch.setattr(reduction, "LEVEL_MAX", 5)
    return [
        (ec.les_miserables(), {}, {}),
        (_regions(), {"by": ["region", "group"]}, {}),
        (ec.les_miserables(), {}, {"dim": 3}),
    ]


class TestHosted:
    @pytest.mark.parametrize("which", [0, 1, 2])
    def test_the_host_builds_each_chunk_as_the_page_has_it(self, monkeypatch, which):
        graph, reduce, arguments = _deep(monkeypatch)[which]
        plot, past = _past(monkeypatch, graph, 0, reduce, seed=1, **arguments)
        assert not plot._levels.hosted and past._levels.hosted
        chunks, tips, members = _in_page(plot._html)
        host = past._levels._host
        header, _, _ = _opened(graph, reduce, seed=1, **arguments)
        drawn = [b for b, d in enumerate(header["levels"]["drawn"]) if d]
        assert sorted(chunks) == sorted(tips) == drawn and len(drawn) > 6
        # Byte for byte, in any order: the deepest first, each one's ancestors not yet laid out
        order = sorted(drawn, reverse=True)
        random.Random(which).shuffle(order[2:])
        for b in order:
            chunk, tip = host.chunk(b)
            assert chunks[b] == chunk + bytes(-len(chunk) % 12)
            assert json.loads(tip) == tips[b]
        # As all of them are built at once
        again = _past(monkeypatch, graph, 0, reduce, seed=1, **arguments)[1]._levels._host
        assert [c and c[0] for c in again.chunks()] == [
            host.chunk(b)[0] if b in chunks else None for b in range(header["levels"]["blocks"])
        ]
        # And as their pieces are laid out ahead, a few at a time, a child before its parent
        ahead = _past(monkeypatch, graph, 0, reduce, seed=1, **arguments)[1]._levels._host
        for i in range(0, len(order), 3):
            ahead.lay(order[i : i + 3])
        assert all(ahead.chunk(b)[0] == host.chunk(b)[0] for b in drawn)
        # And the members' table
        if members is None:
            assert host.members() is None
        else:
            assert members == host.members() + bytes(-len(host.members()) % 12)
        # A block not drawn has none
        if len(drawn) < header["levels"]["blocks"]:
            missing = next(b for b in range(header["levels"]["blocks"]) if b not in chunks)
            with pytest.raises(ValueError, match=f"block {missing} isn't drawn"):
                host.chunk(missing)
            with pytest.raises(ValueError, match=f"block {missing} isn't drawn"):
                host.lay([drawn[0], missing])

    @pytest.mark.parametrize("dim", [2, 3])
    def test_the_host_knows_its_blocks_discs(self, monkeypatch, dim):
        monkeypatch.setattr(reduction, "LEVEL_MAX", 12)
        graph = ec.les_miserables()
        reduce = {"to": "communities", "open": True}
        plot = graph.plot(reduce=reduce, backend="viewer", seed=1, dim=dim)
        host = plot._levels._host
        header, columns, chunks = _opened(graph, seed=1, dim=dim)
        index = header["levels"]
        # The top blocks drawn, each with its disc's radius in the scene
        tops = [(b, columns["r"][i]) for i, b in enumerate(index["top"]) if b is not None]
        got, want = sorted(host.tops()), sorted(tops)
        assert [b for b, _ in got] == [b for b, _ in want]
        assert [r for _, r in got] == pytest.approx([r for _, r in want])
        # Each block's children blocks, with their discs' radii, as its chunk has them in its
        # disc's
        radius = dict(host.tops())
        for b, chunk in enumerate(chunks):
            if chunk:
                (head, part), kids = chunk, host.children(b)
                assert [c for c, _ in kids] == list(part["block"])
                inside = [r * radius[b] for r in part["r"][: head["blocks"]]]
                assert [r for _, r in kids] == pytest.approx(inside, rel=1e-6)
                radius.update(kids)
        assert len(radius) > len(tops)
        # At most what the chunks take, before any is built
        assert 0 < host.least() <= sum(len(c[0]) for c in host.chunks() if c)

    def test_past_the_budget_the_page_has_the_largest_blocks_that_fit(self, monkeypatch):
        graph = ec.les_miserables()
        monkeypatch.setattr(reduction, "LEVEL_MAX", 12)
        plot, past = _past(monkeypatch, graph, 6000, seed=1)
        levels = past._levels
        assert levels.hosted and _host_spec(past._html) is None
        assert len(levels.markup()) <= levels._budget
        chunks, tips, members = _in_page(past.as_raw_html())
        full, _, _ = _in_page(plot._html)
        assert 0 < len(chunks) < len(full) and members is None
        assert sorted(tips) == sorted(chunks) and all(chunks[b] == full[b] for b in chunks)
        # Each one's parent before it, and none left out larger than one in
        header, _, _ = _opened(graph, seed=1)
        parent = header["levels"]["parent"]
        assert all(parent[b] is None or parent[b] in chunks for b in chunks)
        host = levels._host
        radius = dict(host.tops())
        for b in chunks:
            radius.update(host.children(b))
        out = [r for b, r in radius.items() if b not in chunks]
        assert out and max(out) <= min(radius[b] for b in chunks)
        # With no room, none; the members' table first, where it fits
        assert _in_page(_past(monkeypatch, graph, 0, seed=1)[1]._html)[0] == {}
        monkeypatch.undo()
        reduce = {"by": ["region", "group"]}
        plot, past = _past(monkeypatch, _regions(), 12000, reduce, seed=1)
        chunks, _, members = _in_page(past._html)
        assert past._levels.hosted and members == _in_page(plot._html)[2] is not None
        assert len(chunks) < len(_in_page(plot._html)[0])

    def test_the_widget_asks_the_kernel(self, monkeypatch):
        graph = _regions()
        _, past = _past(monkeypatch, graph, 0, {"by": ["region", "group"]}, seed=1)
        host = past._levels._host
        widget = past.widget
        # Its page has none of the levels, but where they come from; and so does the HTML of the
        # widget in the kernel
        assert (
            _host_spec(widget.html) == {"from": "kernel"} and 'class="ec-chunks"' not in widget.html
        )
        monkeypatch.setattr(svg_renderer, "_widget_host", lambda: True)
        assert _host_spec(past._repr_html_()) == {"from": "kernel"}
        monkeypatch.setattr(svg_renderer, "_widget_host", lambda: False)
        assert _host_spec(past._repr_html_()) is None and 'class="ec-chunks"' in past._repr_html_()
        # Its view's messages answered with the chunk and its tooltips gzipped, or the members'
        # table, in their buffers
        sent = []
        monkeypatch.setattr(
            widget, "send", lambda content, buffers=None: sent.append((content, buffers))
        )
        b = host.tops()[0][0]
        for content in [{"type": "levels", "block": b}, {"type": "levels", "members": True},
                        {"type": "levels", "block": 10**6}, {"type": "levels", "block": "x"},
                        {"type": "other"}, ["levels"]]:  # fmt: skip
            widget._handle_custom_msg(content, [])
        past._levels.wait()
        (got, chunk), (got_m, table), (bad, none), (worse, _) = sent
        chunk_b, tips_b = host.chunk(b)
        assert got == {"type": "levels", "block": b} and chunk[0] == chunk_b
        assert json.loads(gzip.decompress(chunk[1])) == json.loads(tips_b)
        assert got_m == {"type": "levels", "members": True} and table == [host.members()]
        assert bad["error"] == "block 1000000 isn't drawn, of the 10 blocks" and none is None
        assert worse["block"] == "x" and "error" in worse
        # As the view says that the block opens, its children laid out ahead, unanswered, and
        # their chunks the same as built cold, as asked for while the others are laid out
        kids = [c for c, _ in host.children(b)]
        cold = _past(monkeypatch, graph, 0, {"by": ["region", "group"]}, seed=1)[1]._levels
        cold = [cold.chunk(c) for c in kids]
        monkeypatch.setattr(svg_renderer, "_widget_host", lambda: True)
        _, again = _past(monkeypatch, graph, 0, {"by": ["region", "group"]}, seed=1)
        monkeypatch.setattr(
            again.widget, "send", lambda content, buffers=None: sent.append((content, buffers))
        )
        before = len(sent)
        for content in [{"type": "levels", "opened": b}, {"type": "levels", "opened": 10**6},
                        {"type": "levels", "opened": "x"}]:  # fmt: skip
            again.widget._handle_custom_msg(content, [])
        again.widget._handle_custom_msg({"type": "levels", "block": kids[-1]}, [])
        again._levels.wait()
        assert len(sent) == before + 1
        assert len(kids) > 1 and sent[-1][1] == list(cold[-1])
        assert [again._levels.chunk(c) for c in kids] == cold
        # Within the budget, the widget's page has them all, and asks for none
        monkeypatch.undo()
        plot = graph.plot(reduce={"to": "communities", "open": True}, backend="viewer", seed=1)
        assert _host_spec(plot.widget.html) is None and 'class="ec-chunks"' in plot.widget.html
        assert not plot.widget._msg_callbacks.callbacks

    def test_save_writes_the_levels_beside_the_page(self, monkeypatch, tmp_path):
        graph = _regions()
        reduce = {"by": ["region", "group"]}
        _, past = _past(monkeypatch, graph, 0, reduce, seed=1, color_by="group")
        host = past._levels._host
        folder = tmp_path / "my plot_files"
        folder.mkdir()
        for name in ("level-9999.js", "members.js", "keep.txt", "level-x.js"):
            (folder / name).write_text("old")
        past.save(tmp_path / "my plot.html")
        page = (tmp_path / "my plot.html").read_text()
        spec = _host_spec(page)
        assert spec["from"] == "files" and spec["path"] == "my%20plot_files/"
        assert re.fullmatch("[0-9a-f]{12}", spec["v"]) and 'class="ec-chunks"' not in page
        # A script for each block drawn and the members' table; those of levels before gone, and
        # nothing else
        drawn = [b for b, c in enumerate(host.chunks()) if c]
        names = {f"level-{b}.js" for b in drawn} | {"members.js", "keep.txt", "level-x.js"}
        assert {f.name for f in folder.iterdir()} == names
        assert (folder / "keep.txt").read_text() == "old"

        def parts(name):
            text = (folder / name).read_text()
            found = re.fullmatch(r"document\.currentScript\.ecLevel\(([^)]*)\);\n", text)
            return [base64.b64decode(json.loads(p)) for p in found.group(1).split(",")]

        for b in drawn:
            chunk, tips = parts(f"level-{b}.js")
            assert chunk == host.chunk(b)[0]
            assert json.loads(gzip.decompress(tips)) == json.loads(host.chunk(b)[1])
        assert parts("members.js") == [host.members()]
        # Another plot saved there has its own version, and the same plot the same
        other = graph.plot(reduce={"to": "communities", "open": True, **reduce}, backend="viewer",
                           seed=2, color_by="group")  # fmt: skip
        assert other._levels.hosted
        other.save(tmp_path / "my plot.html")
        assert _host_spec((tmp_path / "my plot.html").read_text())["v"] != spec["v"]
        past.save(tmp_path / "my plot.html")
        assert _host_spec((tmp_path / "my plot.html").read_text()) == spec
        # Within the budget, the page has them all, with no folder
        monkeypatch.undo()
        plot = graph.plot(reduce={"to": "communities", "open": True, **reduce}, backend="viewer")
        plot.save(tmp_path / "in.html")
        assert 'class="ec-chunks"' in (tmp_path / "in.html").read_text()
        assert not (tmp_path / "in_files").exists()

    def test_show_writes_the_levels_beside_its_page(self, monkeypatch):
        _, past = _past(monkeypatch, ec.les_miserables(), 0, seed=1)
        urls = []
        monkeypatch.setattr(svg_renderer.webbrowser, "open", lambda url: urls.append(url) or True)
        past.show()
        (url,) = urls
        page = Path(urllib.request.url2pathname(urllib.parse.urlparse(url).path))
        text = page.read_text(encoding="utf-8")
        assert page.name == "plot.html" and _host_spec(text)["path"] == "plot_files/"
        assert (page.parent / "plot_files" / "level-0.js").exists()


class TestNote:
    def test_communities(self):
        graph = ec.les_miserables()
        texts = _texts(graph.plot(reduce="communities", seed=1).svg)
        assert _note(texts, "Communities") == [
            "Communities",
            "6 shown",
            "from 77 nodes, 254 edges",
        ]
        graph = _planted(groups=8, size=60)
        svg = graph.plot(reduce={"to": "communities", "by": "group", "max": 3}, seed=1).svg
        assert _note(_texts(svg), "Groups by group") == [
            "Groups by group",
            "3 of 8 shown",
            "from 165 of 340 nodes",
        ]

    def test_core(self):
        graph = ec.les_miserables()
        summary, note = reduced(graph, {"to": "core", "k": 6})
        texts = _texts(graph.plot(reduce={"to": "core", "k": 6}, seed=1).svg)
        assert _note(texts, "The 6-core") == [
            "The 6-core",
            f"{summary.count_nodes()} of 77 nodes",
            f"{summary.count_edges()} of 254 edges",
        ]
        # The whole graph, as the core of a small one
        texts = _texts(graph.plot(reduce="core", seed=1).svg)
        assert _note(texts, "The 0-core") == ["The 0-core", "all 77 nodes", "all 254 edges"]

    def test_ego(self):
        graph = ec.les_miserables()
        texts = _texts(graph.plot(reduce={"to": "ego", "nodes": "Javert"}, seed=1).svg)
        assert _note(texts, "Around Javert") == [
            "Around Javert",
            "within 1 edge",
            "18 of 77 nodes",
            "61 of 254 edges",
        ]
        reduce = {"to": "ego", "nodes": ["Javert", "Fantine"], "radius": 2}
        summary, _ = reduced(graph, reduce)
        texts = _texts(graph.plot(reduce=reduce, seed=1).svg)
        assert _note(texts, "Around 2 nodes")[:3] == [
            "Around 2 nodes",
            "within 2 edges",
            f"{summary.count_nodes()} of 77 nodes",
        ]

    def test_sample(self):
        graph = _planted(groups=8, size=60)
        summary, note = reduced(graph, {"to": "sample", "max": 100})
        texts = _texts(graph.plot(reduce={"to": "sample", "max": 100}, seed=1).svg)
        assert _note(texts, "Sample") == [
            "Sample",
            "100 of 340 nodes",
            f"{summary.count_edges()} of 1,500 edges",
            f"from {note['blocks']} communities",
        ]
        # With nodes that have no value of the attribute
        graph.set_node_attrs("half", {k: k % 4 for k in range(2, 341, 2)})
        texts = _texts(graph.plot(reduce={"to": "sample", "by": "half", "max": 100}, seed=1).svg)
        assert _note(texts, "Sample")[3:] == ["from 2 groups by half", "170 with no half"]

    def test_counts(self):
        assert [_count(n) for n in (0, 9_999, 10_000, 21_946, 743_828, 999_999)] == [
            "0",
            "9,999",
            "10k",
            "21.9k",
            "744k",
            "1M",
        ]
        assert _count(1_250_000) == "1.25M" and _count(2_345_678_901) == "2.35B"
        assert _of(342, 1_000_000) == "342 of 1M"
        assert _of(77, 77) == "all 77"
        # In full where the short forms look alike
        assert _of(999_999, 1_000_000) == "999,999 of 1,000,000"

    def test_long_lines_are_cut(self):
        graph = _planted(groups=4, size=30)
        by = "a_rather_long_attribute_name"
        graph.set_node_attrs(by, graph.get_node_attrs("group"))
        texts = _texts(graph.plot(reduce={"to": "sample", "by": by}, seed=1).svg)
        line = _note(texts, "Sample")[3]
        assert len(line) == 30 and line.endswith("…")

    @pytest.mark.parametrize("backend", ["svg", "png", "auto", "viewer"])
    def test_in_every_backend(self, backend):
        player = ec.les_miserables().plot(
            reduce={"to": "ego", "nodes": "Javert"}, seed=1, backend=backend
        )
        markup = player._repr_html_()
        for text in ("Around Javert", "within 1 edge", "18 of 77 nodes", "61 of 254 edges"):
            assert f">{text}</text>" in markup

    def test_in_the_image(self, tmp_path):
        graph = ec.les_miserables()
        for legend in (True, False):
            graph.plot(reduce="core", seed=1, backend="png", legend=legend).save(
                tmp_path / f"{legend}.png"
            )
        assert (tmp_path / "True.png").read_bytes() != (tmp_path / "False.png").read_bytes()

    def test_in_the_explore_file(self, tmp_path):
        ec.les_miserables().plot(reduce="core", seed=1, explore=tmp_path / "explore.html")
        assert ">all 77 nodes</text>" in (tmp_path / "explore.html").read_text()

    def test_not_without_a_legend(self):
        graph = ec.les_miserables()
        assert "The 0-core" in graph.plot(reduce="core", seed=1).svg
        assert "The 0-core" not in graph.plot(reduce="core", seed=1, legend=False).svg

    def test_after_the_swatches(self):
        # The note comes last, so that the swatches keep their places, which the viewer counts
        graph = _planted(groups=8, size=60)
        player = graph.plot(reduce={"to": "sample", "by": "group"}, seed=1, backend="viewer")
        markup = player._repr_html_()
        keys = re.findall(r'class="ec-key" data-key="(\d+)" data-block="(\d+)"', markup)
        assert keys == [(str(k), "0") for k in range(8)]
        legend = markup[markup.index('class="ec-legend"') :]
        texts = _texts(legend)
        assert texts[0] == "group" and _note(texts, "Sample") == texts[-4:]
        assert texts[-1] == "from 8 groups by group"


def _frame(legend_w=0.0, legend_h=0.0):
    # Nodes a, b and c of a frame of 200 by 100, at the ends and under the middle as in
    # test_raster.py, in FILL, with no edges
    scene = Scene(
        200,
        100,
        viewbox=(0.0, 0.0, 200.0, 100.0),
        colors=PAIRS,
        legend_w=legend_w,
        legend_h=legend_h,
    )
    scene.set_nodes(
        ["1", "2", "3"], [20.0, 180.0, 100.0], [50.0, 50.0, 85.0], [10.0] * 3, [1] * 3, [1] * 3,
        [0.0] * 3, [1.0] * 3, [0, 1, 2], ["{}"] * 3,
    )  # fmt: skip
    return scene


def _behind():
    # a, b and c, which the frame places, a-b drawn along its middle, d and e out from b, and
    # f-g, which no path joins to them
    graph = ec.Graph().add_nodes(["a", "b", "c", "d", "e", "f", "g"])
    return graph.add_edges([("a", "b"), ("b", "d"), ("d", "e"), ("f", "g")])


def _alpha(backdrop, x, y):
    return _pixel(_decode(backdrop.png()), x, y)[3]


def _without_backdrop(svg):
    return re.sub(r'<g class="ec-backdrop">.*?</g>\n', "", svg, count=1, flags=re.S)


class TestBackdrop:
    def test_the_summary_places_the_graph(self):
        drawn = draw_backdrop(_behind()._graph, _frame(), [1, 2, 3])
        assert drawn.size == (400, 200)
        # a-b along the middle, c's dot under the middle, nothing between them
        assert _alpha(drawn, 200, 100) > 0 and _alpha(drawn, 200, 170) > 0
        assert _alpha(drawn, 200, 20) == 0 and _alpha(drawn, 200, 135) == 0
        # f and g are left out, with their edge
        assert (drawn.placed, drawn.edges) == (5, 3)

    def test_the_legend_is_left_clear(self):
        drawn = draw_backdrop(_behind()._graph, _frame(legend_w=50.0, legend_h=20.0), [1, 2, 3])
        image = _decode(drawn.png())
        assert _pixel(image, 290, 100)[3] > 0
        assert all(_pixel(image, x, y)[3] == 0 for y in range(200) for x in range(300, 400))
        # c's dot is in the band
        assert all(_pixel(image, x, y)[3] == 0 for y in range(160, 200) for x in range(400))

    def test_it_goes_under_the_edges_and_nodes(self):
        scene = _frame()
        drawn = draw_backdrop(_behind()._graph, scene, [1, 2, 3])
        image = _decode(scene.png(LIGHTS, "#ffffff", 2.0, under=(drawn, "#ff0000")))
        r, g, b = _pixel(image, 200, 100)[:3]
        assert r == 255 and g == b < 255
        assert _pixel(image, 200, 20)[:3] == (255, 255, 255)
        assert _pixel(image, 40, 100)[:3] == _rgb(FILL)
        with pytest.raises(ValueError, match="another size or scale"):
            scene.png(LIGHTS, "#ffffff", 3.0, under=(drawn, "#ff0000"))

    def test_the_same_every_time(self):
        graph, scene = _behind(), _frame()
        png = draw_backdrop(graph._graph, scene, [1, 2, 3]).png()
        assert png == draw_backdrop(graph._graph, scene, [1, 2, 3]).png()
        # d and e stray from b by the seed's steps
        assert png != draw_backdrop(graph._graph, scene, [1, 2, 3], seed=7).png()

    def test_communities_spread_around_their_nodes(self):
        graph = _planted(groups=3, size=40)
        reduce = {"to": "communities", "by": "group", "backdrop": True}
        svg = graph.plot(reduce=reduce, seed=1, show_labels=False).svg
        group = re.search(r'<g class="ec-backdrop">.*?</g>', svg, flags=re.S).group(0)
        box = re.search(r'<image x="([^"]+)" y="([^"]+)" width="([^"]+)" height="([^"]+)"', group)
        x0, y0, w, h = map(float, box.groups())
        href = re.search(r'href="data:image/png;base64,([^"]+)"', group).group(1)
        image = _decode(base64.b64decode(href))
        width, height = image[0], image[1]
        centers = re.findall(r'<circle[^>]* cx="([-\d.]+)" cy="([-\d.]+)"', svg)
        assert len(centers) == 3
        for cx, cy in centers:
            px = int((float(cx) - x0) / w * width)
            py = int((float(cy) - y0) / h * height)
            assert _pixel(image, px, py)[3] > 0

    def test_in_every_figure_backend(self, tmp_path):
        graph = ec.les_miserables()
        reduce = {"to": "ego", "nodes": "Javert"}
        backdrop = {**reduce, "backdrop": True}
        for backend in ("svg", "png", "auto"):
            # In a theme of its own, whose colors the SVG has in place, rather than as variables
            args = {"seed": 1, "backend": backend, "theme": "light"}
            plain = graph.plot(reduce=reduce, **args)
            drawn = graph.plot(reduce=backdrop, **args)
            svg = drawn.svg
            assert 'class="ec-backdrop"' in svg and 'class="ec-backdrop"' in drawn._repr_html_()
            # Under the rest, which it leaves as it was
            if backend == "svg":
                assert svg.index('class="ec-backdrop"') < svg.index("<circle")
            assert _without_backdrop(svg) == plain.svg
            plain.save(tmp_path / "plain.png")
            drawn.save(tmp_path / "drawn.png")
            assert (tmp_path / "plain.png").read_bytes() != (tmp_path / "drawn.png").read_bytes()
        # Asked not to, as without it
        off = graph.plot(reduce={**reduce, "backdrop": False}, seed=1).svg
        assert off == graph.plot(reduce=reduce, seed=1).svg and "ec-backdrop" not in off

    def test_in_the_themes_color(self):
        reduce = {"to": "core", "backdrop": True}
        for theme, color in zip(("light", "dark"), BACKDROP_COLORS):
            svg = ec.karate_club().plot(reduce=reduce, seed=1, theme=theme).svg
            assert f'fill="{color}" mask="url(#ec-backdrop-' in svg

    def test_not_in_the_viewer(self, tmp_path):
        graph = ec.karate_club()
        with pytest.raises(ValueError, match="the viewer doesn't draw it"):
            graph.plot(reduce={"to": "core", "backdrop": True}, backend="viewer")
        # Nor in an Explore button's
        file = tmp_path / "explore.html"
        player = graph.plot(reduce={"to": "core", "backdrop": True}, explore=file)
        assert "ec-backdrop" in player.svg and "ec-backdrop" not in file.read_text()

    def test_its_arguments_are_checked(self):
        graph, scene = _behind(), _frame()
        with pytest.raises(ValueError, match="one for each of the scene's 3 nodes, not 2"):
            draw_backdrop(graph._graph, scene, [1, 2])
        with pytest.raises(ValueError, match="the graph has no node 99"):
            draw_backdrop(graph._graph, scene, [1, 2, 99])
        blocks = block_summary(graph._graph)[5]
        with pytest.raises(ValueError, match="no block 99"):
            draw_backdrop(graph._graph, scene, [0, 1, 99], blocks)
