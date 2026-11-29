"""Tests for `plot(reduce=...)`: the summary graphs it draws (`edgecase.reduction`)."""

import math
import re
from collections import Counter

import edgecase as ec
import pytest
from edgecase._core import block_summary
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
