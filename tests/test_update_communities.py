"""Tests for Graph.update_communities() and summarize_communities(reports=): clustering again only
what a change touched, and keeping the reports that still hold."""

import itertools
import random

import edgecase as ec
import pandas as pd
import polars as pl
import pytest
from edgecase import _core as rust
from edgecase.steps import KIND_METRIC

COLUMNS = ["community", "level", "parent", "children", "node_ids", "edge_ids", "size"]
PAST = ["Scrooge", "Marley", "Fezziwig", "Belle", "Dick Wilkins"]


def carol():
    """The 11 people of the docstrings: Scrooge's past (community 0), and the Cratchits and Fred's
    household (2 and 3), which level 1 splits community 1 into."""
    graph = ec.Graph().add_nodes(
        [
            (name, {"description": f"About {name}"})
            for name in [*PAST, "Bob", "Mrs. Cratchit", "Tiny Tim", "Fred", "Fred's wife", "Topper"]
        ]
    )
    graph.add_edges(list(itertools.combinations(PAST, 2)))
    graph.add_edges(
        [
            ("Bob", "Mrs. Cratchit"),
            ("Bob", "Tiny Tim"),
            ("Mrs. Cratchit", "Tiny Tim"),
            ("Fred", "Fred's wife"),
            ("Fred", "Topper"),
            ("Fred's wife", "Topper"),
            ("Bob", "Fred"),
            ("Mrs. Cratchit", "Fred's wife"),
            ("Fred", "Scrooge"),
        ]
    )
    return graph


def clustered():
    graph = carol()
    table = graph.cmty_leiden_hierarchical(max_cluster_size=5, seed=1)
    return graph, table


def members(graph, table):
    """Each community's members, as sorted labels, by number."""
    return {
        c: sorted(graph.get_label_from_id(n) for n in ids)
        for c, ids in table.select("community", "node_ids").iter_rows()
    }


def add_peter(graph):
    graph.upsert_nodes([("Peter", {"description": "Bob's eldest son"})])
    graph.upsert_edges([("Bob", "Peter"), ("Mrs. Cratchit", "Peter")])


def level0(graph):
    groups = {}
    for node_id, path in graph._community_paths().items():
        groups.setdefault(path[0], []).append(node_id)
    return list(groups.values())


def check(graph, table, max_size):
    """The table is the one the nodes' communities give, and a hierarchy like those of
    cmty_leiden_hierarchical()."""
    assert table.columns == COLUMNS
    assert table.equals(graph._communities_table())
    edges = list(graph._graph.edges())
    rows = {r["community"]: r for r in table.iter_rows(named=True)}
    top = [r for r in rows.values() if r["level"] == 0]
    assert sorted(n for r in top for n in r["node_ids"]) == sorted(graph.get_node_ids(limit=None))
    for r in rows.values():
        nodes = set(r["node_ids"])
        assert r["size"] == len(nodes)
        assert r["edge_ids"] == sorted(e for e, s, t in edges if s in nodes and t in nodes)
        if r["children"]:
            assert r["size"] >= max_size
            kids = [n for c in r["children"] for n in rows[c]["node_ids"]]
            assert sorted(kids) == r["node_ids"]
    for node in graph.get_node_ids(limit=None):
        path = graph.get_node(node).attributes["communities"]
        assert graph.get_node(node).attributes["community"] == path[-1]
        assert [rows[c]["level"] for c in path] == list(range(len(path)))


class TestUpdate:
    def test_the_starting_point(self):
        graph, table = clustered()
        assert members(graph, table) == {
            0: sorted(PAST),
            1: sorted(["Bob", "Mrs. Cratchit", "Tiny Tim", "Fred", "Fred's wife", "Topper"]),
            2: ["Bob", "Mrs. Cratchit", "Tiny Tim"],
            3: ["Fred", "Fred's wife", "Topper"],
        }

    def test_no_change_changes_nothing(self):
        graph, table = clustered()
        updated = graph.update_communities(table, max_cluster_size=5, seed=1)
        assert updated.equals(table)
        assert graph.steps[-1].narration == (
            "update_communities() clustered 0 nodes again: 0 communities are new, 0 are gone "
            "and 4 are as before."
        )

    def test_a_new_node_joins(self):
        graph, table = clustered()
        add_peter(graph)
        updated = graph.update_communities(table, max_cluster_size=5, seed=1)
        check(graph, updated, 5)
        assert members(graph, updated) == {
            0: sorted(PAST),
            3: ["Fred", "Fred's wife", "Topper"],
            4: ["Bob", "Mrs. Cratchit", "Peter", "Tiny Tim"],
        }
        assert updated.filter(pl.col("community") == 3)["level"].item() == 0
        assert graph.get_node("Peter").attributes["communities"] == [4]

    def test_untouched_nodes_keep_their_attributes(self):
        graph, table = clustered()
        add_peter(graph)
        graph.set_node_attrs("communities", {"Scrooge": [0]})  # as it was, to spot a rewrite
        graph.update_communities(table, max_cluster_size=5, seed=1)
        assert graph.get_node("Scrooge").attributes["communities"] == [0]

    def test_a_deleted_node(self):
        graph, table = clustered()
        graph.delete_node(graph.get_id_from_label("Topper"))
        updated = graph.update_communities(table, max_cluster_size=5, seed=1)
        check(graph, updated, 5)
        assert 0 in updated["community"].to_list()
        assert not {1, 3} & set(updated["community"].to_list())

    def test_merged_nodes(self):
        graph, table = clustered()
        graph.merge_nodes(["Fred", "Topper"])
        updated = graph.update_communities(table, max_cluster_size=5, seed=1)
        check(graph, updated, 5)
        assert 0 in updated["community"].to_list()
        assert 3 not in updated["community"].to_list()

    def test_an_edge_inside_a_community(self):
        graph, table = clustered()
        graph.add_edges([("Tiny Tim", "Fred's wife")])
        updated = graph.update_communities(table, max_cluster_size=5, seed=1)
        check(graph, updated, 5)
        assert members(graph, updated)[0] == sorted(PAST)
        assert 1 not in updated["community"].to_list()

    def test_an_edge_deleted_inside_a_community(self):
        graph, table = clustered()
        edge = (
            graph.get_edge_df()
            .filter(
                (pl.col("source") == graph.get_id_from_label("Marley"))
                & (pl.col("target") == graph.get_id_from_label("Belle"))
            )["id"]
            .item()
        )
        graph.delete_edge_by_id(edge)
        updated = graph.update_communities(table, max_cluster_size=5, seed=1)
        assert 0 not in updated["community"].to_list()
        assert {1, 2, 3} <= set(updated["community"].to_list())

    def test_an_edge_between_communities_needs_nodes(self):
        graph, table = clustered()
        graph.add_edges([("Belle", "Topper")])
        assert graph.update_communities(table, max_cluster_size=5, seed=1).equals(table)
        updated = graph.update_communities(
            table, nodes=["Belle", "Topper"], max_cluster_size=5, seed=1
        )
        assert not {0, 1, 3} & set(updated["community"].to_list())

    def test_nodes_gives_new_numbers_to_the_same_members(self):
        graph, table = clustered()
        updated = graph.update_communities(table, nodes="Fezziwig", max_cluster_size=5, seed=1)
        assert members(graph, updated) == {
            **members(graph, table.filter(pl.col("community") > 0)),
            4: sorted(PAST),
        }
        assert graph.steps[-1].narration == (
            "update_communities() clustered 5 nodes again: 1 community is new, 1 is gone and "
            "3 are as before."
        )

    def test_nodes_in_a_child_reclusters_the_whole_root(self):
        graph, table = clustered()
        updated = graph.update_communities(table, nodes=["Topper"], max_cluster_size=5, seed=1)
        found = members(graph, updated)
        assert found[0] == sorted(PAST)
        assert 2 in found and found[2] == ["Bob", "Mrs. Cratchit", "Tiny Tim"]
        assert not {1, 3} & set(found)

    @pytest.mark.parametrize("nodes", [[3], (3,), {3}, range(3, 4), 3])
    def test_nodes_forms(self, nodes):
        graph, table = clustered()
        updated = graph.update_communities(table, nodes=nodes, max_cluster_size=5, seed=1)
        assert 0 not in updated["community"].to_list()

    def test_an_isolated_new_node(self):
        graph, table = clustered()
        graph.add_nodes(["Ghost of Christmas Yet to Come"])
        updated = graph.update_communities(table, max_cluster_size=5, seed=1)
        assert members(graph, updated) == {
            **members(graph, table),
            4: ["Ghost of Christmas Yet to Come"],
        }
        assert graph.steps[-1].narration.startswith("update_communities() clustered 1 node again")

    def test_new_nodes_among_themselves(self):
        graph, table = clustered()
        graph.add_edges(
            [("Ghost", "Spirit"), ("Spirit", "Phantom"), ("Phantom", "Ghost")],
            auto_create_nodes=True,
        )
        updated = graph.update_communities(table, max_cluster_size=5, seed=1)
        assert members(graph, updated) == {
            **members(graph, table),
            4: ["Ghost", "Phantom", "Spirit"],
        }

    def test_numbers_are_never_used_again(self):
        graph, table = clustered()
        used = set(table["community"].to_list())
        for k in range(4):
            graph.add_edges([(f"new{k}", "Bob"), (f"new{k}", "Fred")], auto_create_nodes=True)
            table = graph.update_communities(table, max_cluster_size=5, seed=k)
            check(graph, table, 5)
            fresh = set(table["community"].to_list()) - used
            assert fresh and min(fresh) > max(used)
            used |= fresh

    def test_a_kept_number_keeps_its_report_id(self):
        graph, table = clustered()
        add_peter(graph)
        updated = graph.update_communities(table, max_cluster_size=5, seed=1)
        kept = set(table["community"]) & set(updated["community"])
        rows = {r["community"]: r for r in updated.iter_rows(named=True)}
        old = {r["community"]: r for r in table.iter_rows(named=True)}
        for c in kept:
            assert rows[c]["node_ids"] == old[c]["node_ids"]
            assert rows[c]["edge_ids"] == old[c]["edge_ids"]

    def test_the_whole_graph_matches_cmty_leiden_hierarchical(self):
        # With every node new, the region is the whole graph, clustered as by the full method
        for name in ["karate_club", "les_miserables"]:
            graph = getattr(ec, name)()
            empty = pl.DataFrame(schema=dict.fromkeys(COLUMNS[:3], pl.Int64)).with_columns(
                pl.lit([], dtype=pl.List(pl.Int64)).alias("node_ids"),
                pl.lit([], dtype=pl.List(pl.Int64)).alias("edge_ids"),
            )
            updated = graph.update_communities(empty, seed=2)
            other = getattr(ec, name)()
            assert updated.equals(other.cmty_leiden_hierarchical(seed=2))

    def test_an_edgeless_graph(self):
        graph = ec.Graph().add_nodes(["a", "b", "c"])
        table = graph.cmty_leiden_hierarchical(seed=1)
        graph.add_nodes(["d"])
        updated = graph.update_communities(table, seed=1)
        assert updated.height == 4 and updated["size"].to_list() == [1, 1, 1, 1]
        assert set(table["community"]) < set(updated["community"])

    def test_an_empty_graph(self):
        graph = ec.Graph()
        table = graph.cmty_leiden_hierarchical()
        updated = graph.update_communities(table)
        assert updated.height == 0 and updated.columns == COLUMNS

    def test_a_graph_with_no_communities_yet(self):
        graph = carol()
        table = graph.cmty_leiden_hierarchical(max_cluster_size=5, seed=1)
        for node in graph.get_node_ids(limit=None):
            graph._graph.set_node_attr(node, "communities", None)
            graph._graph.set_node_attr(node, "community", None)
        updated = graph.update_communities(table, max_cluster_size=5, seed=1)
        check(graph, updated, 5)
        assert set(updated["community"]).isdisjoint(table["community"])

    def test_nodes_left_out_by_use_lcc_count_as_new(self):
        graph = carol().add_edges([("x", "y")], auto_create_nodes=True)
        table = graph.cmty_leiden_hierarchical(max_cluster_size=5, seed=1, use_lcc=True)
        assert graph.get_node("x").attributes["communities"] is None
        updated = graph.update_communities(table, max_cluster_size=5, seed=1)
        assert members(graph, updated) == {**members(graph, table), 4: ["x", "y"]}

    def test_a_pandas_table(self):
        graph, table = clustered()
        add_peter(graph)
        updated = graph.update_communities(table.to_pandas(), max_cluster_size=5, seed=1)
        assert sorted(updated["community"].to_list()) == [0, 3, 4]

    def test_weighted(self):
        graph = ec.Graph(weighted=True)
        graph.add_edges(
            [
                ("a", "b", 5.0),
                ("b", "c", 5.0),
                ("c", "a", 5.0),
                ("c", "d", 0.1),
                ("d", "e", 5.0),
                ("e", "f", 5.0),
                ("f", "d", 5.0),
            ],
            auto_create_nodes=True,
        )
        table = graph.cmty_leiden_hierarchical(seed=1)
        graph.add_edges([("g", "f", 5.0), ("g", "e", 5.0)], auto_create_nodes=True)
        updated = graph.update_communities(table, seed=1)
        found = members(graph, updated)
        assert ["a", "b", "c"] in found.values() and ["d", "e", "f", "g"] in found.values()

    def test_cpm(self):
        graph, _ = clustered()
        table = graph.cmty_leiden_hierarchical(
            max_cluster_size=5, seed=1, objective="cpm", resolution=0.5
        )
        add_peter(graph)
        updated = graph.update_communities(
            table, max_cluster_size=5, seed=1, objective="cpm", resolution=0.5
        )
        check(graph, updated, 5)
        assert "objective='cpm'" in graph.steps[-1].code

    def test_deeper_levels(self):
        graph = ec.les_miserables()
        table = graph.cmty_leiden_hierarchical(max_cluster_size=5, seed=3)
        assert table["level"].max() >= 2
        graph.add_edges([("Newcomer", "Valjean"), ("Newcomer", "Javert")], auto_create_nodes=True)
        updated = graph.update_communities(table, max_cluster_size=5, seed=3)
        check(graph, updated, 5)
        # Some communities, deeper ones among them, are as before
        kept = updated.filter(pl.col("community").is_in(table["community"].to_list()))
        assert kept.height > 0
        assert kept.height < updated.height


class TestQuality:
    @pytest.mark.parametrize("name", ["karate_club", "les_miserables", "dolphins", "football"])
    def test_modularity_near_a_full_run(self, name):
        for trial in range(3):
            rng = random.Random(trial)
            graph = getattr(ec, name)()
            table = graph.cmty_leiden_hierarchical(seed=1)
            ids = graph.get_node_ids(limit=None)
            for k in range(3):
                graph.add_nodes([f"new{k}"])
                new = graph.get_id_from_label(f"new{k}")
                graph.add_edges([(new, t) for t in rng.sample(ids, 3)])
            graph.add_edges([tuple(rng.sample(ids, 2)) for _ in range(3)])
            updated = graph.update_communities(table, seed=1)
            check(graph, updated, 10)
            q_update = graph.modularity(level0(graph))
            graph.cmty_leiden_hierarchical(seed=1)
            q_full = graph.modularity(level0(graph))
            assert q_update > q_full - 0.03

    @pytest.mark.parametrize("name", ["karate_club", "les_miserables", "football"])
    def test_one_update_after_another(self, name):
        # Each table is built from the last one's parts, so a slip would pile up
        rng = random.Random(3)
        graph = getattr(ec, name)()
        table = graph.cmty_leiden_hierarchical(max_cluster_size=5, seed=1)
        for k in range(12):
            ids = graph.get_node_ids(limit=None)
            change = k % 4
            if change == 0:
                graph.add_nodes([f"new{k}"])
                new = graph.get_id_from_label(f"new{k}")
                graph.add_edges([(new, t) for t in rng.sample(ids, 2)])
            elif change == 1:
                graph.add_edges([tuple(rng.sample(ids, 2))])
            elif change == 2:
                graph.delete_edge_by_id(rng.choice(sorted(graph._graph.edges()))[0])
            else:
                graph.delete_node(rng.choice(ids))
            nodes = rng.sample(graph.get_node_ids(limit=None), 2) if k % 3 == 0 else None
            table = graph.update_communities(table, nodes=nodes, max_cluster_size=5, seed=k)
            check(graph, table, 5)

    @pytest.mark.parametrize("name", ["karate_club", "les_miserables", "dolphins", "football"])
    def test_a_community_clustered_again_comes_back_whole(self, name):
        # The whole graph's null model: on its own, as a graph, a community of level 0 would
        # split, since it's denser in itself than in the whole graph
        table = getattr(ec, name)().cmty_leiden_hierarchical(max_cluster_size=1000, seed=1)
        split_alone = 0
        for c, ids in table.select("community", "node_ids").iter_rows():
            graph = getattr(ec, name)()
            graph.cmty_leiden_hierarchical(max_cluster_size=1000, seed=1)
            updated = graph.update_communities(table, nodes=ids[:1], max_cluster_size=1000, seed=1)
            assert ids in updated["node_ids"].to_list()
            assert c not in updated["community"].to_list()
            alone = induced(graph, ids).cmty_leiden_hierarchical(max_cluster_size=1000, seed=1)
            split_alone += alone.height > 1
        assert split_alone > 0


def induced(graph, ids):
    """The graph induced on `ids`, as a graph of its own."""
    keep = set(ids)
    out = ec.Graph().add_nodes([str(n) for n in sorted(keep)])
    label = {n: str(n) for n in keep}
    out.add_edges(
        [(label[s], label[t]) for _, s, t in graph._graph.edges() if s in keep and t in keep]
    )
    return out


class TestErrors:
    def test_previous_must_be_a_table(self):
        graph, table = clustered()
        with pytest.raises(TypeError, match="previous= must be the table"):
            graph.update_communities(table.to_dicts())

    @pytest.mark.parametrize("column", ["community", "level", "parent", "node_ids", "edge_ids"])
    def test_a_missing_column(self, column):
        graph, table = clustered()
        with pytest.raises(ValueError, match=f"it has no '{column}'"):
            graph.update_communities(table.drop(column))

    def test_ids_must_be_integers(self):
        graph, table = clustered()
        with pytest.raises(TypeError, match="must be integers"):
            graph.update_communities(table.with_columns(pl.col("community").cast(pl.String)))
        with pytest.raises(TypeError, match="node and edge IDs of community 0"):
            graph.update_communities(
                table.with_columns(pl.col("node_ids").list.eval(pl.element().cast(pl.Float64)))
            )
        # A missing ID in a list of integers
        with pytest.raises(TypeError, match="node and edge IDs of community 1"):
            graph.update_communities(
                table.with_columns(
                    pl.when(pl.col("community") == 1)
                    .then(pl.col("edge_ids").list.concat(pl.lit([None], dtype=pl.List(pl.Int64))))
                    .otherwise(pl.col("edge_ids"))
                    .alias("edge_ids")
                )
            )

    def test_a_community_twice(self):
        graph, table = clustered()
        with pytest.raises(ValueError, match="community 0 twice"):
            graph.update_communities(pl.concat([table, table.head(1)]))

    def test_a_parent_not_at_the_level_above(self):
        graph, table = clustered()
        with pytest.raises(ValueError, match="isn't a community at the level above"):
            graph.update_communities(table.with_columns(parent=pl.lit(None, pl.Int64)))
        with pytest.raises(ValueError, match="isn't a community at the level above"):
            graph.update_communities(table.with_columns(parent=pl.lit(0, pl.Int64)))

    def test_a_table_that_isnt_the_graphs(self):
        graph, table = clustered()
        with pytest.raises(ValueError, match="has no community 3"):
            graph.update_communities(table.filter(pl.col("community") != 3))
        other = ec.karate_club().cmty_leiden_hierarchical(seed=1)
        with pytest.raises(ValueError, match="previous="):
            graph.update_communities(other)

    def test_a_table_from_before_the_last_update(self):
        graph, table = clustered()
        add_peter(graph)
        graph.update_communities(table, max_cluster_size=5, seed=1)
        with pytest.raises(ValueError, match="must be the table of the graph's communities"):
            graph.update_communities(table, max_cluster_size=5, seed=1)

    def test_bad_nodes(self):
        graph, table = clustered()
        with pytest.raises(TypeError, match="nodes= must be a node or a list"):
            graph.update_communities(table, nodes={"Bob": 1})
        with pytest.raises(ValueError):
            graph.update_communities(table, nodes=["Nobody"])
        with pytest.raises(TypeError):
            graph.update_communities(table, nodes=[True])

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"max_cluster_size": 0}, "max_cluster_size must be a positive integer"),
            ({"max_cluster_size": True}, "max_cluster_size must be a positive integer"),
            ({"objective": "potts"}, "objective"),
            ({"theta": 0}, "theta"),
        ],
    )
    def test_bad_parameters(self, kwargs, match):
        graph, table = clustered()
        graph.add_nodes(["new"])
        with pytest.raises(ValueError, match=match):
            graph.update_communities(table, **kwargs)

    def test_nothing_changes_on_an_error(self):
        graph, table = clustered()
        add_peter(graph)
        before = graph.get_node_df()
        with pytest.raises(ValueError):
            graph.update_communities(table, theta=-1)
        assert graph.get_node_df().equals(before)

    def test_the_rust_function(self):
        graph, _ = clustered()
        with pytest.raises(ValueError, match="no node has the ID 99"):
            rust.leiden_hierarchical_part(graph._graph, [1, 99])
        assert rust.leiden_hierarchical_part(graph._graph, []) == []
        rows = rust.leiden_hierarchical_part(graph._graph, [1, 1, 2], seed=1)
        assert sorted(row[0] for row in rows if row[1] == 0) == [1, 2]


class TestSteps:
    def test_the_step(self):
        graph, table = clustered()
        add_peter(graph)
        updated = graph.update_communities(table, nodes=["Fred"], max_cluster_size=5, seed=1)
        step = graph.steps[-1]
        assert step.kind == KIND_METRIC
        assert step.code == (
            "G.update_communities(previous, nodes=['Fred'], max_cluster_size=5, seed=1)"
        )
        assert step.result.equals(updated)
        assert step.delta.attrs_changed == {"communities": 7, "community": 7}
        assert step.delta.node_groups["Peter"] == graph.get_node("Peter").attributes["community"]

    def test_the_defaults_are_left_out(self):
        graph, table = clustered()
        graph.update_communities(table)
        assert graph.steps[-1].code == "G.update_communities(previous)"

    def test_info_lists_the_attributes(self):
        graph, table = clustered()
        graph.update_communities(table, max_cluster_size=5)
        assert ("update_communities", {"max_cluster_size": 5}, "communities") in (
            graph._computations
        )


class TestRoundTrip:
    def test_through_save_kg(self, tmp_path):
        graph, table = clustered()
        ec.save_kg(graph, tmp_path / "kg")
        loaded, tables = ec.load_kg(tmp_path / "kg")
        add_peter(loaded)
        updated = loaded.update_communities(tables["communities"], max_cluster_size=5, seed=1)
        assert sorted(updated["community"].to_list()) == [0, 3, 4]
        ec.save_kg(loaded, tmp_path / "kg", overwrite=True)
        _, tables = ec.load_kg(tmp_path / "kg")
        assert tables["communities"].equals(updated)


def names(graph):
    def summarize(context):
        return "About " + ", ".join(graph.get_label_from_id(n) for n in context.node_ids)

    return summarize


class Counting:
    def __init__(self, summarize):
        self.summarize, self.calls = summarize, []

    def __call__(self, context):
        self.calls.append(context)
        return self.summarize(context)


class TestSummarizeWithReports:
    def updated(self):
        graph, table = clustered()
        reports = graph.summarize_communities(names(graph))
        add_peter(graph)
        graph.update_communities(table, max_cluster_size=5, seed=1)
        return graph, reports

    def test_only_the_missing_reports_are_written(self):
        graph, reports = self.updated()
        summarize = Counting(names(graph))
        found = graph.summarize_communities(summarize, reports=reports)
        assert len(summarize.calls) == 1
        assert sorted(graph.get_label_from_id(n) for n in summarize.calls[0].node_ids) == [
            "Bob",
            "Mrs. Cratchit",
            "Peter",
            "Tiny Tim",
        ]
        assert found["community"].to_list() == [0, 3, 4]
        old = {r["community"]: r for r in reports.iter_rows(named=True)}
        for row in found.filter(pl.col("community") != 4).iter_rows(named=True):
            for column in ["id", "title", "summary", "full_content", "rank", "findings"]:
                assert row[column] == old[row["community"]][column]

    def test_the_same_as_writing_them_all(self):
        graph, reports = self.updated()
        assert graph.summarize_communities(names(graph), reports=reports).equals(
            graph.summarize_communities(names(graph))
        )

    def test_a_kept_report_takes_its_place_now(self):
        graph, reports = self.updated()
        row = (
            graph.summarize_communities(names(graph), reports=reports)
            .filter(pl.col("community") == 3)
            .row(0, named=True)
        )
        assert (row["level"], row["parent"], row["children"], row["size"]) == (0, None, [], 3)
        assert row["human_readable_id"] == 3

    def test_every_report_kept(self):
        graph, table = clustered()
        reports = graph.summarize_communities(names(graph))
        summarize = Counting(names(graph))
        assert graph.summarize_communities(summarize, reports=reports).equals(reports)
        assert summarize.calls == []

    def test_a_kept_report_stands_in(self):
        graph, table = clustered()
        reports = graph.summarize_communities(names(graph), levels=1)
        reports = reports.with_columns(full_content=pl.lit("Short."))
        summarize = Counting(lambda context: "x")
        graph.summarize_communities(summarize, reports=reports, max_tokens=60)
        parent = [c for c in summarize.calls if 2 in c.report_ids or 3 in c.report_ids]
        assert parent and "Short." in parent[0]

    def test_a_dict(self):
        graph, _ = clustered()
        summarize = Counting(names(graph))
        found = graph.summarize_communities(summarize, reports={2: "The Cratchits.", 9: "Gone."})
        assert len(summarize.calls) == 3
        row = found.filter(pl.col("community") == 2).row(0, named=True)
        assert row["full_content"] == row["summary"] == "The Cratchits."
        assert row["title"] == "Community 2"
        assert 9 not in found["community"].to_list()

    def test_graphrag_and_pandas_tables(self):
        graph, _ = clustered()
        given = pd.DataFrame(
            {
                "community": [3],
                "title": ["Fred's party"],
                "full_content": ["# Fred's party"],
                "rank": [7],
            }
        )
        found = graph.summarize_communities(names(graph), reports=given)
        row = found.filter(pl.col("community") == 3).row(0, named=True)
        assert (row["title"], row["full_content"], row["rank"]) == (
            "Fred's party",
            "# Fred's party",
            7.0,
        )
        assert row["summary"] == "# Fred's party"

    def test_levels(self):
        graph, reports = self.updated()
        summarize = Counting(names(graph))
        found = graph.summarize_communities(summarize, levels=0, reports=reports)
        assert found["community"].to_list() == [0, 3, 4] and len(summarize.calls) == 1

    def test_kept_reports_outside_the_levels_still_stand_in(self):
        graph, _ = clustered()
        reports = graph.summarize_communities(names(graph))
        found = graph.summarize_communities(names(graph), levels=0, reports=reports)
        assert found["community"].to_list() == [0, 1]

    @pytest.mark.parametrize(
        ("reports", "error", "match"),
        [
            (pl.DataFrame({"community": [0]}), ValueError, "full_content"),
            ({"0": "text"}, TypeError, "must be an integer"),
            ({0: 1}, TypeError, "must be text"),
            ("reports", TypeError, "must be a table"),
        ],
    )
    def test_bad_reports_before_any_call(self, reports, error, match):
        graph, _ = clustered()
        summarize = Counting(names(graph))
        with pytest.raises(error, match=match):
            graph.summarize_communities(summarize, reports=reports)
        assert summarize.calls == []
