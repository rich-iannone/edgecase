"""Tests for save_kg() and load_kg(): a graph with its communities, reports and other tables,
saved to a directory and read back."""

import json

import edgecase as ec
import pandas as pd
import polars as pl
import pytest
from edgecase.steps import KIND_BUILD_NODES


def carol():
    """Six people from A Christmas Carol, with attributes of several kinds: lists, a dict
    (written as JSON), vectors and positions."""
    graph = ec.from_triples(
        [
            ("Marley", "HAUNTS", "Scrooge"),
            ("Scrooge", "EMPLOYS", "Bob Cratchit"),
            ("Bob Cratchit", "FATHER_OF", "Tiny Tim"),
            ("Fred", "NEPHEW_OF", "Scrooge"),
            ("Belle", "LOVED", "Scrooge"),
            ("Tiny Tim", "SIBLING_OF", "Martha"),
        ],
        types={"Marley": "Ghost"},
        directed=False,
    )
    graph.set_node_attrs("text_unit_ids", {1: ["t1"], 2: ["t1", "t2"], 3: ["t2"]})
    graph.set_node_attrs("details", {2: {"age": 60, "rich": True}})
    graph.set_node_vectors("embedding", [[i, 1.0, 0.5] for i in range(graph.count_nodes())])
    graph.layout_circular()
    return graph


def summarize(context):
    return {"title": f"{len(context.node_ids)} people", "summary": "A group."}


@pytest.fixture
def saved(tmp_path):
    graph = carol()
    table = graph.cmty_leiden_hierarchical(max_cluster_size=2, seed=1)
    reports = graph.summarize_communities(summarize)
    units = pl.DataFrame({"id": ["t1", "t2"], "text": ["Marley was dead.", "The clerk."]})
    folder = tmp_path / "carol"
    manifest = ec.save_kg(graph, folder, reports=reports, tables={"text_units": units})
    return graph, table, reports, units, folder, manifest


class TestRoundTrip:
    def test_the_graph_comes_back(self, saved):
        graph, _, _, _, folder, _ = saved
        loaded, _ = ec.load_kg(folder)
        assert loaded.get_node_df().equals(graph.get_node_df())
        assert loaded.get_edge_df().equals(graph.get_edge_df())
        assert loaded.is_directed() == graph.is_directed()
        assert loaded.is_weighted() == graph.is_weighted()
        assert loaded.get_node("Scrooge").attributes["details"] == {"age": 60, "rich": True}
        assert loaded.get_node_vectors("embedding").equals(graph.get_node_vectors("embedding"))

    def test_the_tables_come_back_in_order(self, saved):
        _, table, reports, units, folder, _ = saved
        _, tables = ec.load_kg(folder)
        assert list(tables) == ["communities", "reports", "text_units"]
        assert tables["communities"].equals(table)
        assert tables["reports"].equals(reports)
        assert tables["text_units"].equals(units)

    def test_the_communities_work_on_the_loaded_graph(self, saved):
        graph, _, reports, _, folder, _ = saved
        loaded, tables = ec.load_kg(folder)
        assert loaded._community_tree() == graph._community_tree()
        found = loaded.retrieve("Tiny Tim", method="community", reports=tables["reports"])
        assert (
            found.to_context()
            == graph.retrieve("Tiny Tim", method="community", reports=reports).to_context()
        )

    def test_the_load_is_the_one_step(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        graph = carol()
        graph.cmty_leiden_hierarchical(seed=1)
        assert len(graph.steps) > 1
        ec.save_kg(graph, "carol")
        loaded, _ = ec.load_kg("carol")
        assert [step.kind for step in loaded.steps] == [KIND_BUILD_NODES]
        assert loaded.steps[0].code == "load_kg('carol')"

    def test_a_directed_weighted_named_graph(self, tmp_path):
        graph = ec.Graph(directed=True, weighted=True, graph_name="Counting-house")
        graph.add_edges([("Scrooge", "Bob", 2.5), ("Bob", "Tim", 1.0)], auto_create_nodes=True)
        ec.save_kg(graph, tmp_path / "kg")
        loaded, tables = ec.load_kg(tmp_path / "kg")
        assert loaded.is_directed() and loaded.is_weighted()
        assert loaded.get_graph_name() == "Counting-house"
        assert loaded.get_edge_df().equals(graph.get_edge_df())
        assert tables == {}

    def test_an_empty_graph(self, tmp_path):
        manifest = ec.save_kg(ec.Graph(), tmp_path / "kg")
        assert manifest["tables"] == {"nodes": 0, "edges": 0}
        loaded, tables = ec.load_kg(tmp_path / "kg")
        assert loaded.count_nodes() == 0 and tables == {}

    def test_kept_ids(self, tmp_path):
        graph = ec.Graph().add_nodes(["a", "b", "c", "d"])
        graph.delete_node("b")
        graph.add_edges([("a", "d"), ("c", "d")])
        graph.delete_edge_by_id(1)
        ec.save_kg(graph, tmp_path / "kg")
        loaded, _ = ec.load_kg(tmp_path / "kg")
        assert sorted(loaded.get_node_ids()) == sorted(graph.get_node_ids()) == [1, 3, 4]
        assert loaded.get_edge_df().equals(graph.get_edge_df())

    def test_a_path_as_a_string(self, tmp_path):
        ec.save_kg(carol(), str(tmp_path / "kg"))
        loaded, _ = ec.load_kg(str(tmp_path / "kg"))
        assert loaded.count_nodes() == 7


class TestFiles:
    def test_the_directory(self, saved):
        *_, folder, _ = saved
        assert sorted(file.name for file in folder.iterdir()) == [
            "communities.parquet",
            "edges.parquet",
            "manifest.json",
            "nodes.parquet",
            "reports.parquet",
            "text_units.parquet",
        ]

    def test_the_manifest(self, saved):
        graph, table, reports, _, folder, manifest = saved
        assert json.loads((folder / "manifest.json").read_text()) == manifest
        assert manifest == {
            "format": "edgecase-kg",
            "version": 1,
            "edgecase": ec.__version__,
            "graph_name": None,
            "directed": False,
            "weighted": False,
            "tables": {
                "nodes": 7,
                "edges": 6,
                "communities": table.height,
                "reports": reports.height,
                "text_units": 2,
            },
            "vectors": {"nodes": {"embedding": 3}, "edges": {}},
        }

    def test_the_tables_read_without_edgecase(self, saved):
        _, table, _, _, folder, _ = saved
        assert pl.read_parquet(folder / "nodes.parquet").height == 7
        assert pd.read_parquet(folder / "communities.parquet")["size"].tolist() == (
            table["size"].to_list()
        )

    def test_vectors_of_different_lengths(self, tmp_path):
        graph = ec.Graph().add_nodes(["a", "b"]).add_edges([("a", "b")])
        graph.set_node_attrs("v", {"a": ec.Vector([1.0, 2.0]), "b": ec.Vector([1.0, 2.0, 3.0])})
        graph.set_edge_attrs("w", {1: ec.Vector([1.0])})
        manifest = ec.save_kg(graph, tmp_path / "kg")
        assert manifest["vectors"] == {"nodes": {"v": None}, "edges": {"w": 1}}
        loaded, _ = ec.load_kg(tmp_path / "kg")
        assert loaded.get_node("b").attributes["v"] == ec.Vector([1.0, 2.0, 3.0])

    def test_no_communities_no_reports(self, tmp_path):
        manifest = ec.save_kg(ec.karate_club(), tmp_path / "kg")
        assert list(manifest["tables"]) == ["nodes", "edges"]
        assert not (tmp_path / "kg" / "communities.parquet").exists()

    def test_a_new_directory_inside_new_ones(self, tmp_path):
        ec.save_kg(carol(), tmp_path / "a" / "b" / "kg")
        assert (tmp_path / "a" / "b" / "kg" / "manifest.json").is_file()

    def test_an_empty_directory(self, tmp_path):
        ec.save_kg(carol(), tmp_path)
        assert (tmp_path / "manifest.json").is_file()


class TestCommunities:
    def test_the_table_of_cmty_leiden_hierarchical(self, tmp_path):
        graph = ec.les_miserables()
        table = graph.cmty_leiden_hierarchical(max_cluster_size=5, seed=3)
        assert table["level"].max() >= 1
        ec.save_kg(graph, tmp_path / "kg")
        assert pl.read_parquet(tmp_path / "kg" / "communities.parquet").equals(table)

    def test_communities_set_by_hand(self, tmp_path):
        graph = ec.Graph().add_nodes(["a", "b", "c", "d"])
        graph.add_edges([("a", "b"), ("b", "c"), ("c", "d"), ("a", "a")])
        graph.set_node_attrs("communities", {"a": [5, 7], "b": [5, 7], "c": [5, 8], "d": [6]})
        ec.save_kg(graph, tmp_path / "kg")
        table = pl.read_parquet(tmp_path / "kg" / "communities.parquet")
        assert table.rows() == [
            (5, 0, None, [7, 8], [1, 2, 3], [1, 2, 4], 3),
            (6, 0, None, [], [4], [], 1),
            (7, 1, 5, [], [1, 2], [1, 4], 2),
            (8, 1, 5, [], [3], [], 1),
        ]

    def test_some_nodes_without_communities(self, tmp_path):
        graph = ec.Graph().add_nodes(["a", "b", "c"]).add_edges([("a", "b"), ("b", "c")])
        graph.set_node_attrs("communities", {"a": [0], "b": [0]})
        ec.save_kg(graph, tmp_path / "kg")
        _, tables = ec.load_kg(tmp_path / "kg")
        assert tables["communities"].rows() == [(0, 0, None, [], [1, 2], [1], 2)]

    def test_communities_that_arent_a_hierarchy(self, tmp_path):
        graph = ec.Graph().add_nodes(["a", "b"])
        graph.set_node_attrs("communities", {"a": [0, 1], "b": [1]})
        with pytest.raises(ValueError, match="community 1 is at level"):
            ec.save_kg(graph, tmp_path / "kg")
        graph.set_node_attrs("communities", {"a": ["x"], "b": ["x"]})
        with pytest.raises(TypeError, match="must be integers"):
            ec.save_kg(graph, tmp_path / "kg")
        assert not (tmp_path / "kg").exists()


class TestReports:
    def test_a_dict(self, tmp_path):
        graph = carol()
        graph.cmty_leiden_hierarchical(seed=1)
        ec.save_kg(graph, tmp_path / "kg", reports={1: "One.", 0: "Zero."})
        _, tables = ec.load_kg(tmp_path / "kg")
        assert tables["reports"].rows() == [(1, "One."), (0, "Zero.")]
        assert tables["reports"].schema == {"community": pl.Int64, "full_content": pl.String}

    def test_a_pandas_table(self, tmp_path):
        reports = pd.DataFrame({"community": [0], "title": ["T"], "full_content": ["Text."]})
        ec.save_kg(carol(), tmp_path / "kg", reports=reports)
        _, tables = ec.load_kg(tmp_path / "kg")
        assert tables["reports"].equals(pl.from_pandas(reports))

    @pytest.mark.parametrize(
        ("reports", "error", "match"),
        [
            (pl.DataFrame({"community": [0]}), ValueError, "full_content"),
            (
                pl.DataFrame({"community": [0, 0], "full_content": ["a", "b"]}),
                ValueError,
                "two reports on community 0",
            ),
            ({"0": "text"}, TypeError, "must be an integer"),
            ({0: 1}, TypeError, "must be text"),
            ("reports", TypeError, "must be a table"),
        ],
    )
    def test_bad_reports(self, tmp_path, reports, error, match):
        with pytest.raises(error, match=match):
            ec.save_kg(carol(), tmp_path / "kg", reports=reports)
        assert not (tmp_path / "kg").exists()


class TestTables:
    def test_a_pandas_table(self, tmp_path):
        units = pd.DataFrame({"id": ["t1"], "text": ["Marley was dead."]})
        ec.save_kg(carol(), tmp_path / "kg", tables={"text_units": units})
        _, tables = ec.load_kg(tmp_path / "kg")
        assert tables["text_units"].equals(pl.from_pandas(units))

    @pytest.mark.parametrize("name", ["nodes", "edges", "communities", "reports", "Nodes"])
    def test_taken_names(self, tmp_path, name):
        with pytest.raises(ValueError, match="save_kg\\(\\) writes"):
            ec.save_kg(carol(), tmp_path / "kg", tables={name: pl.DataFrame({"a": [1]})})

    @pytest.mark.parametrize("name", ["", "a/b", "..", ".", 3])
    def test_names_that_arent_file_names(self, tmp_path, name):
        with pytest.raises(ValueError, match="file names"):
            ec.save_kg(carol(), tmp_path / "kg", tables={name: pl.DataFrame({"a": [1]})})

    def test_a_table_that_isnt_a_dataframe(self, tmp_path):
        with pytest.raises(TypeError, match="the units table must be a Polars or pandas"):
            ec.save_kg(carol(), tmp_path / "kg", tables={"units": [1, 2]})

    def test_graphrag_output(self, tmp_path):
        graph, rest = ec.from_graphrag(
            {
                "entities": pl.DataFrame(
                    {"id": ["e1", "e2"], "title": ["SCROOGE", "MARLEY"], "type": ["P", "P"]}
                ),
                "relationships": pl.DataFrame(
                    {"id": ["r1"], "source": ["MARLEY"], "target": ["SCROOGE"], "weight": [8.0]}
                ),
                "communities": pl.DataFrame(
                    {
                        "id": ["c0"],
                        "human_readable_id": [0],
                        "community": [0],
                        "level": [0],
                        "parent": [-1],
                        "children": [[]],
                        "entity_ids": [["e1", "e2"]],
                        "size": [2],
                    },
                    schema_overrides={"children": pl.List(pl.Int64)},
                ),
                "community_reports": pl.DataFrame(
                    {"community": [0], "title": ["Partners"], "full_content": ["# Partners"]}
                ),
            }
        )
        with pytest.raises(ValueError, match="'communities'"):
            ec.save_kg(graph, tmp_path / "kg", tables=rest)
        ec.save_kg(graph, tmp_path / "kg", reports=rest["community_reports"])
        loaded, tables = ec.load_kg(tmp_path / "kg")
        assert loaded.get_node_df().equals(graph.get_node_df())
        assert tables["communities"]["node_ids"].to_list() == [[1, 2]]
        assert tables["reports"].equals(rest["community_reports"])


class TestOverwrite:
    def test_a_directory_that_isnt_empty(self, tmp_path):
        (tmp_path / "notes.txt").write_text("mine")
        with pytest.raises(FileExistsError, match="isn't empty"):
            ec.save_kg(carol(), tmp_path)
        assert sorted(file.name for file in tmp_path.iterdir()) == ["notes.txt"]

    def test_a_saved_graph(self, saved):
        *_, folder, _ = saved
        with pytest.raises(FileExistsError, match="overwrite=True"):
            ec.save_kg(carol(), folder)

    def test_over_a_saved_graph(self, saved):
        *_, folder, _ = saved
        (folder / "notes.txt").write_text("mine")
        graph = ec.Graph().add_edges([("a", "b")], auto_create_nodes=True)
        manifest = ec.save_kg(graph, folder, overwrite=True)
        # the old graph's communities, reports and text units are gone, and the notes kept
        assert sorted(file.name for file in folder.iterdir()) == [
            "edges.parquet",
            "manifest.json",
            "nodes.parquet",
            "notes.txt",
        ]
        assert manifest["tables"] == {"nodes": 2, "edges": 1}
        loaded, tables = ec.load_kg(folder)
        assert loaded.count_nodes() == 2 and tables == {}

    def test_over_other_files(self, tmp_path):
        (tmp_path / "notes.txt").write_text("mine")
        (tmp_path / "manifest.json").write_text("not json")
        ec.save_kg(carol(), tmp_path, overwrite=True)
        assert (tmp_path / "notes.txt").read_text() == "mine"
        assert ec.load_kg(tmp_path)[0].count_nodes() == 7

    def test_a_manifest_naming_other_files(self, tmp_path):
        ec.save_kg(carol(), tmp_path / "kg")
        manifest = json.loads((tmp_path / "kg" / "manifest.json").read_text())
        manifest["tables"]["../outside"] = 1
        (tmp_path / "kg" / "manifest.json").write_text(json.dumps(manifest))
        (tmp_path / "outside.parquet").write_text("mine")
        ec.save_kg(carol(), tmp_path / "kg", overwrite=True)
        assert (tmp_path / "outside.parquet").read_text() == "mine"

    def test_a_file(self, tmp_path):
        (tmp_path / "kg").write_text("mine")
        with pytest.raises(FileExistsError, match="is a file"):
            ec.save_kg(carol(), tmp_path / "kg", overwrite=True)


class TestLoadErrors:
    def edit(self, folder, change):
        manifest = json.loads((folder / "manifest.json").read_text())
        change(manifest)
        (folder / "manifest.json").write_text(json.dumps(manifest))

    def test_no_manifest(self, tmp_path):
        ec.to_parquet(carol(), tmp_path / "nodes.parquet", tmp_path / "edges.parquet")
        with pytest.raises(FileNotFoundError, match="no manifest.json"):
            ec.load_kg(tmp_path)
        with pytest.raises(FileNotFoundError, match="no manifest.json"):
            ec.load_kg(tmp_path / "nowhere")

    def test_not_json(self, saved):
        *_, folder, _ = saved
        (folder / "manifest.json").write_text("{")
        with pytest.raises(ValueError, match="isn't valid JSON"):
            ec.load_kg(folder)

    @pytest.mark.parametrize(
        ("change", "match"),
        [
            (lambda m: m.update(format="graphrag"), "isn't a manifest that save_kg"),
            (lambda m: m.clear(), "isn't a manifest that save_kg"),
            (lambda m: m.update(version=2), "format version 2"),
            (lambda m: m.update(version="1"), "format version '1'"),
            (lambda m: m["tables"].pop("edges"), "doesn't list the tables"),
            (lambda m: m["tables"].update(nodes=-1), "doesn't list the tables"),
            (lambda m: m["tables"].update({"a/b": 1}), "doesn't list the tables"),
            (lambda m: m.update(tables=[]), "doesn't list the tables"),
            (lambda m: m.update(directed="no"), "direction, weighting and name"),
            (lambda m: m.update(graph_name=3), "direction, weighting and name"),
        ],
    )
    def test_bad_manifests(self, saved, change, match):
        *_, folder, _ = saved
        self.edit(folder, change)
        with pytest.raises(ValueError, match=match):
            ec.load_kg(folder)

    def test_a_missing_table(self, saved):
        *_, folder, _ = saved
        (folder / "reports.parquet").unlink()
        with pytest.raises(FileNotFoundError, match="no reports.parquet"):
            ec.load_kg(folder)

    def test_a_changed_table(self, saved):
        *_, folder, _ = saved
        pl.read_parquet(folder / "text_units.parquet").head(1).write_parquet(
            folder / "text_units.parquet"
        )
        with pytest.raises(ValueError, match="text_units.parquet has 1 rows, but the manifest"):
            ec.load_kg(folder)

    def test_the_manifest_sets_the_graph(self, saved):
        *_, folder, _ = saved
        self.edit(folder, lambda m: m.update(directed=True, graph_name="Carol"))
        loaded, _ = ec.load_kg(folder)
        assert loaded.is_directed() and loaded.get_graph_name() == "Carol"


def test_save_kg_needs_a_graph(tmp_path):
    with pytest.raises(TypeError, match="graph must be a Graph"):
        ec.save_kg(pl.DataFrame(), tmp_path / "kg")
