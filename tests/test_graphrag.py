"""Tests for from_graphrag() and to_graphrag(), on hand-made tables in GraphRAG's columns."""

import math
import uuid

import edgecase as ec
import pandas as pd
import polars as pl
import pytest
from edgecase.steps import KIND_BUILD_NODES
from hypothesis import given, settings
from hypothesis import strategies as st

# GraphRAG's final tables (v3.3.0 columns, in its order) for five entities of A Christmas Carol,
# with the derived columns (degree, combined_degree, the text units' entity_ids and
# relationship_ids) worked out by hand as GraphRAG works them out
ENTITIES = {
    "id": ["e1", "e2", "e3", "e4", "e5"],
    "human_readable_id": [0, 1, 2, 3, 4],
    "title": ["SCROOGE", "MARLEY", "BOB CRATCHIT", "TINY TIM", "FRED"],
    "type": ["PERSON", "PERSON", "PERSON", "PERSON", "PERSON"],
    "description": ["A miser", "His late partner", "His clerk", "Bob's son", "His nephew"],
    "text_unit_ids": [["t1", "t2", "t3"], ["t1"], ["t2", "t3"], ["t3"], ["t3"]],
    "frequency": [3, 1, 2, 1, 1],
    "degree": [4, 1, 2, 2, 1],
}
RELATIONSHIPS = {
    "id": ["r1", "r2", "r3", "r4", "r5"],
    "human_readable_id": [0, 1, 2, 3, 4],
    "source": ["MARLEY", "SCROOGE", "BOB CRATCHIT", "SCROOGE", "SCROOGE"],
    "target": ["SCROOGE", "BOB CRATCHIT", "TINY TIM", "FRED", "TINY TIM"],
    "description": ["Warns him", "Employs him", "Carries him", "Is his uncle", "Helps him"],
    "weight": [8.0, 6.0, 9.0, 2.0, 1.0],
    "combined_degree": [5, 6, 4, 5, 6],
    "text_unit_ids": [["t1"], ["t2"], ["t3"], ["t3"], ["t3"]],
}
TEXT_UNITS = {
    "id": ["t1", "t2", "t3"],
    "human_readable_id": [0, 1, 2],
    "text": ["Marley was dead.", "The counting-house.", "The Cratchits' dinner."],
    "n_tokens": [4, 4, 5],
    "document_id": ["d1", "d1", "d1"],
    "entity_ids": [["e1", "e2"], ["e1", "e3"], ["e1", "e3", "e4", "e5"]],
    "relationship_ids": [["r1"], ["r2"], ["r3", "r4", "r5"]],
    "covariate_ids": [[], [], []],
}
COMMUNITIES = {
    "id": ["c0", "c1", "c2", "c3"],
    "human_readable_id": [0, 1, 2, 3],
    "community": [0, 1, 2, 3],
    "level": [0, 0, 1, 1],
    "parent": [-1, -1, 0, 0],
    "children": [[2, 3], [], [], []],
    "title": ["Community 0", "Community 1", "Community 2", "Community 3"],
    "entity_ids": [["e1", "e2", "e5"], ["e3", "e4"], ["e1", "e2"], ["e5"]],
    "relationship_ids": [["r1", "r4"], ["r3"], ["r1"], []],
    "text_unit_ids": [["t1", "t3"], ["t3"], ["t1"], ["t3"]],
    "period": ["2026-12-08"] * 4,
    "size": [3, 2, 2, 1],
}
REPORTS = {
    "id": ["k0", "k1", "k2", "k3"],
    "human_readable_id": [0, 1, 2, 3],
    "community": [0, 1, 2, 3],
    "level": [0, 0, 1, 1],
    "parent": [-1, -1, 0, 0],
    "children": [[2, 3], [], [], []],
    "title": ["Scrooge's world", "The Cratchits", "The haunting", "Fred's invitation"],
    "summary": ["s0", "s1", "s2", "s3"],
    "full_content": ["f0", "f1", "f2", "f3"],
    "rank": [8.5, 6.0, 7.0, 3.5],
    "rating_explanation": ["r0", "r1", "r2", "r3"],
    "findings": [[{"summary": "a", "explanation": "b"}]] * 4,
    "full_content_json": ["{}"] * 4,
    "period": ["2026-12-08"] * 4,
    "size": [3, 2, 2, 1],
}
DOCUMENTS = {
    "id": ["d1"],
    "human_readable_id": [0],
    "title": ["carol.txt"],
    "text": ["Marley was dead..."],
    "text_unit_ids": [["t1", "t2", "t3"]],
    "creation_date": ["2026-12-08 09:00:00 +0000"],
}
TABLES = {
    "documents": DOCUMENTS,
    "text_units": TEXT_UNITS,
    "entities": ENTITIES,
    "relationships": RELATIONSHIPS,
    "communities": COMMUNITIES,
    "community_reports": REPORTS,
}


@pytest.fixture
def output(tmp_path):
    """GraphRAG's output directory, written with pandas as GraphRAG writes it."""
    folder = tmp_path / "output"
    folder.mkdir()
    for name, columns in TABLES.items():
        pd.DataFrame(columns).to_parquet(folder / f"{name}.parquet")
    return folder


def _tables(**changes):
    """The tables as Polars DataFrames, with some columns or tables changed."""
    out = {name: pl.DataFrame(columns) for name, columns in TABLES.items()}
    out.update(changes)
    return out


def _minimal(entities, relationships, **more):
    return {
        "entities": pl.DataFrame(entities),
        "relationships": pl.DataFrame(relationships),
        **more,
    }


def _read_all(folder):
    return {path.stem: pl.read_parquet(path) for path in sorted(folder.glob("*.parquet"))}


def _state(g):
    nodes = [(g.get_node(i).label, g.get_node(i).attributes) for i in sorted(g.get_node_ids())]
    edges = [
        (g.get_node(e.source).label, g.get_node(e.target).label, e.weight, e.attributes)
        for e in map(g.get_edge, sorted(g.get_edge_ids()))
    ]
    return nodes, edges


class TestFromGraphrag:
    def test_entities_become_nodes(self, output):
        g, _ = ec.from_graphrag(output)
        assert [g.get_node(i).label for i in sorted(g.get_node_ids())] == ENTITIES["title"]
        assert g.get_node("SCROOGE").attributes == {
            "file_id": "e1",
            "human_readable_id": 0,
            "type": "PERSON",
            "description": "A miser",
            "text_unit_ids": ["t1", "t2", "t3"],
            "frequency": 3,
            "communities": [0, 2],
        }

    def test_relationships_become_edges(self, output):
        g, _ = ec.from_graphrag(output)
        assert not g.is_directed() and g.is_weighted()
        edges = _state(g)[1]
        assert [(s, t, w) for s, t, w, _ in edges] == list(
            zip(RELATIONSHIPS["source"], RELATIONSHIPS["target"], RELATIONSHIPS["weight"])
        )
        assert edges[0][3] == {
            "file_id": "r1",
            "human_readable_id": 0,
            "description": "Warns him",
            "text_unit_ids": ["t1"],
        }

    def test_the_other_tables_come_back(self, output):
        _, tables = ec.from_graphrag(output)
        assert list(tables) == ["documents", "text_units", "communities", "community_reports"]
        assert tables["community_reports"].equals(
            pl.read_parquet(output / "community_reports.parquet")
        )

    def test_communities_by_level(self, output):
        g, _ = ec.from_graphrag(output)
        found = {t: g.get_node(t).attributes.get("communities") for t in ENTITIES["title"]}
        assert found == {
            "SCROOGE": [0, 2],
            "MARLEY": [0, 2],
            "BOB CRATCHIT": [1],
            "TINY TIM": [1],
            "FRED": [0, 3],
        }

    def test_entities_outside_the_communities_have_none(self):
        communities = pl.DataFrame(
            {"community": [0, 1], "level": [0, 0], "entity_ids": [["e1", "zz"], ["e9"]]}
        )
        g, _ = ec.from_graphrag(_tables(communities=communities))
        assert g.get_node("SCROOGE").attributes["communities"] == [0]
        assert "communities" not in g.get_node("MARLEY").attributes

    def test_two_communities_at_one_level(self):
        communities = pl.DataFrame(
            {"community": [0, 1], "level": [0, 0], "entity_ids": [["e1"], ["e1"]]}
        )
        with pytest.raises(
            ValueError, match="'SCROOGE' is in communities 0 and 1, both at level 0"
        ):
            ec.from_graphrag(_tables(communities=communities))

    def test_a_communities_column_beside_the_communities_table(self):
        entities = pl.DataFrame(ENTITIES).with_columns(communities=pl.lit("x"))
        with pytest.raises(ValueError, match="has a 'communities' column"):
            ec.from_graphrag(_tables(entities=entities))
        g, _ = ec.from_graphrag(_minimal(entities, RELATIONSHIPS))
        assert g.get_node("FRED").attributes["communities"] == "x"

    def test_directed(self, output):
        g, _ = ec.from_graphrag(output, directed=True)
        assert g.is_directed()
        assert g.get_neighbors("MARLEY") == [g.get_id_from_label("SCROOGE")]

    def test_graph_name(self, output):
        assert ec.from_graphrag(output, graph_name="carol")[0].get_graph_name() == "carol"

    def test_a_dict_of_polars_or_pandas_tables(self, output):
        from_dir = _state(ec.from_graphrag(output)[0])
        assert _state(ec.from_graphrag(_tables())[0]) == from_dir
        frames = {name: pd.read_parquet(output / f"{name}.parquet") for name in TABLES}
        g, tables = ec.from_graphrag(frames)
        assert _state(g) == from_dir
        assert all(isinstance(t, pl.DataFrame) for t in tables.values())

    def test_more_tables_are_read_after_graphrags(self, output):
        pd.DataFrame({"a": [1]}).to_parquet(output / "zeta.parquet")
        pd.DataFrame({"a": [2]}).to_parquet(output / "alpha.parquet")
        pd.DataFrame({"covariate_type": ["claim"]}).to_parquet(output / "covariates.parquet")
        (output / "stats.json").write_text("{}")
        _, tables = ec.from_graphrag(output)
        assert list(tables) == [
            "documents",
            "text_units",
            "communities",
            "community_reports",
            "covariates",
            "alpha",
            "zeta",
        ]

    def test_a_pandas_index_column_is_dropped(self, output):
        frame = pd.DataFrame(RELATIONSHIPS, index=[10, 11, 12, 13, 14])
        frame.to_parquet(output / "relationships.parquet")
        assert "__index_level_0__" in pl.read_parquet(output / "relationships.parquet").columns
        g, _ = ec.from_graphrag(output)
        assert "__index_level_0__" not in _state(g)[1][0][3]

    def test_only_the_needed_columns(self):
        g, tables = ec.from_graphrag(
            _minimal({"title": ["A", "B"]}, {"source": ["A"], "target": ["B"]})
        )
        assert _state(g) == ([("A", None), ("B", None)], [("A", "B", None, None)])
        assert not g.is_weighted()
        assert tables == {}

    def test_a_weight_that_isnt_a_number_is_an_attribute(self):
        g, _ = ec.from_graphrag(
            _minimal({"title": ["A", "B"]}, {"source": ["A"], "target": ["B"], "weight": ["x"]})
        )
        assert not g.is_weighted()
        assert _state(g)[1] == [("A", "B", None, {"weight": "x"})]

    def test_a_missing_weight(self):
        g, _ = ec.from_graphrag(
            _minimal(
                {"title": ["A", "B"]},
                {"source": ["A", "B"], "target": ["B", "A"], "weight": [2.0, None]},
            )
        )
        assert g.is_weighted()
        assert [w for _, _, w, _ in _state(g)[1]] == [2.0, None]

    def test_a_table_with_its_own_file_id(self):
        entities = pl.DataFrame({"id": ["e1"], "title": ["A"], "file_id": ["mine"]})
        g, _ = ec.from_graphrag(_minimal(entities, {"source": ["A"], "target": ["A"]}))
        assert g.get_node("A").attributes == {"id": "e1", "file_id": "mine"}

    def test_a_self_loop(self):
        g, _ = ec.from_graphrag(_minimal({"title": ["A"]}, {"source": ["A"], "target": ["A"]}))
        assert g.count_edges() == 1

    def test_the_step(self, output):
        g, _ = ec.from_graphrag(output)
        assert len(g.steps) == 1
        step = g.steps[0]
        assert step.kind == KIND_BUILD_NODES
        assert step.method == "from_graphrag"
        assert step.code == "from_graphrag(<str>)"
        assert len(step.delta.nodes_added) == 5 and len(step.delta.edges_added) == 5

    def test_the_step_shows_arguments_that_arent_defaults(self, output, monkeypatch):
        monkeypatch.chdir(output.parent)
        g, _ = ec.from_graphrag("output", text_units=True, directed=True, graph_name="c")
        assert g.steps[0].code == (
            "from_graphrag('output', text_units=True, directed=True, graph_name='c')"
        )
        assert ec.from_graphrag(_tables())[0].steps[0].code == "from_graphrag(<dict>)"


class TestTextUnits:
    def test_text_units_become_nodes(self, output):
        g, tables = ec.from_graphrag(output, text_units=True)
        assert "text_units" not in tables
        assert g.get_node("t3").attributes == {
            "type": "TextUnit",
            "human_readable_id": 2,
            "text": "The Cratchits' dinner.",
            "n_tokens": 5,
            "document_id": "d1",
            "covariate_ids": [],
        }

    def test_mentions_edges(self, output):
        g, _ = ec.from_graphrag(output, text_units=True)
        edges = _state(g)[1]
        assert len(edges) == 5 + 8
        assert [(s, t) for s, t, _, _ in edges[5:]] == [
            ("t1", "SCROOGE"),
            ("t1", "MARLEY"),
            ("t2", "SCROOGE"),
            ("t2", "BOB CRATCHIT"),
            ("t3", "SCROOGE"),
            ("t3", "BOB CRATCHIT"),
            ("t3", "TINY TIM"),
            ("t3", "FRED"),
        ]
        assert all(w is None and a == {"rel": "MENTIONS"} for _, _, w, a in edges[5:])

    def test_a_unit_no_entity_names_and_ids_no_unit_has(self):
        entities = {"title": ["A"], "text_unit_ids": [["t1", "gone", "t1"]]}
        units = pl.DataFrame({"id": ["t1", "t2"]})
        g, _ = ec.from_graphrag(
            _minimal(entities, {"source": ["A"], "target": ["A"]}, text_units=units),
            text_units=True,
        )
        assert [(s, t) for s, t, _, _ in _state(g)[1]] == [("A", "A"), ("t1", "A")]
        assert g.get_node("t2").attributes == {"type": "TextUnit"}

    @pytest.mark.parametrize(
        "units, message",
        [
            (None, "text_units=True needs a 'text_units' table"),
            (pl.DataFrame({"text": ["x"]}), "the text_units table has no 'id' column"),
            (pl.DataFrame({"id": [None, "t"]}, schema={"id": pl.String}), "text unit 0 has no id"),
            (pl.DataFrame({"id": [""]}), "text unit 0 has no id"),
            (pl.DataFrame({"id": ["t", "t"]}), "two text units have the id 't'"),
            (pl.DataFrame({"id": ["A"]}), "text unit 'A' has the same id as an entity's title"),
            (pl.DataFrame({"id": ["t"], "type": ["x"]}), "has a 'type' column"),
        ],
    )
    def test_errors(self, units, message):
        more = {} if units is None else {"text_units": units}
        tables = _minimal({"title": ["A"]}, {"source": ["A"], "target": ["A"]}, **more)
        with pytest.raises(ValueError, match=message):
            ec.from_graphrag(tables, text_units=True)


class TestFromGraphragErrors:
    def test_not_a_directory(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="isn't a directory"):
            ec.from_graphrag(tmp_path / "missing")

    def test_missing_files(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="has no entities.parquet"):
            ec.from_graphrag(tmp_path)
        pd.DataFrame(ENTITIES).to_parquet(tmp_path / "entities.parquet")
        with pytest.raises(FileNotFoundError, match="has no relationships.parquet"):
            ec.from_graphrag(str(tmp_path))

    def test_missing_tables(self):
        with pytest.raises(ValueError, match="the tables have no 'relationships' table"):
            ec.from_graphrag({"entities": pl.DataFrame(ENTITIES)})

    @pytest.mark.parametrize(
        "entities, relationships, message",
        [
            ({"name": ["A"]}, {"source": ["A"], "target": ["A"]}, "entities table has no 'title'"),
            ({"title": ["A"]}, {"source": ["A"]}, "relationships table has no 'target'"),
            ({"title": ["A", None]}, {"source": ["A"], "target": ["A"]}, "entity 1 has no title"),
            ({"title": ["A", ""]}, {"source": ["A"], "target": ["A"]}, "entity 1 has no title"),
            ({"title": [1]}, {"source": [1], "target": [1]}, "entity 0 has no title"),
            ({"title": ["A", "A"]}, {"source": ["A"], "target": ["A"]}, "two entities have the"),
            (
                {"title": ["A"]},
                {"source": ["A"], "target": ["B"]},
                "the target of relationship 0, 'B', isn't an entity",
            ),
            (
                {"title": ["A"]},
                {"source": [None], "target": ["A"]},
                "the source of relationship 0, None, isn't an entity",
            ),
            (
                {"title": ["A"]},
                {"source": ["A"], "target": ["A"], "weight": [math.nan]},
                "relationship 0 has a NaN weight",
            ),
        ],
    )
    def test_bad_tables(self, entities, relationships, message):
        with pytest.raises(ValueError, match=message):
            ec.from_graphrag(_minimal(entities, relationships))

    def test_bad_types(self):
        with pytest.raises(TypeError, match="output= must be GraphRAG's output directory"):
            ec.from_graphrag(3)
        with pytest.raises(TypeError, match="the entities table must be a Polars or pandas"):
            ec.from_graphrag({"entities": [1], "relationships": pl.DataFrame()})
        with pytest.raises(TypeError, match="table names must be strings"):
            ec.from_graphrag({1: pl.DataFrame()})


class TestToGraphrag:
    def test_round_trip(self, output, tmp_path):
        g, tables = ec.from_graphrag(output)
        written = ec.to_graphrag(g, tmp_path / "again", tables=tables)
        assert list(written) == [
            "entities",
            "relationships",
            "documents",
            "text_units",
            "communities",
            "community_reports",
        ]
        before, after = _read_all(output), _read_all(tmp_path / "again")
        assert set(before) == set(after)
        for name in before:
            assert after[name].equals(before[name]), name
            assert written[name].equals(before[name]), name

    def test_round_trip_with_text_unit_nodes(self, output, tmp_path):
        g, tables = ec.from_graphrag(output, text_units=True)
        ec.to_graphrag(g, tmp_path / "again", tables=tables)
        before, after = _read_all(output), _read_all(tmp_path / "again")
        for name in before:
            assert after[name].equals(before[name]), name

    def test_pandas_reads_the_tables(self, output, tmp_path):
        g, tables = ec.from_graphrag(output)
        ec.to_graphrag(g, tmp_path / "again", tables=tables)
        for name in TABLES:
            original = pd.read_parquet(output / f"{name}.parquet")
            again = pd.read_parquet(tmp_path / "again" / f"{name}.parquet")
            assert list(again.columns) == list(original.columns)
            assert list(again.dtypes) == list(original.dtypes)
            assert again.map(_plain).equals(original.map(_plain)), name

    def test_a_graph_from_triples(self):
        g = ec.from_triples(
            [("Marley", "HAUNTS", "Scrooge"), ("Scrooge", "EMPLOYS", "Bob")],
            types={"Marley": ["Ghost", "Person"], "Scrooge": "Person"},
        )
        tables = ec.to_graphrag(g)
        assert list(tables) == ["entities", "relationships"]
        entities = tables["entities"]
        assert entities.columns == list(ENTITIES)
        assert entities.drop("id").rows() == [
            (0, "Marley", "Ghost", "", [], 0, 1),
            (1, "Scrooge", "Person", "", [], 0, 2),
            (2, "Bob", None, "", [], 0, 1),
        ]
        expected = str(uuid.uuid5(uuid.NAMESPACE_URL, "edgecase:entity:Marley"))
        assert entities["id"][0] == expected
        relationships = tables["relationships"]
        assert relationships.columns == [*RELATIONSHIPS, "rel"]
        assert relationships.drop("id").rows() == [
            (0, "Marley", "Scrooge", "", 1.0, 3, [], "HAUNTS"),
            (1, "Scrooge", "Bob", "", 1.0, 3, [], "EMPLOYS"),
        ]

    def test_ids_are_the_same_each_time(self):
        def build():
            return ec.Graph().add_edges([("a", "b"), ("a", "b")], auto_create_nodes=True)

        first, second = ec.to_graphrag(build()), ec.to_graphrag(build())
        assert first["entities"].equals(second["entities"])
        assert first["relationships"].equals(second["relationships"])
        assert first["relationships"]["id"].n_unique() == 2

    def test_degree_as_graphrag_counts_it(self):
        g = ec.Graph(directed=True).add_nodes(["a", "b", "c", "d"])
        g.add_edges([("a", "b"), ("b", "a"), ("a", "b"), ("c", "c"), ("a", "c")])
        tables = ec.to_graphrag(g)
        assert tables["entities"].select("title", "degree").rows() == [
            ("a", 2),
            ("b", 1),
            ("c", 3),
            ("d", 0),
        ]
        assert tables["relationships"]["combined_degree"].to_list() == [3, 3, 3, 6, 5]

    def test_values_made_to_graphrags_types(self):
        g = ec.Graph()
        g.add_node("a", description=["first", None, "second"], text_unit_ids="t1", frequency=True)
        g.add_node("b", description=3, text_unit_ids=[1, None], frequency=7)
        g.add_node(type=[1, 2])
        g.add_edge("a", "b", description=["x", "y"], text_unit_ids=("t1", "t2"))
        tables = ec.to_graphrag(g)
        rows = tables["entities"].select(
            "title", "type", "description", "text_unit_ids", "frequency"
        )
        assert rows.rows() == [
            ("a", None, "first\nsecond", ["t1"], 1),
            ("b", None, "3", ["1"], 7),
            ("3", None, "", [], 0),
        ]
        edge = tables["relationships"].select("description", "text_unit_ids").row(0)
        assert edge == ("x\ny", ["t1", "t2"])

    def test_human_readable_ids(self):
        def numbered(value):
            g = ec.Graph().add_node("a", human_readable_id=7).add_node("b", human_readable_id=value)
            return ec.to_graphrag(g)["entities"]["human_readable_id"].to_list()

        assert numbered(2) == [7, 2]
        for value in (7, None, "2", True):
            assert numbered(value) == [0, 1]

    def test_the_weight(self):
        g = ec.Graph(weighted=True).add_nodes(["a", "b"])
        g.add_edges([("a", "b", 2.5), ("a", "b")])
        assert ec.to_graphrag(g)["relationships"]["weight"].to_list() == [2.5, 1.0]
        g, _ = ec.from_graphrag(
            _minimal({"title": ["a"]}, {"source": ["a"], "target": ["a"], "weight": ["x"]})
        )
        assert ec.to_graphrag(g)["relationships"]["weight"].to_list() == [1.0]

    def test_extra_attributes_are_extra_columns(self):
        g = ec.Graph().add_node("a", file_id="e1", communities=[0], meta={"k": 1}, score=0.5)
        g.add_node("b", score=2)
        entities = ec.to_graphrag(g)["entities"]
        assert entities.columns == [*ENTITIES, "meta", "score"]
        assert entities["meta"].to_list() == ['{"k": 1}', None]
        assert entities["score"].to_list() == [0.5, 2.0]
        assert entities["id"][0] == "e1"

    def test_text_unit_nodes(self):
        g = ec.Graph()
        g.add_node("SCROOGE", text_unit_ids=["t1"])
        g.add_node("t1", type="TextUnit", text="Marley was dead.", n_tokens=4.5, page=3)
        g.add_node("t2", type=["TextUnit", "Chunk"], document_id=5, covariate_ids=["v1"])
        g.add_edges([("t1", "SCROOGE"), ("t2", "t1"), ("SCROOGE", "SCROOGE")])
        tables = ec.to_graphrag(g)
        assert tables["entities"]["title"].to_list() == ["SCROOGE"]
        assert tables["relationships"].select("source", "target").rows() == [("SCROOGE", "SCROOGE")]
        units = tables["text_units"]
        assert units.columns == [*TEXT_UNITS, "page"]
        entity_id, relationship_id = tables["entities"]["id"][0], tables["relationships"]["id"][0]
        assert units.rows() == [
            ("t1", 0, "Marley was dead.", None, None, [entity_id], [], [], 3),
            ("t2", 1, "", None, "5", [], [], ["v1"], None),
        ]
        assert relationship_id not in units["relationship_ids"].explode().to_list()

    def test_text_unit_type(self):
        g = ec.Graph().add_node("a", type="TextUnit").add_node("c1", type="Chunk")
        tables = ec.to_graphrag(g, text_unit_type="Chunk")
        assert tables["entities"].select("title", "type").rows() == [("a", "TextUnit")]
        assert tables["text_units"]["id"].to_list() == ["c1"]

    def test_a_text_units_table_after_a_merge(self, output):
        g, tables = ec.from_graphrag(output)
        g.merge_nodes(["SCROOGE", "FRED"], combine={"text_unit_ids": "union"})
        written = ec.to_graphrag(g, tables=tables)
        units = written["text_units"]
        assert units.columns == list(TEXT_UNITS)
        assert units["entity_ids"].to_list() == [["e1", "e2"], ["e1", "e3"], ["e1", "e3", "e4"]]
        assert units["relationship_ids"].to_list() == [["r1"], ["r2"], ["r3", "r5"]]
        assert units["text"].to_list() == TEXT_UNITS["text"]
        assert written["communities"].equals(tables["communities"])

    def test_writes_into_a_new_directory(self, tmp_path):
        g = ec.Graph().add_edges([("a", "b")], auto_create_nodes=True)
        extra = pd.DataFrame({"community": [0]})
        written = ec.to_graphrag(g, tmp_path / "x" / "y", tables={"communities": extra})
        assert sorted(p.name for p in (tmp_path / "x" / "y").iterdir()) == [
            "communities.parquet",
            "entities.parquet",
            "relationships.parquet",
        ]
        assert isinstance(written["communities"], pl.DataFrame)
        ec.to_graphrag(g, str(tmp_path / "x" / "y"))

    def test_no_files_without_output(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        ec.to_graphrag(ec.Graph().add_node("a"))
        assert list(tmp_path.iterdir()) == []

    def test_empty_graph(self):
        tables = ec.to_graphrag(ec.Graph())
        assert tables["entities"].height == 0 and tables["entities"].columns == list(ENTITIES)
        assert tables["relationships"].schema["text_unit_ids"] == pl.List(pl.String)

    def test_graph_is_unchanged_and_no_step_is_recorded(self, output):
        g, tables = ec.from_graphrag(output, text_units=True)
        before, steps = _state(g), len(g.steps)
        ec.to_graphrag(g, tables=tables)
        assert _state(g) == before and len(g.steps) == steps


class TestToGraphragErrors:
    def test_not_a_graph(self):
        with pytest.raises(TypeError, match="graph must be a Graph; got dict"):
            ec.to_graphrag({})

    @pytest.mark.parametrize("name", ["entities", "relationships"])
    def test_tables_made_from_the_graph(self, name):
        with pytest.raises(ValueError, match=f"can't have an '{name}' table"):
            ec.to_graphrag(ec.Graph(), tables={name: pl.DataFrame()})

    @pytest.mark.parametrize("name", ["", ".", "..", "a/b", "../c", 3])
    def test_names_that_arent_file_names(self, name):
        with pytest.raises(ValueError, match="table names must be file names"):
            ec.to_graphrag(ec.Graph(), tables={name: pl.DataFrame()})

    def test_a_table_that_isnt_a_dataframe(self):
        with pytest.raises(TypeError, match="the communities table must be a Polars or pandas"):
            ec.to_graphrag(ec.Graph(), tables={"communities": {"a": [1]}})

    def test_text_units_twice(self):
        g = ec.Graph().add_node("t1", type="TextUnit")
        with pytest.raises(ValueError, match="only one can be written"):
            ec.to_graphrag(g, tables={"text_units": pl.DataFrame({"id": ["t1"]})})

    def test_a_text_units_table_without_ids(self):
        with pytest.raises(ValueError, match="the text_units table has no 'id' column"):
            ec.to_graphrag(ec.Graph(), tables={"text_units": pl.DataFrame({"text": ["x"]})})

    def test_shared_file_ids(self):
        g = ec.Graph().add_node("a", file_id="e1").add_node("b", file_id="e1")
        with pytest.raises(ValueError, match="two entities have the id 'e1'"):
            ec.to_graphrag(g)
        g = ec.Graph().add_nodes(["a", "b"])
        g.add_edges([("a", "b", {"file_id": "r"}), ("b", "a", {"file_id": "r"})])
        with pytest.raises(ValueError, match="two relationships have the id 'r'"):
            ec.to_graphrag(g)

    def test_nothing_is_written_after_an_error(self, tmp_path):
        g = ec.Graph().add_node("a", file_id="e1").add_node("b", file_id="e1")
        with pytest.raises(ValueError):
            ec.to_graphrag(g, tmp_path / "out")
        assert not (tmp_path / "out").exists()


def _plain(value):
    """A pandas cell (lists come back as NumPy arrays) as a plain comparable value."""
    if hasattr(value, "tolist"):
        return repr(value.tolist())
    return repr(value)


NAMES = st.sampled_from(["A", "B", "C", "D", "E"])


class TestAgainstBruteForce:
    @settings(max_examples=150, deadline=None)
    @given(
        n=st.integers(1, 5),
        data=st.data(),
        directed=st.booleans(),
    )
    def test_degrees_and_round_trip(self, n, data, directed):
        titles = ["A", "B", "C", "D", "E"][:n]
        pairs = data.draw(st.lists(st.tuples(st.sampled_from(titles), st.sampled_from(titles))))
        weights = data.draw(
            st.lists(st.none() | st.floats(0, 10), min_size=len(pairs), max_size=len(pairs))
        )
        g = ec.Graph(directed=directed, weighted=True).add_nodes(titles)
        g.add_edges([(a, b) if w is None else (a, b, w) for (a, b), w in zip(pairs, weights)])
        tables = ec.to_graphrag(g)

        partners = {t: set() for t in titles}
        for a, b in pairs:
            partners[a].add((a, b) if a <= b else (b, a))
            partners[b].add((a, b) if a <= b else (b, a))
        degree = {t: sum(2 if a == b else 1 for a, b in partners[t]) for t in titles}
        assert dict(tables["entities"].select("title", "degree").rows()) == degree
        assert tables["relationships"]["combined_degree"].to_list() == [
            degree[a] + degree[b] for a, b in pairs
        ]
        assert tables["relationships"]["weight"].to_list() == [
            1.0 if w is None else w for w in weights
        ]

        again, rest = ec.from_graphrag(tables, directed=directed)
        assert rest == {}
        assert [(s, t) for s, t, _, _ in _state(again)[1]] == pairs
        written = ec.to_graphrag(again)
        for name in ("entities", "relationships"):
            assert written[name].equals(tables[name])
