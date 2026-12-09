"""Tests for community_context(), summarize_communities() and retrieve()'s reports=."""

import itertools
import json
import pickle
import threading
import time
import uuid

import edgecase as ec
import pandas as pd
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

CRATCHITS = ["Bob", "Tim", "Martha"]
PARTY = ["Fred", "Topper", "Belle"]
EDGES = [
    ("Tim", "Bob", "SON_OF"),
    ("Martha", "Bob", "DAUGHTER_OF"),
    ("Tim", "Martha", "SIBLING_OF"),
    ("Topper", "Fred", "FRIEND_OF"),
    ("Belle", "Fred", "GUEST_OF"),
    ("Topper", "Belle", "DANCES_WITH"),
    ("Fred", "Bob", "HELPS"),
]
REPORTS = {1: "The Cratchits\nof Camden Town", 2: "Fred's party"}

REPORT_SCHEMA = {
    "id": pl.String,
    "human_readable_id": pl.Int64,
    "community": pl.Int64,
    "level": pl.Int64,
    "parent": pl.Int64,
    "children": pl.List(pl.Int64),
    "title": pl.String,
    "summary": pl.String,
    "full_content": pl.String,
    "rank": pl.Float64,
    "rating_explanation": pl.String,
    "findings": pl.List(pl.Struct({"summary": pl.String, "explanation": pl.String})),
    "full_content_json": pl.String,
    "period": pl.String,
    "size": pl.Int64,
}


def _families():
    """Community 0 of six, split into the Cratchits (1) and Fred's party (2), joined by an
    edge from Fred to Bob."""
    g = ec.Graph().add_nodes(
        [
            (k, {"communities": [0, c], "community": c, "description": f"{k} desc"})
            for k, c in [(k, 1 if k in CRATCHITS else 2) for k in CRATCHITS + PARTY]
        ]
    )
    return g.add_edges([(a, b, {"rel": rel}) for a, b, rel in EDGES])


def _carol():
    """The docstrings' graph: Scrooge's past (community 0), and the Cratchits and Fred's
    household (communities 2 and 3), together community 1."""
    carol = ec.Graph().add_nodes(
        [
            ("Scrooge", {"description": "A miser who scorns Christmas"}),
            ("Marley", {"description": "Scrooge's late partner, in chains"}),
            ("Fezziwig", {"description": "Scrooge's kind old master"}),
            ("Belle", {"description": "The woman Scrooge was to marry"}),
            ("Dick Wilkins", {"description": "Scrooge's fellow apprentice"}),
            ("Bob", {"description": "Scrooge's poorly paid clerk"}),
            ("Mrs. Cratchit", {"description": "Bob's wife"}),
            ("Tiny Tim", {"description": "Bob's youngest son"}),
            ("Fred", {"description": "Scrooge's cheerful nephew"}),
            ("Fred's wife", {"description": "Fred's wife, who laughs at Scrooge"}),
            ("Topper", {"description": "A guest at Fred's party"}),
        ]
    )
    past = ["Scrooge", "Marley", "Fezziwig", "Belle", "Dick Wilkins"]
    carol.add_edges(list(itertools.combinations(past, 2)))
    carol.add_edges(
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
    carol.cmty_leiden_hierarchical(max_cluster_size=5, seed=1)
    return carol


def _labels(g, ids):
    return [g.get_label_from_id(i) for i in ids]


def _state(g):
    nodes = [(g.get_node(i).label, g.get_node(i).attributes) for i in sorted(g.get_node_ids())]
    edges = [
        (e.source, e.target, e.weight, e.attributes)
        for e in map(g.get_edge, sorted(g.get_edge_ids(limit=None)))
    ]
    return nodes, edges


def _names(g, context):
    return sorted(_labels(g, context.node_ids))


# ----------------------------------------------------------------------------------------
# community_context()
# ----------------------------------------------------------------------------------------


class TestCommunityContext:
    def test_whole_community(self):
        g = _families()
        context = g.community_context(1)
        assert context == (
            "-----Entities-----\n"
            "id|entity|description|number of relationships\n"
            "1|Bob|Bob desc|3\n"
            "2|Tim|Tim desc|2\n"
            "3|Martha|Martha desc|2\n"
            "\n"
            "-----Relationships-----\n"
            "id|source|target|description|weight\n"
            "1|Tim|Bob||1.0\n"
            "2|Martha|Bob||1.0\n"
            "3|Tim|Martha||1.0"
        )
        assert context.node_ids == [1, 2, 3] and context.edge_ids == [1, 2, 3]
        assert context.report_ids == [] and not context.truncated

    def test_ranks_count_the_whole_graph(self):
        # Bob has three relationships, one of them with Fred outside the community
        g = _families()
        assert "1|Bob|Bob desc|3" in g.community_context(1)
        assert g.community_context(1).edge_ids == [1, 2, 3]

    def test_the_whole_hierarchy_matches_to_context(self):
        g = _families()
        assert g.community_context(0, max_tokens=None) == g.to_context()
        assert g.community_context(0, max_tokens=None, format="triples") == g.to_context("triples")

    def test_whole_when_it_fits(self):
        g = _families()
        whole = g.community_context(0, max_tokens=None)
        context = g.community_context(0, max_tokens=whole.tokens, reports=REPORTS)
        assert context == whole and context.report_ids == []

    def test_no_budget_ignores_the_reports(self):
        g = _families()
        context = g.community_context(0, max_tokens=None, reports=REPORTS)
        assert context.report_ids == [] and context == g.to_context()

    def test_one_report_stands_in(self):
        g = _families()
        context = g.community_context(0, max_tokens=90, reports=REPORTS)
        assert context == (
            "-----Reports-----\n"
            "id|title|content\n"
            "1|Community 1|The Cratchits of Camden Town\n"
            "\n"
            "-----Entities-----\n"
            "id|entity|description|number of relationships\n"
            "4|Fred|Fred desc|3\n"
            "5|Topper|Topper desc|2\n"
            "6|Belle|Belle desc|2\n"
            "\n"
            "-----Relationships-----\n"
            "id|source|target|description|weight\n"
            "4|Topper|Fred||1.0\n"
            "5|Belle|Fred||1.0\n"
            "6|Topper|Belle||1.0"
        )
        assert context.report_ids == [1] and context.node_ids == [4, 5, 6]
        assert context.edge_ids == [4, 5, 6] and not context.truncated
        assert context.tokens == 81

    def test_both_reports_stand_in(self):
        g = _families()
        context = g.community_context(0, max_tokens=60, reports=REPORTS)
        assert context == (
            "-----Reports-----\n"
            "id|title|content\n"
            "1|Community 1|The Cratchits of Camden Town\n"
            "2|Community 2|Fred's party"
        )
        assert context.report_ids == [1, 2] and context.node_ids == [] and context.edge_ids == []
        assert not context.truncated

    def test_markdown(self):
        g = _families()
        context = g.community_context(0, max_tokens=45, reports=REPORTS, format="markdown")
        assert context == (
            "## Reports\n\n"
            "| id | title | content |\n"
            "|---|---|---|\n"
            "| 1 | Community 1 | The Cratchits of Camden Town |\n"
            "| 2 | Community 2 | Fred's party |"
        )

    def test_markdown_with_entities(self):
        g = _families()
        whole = g.community_context(0, max_tokens=None, format="markdown")
        context = g.community_context(
            0, max_tokens=whole.tokens - 1, reports={1: "The Cratchits"}, format="markdown"
        )
        assert context.startswith(
            "## Reports\n\n| id | title | content |\n|---|---|---|\n"
            "| 1 | Community 1 | The Cratchits |\n\n## Entities\n\n"
        )
        assert context.report_ids == [1] and _names(g, context) == sorted(PARTY)

    def test_json(self):
        g = _families()
        context = g.community_context(0, max_tokens=80, reports=REPORTS, format="json")
        assert json.loads(context) == {
            "reports": [
                {"id": 1, "title": "Community 1", "content": "The Cratchits\nof Camden Town"},
                {"id": 2, "title": "Community 2", "content": "Fred's party"},
            ],
            "entities": [],
            "relationships": [],
        }
        assert list(json.loads(context)) == ["reports", "entities", "relationships"]

    def test_json_without_reports_has_no_reports_key(self):
        g = _families()
        assert list(json.loads(g.community_context(1, format="json"))) == [
            "entities",
            "relationships",
        ]

    def test_triples(self):
        g = _families()
        context = g.community_context(0, max_tokens=30, reports=REPORTS, format="triples")
        assert context == "Community 1: The Cratchits of Camden Town\nCommunity 2: Fred's party"

    def test_triples_with_titles(self):
        g = _families()
        reports = pl.DataFrame(
            {"community": [1, 2], "title": ["Cratchits", "Community 2"], "full_content": ["a", "b"]}
        )
        context = g.community_context(0, max_tokens=12, reports=reports, format="triples")
        assert context == "Community 1, Cratchits: a\nCommunity 2: b"

    def test_triples_with_entities(self):
        g = _families()
        context = g.community_context(0, max_tokens=35, reports=REPORTS, format="triples")
        assert context == (
            "Community 1: The Cratchits of Camden Town\n\n"
            "(Topper, FRIEND_OF, Fred)\n"
            "(Belle, GUEST_OF, Fred)\n"
            "(Topper, DANCES_WITH, Belle)"
        )

    def test_trailing_line_breaks_are_dropped(self):
        g = _families()
        context = g.community_context(0, max_tokens=60, reports={1: "# A\n\nB\n\n", 2: "C"})
        assert "1|Community 1|# A B\n" in context

    def test_the_larger_child_goes_first(self):
        # Fred's party has four members and is numbered after the Cratchits
        g = _families()
        g.add_nodes([("Fan", {"communities": [0, 2]})])
        g.add_edges([("Fan", "Fred")])
        context = g.community_context(0, max_tokens=80, reports=REPORTS)
        assert context.report_ids == [2]
        assert _names(g, context) == sorted(CRATCHITS)

    def test_equal_sizes_go_by_number(self):
        g = _families()
        reports = {2: REPORTS[2], 1: REPORTS[1]}
        assert g.community_context(0, max_tokens=90, reports=reports).report_ids == [1]

    def test_a_child_without_a_report_keeps_its_members(self):
        g = _families()
        context = g.community_context(0, max_tokens=90, reports={2: "Fred's party"})
        assert context.report_ids == [2] and _names(g, context) == sorted(CRATCHITS)

    def test_no_child_report_gives_the_top_members(self):
        g = _families()
        context = g.community_context(0, max_tokens=60, reports={7: "elsewhere"})
        assert context == g.to_context(max_tokens=60)
        assert context.report_ids == [] and context.truncated

    def test_loose_members_stay(self):
        # Scrooge is in community 0 but in neither child
        g = _families()
        g.add_nodes([("Scrooge", {"communities": [0], "description": "A miser"})])
        g.add_edges([("Scrooge", "Fred"), ("Scrooge", "Topper")])
        whole = g.community_context(0, max_tokens=None)
        context = g.community_context(0, max_tokens=whole.tokens - 1, reports=REPORTS)
        assert context.report_ids == [1]
        assert _names(g, context) == sorted(["Scrooge", *PARTY])
        both = g.community_context(0, max_tokens=50, reports=REPORTS)
        assert both.report_ids == [1, 2] and _labels(g, both.node_ids) == ["Scrooge"]

    def test_reports_only_when_too_long_with_them_all(self):
        g = _families()
        reports = {1: "x" * 100, 2: "y" * 100}
        context = g.community_context(0, max_tokens=60, reports=reports)
        assert context.report_ids == [1] and context.node_ids == [] and context.truncated
        assert context.tokens <= 60

    def test_the_top_members_when_no_report_fits(self):
        g = _families()
        reports = {1: "x" * 400, 2: "y" * 400}
        context = g.community_context(0, max_tokens=60, reports=reports)
        assert context == g.to_context(max_tokens=60)
        assert context.report_ids == [] and context.truncated

    def test_reports_on_other_communities_are_ignored(self):
        g = _families()
        assert g.community_context(1, max_tokens=10, reports=REPORTS).report_ids == []

    def test_finest_community_with_a_budget(self):
        g = _families()
        context = g.community_context(1, max_tokens=20)
        assert context == g.community_context(1, max_tokens=None)[: len(context)]
        assert context.truncated and context.tokens <= 20

    def test_count_tokens(self):
        g = _families()
        words = g.community_context(
            0, max_tokens=20, reports=REPORTS, count_tokens=lambda s: len(s.split())
        )
        assert words.tokens == len(words.split()) and words.tokens <= 20

    def test_attrs_and_rank_by(self):
        g = _families()
        g.set_node_attrs("score", {"Tim": 9.0, "Bob": 1.0, "Martha": 5.0})
        context = g.community_context(1, rank_by="score", node_attrs="communities")
        assert _labels(g, context.node_ids) == ["Tim", "Martha", "Bob"]
        assert "id|entity|description|score|communities" in context
        assert "|0; 1" in context

    def test_attrs_held_outside_the_community(self):
        # The names are checked against the whole graph, as to_context() checks them
        g = _families()
        g.set_node_attrs("score", {"Fred": 2.0})
        g.set_edge_attrs("since", {4: 1843})
        context = g.community_context(1, rank_by="score", node_attrs="score", edge_attrs="since")
        assert context.node_ids == [1, 2, 3]
        assert "id|entity|description|score\n" in context
        assert "id|source|target|description|weight|since\n" in context
        with pytest.raises(ValueError, match="no node has an attribute 'age'"):
            g.community_context(1, node_attrs="age")
        with pytest.raises(ValueError, match="no edge has an attribute 'age'"):
            g.community_context(1, edge_attrs="age")
        with pytest.raises(ValueError, match="no node has 'age'"):
            g.community_context(1, rank_by="age")

    def test_self_loops_and_parallel_edges_rank_as_in_the_whole_graph(self):
        g = _families()
        g.add_edges([("Martha", "Martha"), ("Tim", "Bob"), ("Tim", "Fred")])
        context = g.community_context(1)
        assert "3|Martha|Martha desc|4\n1|Bob|Bob desc|3\n2|Tim|Tim desc|3\n" in context
        seen = []
        g.summarize_communities(lambda c: seen.append(c) or "x", levels=1)
        assert seen[0] == context and seen[0].edge_ids == context.edge_ids

    def test_report_ids_survive_pickling(self):
        g = _families()
        context = g.community_context(0, max_tokens=90, reports=REPORTS)
        back = pickle.loads(pickle.dumps(context))
        assert back == context and back.report_ids == [1]
        assert back.node_ids == context.node_ids and back.tokens == context.tokens
        assert isinstance(back, ec.Context)

    def test_graph_is_not_modified(self):
        g = _families()
        before = _state(g)
        g.community_context(0, max_tokens=60, reports=REPORTS)
        assert _state(g) == before

    def test_leiden_hierarchy(self):
        carol = _carol()
        context = carol.community_context(1, max_tokens=120, reports={2: "Cratchits", 3: "Fred"})
        assert context.report_ids == [2]
        assert _names(carol, context) == sorted(["Fred", "Fred's wife", "Topper"])


class TestCommunityContextErrors:
    def test_no_communities(self):
        g = ec.Graph().add_nodes(["a", "b"])
        with pytest.raises(ValueError, match="no node has communities"):
            g.community_context(0)

    def test_flat_community_attribute_is_not_enough(self):
        g = ec.Graph().add_nodes([("a", {"community": 0})])
        with pytest.raises(ValueError, match="no node has communities"):
            g.community_context(0)

    def test_missing_community(self):
        with pytest.raises(ValueError, match="no node is in community 9; .* from 0 to 2"):
            _families().community_context(9)

    @pytest.mark.parametrize("community", [True, 1.0, "1", None])
    def test_community_must_be_an_integer(self, community):
        with pytest.raises(TypeError, match="community must be an integer"):
            _families().community_context(community)

    def test_communities_must_be_integers(self):
        g = ec.Graph().add_nodes([("a", {"communities": [0, "x"]})])
        with pytest.raises(TypeError, match="communities of node 'a' must be integers"):
            g.community_context(0)

    def test_community_at_two_levels(self):
        g = ec.Graph().add_nodes([("a", {"communities": [0, 1]}), ("b", {"communities": [1]})])
        with pytest.raises(ValueError, match="community 1 is at level 1 and at level 0"):
            g.community_context(0)

    def test_community_in_two_parents(self):
        g = ec.Graph().add_nodes([("a", {"communities": [0, 2]}), ("b", {"communities": [1, 2]})])
        with pytest.raises(ValueError, match="community 2 is in community 0 and in community 1"):
            g.community_context(0)

    def test_format_and_budget_are_checked_first(self):
        g = ec.Graph().add_nodes(["a"])
        with pytest.raises(ValueError, match="format"):
            g.community_context(0, format="yaml")
        with pytest.raises(ValueError, match="max_tokens"):
            g.community_context(0, max_tokens=-1)

    def test_reports_type(self):
        with pytest.raises(TypeError, match="reports= must be a table"):
            _families().community_context(0, reports=["a report"])

    def test_reports_columns(self):
        with pytest.raises(ValueError, match="no 'full_content'"):
            _families().community_context(0, reports=pl.DataFrame({"community": [1]}))
        with pytest.raises(ValueError, match="no 'community'"):
            _families().community_context(0, reports=pl.DataFrame({"full_content": ["a"]}))

    def test_reports_duplicates(self):
        reports = pl.DataFrame({"community": [1, 1], "full_content": ["a", "b"]})
        with pytest.raises(ValueError, match="two reports on community 1"):
            _families().community_context(0, reports=reports)

    def test_reports_community_must_be_an_integer(self):
        with pytest.raises(TypeError, match="a community must be an integer"):
            _families().community_context(0, reports={"1": "a"})

    def test_reports_text(self):
        with pytest.raises(TypeError, match="report on community 1 must be text"):
            _families().community_context(0, reports={1: None})


class TestReportsForms:
    def test_polars_table_with_titles(self):
        g = _families()
        reports = pl.DataFrame(
            {"community": [1, 2], "title": ["Cratchits", "Party"], "full_content": ["a", "b"]}
        )
        context = g.community_context(0, max_tokens=20, reports=reports)
        assert "1|Cratchits|a\n2|Party|b" in context

    def test_null_title_is_the_community(self):
        g = _families()
        reports = pl.DataFrame(
            {"community": [1, 2], "title": [None, "Party"], "full_content": ["a", "b"]}
        )
        assert "1|Community 1|a" in g.community_context(0, max_tokens=20, reports=reports)

    def test_pandas_table(self):
        g = _families()
        reports = pd.DataFrame({"community": [1, 2], "full_content": ["a", "b"]})
        assert g.community_context(0, max_tokens=20, reports=reports).report_ids == [1, 2]

    def test_summarize_communities_table(self):
        g = _families()
        table = g.summarize_communities(lambda c: "short", levels=1)
        context = g.community_context(0, max_tokens=20, reports=table)
        assert context == (
            "-----Reports-----\nid|title|content\n1|Community 1|short\n2|Community 2|short"
        )


# ----------------------------------------------------------------------------------------
# summarize_communities()
# ----------------------------------------------------------------------------------------


class TestSummarizeCommunities:
    def test_finest_level_first(self):
        g = _families()
        seen = []

        def summarize(context):
            seen.append(sorted(_labels(g, context.node_ids)))
            return "report"

        g.summarize_communities(summarize)
        assert seen == [sorted(CRATCHITS), sorted(PARTY), sorted(CRATCHITS + PARTY)]

    def test_parents_get_the_childrens_reports(self):
        g = _families()
        seen = {}

        def summarize(context):
            seen[tuple(sorted(_labels(g, context.node_ids)))] = context
            return f"On {len(context.node_ids)} people"

        g.summarize_communities(summarize, max_tokens=70)
        top = seen[()]
        assert top.report_ids == [1, 2]
        assert top == (
            "-----Reports-----\nid|title|content\n1|Community 1|On 3 people\n"
            "2|Community 2|On 3 people"
        )

    def test_str_reports(self):
        g = _families()
        table = g.summarize_communities(lambda c: f"About {len(c.node_ids)}")
        assert dict(table.schema) == REPORT_SCHEMA
        assert table.select("community", "level", "parent", "children", "size").rows() == [
            (0, 0, None, [1, 2], 6),
            (1, 1, 0, [], 3),
            (2, 1, 0, [], 3),
        ]
        row = table.row(1, named=True)
        assert row["title"] == "Community 1"
        assert row["summary"] == row["full_content"] == "About 3"
        assert row["rank"] is None and row["rating_explanation"] is None
        assert row["findings"] == [] and row["period"] is None
        assert row["human_readable_id"] == 1
        assert json.loads(row["full_content_json"]) == {
            "title": "Community 1",
            "summary": "About 3",
            "findings": [],
            "rating": None,
            "rating_explanation": None,
        }

    def test_dict_reports(self):
        g = _families()
        reply = {
            "title": "The Cratchits",
            "summary": "A poor family.",
            "rating": 7,
            "rating_explanation": "Tiny Tim's fate matters.",
            "findings": [
                {"summary": "Bob works hard", "explanation": "He is Scrooge's clerk."},
                {"summary": "Tim is ill", "explanation": "He walks with a crutch."},
            ],
            "date_range": ["1843-12-24", "1843-12-25"],
        }
        table = g.summarize_communities(lambda c: reply, levels=1)
        row = table.row(0, named=True)
        assert row["title"] == "The Cratchits" and row["summary"] == "A poor family."
        assert row["rank"] == 7.0 and row["rating_explanation"] == "Tiny Tim's fate matters."
        assert row["full_content"] == (
            "# The Cratchits\n\nA poor family.\n\n"
            "## Bob works hard\n\nHe is Scrooge's clerk.\n\n"
            "## Tim is ill\n\nHe walks with a crutch."
        )
        assert row["findings"] == reply["findings"]
        assert row["full_content_json"] == json.dumps(
            {
                "title": "The Cratchits",
                "summary": "A poor family.",
                "findings": reply["findings"],
                "rating": 7,
                "rating_explanation": "Tiny Tim's fate matters.",
                "date_range": ["1843-12-24", "1843-12-25"],
            },
            indent=4,
            ensure_ascii=False,
        )

    def test_dict_with_fields_left_out(self):
        g = _families()
        table = g.summarize_communities(lambda c: {}, levels=1)
        row = table.row(0, named=True)
        assert row["title"] == "Community 1" and row["summary"] == ""
        assert row["full_content"] == "# Community 1\n\n\n\n"
        assert row["findings"] == [] and row["rank"] is None

    def test_finding_fields_left_out(self):
        g = _families()
        table = g.summarize_communities(lambda c: {"findings": [{"summary": "s"}]}, levels=1)
        assert table["findings"][0].to_list() == [{"summary": "s", "explanation": ""}]

    def test_ids_are_the_same_each_time(self):
        a = _families().summarize_communities(lambda c: "x")
        b = _families().summarize_communities(lambda c: "y")
        assert a["id"].to_list() == b["id"].to_list()
        assert a["id"][1] == str(uuid.uuid5(uuid.NAMESPACE_URL, "edgecase:community_report:1"))
        assert a["id"].n_unique() == 3

    def test_levels(self):
        g = _families()
        assert g.summarize_communities(lambda c: "x", levels=1)["community"].to_list() == [1, 2]
        assert g.summarize_communities(lambda c: "x", levels=[0])["community"].to_list() == [0]
        assert g.summarize_communities(lambda c: "x", levels=(1, 0, 1)).height == 3

    def test_coarse_level_alone_has_no_child_reports(self):
        g = _families()
        seen = []
        g.summarize_communities(lambda c: seen.append(c) or "x", levels=0, max_tokens=60)
        assert seen[0].report_ids == [] and seen[0].truncated

    def test_threads_match_one_worker(self):
        def summarize(context):
            time.sleep(0.01)
            return {"title": str(context.node_ids), "summary": context}

        one = _families().summarize_communities(summarize, max_tokens=60)
        many = _families().summarize_communities(summarize, max_tokens=60, max_workers=4)
        assert one.equals(many)

    def test_threads_run_at_once(self):
        carol = _carol()
        running, most = 0, 0
        lock = threading.Lock()
        barrier = threading.Barrier(2, timeout=5)

        def summarize(context):
            nonlocal running, most
            with lock:
                running += 1
                most = max(most, running)
            barrier.wait()
            with lock:
                running -= 1
            return "x"

        # Each level has two communities, so two threads meet at the barrier
        carol.summarize_communities(summarize, max_workers=2)
        assert most == 2

    def test_exceptions_propagate(self):
        def summarize(context):
            raise RuntimeError("the model is down")

        for workers in (1, 3):
            with pytest.raises(RuntimeError, match="the model is down"):
                _families().summarize_communities(summarize, max_workers=workers)

    def test_graph_is_not_modified(self):
        g = _families()
        before = _state(g)
        g.summarize_communities(lambda c: "x")
        assert _state(g) == before

    def test_leiden_hierarchy(self):
        carol = _carol()
        table = carol.summarize_communities(lambda c: "x")
        assert table.select("community", "level", "parent", "children", "size").rows() == [
            (0, 0, None, [], 5),
            (1, 0, None, [2, 3], 6),
            (2, 1, 1, [], 3),
            (3, 1, 1, [], 3),
        ]


class TestSummarizeErrors:
    def test_summarize_must_be_callable(self):
        with pytest.raises(TypeError, match="summarize must be a function"):
            _families().summarize_communities("prompt")

    @pytest.mark.parametrize("workers", [0, -1, 1.5, True, "2"])
    def test_max_workers(self, workers):
        with pytest.raises(ValueError, match="max_workers="):
            _families().summarize_communities(lambda c: "x", max_workers=workers)

    def test_levels_type(self):
        with pytest.raises(TypeError, match="levels= must be a level"):
            _families().summarize_communities(lambda c: "x", levels="1")
        with pytest.raises(TypeError, match="levels= must be a level"):
            _families().summarize_communities(lambda c: "x", levels=[1.0])

    def test_missing_level(self):
        with pytest.raises(ValueError, match="no communities at level 2; the levels are 0 to 1"):
            _families().summarize_communities(lambda c: "x", levels=2)

    def test_no_communities(self):
        with pytest.raises(ValueError, match="no node has communities"):
            ec.Graph().add_nodes(["a"]).summarize_communities(lambda c: "x")

    @pytest.mark.parametrize(
        "reply, match",
        [
            (None, "must return a str or a dict"),
            (3, "must return a str or a dict"),
            ({"title": 3}, "whose title isn't text"),
            ({"summary": ["a"]}, "whose summary isn't text"),
            ({"rating_explanation": 1}, "whose rating_explanation isn't text"),
            ({"rating": "high"}, "whose rating isn't a number"),
            ({"findings": "many"}, "whose findings aren't a list"),
            ({"findings": ["a"]}, "a finding that isn't a dict"),
            ({"findings": [{"summary": 1}]}, "whose finding's summary isn't text"),
            ({"findings": [{"explanation": 1}]}, "whose finding's explanation isn't text"),
        ],
    )
    def test_bad_replies(self, reply, match):
        with pytest.raises(TypeError, match=match):
            _families().summarize_communities(lambda c: reply)

    def test_format_is_checked(self):
        with pytest.raises(ValueError, match="format"):
            _families().summarize_communities(lambda c: "x", format="yaml")


# ----------------------------------------------------------------------------------------
# With GraphRAG's tables
# ----------------------------------------------------------------------------------------


class TestGraphRAG:
    def test_to_graphrag_writes_the_reports(self):
        g = _families()
        reports = g.summarize_communities(lambda c: "x")
        tables = ec.to_graphrag(g, tables={"community_reports": reports})
        assert tables["community_reports"].equals(reports)

    def test_reports_from_graphrag(self):
        entities = pl.DataFrame(
            {
                "id": ["e1", "e2", "e3", "e4"],
                "title": ["SCROOGE", "MARLEY", "BOB", "TIM"],
                "description": ["A miser", "A ghost", "A clerk", "A boy"],
            }
        )
        relationships = pl.DataFrame(
            {
                "id": ["r1", "r2", "r3"],
                "source": ["MARLEY", "SCROOGE", "BOB"],
                "target": ["SCROOGE", "BOB", "TIM"],
            }
        )
        communities = pl.DataFrame(
            {
                "community": [0, 1, 2],
                "level": [0, 1, 1],
                "parent": [-1, 0, 0],
                "children": [[1, 2], [], []],
                "entity_ids": [["e1", "e2", "e3", "e4"], ["e1", "e2"], ["e3", "e4"]],
            }
        )
        reports = pl.DataFrame(
            {
                "community": [0, 1, 2],
                "title": ["Christmas Eve", "Marley's warning", "The Cratchits"],
                "full_content": ["# Christmas Eve", "# Marley's warning", "# The Cratchits"],
            }
        )
        graph, tables = ec.from_graphrag(
            {
                "entities": entities,
                "relationships": relationships,
                "communities": communities,
                "community_reports": reports,
            }
        )
        context = graph.community_context(0, max_tokens=30, reports=tables["community_reports"])
        assert context.report_ids == [1, 2]
        assert "1|Marley's warning|# Marley's warning" in context
        found = graph.retrieve(
            "TIM", method="community", level=1, reports=tables["community_reports"]
        )
        assert found.reports["title"].to_list() == ["The Cratchits"]
        assert found.to_context().startswith(
            "-----Reports-----\nid|title|content\n2|The Cratchits|# The Cratchits\n\n"
        )


# ----------------------------------------------------------------------------------------
# retrieve(reports=)
# ----------------------------------------------------------------------------------------


class TestRetrieveReports:
    def test_reports_on_the_seeds_communities(self):
        g = _families()
        found = g.retrieve("Tim", method="community", reports=REPORTS)
        assert dict(found.reports.schema) == {
            "community": pl.Int64,
            "title": pl.String,
            "full_content": pl.String,
            "score": pl.Float64,
        }
        assert found.reports.rows() == [(1, "Community 1", REPORTS[1], 1.0)]
        assert repr(found) == "Retrieval(method='community', 1 seed, 3 nodes, 3 edges, 1 report)"

    def test_best_first(self):
        g = _families()
        found = g.retrieve({"Tim": 0.25, "Fred": 0.75}, method="community", reports=REPORTS)
        assert found.reports.select("community", "score").rows() == [(2, 0.75), (1, 0.25)]
        assert "2 reports" in repr(found)

    def test_ties_go_by_number(self):
        g = _families()
        found = g.retrieve(["Fred", "Tim"], method="community", reports=REPORTS)
        assert found.reports["community"].to_list() == [1, 2]

    def test_communities_without_reports_are_left_out(self):
        g = _families()
        found = g.retrieve(["Tim", "Fred"], method="community", reports={2: "Party"})
        assert found.reports["community"].to_list() == [2]

    def test_no_matching_reports(self):
        g = _families()
        found = g.retrieve("Tim", method="community", reports={9: "elsewhere"})
        assert found.reports.height == 0 and dict(found.reports.schema)["score"] == pl.Float64
        assert "0 reports" in repr(found)

    def test_level(self):
        g = _families()
        found = g.retrieve("Tim", method="community", level=0, reports={0: "All", 1: "Some"})
        assert found.reports.rows() == [(0, "Community 0", "All", 1.0)]

    def test_to_context_writes_the_reports_first(self):
        g = _families()
        found = g.retrieve("Tim", method="community", reports=REPORTS)
        context = found.to_context()
        assert context.startswith(
            "-----Reports-----\nid|title|content\n1|Community 1|The Cratchits of Camden Town\n\n"
            "-----Entities-----\n"
        )
        assert context.report_ids == [1] and context.node_ids == found.nodes["id"].to_list()
        triples = found.to_context("triples")
        assert triples.startswith("Community 1: The Cratchits of Camden Town\n\n(")

    def test_budget_keeps_the_reports_first(self):
        g = _families()
        found = g.retrieve(["Tim", "Fred"], method="community", reports=REPORTS)
        context = found.to_context(max_tokens=26)
        assert context.report_ids == [1, 2] and context.node_ids == [] and context.truncated

    def test_summarize_communities_table(self):
        g = _families()
        table = g.summarize_communities(lambda c: {"title": "T", "summary": "S"})
        found = g.retrieve("Fred", method="community", reports=table)
        assert found.reports.rows() == [(2, "T", "# T\n\nS\n\n", 1.0)]

    def test_no_reports_means_none(self):
        g = _families()
        found = g.retrieve("Tim", method="community")
        assert found.reports is None and "report" not in repr(found)
        assert found.to_context().report_ids == []
        assert g.retrieve("Tim").reports is None

    @pytest.mark.parametrize("method", ["khop", "ppr", "pcst", "paths"])
    def test_other_methods_reject_reports(self, method):
        with pytest.raises(ValueError, match="reports= applies to method='community' only"):
            _families().retrieve("Tim", method=method, reports=REPORTS)

    def test_bad_reports(self):
        with pytest.raises(TypeError, match="reports= must be a table"):
            _families().retrieve("Tim", method="community", reports="report")

    def test_step_records_the_reports(self):
        g = _families()
        g.retrieve("Tim", method="community", reports=REPORTS)
        assert "reports=<2 reports>" in g.steps[-1].code
        g.retrieve("Tim", method="community", reports={1: "a"})
        assert "reports=<1 report>" in g.steps[-1].code


# ----------------------------------------------------------------------------------------
# Invariants
# ----------------------------------------------------------------------------------------


@st.composite
def _hierarchies(draw):
    """A graph whose nodes have a two-level hierarchy of communities, and reports on some."""
    n = draw(st.integers(2, 12))
    edges = draw(
        st.lists(
            st.tuples(st.integers(0, n - 1), st.integers(0, n - 1)),
            max_size=25,
        )
    )
    tops = draw(st.lists(st.integers(0, 2), min_size=n, max_size=n))
    subs = draw(st.lists(st.integers(0, 2), min_size=n, max_size=n))
    g = ec.Graph().add_nodes(
        [
            (
                f"n{i}",
                {"communities": [tops[i], 10 + 3 * tops[i] + subs[i]], "description": "d" * i},
            )
            for i in range(n)
        ]
    )
    if edges:
        g.add_edges([(f"n{a}", f"n{b}") for a, b in edges])
    children = sorted({10 + 3 * t + s for t, s in zip(tops, subs)})
    reported = draw(st.lists(st.sampled_from(children), unique=True))
    reports = {c: "r" * draw(st.integers(0, 60)) for c in reported}
    return g, tops, reports


class TestInvariants:
    @settings(max_examples=150, deadline=None)
    @given(_hierarchies(), st.integers(0, 120), st.sampled_from(["tables", "triples", "json"]))
    def test_context(self, case, budget, format):
        g, tops, reports = case
        members = {}
        for i in g.get_node_ids():
            for c in g.get_node(i).attributes["communities"]:
                members.setdefault(c, set()).add(i)
        community = tops[0]
        context = g.community_context(community, max_tokens=budget, reports=reports, format=format)
        whole = g.community_context(community, max_tokens=None, format=format)
        assert context.tokens <= budget
        if whole.tokens <= budget:
            assert context == whole and context.report_ids == []
        # Reports only on its own children, and none of their members beside them
        children = {c for c in reports if (c - 10) // 3 == community}
        assert set(context.report_ids) <= children
        assert len(set(context.report_ids)) == len(context.report_ids)
        shown = set(context.node_ids)
        assert shown <= members[community]
        for c in context.report_ids:
            assert not shown & members[c]
        for e in map(g.get_edge, context.edge_ids):
            assert e.source in shown and e.target in shown

    @settings(max_examples=60, deadline=None)
    @given(_hierarchies(), st.integers(10, 120))
    def test_summarize(self, case, budget):
        g, _, _ = case
        calls = []

        def summarize(context):
            calls.append(context.report_ids)
            return "x"

        table = g.summarize_communities(summarize, max_tokens=budget)
        communities = {c for i in g.get_node_ids() for c in g.get_node(i).attributes["communities"]}
        assert sorted(table["community"].to_list()) == sorted(communities)
        assert len(calls) == table.height
        # The finest level first, whose contexts hold no reports, and the coarse level's
        # contexts hold reports on the finer only
        fine = {c for c in communities if c >= 10}
        assert all(ids == [] for ids in calls[: len(fine)])
        assert all(set(ids) <= fine for ids in calls)

    @settings(max_examples=100, deadline=None)
    @given(_hierarchies(), st.sampled_from(["tables", "triples", "json", "markdown"]))
    def test_one_community_reads_as_the_whole_graph(self, case, format):
        # community_context() reads only the community's part of the graph, but ranks its
        # members by their relationships in the whole graph, with self-loops and parallel
        # edges, as summarize_communities() does
        g, _, _ = case
        contexts = []
        table = g.summarize_communities(
            lambda c: contexts.append(c) or "x", max_tokens=None, format=format
        )
        for community, context in zip(
            sorted(table["community"].to_list(), key=lambda c: -(c >= 10)), contexts
        ):
            alone = g.community_context(community, max_tokens=None, format=format)
            assert alone == context and alone.node_ids == context.node_ids
            assert alone.edge_ids == context.edge_ids
