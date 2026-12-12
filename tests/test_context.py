"""Tests for Graph.to_context() and the Context it returns."""

import copy
import json
import math
import pickle

import edgecase as ec
import pytest
from edgecase.context import estimate_tokens
from hypothesis import given, settings
from hypothesis import strategies as st


def _carol():
    g = ec.Graph(directed=True).add_nodes(
        [
            ("Scrooge", {"description": "A miser", "type": "Person"}),
            ("Bob Cratchit", {"description": "A clerk", "type": "Person"}),
            ("Tiny Tim", {"description": "Bob's son", "type": "Person"}),
            ("Marley", {"description": "A ghost", "type": "Ghost"}),
        ]
    )
    g.add_edges(
        [
            ("Bob Cratchit", "Scrooge", {"rel": "WORKS_FOR", "wage": 15}),
            ("Tiny Tim", "Bob Cratchit", {"rel": "SON_OF"}),
            ("Marley", "Scrooge", {"rel": "HAUNTS", "description": "Warns him"}),
        ]
    )
    return g


def _ids(g, *labels):
    return [g.get_node(label).id for label in labels]


def _state(g):
    nodes = [(g.get_node(i).label, g.get_node(i).attributes) for i in sorted(g.get_node_ids())]
    edges = [
        (e.source, e.target, e.weight, e.attributes)
        for e in map(g.get_edge, sorted(g.get_edge_ids()))
    ]
    return nodes, edges


class TestTables:
    def test_graphrag_layout(self):
        assert _carol().to_context() == (
            "-----Entities-----\n"
            "id|entity|description|number of relationships\n"
            "1|Scrooge|A miser|2\n"
            "2|Bob Cratchit|A clerk|2\n"
            "3|Tiny Tim|Bob's son|1\n"
            "4|Marley|A ghost|1\n"
            "\n"
            "-----Relationships-----\n"
            "id|source|target|description|weight\n"
            "1|Bob Cratchit|Scrooge||1.0\n"
            "2|Tiny Tim|Bob Cratchit||1.0\n"
            "3|Marley|Scrooge|Warns him|1.0"
        )

    def test_attributes_are_columns_after_graphrags(self):
        text = _carol().to_context(node_attrs=["type"], edge_attrs=["rel", "wage"])
        lines = text.split("\n")
        assert lines[1] == "id|entity|description|number of relationships|type"
        assert lines[2] == "1|Scrooge|A miser|2|Person"
        assert lines[8] == "id|source|target|description|weight|rel|wage"
        assert lines[9] == "1|Bob Cratchit|Scrooge||1.0|WORKS_FOR|15"
        assert lines[10] == "2|Tiny Tim|Bob Cratchit||1.0|SON_OF|"

    def test_a_name_is_enough(self):
        g = _carol()
        assert g.to_context(node_attrs="type") == g.to_context(node_attrs=["type"])

    def test_a_column_isnt_repeated(self):
        g = _carol()
        assert g.to_context(
            node_attrs=["description", "type", "type"], edge_attrs=["description", "weight"]
        ) == g.to_context(node_attrs="type")

    def test_no_relationships_section_without_edges(self):
        g = ec.Graph().add_nodes([("A", {"description": "x"}), "B"])
        assert g.to_context() == (
            "-----Entities-----\nid|entity|description|number of relationships\n1|A|x|0\n2|B||0"
        )

    def test_weights(self):
        g = ec.Graph(weighted=True).add_nodes(["A", "B", "C"])
        g.add_edge("A", "B", weight=2.5).add_edge("B", "C", weight=3)
        lines = g.to_context().split("\n")
        assert lines[-2:] == ["1|A|B||2.5", "2|B|C||3.0"]

    def test_a_weight_attribute_is_the_weight(self):
        g = ec.Graph().add_nodes(["A", "B"])
        g.add_edge("A", "B", weight=4)
        assert g.to_context().split("\n")[-1] == "1|A|B||4.0"

    def test_values_on_one_line(self):
        g = ec.Graph().add_nodes(
            [
                ("A", {"description": ["First", "second\nline", None]}),
                ("B", {"description": "a|b", "n": None, "t": (1, 2.5)}),
            ]
        )
        lines = g.to_context(node_attrs=["n", "t"]).split("\n")
        assert lines[2] == "1|A|First; second line|0||"
        # GraphRAG doesn't escape the delimiter, and nor does this
        assert lines[3] == "2|B|a|b|0||1; 2.5"

    def test_merged_descriptions(self):
        g = ec.Graph().add_nodes(
            [("Scrooge", {"description": "A miser"}), ("Ebenezer", {"description": "Kind"})]
        )
        g.merge_nodes(["Scrooge", "Ebenezer"], combine={"description": "append"})
        assert g.to_context().split("\n")[2] == "1|Scrooge|A miser; Kind|0"

    def test_unlabeled_nodes_go_by_id(self):
        g = ec.Graph().add_node().add_node()
        g.add_edge(1, 2)
        assert g.to_context().split("\n")[2:] == [
            "1|1||1",
            "2|2||1",
            "",
            "-----Relationships-----",
            "id|source|target|description|weight",
            "1|1|2||1.0",
        ]

    def test_empty_graph(self):
        context = ec.Graph().to_context(max_tokens=0)
        assert context == "" and context.node_ids == [] and context.edge_ids == []
        assert context.tokens == 0 and not context.truncated


class TestRanking:
    def test_degree_counts_a_pair_once_and_a_self_loop_twice(self):
        g = ec.Graph(directed=True).add_nodes(["A", "B", "C"])
        g.add_edges([("A", "B"), ("B", "A"), ("A", "B"), ("C", "C")])
        assert g.to_context().split("\n")[2:5] == ["3|C||2", "1|A||1", "2|B||1"]

    def test_ties_go_by_id(self):
        g = ec.Graph().add_nodes(["D", "C", "B", "A"])
        g.add_edges([("A", "B"), ("C", "D")])
        assert g.to_context().node_ids == sorted(g.get_node_ids())

    def test_edges_by_the_sum_of_their_ends_ranks(self):
        # A star at H, with a tail from one of its leaves
        g = ec.Graph().add_nodes(["H", "L1", "L2", "L3", "T"])
        g.add_edges([("L3", "T"), ("H", "L1"), ("H", "L2"), ("H", "L3")])
        context = g.to_context()
        ends = [g.get_node_ids_by_edge_id(e) for e in context.edge_ids]
        h, l1, l2, l3, t = _ids(g, "H", "L1", "L2", "L3", "T")
        # H-L3 has 3 + 2, H-L1 and H-L2 have 3 + 1 (tied, by ID), and L3-T has 2 + 1
        assert ends == [(h, l3), (h, l1), (h, l2), (l3, t)]

    def test_by_an_attribute(self):
        g = ec.Graph().add_nodes(
            [("A", {"score": 0.5}), ("B", {"score": 2}), ("C", {}), ("D", {"score": 1.0})]
        )
        g.add_edges([("A", "B"), ("C", "D"), ("B", "D")])
        context = g.to_context(rank_by="score")
        assert context.node_ids == _ids(g, "B", "D", "A", "C")
        lines = context.split("\n")
        assert lines[1] == "id|entity|description|score"
        assert lines[2:6] == ["2|B||2", "4|D||1.0", "1|A||0.5", "3|C||"]
        # B-D has 3, A-B 2.5, and C-D 1, its missing rank counting as 0
        ends = [g.get_node_ids_by_edge_id(e) for e in context.edge_ids]
        assert ends == [
            tuple(_ids(g, "B", "D")),
            tuple(_ids(g, "A", "B")),
            tuple(_ids(g, "C", "D")),
        ]

    def test_by_pagerank(self):
        g = ec.karate_club()
        g.pagerank()
        scores = g.get_node_attrs("pagerank")
        context = g.to_context(rank_by="pagerank", max_tokens=200)
        expected = sorted(scores, key=lambda n: (-scores[n], n))
        assert context.node_ids == expected[: len(context.node_ids)]

    def test_nan_ranks_last(self):
        g = ec.Graph().add_nodes([("A", {"s": math.nan}), ("B", {"s": 1})])
        assert g.to_context(rank_by="s").node_ids == _ids(g, "B", "A")

    def test_the_rank_attribute_isnt_repeated(self):
        g = ec.Graph().add_nodes([("A", {"s": 1})])
        assert g.to_context(rank_by="s", node_attrs="s") == g.to_context(rank_by="s")

    @pytest.mark.parametrize("rank_by", ["missing", "name"])
    def test_rank_by_must_name_numbers(self, rank_by):
        g = ec.Graph().add_nodes([("A", {"name": "x"})])
        with pytest.raises(ValueError, match="rank_by="):
            g.to_context(rank_by=rank_by)

    def test_rank_by_must_be_a_string(self):
        with pytest.raises(TypeError, match="rank_by="):
            _carol().to_context(rank_by=None)


class TestOtherFormats:
    def test_markdown(self):
        g = ec.Graph().add_nodes([("A", {"description": "x|y"}), "B"])
        g.add_edge("A", "B")
        assert g.to_context("markdown") == (
            "## Entities\n"
            "\n"
            "| id | entity | description | number of relationships |\n"
            "|---|---|---|---|\n"
            "| 1 | A | x\\|y | 1 |\n"
            "| 2 | B |  | 1 |\n"
            "\n"
            "## Relationships\n"
            "\n"
            "| id | source | target | description | weight |\n"
            "|---|---|---|---|---|\n"
            "| 1 | A | B |  | 1.0 |"
        )

    def test_json(self):
        g = _carol()
        g.set_node_attrs("aliases", {"Scrooge": ["Ebenezer"]})
        data = json.loads(g.to_context("json", node_attrs=["aliases"], edge_attrs="wage"))
        assert list(data) == ["entities", "relationships"]
        assert data["entities"][0] == {
            "id": 1,
            "entity": "Scrooge",
            "description": "A miser",
            "number of relationships": 2,
            "aliases": ["Ebenezer"],
        }
        assert data["entities"][1]["aliases"] is None
        assert data["relationships"][0] == {
            "id": 1,
            "source": "Bob Cratchit",
            "target": "Scrooge",
            "description": None,
            "weight": 1.0,
            "wage": 15,
        }

    def test_json_writes_other_values_as_text(self):
        import datetime

        g = ec.Graph().add_nodes([("A", {"when": datetime.date(1843, 12, 19)})])
        data = json.loads(g.to_context("json", node_attrs="when"))
        assert data["entities"][0]["when"] == "1843-12-19"

    def test_triples(self):
        assert _carol().to_context("triples") == (
            "(Bob Cratchit, WORKS_FOR, Scrooge)\n"
            "(Tiny Tim, SON_OF, Bob Cratchit)\n"
            "(Marley, HAUNTS, Scrooge)"
        )

    def test_triples_with_attributes(self):
        text = _carol().to_context(
            "triples", node_attrs=["type"], edge_attrs=["wage", "weight", "rel"]
        )
        assert text.split("\n") == [
            "(Scrooge, type, Person)",
            "(Bob Cratchit, type, Person)",
            "(Tiny Tim, type, Person)",
            "(Marley, type, Ghost)",
            "(Bob Cratchit, WORKS_FOR, Scrooge) {wage: 15, weight: 1.0}",
            "(Tiny Tim, SON_OF, Bob Cratchit) {weight: 1.0}",
            "(Marley, HAUNTS, Scrooge) {weight: 1.0}",
        ]

    def test_triples_descriptions_are_asked_for(self):
        text = _carol().to_context("triples", node_attrs="description", edge_attrs="description")
        assert "(Marley, description, A ghost)" in text
        assert "(Marley, HAUNTS, Scrooge) {description: Warns him}" in text

    def test_an_edge_without_a_type(self):
        g = ec.Graph().add_nodes(["A", "B"])
        g.add_edge("A", "B")
        assert g.to_context("triples") == "(A, related to, B)"

    @pytest.mark.parametrize("format", ["tables", "markdown", "json", "triples"])
    def test_every_format_keeps_to_the_budget(self, format):
        g = ec.les_miserables()
        context = g.to_context(format, max_tokens=250)
        assert context.tokens <= 250 and context.truncated
        assert context.tokens == estimate_tokens(context)
        assert 0 < len(context.node_ids) < g.count_nodes()


def _reference_tables(g, k):
    """The tables for the top `k` nodes, written out here from GraphRAG's layout."""
    ids = sorted(g.get_node_ids(limit=None))
    edges = [g.get_edge(e) for e in sorted(g.get_edge_ids(limit=None))]
    degree = dict.fromkeys(ids, 0)
    for a, b in {tuple(sorted((e.source, e.target))) for e in edges}:
        degree[a] += 1
        degree[b] += 1
    top = sorted(ids, key=lambda n: (-degree[n], n))[:k]
    if not top:
        return "", [], []
    label = {n: g.get_node(n).label or str(n) for n in ids}
    lines = ["-----Entities-----", "id|entity|description|number of relationships"]
    for n in top:
        lines.append(
            f"{n}|{label[n]}|{g.get_node(n).attributes.get('description', '')}|{degree[n]}"
        )
    kept = [e for e in edges if e.source in top and e.target in top]
    kept.sort(key=lambda e: (-(degree[e.source] + degree[e.target]), e.id))
    if kept:
        lines += ["", "-----Relationships-----", "id|source|target|description|weight"]
        for e in kept:
            weight = float(e.weight) if e.weight is not None else 1.0
            lines.append(f"{e.id}|{label[e.source]}|{label[e.target]}||{weight}")
    return "\n".join(lines), top, [e.id for e in kept]


@st.composite
def _graphs(draw):
    n = draw(st.integers(0, 9))
    g = ec.Graph(directed=draw(st.booleans()))
    words = st.text("abcdefgh ", min_size=1, max_size=12)
    for i in range(n):
        g.add_node(f"n{i}", description=draw(words))
    if n:
        pairs = draw(st.lists(st.tuples(st.integers(0, n - 1), st.integers(0, n - 1)), max_size=20))
        for a, b in pairs:
            g.add_edge(f"n{a}", f"n{b}")
    return g


class TestBudget:
    @settings(max_examples=150, deadline=None)
    @given(_graphs(), st.integers(0, 400))
    def test_the_top_nodes_that_fit_and_the_edges_among_them(self, g, budget):
        context = g.to_context(max_tokens=budget)
        n = g.count_nodes()
        assert context.tokens == estimate_tokens(context) <= budget
        k = len(context.node_ids)
        text, top, kept = _reference_tables(g, k)
        assert context == text
        assert context.node_ids == top and context.edge_ids == kept
        assert context.truncated == (k < n)
        # One more node wouldn't have fit
        if k < n:
            assert estimate_tokens(_reference_tables(g, k + 1)[0]) > budget

    @settings(max_examples=60, deadline=None)
    @given(_graphs(), st.integers(0, 300), st.sampled_from(["markdown", "json", "triples"]))
    def test_never_an_edge_without_its_ends(self, g, budget, format):
        context = g.to_context(format, max_tokens=budget)
        assert context.tokens <= budget
        kept = set(context.node_ids)
        for edge_id in context.edge_ids:
            assert set(g.get_node_ids_by_edge_id(edge_id)) <= kept
        # Every edge among the nodes kept is there
        among = [e for e in g.get_edge_ids(limit=None) if set(g.get_node_ids_by_edge_id(e)) <= kept]
        assert sorted(context.edge_ids) == sorted(among)

    def test_a_budget_the_text_just_fits(self):
        g = _carol()
        whole = g.to_context()
        fits = g.to_context(max_tokens=whole.tokens)
        assert fits == whole and not fits.truncated
        less = g.to_context(max_tokens=whole.tokens - 1)
        assert less.truncated and len(less.node_ids) == 3

    def test_a_budget_too_small_for_one_node(self):
        context = _carol().to_context(max_tokens=5)
        assert context == "" and context.node_ids == [] and context.edge_ids == []
        assert context.truncated and context.tokens == 0

    def test_a_small_budget_never_writes_the_whole_graph(self):
        # The search doubles the nodes kept until the text doesn't fit, so the longest text
        # written is about twice the one returned
        g = ec.Graph().add_nodes([f"n{i}" for i in range(2_000)])
        g.add_edges([(f"n{i}", f"n{i + 1}") for i in range(1_999)])
        lengths = []

        def count(s):
            lengths.append(len(s))
            return estimate_tokens(s)

        context = g.to_context(max_tokens=100, count_tokens=count)
        assert context.truncated and context.tokens <= 100
        assert max(lengths) < 3 * len(context)

    def test_no_budget_holds_everything(self):
        g = ec.les_miserables()
        context = g.to_context()
        assert not context.truncated
        assert len(context.node_ids) == g.count_nodes()
        assert sorted(context.edge_ids) == sorted(g.get_edge_ids(limit=None))

    def test_count_tokens(self):
        def words(s):
            return len(s.split())

        g = ec.les_miserables()
        context = g.to_context("triples", max_tokens=40, count_tokens=words)
        assert context.tokens == words(context) <= 40

    @pytest.mark.parametrize("bad", [-1, 1.5, True, "10"])
    def test_max_tokens_must_be_a_non_negative_integer(self, bad):
        with pytest.raises(ValueError, match="max_tokens="):
            _carol().to_context(max_tokens=bad)

    def test_count_tokens_must_be_a_function(self):
        with pytest.raises(TypeError, match="count_tokens="):
            _carol().to_context(count_tokens=4)

    def test_count_tokens_must_give_an_integer(self):
        with pytest.raises(TypeError, match="count_tokens="):
            _carol().to_context(count_tokens=lambda s: len(s) / 4)


class TestArguments:
    def test_an_unknown_format(self):
        with pytest.raises(ValueError, match="format="):
            _carol().to_context("csv")

    def test_an_attribute_no_node_has(self):
        with pytest.raises(ValueError, match="no node has an attribute 'colour'"):
            _carol().to_context(node_attrs="colour")

    def test_an_attribute_no_edge_has(self):
        with pytest.raises(ValueError, match="no edge has an attribute 'colour'"):
            _carol().to_context(edge_attrs=["rel", "colour"])

    def test_weight_is_always_an_edge_attribute(self):
        assert "{weight: 1.0}" in _carol().to_context("triples", edge_attrs="weight")

    def test_attribute_names_are_strings(self):
        with pytest.raises(TypeError, match="node_attrs="):
            _carol().to_context(node_attrs=[1])

    def test_the_graph_is_unchanged(self):
        g = _carol()
        before, steps = _state(g), len(g.steps)
        g.to_context(max_tokens=40, node_attrs="type")
        g.to_context("json")
        assert _state(g) == before
        assert len(g.steps) == steps


class TestContext:
    def test_is_a_string(self):
        context = _carol().to_context()
        assert isinstance(context, str) and isinstance(context, ec.Context)
        assert type(context + "!") is str
        assert type(context.upper()) is str
        assert f"{context}" == str(context)

    def test_attributes(self):
        g = _carol()
        context = g.to_context()
        assert context.node_ids == _ids(g, "Scrooge", "Bob Cratchit", "Tiny Tim", "Marley")
        assert context.edge_ids == [1, 2, 3]
        assert context.tokens == estimate_tokens(context)
        assert context.truncated is False

    def test_pickles_and_copies(self):
        context = _carol().to_context(max_tokens=60)
        for copied in (
            pickle.loads(pickle.dumps(context)),
            copy.copy(context),
            copy.deepcopy(context),
        ):
            assert type(copied) is ec.Context and copied == context
            assert copied.node_ids == context.node_ids
            assert copied.edge_ids == context.edge_ids
            assert copied.tokens == context.tokens
            assert copied.truncated == context.truncated

    def test_made_directly(self):
        context = ec.Context("text", [1], [2], 1, True)
        assert context == "text" and context.node_ids == [1] and context.truncated
        assert ec.Context() == "" and ec.Context().node_ids == []
