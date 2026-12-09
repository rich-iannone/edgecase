"""Tests for find_duplicate_nodes()."""

import itertools
import unicodedata

import edgecase as ec
import polars as pl
import pytest
from edgecase import _core as rust
from hypothesis import given, settings
from hypothesis import strategies as st

COLUMNS = {
    "id_1": pl.Int64,
    "id_2": pl.Int64,
    "label_1": pl.String,
    "label_2": pl.String,
    "score": pl.Float64,
}


def _pairs(df):
    """(label_1, label_2, score) for every row, scores rounded."""
    return [(a, b, round(s, 6)) for a, b, s in df.select("label_1", "label_2", "score").rows()]


def _state(g):
    nodes = [(g.get_node(i).label, g.get_node(i).attributes) for i in sorted(g.get_node_ids())]
    edges = [
        (e.source, e.target, e.weight, e.attributes)
        for e in map(g.get_edge, sorted(g.get_edge_ids()))
    ]
    return nodes, edges


def _carol():
    found = [
        ("Scrooge", "Bob Cratchit", "EMPLOYS"),
        ("scrooge", "Fred", "UNCLE_OF"),
        ("Bob Cratchitt", "Tiny Tim", "FATHER_OF"),
        ("Bob Cratchit", "Mrs. Cratchit", "MARRIED_TO"),
        ("Tiny  Tim", "Mrs. Cratchit", "SON_OF"),
        ("Marley", "Scrooge", "PARTNER_OF"),
    ]
    return ec.Graph(directed=True).upsert_edges(
        [(s, t, 1, {"rel": rel}) for s, t, rel in found], auto_create_nodes=True
    )


def _levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j - 1] + (x != y), prev[j] + 1, cur[j - 1] + 1))
        prev = cur
    return prev[-1]


def _normal(text):
    folded = unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", text).casefold())
    return " ".join(folded.split())


class TestNormalized:
    def test_case_and_whitespace(self):
        g = ec.Graph().add_nodes(["New York", "new  york", " NEW YORK\t", "Boston"])
        assert _pairs(g.find_duplicate_nodes()) == [
            ("New York", "new  york", 1.0),
            ("New York", " NEW YORK\t", 1.0),
            ("new  york", " NEW YORK\t", 1.0),
        ]

    def test_unicode_compatibility_forms_and_case_folding(self):
        # The ligature, full-width letters and the German sharp s all fold
        g = ec.Graph().add_nodes(["ﬁnance", "finance", "ＡＢＣ", "abc", "Straße", "STRASSE"])
        assert _pairs(g.find_duplicate_nodes()) == [
            ("ﬁnance", "finance", 1.0),
            ("ＡＢＣ", "abc", 1.0),
            ("Straße", "STRASSE", 1.0),
        ]

    def test_punctuation_is_kept(self):
        g = ec.Graph().add_nodes(["Mrs. Cratchit", "Mrs Cratchit", "O'Brien", "OBrien"])
        assert g.find_duplicate_nodes().height == 0

    def test_columns_and_ids(self):
        g = ec.Graph().add_nodes(["B", "a", "A"])
        df = g.find_duplicate_nodes()
        assert df.schema == pl.Schema(COLUMNS)
        assert df.rows() == [(2, 3, "a", "A", 1.0)]

    def test_no_pairs_has_the_schema(self):
        for g in (ec.Graph(), ec.Graph().add_nodes(["A", "B"])):
            for method in ("normalized", "fuzzy"):
                df = g.find_duplicate_nodes(method)
                assert df.height == 0
                assert df.schema == pl.Schema(COLUMNS)

    def test_empty_and_blank_labels_are_skipped(self):
        g = ec.Graph().add_node(name="").add_node(name="  ").add_node(name="\t")
        g.add_node()
        assert g.find_duplicate_nodes(by="name").height == 0
        assert g.find_duplicate_nodes("fuzzy", by="name", threshold=0.1).height == 0


class TestFuzzy:
    def test_scores(self):
        g = ec.Graph().add_nodes(["Scrooge", "Scroge", "Ebenezer Scrooge", "Marley"])
        assert _pairs(g.find_duplicate_nodes("fuzzy", threshold=0.8)) == [
            ("Scrooge", "Scroge", round(1 - 1 / 7, 6))
        ]

    def test_scores_use_the_normalized_labels(self):
        g = ec.Graph().add_nodes(["Bob  Cratchit", "bob cratchitt"])
        assert _pairs(g.find_duplicate_nodes("fuzzy")) == [
            ("Bob  Cratchit", "bob cratchitt", round(1 - 1 / 13, 6))
        ]

    def test_exact_threshold_is_included(self):
        # Two edits in ten characters scores exactly 0.8
        g = ec.Graph().add_nodes(["abcdefghij", "abcdefghXY"])
        assert _pairs(g.find_duplicate_nodes("fuzzy", threshold=0.8)) == [
            ("abcdefghij", "abcdefghXY", 0.8)
        ]
        assert g.find_duplicate_nodes("fuzzy", threshold=0.81).height == 0

    def test_default_threshold(self):
        # 0.85 allows one edit from 7 characters, two from 14, and none below 7
        g = ec.Graph().add_nodes(
            [
                "abcdef",
                "abcdeX",
                "ghijklm",
                "ghijklX",
                "1234567890abc",
                "1234567890aXY",
                "nopqrstuvwxyz1",
                "nopqrstuvwxy23",
            ]
        )
        assert _pairs(g.find_duplicate_nodes("fuzzy")) == [
            ("ghijklm", "ghijklX", round(1 - 1 / 7, 6)),
            ("nopqrstuvwxyz1", "nopqrstuvwxy23", round(1 - 2 / 14, 6)),
        ]

    def test_threshold_one_is_normalized_equality(self):
        g = ec.Graph().add_nodes(["Tiny Tim", "tiny  tim", "Tiny Tom"])
        fuzzy = g.find_duplicate_nodes("fuzzy", threshold=1)
        assert fuzzy.equals(g.find_duplicate_nodes())

    def test_lengths_differ(self):
        g = ec.Graph().add_nodes(["Scrooge", "Scrooges", "Scrooge's"])
        assert _pairs(g.find_duplicate_nodes("fuzzy", threshold=0.75)) == [
            ("Scrooges", "Scrooge's", round(1 - 1 / 9, 6)),
            ("Scrooge", "Scrooges", round(1 - 1 / 8, 6)),
            ("Scrooge", "Scrooge's", round(1 - 2 / 9, 6)),
        ]

    def test_sorted_by_score_then_ids(self):
        g = _carol()
        df = g.find_duplicate_nodes("fuzzy")
        assert _pairs(df) == [
            ("Scrooge", "scrooge", 1.0),
            ("Tiny Tim", "Tiny  Tim", 1.0),
            ("Bob Cratchit", "Bob Cratchitt", round(1 - 1 / 13, 6)),
        ]
        assert df.select("id_1", "id_2").rows() == [(1, 3), (6, 8), (2, 5)]

    def test_rust_rejects_bad_input(self):
        with pytest.raises(ValueError, match="same length"):
            rust.similar_string_pairs(["a"], [0, 0], 0.5)
        with pytest.raises(ValueError, match="greater than 0"):
            rust.similar_string_pairs(["a"], [0], 0.0)


class TestSameType:
    def test_types_are_compared_apart(self):
        g = ec.Graph().add_nodes(["Paris"], type="CITY")
        g.add_nodes(["paris"], type="PERSON")
        g.add_nodes(["PARIS"], type="CITY")
        assert _pairs(g.find_duplicate_nodes()) == [("Paris", "PARIS", 1.0)]
        assert len(g.find_duplicate_nodes(same_type=False)) == 3

    def test_untyped_nodes_are_compared_with_each_other(self):
        g = ec.Graph().add_nodes(["Paris", "paris"])
        g.add_nodes(["PARIS"], type="CITY")
        assert _pairs(g.find_duplicate_nodes()) == [("Paris", "paris", 1.0)]

    def test_type_values_of_different_kinds_stay_apart(self):
        g = ec.Graph().add_node("A", type=1).add_node("a", type="1")
        assert g.find_duplicate_nodes().height == 0
        assert g.find_duplicate_nodes("fuzzy", same_type=False).height == 1


class TestBy:
    def test_attribute_columns(self):
        g = ec.Graph().add_nodes(
            [("n1", {"name": "Fred"}), ("n2", {"name": "fred"}), ("n3", {"name": "Fan"})]
        )
        df = g.find_duplicate_nodes(by="name")
        assert df.columns == ["id_1", "id_2", "label_1", "label_2", "name_1", "name_2", "score"]
        assert df.rows() == [(1, 2, "n1", "n2", "Fred", "fred", 1.0)]

    def test_nodes_without_the_attribute_are_skipped(self):
        g = ec.Graph().add_nodes([("n1", {"name": "Fred"}), ("n2", {}), ("n3", {"name": None})])
        g.add_nodes([("Fred", {})])
        assert g.find_duplicate_nodes(by="name").height == 0

    def test_unlabeled_nodes(self):
        g = ec.Graph().add_node(name="Fred").add_node(name="FRED").add_node("x", name="fred")
        df = g.find_duplicate_nodes(by="name")
        assert df.select("label_1", "label_2").rows() == [(None, None), (None, "x"), (None, "x")]
        assert g.find_duplicate_nodes(by="name", groups=True) == [[1, 2, "x"]]

    def test_non_string_raises(self):
        g = ec.Graph().add_nodes([("n1", {"name": "Fred"}), ("n2", {"name": 7})])
        with pytest.raises(TypeError, match="compares strings; node 'n2' has name=7"):
            g.find_duplicate_nodes(by="name")


class TestGroups:
    def test_groups_in_order(self):
        assert _carol().find_duplicate_nodes("fuzzy", groups=True) == [
            ["Scrooge", "scrooge"],
            ["Bob Cratchit", "Bob Cratchitt"],
            ["Tiny Tim", "Tiny  Tim"],
        ]

    def test_pairs_chain(self):
        g = ec.Graph().add_nodes(["abcdefgh", "abcdefghi", "abcdefghij"])
        pairs = g.find_duplicate_nodes("fuzzy", threshold=0.88)
        assert _pairs(pairs) == [
            ("abcdefghi", "abcdefghij", 0.9),
            ("abcdefgh", "abcdefghi", round(1 - 1 / 9, 6)),
        ]
        assert g.find_duplicate_nodes("fuzzy", threshold=0.88, groups=True) == [
            ["abcdefgh", "abcdefghi", "abcdefghij"]
        ]

    def test_no_groups(self):
        assert ec.Graph().add_nodes(["A", "B"]).find_duplicate_nodes(groups=True) == []

    def test_groups_feed_merge_nodes(self):
        g = _carol()
        g.merge_nodes(g.find_duplicate_nodes("fuzzy", groups=True))
        assert sorted(g.get_label_from_id(i) for i in g.get_node_ids()) == [
            "Bob Cratchit",
            "Fred",
            "Marley",
            "Mrs. Cratchit",
            "Scrooge",
            "Tiny Tim",
        ]
        assert g.find_duplicate_nodes("fuzzy").height == 0


class TestErrors:
    @pytest.mark.parametrize(
        "kwargs, error, match",
        [
            ({"method": "semantic"}, ValueError, "'normalized', 'fuzzy' or 'vector'"),
            ({"method": "vector"}, ValueError, "pass by= the attribute"),
            ({"threshold": 0.9}, ValueError, "method='fuzzy' or 'vector' only"),
            ({"method": "fuzzy", "threshold": 0}, ValueError, "greater than 0"),
            ({"method": "fuzzy", "threshold": 1.5}, ValueError, "at most 1"),
            ({"method": "fuzzy", "threshold": "high"}, ValueError, "at most 1"),
            ({"by": 3}, TypeError, "attribute name"),
        ],
    )
    def test_raises(self, kwargs, error, match):
        g = ec.Graph().add_nodes(["A", "a"])
        with pytest.raises(error, match=match):
            g.find_duplicate_nodes(**kwargs)
        assert len(g.steps) == 1


class TestStep:
    def test_graph_is_unchanged(self):
        g = _carol()
        before = _state(g)
        g.find_duplicate_nodes("fuzzy")
        g.find_duplicate_nodes(groups=True)
        assert _state(g) == before

    def test_query_step(self):
        g = _carol()
        g.find_duplicate_nodes("fuzzy", groups=True)
        step = g.steps[-1]
        assert step.kind == "query"
        assert step.method == "find_duplicate_nodes"
        assert step.code == "G.find_duplicate_nodes('fuzzy', groups=True)"
        assert step.narration == "find_duplicate_nodes() found 3 pairs of 6 nodes in 3 groups."
        assert step.delta.node_groups == {
            "Scrooge": 0,
            "scrooge": 0,
            "Bob Cratchit": 1,
            "Bob Cratchitt": 1,
            "Tiny Tim": 2,
            "Tiny  Tim": 2,
        }
        assert sorted(step.delta.nodes_selected) == sorted(step.delta.node_groups)

    def test_code_shows_the_non_default_arguments(self):
        g = ec.Graph().add_nodes([("A", {"name": "x"})])
        g.find_duplicate_nodes()
        assert g.steps[-1].code == "G.find_duplicate_nodes()"
        g.find_duplicate_nodes("fuzzy", threshold=0.85)
        assert g.steps[-1].code == "G.find_duplicate_nodes('fuzzy')"
        g.find_duplicate_nodes("fuzzy", by="name", threshold=0.9, same_type=False, groups=True)
        assert g.steps[-1].code == (
            "G.find_duplicate_nodes('fuzzy', by='name', threshold=0.9, same_type=False, "
            "groups=True)"
        )

    def test_narration(self):
        g = ec.Graph().add_nodes(["A", "a", "B"])
        g.find_duplicate_nodes()
        assert g.steps[-1].narration == "find_duplicate_nodes() found 1 pair of 2 nodes in 1 group."
        h = ec.Graph().add_nodes(["A", "B"])
        h.find_duplicate_nodes()
        assert h.steps[-1].narration == "find_duplicate_nodes() found no duplicates."


# Small alphabets so that collisions are common, with case, spaces and a ligature to normalize
NAMES = st.text(alphabet="abAB ﬁ\t", max_size=7)
TYPES = st.sampled_from([None, "X", "Y"])


def _graph(items):
    g = ec.Graph()
    for name, kind in items:
        g.add_node(name=name, **({} if kind is None else {"type": kind}))
    return g


def _expected(items, same_type, close):
    """Every pair of nodes (by ID) that `close` accepts, compared by brute force."""
    out = {}
    for (i, (a, ka)), (j, (b, kb)) in itertools.combinations(enumerate(items, 1), 2):
        a, b = _normal(a), _normal(b)
        if a and b and (not same_type or ka == kb):
            score = close(a, b)
            if score is not None:
                out[(i, j)] = score
    return out


class TestAgainstBruteForce:
    @settings(max_examples=200, deadline=None)
    @given(
        items=st.lists(st.tuples(NAMES, TYPES), max_size=12),
        threshold=st.sampled_from([0.3, 0.5, 0.6, 0.75, 0.8, 0.85, 0.9, 1.0]),
        same_type=st.booleans(),
    )
    def test_fuzzy(self, items, threshold, same_type):
        def close(a, b):
            score = 1 - _levenshtein(a, b) / max(len(a), len(b))
            return score if score + 1e-9 >= threshold else None

        df = _graph(items).find_duplicate_nodes(
            "fuzzy", by="name", threshold=threshold, same_type=same_type
        )
        found = {(i, j): s for i, j, s in df.select("id_1", "id_2", "score").rows()}
        expected = _expected(items, same_type, close)
        assert found.keys() == expected.keys()
        for key, score in expected.items():
            assert found[key] == pytest.approx(score)
        scores = [(-s, i, j) for i, j, s in df.select("id_1", "id_2", "score").rows()]
        assert scores == sorted(scores)

    @settings(max_examples=200, deadline=None)
    @given(items=st.lists(st.tuples(NAMES, TYPES), max_size=12), same_type=st.booleans())
    def test_normalized_and_groups(self, items, same_type):
        g = _graph(items)
        df = g.find_duplicate_nodes(by="name", same_type=same_type)
        found = set(df.select("id_1", "id_2").rows())
        expected = _expected(items, same_type, lambda a, b: 1.0 if a == b else None)
        assert found == expected.keys()
        assert set(df["score"]) <= {1.0}

        # Normalized pairs are cliques, so the groups are the nodes alike, of two or more
        alike = {}
        for node_id, (name, kind) in enumerate(items, 1):
            if _normal(name):
                alike.setdefault((_normal(name), kind if same_type else None), []).append(node_id)
        groups = sorted(members for members in alike.values() if len(members) > 1)
        assert g.find_duplicate_nodes(by="name", same_type=same_type, groups=True) == groups
