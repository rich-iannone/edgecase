"""Tests for the script that measures EdgeCase's Cypher against the text2cypher corpus: its
scanner of the features a query uses, the order it ranks them in, and its report. They use
hand-written queries, not the corpus."""

import io
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import cypher_corpus as corpus  # noqa: E402

# a query using each feature, with the features the scanner should find in it
EXAMPLES = [
    ("MATCH (n) RETURN CASE n.x WHEN 1, 2 THEN 'a' END AS c", {"case_when_list"}),
    ("MATCH (n) RETURN CASE n.x WHEN > 1 THEN 'a' WHEN IS NULL THEN 'b' END AS c",
     {"case_when_comparison"}),
    ("MATCH (n) RETURN CASE n.s WHEN STARTS WITH 'a' THEN 1 END AS c", {"case_when_comparison"}),
    ("MATCH (n) RETURN n.a || n.b AS x", {"concat_bars"}),
    ("MATCH (n) WHERE n.x IS :: INTEGER RETURN n", {"type_predicate"}),
    ("MATCH (n) WHERE n.x IS NOT TYPED STRING RETURN n", {"type_predicate"}),
    ("MATCH (n IS Person) RETURN n", {"label_is"}),
    ("MATCH (n WHERE n.x > 1) RETURN n", {"pattern_where"}),
    ("MATCH (a)-[r WHERE r.w > 1]->(b) RETURN r", {"pattern_where"}),
    ("MATCH ((a)-->(b)){1,3} RETURN a", {"path_pattern"}),
    ("MATCH (a) (()-->()-->())+ (b) RETURN a", {"path_pattern"}),
    ("MATCH (a) (()-[r]->() WHERE r.w > 1){1,3} (b) RETURN a", {"path_pattern"}),
    ("MATCH (a)-->((b)-->(c)) RETURN a", {"path_pattern"}),
    ("MATCH p = SHORTEST 1 (a)-[:R]->+(b) RETURN p", {"path_selector"}),
    ("MATCH p = shortestPath((a)-[:R]-(b)) RETURN p", {"shortest_fixed"}),
    ("MATCH (a), (b) RETURN shortestPath((a)-[*]-(b)) AS p", {"shortest_expression"}),
    ("MATCH (n) RETURN n; MATCH (m) RETURN m", {"several_statements"}),
    ("MATCH (n) RETURN n OFFSET 2", {"offset"}),
    ("MATCH (n) RETURN toBoolean(n.x) AS x", {"fn:toBoolean"}),
    ("MATCH (n) RETURN TOBOOLEAN(n.x) AS x", {"fn:toBoolean"}),
    ("MATCH (n) RETURN date.truncate('month', n.a) AS d", {"fn:date.truncate"}),
    ("MATCH (n) RETURN extract(x IN n.xs | x.k) AS ks", {"fn:extract"}),
    ("MATCH (n) RETURN vector_dimension_count(n.v) AS d", {"fn:vector_dimension_count"}),
    ("CALL db.labels() YIELD label RETURN label", {"proc:db.labels"}),
    ("MATCH (n) SET n.x = 1 RETURN n", {"writes"}),
    ("CREATE (n:A {x: 1})", {"writes"}),
    ("MERGE (n:A {x: 1}) ON CREATE SET n.y = 2 RETURN n", {"writes"}),
    ("MATCH (n) DETACH DELETE n", {"writes"}),
    ("MATCH (n) CALL (n) { DELETE n } IN TRANSACTIONS ON ERROR CONTINUE",
     {"writes"}),
    ("LOAD CSV FROM 'f.csv' AS row RETURN row", {"load_csv"}),
    ("MATCH (n) RETURN apoc.text.join(n.xs, ',') AS s", {"plugin:apoc"}),
    ("CALL apoc.meta.schema() YIELD value RETURN value", {"plugin:apoc"}),
    ("CALL gds.pageRank.stream('g') YIELD nodeId RETURN nodeId", {"plugin:gds"}),
    ("SHOW INDEXES", {"admin"}),
    ("EXPLAIN MATCH (n) RETURN n", {"admin"}),
    ("MATCH (n) WHERE n.x != 1 RETURN n", {"invalid:not_equal"}),
    ("MATCH (n) WHERE n.x == 1 RETURN n", {"invalid:double_equal"}),
    (r"MATCH (n) WHERE n.x =~ '.*\d.*' RETURN n", {"invalid:escape"}),
    ("MATCH (a)-[:A:B]->(b) RETURN a", {"invalid:rel_types"}),
    ("MATCH (n $props) RETURN n", {"invalid:pattern_parameter"}),
    ("MATCH p = shortestPath((a)-[*]-(b)-[*]-(c)) RETURN p", {"invalid:shortest_rels"}),
    ("MATCH (n) RETURN n SKIP size(n.xs)", {"invalid:skip_limit_variable"}),
    ("MATCH (n) RETURN n LIMIT n.k + 1", {"invalid:skip_limit_variable"}),
]

# queries EdgeCase's Cypher reads, in which the scanner should find nothing
SUPPORTED = [
    "MATCH (p:Person {born: 1964})-[r:ACTED_IN]->(m:Movie) WHERE m.title STARTS WITH 'The' "
    "RETURN p.name, m.title",
    "MATCH (a)-[:KNOWS*1..3]->(b) RETURN a, b",
    "MATCH (a)-[:KNOWS*]-(b), (b)-[*..2]->(c) RETURN a, c",
    "MATCH p = shortestPath((a)-[*]-(b)) RETURN length(p) AS hops, nodes(p), relationships(p)",
    "MATCH p = allShortestPaths((a)-[:R*0..4]->(b)) RETURN p",
    "MATCH (p:Person)-[:ACTED_IN]->(m) WITH m, count(*) AS n WHERE n > 1 "
    "RETURN m.title ORDER BY n DESC SKIP 1 LIMIT $k",
    "MATCH (n) WHERE n.name =~ 'A.*' AND NOT n:Robot AND n.x IN [1, -2] AND n.y IS NOT NULL "
    "RETURN DISTINCT toLower(n.name) AS name, collect(DISTINCT n.x) AS xs",
    "MATCH (order:Order)-[:ORDERS]->(end:Product) RETURN count(DISTINCT order) AS n, end.name",
    "MATCH (a)-[:A|:B]-(b:X|Y) OPTIONAL MATCH (b)-->(c) RETURN *",
    "MATCH (n {name: 'it\\'s \\n \\u00e9'}) RETURN n",
    "MATCH (n) // a comment\nRETURN n /* and another */",
    "MATCH (n) WHERE exists(n.x) XOR n.y = 2 OR n.z <> 3 RETURN id(n), labels(n), size(n.xs)",
    "MATCH (n)-[r]->(m) RETURN type(r), -n.x AS neg, [n.a, m.b] AS pair, toUpper(m.name)",
    "MATCH (n:`Odd label`) WHERE n.`odd key` ENDS WITH 'x' OR n.s CONTAINS 'y' RETURN n;",
    "MATCH (n) WITH * MATCH (n)<-[:R]-(m) RETURN sum(m.x), avg(m.x), min(m.x), max(m.x)",
    "MATCH (a), (b) WHERE NOT (a)-[:KNOWS]->(b) RETURN a",
    "MATCH (a) WHERE exists((a)<--(:Person)) AND (a)--() RETURN a",
    "MATCH (s) RETURN count { (s)-[:MOD]->() } AS mods, "
    "COLLECT { MATCH (s)-->(t) RETURN t.x } AS xs",
    "MATCH (s) WHERE EXISTS { MATCH (s)-->(t) WHERE t.x = 1 } RETURN s",
    "MATCH (a:A) RETURN a.name AS n UNION ALL MATCH (b:B) RETURN b.name AS n",
    "MATCH (a:A) RETURN a.x AS x, a.y AS y UNION MATCH (b:B) RETURN b.y AS y, b.x AS x",
    "MATCH (s) RETURN COUNT { MATCH (s)-->(t) RETURN t UNION MATCH (s)<--(t) RETURN t } AS n",
    "MATCH (n) RETURN {name: n.name, born: date({year: n.year})} AS m",
    "MATCH (n) WHERE n.at > datetime('2020-01-01T00:00Z') "
    "RETURN duration.between(n.a, n.b).days AS d, duration.inDays(n.a, n.b) AS e",
    "MATCH (m) RETURN m.revenue - m.budget AS profit, m.title + '!' AS t, -m.x ^ 2 % 3 / +1",
    "MATCH (n) RETURN CASE WHEN n.x > 1 THEN 'a' ELSE 'b' END AS c, "
    "CASE n.x WHEN 1 THEN 'a' END AS d",
    "MATCH (n) RETURN n SKIP 1 + 1 LIMIT size([1, 2]) * 2",
    "MATCH (n) RETURN n LIMIT toInteger(date().month)",
    "MATCH (m) UNWIND m.langs AS l RETURN l",
    "UNWIND $rows AS row MATCH (n) WHERE n.id = row.id RETURN n, row['x'] AS x",
    "MATCH (n) WITH collect(n) AS ns UNWIND ns AS m MATCH (m)-->(o) RETURN o",
    "MATCH (n) RETURN [x IN n.xs WHERE x > 1 | x] AS ys, [x IN n.xs] AS zs",
    "MATCH (m) RETURN [(m)-[:IN]->(g) WHERE g:X | g.name] AS genres, "
    "[p = (m)-->() | p] AS paths",
    "MATCH (n) RETURN n.xs[0] AS a, collect(n)[-1] AS b, n.xs[1..3] AS c, n.xs[..3] AS d",
    "MATCH (n) WHERE any(x IN n.xs WHERE x > 1) AND all(x IN n.xs WHERE x < 9) "
    "AND none(x IN n.xs WHERE x = 5) AND single(x IN n.xs WHERE x = 2) RETURN n",
    "MATCH (n) RETURN reduce(s = 0, x IN n.xs | s + x) AS t",
    "CALL { MATCH (n) RETURN n } RETURN n",
    "MATCH (n) CALL (n) { MATCH (n)-->(m) RETURN m } RETURN m",
    "MATCH (n) OPTIONAL CALL { WITH n MATCH (n)-->(m) RETURN m UNION MATCH (m) RETURN m } "
    "RETURN m",
    "MATCH (n) CALL (*) { RETURN n.x AS x } RETURN x",
    "CALL db.schema.visualization()",
    "CALL db.schema.visualization() YIELD nodes RETURN size(nodes) AS n",
    "MATCH (n) RETURN vector.similarity.cosine(n.v, $q) AS a, "
    "vector.similarity.euclidean(n.v, $q) AS b",
    "MATCH (n) RETURN n {.name, .born, x: 1} AS m, n {.*} AS all",
    "MATCH (n:A&B), (m:!A), (o:(A|B)&!C), (p:%) WHERE n:A|B RETURN n",
    "MATCH (a)-[r:!KNOWS]->(b), (a)<-[s]->(b) RETURN r, s",
    "MATCH (n) WITH max(n.x) AS top MATCH (m {x: top}) RETURN m",
    "MATCH (n {xs: [1, 'a', -2, null]}), (m {x: n.x + 1}) RETURN m",
    "MATCH (a)-[:R]->+(b), (a)-[:R]-{2}(c), (a)<-[:R]-*(d) RETURN a",
    "MATCH (a) (()-[:R]->()){1,3} (b) RETURN a",
    "MATCH ((a)-->(b) WHERE a.x > b.x) RETURN a",
    "WITH 1 AS x MATCH (n) RETURN n, x",
    "RETURN 1 AS x",
]


def found(text):
    return set(corpus.features(text)[0])


class TestTokens:
    def test_kinds(self):
        toks = corpus.tokens("MATCH (n {a: 'x'}) RETURN n.b + $p // c\n`q`")
        assert [k for k, _, _ in toks] == [
            "name", "punct", "name", "punct", "name", "punct", "string", "punct", "punct",
            "name", "name", "punct", "name", "punct", "param", "quoted",
        ]

    def test_positions(self):
        assert corpus.tokens("a  <>  1.5") == [
            ("name", "a", 0), ("punct", "<>", 3), ("number", "1.5", 7),
        ]

    def test_ranges_and_operators(self):
        assert [t for _, t, _ in corpus.tokens("[*1..3] != || ::")] == [
            "[", "*", "1", "..", "3", "]", "!=", "||", "::",
        ]

    def test_other(self):
        assert corpus.tokens("a \\ 'open") == [
            ("name", "a", 0), ("other", "\\", 2), ("other", "'", 4), ("name", "open", 5),
        ]

    def test_comments_are_skipped(self):
        assert corpus.tokens("/* a\nb */ x // y") == [("name", "x", 10)]


class TestScanner:
    @pytest.mark.parametrize("text,expected", EXAMPLES)
    def test_finds_the_feature(self, text, expected):
        features, stuck = corpus.features(text)
        assert set(features) == expected
        assert stuck == []

    @pytest.mark.parametrize("text,expected", EXAMPLES)
    def test_edgecase_lacks_it(self, text, expected):
        # when EdgeCase gains one of these, the scanner should stop reporting it
        assert not corpus.run(text)[0]

    @pytest.mark.parametrize("text", SUPPORTED)
    def test_finds_nothing_edgecase_reads(self, text):
        assert corpus.run(text) == (True, "", -1)
        assert corpus.features(text) == ({}, [])

    def test_finds_nothing_in_a_vector_index_query(self):
        # which can't run on an empty graph, with a null query vector
        text = "CALL db.index.vector.queryNodes('v', 5, $q) YIELD node, score RETURN node.x, score"
        assert corpus.features(text) == ({}, [])
        assert "the query vector is null" in corpus.run(text)[1]

    def test_first_position(self):
        text = "MATCH (m) RETURN CASE m.a WHEN 1, 2 THEN 0 WHEN 3, 4 THEN 1 END AS x"
        assert corpus.features(text)[0] == {"case_when_list": text.index(",")}

    def test_positions_of_several(self):
        text = "MATCH (m) RETURN toBoolean(m.x) AS f OFFSET 1"
        assert corpus.features(text)[0] == {
            "offset": text.index("OFFSET"), "fn:toBoolean": text.index("toBoolean"),
        }

    def test_features_inside_subqueries(self):
        text = "MATCH (s) WHERE EXISTS { MATCH (s)-->(t) WHERE toBoolean(t.x) > 1 } RETURN s"
        assert corpus.features(text)[0] == {"fn:toBoolean": text.index("toBoolean")}

    def test_features_inside_patterns(self):
        assert found("MATCH (n {x: toBoolean('1')}) RETURN n") == {"fn:toBoolean"}

    def test_features_inside_call(self):
        text = "MATCH (n) CALL (n) { RETURN toBoolean(n.x) AS f } RETURN f"
        assert corpus.features(text) == ({"fn:toBoolean": text.index("toBoolean")}, [])

    def test_pattern_parameter_in_writes(self):
        # CREATE and MERGE take a parameter for the properties, as MATCH doesn't
        assert found("CREATE (n $props)") == {"writes"}
        assert found("MERGE (n:A {x: 1}) WITH n MATCH (m $p) RETURN m") == {
            "writes", "invalid:pattern_parameter",
        }

    def test_generic_case_conditions_are_expressions(self):
        # a generic CASE's WHEN is a condition; only a simple CASE's can start with a comparison
        assert found("MATCH (n) RETURN CASE WHEN n.x IS NULL THEN 1 "
                     "WHEN n.s STARTS WITH 'a' THEN 2 END AS c") == set()

    def test_label_test_in_a_comprehension(self):
        text = "MATCH (m) RETURN [(m)-->(b) WHERE b:X | toBoolean(b.x)] AS names"
        assert corpus.features(text) == ({"fn:toBoolean": text.index("toBoolean")}, [])

    def test_parenthesized_expression_isnt_a_pattern(self):
        assert found("MATCH (n) WHERE (n.x) = 1 AND (n:A) RETURN n") == set()
        assert found("MATCH (n) RETURN (n.x) - (n.y) AS d") == set()

    def test_supported_escapes(self):
        assert found(r"MATCH (n {s: '\t\b\n\r\f\'\"\\'}) RETURN n") == set()
        assert found(r"MATCH (n {s: 'a\_b'}) RETURN n") == {"invalid:escape"}

    def test_escape_position(self):
        text = r"MATCH (n {s: 'ab\qc'}) RETURN n"
        assert corpus.features(text)[0] == {"invalid:escape": text.index("\\")}

    def test_keywords_as_variables(self):
        assert corpus.features("MATCH (end)<--(order) RETURN end, order.x")[1] == []

    def test_stuck(self):
        features, stuck = corpus.features("MATCH (n) RETURN n AS")
        assert features == {} and stuck == [len("MATCH (n) RETURN n AS")]

    def test_stuck_goes_on_at_the_next_clause(self):
        features, stuck = corpus.features("MATCH (n) WHERE ) UNWIND n.xs AS x RETURN x OFFSET 1")
        assert set(features) == {"offset"} and stuck == [16]

    def test_unclosed_quote_is_stuck(self):
        assert corpus.features("MATCH (n {a: 'x}) RETURN n")[1] != []


class TestFunctionsAndKinds:
    def test_function_key(self):
        assert corpus.function_key("TOBOOLEAN") == "fn:toBoolean"
        assert corpus.function_key("myFunc") == "fn:myFunc"
        assert corpus.function_key("apoc.coll.sum") == "plugin:apoc"
        assert corpus.function_key("GDS.similarity.cosine") == "plugin:gds"

    def test_describe(self):
        assert corpus.describe("fn:toBoolean") == "`toBoolean()`"
        assert corpus.describe("proc:db.labels") == "`CALL db.labels()`"
        assert corpus.describe("offset") == "`OFFSET` (for `SKIP`)"
        assert corpus.describe("writes").startswith("writing")
        assert corpus.describe("invalid:not_equal").startswith("`!=`")

    def test_kind(self):
        assert corpus.kind("fn:toBoolean") == "feature"
        assert corpus.kind("proc:db.labels") == "feature"
        assert corpus.kind("offset") == "feature"
        assert corpus.kind("plugin:apoc") == "out of scope"
        assert corpus.kind("invalid:escape") == "not Cypher"

    def test_every_feature_has_a_description(self):
        for text, expected in EXAMPLES:
            for key in expected:
                assert corpus.describe(key)

    def test_supported_functions_match_edgecase(self):
        from edgecase import cypher

        over_lists = {name.lower() for name in cypher._LIST_PREDICATES} | {"reduce"}
        functions = set(cypher._FUNCTIONS) | cypher._AGGREGATES
        assert corpus.SUPPORTED_FUNCTIONS == functions | over_lists


class TestRun:
    def test_runs(self):
        assert corpus.run("MATCH (n) RETURN n") == (True, "", -1)

    def test_parameters_are_null(self):
        assert corpus.run("MATCH (n) WHERE n.x = $x RETURN n LIMIT $k")[0]

    def test_error_and_position(self):
        text = "MATCH (n)\nRETURN toBoolean(n.x)"
        ok, error, pos = corpus.run(text)
        assert not ok and pos == text.index("toBoolean")
        assert error.startswith("ValueError: Cypher: the function toBoolean() isn't supported")
        assert "line" not in error

    def test_normalize(self):
        assert corpus.normalize("MATCH (n)\\nRETURN n") == "MATCH (n)\nRETURN n"

    def test_generalize(self):
        message = (
            "ValueError: Cypher: the variable `abc` isn't defined; found 'x1' and \"y\" in "
            "toBoolean() at $p, \\d 12"
        )
        assert corpus.generalize(message) == (
            "ValueError: Cypher: the variable `…` isn't defined; found '…' and '…' in …() at "
            "$…, \\… N"
        )

    def test_item_end(self):
        text = "MATCH (m) WITH m, collect(m)[0] AS x, 1 AS y RETURN x"
        pos = text.index("collect")
        assert corpus.item_end(text, pos) == text.index(" AS x") + 1
        assert corpus.item_end(text, text.index("RETURN") + 7) == len(text)
        assert corpus.item_end("f(a, b)", 2) == 3
        assert corpus.item_end("f(a)", 2) == 3

    def test_family(self):
        assert corpus.family("neo4jLabs_synthetic_gpt4o") == "synthetic, by language models"
        assert corpus.family("cyspider_t5base_correct") == "Cy-Spider"
        assert corpus.family("20250307_datacleanup") == "other"


class TestMeasure:
    ROWS = [
        ("MATCH (n) RETURN n", "neo4jLabs_synthetic_gpt4o"),
        ("MATCH (n) RETURN n", "neo4j_crowdsourced"),
        ("MATCH (n)\\nRETURN n", "neo4j_crowdsourced"),
        ("MATCH (n) RETURN toBoolean(n.x) AS f OFFSET 1", "neo4jLabs_functional_cypher"),
        ("MATCH (n) RETURN toBoolean(n.x) AS f", "neo4jLabs_functional_cypher"),
        ("MATCH (n) SET n.x = 1", "neo4j_crowdsourced"),
        ("MATCH (n) WHERE n.x != 1 RETURN n", "neo4j_crowdsourced"),
        ("MATCH (b) WITH b WHERE nope > 4 RETURN b", "neo4j_crowdsourced"),
    ]

    def test_distinct_queries(self):
        results = corpus.measure(self.ROWS)
        assert [r["id"] for r in results] == list(range(7))
        assert results[0]["sources"] == ["neo4jLabs_synthetic_gpt4o", "neo4j_crowdsourced"]
        assert results[0]["runs"] and results[0]["explained"]
        assert results[2]["features"] == {"fn:toBoolean": 17, "offset": 37}
        assert not results[2]["runs"] and results[2]["explained"]
        assert results[6]["features"] == {} and not results[6]["runs"]

    def test_explained(self):
        # the error is at the start of the WITH item, before the function, but in the same item
        [r] = corpus.measure([("MATCH (m) WITH m, nope + toBoolean(m.x) AS x RETURN x", "s")])
        assert r["error_pos"] < r["features"]["fn:toBoolean"] and r["explained"]

    def test_unexplained(self):
        # an error the scanner doesn't see, well before the feature it finds
        [r] = corpus.measure([("MATCH (b) WITH b WHERE nope > 4 RETURN toBoolean(b.x) AS f", "s")])
        assert not r["runs"] and not r["explained"]

    def test_summary(self):
        s = corpus.summarize(corpus.measure(self.ROWS))
        assert (s["total"], s["runs"], s["blocked"], s["out"], s["not_cypher"],
                s["unclassified"]) == (7, 2, 2, 1, 1, 1)
        assert s["order"] == [("fn:toBoolean", 1, 2), ("offset", 1, 1)]
        assert s["together"] == {("fn:toBoolean", "offset"): 1}
        assert s["families"]["crowdsourced"] == [5, 2, 0, 1, 2]

    def test_report(self):
        results = corpus.measure(self.ROWS)
        text = corpus.report(results, len(self.ROWS), "9.9")
        assert "8 rows, 7 distinct queries" in text
        assert "EdgeCase 9.9" in text
        assert "| run | 2 | 28.6% |" in text
        assert "| 1 | `toBoolean()` | 1 | 42.9% | 2 |" in text
        assert "| 2 | `OFFSET` (for `SKIP`) | 1 | 57.1% | 1 |" in text
        assert "| `toBoolean()`; `OFFSET` (for `SKIP`) | 1 |" in text
        assert "| writing (" in text and "| `!=` (Cypher writes `<>`) | not Cypher | 1 |" in text
        assert "False positives (a query that runs, with a feature found): 0" in text
        assert "the variable `…` isn't defined in MATCH" in text
        assert "nope" not in text  # no names from the queries

    def test_report_with_no_sets(self):
        results = corpus.measure([("MATCH (n) RETURN toBoolean(n.x) AS f", "s")])
        text = corpus.report(results, 1, "9.9")
        assert "Of the blocked queries, 0 (0.0%) need more than one feature.\n" in text
        assert "| features | queries |" not in text

    def test_report_with_none_blocked(self):
        results = corpus.measure([("MATCH (n) RETURN n", "s"), ("MATCH (n) SET n.x = 1", "s")])
        text = corpus.report(results, 2, "9.9")
        assert "No query is blocked by a missing feature" in text
        assert "| # | feature |" not in text and "need more than one feature" not in text


class TestGreedy:
    def test_unblocks_most_first(self):
        blocked = [{"a"}, {"a"}, {"b"}, {"a", "b"}, {"c"}]
        assert corpus.greedy(blocked) == [("a", 2, 3), ("b", 2, 2), ("c", 1, 1)]

    def test_when_no_one_feature_unblocks(self):
        # neither alone unblocks a query, so the one most queries need goes first
        blocked = [{"a", "b"}, {"a", "c"}, {"b", "c"}, {"a", "d"}]
        order = corpus.greedy(blocked)
        assert order[0] == ("a", 0, 3)
        assert sum(gain for _, gain, _ in order) == 4

    def test_ties_go_to_the_most_used(self):
        blocked = [{"a"}, {"b"}, {"b", "c"}]
        assert corpus.greedy(blocked)[0] == ("b", 1, 2)

    def test_empty(self):
        assert corpus.greedy([]) == []
        assert corpus.greedy([set()]) == []


class TestSteps:
    def test_download(self, tmp_path, monkeypatch):
        monkeypatch.setattr(corpus, "HERE", tmp_path / "c")
        urls = []

        def urlopen(url, timeout):
            urls.append(url)
            return io.BytesIO(b"parquet " + url.encode())

        monkeypatch.setattr(corpus.urllib.request, "urlopen", urlopen)
        corpus.main(["download"])
        assert urls == [
            corpus.URL.format(revision=corpus.REVISION, split=s) for s in ("train", "test")
        ]
        assert (tmp_path / "c" / "test.parquet").read_bytes().startswith(b"parquet https://")
        assert corpus.REVISION in urls[0]

    def test_measure_and_report(self, tmp_path, monkeypatch):
        import polars as pl

        monkeypatch.setattr(corpus, "HERE", tmp_path)
        monkeypatch.setattr(corpus, "RESULTS", tmp_path / "results.jsonl")
        monkeypatch.setattr(corpus, "REPORT", tmp_path / "report.md")
        rows = TestMeasure.ROWS
        for split, part in [("train", rows[:5]), ("test", rows[5:])]:
            pl.DataFrame(
                {"question": ["q"] * len(part), "cypher": [q for q, _ in part],
                 "data_source": [s for _, s in part]}
            ).write_parquet(tmp_path / f"{split}.parquet")
        corpus.main(["measure"])
        lines = (tmp_path / "results.jsonl").read_text().splitlines()
        assert json.loads(lines[0]) == {"rows": 8, "revision": corpus.REVISION}
        assert len(lines) == 8
        corpus.main(["report"])
        assert "8 rows, 7 distinct queries" in (tmp_path / "report.md").read_text()

    def test_missing_corpus(self, tmp_path, monkeypatch):
        monkeypatch.setattr(corpus, "HERE", tmp_path)
        with pytest.raises(SystemExit, match="train.parquet, test.parquet missing"):
            corpus.main(["measure"])

    def test_missing_results(self, tmp_path, monkeypatch):
        monkeypatch.setattr(corpus, "RESULTS", tmp_path / "results.jsonl")
        with pytest.raises(SystemExit, match="results.jsonl missing"):
            corpus.main(["report"])
