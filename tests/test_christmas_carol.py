"""Tests for the Christmas Carol knowledge graph: the script that extracts it, and the loaders."""

import gzip
import io
import json
import sys
import urllib.error
from pathlib import Path

import edgecase as ec
import pytest
from edgecase import datasets

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import extract_christmas_carol as carol  # noqa: E402

PROMPTS = json.loads(carol.PROMPTS.read_text())


class FakeModel:
    """Answers each call with the next reply, and keeps the conversations it was sent."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.sent = []

    def __call__(self, messages):
        self.sent.append([dict(m) for m in messages])
        return {"text": self.replies.pop(0), "stop": "end_turn", "tokens": [1, 1]}


class TestPrompts:
    def test_graphrags_prompts_verbatim(self):
        assert PROMPTS["extract_graph"].startswith("\n-Goal-\nGiven a text document")
        assert "{entity_types}" in PROMPTS["extract_graph"]
        assert PROMPTS["extract_graph"].endswith(
            "Text: {input_text}\n######################\nOutput:"
        )
        assert PROMPTS["continue"].startswith("MANY entities and relationships were missed")
        assert PROMPTS["loop"].endswith("Please answer with a single letter Y or N.\n")
        assert "{max_length} words" in PROMPTS["summarize_descriptions"]
        assert "Copyright (c) Microsoft Corporation." in PROMPTS["license"]


class TestText:
    BOOK = "\r\n".join(
        [
            "Gutenberg's header",
            "*** START OF THE PROJECT GUTENBERG EBOOK ***",
            "PREFACE",
            "",
            "Not in the story.",
            "",
            *sum(
                (
                    [f"STAVE {n}:  A TITLE", "", f"First of {n}, over", "two lines.", ""]
                    + [f"Second of {n}, a spot--", "say here.", ""]
                    for n in carol.STAVES
                ),
                [],
            ),
            "*** END OF THE PROJECT GUTENBERG EBOOK ***",
            "Gutenberg's footer",
        ]
    )

    def test_the_staves_paragraphs(self):
        staves = carol.staves(self.BOOK)
        assert len(staves) == 5
        assert staves[0] == ["First of I, over two lines.", "Second of I, a spot--say here."]
        assert staves[4][-1] == "Second of V, a spot--say here."

    def test_text_units_hold_whole_paragraphs_within_a_stave(self, monkeypatch):
        monkeypatch.setattr(carol, "MAX_UNIT_TOKENS", 10)
        paragraphs = [["a" * 24, "b" * 16, "c" * 8], ["d" * 60]]
        units = carol.text_units(paragraphs)
        assert units == [
            {"id": "c01", "stave": 1, "text": "a" * 24},
            {"id": "c02", "stave": 1, "text": "b" * 16 + "\n\n" + "c" * 8},
            # A paragraph longer than the limit is a text unit of its own
            {"id": "c03", "stave": 2, "text": "d" * 60},
        ]

    def test_the_committed_text_units(self):
        text = json.loads(carol.TEXT_UNITS.read_text())
        units = text["text_units"]
        assert [u["id"] for u in units] == [f"c{i:02d}" for i in range(1, len(units) + 1)]
        assert [u["stave"] for u in units] == sorted(u["stave"] for u in units)
        assert {u["stave"] for u in units} == {1, 2, 3, 4, 5}
        assert all(carol.estimate_tokens(u["text"]) <= carol.MAX_UNIT_TOKENS for u in units)
        assert units[0]["text"].startswith("MARLEY was dead: to begin with.")
        assert units[-1]["text"].endswith("God bless Us, Every One!")
        assert not any("Gutenberg" in u["text"] for u in units)


class TestParsing:
    def test_graphrags_example(self):
        reply = (
            '("entity"<|>CENTRAL INSTITUTION<|>ORGANIZATION<|>The Central Institution)\n##\n'
            '("entity"<|>Martin Smith<|>person<|>The chair &amp; speaker)\n##\n'
            '("relationship"<|>MARTIN SMITH<|>CENTRAL INSTITUTION<|>Chairs it<|>9)\n'
            "<|COMPLETE|>"
        )
        entities, relationships = carol.parse_reply(reply, "c01")
        assert entities == [
            ("c01", "CENTRAL INSTITUTION", "ORGANIZATION", "The Central Institution"),
            ("c01", "MARTIN SMITH", "PERSON", "The chair & speaker"),
        ]
        assert relationships == [("c01", "MARTIN SMITH", "CENTRAL INSTITUTION", "Chairs it", 9.0)]

    def test_records_on_lines_of_their_own(self):
        reply = '("entity"<|>A<|>PERSON<|>x)\n("entity"<|>B<|>PERSON<|>y)\n<|COMPLETE|>'
        assert [e[1] for e in carol.parse_reply(reply, "c01")[0]] == ["A", "B"]

    def test_a_reply_without_a_delimiter_at_its_end_keeps_its_records(self):
        record = {
            "text_unit_id": "c02",
            "replies": [
                {"text": '("relationship"<|>A<|>B<|>knows<|>3)\n<|COMPLETE|>'},
                {"text": '("entity"<|>C<|>GEO<|>a place)'},
            ],
        }
        entities, relationships = carol.parse_record(record)
        assert entities == [("c02", "C", "GEO", "a place")]
        assert relationships == [("c02", "A", "B", "knows", 3.0)]

    def test_a_strength_that_isnt_a_number_is_one(self):
        reply = '("relationship"<|>A<|>B<|>knows<|>strong)'
        assert carol.parse_reply(reply, "c01")[1][0][-1] == 1.0

    def test_short_and_unknown_records_are_skipped(self):
        reply = '("entity"<|>A<|>PERSON)##("claim"<|>A<|>B<|>C<|>D)##\n##("relationship"<|>A)'
        assert carol.parse_reply(reply, "c01") == ([], [])

    def test_loop_answers_arent_parsed(self):
        record = {
            "text_unit_id": "c01",
            "replies": [{"text": '("entity"<|>A<|>PERSON<|>x)'}, {"text": "Y", "loop": True}],
        }
        assert len(carol.parse_record(record)[0]) == 1


class TestExtracting:
    UNIT = {"id": "c01", "text": "  Marley was dead.  "}

    def test_one_gleaning(self):
        model = FakeModel("first", "second")
        record = carol.extract_unit(model, PROMPTS, self.UNIT, carol.ENTITY_TYPES, 1)
        assert [r["text"] for r in record["replies"]] == ["first", "second"]
        assert len(model.sent) == 2
        prompt = model.sent[0][0]["content"]
        assert "Entity_types: organization,person,geo,event\nText: Marley was dead.\n" in prompt
        assert model.sent[1][1:] == [
            {"role": "assistant", "content": "first"},
            {"role": "user", "content": PROMPTS["continue"]},
        ]

    def test_more_gleanings_stop_at_no(self):
        model = FakeModel("first", "second", "N")
        record = carol.extract_unit(model, PROMPTS, self.UNIT, carol.ENTITY_TYPES, 3)
        assert [r.get("loop", False) for r in record["replies"]] == [False, False, True]
        assert model.sent[2][-1] == {"role": "user", "content": PROMPTS["loop"]}

    def test_a_yes_goes_on_without_the_answer_in_the_conversation(self):
        model = FakeModel("first", "second", "Y", "third")
        carol.extract_unit(model, PROMPTS, self.UNIT, carol.ENTITY_TYPES, 2)
        assert [m["role"] for m in model.sent[3]] == ["user", "assistant", "user"] + [
            "assistant",
            "user",
            "user",
        ]


class TestSummarizing:
    def test_one_call_for_descriptions_that_fit(self):
        model = FakeModel("A miser who changes.")
        replies = carol.summarize(
            model, PROMPTS["summarize_descriptions"], ["SCROOGE"], ["b", "a"], 500, 4000
        )
        assert [r["text"] for r in replies] == ["A miser who changes."]
        prompt = model.sent[0][0]["content"]
        assert 'Entities: "SCROOGE"\nDescription List: ["a", "b"]\n' in prompt
        assert "Limit the final description length to 500 words." in prompt

    def test_a_relationships_key_is_the_pair(self):
        model = FakeModel("done")
        carol.summarize(model, PROMPTS["summarize_descriptions"], ["A", "B"], ["x", "y"], 9, 4000)
        assert 'Entities: ["A", "B"]' in model.sent[0][0]["content"]

    def test_batches_carry_the_summary_on(self):
        prompt = PROMPTS["summarize_descriptions"]
        room = 4000 - carol.estimate_tokens(prompt)
        long = ["x" * (room * 4 // 2 + 40), "y" * (room * 4 // 2 + 40), "z"]
        model = FakeModel("first", "final")
        replies = carol.summarize(model, prompt, ["SCROOGE"], long, 500, 4000)
        assert [r["text"] for r in replies] == ["first", "final"]
        assert json.dumps(sorted(long[:2])) in model.sent[0][0]["content"]
        assert json.dumps(["first", "z"]) in model.sent[1][0]["content"]


class TestModel:
    def model(self, monkeypatch, provider, **settings):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        base = {"provider": provider, "model": "m", "temperature": 0.0, "max_tokens": 8192}
        return carol.Model({**base, **settings})

    def test_anthropic_request(self, monkeypatch):
        url, headers, body = self.model(monkeypatch, "anthropic").request([{"role": "user"}])
        assert url == "https://api.anthropic.com/v1/messages"
        assert headers["x-api-key"] == "a-key" and headers["anthropic-version"] == "2023-06-01"
        assert body == {
            "model": "m",
            "max_tokens": 8192,
            "messages": [{"role": "user"}],
            "temperature": 0.0,
        }

    def test_an_openai_compatible_server_without_a_key(self, monkeypatch):
        model = self.model(
            monkeypatch,
            "openai",
            base_url="http://localhost:11434/v1/",
            max_tokens=None,
            temperature=None,
        )
        url, headers, body = model.request([])
        assert url == "http://localhost:11434/v1/chat/completions"
        assert "Authorization" not in headers
        assert body == {"model": "m", "messages": []}

    def test_replies(self, monkeypatch):
        reply = {
            "content": [{"type": "thinking"}, {"type": "text", "text": "hi"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 2},
        }
        assert self.model(monkeypatch, "anthropic").content(reply) == {
            "text": "hi",
            "stop": "end_turn",
            "tokens": [5, 2],
        }
        reply = {
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2},
        }
        assert self.model(monkeypatch, "openai").content(reply)["tokens"] == [5, 2]

    def test_retries_a_rate_limit(self, monkeypatch):
        model = self.model(monkeypatch, "anthropic")
        calls, waits = [], []

        def urlopen(request, timeout):
            calls.append(json.loads(request.data))
            if len(calls) == 1:
                headers = {"retry-after": "3"}
                raise urllib.error.HTTPError(request.full_url, 429, "slow", headers, io.BytesIO())
            body = {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}
            return io.BytesIO(json.dumps(body).encode())

        monkeypatch.setattr(carol.urllib.request, "urlopen", urlopen)
        monkeypatch.setattr(carol.time, "sleep", waits.append)
        assert model([{"role": "user", "content": "hi"}])["text"] == "ok"
        assert len(calls) == 2 and waits == [3.0]

    def test_a_bad_request_isnt_retried(self, monkeypatch):
        model = self.model(monkeypatch, "anthropic")

        def urlopen(request, timeout):
            raise urllib.error.HTTPError(
                request.full_url, 400, "bad", {}, io.BytesIO(b"no such model")
            )

        monkeypatch.setattr(carol.urllib.request, "urlopen", urlopen)
        with pytest.raises(RuntimeError, match="400 .*no such model"):
            model([])

    def test_anthropic_needs_a_key(self, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        with pytest.raises(SystemExit, match="ANTHROPIC_API_KEY"):
            carol.Model({"provider": "anthropic", "model": "m", "temperature": 0, "max_tokens": 1})


# A small run, with its records, for the steps that read them
UNITS = [
    {"id": "c01", "stave": 1, "text": "Marley was dead."},
    {"id": "c02", "stave": 1, "text": "Scrooge knew he was dead."},
    {"id": "c03", "stave": 2, "text": "Bob Cratchit was his clerk."},
]
REPLIES = {
    "c01": [
        '("entity"<|>MARLEY<|>PERSON<|>Scrooge\'s dead partner)\n##\n'
        '("entity"<|>SCROOGE<|>PERSON<|>A miser)\n##\n'
        '("relationship"<|>MARLEY<|>SCROOGE<|>Partners<|>8)\n<|COMPLETE|>',
        '("entity"<|>LONDON<|>GEO<|>The city)\n<|COMPLETE|>',
    ],
    "c02": [
        '("entity"<|>SCROOGE<|>PERSON<|>Marley\'s executor)\n##\n'
        '("entity"<|>MARLEY<|>ORGANIZATION<|>Scrooge\'s dead partner)\n##\n'
        '("relationship"<|>SCROOGE<|>MARLEY<|>His executor<|>6)\n##\n'
        '("relationship"<|>SCROOGE<|>FEZZIWIG<|>Apprenticed to him<|>4)\n<|COMPLETE|>',
        "<|COMPLETE|>",
    ],
    "c03": [
        '("entity"<|>BOB CRATCHIT<|>PERSON<|>Scrooge\'s clerk)\n##\n'
        '("entity"<|>SCROOGE<|>PERSON<|>Bob\'s employer)\n##\n'
        '("relationship"<|>BOB CRATCHIT<|>SCROOGE<|>Works for him<|>9)\n<|COMPLETE|>',
        "",
    ],
}
SETTINGS = {"provider": "anthropic", "model": "m", "base_url": None, "temperature": 0.0}
EXTRACT = {"entity_types": carol.ENTITY_TYPES, "max_gleanings": carol.MAX_GLEANINGS}


@pytest.fixture
def run(tmp_path, monkeypatch):
    """The script's files in a temporary directory, with the text units and extraction."""
    for name, file in [
        ("TEXT_UNITS", "text_units.json"),
        ("RUN", "run.json"),
        ("EXTRACTION", "extraction.jsonl"),
        ("SUMMARIES", "summaries.jsonl"),
        ("OUTPUT", "christmas_carol.json.gz"),
    ]:
        monkeypatch.setattr(carol, name, tmp_path / file)
    monkeypatch.setattr(datasets, "CHRISTMAS_CAROL_FILE", tmp_path / "christmas_carol.json.gz")
    carol.write_json(
        carol.TEXT_UNITS,
        {"title": "A Christmas Carol", "author": "Charles Dickens", "source": "url"},
    )
    text = json.loads(carol.TEXT_UNITS.read_text())
    carol.write_json(carol.TEXT_UNITS, {**text, "text_units": UNITS})
    carol.check_settings("extract", {**SETTINGS, "max_tokens": 8192}, EXTRACT)
    for unit_id, replies in REPLIES.items():
        carol.append_jsonl(
            carol.EXTRACTION,
            {"text_unit_id": unit_id, "replies": [{"text": t} for t in replies]},
        )
    return tmp_path


def summarize_all(model_reply="Summary of {}"):
    entities, relationships, _ = carol.extraction(UNITS)
    for kind, key, descriptions in carol.to_summarize(entities, relationships):
        carol.append_jsonl(
            carol.SUMMARIES,
            {
                "kind": kind,
                "key": key,
                "descriptions": descriptions,
                "summary": model_reply.format("/".join(key)),
            },
        )
    carol.check_settings("summarize", {**SETTINGS, "max_tokens": 8192}, {})


class TestRun:
    def test_settings_must_stay_the_same(self, run):
        carol.check_settings("extract", {**SETTINGS, "max_tokens": 8192}, EXTRACT)
        with pytest.raises(SystemExit, match="differ in model"):
            carol.check_settings("extract", {**SETTINGS, "model": "n", "max_tokens": 8192}, EXTRACT)

    def test_the_key_isnt_recorded(self, run):
        carol.check_settings("summarize", {**SETTINGS, "api_key_env": "KEY"}, {})
        assert "api_key_env" not in json.loads(carol.RUN.read_text())["summarize"]

    def test_what_is_summarized(self, run):
        entities, relationships, missing = carol.extraction(UNITS)
        assert missing == []
        # Only what has more than one description, sorted as GraphRAG sorts them
        assert carol.to_summarize(entities, relationships) == [
            ("entity", ["SCROOGE"], ["A miser", "Bob's employer", "Marley's executor"]),
            ("relationship", ["MARLEY", "SCROOGE"], ["His executor", "Partners"]),
        ]

    def test_extract_resumes(self, run, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "a-key")
        carol.EXTRACTION.write_text(carol.EXTRACTION.read_text().splitlines()[0] + "\n")
        sent = []

        def model_call(self, messages):
            sent.append(messages[0]["content"])
            return {"text": "<|COMPLETE|>", "stop": "end_turn", "tokens": [1, 1]}

        monkeypatch.setattr(carol.Model, "__call__", model_call)
        carol.main(["extract", "--provider", "anthropic", "--model", "m", "--workers", "1"])
        done = [r["text_unit_id"] for r in carol.read_jsonl(carol.EXTRACTION)]
        assert sorted(done) == ["c01", "c02", "c03"]
        # Two text units, with the prompt and one gleaning each
        assert len(sent) == 4

    def test_build_needs_every_summary(self, run):
        with pytest.raises(SystemExit, match="2 summaries are missing"):
            carol.build()

    def test_a_stale_summary_is_found(self, run):
        summarize_all()
        records = carol.read_jsonl(carol.SUMMARIES)
        records[0]["descriptions"] = ["An older description"]
        carol.SUMMARIES.write_text("".join(json.dumps(r) + "\n" for r in records))
        with pytest.raises(SystemExit, match="1 summaries are missing or out of date"):
            carol.build()

    def test_build_needs_every_text_unit(self, run):
        carol.EXTRACTION.write_text(carol.EXTRACTION.read_text().splitlines()[0] + "\n")
        with pytest.raises(SystemExit, match="2 text units aren't extracted"):
            carol.build()

    def test_build_gives_the_same_bytes(self, run):
        summarize_all()
        carol.main(["build"])
        first = carol.OUTPUT.read_bytes()
        carol.main(["build"])
        assert carol.OUTPUT.read_bytes() == first
        data = json.loads(gzip.decompress(first))
        assert data["run"]["extract"]["model"] == "m"
        assert data["entities"][0] == ["c01", "MARLEY", "PERSON", "Scrooge's dead partner"]


class TestLoaders:
    @pytest.fixture
    def built(self, run):
        summarize_all()
        carol.main(["build"])

    def test_the_graph(self, built):
        g = ec.christmas_carol()
        assert not g.is_directed() and g.is_weighted()
        assert [g.get_node(n).label for n in sorted(g.get_node_ids())] == [
            "MARLEY",
            "SCROOGE",
            "LONDON",
            "BOB CRATCHIT",
        ]
        assert g.get_node("SCROOGE").attributes == {
            "type": "PERSON",
            "description": "Summary of SCROOGE",
            "descriptions": ["A miser", "Marley's executor", "Bob's employer"],
            "text_unit_ids": ["c01", "c02", "c03"],
            "frequency": 3,
        }
        # A single description is its own summary, and a tie in types goes to the first
        marley = g.get_node("MARLEY").attributes
        assert marley["description"] == "Scrooge's dead partner" and marley["type"] == "PERSON"
        assert marley["descriptions"] == ["Scrooge's dead partner"]

    def test_the_edges(self, built):
        g = ec.christmas_carol()
        edges = {
            (g.get_node(e.source).label, g.get_node(e.target).label): e
            for e in map(g.get_edge, g.get_edge_ids())
        }
        # The two directions are one edge, with their weights added; FEZZIWIG isn't an entity
        assert list(edges) == [("MARLEY", "SCROOGE"), ("BOB CRATCHIT", "SCROOGE")]
        partners = edges["MARLEY", "SCROOGE"]
        assert partners.weight == 14.0
        assert partners.attributes == {
            "description": "Summary of MARLEY/SCROOGE",
            "descriptions": ["Partners", "His executor"],
            "text_unit_ids": ["c01", "c02"],
        }
        assert edges["BOB CRATCHIT", "SCROOGE"].attributes["description"] == "Works for him"

    def test_text_units(self, built):
        g = ec.christmas_carol(text_units=True)
        unit = g.get_node("c02")
        assert unit.attributes == {
            "type": "TextUnit",
            "text": "Scrooge knew he was dead.",
            "stave": 1,
        }
        mentioned = sorted(g.get_node(n).label for n in g.get_neighbors(unit.id))
        assert mentioned == ["MARLEY", "SCROOGE"]
        mentions = [
            g.get_edge(e)
            for e in g.get_edge_ids()
            if g.get_edge(e).attributes.get("rel") == "MENTIONS"
        ]
        assert len(mentions) == 3 + 2 + 2

    def test_the_step(self, built):
        assert ec.christmas_carol().steps[0].code.endswith("christmas_carol()")
        g = ec.christmas_carol(text_units=True)
        assert g.steps[0].code.endswith("christmas_carol(text_units=True)")

    def test_the_extraction(self, built):
        tables = ec.christmas_carol_extraction()
        assert list(tables) == ["text_units", "entities", "relationships"]
        assert tables["text_units"].columns == ["id", "stave", "text"]
        entities, relationships = tables["entities"], tables["relationships"]
        assert entities.columns == ["text_unit_id", "title", "type", "description"]
        assert entities.height == 7
        assert entities.row(4) == ("c02", "MARLEY", "ORGANIZATION", "Scrooge's dead partner")
        assert relationships.columns == [
            "text_unit_id",
            "source",
            "target",
            "description",
            "weight",
        ]
        # The extraction keeps what the graph drops
        assert relationships.row(2) == ("c02", "SCROOGE", "FEZZIWIG", "Apprenticed to him", 4.0)

    def test_from_graphrag_reads_the_same_graph(self, built):
        g = ec.christmas_carol()
        again, _ = ec.from_graphrag(ec.to_graphrag(g))
        assert [again.get_node(n).label for n in again.get_node_ids()] == [
            g.get_node(n).label for n in g.get_node_ids()
        ]
        for n in g.get_node_ids():
            label = g.get_node(n).label
            attrs = again.get_node(label).attributes
            for name in ("type", "description", "text_unit_ids", "frequency"):
                assert attrs[name] == g.get_node(n).attributes[name]

    def test_without_the_data(self, tmp_path, monkeypatch):
        monkeypatch.setattr(datasets, "CHRISTMAS_CAROL_FILE", tmp_path / "missing.json.gz")
        with pytest.raises(FileNotFoundError, match="extract_christmas_carol.py"):
            ec.christmas_carol()
