"""Tests for the agent and the evaluation over the Christmas Carol knowledge graph."""

import asyncio
import json
import re
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("mcp")

from edgecase import datasets  # noqa: E402
from edgecase.integrations.mcp import make_server  # noqa: E402
from edgecase.io import _build_graph  # noqa: E402
from mcp import Client  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))
import christmas_carol_agent as agent  # noqa: E402
import extract_christmas_carol as carol  # noqa: E402

COMMITTED = json.loads(agent.QUESTIONS.read_text(encoding="utf-8"))

PEOPLE = [
    ("SCROOGE", "A covetous old miser who scorns Christmas"),
    ("JACOB MARLEY", "Scrooge's late business partner, whose ghost wears a long chain"),
    ("BOB CRATCHIT", "Scrooge's poorly paid clerk"),
    ("TINY TIM", "Bob Cratchit's youngest son"),
    ("FRED", "Scrooge's cheerful nephew"),
    ("FEZZIWIG", "The kind old master Scrooge was apprenticed to"),
]
TIES = [
    ("SCROOGE", "JACOB MARLEY", "Business partners for many years"),
    ("SCROOGE", "BOB CRATCHIT", "Scrooge employs Bob as his clerk"),
    ("BOB CRATCHIT", "TINY TIM", "Bob is Tiny Tim's father"),
    ("SCROOGE", "FRED", "Fred is Scrooge's nephew"),
    ("SCROOGE", "FEZZIWIG", "Scrooge was apprenticed to Fezziwig"),
    ("SCROOGE", "LONDON", "Scrooge lives in London"),
]

QUESTIONS = [
    {
        "id": "q01",
        "kind": "relation",
        "question": "Who was Scrooge's business partner?",
        "names": ["Scrooge"],
        "answer": "Jacob Marley.",
        "keywords": [["Marley"]],
    },
    {
        "id": "q02",
        "kind": "fact",
        "question": "What does Marley's ghost wear?",
        "names": ["Marley"],
        "answer": "A chain.",
        "keywords": [["chain", "chains"]],
    },
    {
        "id": "q03",
        "kind": "connection",
        "question": "How is Fezziwig connected to Tiny Tim?",
        "names": ["Fezziwig", "Tiny Tim"],
        "answer": "Through Scrooge.",
        "keywords": [["Scrooge"]],
    },
    {
        "id": "q04",
        "kind": "fact",
        "question": "What game is played at Fred's party?",
        "names": ["Fred"],
        "answer": "Yes and No.",
        "keywords": [["Yes and No"]],
    },
]

SETTINGS = {
    "provider": "anthropic",
    "model": "m",
    "base_url": None,
    "api_key_env": None,
    "temperature": 0.0,
    "max_tokens": 8192,
}


def small_graph():
    nodes = [(name, name, {"type": "PERSON", "description": d}) for name, d in PEOPLE]
    nodes.append(("LONDON", "LONDON", {"type": "GEO", "description": "The city"}))
    edges = [(a, b, 2.0, {"description": d}) for a, b, d in TIES]
    return _build_graph(nodes, edges, False, True, "A Christmas Carol", "small_graph()")


# A stand-in for a model behind either API -------------------------------------------------------


def system_of(body):
    if "system" in body:
        return body["system"]
    return body["messages"][0]["content"]


def conversation(body):
    return body["messages"] if "system" in body else body["messages"][1:]


def tool_outputs(messages):
    found = []
    for m in messages:
        if m["role"] == "tool":
            found.append(m["content"])
        elif m["role"] == "user" and isinstance(m["content"], list):
            found += [b["content"] for b in m["content"] if b["type"] == "tool_result"]
    return found


class FakeAPI:
    """Replies as a model would, through either API: a report on a community; an answer that
    has the questions' keywords that are in its context, or "I don't know"; or, with tools,
    find_nodes on the question's first name, then retrieve from what it found, then an answer
    from what they returned."""

    def __init__(self, provider, questions=QUESTIONS, script=None):
        self.provider = provider
        self.questions = {q["question"]: q for q in questions}
        self.script = script
        self.bodies = []
        self.lock = threading.Lock()

    def __call__(self, body):
        with self.lock:
            self.bodies.append(body)
        messages = conversation(body)
        if system_of(body) == agent.REPORT_SYSTEM:
            title = re.search(r"\n\d+\|([^|]+)\|", messages[0]["content"]).group(1)
            return self.text(json.dumps({"title": title, "summary": "s", "rating": "7"}))
        question = self.questions.get(messages[0]["content"])
        if "tools" not in body:
            return self.text(self.answer(question, system_of(body)))
        if self.script is not None:
            return self.script(self, messages)
        outputs = tool_outputs(messages)
        if not outputs:
            return self.call("find_nodes", {"text": question["names"][0]})
        if len(outputs) == 1:
            ids = [n["id"] for n in json.loads(outputs[0])["nodes"]]
            return self.call("retrieve", {"seeds": ids})
        return self.text(self.answer(question, "\n".join(outputs)))

    def answer(self, question, context):
        found = []
        for group in question["keywords"]:
            hit = [k for k in group if agent.holds(context, [[k]])]
            if not hit:
                return "I don't know."
            found.append(hit[0])
        return "The answer: " + ", ".join(found) + "."

    def text(self, text):
        if self.provider == "anthropic":
            return {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"}
        message = {"role": "assistant", "content": text}
        return {"choices": [{"message": message, "finish_reason": "stop"}]}

    def call(self, name, arguments, raw=None):
        n = len(self.bodies)
        if self.provider == "anthropic":
            content = [
                {"type": "text", "text": "Looking."},
                {"type": "tool_use", "id": f"t{n}", "name": name, "input": arguments},
            ]
            return {"content": content, "stop_reason": "tool_use"}
        function = {"name": name, "arguments": raw if raw is not None else json.dumps(arguments)}
        call = {"id": f"c{n}", "type": "function", "function": function}
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        return {"choices": [{"message": message, "finish_reason": "tool_calls"}]}


@pytest.fixture
def records(tmp_path, monkeypatch):
    """The evaluation's files in tmp_path, the small graph and questions, and a fake model."""
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps({"questions": QUESTIONS}), encoding="utf-8")
    monkeypatch.setattr(agent, "QUESTIONS", questions)
    for name in ["RUN", "REPLIES", "RESULTS", "REPORT"]:
        monkeypatch.setattr(agent, name, tmp_path / getattr(agent, name).name)
    monkeypatch.setattr(agent, "load_graph", small_graph)
    apis = {}

    class FakeModel:
        def __init__(self, settings):
            self.post = apis.setdefault(settings["provider"], FakeAPI(settings["provider"]))

    monkeypatch.setattr(carol, "Model", FakeModel)
    return apis


def anthropic_args(provider="anthropic"):
    return ["--provider", provider, "--model", "m"]


# The questions ----------------------------------------------------------------------------------


class TestQuestions:
    QUESTIONS = COMMITTED["questions"]

    def test_their_ids_and_fields(self):
        assert [q["id"] for q in self.QUESTIONS] == [
            f"q{i:02d}" for i in range(1, len(self.QUESTIONS) + 1)
        ]
        assert len(self.QUESTIONS) >= 30
        for q in self.QUESTIONS:
            assert set(q) == {"id", "kind", "question", "names", "answer", "keywords"}
            assert q["kind"] in ("fact", "relation", "connection", "theme")
            assert q["names"] and all(group for group in q["keywords"])

    def test_each_names_what_it_says(self):
        for q in self.QUESTIONS:
            for name in q["names"]:
                assert name.casefold() in q["question"].casefold(), q["id"]

    def test_no_keyword_is_in_its_question(self):
        # Or a model would be right by echoing the question
        for q in self.QUESTIONS:
            for group in q["keywords"]:
                for keyword in group:
                    assert not agent.holds(q["question"], [[keyword]]), (q["id"], keyword)

    def test_each_answer_has_its_keywords(self):
        for q in self.QUESTIONS:
            assert agent.holds(q["answer"], q["keywords"]), q["id"]
            assert agent.score(q["answer"], q["keywords"]) == "right"

    def test_the_community_report_prompt_is_graphrags(self):
        prompts = carol.read_json(carol.PROMPTS)
        prompt = prompts["community_report"]
        assert "{input_text}" in prompt and "{max_report_length}" in prompt
        text = prompt.format(input_text="THE TEXT", max_report_length=2000)
        assert "THE TEXT" in text and '"rating_explanation"' in text
        assert any("community_report.py" in s for s in prompts["sources"])


# Scoring ----------------------------------------------------------------------------------------


class TestScoring:
    def test_holds_whole_words_in_any_case(self):
        assert agent.holds("It was JACOB MARLEY.", [["Marley"]])
        assert agent.holds("Tiny Tim", [["tim"]])
        assert not agent.holds("In time", [["tim"]])
        assert not agent.holds("Marleys", [["Marley"]])
        assert agent.holds("Marley's", [["Marley"]])

    def test_holds_one_of_each_list(self):
        keywords = [["Ignorance"], ["Want", "Need"]]
        assert agent.holds("Ignorance and Want", keywords)
        assert agent.holds("need; ignorance", keywords)
        assert not agent.holds("Ignorance alone", keywords)

    def test_holds_across_hyphens_apostrophes_and_spaces(self):
        assert agent.holds("the Ghost of Christmas  Yet-To-Come", [["Yet to Come"]])
        assert agent.holds("a boarding-school", [["school"]])
        assert agent.holds("Scrooge’s nephew", [["Scrooge's"]])
        assert agent.holds("CHRISTMAS\nPAST", [["Christmas Past"]])

    def test_score(self):
        assert agent.score("Jacob Marley.", [["Marley"]]) == "right"
        assert agent.score("Bob Cratchit.", [["Marley"]]) == "wrong"
        assert agent.score("I don't know.", [["Marley"]]) == "unknown"
        assert agent.score("I do not know if it's Marley.", [["Marley"]]) == "unknown"
        assert agent.score("I DON’T KNOW", [["Marley"]]) == "unknown"
        assert agent.score("", [["Marley"]]) == "unknown"


# The reports ------------------------------------------------------------------------------------


class TestReports:
    def test_graphrags_fields_from_json(self):
        text = '```json\n{"title": "T", "summary": "S", "rating": 8.5, "findings": []}\n```'
        assert agent.parse_report(text) == {
            "title": "T",
            "summary": "S",
            "rating": 8.5,
            "findings": [],
        }

    def test_fields_of_the_wrong_kind_are_mended_or_left_out(self):
        text = json.dumps(
            {
                "title": ["T"],
                "rating": "7",
                "rating_explanation": "E",
                "findings": ["one", {"summary": "two", "explanation": 2}],
                "other": 1,
            }
        )
        assert agent.parse_report("Here it is: " + text) == {
            "title": '["T"]',
            "rating": 7.0,
            "rating_explanation": "E",
            "findings": [
                {"summary": "one", "explanation": ""},
                {"summary": "two", "explanation": "2"},
            ],
        }
        assert agent.parse_report('{"title": "T", "rating": "high"}') == {"title": "T"}

    def test_anything_else_is_the_text(self):
        assert agent.parse_report(" A report in prose. ") == "A report in prose."
        assert agent.parse_report("{not json}") == "{not json}"
        assert agent.parse_report('{"other": 1}') == '{"other": 1}'
        assert agent.parse_report("") == "(no report)"

    def test_the_reports_from_the_prompt(self):
        graph = small_graph()
        graph.cmty_leiden_hierarchical(seed=1)
        chat = agent.Chat(SETTINGS)
        api = FakeAPI("anthropic")
        prompt = "Write a report on:\n{input_text}\nin {max_report_length} words"
        reports = agent.write_reports(graph, chat, api_recorder(api), prompt, 2)
        assert reports.height == len(graph._community_tree())
        assert set(reports["rank"]) == {7.0}
        sent = [b["messages"][0]["content"] for b in api.bodies]
        assert all(
            t.startswith("Write a report on:\n") and t.endswith("in 2000 words") for t in sent
        )
        assert all(b["system"] == agent.REPORT_SYSTEM for b in api.bodies)


def api_recorder(api, tmp=None):
    class Direct:
        def __call__(self, body, what):
            return api(body)

    return Direct()


# The requests and replies -----------------------------------------------------------------------


class Tool:
    name = "find_nodes"
    description = "Find nodes."
    input_schema = {"type": "object", "properties": {"text": {"type": "string"}}}


class TestChat:
    def test_anthropic_bodies(self):
        chat = agent.Chat(SETTINGS)
        body = chat.body("SYSTEM", [{"role": "user", "content": "Q"}], [Tool])
        assert body == {
            "model": "m",
            "max_tokens": 8192,
            "system": "SYSTEM",
            "messages": [{"role": "user", "content": "Q"}],
            "temperature": 0.0,
            "tools": [
                {
                    "name": "find_nodes",
                    "description": "Find nodes.",
                    "input_schema": Tool.input_schema,
                }
            ],
        }

    def test_openai_bodies(self):
        chat = agent.Chat(
            {**SETTINGS, "provider": "openai", "max_tokens": None, "temperature": None}
        )
        body = chat.body("SYSTEM", [{"role": "user", "content": "Q"}])
        assert body == {
            "model": "m",
            "messages": [
                {"role": "system", "content": "SYSTEM"},
                {"role": "user", "content": "Q"},
            ],
        }
        body = agent.Chat({**SETTINGS, "provider": "openai"}).body("S", [], [Tool])
        assert body["max_tokens"] == 8192 and body["temperature"] == 0.0
        assert body["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": "find_nodes",
                    "description": "Find nodes.",
                    "parameters": Tool.input_schema,
                },
            }
        ]

    def test_anthropic_replies(self):
        chat = agent.Chat(SETTINGS)
        reply = FakeAPI("anthropic").call("find_nodes", {"text": "x"})
        text, calls, back = chat.parse(reply)
        assert text == "Looking."
        assert calls == [("t0", "find_nodes", {"text": "x"})]
        assert back == {"role": "assistant", "content": reply["content"]}
        assert chat.parse(FakeAPI("anthropic").text("A."))[:2] == ("A.", [])
        assert chat.results([("t0", "out", False), ("t1", "bad", True)]) == [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t0",
                        "content": "out",
                        "is_error": False,
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": "bad",
                        "is_error": True,
                    },
                ],
            }
        ]

    def test_openai_replies(self):
        chat = agent.Chat({**SETTINGS, "provider": "openai"})
        reply = FakeAPI("openai").call("find_nodes", {"text": "x"})
        text, calls, back = chat.parse(reply)
        assert text == ""
        assert calls == [("c0", "find_nodes", {"text": "x"})]
        assert back == reply["choices"][0]["message"]
        assert chat.parse(FakeAPI("openai").text("A.")) == (
            "A.",
            [],
            {"role": "assistant", "content": "A."},
        )
        assert chat.results([("c0", "out", False), ("c1", "bad", True)]) == [
            {"role": "tool", "tool_call_id": "c0", "content": "out"},
            {"role": "tool", "tool_call_id": "c1", "content": "Error: bad"},
        ]

    def test_openai_arguments_that_arent_a_json_object(self):
        chat = agent.Chat({**SETTINGS, "provider": "openai"})
        _, calls, _ = chat.parse(FakeAPI("openai").call("find_nodes", None, raw="{oops"))
        assert calls[0][2].startswith("The arguments aren't JSON")
        _, calls, _ = chat.parse(FakeAPI("openai").call("find_nodes", None, raw="[1]"))
        assert calls[0][2] == "The arguments aren't a JSON object: [1]"
        reply = FakeAPI("openai").call("find_nodes", None, raw="")
        assert chat.parse(reply)[1][0][2] == {}
        # Some servers send the arguments as an object
        reply["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = {"text": "x"}
        assert chat.parse(reply)[1][0][2] == {"text": "x"}


# The records ------------------------------------------------------------------------------------


class TestRecorder:
    def test_records_and_replays(self, tmp_path):
        path = tmp_path / "replies.jsonl"
        sent = []
        recorder = agent.Recorder(
            "anthropic", lambda body: sent.append(body) or {"r": len(sent)}, path
        )
        assert recorder({"a": 1}, "first") == {"r": 1}
        assert recorder({"a": 1}, "again") == {"r": 1}
        assert recorder({"a": 2}, "second") == {"r": 2}
        assert sent == [{"a": 1}, {"a": 2}] and recorder.sent == 2
        lines = carol.read_jsonl(path)
        assert [r["what"] for r in lines] == ["first", "second"]
        assert set(lines[0]) == {"key", "what", "reply", "finished"}
        assert lines[0]["key"] == recorder.key({"a": 1}) != agent.Recorder("openai").key({"a": 1})

        offline = agent.Recorder("anthropic", path=path)
        assert offline({"a": 2}, "x") == {"r": 2}
        with pytest.raises(agent.Unrecorded, match="third"):
            offline({"a": 3}, "third")
        with pytest.raises(agent.Unrecorded):
            offline({"a": 3}, "third")
        assert len(offline.missing) == 1

    def test_without_recording(self, tmp_path):
        path = tmp_path / "replies.jsonl"
        recorder = agent.Recorder("anthropic", lambda body: {"r": 1}, path, record=False)
        assert recorder({"a": 1}, "x") == {"r": 1}
        assert not path.exists()

    def test_a_request_on_its_way_is_sent_once(self, tmp_path):
        sent = []

        def send(body):
            sent.append(body)
            time.sleep(0.05)
            return {"r": body["a"]}

        recorder = agent.Recorder("anthropic", send, tmp_path / "replies.jsonl")
        found = []
        threads = [
            threading.Thread(target=lambda i=i: found.append(recorder({"a": i % 2}, "x")))
            for i in range(8)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sorted(b["a"] for b in sent) == [0, 1]
        assert sorted(r["r"] for r in found) == [0, 0, 0, 0, 1, 1, 1, 1]
        assert len(carol.read_jsonl(tmp_path / "replies.jsonl")) == 2

    def test_a_failed_request_is_tried_again(self, tmp_path):
        calls = []

        def send(body):
            calls.append(body)
            if len(calls) == 1:
                raise RuntimeError("down")
            return {"r": 1}

        recorder = agent.Recorder("anthropic", send, tmp_path / "replies.jsonl")
        with pytest.raises(RuntimeError):
            recorder({"a": 1}, "x")
        assert recorder({"a": 1}, "x") == {"r": 1} and not recorder.pending


# The graph --------------------------------------------------------------------------------------


class TestGraph:
    def test_seeds_by_name(self):
        graph = small_graph()
        label = graph.get_label_from_id
        assert [label(n) for n in agent.seeds_of(graph, ["Scrooge"])] == ["SCROOGE"]
        assert [label(n) for n in agent.seeds_of(graph, ["Marley", "jacob marley"])] == [
            "JACOB MARLEY"
        ]
        # A typo is found fuzzily, and a name that isn't there finds nothing
        assert [label(n) for n in agent.seeds_of(graph, ["Fezziwigg", "Belle"])] == ["FEZZIWIG"]
        assert agent.seeds_of(graph, ["Belle"]) == []

    def test_contexts(self):
        graph = small_graph()
        graph.cmty_leiden_hierarchical(seed=1)
        seeds = agent.seeds_of(graph, ["Fezziwig", "Tiny Tim"])
        assert agent.context_of(graph, [], "khop", None) == ""
        paths = agent.context_of(graph, seeds, "paths", None)
        assert paths.startswith("-----Entities-----") and "SCROOGE" in paths
        assert "LONDON" not in paths
        reports = {c: f"Report {c}" for c in graph._community_tree()}
        community = agent.context_of(graph, seeds, "community", reports)
        assert community.startswith("-----Reports-----")
        assert "Report" not in agent.context_of(graph, seeds, "khop", reports)

    def test_the_graph_must_be_built(self, tmp_path, monkeypatch):
        monkeypatch.setattr(datasets, "CHRISTMAS_CAROL_FILE", tmp_path / "missing.json.gz")
        with pytest.raises(SystemExit, match="isn't built yet"):
            agent.load_graph()


# The agent --------------------------------------------------------------------------------------


def run_agent(provider, question, api, on_call=None):
    graph = small_graph()
    chat = agent.Chat({**SETTINGS, "provider": provider})

    async def run():
        async with Client(make_server(graph, name="A Christmas Carol")) as client:
            tools = (await client.list_tools()).tools
            system = agent.AGENT_PROMPT.format(instructions=client.instructions)
            semaphore = asyncio.Semaphore(1)
            return await agent.agent(
                question, client, tools, system, chat, api_recorder(api), semaphore, "q", on_call
            )

    return asyncio.run(run())


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
class TestAgent:
    def test_answers_with_the_tools(self, provider):
        api = FakeAPI(provider)
        seen = []
        found = run_agent(
            provider, QUESTIONS[1]["question"], api, lambda *a: seen.append((a[0], a[1]))
        )
        assert found["answer"] == "The answer: chain."
        assert found["turns"] == 3 and "gave_up" not in found
        assert [c["tool"] for c in found["calls"]] == ["find_nodes", "retrieve"]
        assert seen == [(c["tool"], c["arguments"]) for c in found["calls"]]
        assert found["calls"][1]["arguments"] == {"seeds": [2]}
        assert "-----Entities-----" in found["outputs"][1]
        # The model saw the tools, the instructions and the results
        last = api.bodies[-1]
        assert {t.get("name") or t["function"]["name"] for t in last["tools"]} >= {"retrieve"}
        assert "find_nodes" in system_of(last) and "I don't know" in system_of(last)
        assert len(tool_outputs(conversation(last))) == 2

    def test_errors_go_back_to_the_model(self, provider):
        def script(api, messages):
            outputs = tool_outputs(messages)
            if not outputs:
                return api.call("no_such_tool", {})
            if len(outputs) == 1:
                return api.call("retrieve", {"seeds": ["NOBODY"]})
            return api.text("I don't know.")

        found = run_agent(provider, "Q?", FakeAPI(provider, script=script))
        assert [c["error"] for c in found["calls"]] == [True, True]
        assert "NOBODY" in found["outputs"][1]
        assert found["answer"] == "I don't know."

    def test_gives_up_after_max_turns(self, provider, monkeypatch):
        monkeypatch.setattr(agent, "MAX_TURNS", 3)

        def script(api, messages):
            return api.call("get_schema", {})

        found = run_agent(provider, "Q?", FakeAPI(provider, script=script))
        assert found["gave_up"] and found["turns"] == 3 and len(found["calls"]) == 3
        assert found["answer"] == ""


def test_bad_arguments_are_an_error_result():
    def script(api, messages):
        if not tool_outputs(messages):
            return api.call("find_nodes", None, raw="{oops")
        return api.text("I don't know.")

    found = run_agent("openai", "Q?", FakeAPI("openai", script=script))
    assert found["calls"][0]["error"] and found["calls"][0]["tool"] == "find_nodes"
    assert found["outputs"][0].startswith("The arguments aren't JSON")


# The steps --------------------------------------------------------------------------------------


@pytest.mark.parametrize("provider", ["anthropic", "openai"])
def test_evaluate_then_replay(records, provider, capsys):
    agent.main(["evaluate", *anthropic_args(provider), "--workers", "3"])
    out = capsys.readouterr().out
    assert "Recorded" in out and "Wrote" in out
    results = json.loads(agent.RESULTS.read_text())
    assert results["run"]["provider"] == provider and "started" in results["run"]
    assert results["graph"]["nodes"] == 7 and results["graph"]["reports"] > 0
    rows = {r["id"]: r for r in results["questions"]}
    assert rows["q03"]["seeds"] == ["FEZZIWIG", "TINY TIM"]
    assert set(rows["q01"]["modes"]) == set(agent.MODES)
    for row in rows.values():
        assert row["modes"]["none"] == {"answer": "I don't know.", "score": "unknown"}
    # The context around Scrooge has Marley, and the agent's tools found him too; from one
    # seed, a tree or paths have the seed only
    for mode in agent.RETRIEVERS + ["agent"]:
        found = rows["q01"]["modes"][mode]
        held = mode not in ("pcst", "paths")
        assert found["context_holds"] == held and found["score"] == ("right" if held else "unknown")
        assert found["context_tokens"] > 0
    assert rows["q03"]["modes"]["paths"]["score"] == "right"
    assert rows["q04"]["modes"]["khop"]["score"] == "unknown"
    assert not rows["q04"]["modes"]["khop"]["context_holds"]
    assert [c["tool"] for c in rows["q01"]["modes"]["agent"]["calls"]] == ["find_nodes", "retrieve"]
    assert rows["q01"]["modes"]["agent"]["turns"] == 3

    report = agent.REPORT.read_text()
    assert report.startswith("# Answering questions about A Christmas Carol\n")
    assert "| No context | – | 0 (0%) | 4 (100%) | 0 (0%) | – | – |" in report
    assert "| Agent, with the MCP tools | 3 (75%) | 3 (75%) | 1 (25%) | 0 (0%) |" in report
    assert "| q01: Who was Scrooge's business partner? | SCROOGE | ? | ✓ / ✓ |" in report
    assert "- Agent, with the MCP tools (✓): The answer: Marley." in report

    # Every request is recorded, so the evaluation runs again with no model, the same
    api = records[provider]
    sent = len(api.bodies)
    replies = agent.REPLIES.read_text()
    agent.REPORT.unlink()
    agent.main(["evaluate"])
    assert agent.REPORT.read_text() == report
    assert len(api.bodies) == sent and agent.REPLIES.read_text() == replies
    # And with the model again, nothing is sent
    agent.main(["evaluate", *anthropic_args(provider), "--workers", "3"])
    assert len(api.bodies) == sent and agent.REPORT.read_text() == report


def test_evaluate_refuses_other_settings(records):
    agent.main(["evaluate", *anthropic_args(), "--limit", "1"])
    with pytest.raises(SystemExit, match="settings differ in model"):
        agent.main(["evaluate", "--provider", "anthropic", "--model", "n"])
    with pytest.raises(SystemExit, match="settings differ in temperature"):
        agent.main(["evaluate", *anthropic_args(), "--temperature", "none"])


def test_evaluate_with_a_limit_then_without_a_model(records, capsys):
    agent.main(["evaluate", *anthropic_args(), "--limit", "2"])
    assert len(json.loads(agent.RESULTS.read_text())["questions"]) == 2
    report = agent.REPORT.read_text()
    with pytest.raises(SystemExit, match=r"\d+ requests aren't recorded"):
        agent.main(["evaluate"])
    assert agent.REPORT.read_text() == report
    agent.main(["evaluate", "--limit", "2"])
    assert agent.REPORT.read_text() == report


def test_evaluate_without_the_reports(records):
    agent.main(["evaluate", *anthropic_args(), "--limit", "1"])
    kept = [r for r in carol.read_jsonl(agent.REPLIES) if r["what"] != "report"]
    agent.REPLIES.write_text("".join(json.dumps(r) + "\n" for r in kept))
    with pytest.raises(SystemExit, match="community reports aren't all recorded"):
        agent.main(["evaluate", "--limit", "1"])


def test_evaluate_needs_a_run_or_a_model(records):
    with pytest.raises(SystemExit, match="No evaluation is recorded yet"):
        agent.main(["evaluate"])
    with pytest.raises(SystemExit):
        agent.main(["evaluate", "--provider", "anthropic"])


def test_evaluate_retrieval_only(records, capsys):
    agent.main(["evaluate", "--retrieval-only"])
    out = capsys.readouterr().out
    assert "| k-hop | 3 (75%) |" in out
    assert "no reports here" in out
    assert not agent.RUN.exists() and not agent.REPLIES.exists() and not agent.RESULTS.exists()


def test_status(records, capsys):
    agent.main(["status"])
    assert capsys.readouterr().out == "4 questions\nNo evaluation recorded yet\n"
    agent.main(["evaluate", *anthropic_args(), "--limit", "1"])
    capsys.readouterr()
    agent.main(["status"])
    out = capsys.readouterr().out
    assert "Evaluating anthropic m, from " in out
    assert re.search(r"\n\d+ replies recorded\n", out)
    assert "has 1 questions:" in out and "| No context |" in out


def test_ask(records, capsys):
    agent.main(["ask", QUESTIONS[0]["question"], *anthropic_args()])
    out = capsys.readouterr().out
    assert out == (
        "(The community reports aren't recorded for these settings, so there are none.)\n"
        '-> find_nodes {"text": "Scrooge"}\n'
        '-> retrieve {"seeds": [1]}\n'
        "The answer: Marley.\n"
    )
    assert not agent.REPLIES.exists()
    # With the reports recorded, it has them, and --verbose shows what the tools return
    agent.main(["evaluate", *anthropic_args(), "--limit", "1"])
    replies = agent.REPLIES.read_text()
    capsys.readouterr()
    agent.main(["ask", QUESTIONS[0]["question"], *anthropic_args(), "--verbose"])
    out = capsys.readouterr().out
    assert out.startswith('-> find_nodes {"text": "Scrooge"}\n   {"nodes": ')
    assert "-----Entities-----" in out
    assert agent.REPLIES.read_text() == replies


def test_check_settings_in_another_file(tmp_path):
    path = tmp_path / "other.json"
    carol.check_settings("evaluate", SETTINGS, {"x": 1}, path)
    assert carol.read_json(path)["evaluate"]["x"] == 1
    with pytest.raises(SystemExit, match="other.json's evaluate settings differ in x"):
        carol.check_settings("evaluate", SETTINGS, {"x": 2}, path)
