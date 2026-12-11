"""
Answer questions about *A Christmas Carol* from its bundled knowledge graph, and evaluate how
well each way of retrieving from the graph answers them.

The agent is a language model with the tools of `edgecase.integrations.mcp.make_server()` over
`ec.christmas_carol()`: it finds the nodes a question names, gathers the graph around them,
runs Cypher, and answers from what the tools return. The evaluation asks it the questions in
`scripts/christmas_carol/evaluation/questions.json`, which were written from the book with the
answers they need, and asks the same model each question from the context of each retriever
(`Graph.retrieve()` with each method, from the nodes the question names) and from no context at
all. Everything the model writes is recorded, so the evaluation runs again offline.

Run it from the repository root, with EdgeCase's environment and `edgecase[mcp]`:

    python scripts/christmas_carol_agent.py ask "Who is Scrooge's clerk?" --provider anthropic \\
        --model MODEL
    python scripts/christmas_carol_agent.py evaluate --provider anthropic --model MODEL
    python scripts/christmas_carol_agent.py evaluate
    python scripts/christmas_carol_agent.py evaluate --retrieval-only
    python scripts/christmas_carol_agent.py status

- `ask` has the agent answer a question, printing the tools it calls. Nothing is recorded.
- `evaluate` with a model first has it write a report on each of the graph's communities (from
  `cmty_leiden_hierarchical(seed=1)`), with GraphRAG's community report prompt, as
  `Graph.summarize_communities()` takes them. The community retriever puts them in its context,
  and the agent's tools have them. Then it asks each question in each of these ways:

  - `none`: with no context, to show what the model answers from its own memory of the book;
  - `khop`, `ppr`, `pcst`, `paths` and `community`: with the text of `Graph.retrieve()` with
    that method, from the nodes the question names (as `find_nodes()` finds them), in
    GraphRAG's tables of at most 8,000 tokens;
  - `agent`: with the tools, as `ask` does.

  The model is told to answer from the context only, and to say that it doesn't know when the
  context doesn't hold the answer. Its replies are appended to `replies.jsonl`, each under a
  hash of its request, and a run that stops picks up where it left off. `--limit N` asks only
  the first N questions, to try a model out.
- `evaluate` without a model answers every request from `replies.jsonl`, with the settings in
  the evaluation's `run.json`, and fails if any isn't there. A change to the graph, the prompts
  or the tools changes the requests, so their replies must be made again.
- `evaluate --retrieval-only` needs no model and no records: it says how often each
  retriever's context holds the answer, with the community retriever's context lacking the
  reports.
- `status` says how far the evaluation has got.

Each question's answer is scored by its `keywords`: an answer is right when it has one of each
list of them, as whole words, and doesn't say it doesn't know. The same keywords in a context
say whether the context holds the answer. `evaluate` writes the scores to `results.json` and
`report.md`. The model's providers and their settings are those of
`scripts/extract_christmas_carol.py`.
"""

import argparse
import asyncio
import hashlib
import json
import re
import sys
import threading
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import edgecase as ec  # noqa: E402
import extract_christmas_carol as carol  # noqa: E402

EVALUATION = carol.RECORDS / "evaluation"
QUESTIONS = EVALUATION / "questions.json"
RUN = EVALUATION / "run.json"
REPLIES = EVALUATION / "replies.jsonl"
RESULTS = EVALUATION / "results.json"
REPORT = EVALUATION / "report.md"

RETRIEVERS = ["khop", "ppr", "pcst", "paths", "community"]
MODES = ["none", *RETRIEVERS, "agent"]
MAX_CONTEXT_TOKENS = 8000
MAX_REPORT_LENGTH = 2000  # GraphRAG's default
MAX_TURNS = 10
SEED = 1
NAME = "A Christmas Carol"

ANSWER_PROMPT = """\
---Role---

You answer questions about Charles Dickens's A Christmas Carol from data tables about it.

---Rules---

Answer from the data tables below only. If they don't hold the answer, say "I don't know." \
Don't use anything else you know of the book. Answer in one or two sentences.

---Data tables---

{context_data}
"""

AGENT_PROMPT = """\
You answer questions about Charles Dickens's A Christmas Carol from a knowledge graph of it, \
which your tools read.

{instructions}

Answer from what the tools return only. If they don't give the answer, say "I don't know." \
Don't use anything else you know of the book. Answer in one or two sentences."""


class Unrecorded(Exception):
    """A request whose reply isn't recorded, when there's no model to send it to."""


class Recorder:
    """A model's replies, by request.

    A request made before is answered from the records, and a new one is sent to the model,
    if there is one, and its reply recorded. It's safe to call from several threads, and a
    request that's on its way is sent once.
    """

    def __init__(self, provider, send=None, path=None, record=True):
        self.provider = provider
        self.send = send
        self.path = REPLIES if path is None else path
        self.record = record
        self.replies = {r["key"]: r["reply"] for r in carol.read_jsonl(self.path)}
        self.missing = set()
        self.sent = 0
        self.lock = threading.Lock()
        self.pending = {}

    def key(self, body):
        text = json.dumps([self.provider, body], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(text.encode()).hexdigest()

    def __call__(self, body, what):
        key = self.key(body)
        with self.lock:
            if key in self.replies:
                return self.replies[key]
            if self.send is None:
                self.missing.add(key)
                raise Unrecorded(what)
            event = self.pending.get(key)
            if event is None:
                event = self.pending[key] = threading.Event()
                owner = True
            else:
                owner = False
        if not owner:
            event.wait()
            return self(body, what)
        try:
            reply = self.send(body)
            with self.lock:
                self.replies[key] = reply
                self.sent += 1
                if self.record:
                    record = {"key": key, "what": what, "reply": reply, "finished": carol.now()}
                    carol.append_jsonl(self.path, record)
        finally:
            with self.lock:
                del self.pending[key]
            event.set()
        return reply


class Chat:
    """The requests to one of the two APIs, with a system prompt and tools, and their
    replies."""

    def __init__(self, settings):
        self.provider = settings["provider"]
        self.model = settings["model"]
        self.temperature = settings["temperature"]
        self.max_tokens = settings["max_tokens"]

    def body(self, system, messages, tools=None):
        if self.provider == "anthropic":
            body = {"model": self.model, "max_tokens": self.max_tokens, "system": system}
            body["messages"] = list(messages)
        else:
            body = {"model": self.model, "messages": [{"role": "system", "content": system}]}
            body["messages"] += messages
            if self.max_tokens is not None:
                body["max_tokens"] = self.max_tokens
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if tools:
            body["tools"] = [self.tool(t) for t in tools]
        return body

    def tool(self, tool):
        """An MCP tool, as the API describes a tool to the model."""
        if self.provider == "anthropic":
            return {
                "name": tool.name,
                "description": tool.description or "",
                "input_schema": tool.input_schema,
            }
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            },
        }

    def parse(self, reply):
        """A reply's text, its tool calls as (ID, tool, arguments) with the arguments a dict
        (or, if the model's weren't JSON, a str saying so), and the message that goes back
        into the conversation."""
        if self.provider == "anthropic":
            blocks = reply["content"]
            text = "".join(b.get("text", "") for b in blocks if b["type"] == "text")
            calls = [
                (b["id"], b["name"], b.get("input") or {})
                for b in blocks
                if b["type"] == "tool_use"
            ]
            return text, calls, {"role": "assistant", "content": blocks}
        message = reply["choices"][0]["message"]
        text = message.get("content") or ""
        calls = []
        for call in message.get("tool_calls") or []:
            arguments = call["function"].get("arguments") or "{}"
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError as error:
                    arguments = f"The arguments aren't JSON ({error}): {arguments}"
            if not isinstance(arguments, (dict, str)):
                arguments = f"The arguments aren't a JSON object: {json.dumps(arguments)}"
            calls.append((call["id"], call["function"]["name"], arguments))
        back = {"role": "assistant", "content": message.get("content")}
        if message.get("tool_calls"):
            back["tool_calls"] = message["tool_calls"]
        return text, calls, back

    def results(self, results):
        """The messages that give the model its tool calls' results, from (ID, text, whether
        it's an error)."""
        if self.provider == "anthropic":
            content = [
                {"type": "tool_result", "tool_use_id": i, "content": text, "is_error": error}
                for i, text, error in results
            ]
            return [{"role": "user", "content": content}]
        return [
            {"role": "tool", "tool_call_id": i, "content": f"Error: {text}" if error else text}
            for i, text, error in results
        ]


# The graph --------------------------------------------------------------------------------------


def load_graph():
    try:
        return ec.christmas_carol()
    except FileNotFoundError:
        sys.exit(
            "The bundled graph isn't built yet: make it with scripts/extract_christmas_carol.py "
            "(its extract, summarize and build steps) first."
        )


def parse_report(text):
    """A community report the model wrote: GraphRAG's fields, if it wrote the JSON that the
    prompt asks for, or else its text."""
    found = None
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            found = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass
    if not isinstance(found, dict):
        return text.strip() or "(no report)"
    fields = {k: found[k] for k in ("title", "summary", "rating_explanation") if k in found}
    fields = {k: v if isinstance(v, str) else json.dumps(v) for k, v in fields.items()}
    try:
        fields["rating"] = float(found["rating"])
    except (KeyError, TypeError, ValueError):
        pass
    findings = found.get("findings")
    if isinstance(findings, list):
        fields["findings"] = [
            {"summary": str(f.get("summary", "")), "explanation": str(f.get("explanation", ""))}
            if isinstance(f, dict)
            else {"summary": str(f), "explanation": ""}
            for f in findings
        ]
    return fields or text.strip()


def write_reports(graph, chat, recorder, prompt, workers):
    """The model's reports on the communities, as `summarize_communities()` gathers them."""

    def summarize(context):
        text = prompt.format(input_text=context, max_report_length=MAX_REPORT_LENGTH)
        body = chat.body(REPORT_SYSTEM, [{"role": "user", "content": text}])
        return parse_report(chat.parse(recorder(body, "report"))[0])

    return graph.summarize_communities(summarize, max_workers=workers)


# GraphRAG sends its community report prompt as the user's message, with no system prompt; the
# Messages API needs one, so both get the same short one
REPORT_SYSTEM = "You are a helpful assistant."


def prepare(chat, recorder, workers, reports=True):
    """The graph, with its communities, and the reports on them (or None)."""
    graph = load_graph()
    graph.cmty_leiden_hierarchical(seed=SEED)
    if not reports:
        return graph, None
    prompt = carol.read_json(carol.PROMPTS)["community_report"]
    return graph, write_reports(graph, chat, recorder, prompt, workers)


def seeds_of(graph, names):
    """The nodes a question names: for each name the node whose label best contains it, or
    else the one nearest it by typos, without repeats."""
    seeds = []
    for name in names:
        found = graph.find_nodes(name, k=1)
        if found.height == 0:
            found = graph.find_nodes(name, method="fuzzy", k=1)
        seeds += [n for n in found["id"] if n not in seeds]
    return seeds


def context_of(graph, seeds, method, reports):
    """The text of a retrieval from the seeds, as the model's context."""
    if not seeds:
        return ""
    found = graph.retrieve(seeds, method=method, reports=reports if method == "community" else None)
    return str(found.to_context("tables", MAX_CONTEXT_TOKENS))


# Asking -----------------------------------------------------------------------------------------


def tool_text(result):
    return "\n".join(c.text for c in result.content if getattr(c, "text", None) is not None)


async def agent(question, client, tools, system, chat, recorder, semaphore, what, on_call=None):
    """The agent's answer to a question, with the tools it called and what they returned."""
    messages = [{"role": "user", "content": question}]
    calls, outputs = [], []
    for turn in range(MAX_TURNS):
        body = chat.body(system, messages, tools)
        async with semaphore:
            reply = await asyncio.to_thread(recorder, body, f"{what} turn {turn + 1}")
        text, wanted, message = chat.parse(reply)
        messages.append(message)
        if not wanted:
            return {"answer": text.strip(), "calls": calls, "outputs": outputs, "turns": turn + 1}
        results = []
        for call_id, name, arguments in wanted:
            if isinstance(arguments, str):
                output, error = arguments, True
            else:
                result = await client.call_tool(name, arguments)
                output, error = tool_text(result), bool(result.is_error)
            if on_call is not None:
                on_call(name, arguments, output, error)
            calls.append({"tool": name, "arguments": arguments, "error": error})
            outputs.append(output)
            results.append((call_id, output, error))
        messages += chat.results(results)
    return {"answer": "", "calls": calls, "outputs": outputs, "turns": MAX_TURNS, "gave_up": True}


async def ask_all(graph, reports, questions, contexts, chat, recorder, workers):
    """Every question's answers in each mode, None where a reply isn't recorded."""
    from edgecase.integrations.mcp import make_server
    from mcp import Client

    semaphore = asyncio.Semaphore(workers)

    async def answer(question, mode):
        context = contexts[question["id"]].get(mode, "")
        system = ANSWER_PROMPT.format(context_data=context or "(no data)")
        body = chat.body(system, [{"role": "user", "content": question["question"]}])
        try:
            async with semaphore:
                reply = await asyncio.to_thread(recorder, body, f"{question['id']} {mode}")
        except Unrecorded:
            return None
        return {"answer": chat.parse(reply)[0].strip()}

    async def use_tools(question, client, tools, system):
        try:
            return await agent(
                question["question"],
                client,
                tools,
                system,
                chat,
                recorder,
                semaphore,
                f"{question['id']} agent",
            )
        except Unrecorded:
            return None

    server = make_server(graph, name=NAME, reports=reports)
    async with Client(server) as client:
        tools = (await client.list_tools()).tools
        system = AGENT_PROMPT.format(instructions=client.instructions)
        jobs = {}
        for q in questions:
            for mode in MODES[:-1]:
                jobs[q["id"], mode] = answer(q, mode)
            jobs[q["id"], "agent"] = use_tools(q, client, tools, system)
        found = await asyncio.gather(*jobs.values())
    return dict(zip(jobs, found))


# Scoring ----------------------------------------------------------------------------------------


def normalized(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("’", "'").replace("‘", "'").replace("-", " ")
    return re.sub(r"\s+", " ", text)


def holds(text, keywords):
    """Whether the text has one of each list of keywords, each as a whole word or words, in
    any case."""
    text = normalized(text)
    return all(
        any(re.search(rf"(?<!\w){re.escape(normalized(k))}(?!\w)", text) for k in group)
        for group in keywords
    )


def unknown(answer):
    """Whether an answer says it doesn't know."""
    return bool(re.search(r"\b(?:don't|do not) know\b", normalized(answer)))


def score(answer, keywords):
    if unknown(answer) or not answer:
        return "unknown"
    return "right" if holds(answer, keywords) else "wrong"


def evaluate(graph, reports, questions, chat, recorder, workers, retrieval_only=False):
    """Each question's seeds, contexts and answers, scored."""
    rows, contexts = [], {}
    for q in questions:
        seeds = seeds_of(graph, q["names"])
        contexts[q["id"]] = {m: context_of(graph, seeds, m, reports) for m in RETRIEVERS}
        rows.append(
            {
                "id": q["id"],
                "question": q["question"],
                "seeds": [graph.get_label_from_id(n) for n in seeds],
                "modes": {},
            }
        )
    answers = {}
    if not retrieval_only:
        answers = asyncio.run(ask_all(graph, reports, questions, contexts, chat, recorder, workers))
    for q, row in zip(questions, rows):
        for mode in MODES:
            if retrieval_only and mode not in RETRIEVERS:
                continue
            found = {}
            if mode in RETRIEVERS:
                context = contexts[q["id"]][mode]
                found["context_tokens"] = carol.estimate_tokens(context)
                found["context_holds"] = holds(context, q["keywords"])
            if not retrieval_only:
                answer = answers[q["id"], mode]
                if answer is None:
                    found["missing"] = True
                else:
                    if mode == "agent":
                        context = "\n".join(answer.pop("outputs"))
                        found["context_tokens"] = carol.estimate_tokens(context)
                        found["context_holds"] = holds(context, q["keywords"])
                    found.update(answer)
                    found["score"] = score(answer["answer"], q["keywords"])
            row["modes"][mode] = found
    return rows


# The report -------------------------------------------------------------------------------------

LABELS = {
    "none": "No context",
    "khop": "k-hop",
    "ppr": "Personalized PageRank",
    "pcst": "Prize-collecting Steiner tree",
    "paths": "Shortest paths",
    "community": "Communities, with reports",
    "agent": "Agent, with the MCP tools",
}


def share(count, total):
    return f"{count} ({100 * count / total:.0f}%)" if total else "0"


def summary(rows):
    """The table of each mode's scores, as Markdown lines."""
    lines = [
        "| | Context holds the answer | Right | I don't know | Wrong | Mean context tokens "
        "| Mean tool calls |",
        "|---|--:|--:|--:|--:|--:|--:|",
    ]
    for mode in MODES:
        found = [r["modes"][mode] for r in rows if mode in r["modes"]]
        n = len(found)
        held = sum(f.get("context_holds", False) for f in found)
        tokens = [f["context_tokens"] for f in found if "context_tokens" in f]
        cells = [
            LABELS[mode],
            share(held, n) if tokens else "–",
            *(share(sum(f.get("score") == s for f in found), n) for s in ("right", "unknown")),
            share(sum(f.get("score") == "wrong" for f in found), n),
            f"{sum(tokens) / len(tokens):,.0f}" if tokens else "–",
        ]
        calls = [len(f["calls"]) for f in found if "calls" in f]
        cells.append(f"{sum(calls) / len(calls):.1f}" if calls else "–")
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def report(results):
    rows, run, graph = results["questions"], results["run"], results["graph"]
    n = len(rows)
    lines = [
        f"# Answering questions about {NAME}",
        "",
        f"{n} questions about the bundled knowledge graph of *{NAME}* "
        f"({graph['nodes']:,} nodes, {graph['edges']:,} edges and {graph['reports']} community "
        f"reports), answered by `{run['model']}` ({run['provider']}): from no context, from the "
        "context of each of `Graph.retrieve()`'s methods, from the nodes each question names, "
        "and as an agent with the tools of `edgecase.integrations.mcp`. "
        "`scripts/christmas_carol_agent.py` wrote this from the records beside it, and its "
        "docstring says how.",
        "",
        "An answer is right when it has the words the question's answer needs, and doesn't say "
        "it doesn't know; the context holds the answer when it has them too (for the agent, the "
        "text its tools returned). The model was told to answer from the context only, so the "
        "right answers from no context are what it knew of the book without the graph.",
        "",
        *summary(rows),
        "",
        "## By question",
        "",
        "✓ right, ? I don't know, ✗ wrong; and whether the context holds the answer, after the "
        "slash.",
        "",
        "| Question | Seeds | " + " | ".join(LABELS[m] for m in MODES) + " |",
        "|---|---|" + "---|" * len(MODES),
    ]
    marks = {"right": "✓", "unknown": "?", "wrong": "✗"}
    for row in rows:
        cells = []
        for mode in MODES:
            found = row["modes"][mode]
            cell = marks[found["score"]]
            if "context_holds" in found:
                cell += " / " + ("✓" if found["context_holds"] else "✗")
            cells.append(cell)
        seeds = ", ".join(row["seeds"]) or "none"
        question = f"{row['id']}: {row['question']}".replace("|", "\\|")
        lines.append(f"| {question} | {seeds} | " + " | ".join(cells) + " |")
    lines += ["", "## The answers", ""]
    for row in rows:
        lines += [f"### {row['id']}: {row['question']}", ""]
        for mode in MODES:
            found = row["modes"][mode]
            answer = " ".join(found["answer"].split()) or "(no answer)"
            lines.append(f"- {LABELS[mode]} ({marks[found['score']]}): {answer}")
        lines.append("")
    return "\n".join(lines)


# The steps --------------------------------------------------------------------------------------


def extra():
    return {
        "max_context_tokens": MAX_CONTEXT_TOKENS,
        "max_report_length": MAX_REPORT_LENGTH,
        "max_turns": MAX_TURNS,
        "leiden_seed": SEED,
    }


def recorded_settings():
    if not RUN.exists():
        sys.exit("No evaluation is recorded yet: give --provider and --model to make one.")
    settings = dict(carol.read_json(RUN)["evaluate"])
    for key in [*extra(), "started"]:
        settings.pop(key, None)
    return settings


def do_evaluate(args):
    questions = carol.read_json(QUESTIONS)["questions"]
    if args.limit is not None:
        questions = questions[: args.limit]
    if args.retrieval_only:
        graph, _ = prepare(None, None, args.workers, reports=False)
        rows = evaluate(graph, None, questions, None, None, args.workers, retrieval_only=True)
        print("| | Context holds the answer | Mean context tokens |")
        print("|---|--:|--:|")
        for mode in RETRIEVERS:
            found = [r["modes"][mode] for r in rows]
            held = share(sum(f["context_holds"] for f in found), len(found))
            tokens = sum(f["context_tokens"] for f in found) / len(found)
            print(f"| {LABELS[mode]} | {held} | {tokens:,.0f} |")
        print("(The community retriever's context has no reports here.)")
        return
    if args.provider is None:
        settings = recorded_settings()
        send = None
    else:
        settings = carol.settings_of(args)
        carol.check_settings("evaluate", settings, extra(), RUN)
        send = carol.Model(settings).post
    chat = Chat(settings)
    recorder = Recorder(settings["provider"], send)
    try:
        graph, reports = prepare(chat, recorder, args.workers)
    except Unrecorded:
        sys.exit(
            "The community reports aren't all recorded: run evaluate with --provider and "
            "--model to write them."
        )
    rows = evaluate(graph, reports, questions, chat, recorder, args.workers)
    if recorder.sent:
        print(f"Recorded {recorder.sent} replies in {REPLIES}")
    if recorder.missing:
        sys.exit(
            f"{len(recorder.missing)} requests aren't recorded: run evaluate with --provider "
            "and --model to make them."
        )
    results = {
        "run": {k: v for k, v in carol.read_json(RUN)["evaluate"].items() if k != "api_key_env"},
        "graph": {
            "nodes": graph.count_nodes(),
            "edges": graph.count_edges(),
            "reports": reports.height,
        },
        "questions": rows,
    }
    carol.write_json(RESULTS, results)
    REPORT.write_text(report(results), encoding="utf-8")
    print("\n".join(summary(rows)))
    print(f"Wrote {RESULTS} and {REPORT}")


def do_ask(args):
    settings = carol.settings_of(args)
    chat = Chat(settings)
    try:
        # The recorded reports, if the evaluation was made with these settings
        graph, reports = prepare(chat, Recorder(settings["provider"]), 1)
    except Unrecorded:
        graph, reports = prepare(chat, None, 1, reports=False)
        print("(The community reports aren't recorded for these settings, so there are none.)")
    recorder = Recorder(settings["provider"], carol.Model(settings).post, record=False)

    def on_call(name, arguments, output, error):
        shown = json.dumps(arguments, ensure_ascii=False) if isinstance(arguments, dict) else ""
        print(f"-> {name} {shown}" + (f"\n   error: {output}" if error else ""))
        if args.verbose and not error:
            print("   " + output.replace("\n", "\n   "))

    async def run():
        from edgecase.integrations.mcp import make_server
        from mcp import Client

        async with Client(make_server(graph, name=NAME, reports=reports)) as client:
            tools = (await client.list_tools()).tools
            system = AGENT_PROMPT.format(instructions=client.instructions)
            semaphore = asyncio.Semaphore(1)
            return await agent(
                args.question, client, tools, system, chat, recorder, semaphore, "ask", on_call
            )

    found = asyncio.run(run())
    if found.get("gave_up"):
        print(f"(No answer after {MAX_TURNS} turns.)")
    print(found["answer"])


def do_status(args):
    questions = carol.read_json(QUESTIONS)["questions"]
    print(f"{len(questions)} questions")
    if not RUN.exists():
        print("No evaluation recorded yet")
        return
    settings = carol.read_json(RUN)["evaluate"]
    print(f"Evaluating {settings['provider']} {settings['model']}, from {settings['started']}")
    print(f"{len(carol.read_jsonl(REPLIES))} replies recorded")
    if RESULTS.exists():
        results = carol.read_json(RESULTS)
        print(f"{RESULTS} has {len(results['questions'])} questions:")
        print("\n".join(summary(results["questions"])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    steps = parser.add_subparsers(dest="step", required=True)
    ask = steps.add_parser("ask", help="have the agent answer a question")
    ask.add_argument("question")
    ask.add_argument("--verbose", action="store_true", help="print what the tools return")
    evaluate_ = steps.add_parser("evaluate", help="evaluate the retrievers and the agent")
    evaluate_.add_argument("--limit", type=int, help="ask only the first N questions")
    evaluate_.add_argument(
        "--retrieval-only", action="store_true", help="only see whether the contexts hold answers"
    )
    for step, required in [(ask, True), (evaluate_, False)]:
        step.add_argument("--provider", choices=sorted(carol.ENDPOINTS), required=required)
        step.add_argument("--model", required=required)
        step.add_argument("--base-url", help="the API's URL, for an OpenAI-compatible server")
        step.add_argument("--api-key-env", help="the environment variable holding the key")
        step.add_argument(
            "--temperature", default="0", help='the temperature, or "none" to send none'
        )
        step.add_argument(
            "--max-tokens",
            type=int,
            default=None,
            help="the longest reply (Anthropic needs one, and has 8192 if not given)",
        )
        step.add_argument("--workers", type=int, default=4, help="requests at once")
    steps.add_parser("status", help="say how far the evaluation has got")
    args = parser.parse_args(argv)
    if getattr(args, "provider", None) is not None and (args.model is None):
        parser.error("--provider needs --model")
    if getattr(args, "provider", None) == "anthropic" and args.max_tokens is None:
        args.max_tokens = 8192
    {"ask": do_ask, "evaluate": do_evaluate, "status": do_status}[args.step](args)


if __name__ == "__main__":
    main()
