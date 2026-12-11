"""
Make the bundled knowledge graph of *A Christmas Carol*, as Microsoft GraphRAG makes one.

GraphRAG's indexer has a language model read a book a text unit (a chunk) at a time and write
out the entities and relationships in it, merges the mentions of each, and has the model
summarize their descriptions. This script does the same, with GraphRAG's own prompts (from
v3.3.0, in `scripts/christmas_carol/graphrag_prompts.json`) and a model of your choice, and
records everything the model writes. `ec.christmas_carol()` and `ec.christmas_carol_extraction()`
are built from the records, so nothing in EdgeCase's docs or tests calls a model.

Run it from the repository root, with EdgeCase's environment, a step at a time:

    python scripts/extract_christmas_carol.py text
    python scripts/extract_christmas_carol.py extract --provider anthropic --model MODEL
    python scripts/extract_christmas_carol.py summarize --provider anthropic --model MODEL
    python scripts/extract_christmas_carol.py build

- `text` downloads Project Gutenberg's eBook #46, keeps the five staves (leaving out
  Gutenberg's header and footer, the contents and the preface), joins each paragraph's lines,
  and cuts the staves into text units of whole paragraphs, each at most 1,200 tokens (estimated
  as `Graph.to_context()` does, a token for every four characters) and none across two staves.
  It writes `scripts/christmas_carol/text_units.json`, which is committed, so it needn't be run
  again.
- `extract` sends GraphRAG's extraction prompt for each text unit, then its one "gleaning" (a
  second message saying that many entities were missed), and appends the model's replies to
  `extraction.jsonl` as each text unit finishes. A run that stops picks up where it left off,
  and `--limit N` does only the first N text units, to try a model out.
- `summarize` merges the mentions as `ec.christmas_carol()` does, then has the model summarize
  the descriptions of each entity and relationship that has more than one, with GraphRAG's
  summary prompt, appending to `summaries.jsonl`. It picks up where it left off too.
- `build` parses the replies as GraphRAG does and writes
  `python/edgecase/data/christmas_carol.json.gz`, which the package loads. It needs no model.
- `status` says how far the run has got.

The settings of a run are kept in `scripts/christmas_carol/run.json`, and a step refuses to go on
with different ones, so that the records are all from one model. To start again, delete
`run.json` with the records.

Two providers are spoken to over plain HTTP, with nothing to install:

- `--provider anthropic`: the Messages API, with the key in `ANTHROPIC_API_KEY`;
- `--provider openai`: the Chat Completions API, with the key in `OPENAI_API_KEY`. With
  `--base-url` this reaches any server that speaks it, such as Ollama
  (`http://localhost:11434/v1`, which needs no key) or OpenRouter
  (`https://openrouter.ai/api/v1`, with `--api-key-env OPENROUTER_API_KEY`).
"""

import argparse
import gzip
import hashlib
import html
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECORDS = ROOT / "scripts" / "christmas_carol"
PROMPTS = RECORDS / "graphrag_prompts.json"
TEXT_UNITS = RECORDS / "text_units.json"
RUN = RECORDS / "run.json"
EXTRACTION = RECORDS / "extraction.jsonl"
SUMMARIES = RECORDS / "summaries.jsonl"
OUTPUT = ROOT / "python" / "edgecase" / "data" / "christmas_carol.json.gz"

SOURCE = "https://www.gutenberg.org/cache/epub/46/pg46.txt"
EBOOK = "https://www.gutenberg.org/ebooks/46"
GRAPHRAG = "3.3.0"
MAX_UNIT_TOKENS = 1200

# GraphRAG's defaults for extracting a graph and summarizing descriptions
ENTITY_TYPES = ["organization", "person", "geo", "event"]
MAX_GLEANINGS = 1
MAX_SUMMARY_LENGTH = 500
MAX_INPUT_TOKENS = 4000

# GraphRAG's delimiters, as its extraction prompt asks for them
TUPLE_DELIMITER = "<|>"
RECORD_DELIMITER = "##"
COMPLETION_DELIMITER = "<|COMPLETE|>"

STAVES = ["I", "II", "III", "IV", "V"]

ENDPOINTS = {
    "anthropic": ("https://api.anthropic.com", "ANTHROPIC_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
}


def estimate_tokens(text):
    return -(-len(text) // 4)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# The text ---------------------------------------------------------------------------------------


def staves(book):
    """The five staves of the Gutenberg text, each a list of paragraphs with their lines
    joined."""
    lines = book.replace("\r\n", "\n").split("\n")
    end = next(i for i, line in enumerate(lines) if line.startswith("*** END OF"))
    starts = []
    for number in STAVES:
        heading = f"STAVE {number}:"
        starts.append(next(i for i, line in enumerate(lines) if line.startswith(heading)))
    found = []
    for start, stop in zip(starts, starts[1:] + [end]):
        paragraphs, current = [], []
        for line in lines[start + 1 : stop]:
            if line.strip():
                current.append(line.strip())
            elif current:
                paragraphs.append(join_lines(current))
                current = []
        if current:
            paragraphs.append(join_lines(current))
        found.append(paragraphs)
    return found


def join_lines(lines):
    # A line ending in a dash ("--") runs on into the next without a space
    text = ""
    for line in lines:
        text += line if not text or text.endswith("--") else " " + line
    return re.sub(r"\s+", " ", text).strip()


def text_units(stave_paragraphs):
    """Whole paragraphs, packed into text units of at most MAX_UNIT_TOKENS, within a stave."""
    units = []
    for stave, paragraphs in enumerate(stave_paragraphs, start=1):
        current = []
        for paragraph in paragraphs:
            if current and estimate_tokens("\n\n".join(current + [paragraph])) > MAX_UNIT_TOKENS:
                units.append((stave, "\n\n".join(current)))
                current = []
            current.append(paragraph)
        if current:
            units.append((stave, "\n\n".join(current)))
    return [
        {"id": f"c{i:02d}", "stave": stave, "text": text}
        for i, (stave, text) in enumerate(units, start=1)
    ]


def do_text(args):
    with urllib.request.urlopen(SOURCE, timeout=60) as response:
        raw = response.read()
    units = text_units(staves(raw.decode("utf-8-sig")))
    out = {
        "title": "A Christmas Carol in Prose; Being a Ghost Story of Christmas",
        "author": "Charles Dickens",
        "source": EBOOK,
        "downloaded_from": SOURCE,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "max_tokens": MAX_UNIT_TOKENS,
        "text_units": units,
    }
    write_json(TEXT_UNITS, out)
    tokens = [estimate_tokens(u["text"]) for u in units]
    print(f"{len(units)} text units, of {min(tokens)} to {max(tokens)} tokens; wrote {TEXT_UNITS}")


# The model --------------------------------------------------------------------------------------


class Model:
    """A chat model behind one of the two APIs, spoken to with urllib."""

    def __init__(self, settings):
        self.provider = settings["provider"]
        self.model = settings["model"]
        self.temperature = settings["temperature"]
        self.max_tokens = settings["max_tokens"]
        base, key_env = ENDPOINTS[self.provider]
        self.base_url = (settings.get("base_url") or base).rstrip("/")
        self.key = os.environ.get(settings.get("api_key_env") or key_env)
        if self.provider == "anthropic" and not self.key:
            sys.exit(f"Set {settings.get('api_key_env') or key_env} to the API key")

    def endpoint(self):
        """The URL to post to, and the headers."""
        if self.provider == "anthropic":
            url = f"{self.base_url}/v1/messages"
            headers = {"x-api-key": self.key, "anthropic-version": "2023-06-01"}
        else:
            url = f"{self.base_url}/chat/completions"
            headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        headers["content-type"] = "application/json"
        return url, headers

    def body(self, messages):
        body = {"model": self.model, "messages": messages}
        if self.provider == "anthropic" or self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        if self.temperature is not None:
            body["temperature"] = self.temperature
        return body

    def request(self, messages):
        return (*self.endpoint(), self.body(messages))

    def __call__(self, messages, attempts=8):
        return self.content(self.post(self.body(messages), attempts))

    def post(self, body, attempts=8):
        """The API's reply to a request, as JSON, retrying what can be retried."""
        url, headers = self.endpoint()
        data = json.dumps(body).encode()
        for attempt in range(attempts):
            request = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=600) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")
                if error.code not in (408, 409, 429, 500, 502, 503, 504, 529):
                    raise RuntimeError(f"{error.code} from {url}: {detail}") from None
                wait = retry_after(error.headers) or min(60, 2**attempt)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
                detail = str(error)
                wait = min(60, 2**attempt)
            if attempt == attempts - 1:
                raise RuntimeError(f"gave up on {url} after {attempts} attempts: {detail}")
            time.sleep(wait)

    def content(self, reply):
        if self.provider == "anthropic":
            text = "".join(b.get("text", "") for b in reply["content"] if b["type"] == "text")
            stop = reply.get("stop_reason")
            usage = reply.get("usage", {})
            used = (usage.get("input_tokens"), usage.get("output_tokens"))
        else:
            choice = reply["choices"][0]
            text = choice["message"].get("content") or ""
            stop = choice.get("finish_reason")
            usage = reply.get("usage") or {}
            used = (usage.get("prompt_tokens"), usage.get("completion_tokens"))
        return {"text": text, "stop": stop, "tokens": list(used)}


def retry_after(headers):
    try:
        return min(120, float(headers.get("retry-after")))
    except (TypeError, ValueError):
        return None


def settings_of(args):
    return {
        "provider": args.provider,
        "model": args.model,
        "base_url": args.base_url,
        "api_key_env": args.api_key_env,
        "temperature": None if args.temperature == "none" else float(args.temperature),
        "max_tokens": args.max_tokens,
    }


def check_settings(step, settings, extra, path=None):
    """Record a step's settings in run.json (or `path`), or refuse settings that differ from
    those recorded."""
    path = RUN if path is None else path
    run = read_json(path) if path.exists() else {"graphrag": GRAPHRAG}
    wanted = {**settings, **extra}
    wanted.pop("api_key_env", None)
    if step in run:
        recorded = {k: v for k, v in run[step].items() if k not in ("started", "api_key_env")}
        if recorded != wanted:
            changed = sorted(
                k for k in set(recorded) | set(wanted) if recorded.get(k) != wanted.get(k)
            )
            sys.exit(
                f"{path.name}'s {step} settings differ in {', '.join(changed)}: {recorded}. "
                f"Use the same ones, or delete {path.name} and the records to start again."
            )
    else:
        run[step] = {**wanted, "started": now()}
        write_json(path, run)


# Extracting -------------------------------------------------------------------------------------


def extract_unit(model, prompts, unit, entity_types, max_gleanings):
    """GraphRAG's GraphExtractor: the extraction prompt, then the gleanings, in one
    conversation."""
    messages = [
        {
            "role": "user",
            "content": prompts["extract_graph"].format(
                input_text=unit["text"].strip(), entity_types=",".join(entity_types)
            ),
        }
    ]
    replies = []
    reply = model(messages)
    replies.append(reply)
    messages.append({"role": "assistant", "content": reply["text"]})
    for i in range(max_gleanings):
        messages.append({"role": "user", "content": prompts["continue"]})
        reply = model(messages)
        replies.append(reply)
        messages.append({"role": "assistant", "content": reply["text"]})
        if i >= max_gleanings - 1:
            break
        messages.append({"role": "user", "content": prompts["loop"]})
        # GraphRAG doesn't add the answer to the conversation, so neither does this
        answer = model(messages)
        replies.append({**answer, "loop": True})
        if answer["text"] != "Y":
            break
    return {"text_unit_id": unit["id"], "replies": replies, "finished": now()}


def do_extract(args):
    units = read_json(TEXT_UNITS)["text_units"]
    prompts = read_json(PROMPTS)
    extra = {"entity_types": ENTITY_TYPES, "max_gleanings": MAX_GLEANINGS}
    settings = settings_of(args)
    check_settings("extract", settings, extra)
    model = Model(settings)
    done = {record["text_unit_id"] for record in read_jsonl(EXTRACTION)}
    todo = [u for u in units if u["id"] not in done]
    if args.limit is not None:
        todo = [u for u in units[: args.limit] if u["id"] not in done]
    print(f"{len(done)} of {len(units)} text units done; extracting {len(todo)}")
    lock = threading.Lock()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {
            pool.submit(extract_unit, model, prompts, u, ENTITY_TYPES, MAX_GLEANINGS): u
            for u in todo
        }
        for future in as_completed(futures):
            record = future.result()
            with lock:
                append_jsonl(EXTRACTION, record)
            entities, relationships = parse_record(record)
            cut = any(r["stop"] in ("max_tokens", "length") for r in record["replies"])
            print(
                f"  {record['text_unit_id']}: {len(entities)} entities, "
                f"{len(relationships)} relationships"
                + (" (a reply was cut off by --max-tokens)" if cut else "")
            )


# Parsing ----------------------------------------------------------------------------------------


def clean_str(value):
    """GraphRAG's clean_str: HTML entities unescaped, control characters dropped."""
    return re.sub(r"[\x00-\x1f\x7f-\x9f]", "", html.unescape(value.strip()))


def parse_reply(text, unit_id):
    """The entities and relationships in one reply, by GraphRAG's GraphExtractor rules.

    GraphRAG joins the replies before splitting them, so a reply that ends without a record
    delimiter runs into the next and loses records; each is split on its own here. Records on
    lines of their own, without the delimiter between them, are split too.
    """
    entities, relationships = [], []
    text = text.replace(COMPLETION_DELIMITER, "\n")
    for chunk in text.split(RECORD_DELIMITER):
        for raw in re.split(r"\n(?=\s*\(\s*\")", chunk):
            record = re.sub(r"^\(|\)$", "", raw.strip())
            if not record:
                continue
            fields = record.split(TUPLE_DELIMITER)
            kind = fields[0].strip()
            if kind == '"entity"' and len(fields) >= 4:
                entities.append(
                    (
                        unit_id,
                        clean_str(fields[1].upper()),
                        clean_str(fields[2].upper()),
                        clean_str(fields[3]),
                    )
                )
            elif kind == '"relationship"' and len(fields) >= 5:
                try:
                    weight = float(fields[-1])
                except ValueError:
                    weight = 1.0
                relationships.append(
                    (
                        unit_id,
                        clean_str(fields[1].upper()),
                        clean_str(fields[2].upper()),
                        clean_str(fields[3]),
                        weight,
                    )
                )
    return entities, relationships


def parse_record(record):
    entities, relationships = [], []
    for reply in record["replies"]:
        if reply.get("loop"):
            continue
        found = parse_reply(reply["text"], record["text_unit_id"])
        entities += found[0]
        relationships += found[1]
    return entities, relationships


def extraction(units):
    """Every text unit's parsed records, in the order of the book."""
    records = {r["text_unit_id"]: r for r in read_jsonl(EXTRACTION)}
    missing = [u["id"] for u in units if u["id"] not in records]
    entities, relationships = [], []
    for unit in units:
        if unit["id"] in records:
            found = parse_record(records[unit["id"]])
            entities += found[0]
            relationships += found[1]
    return entities, relationships, missing


# Summarizing ------------------------------------------------------------------------------------


def to_summarize(entities, relationships):
    """What GraphRAG summarizes: each merged entity and relationship with more than one
    description, with its key and its descriptions sorted, as GraphRAG gives them."""
    sys.path.insert(0, str(ROOT / "python"))
    from edgecase.datasets import _merge_extraction

    merged, pairs = _merge_extraction(entities, relationships)
    jobs = []
    for title, entity in merged.items():
        if len(entity["descriptions"]) > 1:
            jobs.append(("entity", [title], sorted(entity["descriptions"])))
    for pair, found in pairs.items():
        if len(found["descriptions"]) > 1:
            jobs.append(("relationship", list(pair), sorted(found["descriptions"])))
    return jobs


def summarize(model, prompt, key, descriptions, max_length, max_input_tokens):
    """GraphRAG's SummarizeExtractor: the descriptions a batch at a time, within
    max_input_tokens, each batch's summary carried into the next."""
    name = json.dumps(key[0] if len(key) == 1 else key, ensure_ascii=False)

    def call(batch):
        text = prompt.format(
            entity_name=name,
            description_list=json.dumps(sorted(batch), ensure_ascii=False),
            max_length=max_length,
        )
        return model([{"role": "user", "content": text}])

    usable = max_input_tokens - estimate_tokens(prompt)
    collected, replies = [], []
    for i, description in enumerate(descriptions):
        usable -= estimate_tokens(description)
        collected.append(description)
        last = i == len(descriptions) - 1
        if (usable < 0 and len(collected) > 1) or last:
            reply = call(collected)
            replies.append(reply)
            if not last:
                collected = [reply["text"]]
                usable = max_input_tokens - estimate_tokens(prompt) - estimate_tokens(reply["text"])
    return replies


def do_summarize(args):
    units = read_json(TEXT_UNITS)["text_units"]
    entities, relationships, missing = extraction(units)
    if missing:
        sys.exit(f"{len(missing)} text units aren't extracted yet, from {missing[0]}")
    prompt = read_json(PROMPTS)["summarize_descriptions"]
    extra = {"max_length": MAX_SUMMARY_LENGTH, "max_input_tokens": MAX_INPUT_TOKENS}
    settings = settings_of(args)
    check_settings("summarize", settings, extra)
    model = Model(settings)
    done = {(r["kind"], tuple(r["key"]), tuple(r["descriptions"])) for r in read_jsonl(SUMMARIES)}
    jobs = [
        j
        for j in to_summarize(entities, relationships)
        if (j[0], tuple(j[1]), tuple(j[2])) not in done
    ]
    if args.limit is not None:
        jobs = jobs[: args.limit]
    print(f"{len(done)} summaries done; writing {len(jobs)}")

    def run(job):
        kind, key, descriptions = job
        replies = summarize(model, prompt, key, descriptions, MAX_SUMMARY_LENGTH, MAX_INPUT_TOKENS)
        return {
            "kind": kind,
            "key": key,
            "descriptions": descriptions,
            "summary": replies[-1]["text"].strip(),
            "replies": replies,
            "finished": now(),
        }

    lock = threading.Lock()
    with ThreadPoolExecutor(args.workers) as pool:
        for count, future in enumerate(as_completed([pool.submit(run, j) for j in jobs]), 1):
            record = future.result()
            with lock:
                append_jsonl(SUMMARIES, record)
            if count % 25 == 0 or count == len(jobs):
                print(f"  {count} of {len(jobs)}")


# Building ---------------------------------------------------------------------------------------


def build():
    """The package's data: the text units, the parsed records and the summaries."""
    text = read_json(TEXT_UNITS)
    units = text["text_units"]
    entities, relationships, missing = extraction(units)
    if missing:
        raise SystemExit(f"{len(missing)} text units aren't extracted yet, from {missing[0]}")
    summaries = {(r["kind"], tuple(r["key"])): r for r in read_jsonl(SUMMARIES)}
    found = {"entities": [], "relationships": []}
    stale = []
    for kind, key, descriptions in to_summarize(entities, relationships):
        record = summaries.get((kind, tuple(key)))
        if record is None or record["descriptions"] != descriptions:
            stale.append(key)
            continue
        found["entities" if kind == "entity" else "relationships"].append([*key, record["summary"]])
    if stale:
        raise SystemExit(f"{len(stale)} summaries are missing or out of date, from {stale[0]}")
    run = read_json(RUN)
    return {
        "title": text["title"],
        "author": text["author"],
        "source": text["source"],
        "run": run,
        "text_units": units,
        "entities": [list(row) for row in entities],
        "relationships": [list(row) for row in relationships],
        "summaries": found,
    }


def do_build(args):
    data = build()
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    # A fixed mtime, so that the same records give the same bytes
    with open(OUTPUT, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0) as out:
        out.write(payload)
    print(
        f"{len(data['text_units'])} text units, {len(data['entities'])} entity and "
        f"{len(data['relationships'])} relationship records; wrote {OUTPUT} "
        f"({OUTPUT.stat().st_size / 1024:.0f} KB)"
    )


def do_status(args):
    if not TEXT_UNITS.exists():
        print("No text units yet: run `text`")
        return
    units = read_json(TEXT_UNITS)["text_units"]
    entities, relationships, missing = extraction(units)
    print(f"Extracted {len(units) - len(missing)} of {len(units)} text units")
    if RUN.exists():
        for step, settings in read_json(RUN).items():
            if isinstance(settings, dict):
                print(
                    f"  {step}: {settings['provider']} {settings['model']}, from {settings['started']}"
                )
    print(f"{len(entities)} entity and {len(relationships)} relationship records")
    if not missing:
        jobs = to_summarize(entities, relationships)
        done = {
            (r["kind"], tuple(r["key"]), tuple(r["descriptions"])) for r in read_jsonl(SUMMARIES)
        }
        left = sum((k, tuple(key), tuple(d)) not in done for k, key, d in jobs)
        print(f"Summarized {len(jobs) - left} of {len(jobs)}")


# Files ------------------------------------------------------------------------------------------


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def append_jsonl(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("text", help="download the book and cut it into text units")
    for name, help in [
        ("extract", "extract the entities and relationships from each text unit"),
        ("summarize", "summarize the merged descriptions"),
    ]:
        step = steps.add_parser(name, help=help)
        step.add_argument("--provider", choices=sorted(ENDPOINTS), required=True)
        step.add_argument("--model", required=True)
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
        step.add_argument("--limit", type=int, help="do only this many")
    steps.add_parser("build", help="write the package's data from the records")
    steps.add_parser("status", help="say how far the run has got")
    args = parser.parse_args(argv)
    if getattr(args, "provider", None) == "anthropic" and args.max_tokens is None:
        args.max_tokens = 8192
    {
        "text": do_text,
        "extract": do_extract,
        "summarize": do_summarize,
        "build": do_build,
        "status": do_status,
    }[args.step](args)


if __name__ == "__main__":
    main()
