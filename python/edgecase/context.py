"""A graph as text for a language model's prompt: the `Context` that `Graph.to_context()` returns,
the layouts it writes, and the reports on communities that can go before them."""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

__all__ = ["Context"]

FORMATS = ("tables", "triples", "json", "markdown")

# The rank column's name when nodes are ranked by degree, as GraphRAG's local search names it
DEGREE_COLUMN = "number of relationships"

# Each layout's own columns, which an attribute of the same name doesn't repeat
NODE_COLUMNS = ("id", "entity", "description")
EDGE_COLUMNS = ("id", "source", "target", "description", "weight")
REPORT_COLUMNS = ("id", "title", "content")


class Context(str):
    """
    A graph written as text for a language model's prompt, with the nodes and edges it holds.

    `Graph.to_context()` returns a `Context`. It's a `str`, so it goes into a prompt the way
    any text does (in an f-string, with `+`, or as a message's content), and `print()` shows it
    as it is. It also says what it holds, which matters when `max_tokens=` left some of the
    graph out:

    - `node_ids`: the IDs of the nodes it holds, highest-ranked first;
    - `edge_ids`: the IDs of the edges it holds, in the order they're written;
    - `report_ids`: the communities whose reports it holds, as `Graph.community_context()`
      and `Retrieval.to_context()` write them (empty otherwise);
    - `tokens`: its length in tokens, as `to_context()` counted them;
    - `truncated`: whether nodes were left out to keep within `max_tokens=`.

    String methods, and joining it to other text, give a plain `str`.

    See Also
    --------
    Graph.to_context : Write the graph as text for a language model's prompt.
    Retrieval : The part of a graph that a question is about, which `to_context()` writes.
    Graph.community_context : Write reports on the graph's communities.

    Examples
    --------
    ```{python}
    import edgecase as ec

    carol = ec.Graph().add_nodes(["Scrooge", "Bob Cratchit", "Tiny Tim"])
    carol.add_edges(
        [("Scrooge", "Bob Cratchit"), ("Bob Cratchit", "Tiny Tim")]
    )
    context = carol.to_context()
    print(context)
    ```

    Bob Cratchit comes first, as the entities are ranked by their number of relationships.
    The IDs say which nodes and edges the text holds, and the labels name them:

    ```{python}
    [carol.get_label_from_id(n) for n in context.node_ids], context.edge_ids
    ```

    Written whole, as tables with each entity's description, `christmas_carol()` is about
    50,000 tokens, and even as triples it's about 3,800. With `max_tokens=`, the text keeps
    the nodes ranked highest that fit, and the edges among them, and says what it kept:

    ```{python}
    book = ec.christmas_carol()
    short = book.to_context("triples", max_tokens=300)
    short.tokens, short.truncated, len(short.node_ids), len(short.edge_ids)
    ```

    The 13 nodes kept are Scrooge and the 12 with the most relationships after him, and the
    text starts with his. The book's edges have no `rel`, so each says "related to":

    ```{python}
    for line in short.splitlines()[:4]:
        print(line)
    ```
    """

    node_ids: list[int]
    edge_ids: list[int]
    tokens: int
    truncated: bool
    report_ids: list[int]

    def __new__(
        cls,
        text: str = "",
        node_ids: Optional[list[int]] = None,
        edge_ids: Optional[list[int]] = None,
        tokens: int = 0,
        truncated: bool = False,
        report_ids: Optional[list[int]] = None,
    ) -> "Context":
        context = super().__new__(cls, text)
        context.node_ids = list(node_ids or [])
        context.edge_ids = list(edge_ids or [])
        context.tokens = tokens
        context.truncated = truncated
        context.report_ids = list(report_ids or [])
        return context

    def __reduce__(self):
        # `str` pickles only its text, which would lose what the context holds
        return (
            Context,
            (
                str(self),
                self.node_ids,
                self.edge_ids,
                self.tokens,
                self.truncated,
                self.report_ids,
            ),
        )


def estimate_tokens(text: str) -> int:
    """The rough number of tokens in `text`: one for every four characters, rounded up."""
    return -(-len(text) // 4)


@dataclass
class Entity:
    """A node, as `to_context()` writes it."""

    id: int
    label: str
    description: Any
    rank: Any
    attrs: dict = field(default_factory=dict)


@dataclass
class Relationship:
    """An edge, as `to_context()` writes it."""

    id: int
    source: int
    target: int
    source_label: str
    target_label: str
    description: Any
    weight: float
    rel: Any
    attrs: dict = field(default_factory=dict)


@dataclass
class Report:
    """A report on a community, as a context writes it before the entities."""

    id: int
    title: str
    content: str


class Rows:
    """Every node and edge of a graph as `to_context()` writes them, ranked, from which the
    rows of any part of the graph can be taken in that order."""

    def __init__(
        self,
        entities: list[Entity],
        relationships: list[Relationship],
        rank_column: str,
        node_attrs: list[str],
        edge_attrs: list[str],
    ) -> None:
        self.entities = entities
        self.relationships = relationships
        self.rank_column = rank_column
        self.node_attrs = node_attrs
        self.edge_attrs = edge_attrs
        self._place = {e.id: i for i, e in enumerate(entities)}
        self._at: dict[int, list[int]] = {}
        for i, r in enumerate(relationships):
            self._at.setdefault(r.source, []).append(i)
            if r.target != r.source:
                self._at.setdefault(r.target, []).append(i)

    def among(self, node_ids) -> tuple[list[Entity], list[Relationship]]:
        """The entities of `node_ids`, in rank order, and the relationships among them, in
        their order."""
        keep = set(node_ids)
        entities = [self.entities[i] for i in sorted(self._place[n] for n in keep)]
        found = {
            i
            for n in keep
            for i in self._at.get(n, ())
            if self.relationships[i].source in keep and self.relationships[i].target in keep
        }
        return entities, [self.relationships[i] for i in sorted(found)]


_BREAKS = re.compile(r"\s*[\r\n]+\s*")


def text(value: Any) -> str:
    """A value as text for one line: nothing for `None`, a list's items joined by `"; "`, and
    line breaks as spaces."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set, frozenset)):
        return "; ".join(text(v) for v in value if v is not None)
    value = str(value)
    # Most values have no line breaks, and checking for one is much quicker than the pattern
    if "\n" not in value and "\r" not in value:
        return value
    return _BREAKS.sub(" ", value)


def _cells(entity: Entity, node_attrs: list[str]) -> list[str]:
    return [
        str(entity.id),
        text(entity.label),
        text(entity.description),
        text(entity.rank),
        *(text(entity.attrs.get(name)) for name in node_attrs),
    ]


def _edge_cells(rel: Relationship, edge_attrs: list[str]) -> list[str]:
    return [
        str(rel.id),
        text(rel.source_label),
        text(rel.target_label),
        text(rel.description),
        str(rel.weight),
        *(text(rel.attrs.get(name)) for name in edge_attrs),
    ]


def _report_cells(report: Report) -> list[str]:
    return [str(report.id), text(report.title), text(report.content).strip()]


def _tables(reports, entities, relationships, rank_column, node_attrs, edge_attrs) -> str:
    # GraphRAG's local search layout: a "-----Name-----" line, then rows of "|"-delimited cells
    sections = []
    if reports:
        sections.append(
            [
                "-----Reports-----",
                "|".join(REPORT_COLUMNS),
                *("|".join(_report_cells(r)) for r in reports),
            ]
        )
    if entities:
        sections.append(
            [
                "-----Entities-----",
                "|".join([*NODE_COLUMNS, rank_column, *node_attrs]),
                *("|".join(_cells(e, node_attrs)) for e in entities),
            ]
        )
    if relationships:
        sections.append(
            [
                "-----Relationships-----",
                "|".join([*EDGE_COLUMNS, *edge_attrs]),
                *("|".join(_edge_cells(r, edge_attrs)) for r in relationships),
            ]
        )
    return "\n\n".join("\n".join(lines) for lines in sections)


def _markdown(reports, entities, relationships, rank_column, node_attrs, edge_attrs) -> str:
    def table(title: str, header: list[str], rows: list[list[str]]) -> str:
        def row(cells: list[str]) -> str:
            return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"

        lines = [f"## {title}", "", row(header), "|" + "---|" * len(header)]
        return "\n".join(lines + [row(cells) for cells in rows])

    sections = []
    if reports:
        sections.append(table("Reports", list(REPORT_COLUMNS), [_report_cells(r) for r in reports]))
    if entities:
        sections.append(
            table(
                "Entities",
                [*NODE_COLUMNS, rank_column, *node_attrs],
                [_cells(e, node_attrs) for e in entities],
            )
        )
    if relationships:
        sections.append(
            table(
                "Relationships",
                [*EDGE_COLUMNS, *edge_attrs],
                [_edge_cells(r, edge_attrs) for r in relationships],
            )
        )
    return "\n\n".join(sections)


def _triples(reports, entities, relationships, rank_column, node_attrs, edge_attrs) -> str:
    # A report is a line of its own, before the triples. A node's attributes are triples of
    # their own, and an edge's follow its triple in braces
    lines = []
    for e in entities:
        for name in node_attrs:
            value = e.attrs.get(name)
            if value is not None:
                lines.append(f"({text(e.label)}, {name}, {text(value)})")
    for r in relationships:
        rel = text(r.rel) if r.rel is not None else "related to"
        line = f"({text(r.source_label)}, {rel}, {text(r.target_label)})"
        shown = []
        for name in edge_attrs:
            value = r.weight if name == "weight" else r.attrs.get(name)
            if value is not None:
                shown.append(f"{name}: {text(value)}")
        lines.append(f"{line} {{{', '.join(shown)}}}" if shown else line)
    written = []
    for r in reports:
        # A report titled after its community, as untitled ones are, isn't titled twice
        head = f"Community {r.id}"
        if text(r.title) not in ("", head):
            head += f", {text(r.title)}"
        written.append(f"{head}: {text(r.content).strip()}")
    return "\n\n".join(part for part in ("\n".join(written), "\n".join(lines)) if part)


def _json(reports, entities, relationships, rank_column, node_attrs, edge_attrs) -> str:
    out: dict[str, Any] = {}
    if reports:
        out["reports"] = [{"id": r.id, "title": r.title, "content": r.content} for r in reports]
    out |= {
        "entities": [
            {
                "id": e.id,
                "entity": e.label,
                "description": e.description,
                rank_column: e.rank,
                **{name: e.attrs.get(name) for name in node_attrs},
            }
            for e in entities
        ],
        "relationships": [
            {
                "id": r.id,
                "source": r.source_label,
                "target": r.target_label,
                "description": r.description,
                "weight": r.weight,
                **{name: r.attrs.get(name) for name in edge_attrs},
            }
            for r in relationships
        ],
    }
    return json.dumps(out, indent=2, ensure_ascii=False, default=str)


_WRITERS = {"tables": _tables, "triples": _triples, "json": _json, "markdown": _markdown}


def build(
    entities: list[Entity],
    relationships: list[Relationship],
    *,
    format: str,
    rank_column: str,
    node_attrs: list[str],
    edge_attrs: list[str],
    max_tokens: Optional[int],
    count_tokens: Callable[[str], int],
    reports: Sequence[Report] = (),
) -> Context:
    """The context for the first `k` of the `reports` and then `entities` (which are in rank
    order), and the `relationships` among the entities kept (in the order to write them), with
    `k` as large as keeps the text within `max_tokens`."""
    write = _WRITERS[format]
    reports = list(reports)
    n_reports = len(reports)
    position = {e.id: i for i, e in enumerate(entities)}
    # The number of items an edge needs before it's in: the reports, and one more than its
    # lower end's place
    needs = [n_reports + max(position[r.source], position[r.target]) + 1 for r in relationships]
    # The edges in the order they come in as k grows, so that an attempt finds the ones it
    # keeps without looking at the rest
    by_need = sorted(range(len(relationships)), key=needs.__getitem__)
    sorted_needs = [needs[i] for i in by_need]

    def attempt(k: int) -> tuple[str, list[Relationship], int]:
        if k == 0:
            return "", [], 0
        kept = [relationships[i] for i in sorted(by_need[: bisect_right(sorted_needs, k)])]
        written = write(
            reports[:k],
            entities[: max(k - n_reports, 0)],
            kept,
            rank_column,
            node_attrs,
            edge_attrs,
        )
        tokens = count_tokens(written)
        if isinstance(tokens, bool) or not isinstance(tokens, int):
            raise TypeError(f"count_tokens= must return an int; got {type(tokens).__name__}")
        return written, kept, tokens

    total = n_reports + len(entities)
    if max_tokens is None:
        k = total
        written, kept, tokens = attempt(k)
    else:
        # Each item added only adds lines, so the text grows with k. The largest k that fits
        # is found by doubling k until the text doesn't fit and then halving between the last
        # two, so a small budget on a large graph never writes the whole graph
        low, best, high = 0, attempt(0), total
        while low < high:
            size = min(max(2 * low, 1), high)
            found = attempt(size)
            if found[2] > max_tokens:
                high = size - 1
                break
            low, best = size, found
        while low < high:
            middle = (low + high + 1) // 2
            found = attempt(middle)
            if found[2] <= max_tokens:
                low, best = middle, found
            else:
                high = middle - 1
        k = low
        written, kept, tokens = best
    return Context(
        written,
        [e.id for e in entities[: max(k - n_reports, 0)]],
        [r.id for r in kept],
        tokens,
        k < n_reports + len(entities),
        [r.id for r in reports[:k]],
    )
