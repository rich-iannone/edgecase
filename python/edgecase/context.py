"""A graph as text for a language model's prompt: the `Context` that `Graph.to_context()` returns,
and the layouts it writes."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

__all__ = ["Context"]

FORMATS = ("tables", "triples", "json", "markdown")

# The rank column's name when nodes are ranked by degree, as GraphRAG's local search names it
DEGREE_COLUMN = "number of relationships"

# Each layout's own columns, which an attribute of the same name doesn't repeat
NODE_COLUMNS = ("id", "entity", "description")
EDGE_COLUMNS = ("id", "source", "target", "description", "weight")


class Context(str):
    """
    A graph written as text for a language model's prompt, with the nodes and edges it holds.

    `Graph.to_context()` returns a `Context`. It's a `str`, so it goes into a prompt the way
    any text does (in an f-string, with `+`, or as a message's content), and `print()` shows it
    as it is. It also says what it holds, which matters when `max_tokens=` left some of the
    graph out:

    - `node_ids`: the IDs of the nodes it holds, highest-ranked first;
    - `edge_ids`: the IDs of the edges it holds, in the order they're written;
    - `tokens`: its length in tokens, as `to_context()` counted them;
    - `truncated`: whether nodes were left out to keep within `max_tokens=`.

    String methods, and joining it to other text, give a plain `str`.

    Examples
    --------
    ```{python}
    import edgecase as ec

    carol = ec.Graph().add_nodes(["Scrooge", "Bob Cratchit", "Tiny Tim"])
    carol.add_edges([("Scrooge", "Bob Cratchit"), ("Bob Cratchit", "Tiny Tim")])
    context = carol.to_context()
    print(context)
    ```

    The IDs say which nodes and edges the text holds, and the labels name them:

    ```{python}
    [carol.get_label_from_id(n) for n in context.node_ids], context.edge_ids
    ```
    """

    node_ids: list[int]
    edge_ids: list[int]
    tokens: int
    truncated: bool

    def __new__(
        cls,
        text: str = "",
        node_ids: Optional[list[int]] = None,
        edge_ids: Optional[list[int]] = None,
        tokens: int = 0,
        truncated: bool = False,
    ) -> "Context":
        context = super().__new__(cls, text)
        context.node_ids = list(node_ids or [])
        context.edge_ids = list(edge_ids or [])
        context.tokens = tokens
        context.truncated = truncated
        return context

    def __reduce__(self):
        # `str` pickles only its text, which would lose what the context holds
        return (
            Context,
            (str(self), self.node_ids, self.edge_ids, self.tokens, self.truncated),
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


def text(value: Any) -> str:
    """A value as text for one line: nothing for `None`, a list's items joined by `"; "`, and
    line breaks as spaces."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set, frozenset)):
        return "; ".join(text(v) for v in value if v is not None)
    return re.sub(r"\s*[\r\n]+\s*", " ", str(value))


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


def _tables(entities, relationships, rank_column, node_attrs, edge_attrs) -> str:
    # GraphRAG's local search layout: a "-----Name-----" line, then rows of "|"-delimited cells
    sections = [
        [
            "-----Entities-----",
            "|".join([*NODE_COLUMNS, rank_column, *node_attrs]),
            *("|".join(_cells(e, node_attrs)) for e in entities),
        ]
    ]
    if relationships:
        sections.append(
            [
                "-----Relationships-----",
                "|".join([*EDGE_COLUMNS, *edge_attrs]),
                *("|".join(_edge_cells(r, edge_attrs)) for r in relationships),
            ]
        )
    return "\n\n".join("\n".join(lines) for lines in sections)


def _markdown(entities, relationships, rank_column, node_attrs, edge_attrs) -> str:
    def table(title: str, header: list[str], rows: list[list[str]]) -> str:
        def row(cells: list[str]) -> str:
            return "| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |"

        lines = [f"## {title}", "", row(header), "|" + "---|" * len(header)]
        return "\n".join(lines + [row(cells) for cells in rows])

    sections = [
        table(
            "Entities",
            [*NODE_COLUMNS, rank_column, *node_attrs],
            [_cells(e, node_attrs) for e in entities],
        )
    ]
    if relationships:
        sections.append(
            table(
                "Relationships",
                [*EDGE_COLUMNS, *edge_attrs],
                [_edge_cells(r, edge_attrs) for r in relationships],
            )
        )
    return "\n\n".join(sections)


def _triples(entities, relationships, rank_column, node_attrs, edge_attrs) -> str:
    # A node's attributes are triples of their own, and an edge's follow its triple in braces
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
    return "\n".join(lines)


def _json(entities, relationships, rank_column, node_attrs, edge_attrs) -> str:
    out = {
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
) -> Context:
    """The context for the top `k` of `entities` (which are in rank order) and the
    `relationships` among them (in the order to write them), with `k` as large as keeps the text
    within `max_tokens`."""
    write = _WRITERS[format]
    position = {e.id: i for i, e in enumerate(entities)}
    # The number of top nodes an edge needs before it's in: one more than its lower end's place
    needs = [max(position[r.source], position[r.target]) + 1 for r in relationships]

    def attempt(k: int) -> tuple[str, list[Relationship], int]:
        if k == 0:
            return "", [], 0
        kept = [r for r, n in zip(relationships, needs) if n <= k]
        written = write(entities[:k], kept, rank_column, node_attrs, edge_attrs)
        tokens = count_tokens(written)
        if isinstance(tokens, bool) or not isinstance(tokens, int):
            raise TypeError(f"count_tokens= must return an int; got {type(tokens).__name__}")
        return written, kept, tokens

    k = len(entities)
    written, kept, tokens = attempt(k)
    if max_tokens is not None and tokens > max_tokens:
        # Each node added only adds lines, so the text grows with k, and the largest k that
        # fits is found by halving
        low, high = 0, k - 1
        best = attempt(0)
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
        [e.id for e in entities[:k]],
        [r.id for r in kept],
        tokens,
        k < len(entities),
    )
