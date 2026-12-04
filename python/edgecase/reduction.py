"""The summaries that `Graph.plot(reduce=...)` draws of a graph too large to draw whole."""

import base64
import gzip
import heapq
import json
import math
import re
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from edgecase import _core as rust
from edgecase.svg_renderer import SVG_ELEMENTS_MAX

# The most blocks that a summary of communities has, the largest
BLOCKS_MAX = 500

# The most nodes that a sample has
SAMPLE_MAX = 2_000

# The most children that a block of a summary that opens has before they are split into blocks of
# their own, as `_core.block_tree()`'s
LEVEL_MAX = 20_000

# Each kind of reduction, with its options and their defaults: a core of at most as many nodes
# and edges as are drawn as SVG elements. Each can draw the whole graph behind the summary, as an
# image, with "backdrop" (see `_core.draw_backdrop()`), and a summary of communities can open into
# its blocks' members in the viewer, with "open"
_KINDS: Dict[str, Dict[str, Any]] = {
    "communities": {
        "by": None,
        "resolution": 1.0,
        "max": BLOCKS_MAX,
        "backdrop": False,
        "open": False,
    },
    "core": {"k": None, "max": SVG_ELEMENTS_MAX, "backdrop": False},
    "ego": {"nodes": None, "radius": 1, "backdrop": False},
    "sample": {"by": None, "resolution": 1.0, "max": SAMPLE_MAX, "seed": 42, "backdrop": False},
}


def reduce_options(reduce: Any) -> Tuple[str, Dict[str, Any]]:
    """The kind of reduction that `reduce` (as `plot()` takes it) asks for, and its options, with
    the defaults for those it leaves out."""
    if isinstance(reduce, str):
        kind, given = reduce, {}
    elif isinstance(reduce, dict):
        given = dict(reduce)
        kind = given.pop("to", None)
        if kind is None:
            raise ValueError(
                "reduce: a dict needs the kind of reduction under 'to', e.g. "
                "{'to': 'communities', 'by': 'dept'}"
            )
    else:
        raise TypeError(
            f"reduce must be a string or a dict, not {type(reduce).__name__}; e.g. "
            "reduce='communities'"
        )
    if kind not in _KINDS:
        kinds = ", ".join(repr(k) for k in _KINDS)
        raise ValueError(f"Unknown reduce {kind!r}; use {kinds}")
    if "open" in given and kind != "communities":
        raise ValueError(
            f"reduce: 'open' opens the blocks of a summary of communities, and {kind!r} has none; "
            "use {'to': 'communities', 'open': True}"
        )
    unknown = sorted(set(given) - set(_KINDS[kind]), key=str)
    if unknown:
        known = ", ".join(repr(k) for k in ["to", *_KINDS[kind]])
        raise ValueError(f"reduce: unknown option {unknown[0]!r} for {kind!r}; it takes {known}")
    return kind, {**_KINDS[kind], **given}


def reduced(graph: Any, reduce: Any) -> Tuple[Any, Dict[str, Any]]:
    """The summary graph of `graph` that `reduce` asks for, and a note of what was reduced and by
    how much: the kind, the graph's nodes and edges, and what the summary shows of them. With
    the option `"backdrop"`, the note has under `"backdrop"` what places the graph behind the
    summary (see `backdrop_anchors()`), and with `"open"`, under `"open"` what the viewer's levels
    are made from (see `level_host()`)."""
    kind, options = reduce_options(reduce)
    backdrop = options["backdrop"]
    opened = options.get("open", False)
    for name, value in (("backdrop", backdrop), ("open", opened)):
        if not isinstance(value, bool):
            raise TypeError(f"reduce: {name!r} must be True or False, not {value!r}")
    if kind == "core":
        summary, note = _core(graph, options["k"], options["max"])
    elif kind == "ego":
        summary, note = _ego(graph, options["nodes"], options["radius"])
    elif kind == "sample":
        summary, note = _sample(
            graph, options["by"], options["resolution"], options["max"], options["seed"]
        )
    else:
        summary, note = _communities(
            graph, options["by"], options["resolution"], options["max"], opened
        )
    shown = note.pop("blocks_shown", None)
    if backdrop:
        note["backdrop"] = shown or True
    if not opened:
        note.pop("open", None)
    return summary, note


def level_tree(graph: Any, opened: Dict[str, Any]) -> Any:
    """The tree of blocks under the summary of `graph` (`_core.block_tree()`), from what
    `reduced()` notes under `"open"`, which the viewer's levels are made from."""
    return rust.block_tree(
        graph._graph, opened["blocks"], opened["levels"] or None, LEVEL_MAX, opened["resolution"]
    )


def level_host(
    scene: Any, graph: Any, opened: Dict[str, Any], tree: Any, seed: Any, forces: Any
) -> Any:
    """What builds the chunks of the levels that the summary `scene` of `graph` opens into in the
    viewer, and their tooltips (see `_core.level_host()`), from what `reduced()` notes under
    `"open"` and its `tree` (see `level_tree()`): its pieces laid out in the scene's discs from
    `plot()`'s `seed` under its `forces` (but those of a cluster, which the blocks have none of),
    each block named by its summary's name, its value of the level of `"by"` that made it, or its
    hub."""
    drawn, names, heads, pieces = _level_args(opened, tree, forces)
    return rust.level_host(graph._graph, scene, tree, drawn, names, heads, seed, pieces)


# Where the HTML of a summary that opens has its levels, which `Levels` gives for where it goes
LEVELS_MARK = "<!--ec-levels-->"
# The most that the scripts of the levels in a page take, but what they hold, and what each
# block's place in them takes
_TAG_BYTES = 256
_RUN_BYTES = 64


def _b64(n: int) -> int:
    """The length of `n` bytes in base64."""
    return -(-n // 3) * 4


class Levels:
    """The levels that a summary opens into in the viewer (W15), from `level_host()`, as each
    place that the viewer runs in has them. While they fit in `budget` bytes, as base64 has
    them, the page has all of them; past that (`hosted`), the page has the top level, and the
    blocks come as they open: from the kernel, which builds each one then, for the widget (see
    `reply()`), or from files beside a saved page (see `write()`). Where neither is, the page
    has those that fit (see `markup()`).

    Whether they fit is told from about the least that they take, before any is built, so that
    a large summary's first frame waits for none of them; and otherwise from them all, built,
    which are kept for wherever they go.

    The kernel, as the view says that a block opens, lays out its child blocks' pieces in the
    background (see `_lay_ahead()`), so that they are only built when they are asked for. The
    host is one caller's at a time (see `_held()`)."""

    def __init__(self, host: Any, budget: int) -> None:
        self._host = host
        self._budget = budget
        # Each block's chunk and its tooltips gzipped, as they are built
        self._built: Dict[int, Tuple[bytes, bytes]] = {}
        self._markup: Optional[str] = None
        # Whether the host is in use, the callers waiting for it that aren't the layout ahead,
        # the blocks opened whose children's pieces are to be laid out ahead, and the thread
        # that lays them out
        self._turn = threading.Condition()
        self._busy = False
        self._asking = 0
        self._ahead: List[int] = []
        self._worker: Optional[threading.Thread] = None
        with self._held() as h:
            least = h.least()
        self.hosted = _b64(least) > budget
        if not self.hosted:
            self._build_all()
            members = self._members()
            total = sum(self._size(b) for b in self._built)
            self.hosted = total + (_b64(len(members)) if members else 0) > budget

    @contextmanager
    def _held(self, ahead: bool = False) -> Iterator[Any]:
        """The host, once no one else has it; the layout ahead (`ahead`) has it only when no one
        else is waiting for it, so that an answer comes in between its pieces."""
        with self._turn:
            if not ahead:
                self._asking += 1
            try:
                self._turn.wait_for(lambda: not self._busy and not (ahead and self._asking))
            finally:
                if not ahead:
                    self._asking -= 1
            self._busy = True
        try:
            yield self._host
        finally:
            with self._turn:
                self._busy = False
                self._turn.notify_all()

    def chunk(self, b: int) -> Tuple[bytes, bytes]:
        """Block `b`'s chunk and its tooltips gzipped, built the first time it is asked for."""
        if b not in self._built:
            with self._held() as h:
                chunk, tips = h.chunk(b)
            self._built[b] = (chunk, _gzipped(tips))
        return self._built[b]

    def _members(self) -> Optional[bytes]:
        with self._held() as h:
            return h.members()

    def _build_all(self) -> None:
        with self._held() as h:
            built = h.chunks()
        for b, parts in enumerate(built):
            if parts is not None and b not in self._built:
                self._built[b] = (parts[0], _gzipped(parts[1]))

    def _lay_ahead(self, b: int) -> None:
        """Lay out the pieces of block `b`'s child blocks in the background (see `_lay()`)."""
        with self._turn:
            self._ahead.append(b)
            if self._worker is None:
                self._worker = threading.Thread(
                    target=self._lay, name="edgecase-levels", daemon=True
                )
                self._worker.start()

    def _lay(self) -> None:
        """Lay out the pieces of the child blocks of those opened, of all of them the largest
        first (by their discs, which open the soonest): a piece's layout runs across the
        threads by itself, so the small ones are laid out together, as many as take about what
        the largest does (by their discs' areas), and the host is free in between."""
        # Each child block not laid out yet, with its disc's area
        todo: Dict[int, float] = {}
        try:
            while True:
                with self._turn:
                    opened, self._ahead = self._ahead, []
                    if not opened and not todo:
                        self._worker = None
                        self._turn.notify_all()
                        return
                for b in opened:
                    with self._held(ahead=True) as h:
                        try:
                            todo.update((c, r * r) for c, r in h.children(b))
                        except (ValueError, OverflowError):
                            pass
                order = sorted((c for c in todo if c not in self._built), key=lambda c: -todo[c])
                group, area = [], 0.0
                for c in order:
                    if group and area + todo[c] > todo[group[0]]:
                        break
                    group.append(c)
                    area += todo[c]
                for c in [*group, *(c for c in todo if c in self._built)]:
                    del todo[c]
                if group:
                    with self._held(ahead=True) as h:
                        try:
                            h.lay(group)
                        except Exception:
                            # It is laid out again as it is asked for, and fails then
                            pass
        except BaseException:
            with self._turn:
                self._worker = None
                self._turn.notify_all()
            raise

    def wait(self) -> None:
        """Wait for the layout ahead to finish."""
        with self._turn:
            self._turn.wait_for(lambda: self._worker is None)

    def _size(self, b: int) -> int:
        """What block `b`'s chunk and tooltips take in the page, with where they are."""
        chunk, tips = self.chunk(b)
        return _b64(-(-len(chunk) // 12) * 12) + _b64(len(tips)) + _RUN_BYTES

    def markup(self) -> str:
        """The levels in a page, where nothing has the rest: all of them, or past the budget the
        members' table where it fits, and the blocks that fit after it, the largest first (by
        their discs), each one's parent before it."""
        if self._markup is None:
            if not self.hosted:
                self._markup = self._in_page(sorted(self._built), True)
            else:
                self._markup = self._in_page(*self._fitting())
        return self._markup

    def _fitting(self) -> Tuple[List[int], bool]:
        left = self._budget - _TAG_BYTES
        members = self._members()
        with_members = members is not None and _b64(len(members)) <= left
        if with_members:
            left -= _b64(len(members))
        with self._held() as h:
            heap = [(-r, b) for b, r in h.tops()]
        heapq.heapify(heap)
        chosen = []
        while heap:
            _, b = heapq.heappop(heap)
            size = self._size(b)
            if size > left:
                break
            left -= size
            chosen.append(b)
            with self._held() as h:
                children = h.children(b)
            for c, r in children:
                heapq.heappush(heap, (-r, c))
        return sorted(chosen), with_members

    def _in_page(self, blocks: List[int], with_members: bool) -> str:
        """The scripts of the chunks of `blocks` and their tooltips, with the members' table, if
        `with_members`: each chunk padded to a multiple of 12 bytes, so that in base64 each one
        is a run of the text that decodes alone, its columns 4-byte aligned, and each block's
        tooltips from a multiple of 3 bytes; each script with where each block's is in it, and
        the chunks' with where the table is."""
        data, at = bytearray(), []
        runs, tips_at = bytearray(), []

        def add(chunk: bytes) -> List[int]:
            start = len(data)
            data.extend(chunk + bytes(-len(chunk) % 12))
            return [start, len(data) - start]

        for b in blocks:
            chunk, tips = self._built[b]
            at.append([b, *add(chunk)])
            tips_at.append([b, len(runs), len(tips)])
            runs.extend(tips + bytes(-len(tips) % 3))
        members = self._members() if with_members else None
        compact = {"separators": (",", ":")}
        members_at = json.dumps(add(members) if members else None, **compact)
        index, tips_index = json.dumps(at, **compact), json.dumps(tips_at, **compact)
        return (
            f'<script type="application/octet-stream" class="ec-chunks" data-index="{index}" '
            f'data-members="{members_at}">'
            f"{base64.b64encode(bytes(data)).decode('ascii')}</script>\n"
            f'<script type="application/octet-stream" class="ec-level-tips" '
            f'data-index="{tips_index}">{base64.b64encode(bytes(runs)).decode("ascii")}</script>\n'
        )

    def kernel(self) -> str:
        """The levels in the widget's page: all of them, or past the budget none, for the
        kernel to send as their blocks open (see `reply()`)."""
        if not self.hosted:
            return self.markup()
        return _host_tag({"from": "kernel"})

    def reply(self, widget: Any, content: Any, buffers: Any = None) -> None:
        """Answer the widget's view asking for a block's chunk (`{"type": "levels", "block": b}`)
        or the members' table (`"members": True`), with it in the message's buffers: a chunk
        and its tooltips gzipped, or the table. What can't be sent says why (`"error"`). As it
        says that a block opens (`"opened": b`), its children are laid out ahead, unanswered."""
        if not isinstance(content, dict) or content.get("type") != "levels":
            return
        if "opened" in content:
            try:
                self._lay_ahead(int(content["opened"]))
            except (ValueError, TypeError):
                pass
            return
        key = {"members": True} if content.get("members") else {"block": content.get("block")}
        try:
            if "members" in key:
                table = self._members()
                if table is None:
                    raise ValueError("nothing reaches the members, which have no table")
                parts = [table]
            else:
                parts = list(self.chunk(int(key["block"])))
        except (ValueError, TypeError, OverflowError) as e:
            widget.send({"type": "levels", **key, "error": str(e)})
            return
        widget.send({"type": "levels", **key}, buffers=parts)

    def write(self, folder: Path, href: str, v: str) -> str:
        """Write every block's chunk to `folder`, beside a saved page that links to it as `href`
        (ending in `/`), and the members' table, each as a script that gives the viewer its
        parts in base64 (see `fileLevels()` in `viewer.js`), and return the levels in the page:
        none, but where they are. The scripts of levels that were there before go; nothing else
        in the folder does. `v` tells them from those of another page saved there before, for a
        browser that keeps them."""
        self._build_all()
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.iterdir():
            if _LEVEL_FILE.fullmatch(old.name) and old.is_file():
                old.unlink()
        for b, parts in self._built.items():
            (folder / f"level-{b}.js").write_text(_level_script(*parts), encoding="ascii")
        members = self._members()
        if members is not None:
            (folder / "members.js").write_text(_level_script(members), encoding="ascii")
        return _host_tag({"from": "files", "path": href, "v": v})


# The scripts that `Levels.write()` writes
_LEVEL_FILE = re.compile(r"level-[0-9]+\.js|members\.js")


def _level_script(*parts: bytes) -> str:
    args = ",".join(f'"{base64.b64encode(p).decode("ascii")}"' for p in parts)
    return f"document.currentScript.ecLevel({args});\n"


def _host_tag(spec: Dict[str, Any]) -> str:
    """The script that names where the viewer asks for the levels that the page doesn't hold."""
    text = json.dumps(spec, separators=(",", ":")).replace("<", "\\u003c")
    return f'<script type="application/json" class="ec-level-host">{text}</script>\n'


def _gzipped(text: str) -> bytes:
    return gzip.compress(text.encode("utf-8"), compresslevel=6, mtime=0)


def open_levels(
    scene: Any,
    graph: Any,
    opened: Dict[str, Any],
    tree: Any,
    seed: Any,
    forces: Any,
    paths: List[List[str]],
    camera: Any,
    turn: Any = None,
) -> None:
    """The levels of the summary `scene` of `graph` opened in it for SVG and images, as the
    viewer opens them at `camera` (see `_core.open_levels()`), in 3D turned by `turn`: the
    blocks that `paths` names, as `view=`'s `"open"` does, and those large enough on screen,
    laid out as `level_host()` lays them out."""
    drawn, names, heads, pieces = _level_args(opened, tree, forces)
    rust.open_levels(
        graph._graph, scene, tree, drawn, names, heads, camera, paths, seed, pieces, turn
    )


def _level_args(
    opened: Dict[str, Any], tree: Any, forces: Any
) -> Tuple[List[Optional[int]], List[Optional[str]], List[Optional[str]], Optional[dict]]:
    """What the levels of a summary are made with, from what `reduced()` notes under `"open"`
    and its `tree`: for each top block, the scene's node that draws it; each block's name and the
    attribute whose value it is named by, if any; and the forces that lay out the pieces (but
    `"pieces"`, as the levels' pieces are laid out in their blocks' discs either way)."""
    top = tree.top()
    # The scene's nodes are the summary's, in the order of its IDs, as `opened` has them
    place = {b: i for i, b in enumerate(opened["order"])}
    drawn = [place.get(b) for b in range(len(top))]
    names: List[Optional[str]] = [None] * len(tree)
    heads: List[Optional[str]] = [None] * len(tree)
    for b, i in place.items():
        names[top[b]] = opened["names"][i]
    for block, group in enumerate(tree.groups()):
        if group is not None:
            level, g = group
            names[block] = str(opened["values"][level][g])
            heads[block] = opened["by"][level]
    left = ("cluster_by", "cluster_strength", "pieces")
    pieces = {k: v for k, v in (forces or {}).items() if k not in left}
    return drawn, names, heads, pieces or None


def backdrop_anchors(summary: Any, note: Dict[str, Any]) -> Optional[Tuple[List[int], Any]]:
    """For `_core.draw_backdrop()`, what places the graph behind `summary` (with its note, as
    `reduced()` gives them): for each of its nodes, the graph's node that it is, or the block that
    it stands for, with the blocks; or None without the option `"backdrop"`."""
    drawn = note.get("backdrop")
    if not drawn:
        return None
    # In the order of the summary's nodes, which is the scene's
    ids = list(summary.get_node_ids(limit=None))
    if drawn is True:
        return ids, None
    blocks, block_of = drawn
    return [block_of[nid] for nid in ids], blocks


def plot_defaults(summary: Any, note: Dict[str, Any]) -> Dict[str, Any]:
    """The arguments of `plot()` that the summary (with its note, as `reduced()` gives them) is
    drawn with where the call leaves them out, and whether its sizes and widths are in proportion
    to their values (`"proportional"`)."""
    if note["to"] == "communities":
        # The edges' width only where there are edges, which have the attribute
        defaults = {"size_by": "nodes", "label_by": "label", "proportional": True}
        if summary.count_edges():
            defaults["edge_width_by"] = "links"
        return defaults
    if note["to"] == "ego":
        # A set, which is not taken as a path
        return {"highlight": set(note["centers"])}
    if note["to"] == "sample":
        return {"color_by": note["by"] or "community"}
    return {}


def legend_note(graph: Any, note: Dict[str, Any]) -> Dict[str, Any]:
    """The block of the legend that says what of `graph` the summary shows, from its note (as
    `reduced()` gives it): its title and its lines."""
    nodes, edges = note["nodes"], note["edges"]
    kind = note["to"]
    if kind == "communities":
        title = "Communities" if note["by"] is None else f"Groups by {note['by']}"
        blocks, shown = note["blocks"], note["shown"]
        lines = [f"{_count(blocks)} shown" if shown == blocks else f"{_of(shown, blocks)} shown"]
        if note["shown_nodes"] == nodes:
            lines.append(f"from {_count(nodes)} nodes, {_count(edges)} edges")
        else:
            lines.append(f"from {_of(note['shown_nodes'], nodes)} nodes")
        return {"kind": "note", "title": title, "lines": lines}
    lines = [
        f"{_of(note['shown_nodes'], nodes)} nodes",
        f"{_of(note['shown_edges'], edges)} edges",
    ]
    if kind == "core":
        title = f"The {note['k']}-core"
    elif kind == "ego":
        centers = note["centers"]
        if len(centers) == 1:
            title = f"Around {graph.get_label_from_id(centers[0]) or centers[0]}"
        else:
            title = f"Around {len(centers):,} nodes"
        radius = note["radius"]
        lines.insert(0, f"within {radius} edge{'' if radius == 1 else 's'}")
    else:
        title = "Sample"
        blocks = note["blocks"]
        if note["by"] is None:
            lines.append(f"from {_count(blocks)} communit{'y' if blocks == 1 else 'ies'}")
        else:
            lines.append(f"from {_count(blocks)} group{'' if blocks == 1 else 's'} by {note['by']}")
            if note["left_out_nodes"]:
                lines.append(f"{_count(note['left_out_nodes'])} with no {note['by']}")
    return {"kind": "note", "title": title, "lines": lines}


def _count(n: int) -> str:
    """`n` for the legend: in full below 10,000, and to three figures above, as 21.9k or 1M."""
    if n < 10_000:
        return f"{n:,}"
    # Rounded first, so that 999,999 is 1M rather than 1e+03k
    n = round(n, 3 - len(str(n)))
    for size, unit in ((10**9, "B"), (10**6, "M"), (10**3, "k")):
        if n >= size:
            return f"{n / size:g}{unit}"
    return f"{n:,}"


def _of(part: int, whole: int) -> str:
    """`part` of `whole`, as "342 of 1M" (or "all 1M"), in full where the short forms would look
    alike."""
    short, total = _count(part), _count(whole)
    if part == whole:
        return f"all {total}"
    if short == total:
        return f"{part:,} of {whole:,}"
    return f"{short} of {total}"


def _whole(value: Any, name: str, least: int) -> None:
    """Raise unless `value` is a whole number of `least` or more."""
    if isinstance(value, bool) or not isinstance(value, int) or value < least:
        raise ValueError(
            f"reduce: {name!r} must be a whole number of {least} or more, not {value!r}"
        )


def _subgraph(graph: Any, ids: List[int]) -> Any:
    """The subgraph of `graph` on the node IDs `ids`, which keeps their IDs and attributes and
    the label to show."""
    from edgecase.graph import Graph

    summary = Graph._from_rust(rust.subgraph(graph._graph, ids))
    summary._display_attr = getattr(graph, "_display_attr", None)
    return summary


def _core(graph: Any, k: Any, most: Any) -> Tuple[Any, Dict[str, Any]]:
    """The k-core of `graph`, with `k` left out the smallest that has at most `most` nodes and
    edges in all, or else the largest, unless it has more nodes than that."""
    if k is not None:
        _whole(k, "k", 0)
    _whole(most, "max", 1)
    chosen = k is None
    k, top, ids = rust.core_nodes(graph._graph, k, most)
    # A core whose edges alone are too many is drawn (the edges as an image), but not one with
    # too many nodes to lay out, which a reduction is meant to spare
    if chosen and len(ids) > most:
        raise ValueError(
            f"reduce='core': even the largest core, at k={k}, has {len(ids):,} nodes, more than "
            f"'max' allows ({most:,}); give 'k' to draw it anyway, or use "
            "reduce='communities'"
        )
    summary = _subgraph(graph, ids)
    note = {
        "to": "core",
        "k": k,
        "max_k": top,
        "nodes": graph.count_nodes(),
        "edges": graph.count_edges(),
        "shown_nodes": summary.count_nodes(),
        "shown_edges": summary.count_edges(),
    }
    return summary, note


def _ego(graph: Any, nodes: Any, radius: Any) -> Tuple[Any, Dict[str, Any]]:
    """The nodes of `graph` within `radius` edges of `nodes` (or of the node with the most
    edges), either way along them."""
    _whole(radius, "radius", 0)
    if nodes is None:
        refs: List[Any] = []
    elif isinstance(nodes, (int, str)) and not isinstance(nodes, bool):
        refs = [nodes]
    elif isinstance(nodes, (list, tuple, set, frozenset)) and nodes:
        refs = list(nodes)
    else:
        raise TypeError(
            f"reduce: 'nodes' must be a node ID or label, or a list of them, not {nodes!r}"
        )
    centers = []
    for ref in refs:
        if isinstance(ref, bool) or not isinstance(ref, (int, str)):
            raise TypeError(f"reduce: 'nodes' takes node IDs or labels, not {ref!r}")
        try:
            centers.append(graph._resolve_node_id(ref, auto_create=False))
        except Exception:
            raise ValueError(f"reduce: no node {ref!r}") from None
    centers, ids = rust.ego_nodes(graph._graph, centers, radius)
    summary = _subgraph(graph, ids)
    note = {
        "to": "ego",
        "centers": centers,
        "radius": radius,
        "nodes": graph.count_nodes(),
        "edges": graph.count_edges(),
        "shown_nodes": summary.count_nodes(),
        "shown_edges": summary.count_edges(),
    }
    return summary, note


def _resolution(resolution: Any) -> float:
    """`reduce=`'s `"resolution"`, checked."""
    if (
        isinstance(resolution, bool)
        or not isinstance(resolution, (int, float))
        or not math.isfinite(resolution)
        or resolution <= 0
    ):
        raise ValueError(f"reduce: 'resolution' must be a positive number, not {resolution!r}")
    return float(resolution)


def _blocks(graph: Any, by: Any, resolution: Any) -> Tuple[Any, List[Any], float]:
    """The blocks of `graph` for `_core.block_summary()` and `_core.walk_sample()`: with `by`,
    `(node IDs, block of each)` for the values of that attribute, and the values; without it,
    `None` for the Louvain communities at `resolution`. Then `resolution`, checked."""
    values: List[Any] = []
    if by is None:
        return None, values, _resolution(resolution)
    if not isinstance(by, str):
        raise TypeError(f"reduce: 'by' must be a node attribute's name, not {by!r}")
    ids: List[int] = []
    blocks: List[int] = []
    numbers: Dict[Any, int] = {}
    # In the order of the node IDs, so that of blocks of a size, the first is the one with the
    # lowest
    for nid, value in sorted(graph.get_node_attrs(by).items()):
        if value is None:
            continue
        key = value
        try:
            hash(key)
        except TypeError:
            key = repr(value)
        block = numbers.get(key)
        if block is None:
            block = numbers[key] = len(values)
            values.append(value)
        ids.append(nid)
        blocks.append(block)
    if not ids:
        raise ValueError(f"reduce: no node has a value of {by!r} to group the nodes by")
    return (ids, blocks), values, 1.0


def _sample(
    graph: Any, by: Any, resolution: Any, most: Any, seed: Any
) -> Tuple[Any, Dict[str, Any]]:
    """At most `most` of `graph`'s nodes, sampled from `seed` by random walks in strata of the
    blocks of `by` or of the Louvain communities at `resolution`, with the edges among them; for
    communities, with the rank of each node's as `community`."""
    _whole(most, "max", 1)
    _whole(seed, "seed", 0)
    members, _, resolution = _blocks(graph, by, resolution)
    ids, ranks, blocks, left_out = rust.walk_sample(graph._graph, members, resolution, most, seed)
    summary = _subgraph(graph, ids)
    if by is None:
        summary.set_node_attrs("community", dict(zip(ids, ranks)))
    note = {
        "to": "sample",
        "by": by,
        "nodes": graph.count_nodes(),
        "edges": graph.count_edges(),
        "blocks": blocks,
        "shown_nodes": summary.count_nodes(),
        "shown_edges": summary.count_edges(),
        "left_out_nodes": left_out,
    }
    return summary, note


def _level(graph: Any, by: str, ids: List[int]) -> Tuple[List[Optional[int]], List[Any]]:
    """The groups of the nodes `ids` by their values of the attribute `by`, for a level of
    `_core.block_tree()`: the group of each, numbered from 0, or None for no value, and the value
    of each group."""
    of = graph.get_node_attrs(by)
    groups: List[Optional[int]] = []
    values: List[Any] = []
    numbers: Dict[Any, int] = {}
    for nid in ids:
        value = of.get(nid)
        if value is None:
            groups.append(None)
            continue
        key = value
        try:
            hash(key)
        except TypeError:
            key = repr(value)
        group = numbers.get(key)
        if group is None:
            group = numbers[key] = len(values)
            values.append(value)
        groups.append(group)
    if not values:
        raise ValueError(f"reduce: no node has a value of {by!r} to group the nodes by")
    return groups, values


def _communities(
    graph: Any, by: Any, resolution: Any, most: Any, opened: bool = False
) -> Tuple[Any, Dict[str, Any]]:
    """The summary of `graph`'s blocks: an attribute's values with `by`, or else its Louvain
    communities at `resolution`; the `most` largest of them. `by` may be a list of attributes,
    the top level's and those of the levels below it, which the blocks open into with
    `opened`."""
    _whole(most, "max", 1)
    below: List[str] = []
    if isinstance(by, (list, tuple)):
        if not by or not all(isinstance(b, str) for b in by):
            raise TypeError(
                "reduce: 'by' must be a node attribute's name, or a list of them from the top "
                f"level down, not {by!r}"
            )
        if len(by) > 1 and not opened:
            raise ValueError(
                "reduce: 'by' as a list names the levels that the blocks open into, with "
                f"'open': True; use {by[0]!r} alone for the summary"
            )
        by, below = by[0], list(by[1:])
    split = _resolution(resolution) if opened else 1.0
    members, values, resolution = _blocks(graph, by, resolution)
    sizes, inside, hubs, links, left_out, blocks = rust.block_summary(
        graph._graph, members, resolution
    )

    # The blocks shown, the largest first (the first found of those of a size), and their places
    order = sorted(range(len(sizes)), key=lambda b: (-sizes[b], b))[:most]
    place = {b: i for i, b in enumerate(order)}

    taken: set = set()
    names: List[str] = []
    nodes: List[Tuple[str, Dict[str, Any]]] = []
    for i, b in enumerate(order):
        hub = graph.get_label_from_id(hubs[b]) or str(hubs[b])
        name = _unique(str(values[b]) if values else hub, taken)
        names.append(name)
        attrs = {by: values[b]} if values else {"community": i}
        attrs.update(nodes=sizes[b], edges=inside[b], hub=hub)
        nodes.append((name, attrs))

    from edgecase.graph import Graph

    summary = Graph(directed=graph.is_directed())
    summary.add_nodes(nodes)
    # The edges between the blocks shown, in their order
    shown = sorted(
        (place[a], place[b], count) for a, b, count in links if a in place and b in place
    )
    summary.add_edges([(names[a], names[b], {"links": count}) for a, b, count in shown])

    note = {
        "to": "communities",
        "by": by,
        "nodes": graph.count_nodes(),
        "edges": graph.count_edges(),
        "blocks": len(sizes),
        "shown": len(order),
        "shown_nodes": sum(sizes[b] for b in order),
        "left_out_edges": left_out,
        # For a backdrop, which `reduced()` keeps only if it is asked for: the blocks, and the
        # block of each of the summary's nodes
        "blocks_shown": (
            blocks,
            {summary._resolve_node_id(name, auto_create=False): b for name, b in zip(names, order)},
        ),
    }
    if opened:
        # For the levels, which the viewer's plot alone builds: the given levels' groups, of the
        # nodes in the order of the blocks' IDs
        levels = [_level(graph, attr, members[0]) for attr in below]
        # The block and the name of each of the summary's nodes, in the order of its IDs, which
        # is the scene's
        shown_as = {summary._resolve_node_id(n, auto_create=False): i for i, n in enumerate(names)}
        scene = [shown_as[nid] for nid in summary.get_node_ids(limit=None)]
        note["open"] = {
            "blocks": blocks,
            "by": below,
            "levels": [groups for groups, _ in levels],
            "values": [of_groups for _, of_groups in levels],
            "resolution": split,
            "order": [order[i] for i in scene],
            "names": [names[i] for i in scene],
        }
    return summary, note


def _unique(name: str, taken: set) -> str:
    """`name`, or with a number after it if it is in `taken`, which it is then added to."""
    unique, k = name, 2
    while unique in taken:
        unique, k = f"{name} ({k})", k + 1
    taken.add(unique)
    return unique
