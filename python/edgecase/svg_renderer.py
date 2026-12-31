"""Static SVG graph renderer for publication-quality small graphs.

Produces clean SVG with optional hover interactivity: filled circles, thin semi-transparent
edges, minimal chrome.
"""

from __future__ import annotations

import array
import base64
import dataclasses
import datetime
import gzip
import hashlib
import html as html_mod
import json
import math
import numbers
import os
import random
import re
import struct
import sys
import tempfile
import urllib.parse
import warnings
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from edgecase._arguments import check_arguments, check_module
from edgecase._arguments import user_stacklevel as _user_stacklevel

if TYPE_CHECKING:
    from edgecase._core import Scene

# ---------------------------------------------------------------------------
# Theme
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Theme:
    name: str
    bg: str
    edge_color: str
    label_color: str
    tooltip_bg: str
    tooltip_fg: str


LIGHT = Theme(
    name="light",
    bg="#fafafa",
    edge_color="#94a3b8",
    label_color="#374151",
    tooltip_bg="rgba(15,23,42,0.88)",
    tooltip_fg="#f1f5f9",
)

DARK = Theme(
    name="dark",
    bg="#0d1117",
    edge_color="#4b5563",
    label_color="#d1d5db",
    tooltip_bg="rgba(241,245,249,0.92)",
    tooltip_fg="#0f172a",
)

THEMES = {"light": LIGHT, "dark": DARK}
THEME_NAMES = ("auto", "light", "dark")
LAYOUTS = ("force", "circular", "random")
LAYOUT_MODES = ("progressive", "stable")
# The forces of the force layout that `plot()` draws, by the names of the viewer's and of
# `Graph.layout_force()`, whose defaults they are but for a fifth of the gravity. There, gravity
# holds a graph's pieces together, which `plot()` lays out apart and packs, and at the viewer's
# strength it curls long paths and cycles up. With `"pieces"` of "together", the pieces are laid
# out in one simulation, as `layout_force()` lays them out, and the gravity is its
# (`TOGETHER_GRAVITY`)
PLOT_FORCES: Dict[str, Any] = {
    "gravity": 0.05,
    "repulsion": 1.0,
    "link_strength": 1.0,
    "link_distance": 10.0,
    "friction": 0.85,
    "collision": 0.0,
    "cluster_by": None,
    "cluster_strength": 0.1,
    "pieces": "apart",
}
PIECES = ("apart", "together")
TOGETHER_GRAVITY = 0.25


def _left_out_forces(pieces: str) -> Dict[str, Any]:
    """The forces that `plot(forces=)` takes for those it leaves out, with `"pieces"` of
    `pieces`."""
    if pieces == "together":
        return {**PLOT_FORCES, "gravity": TOGETHER_GRAVITY}
    return dict(PLOT_FORCES)


def _check_forces(forces: Any) -> Dict[str, Any]:
    """`plot(forces=)` checked, and with those it leaves out (see `_left_out_forces()`): each one
    a non-negative number (`link_distance` above 0, `friction` up to 1), `cluster_by` None or
    the name of a node attribute, and `pieces` one of `PIECES`."""
    if forces is None:
        return dict(PLOT_FORCES)
    if not isinstance(forces, dict):
        raise TypeError(f"forces= is a dict of forces by name, not {type(forces).__name__}")
    for name in forces:
        if name not in PLOT_FORCES:
            raise ValueError(
                f"Unknown force {name!r} in forces=; use {', '.join(map(repr, PLOT_FORCES))}"
            )
    pieces = forces.get("pieces", "apart")
    if not isinstance(pieces, str) or pieces not in PIECES:
        raise ValueError(f"forces['pieces'] must be 'apart' or 'together', not {pieces!r}")
    out = {**_left_out_forces(pieces), **forces}
    for name, value in out.items():
        if name == "pieces":
            continue
        if name == "cluster_by":
            if value is not None and not isinstance(value, str):
                raise TypeError(
                    f"forces['cluster_by'] is the name of a node attribute, not {value!r}"
                )
        elif (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not (math.isfinite(value) and value >= 0)
        ):
            raise ValueError(f"forces[{name!r}] must be a non-negative number, not {value!r}")
        else:
            out[name] = float(value)
    if out["link_distance"] == 0:
        raise ValueError("forces['link_distance'] must be above 0")
    if out["friction"] > 1:
        raise ValueError(f"forces['friction'] must be from 0 to 1, not {out['friction']!r}")
    return out


def _check_style(
    layout: str, theme: Optional[str], layout_mode: Optional[str] = None, stored_ok: bool = False
) -> None:
    """Raise `ValueError` for an unknown `layout=`, `theme=` or `layout_mode=` (they used to
    fall back silently to "force", "light" and "progressive"-like behavior).

    With `stored_ok=True`, any other non-empty string is taken as the name of a node attribute
    holding positions; `_stored_layout()` checks it against the graph."""
    if layout not in LAYOUTS and not (stored_ok and isinstance(layout, str) and layout):
        raise ValueError(f"Unknown layout {layout!r}; use one of {', '.join(map(repr, LAYOUTS))}")
    if theme is not None and theme not in THEME_NAMES:
        raise ValueError(f"Unknown theme {theme!r}; use 'auto', 'light' or 'dark'")
    if layout_mode is not None and layout_mode not in LAYOUT_MODES:
        raise ValueError(f"Unknown layout_mode {layout_mode!r}; use 'progressive' or 'stable'")


# Pages that say which color scheme they show, which overrides the system setting: Quarto (and
# great-docs) and Bootstrap pages, JupyterLab and Notebook 7, VS Code notebooks, and Colab
_LIGHT_PAGES = (
    'html.quarto-light, body.quarto-light, html[data-bs-theme="light"], '
    '[data-jp-theme-light="true"], body.vscode-light, body.vscode-high-contrast-light, '
    'html[theme="light"]'
)
_DARK_PAGES = (
    'html.quarto-dark, body.quarto-dark, html[data-bs-theme="dark"], '
    '[data-jp-theme-light="false"], body.vscode-dark, '
    "body.vscode-high-contrast:not(.vscode-high-contrast-light), "
    'html[theme="dark"]'
)
_VAR_RE = re.compile(r"var\((--ect-[0-9a-f]{8})\)")
# An image of the other theme's, which a file in the light theme doesn't show (see
# `_raster_layers()`)
_HIDDEN_IMAGE_RE = re.compile(r'\n?<image [^>]*style="display:none"[^>]*/>')


class _Colors:
    """The colors of one rendering in the light, dark or automatic theme.

    `pick(light, dark)` gives the color (or opacity) to use. For a fixed theme, that is one of the
    two values. For `"auto"`, it is a CSS variable that `finish()` defines twice, with the light
    value and with the dark one, choosing between them by the page's color scheme where the page
    sets one (see `_LIGHT_PAGES` and `_DARK_PAGES`), or else by the system's. One rendering then
    suits both, and follows the page when its reader switches between them.

    `theme=None` is `"auto"` on screen and `"light"` in saved files, since programs other than
    browsers don't apply CSS variables.

    The variables' names start with `prefix`. The viewer draws in variables of its own (see
    `scoped()`), which saved files keep.
    """

    def __init__(self, theme: Optional[str], prefix: str = "--ect-") -> None:
        self.prefix = prefix
        self.auto = theme in (None, "auto")
        self.dark = theme == "dark"
        self.save_light = theme is None
        self._vars: Dict[Tuple[Any, Any], str] = {}
        if self.auto:
            self.theme = Theme(
                name="auto",
                **{
                    f.name: self.pick(getattr(LIGHT, f.name), getattr(DARK, f.name))
                    for f in dataclasses.fields(Theme)
                    if f.name != "name"
                },
            )
        else:
            self.theme = DARK if self.dark else LIGHT

    def pick(self, light, dark):
        if not self.auto:
            return dark if self.dark else light
        if light == dark:
            return light
        # Named after its values, so that the definitions of every rendering on a page agree
        name = self._vars.setdefault(
            (light, dark), self.prefix + hashlib.sha1(f"{light}|{dark}".encode()).hexdigest()[:8]
        )
        return f"var({name})"

    def tint(self, color: str, alpha: str = "22") -> str:
        """`color` (a hex color or a variable from `pick()`) at the opacity of the hex `alpha`."""
        if color.startswith("#"):
            return color + alpha
        return f"color-mix(in srgb, {color} {int(alpha, 16) / 2.55:.0f}%, transparent)"

    def scheme(self) -> str:
        """The `color-scheme` for the browser-drawn parts (sliders, menus, scroll bars)."""
        return self.pick("light", "dark")

    def _css(self) -> str:
        # In the order of the names, so that it doesn't depend on the order of the picks
        defined = sorted(self._vars.items(), key=lambda item: item[1])
        light = ";".join(f"{name}:{lt}" for (lt, _), name in defined)
        dark = ";".join(f"{name}:{dk}" for (_, dk), name in defined)
        # Each rule outranks the ones before it whatever the order of the renderings on the page
        # (by its specificity), and the page's scheme outranks the system's. Dark comes last, so
        # that it wins should a page somehow carry both markers
        return (
            f":where(.ec-theme){{{light}}}"
            f"@media (prefers-color-scheme: dark){{.ec-theme{{{dark}}}}}"
            f":is({_LIGHT_PAGES}) .ec-theme{{{light}}}"
            f":is({_DARK_PAGES}) .ec-theme{{{dark}}}"
        )

    def scoped(self, selector: str, given: "_Colors") -> str:
        """The CSS that defines this automatic theme's variables under `selector`: as `given`'s
        theme has them, or by a class there, `ec-light`, `ec-dark` or `ec-auto` (which follows
        the page's scheme, as `_css()` does), so that the viewer can switch."""
        defined = sorted(self._vars.items(), key=lambda item: item[1])

        def block(pick: Callable[[Any, Any], Any]) -> str:
            return ";".join(f"{name}:{pick(lt, dk)}" for (lt, dk), name in defined)

        light, dark = block(lambda lt, _: lt), block(lambda _, dk: dk)
        auto = f"{selector}.ec-auto"
        return (
            f"{selector}{{{block(given.pick)}}}"
            f"{selector}.ec-light{{{light}}}{selector}.ec-dark{{{dark}}}"
            f"{auto}{{{light}}}@media (prefers-color-scheme: dark){{{auto}{{{dark}}}}}"
            f":is({_LIGHT_PAGES}) {auto}{{{light}}}:is({_DARK_PAGES}) {auto}{{{dark}}}"
        )

    def finish(
        self,
        svg_str: str,
        html_str: str,
        output: Optional[str],
        png: Optional[Callable[[], bytes]] = None,
        svg: Optional[Callable[[], str]] = None,
        viewer: bool = False,
        graph: Any = None,
        home: Optional[Dict[str, float]] = None,
        state: Optional[Dict[str, Any]] = None,
        explore: Optional[Tuple[Path, str]] = None,
        levels: Any = None,
    ) -> "StepPlayer":
        """The `StepPlayer` for the rendering, saved to `output=` when that is given. `png` makes
        its PNG image, if it has one, and `svg` the SVG that it holds, when that isn't the one
        that the HTML shows. `viewer` says that the HTML is the viewer's, without its runtime,
        of `graph` (whose selection the viewer's sets), `home` is the view that fits the graph,
        and `state` has the view and the filters that the viewer starts with. `explore` is the
        file that a figure's Explore button opens, and the link to it in the HTML. `levels` are
        those that a summary opens into, for where the HTML goes (see `Levels`)."""
        for_files = None
        if self.save_light:
            for_files = (self._for_file(svg_str), self._for_file(html_str))
        html_str = self._themed(html_str)
        own_svg = None
        if svg is not None:

            def own_svg() -> Tuple[str, Optional[str]]:
                drawn = svg()
                return self._own(drawn), self._for_file(drawn) if self.save_light else None

        own = self._own(svg_str)
        scheme = "light dark" if self.auto else self.scheme()
        made = (own, html_str, for_files, png, own_svg, viewer, graph, home, state, explore)
        result = StepPlayer(*made, scheme, levels)
        if output:
            result.save(output)
        return result

    def _style(self) -> str:
        return f'<style class="ec-theme-vars">{self._css()}</style>'

    def _themed(self, html_str: str) -> str:
        """`html_str` with the definitions of its variables, for a page."""
        if not (self.auto and self._vars):
            return html_str
        return f'<div class="ec-theme" style="display:contents">{self._style()}{html_str}</div>'

    def _own(self, svg_str: str) -> str:
        """`svg_str` carrying the definitions of its variables, so that it works on its own."""
        if not (self.auto and self._vars):
            return svg_str
        head_end = svg_str.index(">", svg_str.index("<svg")) + 1
        head = svg_str[:head_end]
        if ' class="' in head:
            head = head.replace(' class="', ' class="ec-theme ', 1)
        else:
            head = head.replace("<svg", '<svg class="ec-theme"', 1)
        return head + self._style() + svg_str[head_end:]

    def _for_file(self, markup: str) -> str:
        """`markup` for a file, in the light theme (see `save_light`)."""
        values = {name: lt for (lt, _), name in self._vars.items()}
        return _HIDDEN_IMAGE_RE.sub("", _VAR_RE.sub(lambda m: str(values[m.group(1)]), markup))


# Default node color when no color_by mapping
DEFAULT_NODE_COLOR = "#4e79a7"

# Font
FONT_FAMILY = (
    "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif"
)


# ---------------------------------------------------------------------------
# StepPlayer result object
# ---------------------------------------------------------------------------

# The state of a plot of the viewer's that Python shares with it (see `StepPlayer.selection`),
# and the zooms that the viewer takes, as `ZOOM_MIN` and `ZOOM_MAX` in `static/viewer.js` have them
STATES = ("selection", "view", "filters")
_ZOOM_MIN, _ZOOM_MAX = 0.25, 1000.0

# What a 3D plot's view has besides a 2D one's: the target's z, and the camera's turn
_TURN_KEYS = ("z", "yaw", "pitch")

# The turn that a 3D plot is drawn from by default, its yaw and pitch in degrees
HOME_TURN = (15.0, 20.0)

_widget_cls: Any = None


def _widget_class() -> Any:
    """The anywidget that shows a plot of the viewer's in a notebook, made when first wanted, as
    importing anywidget takes a moment. Its module is the runtime, once for each widget (the
    first defines `<ec-graph>`), which gives a view of it the plot, `html`, and keeps the
    widget's state and the viewer's alike (see `render()` in `static/viewer.js`)."""
    global _widget_cls
    if _widget_cls is None:
        import anywidget
        import traitlets

        class ViewerWidget(anywidget.AnyWidget):
            _esm = _runtime_js()
            html = traitlets.Unicode("").tag(sync=True)
            selection = traitlets.Dict().tag(sync=True)
            view = traitlets.Dict().tag(sync=True)
            filters = traitlets.List().tag(sync=True)

        _widget_cls = ViewerWidget
    return _widget_cls


def _widget_host() -> bool:
    """Whether a notebook's widgets show the plot: in a Jupyter kernel (as JupyterLab, Notebook,
    VS Code and Colab run), but not one that Quarto runs to render a page, which keeps the HTML,
    as a page's plots don't need a kernel."""
    if "QUARTO_FIG_FORMAT" in os.environ:
        return False
    ipython = sys.modules.get("IPython")
    shell = ipython.get_ipython() if ipython is not None else None
    return getattr(shell, "kernel", None) is not None


def _state_id(value: Any, what: str) -> int:
    # The viewer gives an ID past 2^53 as a string
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise TypeError(f"{what} takes node IDs, got {value!r}")
    try:
        return int(value)
    except ValueError:
        raise TypeError(f"{what} takes node IDs, got {value!r}") from None


def _state_number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise TypeError(f"{what} takes a finite number, got {value!r}")
    return float(value)


def _keys(value: Any, name: str, keys: Tuple[str, ...], form: str) -> Dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} takes {form}, got {value!r}")
    extra = [k for k in value if k not in keys]
    if extra:
        raise ValueError(
            f"{name} has the keys {', '.join(map(repr, keys))}, not {', '.join(map(repr, extra))}"
        )
    return value


def _norm_selection(value: Any, directed: bool) -> Dict[str, list]:
    """`value` as the viewer and its widget have a selection: the nodes' IDs, and the edges'
    ends, an undirected edge's in order, each once and all in order."""
    form = "a dict of 'nodes' (IDs) and 'edges' ((u, v) pairs)"
    value = _keys({} if value is None else value, "selection", ("nodes", "edges"), form)
    nodes = sorted({_state_id(v, "selection['nodes']") for v in value.get("nodes", ())})
    pairs = set()
    for pair in value.get("edges", ()):
        if isinstance(pair, (str, bytes)) or not hasattr(pair, "__len__") or len(pair) != 2:
            raise TypeError(f"selection['edges'] takes (u, v) pairs, got {pair!r}")
        u, v = (_state_id(end, "selection['edges']") for end in pair)
        pairs.add((u, v) if directed or u <= v else (v, u))
    return {"nodes": nodes, "edges": [list(e) for e in sorted(pairs)]}


def _norm_view(value: Any, now: Dict[str, Any]) -> Dict[str, Any]:
    """`value` as the viewer has a view, with what it leaves out as in `now`, and left out
    where `now` doesn't have it either: the camera, and where the nodes are, by their IDs, with
    the box that zoom 1 fits. A 3D plot's camera also has the target's `"z"` and its turn, the
    `"yaw"` (from -180 to 180 degrees) and the `"pitch"` (from -90 to 90). With levels, `"open"`
    is the blocks open, each one as a list of its name and those of the blocks that hold it, from
    the top (or one name, for a top block), which SVG and images of a 2D plot open as well."""
    form = "a dict of 'x', 'y', 'zoom', 'z', 'yaw', 'pitch', 'positions', 'frame' and 'open'"
    keys = ("x", "y", "zoom", *_TURN_KEYS, "positions", "frame", "open")
    value = _keys(value, "view", keys, form)
    out: Dict[str, Any] = {
        k: _state_number(value.get(k, now.get(k)), f"view[{k!r}]")
        for k in ("x", "y", "zoom", *_TURN_KEYS)
        if k in value or k in now
    }
    if "zoom" in out:
        if out["zoom"] <= 0:
            raise ValueError(f"view['zoom'] must be more than 0, got {out['zoom']!r}")
        out["zoom"] = min(_ZOOM_MAX, max(_ZOOM_MIN, out["zoom"]))
    if "yaw" in out and not -180.0 <= out["yaw"] < 180.0:
        out["yaw"] = (out["yaw"] + 180.0) % 360.0 - 180.0
    if "pitch" in out:
        out["pitch"] = min(90.0, max(-90.0, out["pitch"]))
    positions = value.get("positions", now.get("positions"))
    if positions is not None:
        if not isinstance(positions, dict):
            raise TypeError(
                f"view['positions'] takes a dict of node IDs to (x, y), got {positions!r}"
            )
        placed = {}
        for node, at in positions.items():
            if isinstance(at, (str, bytes)) or not hasattr(at, "__len__") or len(at) not in (2, 3):
                raise TypeError(
                    f"view['positions'] takes (x, y) pairs, or (x, y, z) in 3D, got {at!r}"
                )
            placed[_state_id(node, "view['positions']")] = [
                _state_number(v, "view['positions']") for v in at
            ]
        out["positions"] = placed
    frame = value.get("frame", now.get("frame"))
    if frame is not None:
        if "positions" not in out:
            raise ValueError("view['frame'] is the box of view['positions'], and comes with them")
        if isinstance(frame, (str, bytes)) or not hasattr(frame, "__len__") or len(frame) != 4:
            raise TypeError(f"view['frame'] is (x, y, width, height), got {frame!r}")
        box = [_state_number(v, "view['frame']") for v in frame]
        if box[2] <= 0 or box[3] <= 0:
            raise ValueError(f"view['frame'] has a width and height more than 0, got {frame!r}")
        out["frame"] = box
    blocks = value.get("open", now.get("open"))
    if blocks is not None:
        out["open"] = _norm_open(blocks)
    return out


def _norm_open(value: Any) -> List[List[str]]:
    """`view["open"]` as the viewer has it: a list of the blocks' paths of names, from the top."""
    form = "view['open'] takes a list of blocks, each a list of names from the top, or one name"

    def name(v: Any) -> str:
        if isinstance(v, str):
            return v
        if isinstance(v, numbers.Integral) and not isinstance(v, bool):
            return str(int(v))
        raise TypeError(f"{form}, got {v!r}")

    if isinstance(value, (str, bytes, dict)) or not isinstance(value, (list, tuple)):
        raise TypeError(f"{form}, got {value!r}")
    out = []
    for path in value:
        if isinstance(path, (list, tuple)):
            if not path:
                raise ValueError(f"{form}, got an empty one")
            out.append([name(v) for v in path])
        else:
            out.append([name(path)])
    return out


def _json_scalar(value: Any) -> Any:
    """An attribute's value as JSON has it, as the viewer's legend compares it: None, a bool, a
    string, an int or a finite float, and anything else as its string."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real) and math.isfinite(value):
        return float(value)
    return str(value)


def _norm_filters(value: Any) -> List[Dict[str, Any]]:
    """`value` as the viewer has its filters."""
    if value is None:
        return []
    if isinstance(value, dict) or not isinstance(value, (list, tuple)):
        raise TypeError(f"filters takes a list of dicts, got {value!r}")
    form = "a dict of 'attr', 'of', and 'range' or 'values'"
    out = []
    for f in value:
        f = _keys(f, "A filter", ("attr", "of", "range", "values"), form)
        attr, of, span = f.get("attr"), f.get("of"), f.get("range")
        if not isinstance(attr, str):
            raise TypeError(f"A filter's 'attr' is an attribute's name, got {attr!r}")
        if of not in (None, "nodes", "edges", "members"):
            raise ValueError(
                f"A filter's 'of' is 'nodes', 'edges' or, for a summary that opens, 'members', "
                f"got {of!r}"
            )
        if ("range" in f) == ("values" in f):
            raise ValueError(f"A filter has a 'range' or 'values', and not both, got {f!r}")
        if "values" in f:
            shown = f["values"]
            if isinstance(shown, (set, frozenset)):
                shown = sorted(shown, key=repr)
            if not isinstance(shown, (list, tuple)):
                raise TypeError(f"A filter's 'values' is a list of values, got {shown!r}")
            values: List[Any] = []
            for v in shown:
                if not (
                    v is None
                    or isinstance(v, (bool, str, numbers.Integral))
                    or (isinstance(v, numbers.Real) and math.isfinite(v))
                ):
                    raise TypeError(
                        f"A filter's 'values' are None, bools, strings or finite numbers, got {v!r}"
                    )
                v = _json_scalar(v)
                # Each once, 1 and True alike, as the legend's groups take them
                if v not in values:
                    values.append(v)
            out.append({"attr": attr, "of": of, "values": values})
            continue
        if isinstance(span, (str, bytes)) or not hasattr(span, "__len__") or len(span) != 2:
            raise TypeError(f"A filter's 'range' is a (low, high) pair, got {span!r}")
        lo, hi = (_state_number(v, "A filter's 'range'") for v in span)
        if lo > hi:
            raise ValueError(f"A filter's 'range' goes from low to high, got {span!r}")
        out.append({"attr": attr, "of": of, "range": [lo, hi]})
    return out


# The apps' frameworks (see `edgecase.shiny`, `edgecase.streamlit`, `edgecase.panel` and
# `edgecase.solara`) show a plot of the viewer's with the state that they keep for each of an
# app's sessions, and not with the plot's own, which the sessions may share


def _app_plot(value: Any, what: str) -> "StepPlayer":
    """`value`, a plot of the viewer's, or a graph, which `what` plots with the viewer, and with
    a seed, so that it is placed the same as an app's code runs again."""
    from edgecase.graph import Graph

    if isinstance(value, Graph):
        return value.plot(backend="viewer", seed=1)
    if not isinstance(value, StepPlayer):
        raise TypeError(
            f"{what} takes a plot of the viewer's or a graph, got {type(value).__name__}"
        )
    if not value._viewer:
        raise ValueError(f"{what} takes a plot with backend='viewer'")
    return value


def _app_html(plot: "StepPlayer") -> str:
    """The plot's HTML, without the runtime, with an ID that comes of what it shows, so that the
    same plot drawn again, as an app's code runs again, has the same HTML."""
    html = plot._html
    found = re.search(r'<ec-graph id="([^"]+)"', html)
    if found is None:
        return html
    digest = hashlib.sha1(html.replace(found.group(1), "").encode("utf-8")).hexdigest()[:12]
    return html.replace(found.group(1), f"ec-viewer-{digest}")


def _app_state(plot: "StepPlayer") -> Dict[str, Any]:
    """The state that an app's plot starts with, the plot's."""
    return {name: plot._raw(name) for name in STATES}


def _app_value(name: str, value: Any, now: Any = None, directed: bool = True) -> Any:
    """The state `name`, set by an app or given by the viewer (whose selection is in order, as
    `directed` keeps it), as the viewer has it, with what a view leaves out as in `now`. A view
    of `None` is the one that fits the graph."""
    if name == "selection":
        return _norm_selection(value, directed)
    if name == "view":
        return None if value is None else _norm_view(value, now or {})
    return _norm_filters(value)


class StepPlayer:
    """Interactive graph visualization result.

    Returned by `Graph.plot()`, and by the step players: `Graph.play()`,
    `Graph.plot_traversal()` and the `plot()` of `Graph.record_traversal()`. Renders inline in
    Jupyter via `_repr_html_`, with a PNG image of a plot (`_repr_png_`) for where HTML doesn't
    show, can be saved with `.save()`, and opens in a web browser with `.show()`.
    `.as_raw_html()` gives the HTML for a page of one's own.

    A plot drawn with `backend="viewer"` shows as a widget in a notebook's kernel (JupyterLab,
    Jupyter Notebook, VS Code, Colab, and marimo), whose `.selection`, `.view` and `.filters`
    follow the viewer, and move it when set, with `.on_change()` for a function to call as they
    change. Elsewhere, as in a page that Quarto renders, it is the HTML. A step player drawn
    with the viewer (with `backend="viewer"`, or `"auto"` for a large graph) is a widget too,
    with the same `.view` and `.filters`, but it shows no selection.

    See Also
    --------
    Graph.plot : Draw the graph, as a `StepPlayer`.
    Graph.play : Play the graph's step log, a frame for each step.
    runtime_tags : Put the viewer's runtime on a page once, for all its plots.

    Examples
    --------
    A plot is a `StepPlayer`, which a notebook shows as its drawing:

    ```{python}
    import edgecase as ec

    plot = ec.karate_club().plot(color_by="faction", seed=1)
    plot
    ```

    `save()` writes it to a file, in the format its extension names:

    ```{python}
    import os
    import tempfile

    folder = tempfile.mkdtemp()
    for ext in ["html", "svg", "png"]:
        plot.save(os.path.join(folder, f"karate.{ext}"))

    for name in sorted(os.listdir(folder)):
        size = os.path.getsize(os.path.join(folder, name))
        print(f"{name:12} {size / 1000:5.1f} kB")
    ```

    The HTML has the drawing with its tooltips, the SVG the drawing alone, for a page or a
    document of one's own, and the PNG an image of it, for where neither can go. A plot drawn
    with `backend="viewer"` also has a `selection`, a `view` and `filters` that follow the
    viewer, below.
    """

    def __init__(
        self,
        svg_str: str,
        html_str: str,
        for_files: Optional[Tuple[str, str]] = None,
        png: Optional[Callable[[], bytes]] = None,
        svg: Optional[Callable[[], Tuple[str, Optional[str]]]] = None,
        viewer: bool = False,
        graph: Any = None,
        home: Optional[Dict[str, float]] = None,
        state: Optional[Dict[str, Any]] = None,
        explore: Optional[Tuple[Path, str]] = None,
        scheme: str = "light dark",
        levels: Any = None,
    ) -> None:
        self._svg = svg_str
        # Without the viewer's runtime, for a plot of the viewer's, and for a summary that opens,
        # with where its levels go (see `_placed()`), and the levels
        self._marked = html_str
        self._levels = levels
        self._viewer = viewer
        # The SVG and HTML that `save()` writes instead, if they differ (for the default theme)
        self._for_files = for_files
        # What makes the PNG image, when it's first wanted, and the image
        self._make_png = png
        self._png: Optional[bytes] = None
        # What makes the SVG and the one for files, when it isn't the one that the HTML shows
        self._make_svg = svg
        # For a plot of the viewer's: the graph plotted, whose selection the viewer's sets; the
        # view that fits it; the state it shares with Python, until there is a widget, which
        # then holds it, at first the view and the filters of `state`; and the functions that
        # on_change() was given
        self._graph = graph
        self._directed = bool(graph is not None and graph.is_directed())
        self._home = dict(home or {})
        state = state or {}
        self._state: Dict[str, Any] = {
            "selection": {"nodes": [], "edges": []},
            "view": dict(state.get("view") or self._home),
            "filters": list(state.get("filters") or []),
        }
        self._widget: Any = None
        self._callbacks: List[Callable[[str, Any], Any]] = []
        # For a figure with an Explore button: the viewer's file, and the link to it in the HTML
        self._explore = explore
        # The `color-scheme` of a page of the rendering's own, as `show()` writes it
        self._scheme = scheme

    @property
    def _html(self) -> str:
        """The HTML, with the levels of a summary that opens as a page has them, where nothing
        has the rest (see `Levels.markup()`)."""
        return self._placed(self._marked)

    def _placed(self, html_str: str, levels: Optional[str] = None) -> str:
        """`html_str` with the levels of a summary that opens, `levels` (as `Levels` gives
        them), or those of a page."""
        if self._levels is None:
            return html_str
        from edgecase.reduction import LEVELS_MARK

        markup = self._levels.markup() if levels is None else levels
        return html_str.replace(LEVELS_MARK, markup, 1)

    def _hosted(self) -> bool:
        """Whether a summary's levels are past what the page holds, for a host to give."""
        return self._levels is not None and self._levels.hosted

    @property
    def svg(self) -> str:
        """The SVG of the rendering: a plot's drawing, or a step player's last frame.

        A plot of the viewer's has SVG elements for its nodes and edges, as `backend="svg"`
        draws them. A step player drawn with the viewer gives the SVG player's, made when it is
        first wanted, which raises `ValueError` for a graph too large to draw as SVG.
        """
        self._draw_svg()
        return self._svg

    def _draw_svg(self) -> None:
        if self._make_svg is not None:
            self._svg, for_file = self._make_svg()
            self._make_svg = None
            if self._for_files is not None and for_file is not None:
                self._for_files = (for_file, self._for_files[1])

    def _png_bytes(self) -> Optional[bytes]:
        if self._png is None and self._make_png is not None:
            self._png = self._make_png()
        return self._png

    # A notebook keeps every output: the HTML, and the PNG image for where HTML doesn't show.
    # Not the SVG, which would double what the HTML takes
    def _repr_html_(self) -> str:
        # In a notebook's kernel, the widget's page, which the kernel gives the levels of
        if self._hosted() and _widget_host():
            return self._with_runtime(self._placed(self._marked, self._levels.kernel()))
        return self.as_raw_html()

    def as_raw_html(self, runtime: Optional[str] = None) -> str:
        """The HTML of the rendering, to put in a page.

        A plot drawn with `backend="viewer"` is an `<ec-graph>` element, which the viewer's
        runtime draws (see `runtime_tags()`). With the runtime, the HTML works wherever it goes;
        a page that has the runtime once can take its plots without it, about 180 kB smaller
        each. The other renderings hold their own code, and `runtime=` doesn't change them. A
        summary whose levels are past what the page holds (see `reduce=` of `Graph.plot()`) has
        those that fit, the largest blocks first, and the rest don't open; `save()` writes a page
        that has them all.

        Parameters
        ----------
        runtime
            `"inline"` for the runtime after the element, or `"none"` for the element alone.
            Default is `None`, for what `set_runtime()` last set, at first `"inline"`. Any other
            value raises `ValueError`.

        Returns
        -------
        str
            The HTML.

        Examples
        --------
        The HTML with the runtime and without it differ by the runtime, in characters:

        ```{python}
        import edgecase as ec

        plot = ec.karate_club().plot(backend="viewer")
        len(plot.as_raw_html()) - len(plot.as_raw_html(runtime="none"))
        ```
        """
        return self._with_runtime(self._html, runtime)

    # In a notebook's kernel, a plot of the viewer's is its widget. The HTML and the PNG image,
    # which IPython adds to it, stay for where widgets don't show
    def _repr_mimebundle_(self, include: Any = None, exclude: Any = None) -> Any:
        if not (self._viewer and _widget_host()):
            return None
        data, metadata = self.widget._repr_mimebundle_()
        data["text/plain"] = repr(self)
        return data, metadata

    # marimo runs the widget itself
    def _display_(self) -> Any:
        return self.widget if self._viewer else _Shown(self)

    @property
    def widget(self) -> Any:
        """The widget that shows a plot of the viewer's in a notebook.

        It is an [anywidget](https://anywidget.dev), made when it is first wanted, which a
        notebook shows when it shows the plot, so this is for putting the plot in a layout of
        widgets of one's own. Its module is the viewer's runtime, about 180 kB, so it works
        offline, and in a notebook saved with its widgets' state. A step player drawn with the
        viewer has one too. It is `None` for a rendering that isn't the viewer's. For a summary
        whose levels are past what its page holds (see `reduce=` of `Graph.plot()`), the widget
        asks the kernel for each block as it opens, which the kernel builds then, so its levels
        open while the kernel runs; the notebook's HTML of it, for where widgets don't show, has
        the top level.

        Examples
        --------
        ```python
        import edgecase as ec
        import ipywidgets as widgets

        g = ec.karate_club()
        names = ["force", "circular"]
        plots = [g.plot(layout=name, backend="viewer", width=420) for name in names]
        widgets.HBox([p.widget for p in plots])
        ```
        """
        if not self._viewer:
            return None
        if self._widget is None:
            html_str = self._marked
            if self._levels is not None:
                html_str = self._placed(html_str, self._levels.kernel())
            widget = _widget_class()(html=html_str, **self._state)
            widget.observe(lambda change: self._changed(change["name"]), names=list(STATES))
            # Which asks the kernel for the levels past those in the page
            if self._hosted():
                widget.on_msg(self._levels.reply)
            self._widget = widget
        return self._widget

    def _raw(self, name: str) -> Any:
        """The state `name` as the viewer and its widget have it."""
        held = getattr(self._widget, name) if self._widget is not None else self._state[name]
        if name == "selection":
            return _norm_selection(held, self._directed)
        if name == "view":
            return _norm_view(held, held) if held else {}
        return _norm_filters(held)

    def _set(self, name: str, value: Any) -> None:
        if value == self._raw(name):
            return
        if self._widget is not None:
            # Which tells `_changed()`
            setattr(self._widget, name, value)
        else:
            self._state[name] = value
            self._changed(name)

    def _check_viewer(self, name: str) -> None:
        if not self._viewer:
            raise ValueError(f"Only a plot with backend='viewer' has a {name}")

    def _changed(self, name: str) -> None:
        value = getattr(self, name)
        if name == "selection" and self._graph is not None:
            self._select(value)
        for callback in list(self._callbacks):
            callback(name, value)

    def _select(self, selection: Dict[str, list]) -> None:
        """Make the plotted graph's selection the viewer's, of the nodes and edges it still has.
        A graph selects nodes or edges, so where the viewer has both, the graph has its nodes."""
        g = self._graph
        nodes = [i for i in selection["nodes"] if g.has_node(i)]
        edges: set = set()
        if not nodes:
            for u, v in selection["edges"]:
                if g.has_node(u) and g.has_node(v):
                    edges.update(g.find_edge_ids(u, v))
        g._set_selection(nodes, sorted(edges))

    @property
    def selection(self) -> Optional[Dict[str, list]]:
        """The nodes and edges selected in a plot of the viewer's.

        It is a dict of `"nodes"`, the selected nodes' IDs, and `"edges"`, the ends `(u, v)` of
        the selected edges (an undirected edge's in the order of their IDs), each in order. It
        follows the viewer as nodes and edges are clicked or lassoed there, and setting it
        selects them in the viewer, leaving out those that the plot doesn't have. Either key can
        be left out, and `None` clears the selection. A pair selects every edge between its
        ends. It is `None` for a plot that isn't the viewer's, and setting it raises
        `ValueError`. A step player drawn with the viewer shows the states of its frames rather
        than a selection, so nothing selects there, and a selection set doesn't show.

        The selection is also the plotted graph's, for `highlight="selection"`,
        `get_selected_node_ids()` and the other selection methods: each change of it replaces
        the graph's. A graph selects nodes or edges, so where the viewer has both, the graph
        has the nodes. Selecting in the graph doesn't change the viewer's selection; setting
        this does.

        Examples
        --------
        Selecting the club's instructor and its administrator, nodes 1 and 34, in the viewer
        selects them in the graph too:

        ```{python}
        import edgecase as ec

        g = ec.karate_club()
        p = g.plot(backend="viewer")
        p.selection = {"nodes": [1, 34]}
        g.get_selected_node_ids()
        ```
        """
        if not self._viewer:
            return None
        raw = self._raw("selection")
        return {"nodes": raw["nodes"], "edges": [tuple(e) for e in raw["edges"]]}

    @selection.setter
    def selection(self, value: Optional[Dict[str, list]]) -> None:
        self._check_viewer("selection")
        self._set("selection", _norm_selection(value, self._directed))

    @property
    def view(self) -> Optional[Dict[str, float]]:
        """The viewer's camera: what it centers on and how far it zooms in.

        It is a dict of `"x"` and `"y"`, the center, in the plot's own units (those of the SVG's
        viewBox, in which the layout places the nodes), and `"zoom"`, 1 where the graph fits the
        box, from 0.25 to 1000. Once the viewer's simulation has moved the nodes, or where
        `plot(view=...)` placed them, it also has `"positions"`, the nodes' `[x, y]` by their
        IDs, as they were when the simulation last paused or settled, and `"frame"`, the box
        `[x, y, width, height]` that zoom 1 fits. It follows the viewer once a pan or a zoom
        comes to a stop, and setting it pans and zooms the viewer there, and puts the nodes at
        the positions it has (stopping the simulation) unless they are there already, with any
        key left out kept as it is, and `None` for the view that fits the graph.
        `plot(view=...)` takes the same dict, to start there, and to draw as SVG or PNG what the
        viewer shows there. A 3D plot's view also has `"z"`, the depth of the point that the
        camera turns about, and the turn, `"yaw"` and `"pitch"` in degrees, and its positions
        are `[x, y, z]` (see `plot(dim=3)`). With the levels open (see `plot(reduce=...)`), it
        has `"open"`, the blocks open all the way that hold none of the others, each as a list of
        its name and those of the blocks that hold it, from the top; setting it opens those and
        the blocks that hold them. It is `None` for a plot that isn't the viewer's.

        Examples
        --------
        Zooming in twice as far, at the same center (its numbers rounded here):

        ```{python}
        import edgecase as ec

        p = ec.karate_club().plot(backend="viewer")
        p.view = {**p.view, "zoom": 2}
        {key: round(value, 2) for key, value in p.view.items()}
        ```
        """
        if not self._viewer:
            return None
        return self._raw("view")

    @view.setter
    def view(self, value: Optional[Dict[str, float]]) -> None:
        self._check_viewer("view")
        self._set("view", _norm_view(self._home if value is None else value, self._raw("view")))

    @property
    def filters(self) -> Optional[List[Dict[str, Any]]]:
        """The filters of the viewer's Filter tab and its legend that hide part of the plot.

        It is a list of dicts, one for each filter that hides something: `"attr"`, the attribute
        it filters by, `"of"`, `"nodes"` or `"edges"`, whose attribute that is, and either
        `"range"`, the `(low, high)` range of a numeric attribute's values that it shows, from
        the Filter tab, or `"values"`, the list of the values that it shows of an attribute that
        the legend has swatches for, those not clicked off. It follows the viewer, and setting
        it puts these filters there in place of its own, each range in that of its attribute's
        values, and turns off the legend's other swatches of each attribute of values. `"of"`
        can be left out (or `None`), for the nodes' attribute of the name if there is one, and
        the edges' if not. A filter of an attribute that the viewer doesn't have is left out,
        and `None` or `[]` removes the filters. `plot(filters=...)` takes the same list, to
        start with. It is `None` for a plot that isn't the viewer's.

        Examples
        --------
        Showing only the instructor's faction, as clicking off the other's swatch in the legend
        does:

        ```{python}
        import edgecase as ec

        p = ec.karate_club().plot(color_by="faction", backend="viewer")
        p.filters = [{"attr": "faction", "values": [1]}]
        p.filters
        ```
        """
        if not self._viewer:
            return None
        return [
            {**f, "range": tuple(f["range"])} if "range" in f else f for f in self._raw("filters")
        ]

    @filters.setter
    def filters(self, value: Optional[List[Dict[str, Any]]]) -> None:
        self._check_viewer("filters")
        self._set("filters", _norm_filters(value))

    def on_change(self, callback: Callable[[str, Any], Any]) -> Callable[[str, Any], Any]:
        """Call a function whenever the viewer's selection, view or filters change.

        The function is called with the name of what changed (`"selection"`, `"view"` or
        `"filters"`) and its new value, as the property of that name gives it, whether it
        changed in the viewer or was set from Python. For the selection, the plotted graph's
        selection has changed with it by then (see `selection`). As each `on_change()` adds a
        function, a function can be given as a decorator.

        Parameters
        ----------
        callback
            The function, taking `(name, value)`. Anything else raises `TypeError`, and so does
            a plot that isn't the viewer's (`ValueError`).

        Returns
        -------
        Callable
            `callback`, as it was given.

        Examples
        --------
        A function that reports each new selection, called here by a selection set from Python:

        ```{python}
        import edgecase as ec

        g = ec.karate_club()
        p = g.plot(backend="viewer")

        @p.on_change
        def changed(name, value):
            if name == "selection":
                print(len(value["nodes"]), "nodes selected")

        p.selection = {"nodes": [1, 2, 3]}
        ```
        """
        self._check_viewer("on_change()")
        if not callable(callback):
            raise TypeError(f"callback= must be a function; got {type(callback).__name__}")
        self._callbacks.append(callback)
        return callback

    def _with_runtime(self, html_str: str, runtime: Optional[str] = None) -> str:
        runtime = _runtime if runtime is None else _check_runtime(runtime)
        if self._viewer and runtime == "inline":
            return f"{html_str}\n{runtime_tags()}"
        return html_str

    def _repr_png_(self) -> Optional[Tuple[bytes, Dict[str, int]]]:
        # The image has more pixels than the plot, for high-density screens, and shows at its size
        png = self._png_bytes()
        if png is None:
            return None
        width, height = struct.unpack(">II", png[16:24])
        return png, {"width": round(width / RASTER_SCALE), "height": round(height / RASTER_SCALE)}

    def save(self, path: Union[str, os.PathLike]) -> None:
        """Write the rendering to the file `path`, in the format of its extension.

        `.html` (or `.htm`) is for the HTML with its tooltips and controls, `.svg` for the SVG
        (see `svg`), and `.png` for the PNG image of a plot. A step player has no PNG image, and
        `.png` raises `ValueError` for one, as does any other extension. A summary whose levels
        are past what its page holds (see `reduce=` of `Graph.plot()`) has them in files beside
        the page, in the folder named after it (`<name>_files`, for `<name>.html`), which goes
        with the page, from a server or the file system alike. Files of levels in it from before
        are replaced, and the rest of it is left as it was."""
        p = Path(path)
        suffix = p.suffix.lower()
        if suffix == ".svg":
            self._draw_svg()
        svg_str, html_str = self._for_files or (self._svg, self._marked)
        if suffix in (".html", ".htm"):
            p.write_text(self._html_at(self._with_levels(html_str, p), p), encoding="utf-8")
        elif suffix == ".svg":
            p.write_text(svg_str, encoding="utf-8")
        elif suffix == ".png":
            png = self._png_bytes()
            if png is None:
                raise ValueError(
                    "Only a plot() can be saved as .png; save this one as .html or .svg"
                )
            p.write_bytes(png)
        else:
            raise ValueError(
                f"Can't save to {str(path)!r}: the extension must be .html, .svg or .png"
            )

    def _with_levels(self, html_str: str, page: Path) -> str:
        """`html_str` (with `LEVELS_MARK`) for a file at `page`, with the levels of a summary that
        opens: in it, or past what it holds, in files beside it, in the folder named after it
        (`<name>_files`), which a browser opens from a server and from the file system alike."""
        if not self._hosted():
            return self._placed(html_str)
        folder = page.with_name(f"{page.stem}_files")
        href = urllib.parse.quote(folder.name) + "/"
        v = hashlib.sha1(html_str.encode("utf-8")).hexdigest()[:12]
        return self._placed(html_str, self._levels.write(folder, href, v))

    def _html_at(self, html_str: str, page: Path) -> str:
        """`html_str` with the runtime, for a file at `page`: with the Explore button's link
        from there."""
        if self._explore is not None:
            file, href = self._explore
            old = f'class="ec-explore" href="{href}"'
            html_str = html_str.replace(old, f'class="ec-explore" href="{_href(file, page)}"', 1)
        return self._with_runtime(html_str, "inline")

    def show(self) -> None:
        """Open the rendering in a tab of the default web browser.

        This is for a script or the Python prompt, where nothing displays a plot. The rendering
        is written as a page of its own, with its tooltips and controls, to a temporary file,
        which the browser opens. The page is as the plot shows on screen: in the automatic
        theme, unless `theme=` set one, it follows the browser's color scheme, where a file
        that `save()` writes is light. A plot of the viewer's starts as it was drawn, rather
        than at a selection, view or filters set since; a summary's levels past what the page
        holds are in files beside it, as `save()` writes them, in a temporary folder of its own.
        Where no browser can be opened, as on a server without a display, a warning says where
        the file is.

        Examples
        --------
        ```python
        import edgecase as ec

        ec.karate_club().plot(color_by="faction", backend="viewer").show()
        ```
        """
        if self._hosted():
            # In a folder of its own, with its levels' files
            path = Path(tempfile.mkdtemp(prefix="edgecase-")) / "plot.html"
        else:
            fd, name = tempfile.mkstemp(prefix="edgecase-", suffix=".html")
            os.close(fd)
            path = Path(name)
        html_str = self._with_levels(self._marked, path)
        path.write_text(_page(self._html_at(html_str, path), self._scheme), encoding="utf-8")
        if not webbrowser.open(path.as_uri()):
            warnings.warn(
                f"No web browser could be opened; the plot is at {path}",
                stacklevel=_user_stacklevel(),
            )

    def __repr__(self) -> str:
        return f"StepPlayer({len(self._svg)} chars)"


class _Shown:
    """A rendering as marimo shows what isn't a widget, its HTML and its PNG image."""

    def __init__(self, player: StepPlayer) -> None:
        self._player = player

    def _repr_html_(self) -> str:
        return self._player._repr_html_()

    def _repr_png_(self) -> Any:
        return self._player._repr_png_()


# ---------------------------------------------------------------------------
# Layout algorithms
# ---------------------------------------------------------------------------


def _circle_order(nodes: list, edges) -> list:
    """The nodes in the order a depth-first search meets them, for going around a circle.

    `nodes` come in the preferred order: each search starts from the first node not yet met and
    moves on to neighbors in that order. Edge direction is ignored. Linked nodes then tend to sit
    next to each other: a tree has no crossing edges, and a ring numbered in order stays a ring.
    """
    rank = {v: i for i, v in enumerate(nodes)}
    adj: Dict[Any, set] = {v: set() for v in nodes}
    for s, t in edges:
        if s != t and s in adj and t in adj:
            adj[s].add(t)
            adj[t].add(s)
    seen: set = set()
    order = []
    for root in nodes:
        stack = [root]
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v)
            order.append(v)
            # pushed last-first, so the earliest neighbor is visited next
            stack.extend(sorted(adj[v] - seen, key=rank.__getitem__, reverse=True))
    return order


def _circular_layout(
    node_ids: List[str],
    width: float,
    height: float,
    padding: float = 60,
    edges: Optional[List[Tuple[str, str]]] = None,
) -> Dict[str, Tuple[float, float]]:
    n = len(node_ids)
    if n == 0:
        return {}
    if n == 1:
        return {node_ids[0]: (width / 2, height / 2)}

    # Node IDs come in storage order, which isn't the order the nodes were added, so start from
    # ID order, and with the edges go around the circle in depth-first order from there, as
    # `layout_circular()` does, so that linked nodes sit near each other
    if all(nid.isdigit() for nid in node_ids):
        node_ids = sorted(node_ids, key=int)
    if edges is not None:
        node_ids = _circle_order(node_ids, edges)
    cx, cy = width / 2, height / 2
    r = min(width, height) / 2 - padding
    positions = {}
    for i, nid in enumerate(node_ids):
        angle = 2 * math.pi * i / n - math.pi / 2
        positions[nid] = (cx + r * math.cos(angle), cy + r * math.sin(angle))
    return positions


def _random_layout(
    node_ids: List[str],
    width: float,
    height: float,
    padding: float = 60,
    seed: Optional[int] = None,
    dim: int = 2,
) -> Dict[str, Tuple[float, ...]]:
    """Positions scattered uniformly over the canvas, within `padding` of its edges, or with
    `dim=3`, through the cube on that square's shorter side, its z from the middle."""
    rng = random.Random(seed)
    depth = (min(width, height) - 2 * padding) / 2
    positions: Dict[str, Tuple[float, ...]] = {}
    for nid in node_ids:
        x = rng.uniform(padding, width - padding)
        y = rng.uniform(padding, height - padding)
        positions[nid] = (x, y, rng.uniform(-depth, depth)) if dim == 3 else (x, y)
    return positions


def _stored_layout(
    graph,
    node_ids: list,
    attr: str,
    width: float,
    height: float,
    padding: float = 60,
    dim: Optional[int] = None,
) -> Tuple[Dict[str, Tuple[float, ...]], int]:
    """Canvas positions from a node attribute holding `(x, y)` coordinates, or `(x, y, z)`
    in 3D, and the number of them that a node has.

    The coordinates are fitted to the canvas with their aspect ratio kept, and `y` points up
    (as in the `layout_*()` methods and NetworkX drawings). In 3D, z is scaled as x and y are,
    from its middle, toward the viewer. `dim` is `plot(dim=)`: None takes the attribute's, 2
    takes the x and y of triples, and 3 raises for pairs. Raises `ValueError` if no node has
    the attribute, or if some node lacks it or holds something other than two finite numbers,
    or three, alike on every node.
    """
    raw: Dict[str, Tuple[float, ...]] = {}
    bad = []
    for nid in node_ids:
        obj = graph.get_node(nid)
        value = obj.attributes.get(attr) if obj is not None and obj.attributes else None
        try:
            if isinstance(value, (str, bytes)):
                raise ValueError
            at = tuple(float(v) for v in value)
            if len(at) not in (2, 3) or not all(math.isfinite(v) for v in at):
                raise ValueError
        except (TypeError, ValueError):
            bad.append((nid, value))
            continue
        raw[str(nid)] = at
    if not raw:
        raise ValueError(
            f"Unknown layout {attr!r}; use one of {', '.join(map(repr, LAYOUTS))}, or the name "
            "of a node attribute holding (x, y) positions (set by the layout_*() methods)"
        )
    sizes = sorted({len(at) for at in raw.values()})
    if bad or len(sizes) > 1:
        nid, value = bad[0] if bad else next((i, v) for i, v in raw.items() if len(v) == 2)
        held = len(bad) if bad else sum(len(v) == 2 for v in raw.values())
        raise ValueError(
            f"Layout attribute {attr!r} must hold an (x, y) pair of finite numbers on every "
            f"node, or an (x, y, z) triple on every node; {held} of {len(node_ids)} nodes don't "
            f"(node {nid!r} has {value!r})"
        )
    held = sizes[0]
    if dim == 3 and held == 2:
        raise ValueError(
            f"dim=3 draws (x, y, z) positions, and layout attribute {attr!r} holds (x, y) pairs; "
            "lay the graph out in 3D (as with layout_force(dim=3)), or leave dim= out"
        )
    dim = held if dim is None else dim

    def fitted(axis: int) -> Tuple[float, float]:
        values = [p[axis] for p in raw.values()]
        return min(values), max(values)

    (x0, x1), (y0, y1) = fitted(0), fitted(1)
    range_x, range_y = (x1 - x0) or 1.0, (y1 - y0) or 1.0
    scale = min((width - 2 * padding) / range_x, (height - 2 * padding) / range_y)
    mid_x, mid_y = (x0 + x1) / 2, (y0 + y1) / 2
    if dim == 2:
        return {
            nid: (width / 2 + (p[0] - mid_x) * scale, height / 2 - (p[1] - mid_y) * scale)
            for nid, p in raw.items()
        }, 2
    mid_z = sum(fitted(2)) / 2
    return {
        nid: (
            width / 2 + (p[0] - mid_x) * scale,
            height / 2 - (p[1] - mid_y) * scale,
            (p[2] - mid_z) * scale,
        )
        for nid, p in raw.items()
    }, 3


def _remove_overlaps(
    positions: Dict[str, Tuple[float, float]],
    radii: Dict[str, float],
    padding: float = 2.0,
    max_passes: int = 50,
    seed: Optional[int] = None,
) -> Dict[str, Tuple[float, float]]:
    """Push overlapping nodes apart until no circles overlap.

    Uses iterative pairwise displacement with grid acceleration.
    Each pass finds overlapping pairs and pushes them apart by half
    the overlap distance each, along the line connecting their centers.
    """
    from edgecase._core import remove_overlaps

    ids = list(positions.keys())
    if len(ids) < 2:
        return dict(positions)
    # A pair is pushed apart when the lesser of its two IDs is visited
    order = [0] * len(ids)
    for rank, i in enumerate(sorted(range(len(ids)), key=ids.__getitem__)):
        order[i] = rank
    xs, ys = remove_overlaps(
        [positions[nid][0] for nid in ids],
        [positions[nid][1] for nid in ids],
        [radii.get(nid, 5.0) for nid in ids],
        order,
        random.Random(seed),
        padding=padding,
        max_passes=max_passes,
    )
    return {nid: (x, y) for nid, x, y in zip(ids, xs, ys)}


# The most of a plot's area that its nodes, each with half the padding around it, can cover for
# `node_overlap="auto"` to push them apart. Past it, there's no room to: overlap removal only
# spreads the nodes out into an even carpet that hides the graph's shape, and takes the longer
# the more crowded they are
OVERLAP_COVER_MAX = 0.2

# The most of a plot's area that nodes sized in proportion to counts (`build_scene(proportional=
# True)`, as `plot(reduce=)` draws them) cover at the automatic node size, so that overlap
# removal has room to push them apart
PROPORTIONAL_COVER = 0.12


def _overlap_cover(radii: Sequence[float], padding: float, width: float, height: float) -> float:
    """The share of a `width` by `height` plot that circles of `radii`, each grown by half of
    `padding`, cover, with their overlaps counted as many times as they're covered."""
    covered = sum((r + padding / 2) ** 2 for r in radii)
    return math.pi * covered / max(float(width) * float(height), 1.0)


def _turn_to_fill(
    raw: Dict[int, Tuple[float, ...]], width: float, height: float
) -> Dict[int, Tuple[float, ...]]:
    """Rotate layout coordinates to the angle at which they are drawn largest in a frame.

    A force layout's orientation is arbitrary, so without this a long graph can come out
    upright in a wide frame and be drawn small. Angles are tried in 5-degree steps, and the
    first of any that fit equally well wins, so the result is deterministic. In 3D, the turn is
    about z, which is kept.
    """
    pts = list(raw.values())
    best_angle, best_scale = 0.0, 0.0
    for step in range(36):
        angle = math.radians(step * 5)
        c, s = math.cos(angle), math.sin(angle)
        us = [p[0] * c - p[1] * s for p in pts]
        vs = [p[0] * s + p[1] * c for p in pts]
        range_u = max(us) - min(us)
        range_v = max(vs) - min(vs)
        if range_u == 0 and range_v == 0:
            return raw
        scale = min(
            width / range_u if range_u > 0 else math.inf,
            height / range_v if range_v > 0 else math.inf,
        )
        if scale > best_scale * (1 + 1e-9):
            best_angle, best_scale = angle, scale
    if best_angle == 0.0:
        return raw
    c, s = math.cos(best_angle), math.sin(best_angle)
    return {idx: (x * c - y * s, x * s + y * c, *rest) for idx, (x, y, *rest) in raw.items()}


def _turn_to_face(raw: Dict[int, Tuple[float, ...]]) -> Dict[int, Tuple[float, ...]]:
    """Rotate a 3D layout so that it spreads most along x, then along y, and least along z,
    toward the viewer: its principal axes, each pointed so that its largest component is
    positive, which makes the turn deterministic, and the last flipped if need be so that the
    turn is a rotation rather than a reflection."""
    import numpy as np

    if len(raw) < 2:
        return raw
    at = np.array(list(raw.values()), dtype=float)
    at -= at.mean(axis=0)
    _, axes = np.linalg.eigh(at.T @ at)
    axes = axes[:, ::-1]
    axes *= np.where(axes[np.abs(axes).argmax(axis=0), [0, 1, 2]] < 0, -1.0, 1.0)
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    return {idx: tuple(float(v) for v in p) for idx, p in zip(raw, at @ axes)}


def _force_layout_raw(
    n: int,
    edges: List[Tuple[int, int]],
    seed: Optional[int],
    forces: Dict[str, Any],
    groups: Optional[List[int]] = None,
    radius: Optional[List[float]] = None,
    dim: int = 2,
) -> Dict[int, Tuple[float, ...]]:
    """The multilevel force layout (`edgecase._core.force_layout()`) of the nodes `0..n` under
    `forces` (as `_check_forces()` gives them), in `dim` dimensions, keyed by node index, in the
    layout's own units. With `groups`, each node's group (0 for none), the cluster force pulls
    them together, and `radius` has the nodes' radii for the collision force, in the layout's
    units."""
    from edgecase._core import force_layout

    count = max(groups, default=0) if groups is not None else 0
    model = {k: v for k, v in forces.items() if k not in ("cluster_by", "pieces")}
    model["cluster"] = count > 0
    cols, _ = force_layout(
        n,
        [s for s, _ in edges],
        [t for _, t in edges],
        dim=dim,
        seed=seed,
        forces=model,
        cluster=groups if count else None,
        groups=count,
        radius=radius,
    )
    return dict(enumerate(zip(*cols)))


def _index_components(n: int, edges: List[Tuple[int, int]]) -> List[List[int]]:
    """The connected components of nodes `0..n`, largest first, ties by their first node."""
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for s, t in edges:
        rs, rt = find(s), find(t)
        if rs != rt:
            parent[max(rs, rt)] = min(rs, rt)
    groups: Dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda c: (-len(c), c[0]))


def _shelve(
    pieces: List[Tuple[Dict[int, Tuple[float, ...]], float, float]],
    gap: float,
    width: float,
    height: float,
) -> Tuple[Dict[int, Tuple[float, ...]], float, float]:
    """Shelve `pieces`, each its positions from its corner and its width and height, in rows, in
    order, at the row width that lets the whole be drawn largest in a `width` by `height` frame.
    Returns the positions from the whole's corner, and its width and height."""
    from edgecase._core import shelve_pieces

    # The rows to shelve the pieces in, in order, and the width of the widest
    best_rows = []
    lengths = shelve_pieces(
        [p[1] for p in pieces],
        [p[2] for p in pieces],
        gap,
        width,
        height,
        # The rows are chosen by comparing totals that have to agree with the sums below
        compensated=sys.version_info >= (3, 12),
    )
    for length in lengths:
        start = best_rows[-1][-1] + 1 if best_rows else 0
        best_rows.append(list(range(start, start + length)))
    total_w = max(sum(pieces[k][1] for k in row) + gap * (len(row) - 1) for row in best_rows)
    out: Dict[int, Tuple[float, ...]] = {}
    y0 = 0.0
    for row in best_rows:
        row_h = max(pieces[k][2] for k in row)
        row_w = sum(pieces[k][1] for k in row) + gap * (len(row) - 1)
        x0 = (total_w - row_w) / 2
        for k in row:
            rel, w, h = pieces[k]
            dy = y0 + (row_h - h) / 2
            for i, (x, y, *z) in rel.items():
                out[i] = (x0 + x, dy + y, *z)
            x0 += w + gap
        y0 += row_h + gap
    return out, total_w, y0 - gap


def _ball(
    pieces: List[Tuple[Dict[int, Tuple[float, ...]], float]],
    packer: Any,
    near: Optional[Tuple[float, float, float]] = None,
) -> Dict[int, Tuple[float, ...]]:
    """Pack `pieces`, each its positions from its middle and the radius of a ball around them
    (with half the gap to keep), with `packer` (a `BallPacker`), among the pieces it has packed
    before: the first where there's room nearest `near` (or the middle), and the rest in a ball
    around it, in order from the middle out. Returns the positions."""
    out: Dict[int, Tuple[float, ...]] = {}
    for (rel, _), (cx, cy, cz) in zip(pieces, packer.pack([r for _, r in pieces], near)):
        for i, (x, y, z) in rel.items():
            out[i] = (x + cx, y + cy, z + cz)
    return out


# In 3D with groups, the room kept around each group's ball, as a share of its radius, so that
# the groups are dense balls with room between them rather than one evenly mixed ball
GROUP_ROOM = 0.5


def _spread(t: int) -> Tuple[float, float, float]:
    """The `t`th of a sequence of directions that spreads evenly over the sphere from any start,
    as `BallPacker` tries them (the R2 sequence, by area)."""
    # The plastic number, whose powers step the sequence
    g = 1.324_717_957_244_746
    z = 2 * ((0.5 + t / g) % 1) - 1
    ring = math.sqrt(max(0.0, 1 - z * z))
    angle = 2 * math.pi * ((0.5 + t / (g * g)) % 1)
    return (ring * math.cos(angle), ring * math.sin(angle), z)


def _middle_and_reach(
    points: Sequence[Tuple[float, ...]],
) -> Tuple[Tuple[float, float, float], float]:
    """The mean of 3D `points` and the farthest that any is from it (the origin and 0 for
    none)."""
    if not points:
        return (0.0, 0.0, 0.0), 0.0
    mid = (
        sum(p[0] for p in points) / len(points),
        sum(p[1] for p in points) / len(points),
        sum(p[2] for p in points) / len(points),
    )
    reach = max(math.dist(p, mid) for p in points)
    return mid, reach


def _turned_toward(
    piece: Tuple[Dict[int, Tuple[float, ...]], float],
    nodes: List[int],
    u: Tuple[float, float, float],
) -> Tuple[Dict[int, Tuple[float, ...]], float]:
    """A 3D `piece` (its positions from its middle, and its radius) turned about z, so that it
    still faces the viewer, to put the middle of its `nodes` on the side of `u`."""
    rel, radius = piece
    cx = sum(rel[i][0] for i in nodes) / len(nodes)
    cy = sum(rel[i][1] for i in nodes) / len(nodes)
    if math.hypot(cx, cy) < 1e-9 or math.hypot(u[0], u[1]) < 1e-9:
        return piece
    a = math.atan2(u[1], u[0]) - math.atan2(cy, cx)
    c, s = math.cos(a), math.sin(a)
    return {i: (c * x - s * y, s * x + c * y, z) for i, (x, y, z) in rel.items()}, radius


def _pack_components(
    components: List[List[int]],
    edges: List[Tuple[int, int]],
    width: float,
    height: float,
    lay: Callable[[List[int], List[Tuple[int, int]]], Dict[int, Tuple[float, ...]]],
    dim: int = 2,
    groups: Optional[List[int]] = None,
) -> Tuple[Dict[int, Tuple[float, ...]], List[float]]:
    """Lay out each component alone and pack them to fill a `width` by `height` frame.

    `lay(nodes, edges)` lays out a piece, of the nodes `nodes` and the edges between their
    places among them, by place. In 2D, each piece is sized by the square root of its node
    count, so nodes are spaced alike in all of them, and the pieces go into rows, largest first,
    at the row width that lets the whole be drawn largest in the frame (see `_shelve()`). In 3D,
    each is sized by the cube root, as the ball that as many single nodes take, and the pieces
    are packed in a ball, the largest in the middle (see `_ball()`).

    With `groups`, each node's group of the cluster force (0 for none), the pieces are packed by
    cluster: each goes with the group most of its nodes are in (the first of those tied), and
    the groups go largest first. In 2D, each group's pieces are shelved together, and then the
    groups as pieces. In 3D, each group's pieces are packed in a ball of their own (see
    `BallPacker`): its single nodes in the middle, its larger pieces around them, and last
    those with nodes of another group, at the side facing that group's ball, each turned about
    z to put those nodes on that side. The groups' balls are packed in a ball with room between
    them (`GROUP_ROOM`), and as which side faces which depends on where the balls are, they're
    packed twice: first with those pieces at sides spread apart, for the balls' sizes, and then
    facing the balls where they went, at the sizes that the balls then are.

    Returns the positions, by node, and for each node the length in them of a unit of its
    piece's layout (1 for a node alone).
    """
    which = {}
    for ci, comp in enumerate(components):
        for j, i in enumerate(comp):
            which[i] = (ci, j)
    comp_edges: List[List[Tuple[int, int]]] = [[] for _ in components]
    for s, t in edges:
        ci, js = which[s]
        comp_edges[ci].append((js, which[t][1]))

    gap = 1.2
    # In 2D, positions relative to the piece's corner, with its width and height; in 3D,
    # positions relative to its middle, with the radius of a ball around them
    pieces: List[Tuple[Any, ...]] = []
    unit = [1.0] * len(which)
    for comp, cedges in zip(components, comp_edges):
        if len(comp) == 1:
            alone = {comp[0]: (0.0,) * dim}
            pieces.append((alone, 0.0, 0.0) if dim == 2 else (alone, gap / 2))
            continue
        if dim == 3:
            raw = lay(comp, cedges)
            lo = [min(p[k] for p in raw.values()) for k in range(3)]
            hi = [max(p[k] for p in raw.values()) for k in range(3)]
            mids = [(a + b) / 2 for a, b in zip(lo, hi)]
            extent = max(b - a for a, b in zip(lo, hi)) or 1.0
            f = 1.2 * (2 * len(comp)) ** (1 / 3) / extent
            for i in comp:
                unit[i] = f
            rel = {comp[j]: tuple((p[k] - mids[k]) * f for k in range(3)) for j, p in raw.items()}
            reach = max(math.sqrt(sum(v * v for v in p)) for p in rel.values())
            pieces.append((rel, reach + gap / 2))
            continue
        raw = _turn_to_fill(lay(comp, cedges), width, height)
        xs = [p[0] for p in raw.values()]
        ys = [p[1] for p in raw.values()]
        min_x, min_y = min(xs), min(ys)
        extent = max(max(xs) - min_x, max(ys) - min_y) or 1.0
        size = 1.2 * math.sqrt(len(comp))
        f = size / extent
        for i in comp:
            unit[i] = f
        rel = {comp[j]: ((p[0] - min_x) * f, (p[1] - min_y) * f) for j, p in raw.items()}
        pieces.append((rel, (max(xs) - min_x) * f, (max(ys) - min_y) * f))

    if groups is None:
        if dim == 3:
            from edgecase._core import BallPacker

            return _ball(pieces, BallPacker(gap / 2)), unit
        return _shelve(pieces, gap, width, height)[0], unit

    # The pieces of each group, by the group most of their nodes are in, and the groups in
    # order of their node counts, ties by their first piece
    of: Dict[int, List[int]] = {}
    count: Dict[int, int] = {}
    # And of the pieces with nodes of more than one group, the group most of the rest are in
    other: Dict[int, int] = {}
    for k, comp in enumerate(components):
        tally: Dict[int, int] = {}
        for i in comp:
            if groups[i]:
                tally[groups[i]] = tally.get(groups[i], 0) + 1
        group = min(tally, key=lambda g: (-tally[g], g)) if tally else 0
        of.setdefault(group, []).append(k)
        count[group] = count.get(group, 0) + len(comp)
        if len(tally) > 1:
            other[k] = min((g for g in tally if g != group), key=lambda g: (-tally[g], g))
    order = sorted(of, key=lambda g: (-count[g], of[g][0]))
    if dim == 2:
        blocks = []
        for group in order:
            chosen = [pieces[k] for k in of[group]]
            blocks.append(_shelve(chosen, gap, width, height) if len(chosen) > 1 else chosen[0])
        return _shelve(blocks, gap, width, height)[0], unit

    from edgecase._core import BallPacker

    # Only another group with a ball of its own has a side to face (one whose nodes are all in
    # the pieces of others has none)
    other = {k: g for k, g in other.items() if g in of}
    # Those pieces of each group, by the other group
    facing: Dict[int, Dict[int, List[int]]] = {}
    for group in order:
        for k in of[group]:
            if k in other:
                facing.setdefault(group, {}).setdefault(other[k], []).append(k)

    def ball_of(
        group: int, at: Optional[Dict[int, Tuple[float, float, float]]]
    ) -> Tuple[Dict[int, Tuple[float, ...]], float]:
        # The group's pieces in a ball, their positions from its middle, and its radius: the
        # pieces with nodes of another group at the side facing that group's middle in `at`,
        # or without it, in directions spread apart
        packer = BallPacker(gap / 2)
        members = of[group]
        placed = _ball([pieces[k] for k in members if len(components[k]) == 1], packer)
        placed.update(
            _ball(
                [pieces[k] for k in members if len(components[k]) > 1 and k not in other],
                packer,
            )
        )
        sides = facing.get(group, {})
        mid, reach = _middle_and_reach(list(placed.values()))
        for g in sorted(sides, key=lambda g: (-count[g], g)):
            if at is None:
                u = _spread(g)
            else:
                d = [at[g][k] - at[group][k] for k in range(3)]
                norm = math.sqrt(sum(v * v for v in d)) or 1.0
                u = (d[0] / norm, d[1] / norm, d[2] / norm)
            batch = [
                _turned_toward(pieces[k], [i for i in components[k] if groups[i] == g], u)
                for k in sides[g]
            ]
            near = (mid[0] + u[0] * reach, mid[1] + u[1] * reach, mid[2] + u[2] * reach)
            placed.update(_ball(batch, packer, near))
        mid, reach = _middle_and_reach(list(placed.values()))
        rel = {i: (p[0] - mid[0], p[1] - mid[1], p[2] - mid[2]) for i, p in placed.items()}
        return rel, reach + gap / 2

    def middles(
        balls: Dict[int, Tuple[Dict[int, Tuple[float, ...]], float]],
    ) -> Dict[int, Tuple[float, float, float]]:
        # Where the groups' balls go, largest first, each with room around it
        packer = BallPacker(gap / 2)
        return {g: packer.pack([balls[g][1] * (1 + GROUP_ROOM)])[0] for g in order}

    balls = {group: ball_of(group, None) for group in order}
    at = middles(balls)
    if facing:
        for group in facing:
            balls[group] = ball_of(group, at)
        at = middles(balls)
    out: Dict[int, Tuple[float, ...]] = {}
    for group in order:
        c = at[group]
        for i, p in balls[group][0].items():
            out[i] = (p[0] + c[0], p[1] + c[1], p[2] + c[2])
    return out, unit


def _force_directed_layout(
    node_ids: List[str],
    edges: List[Tuple[str, str]],
    width: float,
    height: float,
    seed: Optional[int] = None,
    forces: Optional[Dict[str, Any]] = None,
    groups: Optional[List[int]] = None,
    radii: Optional[List[float]] = None,
    keep: Optional[Dict[str, Any]] = None,
    dim: int = 2,
) -> Dict[str, Tuple[float, ...]]:
    """The force layout that `plot()` draws, fitted to a `width` by `height` frame: the
    multilevel force layout under `forces` (as `_check_forces()` gives them, `PLOT_FORCES` by
    default), of each component alone, turned to be drawn largest in the frame (see
    `_turn_to_fill()`), and with more than one, packed (see `_pack_components()`). With the
    `"pieces"` of `forces` "together", the whole graph is laid out at once and turned, as one
    piece is.

    With `dim=3`, the layout is in 3D, each piece first turned to face the viewer (see
    `_turn_to_face()`) and the pieces packed in a ball, and z is scaled as x and y are, centered
    on 0. With `groups`, the pieces are packed by them as well.

    `groups` has each node's group for the cluster force (0 for none), in the order of
    `node_ids`. With the collision force, `radii` has the nodes' radii in the frame, in that
    order, and the layout runs twice: once for the scale that each piece is drawn at, and then
    with the radii in the units of its layout. The fit afterwards moves them a little, so nodes
    can still touch or overlap slightly; overlap removal settles that.

    `keep`, a dict, is given the `"unit"`, the length in the frame of a unit of the layout (the
    median over the nodes, as the packed pieces' differ a little), for the viewer's simulation
    to take up the layout in its own units."""
    if len(node_ids) == 0:
        return {}
    forces = PLOT_FORCES if forces is None else forces

    id_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    indexed_edges = []
    for s, t in edges:
        if s in id_to_idx and t in id_to_idx:
            indexed_edges.append((id_to_idx[s], id_to_idx[t]))

    n = len(node_ids)
    pad = 60.0
    usable_w = width - 2 * pad
    usable_h = height - 2 * pad
    components = _index_components(n, indexed_edges)

    def place(
        radius: Optional[List[float]],
    ) -> Tuple[Dict[int, Tuple[float, ...]], List[float]]:
        # The positions in the frame, by node index, and the length in them of a unit of each
        # node's piece's layout
        def lay(nodes: List[int], piece: List[Tuple[int, int]]) -> Dict[int, Tuple[float, ...]]:
            raw = _force_layout_raw(
                len(nodes),
                piece,
                seed,
                forces,
                None if groups is None else [groups[i] for i in nodes],
                None if radius is None else [radius[i] for i in nodes],
                dim=dim,
            )
            return _turn_to_face(raw) if dim == 3 else raw

        if len(components) > 1 and forces["pieces"] == "apart":
            # Laid out together, the pieces push each other to the corners of the frame and
            # each is drawn small, so each piece is laid out alone and the pieces are packed,
            # unless asked for together (where enough gravity holds them in one cloud)
            raw, unit = _pack_components(
                components, indexed_edges, usable_w, usable_h, lay, dim, groups
            )
        else:
            raw = _turn_to_fill(lay(list(range(n)), indexed_edges), usable_w, usable_h)
            unit = [1.0] * n
        xs = [pos[0] for pos in raw.values()]
        ys = [pos[1] for pos in raw.values()]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        range_x = max_x - min_x if max_x != min_x else 1.0
        range_y = max_y - min_y if max_y != min_y else 1.0
        scale = min(usable_w / range_x, usable_h / range_y)
        cx, cy = (min_x + max_x) / 2, (min_y + max_y) / 2
        out: Dict[int, Tuple[float, ...]] = {
            i: (width / 2 + (p[0] - cx) * scale, height / 2 + (p[1] - cy) * scale)
            for i, p in raw.items()
        }
        if dim == 3:
            zs = [pos[2] for pos in raw.values()]
            cz = (min(zs) + max(zs)) / 2
            out = {i: out[i] + ((p[2] - cz) * scale,) for i, p in raw.items()}
        return out, [u * scale for u in unit]

    at, unit = place(None)
    if forces["collision"] > 0 and radii is not None and n >= 2:
        at, unit = place([r / u for r, u in zip(radii, unit)])
    if keep is not None:
        keep["unit"] = sorted(unit)[n // 2]
    # Keyed in the order of node_ids, so that later steps that depend on the order, like
    # overlap removal, are reproducible
    return {node_ids[i]: at[i] for i in range(n)}


# The most layouts that a graph keeps for `plot()` (see `_kept_layout()`)
LAYOUTS_KEPT = 4


def _digest(values: Sequence[float], code: str) -> bytes:
    """A short digest of a long list of numbers (an `array` of type `code`), for a key."""
    return hashlib.blake2b(array.array(code, values).tobytes(), digest_size=16).digest()


def _kept_layout(
    graph: Any,
    key: Tuple[Any, ...],
    node_ids: List[str],
    make: Callable[[], Tuple[Dict[str, Tuple[float, ...]], Any]],
) -> Tuple[Dict[str, Tuple[float, ...]], Any]:
    """The positions of `node_ids` that `make()` gives, with something to keep beside them,
    kept on `graph` by `key` for another plot of it: the force layout, which takes most of the
    time of a plot of a large graph, and its overlap removal.

    The key has the scene builder's `layout_key`, which changes with the graph's nodes and edges,
    and the arguments that the positions depend on. Only seeded layouts are kept, since without
    a seed, positions differ between calls. The last `LAYOUTS_KEPT` are kept, each as columns of
    numbers, and the positions come back as `make()` gave them, in the order of `node_ids`."""
    kept = graph.__dict__.setdefault("_layouts_kept", {})
    if key in kept:
        cols, extra = kept.pop(key)
        kept[key] = (cols, extra)  # now the latest
        return dict(zip(node_ids, zip(*cols))), extra
    positions, extra = make()
    at = [positions[nid] for nid in node_ids]
    kept[key] = (tuple(array.array("d", col) for col in zip(*at)), extra)
    while len(kept) > LAYOUTS_KEPT:
        del kept[next(iter(kept))]
    return positions, extra


# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------


def _darken(hex_color: str, factor: float = 0.25) -> str:
    """Darken a hex color by the given factor."""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    r = int(r * (1 - factor))
    g = int(g * (1 - factor))
    b = int(b * (1 - factor))
    return f"#{r:02x}{g:02x}{b:02x}"


def _contrast_color(hex_color: str) -> str:
    """Return white or dark text for readability against hex_color."""
    h = hex_color.lstrip("#")
    try:
        r = int(h[0:2], 16) / 255.0
        g = int(h[2:4], 16) / 255.0
        b = int(h[4:6], 16) / 255.0
    except (ValueError, IndexError):
        return "#374151"

    def adj(c: float) -> float:
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    lum = 0.2126 * adj(r) + 0.7152 * adj(g) + 0.0722 * adj(b)
    return "#ffffff" if lum < 0.45 else "#374151"


# ---------------------------------------------------------------------------
# Color scales and highlighting
# ---------------------------------------------------------------------------

COLOR_SCALES = ("sequential", "diverging", "categorical")

# Each stop of a numeric color scale is (position, light-theme color, dark-theme color). The
# sequential scale is one blue, from light to dark on the light surface and the other way on the
# dark one, so that high values stand out on both; its lightest (or darkest) step still stands
# clear of the surface. The diverging scale runs from blue through a neutral gray to red
SEQUENTIAL_STOPS = ((0.0, "#86b6ef", "#184f95"), (1.0, "#0d366b", "#cde2fb"))
DIVERGING_STOPS = (
    (-1.0, "#1c5cab", "#5598e7"),
    (0.0, "#d3d1cb", "#4a4944"),
    (1.0, "#b42318", "#f0706a"),
)
# Nodes and edges with no value on a numeric scale
MISSING_COLOR = ("#d1d5db", "#4b5563")

# highlight=: what it picks out is in the accent color (or keeps its mapped color), a "soft"
# element in a lighter version of it, and everything else is muted
HIGHLIGHT_LEVELS = ("accent", "soft")
ACCENT_COLOR = ("#c2410c", "#f97316")
MUTED_NODE_COLOR = ("#d4d4d8", "#3f3f46")
MUTED_LABEL_COLOR = ("#a1a1aa", "#71717a")


def _srgb_to_oklab(hex_color: str) -> Tuple[float, float, float]:
    h = hex_color.lstrip("#")
    lin = []
    for i in (0, 2, 4):
        c = int(h[i : i + 2], 16) / 255.0
        lin.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = lin
    l_ = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    m_ = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    s_ = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    )


def _oklab_to_srgb(lab: Tuple[float, float, float]) -> str:
    L, a, b = lab
    l_ = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    rgb = (
        4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
        -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
        -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_,
    )
    out = []
    for c in rgb:
        c = min(max(c, 0.0), 1.0)
        c = c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
        out.append(round(c * 255))
    return "#" + "".join(f"{c:02x}" for c in out)


def _mix(c1: str, c2: str, t: float) -> str:
    """The color `t` of the way from hex `c1` to hex `c2`, mixed in OKLab."""
    a, b = _srgb_to_oklab(c1), _srgb_to_oklab(c2)
    return _oklab_to_srgb(tuple(x + (y - x) * t for x, y in zip(a, b)))


def _scale_color(stops, t: float) -> Tuple[str, str]:
    """The (light, dark) colors at position `t` of a scale's `stops`, in steps of a hundredth of
    the scale, so that a plot needs at most one color variable per step."""
    lo, hi = stops[0][0], stops[-1][0]
    t = round(min(max(t, lo), hi) * 100) / 100
    for (p0, l0, d0), (p1, l1, d1) in zip(stops, stops[1:]):
        if t <= p1:
            f = (t - p0) / (p1 - p0)
            return _mix(l0, l1, f), _mix(d0, d1, f)
    return stops[-1][1], stops[-1][2]


def _resolve_highlight(
    graph, highlight, highlight_edges
) -> Dict[str, Tuple[set, set]]:
    """{level: (node IDs, edge IDs)} picked out by `highlight=` and `highlight_edges=`, for each
    of `HIGHLIGHT_LEVELS`.

    `highlight=` takes nodes: one node (an ID or a label), a list of them, `"selection"` (the
    selected nodes and edges), or the name of a node or edge attribute (the nodes or edges whose
    value marks them: any but None, NaN or False). A list in which each node is joined to the next is a path, and its
    edges are picked out as well; so are those of an attribute whose marked values are distinct
    whole numbers, taken in their order (as `shortest_path_order` holds a path). A list can also
    hold `(u, v)` pairs, for the edges between them. `highlight_edges=` takes edges: an edge ID,
    a list of edge IDs or `(u, v)` pairs (or a dict keyed by edge IDs, as `maximum_flow()`
    returns), or the name of an edge attribute. Either can be a dict mapping `"accent"` and
    `"soft"` to such values. The ends of a picked-out edge are picked out at its level, too, and
    what is picked out at both levels is accent.
    """
    from edgecase._core import edge_ends, marked_edges, marked_nodes

    out = {level: (set(), set()) for level in HIGHLIGHT_LEVELS}

    def node_id(ref, param):
        if isinstance(ref, bool) or not isinstance(ref, (int, str)):
            raise TypeError(f"{param}= takes node IDs or labels, got {ref!r}")
        try:
            return graph._resolve_node_id(ref)
        except Exception:
            raise ValueError(f"{param}={ref!r}: no such node") from None

    def pair_edges(u, v, param):
        a, b = node_id(u, param), node_id(v, param)
        eids = list(graph.find_edge_ids(a, b))
        if not graph.is_directed() and not eids:
            eids = list(graph.find_edge_ids(b, a))
        if not eids:
            raise ValueError(f"{param}: no edge joins {u!r} and {v!r}")
        return eids

    def path_edges(ids):
        found = []
        for a, b in zip(ids, ids[1:]):
            eids = list(graph.find_edge_ids(a, b))
            if not graph.is_directed() and not eids:
                eids = list(graph.find_edge_ids(b, a))
            if not eids:
                return []
            found.extend(eids)
        return found

    def edge_attr_marked(name):
        marked = marked_edges(graph._graph, name)
        return None if marked is None else set(marked)

    def nodes_spec(spec):
        param = "highlight"
        if isinstance(spec, str):
            if spec == "selection":
                return set(graph.get_selected_node_ids()), set(graph.get_selected_edge_ids())
            marked = marked_nodes(graph._graph, spec)
            if marked is not None:
                nodes, path = marked
                return set(nodes), set(path_edges(path)) if path is not None else set()
            edges = edge_attr_marked(spec)
            if edges is not None:
                return set(), edges
            try:
                return {graph._resolve_node_id(spec)}, set()
            except Exception:
                raise ValueError(
                    f"highlight={spec!r} is neither a node nor the name of a node or edge "
                    f"attribute (or 'selection')"
                ) from None
        if isinstance(spec, int) and not isinstance(spec, bool):
            return {node_id(spec, param)}, set()
        if isinstance(spec, dict):
            spec = list(spec)
        try:
            items = list(spec)
        except TypeError:
            raise TypeError(f"highlight= takes nodes, edges or an attribute name, got {spec!r}")
        nodes, edges, ordered = set(), set(), []
        for item in items:
            if isinstance(item, tuple) and len(item) == 2:
                edges.update(pair_edges(item[0], item[1], param))
            else:
                ordered.append(node_id(item, param))
        nodes.update(ordered)
        if not isinstance(spec, (set, frozenset)) and len(ordered) == len(items):
            edges.update(path_edges(ordered))
        return nodes, edges

    def edges_spec(spec):
        param = "highlight_edges"
        if isinstance(spec, str):
            if spec == "selection":
                return set(), set(graph.get_selected_edge_ids())
            edges = edge_attr_marked(spec)
            if edges is None:
                raise ValueError(f"highlight_edges={spec!r}: no edge has an attribute {spec!r}")
            return set(), edges
        if isinstance(spec, int) and not isinstance(spec, bool):
            spec = [spec]
        if isinstance(spec, dict):
            spec = list(spec)
        try:
            items = list(spec)
        except TypeError:
            raise TypeError(f"highlight_edges= takes edges or an attribute name, got {spec!r}")
        edges = set()
        for item in items:
            if isinstance(item, tuple) and len(item) == 2:
                edges.update(pair_edges(item[0], item[1], param))
            elif isinstance(item, int) and not isinstance(item, bool):
                if not graph.has_edge_id(item):
                    raise ValueError(f"highlight_edges: no edge has the ID {item!r}")
                edges.add(item)
            else:
                raise TypeError(
                    f"highlight_edges= takes edge IDs or (u, v) pairs, got {item!r}"
                )
        return set(), edges

    for value, resolve in ((highlight, nodes_spec), (highlight_edges, edges_spec)):
        if value is None:
            continue
        if isinstance(value, dict) and value and set(value) <= set(HIGHLIGHT_LEVELS):
            levels = list(value.items())
        else:
            levels = [("accent", value)]
        for level, spec in levels:
            if spec is None:
                continue
            nodes, edges = resolve(spec)
            out[level][0].update(nodes)
            out[level][1].update(edges)

    for level in HIGHLIGHT_LEVELS:
        out[level][0].update(edge_ends(graph._graph, list(out[level][1])))
    out["soft"][0].difference_update(out["accent"][0])
    out["soft"][1].difference_update(out["accent"][1])
    return out


# ---------------------------------------------------------------------------
# Multi-edge fan-out
# ---------------------------------------------------------------------------


def _compute_edge_fans(
    edges: List[Tuple[str, str]],
) -> Tuple[List[float], List[float]]:
    """Compute bow values and loop sizes for fanning out parallel edges.

    For each edge, returns:

    - bow: curve amount (0.0 = straight). For edges between the same unordered pair of nodes, bows
    are assigned so the curves visually fan out.
    - loop_size: scaling multiplier for self-loop arcs (1.0 = default).

    The key insight: for edge A→B, the perpendicular is in one direction; for B→A it's reversed. So
    to place them on OPPOSITE visual sides, both need the SAME bow value (the perpendicular reversal
    provides the mirror). To place them on the same visual side, they need opposite bow values.

    We assign visual offsets along a canonical perpendicular, then convert:
    canonical direction = src < tgt. For canonical-direction edges, bow = v. For reverse-direction
    edges, bow = -v.
    """
    from collections import defaultdict

    pair_indices: Dict[Tuple[str, str], List[Tuple[int, str, str]]] = defaultdict(list)
    for i, (src, tgt) in enumerate(edges):
        if src == tgt:
            pair_indices[("__loop__", src)].append((i, src, tgt))
        else:
            key = (min(src, tgt), max(src, tgt))
            pair_indices[key].append((i, src, tgt))

    bows = [0.0] * len(edges)
    loop_sizes = [1.0] * len(edges)

    for key, group in pair_indices.items():
        if key[0] == "__loop__":
            for k, (idx, _s, _t) in enumerate(group):
                loop_sizes[idx] = 1.0 + k * 0.6
            continue

        n = len(group)
        if n == 1:
            continue

        step = 0.2
        total = step * (n - 1)
        if total > 1.0:
            step = 1.0 / (n - 1)

        canonical_a, canonical_b = key
        for k, (idx, src, tgt) in enumerate(group):
            visual_offset = (k - (n - 1) / 2) * step
            is_canonical = src <= tgt
            bows[idx] = visual_offset if is_canonical else -visual_offset

    return bows, loop_sizes


# ---------------------------------------------------------------------------
# Legend
# ---------------------------------------------------------------------------

_LEGEND_FONT = 11.0
_LEGEND_ROW = 17.0
_LEGEND_PAD = 12.0
_LEGEND_RAMP = 90.0
_LEGEND_MAX_CHARS = 22
# The longest line of a note, such as what a reduction drew of the graph
_LEGEND_NOTE_CHARS = 30


def _fmt_num(v: float) -> str:
    r = _round_sig(float(v), 3)
    return str(int(r)) if float(r).is_integer() and abs(r) < 1e15 else f"{r:g}"


def _fmt_time(v: Any) -> str:
    """A datetime, date or timedelta at an end of a legend's scale of times: a datetime at
    midnight as its date, else to the minute (or the second, should it have them)."""
    if isinstance(v, datetime.datetime):
        if (v.hour, v.minute, v.second, v.microsecond) == (0, 0, 0, 0):
            return v.date().isoformat()
        return v.strftime("%Y-%m-%d %H:%M:%S" if v.second or v.microsecond else "%Y-%m-%d %H:%M")
    if isinstance(v, datetime.date):
        return v.isoformat()
    return str(v)


def _ramp_ends(block: Dict[str, Any]) -> Tuple[str, str, Optional[str]]:
    """The texts at the low and high ends of a ramp `block` and at its midpoint (if any): its
    `labels` (the times at its ends) where it has them, else the numbers its `ends` stand for."""
    lo, hi, mid = block["ends"]
    if block.get("labels"):
        first, last = block["labels"]
        return _fmt_time(first), _fmt_time(last), None
    return _fmt_num(lo), _fmt_num(hi), None if mid is None else _fmt_num(mid)


def _legend_text(text: str, most: int = _LEGEND_MAX_CHARS) -> str:
    return text if len(text) <= most else text[: most - 1] + "…"


def _text_width(text: str, size: float = _LEGEND_FONT) -> float:
    return len(text) * size * 0.58


def _legend_layout(blocks: List[Dict[str, Any]]) -> Tuple[List[Tuple[Any, ...]], float, float]:
    """The legend for `blocks` (as `build_scene()` gathers them) as marks placed from (0, 0) in
    pixels, for `_svg_legend()` to draw, and its width and height.

    A `"swatches"` block lists `(shape, (light, dark), text)` items, the shape being `"node"` (a
    dot) or `"edge"` (a line), or `"more"` (with None for the colors) for the line of how many
    groups it doesn't list, whose places among the swatches (from and to) are its `"rest"`. A
    `"ramp"` block draws its `scale` as a bar, labelled with the values its `ends` stand for (and
    the midpoint of a diverging scale) or with its `labels`, the times at its ends, and a gray dot
    for nodes without a value when it is `missing` one. A `"note"` block, such as
    `plot(reduce=)`'s of what it drew of the graph, has `lines` of text.

    The marks are `("text", x, y, text, weight)`, `("node", y, (light, dark))` (a dot with a
    border), `("dot", y, (light, dark))` (one without), `("edge", y, (light, dark))`, `("rest",
    y, (start, end))` (no mark, but the places of the groups that its text counts) and `("ramp",
    top, scale)`.
    """
    marks: List[Tuple[Any, ...]] = []
    y = _LEGEND_PAD
    widest = 0.0
    text_x = 22.0

    for block in blocks:
        title = _legend_text(str(block["title"]))
        marks.append(("text", 0, y, title, "600"))
        widest = max(widest, _text_width(title) * 1.05)
        y += _LEGEND_ROW
        if block["kind"] == "swatches":
            for shape, pair, label in block["items"]:
                more = shape == "more"
                marks.append(("rest", y, tuple(block["rest"])) if more else (shape, y, pair))
                label = _legend_text(label)
                marks.append(("text", text_x, y, label, ""))
                widest = max(widest, text_x + _text_width(label))
                y += _LEGEND_ROW
        elif block["kind"] == "note":
            for line in block["lines"]:
                line = _legend_text(line, _LEGEND_NOTE_CHARS)
                marks.append(("text", 0, y, line, ""))
                widest = max(widest, _text_width(line))
                y += _LEGEND_ROW
        else:
            lo, hi, mid = _ramp_ends(block)
            top = y - _LEGEND_FONT / 2
            marks.append(("ramp", top, block["scale"]))
            ticks = [(top, hi), (top + _LEGEND_RAMP, lo)]
            if mid is not None:
                ticks.insert(1, (top + _LEGEND_RAMP / 2, mid))
            for ty, label in ticks:
                marks.append(("text", text_x, ty, label, ""))
                widest = max(widest, text_x + _text_width(label))
            y = top + _LEGEND_RAMP + _LEGEND_ROW
            if block.get("missing"):
                marks.append(("dot", y, MISSING_COLOR))
                marks.append(("text", text_x, y, "no value", ""))
                widest = max(widest, text_x + _text_width("no value"))
                y += _LEGEND_ROW
        y += _LEGEND_ROW / 2
    return marks, widest + 2 * _LEGEND_PAD, y


def _legend_row(
    blocks: List[Dict[str, Any]], width: float
) -> Tuple[List[Tuple[Any, ...]], float, float]:
    """The legend for `blocks`, as `_legend_layout()` has it, but laid across, as the viewer
    draws it along the bottom: each block's title and then its items, one after another, in rows
    that wrap before `width` pixels (the legend's padding included). A ramp's bar runs from its
    low value at the left to its high value at the right, split by the midpoint of a diverging
    scale.

    The marks are `_legend_layout()`'s, with each swatch's x after its y, as `("node", y,
    (light, dark), x)`, and with `("bar", x0, x1, y, scale, start, end)` for the ramp's bar from
    `x0` to `x1`, a part of the whole ramp from `start` to `end`.
    """
    # Each block's title's width and its pieces, which a row doesn't split: its title with its
    # first item, and then the others, as (width, marks placed from x 0 and y 0)
    pieces: List[Tuple[float, List[Tuple[float, List[Tuple[Any, ...]]]]]] = []
    text_x = 22.0
    for block in blocks:
        title = _legend_text(str(block["title"]))
        lead = _text_width(title) * 1.05 + 8
        items: List[Tuple[float, List[Tuple[Any, ...]]]] = []
        if block["kind"] == "swatches":
            for shape, pair, label in block["items"]:
                label = _legend_text(label)
                if shape == "more":
                    # With no swatch to make room for
                    marks = [
                        ("rest", 0.0, tuple(block["rest"]), 0.0),
                        ("text", 0.0, 0.0, label, ""),
                    ]
                    items.append((_text_width(label), marks))
                    continue
                marks = [(shape, 0.0, pair, 0.0), ("text", text_x, 0.0, label, "")]
                items.append((text_x + _text_width(label), marks))
        elif block["kind"] == "note":
            for line in block["lines"]:
                line = _legend_text(line, _LEGEND_NOTE_CHARS)
                items.append((_text_width(line), [("text", 0.0, 0.0, line, "")]))
        else:
            lo, hi, mid = _ramp_ends(block)
            marks, x = [("text", 0.0, 0.0, lo, "")], _text_width(lo) + 6
            start = x
            halves = [_LEGEND_RAMP] if mid is None else [_LEGEND_RAMP / 2, _LEGEND_RAMP / 2]
            end = start + _LEGEND_RAMP + (0 if mid is None else _text_width(mid) + 8)
            for k, half in enumerate(halves):
                marks.append(("bar", x, x + half, 0.0, block["scale"], start, end))
                x += half
                if k == 0 and mid is not None:
                    marks.append(("text", x + 4, 0.0, mid, ""))
                    x += _text_width(mid) + 8
            marks.append(("text", x + 6, 0.0, hi, ""))
            items.append((x + 6 + _text_width(hi), marks))
            if block.get("missing"):
                marks = [("dot", 0.0, MISSING_COLOR, 0.0), ("text", text_x, 0.0, "no value", "")]
                items.append((text_x + _text_width("no value"), marks))
        first_w, first = items[0]
        head = [("text", 0.0, 0.0, title, "600")] + [_moved(m, lead, 0.0) for m in first]
        pieces.append((lead, [(lead + first_w, head)] + items[1:]))

    marks_out: List[Tuple[Any, ...]] = []
    room = width - 2 * _LEGEND_PAD
    x, y, widest, start = 0.0, _LEGEND_PAD, 0.0, 0.0
    for lead, block_pieces in pieces:
        for k, (w, marks) in enumerate(block_pieces):
            gap = 0.0 if x == 0 else (20.0 if k == 0 else 12.0)
            if x > 0 and x + gap + w > room:
                # A block's items go on under its first one where they fit
                indent = start + lead if k > 0 and start + lead + w <= room else 0.0
                x, y, gap = indent, y + _LEGEND_ROW, 0.0
            if k == 0:
                start = x + gap
            marks_out.extend(_moved(m, x + gap, y) for m in marks)
            x += gap + w
            widest = max(widest, x)
    return marks_out, widest + 2 * _LEGEND_PAD, y + _LEGEND_PAD


def _moved(mark: Tuple[Any, ...], dx: float, dy: float) -> Tuple[Any, ...]:
    """A mark of `_legend_row()`'s moved by `dx` and `dy`."""
    kind = mark[0]
    if kind == "text":
        return ("text", mark[1] + dx, mark[2] + dy, *mark[3:])
    if kind == "bar":
        _, x0, x1, y, scale, start, end = mark
        return ("bar", x0 + dx, x1 + dx, y + dy, scale, start + dx, end + dx)
    return (kind, mark[1] + dy, mark[2], mark[3] + dx)


def _ramp_gradient(scale: str, colors: "_Colors", across: str = "") -> Tuple[str, str]:
    """The gradient of a ramp of `scale`, in the colors of `colors`'s theme: its id and its
    `<defs>`. It runs up its box from the low end, or with `across` (its attributes x1, y1, x2
    and y2, in the user's space), along that. It is named after its colors, and its place, so
    that equal ramps on one page can share the name."""
    stops = DIVERGING_STOPS if scale == "diverging" else SEQUENTIAL_STOPS
    first = stops[0][0]
    stop_marks = []
    for k in range(11):
        light, dark = _scale_color(stops, first + (stops[-1][0] - first) * k / 10)
        stop_marks.append(f'<stop offset="{k / 10:g}" stop-color="{colors.pick(light, dark)}"/>')
    body = "".join(stop_marks)
    grad = "ec-ramp-" + hashlib.sha1((across + body).encode()).hexdigest()[:8]
    where = f'gradientUnits="userSpaceOnUse" {across}' if across else 'x1="0" y1="1" x2="0" y2="0"'
    return grad, f'<defs><linearGradient id="{grad}" {where}>{body}</linearGradient></defs>'


def _svg_legend(
    marks: List[Tuple[Any, ...]],
    colors: "_Colors",
    th: Theme,
    keys: bool = False,
    off: Sequence[int] = (),
) -> str:
    """The legend's `marks` (from `_legend_layout()`) in SVG.

    With `keys`, as the viewer has it, each swatch and its text are a checkbox that shows or
    hides what the swatch stands for: its `data-key` is its place among the swatches and its
    `data-block` the place of its block, as the payload's "node_key" and "edge_key" count them.
    The line of how many more groups a block has than it lists is one too, for those groups,
    with their places from and to as its `data-rest`. The swatches of `off`, by those places, are
    faint, as the viewer's are when turned off (the line where all of its places are).
    """
    parts = []
    font = f'font-family="{FONT_FAMILY}" font-size="{_LEGEND_FONT:g}"'
    key = block = -1
    off = set(off)
    # The gradients drawn so far, which a diverging ramp's two halves share
    defined: List[str] = []
    # Whether a swatch's group is open, to close after its text
    held = False
    for i, (kind, *mark) in enumerate(marks):
        if kind == "text" and mark[3] == "600":
            block += 1
        if kind in ("node", "edge"):
            key += 1
        if kind in ("node", "edge", "rest"):
            places = range(*mark[1]) if kind == "rest" else [key]
            if keys:
                label = marks[i + 1][3]
                x = mark[2] if len(mark) > 2 else 0.0
                width = marks[i + 1][1] - x + _text_width(label) + 4
                at = f'data-key="{key}"'
                if kind == "rest":
                    at = 'data-rest="{} {}"'.format(*mark[1])
                parts.append(
                    f'<g class="ec-key" {at} data-block="{block}" role="checkbox" '
                    f'aria-checked="true" tabindex="0" aria-label="{html_mod.escape(label)}">'
                    f'<rect x="{x - 4:g}" y="{mark[0] - _LEGEND_ROW / 2:.1f}" width="{width:.1f}" '
                    f'height="{_LEGEND_ROW:g}" fill="transparent"/>'
                )
                held = True
            elif off and all(k in off for k in places):
                parts.append('<g opacity="0.35">')
                held = True
        if kind == "rest":
            continue
        if kind == "text":
            x, ty, s, weight = mark
            w = f' font-weight="{weight}"' if weight else ""
            parts.append(
                f'<text x="{x:.1f}" y="{ty:.1f}" {font}{w} fill="{th.label_color}" '
                f'dominant-baseline="middle">{html_mod.escape(s)}</text>'
            )
            if held:
                parts.append("</g>")
                held = False
        elif kind in ("node", "dot", "edge"):
            y, pair, *at = mark
            x = at[0] if at else 0.0
            if kind == "edge":
                parts.append(
                    f'<line x1="{x:g}" y1="{y:.1f}" x2="{x + 14:g}" y2="{y:.1f}" '
                    f'stroke="{colors.pick(*pair)}" stroke-width="3" stroke-linecap="round"/>'
                )
                continue
            ring = ""
            if kind == "node":
                border = colors.pick(_darken(pair[0], 0.3), _darken(pair[1], 0.3))
                ring = f' stroke="{border}" stroke-width="1" stroke-opacity="0.4"'
            parts.append(
                f'<circle cx="{x + 7:g}" cy="{y:.1f}" r="5" fill="{colors.pick(*pair)}"{ring}/>'
            )
        elif kind == "bar":
            x0, x1, y, scale, start, end = mark
            across = f'x1="{start:g}" y1="0" x2="{end:g}" y2="0"'
            grad, defs = _ramp_gradient(scale, colors, across)
            defs = "" if grad in defined else defs
            defined.append(grad)
            parts.append(
                f'{defs}<rect x="{x0:g}" y="{y - 5:.1f}" width="{x1 - x0:g}" height="10" '
                f'rx="2" fill="url(#{grad})"/>'
            )
        else:
            top, scale = mark
            grad, defs = _ramp_gradient(scale, colors)
            parts.append(
                f'{defs}<rect x="2" y="{top:.1f}" width="10" height="{_LEGEND_RAMP:g}" rx="2" '
                f'fill="url(#{grad})"/>'
            )
    return "".join(parts)


# ---------------------------------------------------------------------------
# Compute viewBox to fit all nodes
# ---------------------------------------------------------------------------


def _compute_viewbox(
    positions: Dict[str, Tuple[float, float]],
    radii: Dict[str, float],
    labels: Optional[Dict[str, str]] = None,
    label_space: float = 20.0,
    padding: float = 30.0,
    frame: Optional[Tuple[float, float]] = None,
) -> Tuple[float, float, float, float]:
    """Return (min_x, min_y, width, height) enclosing all nodes and labels.

    With `frame=(width, height)`, the box is widened on its shorter side, around the drawing's
    center, to the frame's aspect ratio. The drawing then fills the frame instead of sitting in
    it with empty bands on two sides, and a background drawn over the box covers the whole frame.
    """
    if not positions:
        return (0, 0, 100, 100)
    from edgecase._core import fit_viewbox

    nids = list(positions)
    return fit_viewbox(
        [positions[nid][0] for nid in nids],
        [positions[nid][1] for nid in nids],
        [radii.get(nid, 16) for nid in nids],
        # Labels about 7 pixels a character
        [len(str(labels[nid])) if nid in labels else 0 for nid in nids] if labels else None,
        label_space=label_space,
        padding=padding,
        frame=frame,
    )


# ---------------------------------------------------------------------------
# Main render function
# ---------------------------------------------------------------------------


def _round_sig(v: float, digits: int = 4) -> float:
    """`v` to `digits` significant digits, but keeping all of its whole-number digits."""
    if v == 0 or not math.isfinite(v):
        return v
    return round(v, max(0, digits - 1 - math.floor(math.log10(abs(v)))))


# Above this many nodes or edges, `plot()` writes lean SVG: no hit areas around the edges, the
# edges' tooltips in one table (see `edgecase._core.tooltip_table()`), and elements gathered into groups that
# carry their style
LEAN_MIN = 2000
# With `edge_routing="auto"`, edges are routed while all the routes have no more waypoints than
# this, about 2 MB of paths. A crowded drawing bends each edge around many nodes, which reads
# poorly as well as being large, so it gets straight edges
ROUTE_WAYPOINTS_MAX = 50_000
# The budget for a plot's HTML in a notebook. Past it, `plot()` says so
NOTEBOOK_BYTES_MAX = 10_000_000
# The most that `plot()` writes. A graph whose lean SVG would surely be larger is refused before
# any work is done, from the fewest bytes a node and an edge take in it
PLOT_BYTES_MAX = 200_000_000
_LEAN_NODE_BYTES = 60
_LEAN_EDGE_BYTES = 40
# The most elements that `backend="auto"` draws as SVG, a page's worth: past it, the page that
# holds the plot is slow to draw and to hover over. Each node and each edge takes one at least
SVG_ELEMENTS_MAX = 20_000
# Past this many nodes, every backend draws the groups of them that are small on screen as one
# stand-in each (see `src/scene/groups.rs`), where at home that draws at most half of the nodes
# and of the edges (see `src/scene/stands.rs`), unless `stand_ins=` says otherwise
STAND_MIN = 20_000
_TAG_RE = re.compile(r"<[A-Za-z]")
# What `plot()` draws the edges and nodes as: SVG elements, images (see `_raster_layers()`), or
# by default SVG while its HTML fits `NOTEBOOK_BYTES_MAX` and its elements `SVG_ELEMENTS_MAX`,
# and images past that. Or the viewer draws them, to pan and zoom (see `emit_viewer()`)
BACKENDS = ("auto", "svg", "png", "viewer")
# How `plot(edge_tone=)` shows the edges' density: "over" stacks them as the SVG does, and "log"
# by its logarithm, which needs them drawn as images or by the viewer. "auto" is "log" where they
# are images, and in the viewer where `backend="auto"` would draw them as images
EDGE_TONES = ("auto", "over", "log")
# The images' pixels to a pixel of the plot, so that they stay sharp on high-density screens
RASTER_SCALE = 2.0
# The color of the graph that `plot(reduce=)` draws behind a summary with "backdrop", in each
# theme: faint, for the summary over it to stand out
BACKDROP_COLORS = ("#cbd5e1", "#334155")
# The least radius of the automatic node size, as SVG and as an image or in the viewer, whose
# nodes can be smaller since they don't each take an element
_NODE_SIZE_MIN = {"svg": 3.5, "png": 1.0, "viewer": 1.0}
# The CSS lengths that the viewer's width can be, such as "100%" or "40em"
_CSS_LENGTH_RE = re.compile(r"(\d+(\.\d+)?|\.\d+)(px|%|em|rem|vw|vh|ch)")
# The shape of the default canvas, which the viewer's layout keeps for a CSS width
_DEFAULT_ASPECT = 700 / 500


def _least_svg_bytes(n: int, n_edges: int) -> int:
    """The fewest bytes that the SVG of `n` nodes and `n_edges` edges takes."""
    return n * _LEAN_NODE_BYTES + n_edges * _LEAN_EDGE_BYTES


def _check_svg_size(n: int, n_edges: int, plotted: bool = False) -> None:
    """Raise `ValueError` if the SVG of `n` nodes and `n_edges` edges would pass
    `PLOT_BYTES_MAX`: for `plot()`, or for the SVG of a plot that drew them as images."""
    least = _least_svg_bytes(n, n_edges)
    if least <= PLOT_BYTES_MAX:
        return
    size = f"at least {least / 1e6:,.0f} MB for {n:,} nodes and {n_edges:,} edges"
    limit = f"{PLOT_BYTES_MAX / 1e6:.0f} MB"
    if plotted:
        raise ValueError(
            f"The plot's SVG would take {size}, past plot()'s limit of {limit}. Save it as .png "
            "or .html instead"
        )
    raise ValueError(
        f"plot() would write {size}, past its limit of {limit}. Plot it with backend='png' "
        "instead, or less of it with reduce=, such as reduce='communities' or reduce='sample'"
    )


# The theme's colors, as (light, dark) pairs for a scene's color table
_BG_COLORS = (LIGHT.bg, DARK.bg)
_EDGE_COLORS = (LIGHT.edge_color, DARK.edge_color)
_LABEL_COLORS = (LIGHT.label_color, DARK.label_color)

# The colors that `SceneBuilder` encodes with, as (light, dark) pairs
_SCENE_COLORS = {
    "node": (DEFAULT_NODE_COLOR, DEFAULT_NODE_COLOR),
    "edge": _EDGE_COLORS,
    "label": _LABEL_COLORS,
    "surface": _BG_COLORS,
    "missing": MISSING_COLOR,
    "accent": ACCENT_COLOR,
    "muted_node": MUTED_NODE_COLOR,
    "muted_label": MUTED_LABEL_COLOR,
    # Edges between groups of edge_color_by=, without cross_community_color=
    "cross": ("#52525b", "#a1a1aa"),
    "sequential": SEQUENTIAL_STOPS,
    "diverging": DIVERGING_STOPS,
}


def render_plot(
    graph,
    theme: Optional[str] = None,
    output: Optional[str] = None,
    backend: str = "auto",
    call: Optional[Dict[str, Any]] = None,
    explore: Union[bool, str] = False,
    **options,
) -> "StepPlayer":
    """Render a graph as a static SVG wrapped in a StepPlayer: the scene that `build_scene()`
    makes of it with `options`, drawn in `theme`, its edges and nodes as SVG elements or, with
    `backend="png"`, as images. With `backend="auto"`, they are images where their SVG would
    pass `NOTEBOOK_BYTES_MAX` or `SVG_ELEMENTS_MAX`, or for `edge_tone="log"`, and the player's
    SVG is then drawn when it is first wanted. `edge_tone` is how the edges' density shows (see
    `EDGE_TONES`), and `shade` shades the nodes as spheres (by default, in 3D only). With `backend="viewer"`, the HTML is
    the viewer's (see `emit_viewer()`), and the SVG is drawn when it is first wanted too; `call`
    is the `plot()` call, for the viewer's "Copy as code" (see `plot_call()`). With `explore`,
    the figure has an Explore button, which opens the viewer of it from a file of its own (see
    `_explore_file()`). `backdrop`, for a summary that `plot(reduce=)` draws, is the graph it
    sums up, with what places it, to draw behind it (see `_core.draw_backdrop()`), but not in
    the viewer: the graph, the anchors and the blocks. `opened`, for a summary of communities
    that opens, is the graph and what `reduced()` notes of its levels, which are drawn, in 2D or
    3D, by the viewer as it opens them (see `level_host()`), and in SVG and images as they are
    open at the view (see `build_scene()`)."""
    _check_style(options.get("layout", "force"), theme, stored_ok=True)
    if backend not in BACKENDS:
        raise ValueError(
            f"Unknown backend {backend!r}; use one of {', '.join(map(repr, BACKENDS))}"
        )
    explore = _check_explore(explore, backend)
    # A CSS width has the viewer fill its container, or a part of it. The layout is then drawn
    # in the default canvas's shape at the plot's height, and the viewer fits it to its box
    css_width = options.get("width")
    if isinstance(css_width, str):
        if backend != "viewer":
            raise ValueError(
                f"width={css_width!r} needs backend='viewer'; the other backends take a width "
                "in pixels"
            )
        if not _CSS_LENGTH_RE.fullmatch(css_width):
            raise ValueError(
                f"width={css_width!r} isn't a CSS length; use a number of pixels, or a length "
                "such as '100%' or '40em'"
            )
        options["width"] = round(options.get("height", 500) * _DEFAULT_ASPECT)
    else:
        css_width = None
    edge_tone = options.pop("edge_tone", "auto")
    shade = options.pop("shade", None)
    shade = None if shade is None else bool(shade)
    backdrop = options.pop("backdrop", None)
    opened = options.pop("opened", None)
    spin = options.pop("spin", None)
    if spin is not None:
        spin = _state_number(spin, "spin")
        if backend != "viewer":
            raise ValueError(
                "spin= turns the camera of a 3D plot in the viewer; use backend='viewer', or "
                "leave spin= out for a figure"
            )
    if edge_tone not in EDGE_TONES:
        raise ValueError(
            f"Unknown edge_tone {edge_tone!r}; use one of {', '.join(map(repr, EDGE_TONES))}"
        )
    if edge_tone == "log" and backend == "svg":
        raise ValueError(
            "edge_tone='log' needs the edges drawn as an image or by the viewer, not as SVG; "
            "use backend='png', 'auto' or 'viewer', or edge_tone='over'"
        )
    colors = _Colors(theme)
    # The SVG and HTML for backend="auto", if they fit
    fitting: List[Tuple[str, str]] = []

    def fits(scene: Scene) -> bool:
        shaded = scene.dim == 3 if shade is None else shade
        svg_str, html_str = emit_svg(scene, colors, shade=shaded)
        if not _fits(svg_str, html_str):
            return False
        fitting.append((svg_str, html_str))
        return True

    # The log of the density needs the edges as images. An Explore button's viewer keeps the
    # figure's layout, and the viewer's simulation the force layout's unit
    built = "png" if backend == "auto" and edge_tone == "log" else backend
    kept: Dict[str, Any] = {}
    # The tree of blocks that the levels are made from, whose members `color_by=` and the
    # filters reach as well: the viewer's, or those that the SVG and images open
    tree = None
    if opened is not None:
        from edgecase.reduction import level_tree

        tree = level_tree(*opened)
    members = None if tree is None else (opened[0], tree)
    levels = None if tree is None else opened[1]
    scene = build_scene(
        graph, backend=built, fits=fits, keep=kept, members=members, levels=levels, **options
    )
    if scene.dim == 3 and backdrop is not None:
        raise ValueError(
            "reduce: 'backdrop' draws the graph behind the summary in 2D; use dim=2, or leave "
            "'backdrop' out for dim=3"
        )
    if spin is not None and scene.dim != 3:
        raise ValueError("spin= turns the camera of a 3D plot; use dim=3, or leave spin= out")
    if shade is None:
        shade = scene.dim == 3
    # The graph behind the summary, drawn once the scene is chosen
    drawn = None

    def vector() -> str:
        # The SVG that the images or the viewer stand in for
        _check_svg_size(scene.node_count, scene.edge_count, plotted=True)
        svg_str = emit_svg(scene, colors, shade=shade, backdrop=drawn)[0]
        if len(svg_str) > NOTEBOOK_BYTES_MAX:
            why = (
                "which is why the plot draws its edges and nodes as images"
                if backend == "auto"
                else "which the viewer shows more readily"
            )
            warnings.warn(
                f"The SVG is {len(svg_str) / 1e6:,.0f} MB, {why}. A .png or .html file of it "
                "is smaller",
                stacklevel=_user_stacklevel(),
            )
        return svg_str

    if backend == "viewer" and scene.node_count:
        # "auto" is the tone of the plot that backend="auto" would draw
        auto_tone = "log" if _draws_images(scene, colors) else "over"
        tone = auto_tone if edge_tone == "auto" else edge_tone
        # The levels that the summary's blocks open into: in the page while they fit, as a
        # notebook's output should, else built as they open (see `Levels`)
        host = None
        if tree is not None:
            from edgecase.reduction import level_host

            host = level_host(scene, *opened, tree, options.get("seed"), options.get("forces"))
        html_str, home, state = _viewer_html(
            scene,
            colors,
            options,
            css_width,
            call,
            edge_tone,
            auto_tone,
            shade,
            unit=kept["unit"],
            levels=host is not None,
            spin=spin,
        )
        # With the runtime, as a notebook has it
        total = len(html_str) + len(_runtime_js())
        levels = None
        if host is not None:
            from edgecase.reduction import Levels

            levels = Levels(host, NOTEBOOK_BYTES_MAX - total)
        if total > NOTEBOOK_BYTES_MAX:
            warnings.warn(
                f"The plot is {total / 1e6:,.0f} MB, past the "
                f"{NOTEBOOK_BYTES_MAX / 1e6:.0f} MB a notebook output should stay within. "
                "backend='png' makes it smaller, as does plotting less of the graph with "
                "reduce=, such as reduce='communities' or reduce='sample'",
                stacklevel=_user_stacklevel(),
            )
        # The SVG is drawn when it's first wanted. The image's edges are in the viewer's tone
        size = f'width="{scene.width}" height="{scene.height}"'
        empty = f'<svg xmlns="http://www.w3.org/2000/svg" {size}/>'
        return colors.finish(
            empty,
            html_str,
            output,
            png=lambda: plot_png(scene, theme, tone, shade),
            svg=vector,
            viewer=True,
            graph=graph,
            home=home,
            state=state,
            levels=levels,
        )
    picked = built
    if built == "auto":
        picked = "svg" if fitting else "png"
    # The edges as the SVG draws them, or as its images do
    tone = ("over" if picked == "svg" else "log") if edge_tone == "auto" else edge_tone
    if backdrop is not None and scene.node_count:
        from edgecase._core import draw_backdrop

        full, anchors, blocks = backdrop
        drawn = draw_backdrop(full._graph, scene, anchors, blocks, RASTER_SCALE)
    # The SVG that backend="auto" chose by, which leaves out the backdrop
    svg_str, html_str = (
        fitting[0]
        if fitting and drawn is None
        else emit_svg(scene, colors, raster=picked == "png", tone=tone, shade=shade, backdrop=drawn)
    )
    if len(html_str) > NOTEBOOK_BYTES_MAX:
        smaller = (
            "backend='png' makes it smaller, as does plotting less of the graph with reduce="
            if backend == "svg"
            else "Plotting less of the graph with reduce= makes it smaller"
        )
        warnings.warn(
            f"The plot is {len(html_str) / 1e6:,.0f} MB, past the "
            f"{NOTEBOOK_BYTES_MAX / 1e6:.0f} MB a notebook output should stay within. "
            f"{smaller}, such as reduce='communities' or reduce='sample'",
            stacklevel=_user_stacklevel(),
        )
    file = None
    if explore and scene.node_count:
        # The viewer of the figure, at the figure's positions and frame and in its tone
        file = _explore_file(
            graph, scene, kept, explore, theme, options, call, edge_tone, tone, shade
        )
        html_str = _with_explore(html_str, file[1], colors.theme)
    return colors.finish(
        svg_str,
        html_str,
        output,
        png=lambda: plot_png(scene, theme, tone, shade, drawn),
        svg=vector if backend == "auto" and picked == "png" and scene.node_count else None,
        explore=file,
    )


def _viewer_html(
    scene: Scene,
    colors: "_Colors",
    options: Dict[str, Any],
    css_width: Optional[str],
    call: Optional[Dict[str, Any]],
    edge_tone: str,
    auto_tone: str,
    shade: bool,
    stable: bool = False,
    unit: Optional[float] = None,
    player: Optional[str] = None,
    levels: bool = False,
    spin: Optional[float] = None,
) -> Tuple[str, Dict[str, float], Dict[str, Any]]:
    """The viewer's HTML for `scene`, built from the `plot()` arguments `options` (see
    `emit_viewer()`), with `auto_tone` the tone that `edge_tone="auto"` is; the view that fits
    the graph; and the state that it starts with, as `StepPlayer` keeps it, the view (with the
    positions that `plot()` was given, and their frame) and the filters. `stable` gives it an
    ID that is the same on each run, and `unit` is the force layout's (see
    `_force_directed_layout()`), for the simulation, `player` a player's frames, `levels`
    whether a summary opens into levels (see `emit_viewer()`), and `spin` the degrees a second
    that a 3D camera turns by while the plot is left alone (see `plot(spin=)`)."""
    # Overlap removal lays the nodes out for their size, but not those the view places
    view = options.get("view")
    placed = view is not None and view.get("positions") is not None
    moves = (
        options.get("node_overlap") != "allow"
        and options.get("layout") != "circular"
        and not placed
    )
    look = {"tone": {"value": edge_tone, "auto": auto_tone}, "shade": shade}
    if spin:
        look["spin"] = spin
    # The view that fits the graph, and the view and the filters that the viewer starts with,
    # with the positions given and their frame, which the viewer's HTML has as its nodes'. In
    # 3D, the camera targets the middle of the layout's box from the home turn
    vb = scene.viewbox
    home = {"x": vb[0] + vb[2] / 2, "y": vb[1] + vb[3] / 2, "zoom": 1.0}
    keys = ("x", "y", "zoom")
    if scene.space is not None:
        (x, y, z), _, yaw, pitch = scene.space
        home = {"x": x, "y": y, "z": z, "yaw": yaw, "pitch": pitch, "zoom": 1.0}
        keys = ("x", "y", "zoom", *_TURN_KEYS)
    state = {
        "view": None if view is None else _norm_view(view, home),
        "filters": _norm_filters(options.get("filters")),
    }
    if placed:
        state["view"]["frame"] = list(vb)
    # And the blocks open, which the viewer opens
    camera = state["view"] and {k: v for k, v in state["view"].items() if k in (*keys, "open")}
    shown = {**state, "view": camera, "placed": placed}
    forces = _check_forces(options.get("forces"))
    html_str = emit_viewer(
        scene, colors, css_width, call, moves, look, shown, stable, forces, unit, player, levels
    )
    return html_str, home, state


def _check_explore(explore: Any, backend: str) -> Union[bool, Path]:
    """`plot(explore=)` checked: False, True, or the file to write, as a `Path`."""
    if explore is False or explore is None:
        return False
    if backend == "viewer":
        raise ValueError(
            "explore= gives a figure, drawn as SVG or PNG, a button that opens it in the viewer; "
            "a plot with backend='viewer' is in the viewer already"
        )
    if explore is True:
        return True
    if isinstance(explore, (str, os.PathLike)):
        path = Path(explore)
        if path.suffix.lower() not in (".html", ".htm"):
            raise ValueError(
                f"explore={str(explore)!r} names the viewer's page, which has to be an .html file"
            )
        return path
    raise TypeError(f"explore= is True, False or the path of an .html file, not {explore!r}")


def _explore_file(
    graph,
    scene: Scene,
    kept: Dict[str, Any],
    explore: Union[bool, Path],
    theme: Optional[str],
    options: Dict[str, Any],
    call: Optional[Dict[str, Any]],
    edge_tone: str,
    tone: str,
    shade: bool,
) -> Tuple[Path, str]:
    """Write the viewer of a figure, `scene`, that its Explore button opens: a page of its own,
    with the runtime (see `_explore_page()`), of the plot of `options` with `backend="viewer"`,
    its nodes at the figure's positions and size (`kept`, from `build_scene()`) and in its frame,
    so that zoom 1 shows what the figure shows, and the edges in the figure's `tone` while
    `edge_tone` is "auto". `explore` is the file, or True for one in the working directory named
    after what it holds, so that the same plot writes the same file. A file that holds it
    already isn't written again.

    Returns the file, resolved, and the link to it from the working directory, which is the
    page's folder for a notebook or a Quarto page (see `_href()`)."""
    view = {**(options.get("view") or {}), "positions": kept["positions"]}
    given = {**options, "view": {**view, "frame": list(scene.viewbox)}}
    given["node_size"] = kept["node_size"]
    viewer = build_scene(graph, backend="viewer", **given)
    colors = _Colors(theme)
    html_str = _viewer_html(
        viewer, colors, given, None, call, edge_tone, tone, shade, True, kept["unit"]
    )[0]
    page = _explore_page(colors._themed(html_str), colors).encode("utf-8")
    if explore is True:
        explore = Path(f"ec-explore-{hashlib.sha1(page).hexdigest()[:12]}.html")
    try:
        same = explore.read_bytes() == page
    except OSError:
        same = False
    if not same:
        explore.parent.mkdir(parents=True, exist_ok=True)
        explore.write_bytes(page)
    return explore.resolve(), _href(explore)


def _href(file: Path, page: Optional[Path] = None) -> str:
    """The link to `file` from the page `page`, or from the working directory, as a relative URL
    escaped for an attribute (or the file's URL, where no relative path reaches it)."""
    start = Path.cwd() if page is None else Path(page).resolve().parent
    try:
        url = urllib.parse.quote(Path(os.path.relpath(Path(file).resolve(), start)).as_posix())
    except ValueError:
        # On another drive
        url = Path(file).resolve().as_uri()
    return html_mod.escape(url)


def _explore_page(html_str: str, colors: "_Colors") -> str:
    """The page that a figure's Explore button opens, of the viewer's HTML `html_str` in the
    colors of `colors`'s theme, with the runtime. It works by itself, as a file or from a site,
    and the button, where it can, fetches it and puts what its `.ec-explored` holds in the
    figure's place, running the runtime if the page hasn't (see `_EXPLORE_JS`)."""
    scheme = "light dark" if colors.auto else colors.scheme()
    return _page(f'<div class="ec-explored">\n{html_str}\n</div>\n{runtime_tags()}', scheme)


def _page(body: str, scheme: str) -> str:
    """A page of its own for `body`, in the `color-scheme` `scheme`."""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="{scheme}">
<title>Plot</title>
</head>
<body style="margin:0;padding:8px">
{body}
</body>
</html>
"""


# The Explore button's icon: arrows to pan in each direction
_EXPLORE_ICON = (
    '<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true" style="display:block">'
    '<path d="M8 2.5v11M2.5 8h11M6.5 4 8 2.5 9.5 4M6.5 12 8 13.5 9.5 12M4 6.5 2.5 8 4 9.5'
    'M12 6.5 13.5 8 12 9.5" fill="none" stroke="currentColor" stroke-width="1.5" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)

# What a click on the Explore button does: fetch the viewer's page and put the viewer in the
# figure's place, with the runtime from the page, once on a page. A page opened from the disk
# can't fetch it, and the link then opens it in a tab, as it does for a click that asks for one
# (or where the fetch fails)
_EXPLORE_JS = """(function(){
  var me=document.currentScript,link=me.previousElementSibling,nonce=me.nonce;
  link.addEventListener('click',function(ev){
    if(location.protocol==='file:'||ev.button||ev.ctrlKey||ev.metaKey||ev.shiftKey||ev.altKey) return;
    ev.preventDefault();
    if(link.hasAttribute('aria-busy')) return;
    link.setAttribute('aria-busy','true');
    fetch(link.href).then(function(r){
      if(!r.ok) throw new Error(r.status);
      return r.text();
    }).then(function(text){
      var page=new DOMParser().parseFromString(text,'text/html');
      var box=page.querySelector('.ec-explored'),plot=box&&box.querySelector('ec-graph');
      if(!plot) throw new Error('No plot in '+link.href);
      var code=page.querySelector('script[type=module]');
      if(code&&!customElements.get('ec-graph')&&!document.querySelector('script[data-ec-runtime]')){
        var s=document.createElement('script');
        s.type='module';
        s.setAttribute('data-ec-runtime','');
        if(nonce) s.nonce=nonce;
        s.textContent=code.textContent;
        document.head.appendChild(s);
      }
      // With an ID of its own, should the page show the plot twice
      var id=plot.id+'-'+Math.random().toString(36).slice(2,8),t=document.createElement('template');
      t.innerHTML=box.innerHTML.split(plot.id).join(id);
      var focused=document.activeElement===link;
      link.parentElement.replaceWith(document.importNode(t.content,true));
      // Focus, where the button had it, goes to the plot once it is drawn
      var tries=0;
      (function focus(){
        var c=focused&&document.getElementById(id);
        c=c&&c.querySelector('canvas');
        if(c) c.focus({preventScroll:true});
        else if(focused&&tries++<300) requestAnimationFrame(focus);
      })();
    }).catch(function(){
      link.removeAttribute('aria-busy');
      location.assign(link.href);
    });
  });
})();"""


def _with_explore(html_str: str, href: str, th: Theme) -> str:
    """A figure's HTML (see `_generate_html_wrapper()`) with its Explore button, in the colors of
    `th`: a link to the viewer's page `href`, which a click opens in the figure's place (see
    `_EXPLORE_JS`). It sits at the top left, where the viewer's tools then are, clear of the
    legend at the top right."""
    look = (
        "position:absolute;top:8px;left:8px;display:flex;align-items:center;gap:5px;"
        "padding:4px 9px 4px 7px;border-radius:6px;font:600 12px/16px " + FONT_FAMILY + ";"
        f"text-decoration:none;color:{th.label_color};"
        f"background:color-mix(in srgb,{th.label_color} 10%,{th.bg});"
        f"box-shadow:inset 0 0 0 1px color-mix(in srgb,{th.label_color} 14%,transparent)"
    )
    button = (
        "<style>.ec-plot > .ec-explore{opacity:.8}"
        ".ec-plot > .ec-explore:is(:hover,:focus-visible){opacity:1}"
        ".ec-plot > .ec-explore[aria-busy]{cursor:progress}"
        "@media print{.ec-plot > .ec-explore{display:none}}</style>\n"
        f'<a class="ec-explore" href="{href}" target="_blank" rel="noopener" '
        f'title="Open in the viewer, to pan, zoom, filter and capture a view" style="{look}">'
        f"{_EXPLORE_ICON}Explore</a>\n<script>{_EXPLORE_JS}</script>\n"
    )
    end = html_str.rindex("</div>")
    return html_str[:end] + button + html_str[end:]


def _fits(svg_str: str, html_str: str) -> bool:
    """Whether `backend="auto"` keeps a plot of this SVG and HTML as SVG."""
    return len(html_str) <= NOTEBOOK_BYTES_MAX and len(_TAG_RE.findall(svg_str)) <= SVG_ELEMENTS_MAX


def _draws_images(scene: Scene, colors: "_Colors") -> bool:
    """Whether `backend="auto"` would draw the edges and nodes of the viewer's `scene` as images:
    by their count, as `build_scene()` judges first, or else by the size of their SVG. It is
    the viewer's layout, without the routing and with the viewer's node size, which the SVG
    would have little different."""
    n, m = scene.node_count, scene.edge_count
    if _least_svg_bytes(n, m) > NOTEBOOK_BYTES_MAX or n + m > SVG_ELEMENTS_MAX:
        return True
    return not _fits(*emit_svg(scene, colors))


def build_scene(
    graph,
    layout: str = "force",
    dim: Optional[int] = None,
    color_by: Optional[str] = None,
    edge_color_by: Optional[str] = None,
    size_by: Optional[str] = None,
    label_by: str = "id",
    edge_label_by: Optional[str] = None,
    curved_edges: bool = False,
    palette: str = "tableau",
    width: int = 700,
    height: int = 500,
    node_size: float = 16.0,
    edge_width: float = 1.2,
    edge_opacity: float = 0.4,
    cross_community_color: Optional[str] = None,
    node_overlap: Union[str, float] = "auto",
    edge_routing: Union[str, float] = "auto",
    show_labels: bool = True,
    max_labels: Optional[int] = None,
    seed: Optional[int] = None,
    forces: Optional[Dict[str, Any]] = None,
    edge_width_by: Optional[str] = None,
    color_scale: Optional[str] = None,
    color_midpoint: Optional[float] = None,
    highlight=None,
    highlight_edges=None,
    legend: bool = True,
    view: Optional[Dict[str, float]] = None,
    filters: Optional[List[Dict[str, Any]]] = None,
    backend: str = "svg",
    fits: Optional[Callable[[Scene], bool]] = None,
    keep: Optional[Dict[str, Any]] = None,
    proportional: bool = False,
    legend_note: Optional[Dict[str, Any]] = None,
    members: Optional[Tuple[Any, Any]] = None,
    levels: Optional[Dict[str, Any]] = None,
    stand_ins: Optional[bool] = None,
    edge_color_scale: Optional[str] = None,
    edge_opacity_by: Optional[str] = None,
) -> Scene:
    """The scene for `plot()` of `graph`, which takes the same arguments: the layout, and the
    colors, sizes, highlighting, shapes, labels, tooltips and legend that the arguments give.
    With `backend="png"` or `"viewer"`, the automatic node size can be smaller, and there's no
    limit to the output's size, which an SVG's elements would pass; the viewer's edges aren't
    routed, since it draws them straight or curved. With `backend="auto"`, it is the scene
    for SVG if `fits()` is true of that, and the one for images otherwise, or straight away when
    even the fewest bytes or elements the SVG could take would pass `NOTEBOOK_BYTES_MAX` or
    `SVG_ELEMENTS_MAX`.

    With `view`, a camera as the viewer has it (see `StepPlayer.view`), the scene is drawn as
    the viewer shows it there, and framed as the viewer frames it: with its node size, its
    legend along the bottom and no routing. Its positions, if it has them, place the nodes in
    place of the layout, as they are, in its frame, or one fitted to them. `filters` (see `StepPlayer.filters`) leave out what
    they hide, as the viewer does, and the legend draws the swatches that they turn off faint;
    the viewer starts with them.

    `forces` (as `plot(forces=)` takes them) are those of the force layout, and with a
    `"cluster_by"`, the scene has its groups, for the viewer's cluster force.

    With `dim=3`, the layout is in 3D, and the scene is drawn in perspective from `HOME_TURN`, or
    from the view's turn, without overlap removal or routing. `dim=None` is 3 for positions in
    3D, those of a stored layout or the view's, and 2 otherwise.

    With `proportional`, as for counts, the nodes' areas and the edges' widths are in proportion
    to the values of `size_by` and `edge_width_by` from 0, rather than spread over their range,
    so that a value twice another's draws twice as large. `legend_note`, a `"note"` block of the
    legend (see `_legend_layout()`), such as `plot(reduce=)`'s of what it drew of the graph, comes
    after the legend's other blocks, unless `legend` is false.

    `members`, for a summary that opens, the graph and the tree of blocks that its levels are
    made from (`_core.BlockTree`), are the nodes that the levels draw: `color_by=` colors them as
    well where they have the attribute, on one scale with the summary's nodes (or alone, the
    nodes keeping their color, where the nodes haven't it), and `filters` may name their numeric
    attributes, as `"of": "members"`. With `levels` too, what `reduced()` notes of them, the SVG
    and images draw the levels open at the view as the viewer opens them there (see
    `_core.open_levels()`): the blocks that its `"open"` names, and those that are large enough
    on screen, in 3D as the view's camera sees them. Without a view, they draw the top level,
    the blocks with none of their members left by the filters drawn faint.

    `keep`, a dict, is given the scene's `"positions"`, the nodes' `(x, y)` (or in 3D,
    `(x, y, z)`) by their IDs, after
    the overlap removal, and its `"node_size"`, the base radius, for the viewer of a figure to
    draw the nodes where and as the figure does, and the `"unit"` of the force layout (see
    `_force_directed_layout()`), or None for another layout, for the viewer's simulation.

    With `stand_ins` True, or None and past `STAND_MIN` nodes, other than for a summary (whose
    levels draw it), the scene has the groups of the nodes drawn as one stand-in each where they
    are small on screen (see `src/scene/groups.rs`), under the cluster force's groups if it has
    them: for the viewer, which draws them as its camera moves, or else drawn in the scene from
    its camera (see `src/scene/stands.rs`). With None, only where at the home camera they draw at
    most half of the nodes and half of the edges, as they do where the edges keep to the groups,
    and not for a graph whose edges go anywhere (see `stands::pays()`).

    `edgecase._core.SceneBuilder` reads the graph and works these out, and makes the scene
    (`edgecase._core.Scene`), which holds them as columns, an entry for each node (in the order
    of the graph's node IDs) or each edge, and draws itself with `emit_svg()`."""
    from edgecase._core import Scene, SceneBuilder

    _check_style(layout, None, stored_ok=True)
    if stand_ins is not None and not isinstance(stand_ins, bool):
        raise ValueError(f"stand_ins must be None, True or False, not {stand_ins!r}")
    if dim is not None and (isinstance(dim, bool) or not isinstance(dim, int) or dim not in (2, 3)):
        raise ValueError(f"dim must be 2 or 3 (or None, for the layout's), not {dim!r}")
    # The levels' pieces are laid out under the forces as given, as the viewer's are
    asked_forces = forces
    forces = _check_forces(forces)
    if isinstance(edge_routing, str) and edge_routing not in ("auto", "around", "straight"):
        raise ValueError(
            f"Unknown edge_routing {edge_routing!r}; use 'auto', 'around', 'straight' or a "
            "clearance in pixels"
        )
    if isinstance(node_overlap, str) and node_overlap not in ("auto", "remove", "allow"):
        raise ValueError(
            f"Unknown node_overlap {node_overlap!r}; use 'auto', 'remove', 'allow' or a padding "
            "in pixels"
        )
    if max_labels is not None and (
        isinstance(max_labels, bool) or not isinstance(max_labels, int) or max_labels < 0
    ):
        raise ValueError(f"max_labels must be None or a whole number 0 or more, not {max_labels!r}")
    for name, scale in (("color_scale", color_scale), ("edge_color_scale", edge_color_scale)):
        if scale is not None and scale not in COLOR_SCALES:
            raise ValueError(
                f"Unknown {name} {scale!r}; use one of {', '.join(map(repr, COLOR_SCALES))}"
            )
    if color_by or edge_color_by:
        from edgecase.colors import get_palette

        get_palette(palette)  # raises ValueError for an unknown name

    view = None if view is None else _norm_view(view, {})
    filters = _norm_filters(filters)
    # Framed as the viewer frames it, to be drawn at its camera
    framed = backend == "viewer" or view is not None
    camera = None if view is None else (view.get("x"), view.get("y"), view.get("zoom", 1.0))
    ranges = [(f["attr"], f["of"], *f["range"]) for f in filters if "range" in f]

    # --- Extract graph data ---
    node_ids = list(graph.get_node_ids(limit=None))
    if not node_ids:
        return Scene(width, height)

    n = len(node_ids)
    n_edges = graph.count_edges()
    # The groups of the nodes that the cluster force pulls together, an attribute's values
    # numbered from 1 in node order (0 for none), as `Graph.layout_force()` numbers them
    cluster = None
    if forces["cluster_by"] is not None:
        values = graph._layout_node_map(forces["cluster_by"], "forces['cluster_by']")
        numbers: Dict[Any, int] = {}
        groups = []
        for nid in node_ids:
            value = values.get(nid)
            if value is None:
                groups.append(0)
                continue
            try:
                hash(value)
            except TypeError:
                value = repr(value)
            groups.append(numbers.setdefault(value, len(numbers) + 1))
        cluster = (forces["cluster_by"], groups, [str(value) for value in numbers])
    if backend == "svg":
        _check_svg_size(n, n_edges)
    elif backend == "auto" and (
        _least_svg_bytes(n, n_edges) > NOTEBOOK_BYTES_MAX or n + n_edges > SVG_ELEMENTS_MAX
    ):
        # Without drawing the SVG to find out
        backend = "png"
    if edge_width == 1.2:
        edge_width = max(0.5, 3.0 - n * 0.06) if n < 40 else max(0.5, 1.2 - (n - 40) * 0.002)
    edge_width = max(edge_width, 0.5)

    # The nodes and edges, and the values of the attributes that the arguments name, read once
    builder = SceneBuilder(
        graph._graph,
        _SCENE_COLORS,
        label_by=label_by,
        size_by=size_by,
        color_by=color_by,
        edge_color_by=edge_color_by,
        edge_width_by=edge_width_by,
        edge_label_by=edge_label_by,
        members=None if members is None else (members[0]._graph, members[1]),
        edge_opacity_by=edge_opacity_by,
    )
    from edgecase._time_tips import plot_tips

    # A temporal graph's times, written out in the tooltips
    over = plot_tips(graph)
    if over is not None:
        builder.tip_over(*over)
    str_ids = builder.node_names
    edges = builder.edge_names

    from edgecase.colors import get_palette

    def encode(backend: str) -> Tuple[float, Any]:
        # The base node size and the legend's blocks, with the colors, sizes and widths
        # encoded for `backend`
        size = node_size
        # Adaptive node size: radius ≈ 15% of avg node spacing so nodes don't overlap
        if node_size == 16.0:
            avg_spacing = math.sqrt(float(width * height) / max(n, 1))
            least = _NODE_SIZE_MIN["viewer" if framed else backend]
            size = max(least, min(16.0, avg_spacing * 0.15))

        # The colors, sizes and widths. A legend lists what it can tell apart: a palette's
        # colors repeat after its length, so a categorical block with more groups than that
        # lists the largest, and then how many more there are
        def encoded(size: float) -> Any:
            return builder.encode(
                get_palette(palette) if color_by or edge_color_by else [],
                color_scale,
                color_midpoint,
                cross_community_color,
                size,
                edge_width,
                edge_opacity,
                legend,
                proportional=proportional,
                edge_color_scale=edge_color_scale,
            )

        legend_blocks = encoded(size)
        # The note after the blocks, so that it doesn't change their places, which the viewer's
        # swatches count
        note = [legend_note] if legend and legend_note else []
        # Sizes in proportion to counts grow the nodes of a size alike to the largest, which
        # can crowd the plot. The automatic size is then cut until they cover PROPORTIONAL_COVER
        # of it at most, as radii grow with the size
        if proportional and size_by and node_size == 16.0:
            cover = _overlap_cover(builder.radii, 0.0, width, height)
            if cover > PROPORTIONAL_COVER:
                size *= math.sqrt(PROPORTIONAL_COVER / cover)
                legend_blocks = encoded(size)
        return size, list(legend_blocks) + note

    # The space that overlap removal keeps between nodes
    overlap_pad = 0.0
    if node_overlap != "allow":
        overlap_pad = float(node_overlap) if isinstance(node_overlap, (int, float)) else 2.0

    # --- Layout ---
    # The view's positions where it has them, as the viewer's simulation leaves them, as they are.
    # The force layout's unit is kept for the viewer
    given = None if view is None else view.get("positions")
    laid: Dict[str, Any] = {}
    # The key that the force layout is kept by on the graph, when it is
    layout_key: Optional[Tuple[Any, ...]] = None
    positions: Optional[Dict[str, Tuple[float, ...]]] = None
    # The positions given, or stored, have their number of dimensions
    if given is not None:
        missing = [i for i in node_ids if i not in given]
        if missing:
            raise ValueError(
                f"view['positions'] has no (x, y) for {len(missing):,} of the graph's nodes, "
                f"as for node {missing[0]!r}"
            )
        held = {len(given[i]) for i in node_ids}
        if len(held) > 1:
            raise ValueError(
                "view['positions'] must hold an (x, y) pair for every node, or an (x, y, z) "
                "triple for every node, not some of each"
            )
        if dim == 3 and held == {2}:
            raise ValueError(
                "dim=3 draws (x, y, z) positions, and view['positions'] holds (x, y) pairs; "
                "give triples, or leave dim= out"
            )
        dim = held.pop() if dim is None else dim
        positions = {name: tuple(given[i])[:dim] for i, name in zip(node_ids, str_ids)}
    elif layout not in LAYOUTS:
        positions, dim = _stored_layout(
            graph, node_ids, layout, float(width), float(height), dim=dim
        )
    dim = 2 if dim is None else dim
    if dim == 3:
        if positions is None and layout == "circular":
            raise ValueError(
                "The circular layout is a 2D one; use dim=2, or another layout for dim=3"
            )
        if node_overlap not in ("auto", "allow"):
            raise ValueError(
                f"node_overlap={node_overlap!r} is for a 2D plot; a 3D plot's nodes aren't pushed "
                "apart, so use 'auto' or 'allow' with dim=3"
            )
        if edge_routing not in ("auto", "straight"):
            raise ValueError(
                f"edge_routing={edge_routing!r} is for a 2D plot; a 3D plot's edges are drawn "
                "straight, so use 'auto' or 'straight' with dim=3"
            )
    elif view is not None and any(k in view for k in _TURN_KEYS):
        raise ValueError(
            "view['z'], view['yaw'] and view['pitch'] are a 3D plot's; use dim=3, or leave them "
            "out of the view"
        )
    if positions is not None:
        pass  # given or stored
    elif layout == "circular":
        positions = _circular_layout(str_ids, float(width), float(height), edges=edges)
    elif layout == "random":
        positions = _random_layout(str_ids, float(width), float(height), seed=seed, dim=dim)
    else:
        # With the collision force, the layout keeps the nodes apart by their radii, as the
        # SVG's (the first drawn with "auto") has them, and the space that overlap removal keeps
        radii = None
        if forces["collision"] > 0:
            encode("svg" if backend == "auto" else backend)
            radii = [r + overlap_pad / 2 for r in builder.radii]
        groups = None if cluster is None else cluster[1]

        def force() -> Tuple[Dict[str, Tuple[float, ...]], Any]:
            at = _force_directed_layout(
                str_ids,
                edges,
                float(width),
                float(height),
                seed=seed,
                forces=forces,
                groups=groups,
                radii=radii,
                keep=laid,
                dim=dim,
            )
            return at, laid.get("unit")

        if seed is None:
            positions, _ = force()
        else:
            # Kept on the graph for another plot of it, as with other colors or labels
            layout_key = (
                "force",
                builder.layout_key,
                dim,
                float(width),
                float(height),
                seed,
                tuple(sorted((k, repr(v)) for k, v in forces.items())),
                None if groups is None else _digest(groups, "q"),
                None if radii is None else _digest(radii, "d"),
            )
            positions, laid["unit"] = _kept_layout(graph, layout_key, str_ids, force)

    # --- Aesthetic mappings, overlap removal and routing, which depend on the node size ---
    def scene_for(backend: str) -> Scene:
        size, legend_blocks = encode(backend)

        # The legend's swatches that the filters of values turn off
        off = _legend_off(builder.legend_entries, filters)

        # Highlighting: each node and edge is accent, soft or muted
        if highlight is not None or highlight_edges is not None:
            builder.highlight(_resolve_highlight(graph, highlight, highlight_edges))

        # Whether the nodes cover too much of the plot to be pushed apart, or the edges routed
        # around them, by "auto"
        radii = builder.radii
        crowded = _overlap_cover(radii, overlap_pad, width, height) > OVERLAP_COVER_MAX

        # --- Overlap removal (every layout but the circular), but for positions given or in 3D,
        # and with "auto", only while the nodes have room to be pushed apart ---
        placed = positions
        spreads = (
            node_overlap != "allow"
            and layout != "circular"
            and n >= 2
            and given is None
            and dim == 2
        )
        if node_overlap == "auto" and crowded:
            spreads = False
        if spreads:

            def spread() -> Tuple[Dict[str, Tuple[float, float]], Any]:
                at = dict(zip(str_ids, radii))
                return _remove_overlaps(positions, at, padding=overlap_pad, seed=seed), None

            if layout_key is None:
                placed, _ = spread()
            else:
                key = ("spread", layout_key, _digest(radii, "d"), overlap_pad)
                placed, _ = _kept_layout(graph, key, str_ids, spread)
        if keep is not None:
            keep["positions"] = {i: placed[name] for i, name in zip(node_ids, str_ids)}
            keep["node_size"] = size
            keep["unit"] = laid.get("unit")
            keep["spread"] = spreads

        # The legend gets a column of its own at the right, so that it never covers the drawing,
        # or in the viewer, a band along the bottom
        legend_marks: List[Tuple[Any, ...]] = []
        legend_w = legend_h = 0.0
        if legend_blocks and framed:
            legend_marks, legend_w, legend_h = _legend_row(legend_blocks, width)
        elif legend_blocks:
            legend_marks, legend_w, _ = _legend_layout(legend_blocks)

        # Non-curved edges are routed around the nodes in their way, except in the viewer, which
        # draws them straight, or in 3D, and with "auto", among nodes too crowded to be kept clear
        # of
        route = None
        routes = (
            edge_routing != "straight" and not curved_edges and n >= 3 and not framed and dim == 2
        )
        if edge_routing == "auto" and crowded:
            routes = False
        if routes:
            route = (
                float(edge_routing) if isinstance(edge_routing, (int, float)) else 3.0,
                ROUTE_WAYPOINTS_MAX if edge_routing == "auto" else None,
            )
        # The levels open at the view, drawn from the scene at home
        opening = levels is not None and members is not None and backend != "viewer"
        scene = builder.scene(
            placed,
            width,
            height,
            curved_edges,
            bool(show_labels),
            legend_marks,
            legend_w,
            route,
            max_labels=max_labels,
            lean_min=LEAN_MIN,
            viewer=backend == "viewer",
            legend_h=legend_h,
            camera=None if opening else camera,
            filters=ranges,
            off=off,
            frame=None if view is None or "frame" not in view else tuple(view["frame"]),
            cluster=cluster,
            space=HOME_TURN if dim == 3 else None,
            turn=None if opening else turn,
            opened=opening,
            # None past `STAND_MIN` for the builder to tell whether they pay
            groups=(
                False if levels is not None or (stand_ins is None and n <= STAND_MIN) else stand_ins
            ),
        )
        if opening:
            from edgecase.reduction import open_levels

            paths = [] if view is None else view.get("open", [])
            open_levels(
                scene, members[0], levels, members[1], seed, asked_forces, paths, camera, turn
            )
        return scene

    # The view's turn in 3D
    turn = None
    if dim == 3 and view is not None:
        turn = (view.get("z"), view.get("yaw"), view.get("pitch"))
    if backend != "auto":
        return scene_for(backend)
    # The SVG's if it fits, and the images' otherwise, on the same layout
    scene = scene_for("svg")
    return scene if fits(scene) else scene_for("png")


def _legend_off(entries: List[Tuple[Any, str, Any]], filters: List[Dict[str, Any]]) -> List[int]:
    """The places of the legend's swatches (`entries`, as `SceneBuilder.legend_entries` gives
    them) that `filters` turn off, as the viewer's legend does: those of a filter of values whose
    group's value isn't one of them. A filter's `"of"` left out is the nodes, if the legend has
    swatches of the nodes' attribute of the name, and the edges otherwise."""
    off = set()
    for f in filters:
        if "values" not in f:
            continue
        attr, of = f["attr"], f["of"]
        if of is None:
            of = "nodes" if any(str(a) == attr and o == "nodes" for a, o, _ in entries) else "edges"
        places = [k for k, (a, o, _) in enumerate(entries) if str(a) == attr and o == of]
        if not places:
            what = "nodes or edges" if f["of"] is None else of
            raise ValueError(
                f"filters: a filter of 'values' needs swatches in the legend for {attr!r} of the "
                f"{what}; color the plot by it (color_by= or edge_color_by=), with legend=True "
                "(an attribute of colors, drawn as they are, has none)"
            )
        off.update(k for k in places if _json_scalar(entries[k][2]) not in f["values"])
    return sorted(off)


def emit_svg(
    scene: Scene,
    colors: "_Colors",
    raster: bool = False,
    tone: str = "log",
    shade: bool = False,
    backdrop: Optional[Any] = None,
) -> Tuple[str, str]:
    """`scene` drawn in the colors of `colors`'s theme: the SVG, and the HTML that shows it with
    tooltips. With `raster`, the edges and the nodes are images (see `_raster_layers()`), with
    the edges' density in `tone`, under the labels and the legend, and have no tooltips. `shade`
    shades the nodes as spheres. `backdrop`, from `_core.draw_backdrop()`, is drawn under the
    edges (see `_backdrop_markup()`)."""
    th = colors.theme
    legend = _legend_markup(scene, colors)
    picked = [colors.pick(*pair) for pair in scene.colors]
    layers = None
    if raster and scene.node_count:
        layers = _raster_layers(scene, colors, RASTER_SCALE, tone, shade)
    gradients = _shade_gradients(scene, colors) if shade and not layers else None
    under = None if backdrop is None else _backdrop_markup(scene, colors, backdrop)
    svg_str = scene.svg(
        picked, th.bg, th.label_color, FONT_FAMILY, legend, layers, gradients, under=under
    )
    if not scene.node_count:
        return svg_str, svg_str
    if layers:
        return svg_str, _generate_html_wrapper(svg_str, th, scene.width, scene.height, tips=False)
    html_str = _generate_html_wrapper(svg_str, th, scene.width, scene.height, scene.edge_tip_table)
    return svg_str, html_str


def _shade_gradients(scene: Scene, colors: "_Colors") -> List[Tuple[str, str, str]]:
    """For `Scene.svg(shade=)`, each color of `scene`'s table shaded in `colors`'s theme: the id
    of its gradient, named after its colors so that plots on a page agree on it, and the colors
    of its highlight and its far side. A color that the shading can't read stays flat."""
    from edgecase._core import shade_stops

    out = []
    for light, dark in scene.colors:
        try:
            (hi_light, lo_light), (hi_dark, lo_dark) = shade_stops(light), shade_stops(dark)
        except ValueError:
            hi_light = lo_light = light
            hi_dark = lo_dark = dark
        hi, lo = colors.pick(hi_light, hi_dark), colors.pick(lo_light, lo_dark)
        key = f"{hi}|{colors.pick(light, dark)}|{lo}"
        out.append(("ec-shade-" + hashlib.sha1(key.encode()).hexdigest()[:8], hi, lo))
    return out


def _legend_markup(scene: Scene, colors: "_Colors") -> Optional[str]:
    """`scene`'s legend in the colors of `colors`'s theme, placed at the right of its viewBox, or
    at the bottom left, as the viewer has it."""
    if not scene.legend:
        return None
    vb = scene.viewbox
    # Viewbox units per pixel
    unit = vb[3] / scene.height
    if scene.legend_h:
        x, y = vb[0] + _LEGEND_PAD * unit, vb[1] + vb[3] - scene.legend_h * unit
    else:
        x, y = vb[0] + vb[2] - (scene.legend_w - _LEGEND_PAD) * unit, vb[1]
    return (
        f'<g class="ec-legend" transform="translate({x:.1f} {y:.1f}) scale({unit:.4f})">'
        f"{_svg_legend(scene.legend, colors, colors.theme, off=scene.legend_off)}</g>"
    )


_viewer_counter = 0
_viewer_js: Optional[str] = None
# What a viewer's plot does with the runtime where nothing says otherwise (see `set_runtime()`)
RUNTIMES = ("inline", "none")
_runtime = "inline"


def _runtime_file() -> Path:
    """The viewer's runtime: `static/viewer.min.js`, `static/viewer.js` minified by
    `scripts/minify_viewer.py`, while its first line has the hash of `viewer.js` as it is, and
    otherwise (as while `viewer.js` is being changed) `viewer.js` itself."""
    static = Path(__file__).parent / "static"
    source, minified = static / "viewer.js", static / "viewer.min.js"
    try:
        with minified.open("rb") as f:
            head = f.readline().rstrip()
    except OSError:
        return source
    digest = hashlib.sha256(source.read_bytes()).hexdigest().encode()
    return minified if head.endswith(b" sha256 " + digest) else source


def _runtime_js() -> str:
    """The viewer's code (see `_runtime_file()`), the runtime that defines `<ec-graph>`."""
    global _viewer_js
    if _viewer_js is None:
        _viewer_js = _runtime_file().read_text(encoding="utf-8")
    return _viewer_js


def _check_runtime(runtime: str) -> str:
    if runtime not in RUNTIMES:
        raise ValueError(
            f"Unknown runtime {runtime!r}; use one of {', '.join(map(repr, RUNTIMES))}"
        )
    return runtime


def runtime_tags(nonce: Optional[str] = None, src: Optional[str] = None) -> str:
    """The `<script>` tag that puts the viewer's runtime on a page, once for all its plots.

    A plot drawn with `plot(backend="viewer")` is an `<ec-graph>` element, and the runtime is
    the code that defines the element and draws it, about 180 kB. A plot carries the runtime
    itself unless told otherwise, so that a saved file or a lone output works; a page that has
    the runtime in its `<head>` can leave it out of each plot, with
    `StepPlayer.as_raw_html(runtime="none")` or `set_runtime("none")`. Copies of it on the same
    page don't clash: the first to run defines the element for every plot.

    Parameters
    ----------
    nonce
        A nonce for the page's Content Security Policy, given to the tag as its `nonce=`
        attribute, so that a policy that allows only the scripts it names runs it. The plots
        themselves hold no code to run when they leave the runtime out. Default is `None`, for
        no nonce.
    src
        The runtime's URL, where it is a file on a site or a CDN (see `write_runtime()`), for a
        tag that loads it from there, which the browser then caches across the site's pages. A
        browser loads a module from a server, and not from a file opened from the disk. Default
        is `None`, for the code inline in the tag.

    Returns
    -------
    str
        A `<script type="module">` tag.

    See Also
    --------
    write_runtime : Write the runtime to a file, for a site to serve.
    set_runtime : Whether the viewer's plots carry the runtime themselves.
    StepPlayer.as_raw_html : A plot's HTML, with the runtime or without it.

    Examples
    --------
    The tag holds the runtime's code, in characters:

    ```{python}
    import edgecase as ec

    tag = ec.runtime_tags()
    tag[:22], len(tag)
    ```

    A page of several plots can carry the runtime once, in its `<head>`, and each plot without
    it:

    ```{python}
    g = ec.karate_club()
    names = ["force", "circular"]
    plots = [g.plot(layout=name, backend="viewer") for name in names]
    body = "\\n".join(p.as_raw_html(runtime="none") for p in plots)
    head = f"<head>{ec.runtime_tags()}</head>"
    page = f"<html>{head}<body>{body}</body></html>"

    len(page), sum(len(p.as_raw_html()) for p in plots)
    ```

    The page is little more than half the size of the two plots that carry the runtime each,
    and each plot more saves the runtime again. With `src=`, the tag loads the runtime from a
    site instead, and `nonce=` lets the page's Content Security Policy run it:

    ```{python}
    print(ec.runtime_tags(src="/assets/ec-graph.js", nonce="r4nd0m"))
    ```
    """
    attrs = "" if nonce is None else f' nonce="{html_mod.escape(nonce)}"'
    if src is not None:
        return f'<script type="module" src="{html_mod.escape(src)}"{attrs}></script>'
    return f'<script type="module"{attrs}>\n{_runtime_js()}</script>'


def write_runtime(path: Union[str, os.PathLike]) -> None:
    """Write the viewer's runtime to `path`, as a JavaScript module for a site or a CDN to serve.

    Pages then load it with `runtime_tags(src=...)`, from the URL that it is served at, and
    their plots leave it out (see `runtime_tags()`). It is the version of this release of
    EdgeCase, so a site that upgrades EdgeCase writes it again.

    Parameters
    ----------
    path
        The file to write, such as `"assets/ec-graph.js"`.

    See Also
    --------
    runtime_tags : The `<script>` tag that loads the runtime, from its URL with `src=`.
    set_runtime : Whether the viewer's plots carry the runtime themselves.

    Examples
    --------
    A site keeps the runtime as a file of its own, here in a temporary folder:

    ```{python}
    import os
    import tempfile

    import edgecase as ec

    path = os.path.join(tempfile.mkdtemp(), "ec-graph.js")
    ec.write_runtime(path)
    os.path.getsize(path)
    ```

    Each page then loads it, from the URL the site serves it at, with a tag of
    `runtime_tags(src=...)`, and its plots leave it out, with `set_runtime("none")`:

    ```{python}
    print(ec.runtime_tags(src="/assets/ec-graph.js"))
    ```

    The browser caches the file, so it's fetched once for the site, not once for each page.
    """
    Path(path).write_text(_runtime_js(), encoding="utf-8")


def set_runtime(runtime: str) -> None:
    """Whether the viewer's plots carry its runtime from now on, where they aren't told.

    This sets what `StepPlayer.as_raw_html()` does without `runtime=`, and so what a notebook,
    or a page that Quarto renders from one, shows: with `"none"`, the plots leave the runtime
    out, and the page has to have it once, from `runtime_tags()`. A file that
    `StepPlayer.save()` writes always has it.

    Parameters
    ----------
    runtime
        `"inline"`, the default, for plots that carry the runtime, or `"none"` for plots without
        it. Any other value raises `ValueError`.

    See Also
    --------
    runtime_tags : The `<script>` tag that puts the runtime on a page once.
    StepPlayer.as_raw_html : A plot's HTML, with `runtime=` for that plot alone.

    Examples
    --------
    With `"none"`, a plot's HTML leaves the runtime out, and is a small part of the size:

    ```{python}
    import edgecase as ec

    plot = ec.karate_club().plot(backend="viewer")
    with_runtime = len(plot.as_raw_html())
    ec.set_runtime("none")
    without = len(plot.as_raw_html())
    ec.set_runtime("inline")

    with_runtime, without
    ```

    It's set back to `"inline"` at the end, as this page doesn't have the runtime, and any
    plot after it would need it. A value other than the two is an error:

    ```{python}
    try:
        ec.set_runtime("cdn")
    except ValueError as e:
        print(e)
    ```

    In a Quarto page, a hidden cell at the top can put the runtime on the page once, for the
    plots that follow:

    ```python
    import edgecase as ec
    from IPython.display import HTML

    ec.set_runtime("none")
    HTML(ec.runtime_tags())
    ```
    """
    global _runtime
    _runtime = _check_runtime(runtime)


def plot_call(method: Callable[..., Any], given: Dict[str, Any]) -> Dict[str, Any]:
    """A call of `method`, for the viewer to write out as code: `"params"`, the names of its
    parameters in order, and `"args"`, `[name, source]` for those of `given` (its arguments)
    that differ from their defaults. `output=` and `explore=` are left out, so that running the
    code doesn't write a file, and `view=`, which the viewer writes from its camera."""
    import inspect

    params = [name for name in inspect.signature(method).parameters if name != "self"]
    args = []
    for name, param in inspect.signature(method).parameters.items():
        if name in ("self", "output", "explore", "view") or name not in given:
            continue
        value = given[name]
        if type(value) is type(param.default) and value == param.default:
            continue
        args.append([name, _source(value)])
    return {"params": params, "args": args}


def _source(value: Any) -> str:
    """`value` as Python source, with strings in double quotes."""
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(map(_source, value)) + "]"
    if isinstance(value, tuple):
        return "(" + ", ".join(map(_source, value)) + ("," if len(value) == 1 else "") + ")"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_source(k)}: {_source(v)}" for k, v in value.items()) + "}"
    return repr(value)


def emit_viewer(
    scene: Scene,
    colors: "_Colors",
    css_width: Optional[str] = None,
    call: Optional[Dict[str, Any]] = None,
    moves: bool = False,
    look: Optional[Dict[str, Any]] = None,
    state: Optional[Dict[str, Any]] = None,
    stable: bool = False,
    forces: Optional[Dict[str, Any]] = None,
    unit: Optional[float] = None,
    player: Optional[str] = None,
    levels: bool = False,
) -> str:
    """The HTML that shows `scene` in the viewer (`static/viewer.js`), in the colors of
    `colors`'s theme: an `<ec-graph>` element, in which WebGL draws its edges and nodes, from
    `Scene.payload()`, to pan and zoom, under the legend as SVG. It holds the payload, the
    tooltips and the labels' texts (in base64) and the viewer's options, and not the viewer's
    code, the runtime that defines the element, which goes once on a page (see
    `StepPlayer.as_raw_html()`).

    The viewer is `scene`'s size, or `css_width` wide (a CSS length) and `scene`'s height. Its
    legend keeps its size in pixels, laid across the bottom left (see `_legend_row()`), and the
    viewer folds it into a button when the box is too small for it.

    Its panel of controls writes the `plot()` call that draws what they show, from `call` (see
    `plot_call()`), and `moves` says that the layout depends on the node size, as overlap
    removal makes it. `look` has how the viewer starts to draw, `{"tone": {"value": edge_tone,
    "auto": the tone that "auto" is}, "shade": shade}`, by default "over" and flat, and in 3D
    `"spin"`, the degrees a second that the camera turns by until the plot is touched. `state`
    has the view that it starts at (None for the one that fits the graph) and the filters that
    it starts with, `{"view": ..., "filters": [...]}`, as `StepPlayer.view` and
    `StepPlayer.filters` have them, but for the view's positions, and `"placed"`, true where
    the scene's nodes are at those of the view that `plot()` was given, for its code to keep
    them; the legend's swatches are in its options as filters of values name them, to turn them
    off and to write them out. Its Layout tab starts with `forces`, as `_check_forces()` gives
    them (`PLOT_FORCES` by default), the force layout's, and writes those that differ from
    those left out (see `_left_out_forces()`) as `plot(forces=)`, and its simulation takes up the nodes' positions in the
    units of the force layout, a `unit` of them to a unit of the layout, or where there is none,
    at a mean spacing of the default `link_distance`. With `stable`, its ID is made from the payload alone, so that a
    file of it is the same on each run, and whatever puts it on a page makes it unique there.

    In the automatic theme, the viewer reads its theme from a variable of `colors` (one that
    holds "light" or "dark"), so that it follows the page by the same rules as the legend's
    colors, and a saved file is in the light theme, as for SVG. Its own colors are variables
    that its theme control can switch (see `_Colors.scoped()`).

    `player` is a player's frames, as JSON (see `player.py`), which the viewer plays in the
    player's chrome: the plot is then as wide as the player's box, `scene`'s shape, without its
    panel.

    With `levels`, a summary of communities opens into levels, whose index is in the payload's
    header (see `level_host()`), and the HTML has `LEVELS_MARK` after the payload where the
    levels go, as each place has them (see `Levels`): the chunks in base64, for the viewer to
    decode each one as its block opens, and each block's tooltips as its children are hovered,
    or where to ask for them."""
    global _viewer_counter
    payload = scene.payload()
    _viewer_counter += 1
    # Unique on the page, even among the outputs of notebooks run in other sessions
    root_id = f"ec-viewer-{_viewer_counter}-{hashlib.sha1(payload).hexdigest()[:8]}"
    if stable:
        root_id = f"ec-viewer-{hashlib.sha1(payload).hexdigest()[:12]}"
    chrome = _Colors("auto", prefix="--ecv-")
    th = chrome.theme
    # Centered and scaled down, keeping its shape, where the page is narrower, as the SVG is.
    # With a CSS width, it keeps its height instead
    if player is not None:
        size = f"width:100%;aspect-ratio:{scene.width:g}/{scene.height:g}"
    elif css_width is None:
        size = f"width:{scene.width:g}px;aspect-ratio:{scene.width:g}/{scene.height:g}"
    else:
        size = f"width:{css_width};height:{scene.height:g}px"
    margin = "0" if player is not None else "1em auto"
    box = (
        f"display:block;position:relative;{size};max-width:100%;margin:{margin};--ec-bg:{th.bg};"
        f"background:{th.bg};color:{th.label_color};color-scheme:{chrome.scheme()}"
    )
    # The legend, over the drawing and fixed as it pans and zooms
    legend = ""
    if scene.legend:
        lw, lh = math.ceil(scene.legend_w), math.ceil(scene.legend_h)
        legend = (
            '<div class="ec-legend-layer" style="position:absolute;left:0;bottom:0;'
            'pointer-events:none">'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{lw}" height="{lh}" '
            f'viewBox="0 0 {lw} {lh}" style="display:block">'
            f'<g class="ec-legend" transform="translate({_LEGEND_PAD:g} 0)">'
            f"{_svg_legend(scene.legend, chrome, th, keys=True)}</g></svg></div>"
        )

    # The tooltips, the SVG's: the nodes' in their order, and the edges' in the order drawn,
    # gzipped (to about a fifth) for the viewer to read on the first hover, and the labels'
    # texts likewise, which it reads straight away
    def packed(name: str, text: str) -> str:
        data = gzip.compress(text.encode("utf-8"), compresslevel=6, mtime=0)
        encoded = base64.b64encode(data).decode("ascii")
        return f'<script type="application/octet-stream" class="ec-{name}">{encoded}</script>\n'

    texts = ""
    if scene.tip_tables is not None:
        texts = packed("tips", '{{"nodes": {}, "edges": {}}}'.format(*scene.tip_tables))
    if scene.label_texts is not None:
        texts += packed("labels", scene.label_texts)
    encoded = base64.b64encode(payload).decode("ascii")
    # The swatches, in the order of their places: the attribute, what it is of, and the value,
    # as JSON has it and as Python source. Then the groups past those that a block lists, in
    # the places of its line of how many more, as their values (and their source, unless they
    # are all strings, which JSON has as Python does)
    entries = scene.legend_entries
    rests = [m[2] for m in (scene.legend or []) if m[0] == "rest"]
    keys = []
    for attr, of, value in entries[: min([a for a, _ in rests], default=len(entries))]:
        value = _json_scalar(value)
        keys.append({"attr": str(attr), "of": of, "value": value, "source": _source(value)})
    rest = []
    for start, end in rests:
        values = [_json_scalar(v) for _, _, v in entries[start:end]]
        attr, of, _ = entries[start]
        rest.append({"attr": str(attr), "of": of, "values": values})
        if not all(isinstance(v, str) for v in values):
            rest[-1]["sources"] = [_source(v) for v in values]
    # In a script, where "</" would end it
    options = json.dumps(
        {
            "theme": colors.pick("light", "dark"),
            "scheme": chrome.scheme(),
            "font": FONT_FAMILY,
            "tip": {"bg": th.tooltip_bg, "fg": th.tooltip_fg},
            "call": call,
            "moves": moves,
            **(look or {"tone": {"value": "auto", "auto": "over"}, "shade": False}),
            "keys": keys,
            **({"rest": rest} if rest else {}),
            "state": state or {"view": None, "filters": []},
            "forces": {
                "start": forces or PLOT_FORCES,
                "default": _left_out_forces((forces or PLOT_FORCES)["pieces"]),
                "unit": unit,
            },
            **({"player": True} if player is not None else {}),
        }
    ).replace("<", "\\u003c")
    if player is not None:
        frames = player.replace("<", "\\u003c")
        texts += f'<script type="application/json" class="ec-frames">{frames}</script>\n'
    if levels:
        from edgecase.reduction import LEVELS_MARK

        texts = f"{LEVELS_MARK}\n{texts}"
    return f"""<ec-graph id="{root_id}" style="{box}">
<style>{chrome.scoped("#" + root_id, colors)}</style>
{legend}
<script type="application/octet-stream" class="ec-payload">{encoded}</script>
{texts}<script type="application/json" class="ec-options">{options}</script>
</ec-graph>"""


def plot_png(
    scene: Scene,
    theme: Optional[str] = None,
    tone: str = "log",
    shade: bool = False,
    backdrop: Optional[Any] = None,
    palette: bool = True,
) -> bytes:
    """`scene` as a PNG image, in `theme`, or the light one for the automatic theme (an image
    can't follow the page). The edges and nodes are drawn as `Scene.png()` draws them, with the
    edges' density in `tone` and the nodes shaded with `shade`, and the labels and the legend
    over them from their SVG, and `backdrop` (from `_core.draw_backdrop()`) under them, in
    `BACKDROP_COLORS`. It is `RASTER_SCALE` pixels to a pixel of the plot, and indexed, unless
    `palette` is False (as the parity tests have it where the indexing would be most of what
    they measure)."""
    colors = _Colors(theme if theme in ("light", "dark") else "light")
    th = colors.theme
    picked = [colors.pick(*pair) for pair in scene.colors]
    legend = _legend_markup(scene, colors)
    overlay = scene.svg(picked, th.bg, th.label_color, FONT_FAMILY, legend, ("", ""))
    # The background is the image's own, under the edges; the first fill of it is its rectangle
    overlay = overlay.replace(f'fill="{th.bg}"/>', 'fill="none"/>', 1)
    under = None if backdrop is None else (backdrop, colors.pick(*BACKDROP_COLORS))
    return scene.png(
        picked, th.bg, RASTER_SCALE, tone, palette=palette, overlay=overlay, shade=shade,
        under=under
    )


def _backdrop_markup(scene: Scene, colors: "_Colors", backdrop: Any) -> str:
    """The SVG of `backdrop`, from `_core.draw_backdrop()` at `RASTER_SCALE`, behind `scene`: a
    mask, filled in the theme's color of `BACKDROP_COLORS`, so that one image serves both themes
    of the automatic one."""
    x, y, w, h = scene.raster_box(RASTER_SCALE)
    box = f'x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}"'
    mask = backdrop.png()
    # Named after its pixels, so that two plots on a page can't take each other's
    mask_id = "ec-backdrop-" + hashlib.sha1(mask).hexdigest()[:10]
    image = f'<image {box} preserveAspectRatio="none" href="{_png_href(mask)}"/>'
    return (
        f'<g class="ec-backdrop"><mask id="{mask_id}">{image}</mask>'
        f'<rect {box} fill="{colors.pick(*BACKDROP_COLORS)}" mask="url(#{mask_id})"/></g>'
    )


def _png_href(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def _raster_layers(
    scene: Scene, colors: "_Colors", scale: float = 2.0, tone: str = "log", shade: bool = False
) -> Tuple[str, str]:
    """`scene`'s edges and nodes drawn as images (see `Scene.png()`), in the colors of `colors`'s
    theme, the nodes shaded with `shade`: SVG elements to draw in their place, the edges' layer
    and the nodes'.

    Edges of one color are a mask, filled with that color, so that one image serves both themes
    of the automatic one. Edges of more colors, and the nodes, are an image in the theme's
    colors. In the automatic theme they are an image in each theme's (or one, if the two come
    out the same), and the theme's variables show the one that the page's color scheme picks.
    Every image is indexed, in at most 256 colors."""
    x, y, w, h = scene.raster_box(scale)
    box = f'x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}"'
    place = f'{box} preserveAspectRatio="none"'

    def image(png: bytes, style: str = "") -> str:
        return f'<image {place}{style} href="{_png_href(png)}"/>'

    def themed(edges: bool) -> List[str]:
        layer = {
            "scale": scale,
            "tone": tone,
            "edges": edges,
            "nodes": not edges,
            "palette": True,
            "shade": shade,
        }
        if not colors.auto:
            return [image(scene.png([colors.pick(*pair) for pair in scene.colors], **layer))]
        light = scene.png([lt for lt, _ in scene.colors], **layer)
        dark = scene.png([dk for _, dk in scene.colors], **layer)
        if light == dark:
            return [image(light)]
        return [
            image(light, f' style="display:{colors.pick("inline", "none")}"'),
            image(dark, f' style="display:{colors.pick("none", "inline")}"'),
        ]

    edges = []
    tint = scene.edge_tint
    if tint is not None:
        mask = scene.edge_mask(scale, tone)
        # Named after its pixels, so that two plots on a page can't take each other's
        mask_id = "ec-edges-" + hashlib.sha1(mask).hexdigest()[:10]
        edges.append(f'<mask id="{mask_id}">{image(mask)}</mask>')
        edges.append(
            f'<rect {box} fill="{colors.pick(*scene.colors[tint])}" mask="url(#{mask_id})"/>'
        )
    elif scene.edge_count:
        edges = themed(edges=True)
    return "\n".join(edges), "\n".join(themed(edges=False))


# ---------------------------------------------------------------------------
# HTML wrapper with JS hover tooltips
# ---------------------------------------------------------------------------

_tooltip_counter = 0


def _generate_html_wrapper(
    svg_str: str,
    theme: Theme,
    width: int,
    height: int,
    edge_tip_table: Optional[str] = None,
    tips: bool = True,
    hover: str = "[data-node],[data-edge],[data-e]",
) -> str:
    """The SVG in a page fragment that shows tooltips on hover. Elements carry theirs in
    `data-attrs`, or for edges with a `data-e` row number, in `edge_tip_table` (see
    `edgecase._core.tooltip_table()`). `hover` selects the elements with tooltips, a plot's
    nodes and edges unless given. Without `tips`, the fragment only places the SVG."""
    # Centered in the page or cell, and scaled down (keeping its shape) where it is wider than that.
    # Quarto puts no space around cell outputs, so the margin keeps the plot off the code and text
    # around it (margin rather than padding, since the tooltip is placed from the SVG's corner)
    placed = f"""<div class="ec-plot" style="position:relative;width:fit-content;max-width:100%;margin:1em auto">
<style>.ec-plot > svg {{ display:block; max-width:100%; height:auto; }}</style>
{svg_str}
"""
    if not tips:
        return placed + "</div>"
    global _tooltip_counter
    _tooltip_counter += 1
    tip_id = f"ec-tooltip-{_tooltip_counter}"
    table_script = (
        f'<script type="application/json" class="ec-edge-tips">{edge_tip_table}</script>\n'
        if edge_tip_table is not None
        else ""
    )
    return f"""{placed}<div id="{tip_id}" style="
  display:none;position:absolute;padding:6px 10px;border-radius:6px;
  font-family:{FONT_FAMILY};font-size:12px;pointer-events:none;
  background:{theme.tooltip_bg};color:{theme.tooltip_fg};
  box-shadow:0 2px 8px rgba(0,0,0,0.18);max-width:min(260px,100%);box-sizing:border-box;
  z-index:999;line-height:1.4;overflow-wrap:anywhere;
"></div>
{table_script}<script>
(function(){{
  var cell=document.currentScript.parentElement;
  var tip=cell.querySelector('#{tip_id}');
  var svg=cell.querySelector('svg');
  if(!svg||!tip) return;
  var table=cell.querySelector('script.ec-edge-tips');
  try{{table=table&&JSON.parse(table.textContent)}}catch(e){{table=null}}
  // Next to the pointer but inside the plot (flipped to the pointer's left near the right edge),
  // since anything past its edges is clipped, and scrolls, in a notebook or Quarto cell
  function place(ev){{
    var r=svg.getBoundingClientRect();
    var x=ev.clientX-r.left+12,y=ev.clientY-r.top-10;
    if(x+tip.offsetWidth>r.width) x=ev.clientX-r.left-12-tip.offsetWidth;
    tip.style.left=Math.max(0,Math.min(x,r.width-tip.offsetWidth))+'px';
    tip.style.top=Math.max(0,Math.min(y,r.height-tip.offsetHeight))+'px';
  }}
  // An edge's row of the table, a column a key, or else the element's own data-attrs
  function attrsOf(el){{
    var i=el.getAttribute('data-e');
    if(i!==null){{
      if(!table) return null;
      var d={{}};
      for(var j=0;j<table.k.length;j++){{
        var v=table.c[j][i];
        if(v!==undefined) d[table.k[j]]=v;
      }}
      return d;
    }}
    var raw=el.getAttribute('data-attrs');
    if(!raw) return null;
    try{{return JSON.parse(raw)}}catch(e){{return null}}
  }}
  function show(el,ev){{
    var d=attrsOf(el);
    if(!d) return;
    var h='';
    for(var k in d){{
      var v=d[k];
      if(Array.isArray(v)) v=v.join(', ');
      h+='<div><b>'+k+'</b>: '+v+'</div>';
    }}
    if(!h) return;
    tip.innerHTML=h;tip.style.display='block';
    place(ev);
  }}
  // The element with a tooltip under the pointer: a node, an edge's hit area, or an edge drawn
  // (whose arrowhead is a part of it)
  function hovered(ev){{
    return ev.target.closest('{hover}');
  }}
  svg.addEventListener('mouseover',function(ev){{
    var t=hovered(ev);
    if(t) show(t,ev);
  }});
  svg.addEventListener('mousemove',function(ev){{
    if(tip.style.display==='block') place(ev);
  }});
  svg.addEventListener('mouseout',function(ev){{
    if(hovered(ev)) tip.style.display='none';
  }});
}})();
</script>
</div>"""


# ---------------------------------------------------------------------------
# Interactive traversal visualization
# ---------------------------------------------------------------------------

_traversal_counter = 0


def _infer_tree_edges(
    visit_order: List[str],
    adjacency: Dict[str, List[str]],
    earliest: bool = False,
) -> List[Tuple[str, str]]:
    """Infer tree edges from a visit order.

    For each node after the first, the tree edge connects it to an already-visited neighbor:
    the one that appears latest in visit_order (the DFS parent), or with `earliest=True` the one
    that appears first (the BFS parent, since BFS discovers a node from the earliest-visited
    neighbor it has). `adjacency` maps each node to its possible parents (its neighbors, or its
    predecessors on a directed graph).
    """
    order_idx = {nid: i for i, nid in enumerate(visit_order)}
    tree_edges: List[Tuple[str, str]] = []
    visited_set: set = set()
    for i, nid in enumerate(visit_order):
        if i == 0:
            visited_set.add(nid)
            continue
        best_parent: Optional[str] = None
        best_pos = -1
        for nb in adjacency.get(nid, []):
            if nb in visited_set:
                pos = order_idx.get(nb, -1)
                if best_parent is None or (pos < best_pos if earliest else pos > best_pos):
                    best_pos = pos
                    best_parent = nb
        if best_parent is not None:
            tree_edges.append((best_parent, nid))
        visited_set.add(nid)
    return tree_edges


# The players' frames carry only what changed since the frame before, under "~": for each field
# that changed, `["=", value]` (the whole value), `["+", items]` (items appended to a list),
# `["s", added, removed]` (a set, edges by their two ends) or `["d", entries]` (keys set in a
# dict). The page rebuilds the whole values once, with `_UNPACK_FRAMES_JS`, so that the frames
# grow with what each step changes rather than with the graph at every step. `fields` names the
# fields at the top of a frame (`""`) and in its sub-objects (such as `"traverse"`).
_UNPACK_FRAMES_JS = r"""function unpackFrames(F,fields){
    var last={};
    function key(x){ return typeof x==='string'?x:x.join('\0'); }
    F.forEach(function(s){
      for(var at in fields){
        var o=at?s[at]:s;
        if(!o) continue;
        var d=o['~']||{};
        delete o['~'];
        fields[at].forEach(function(f){
          var op=d[f],k=at+'.'+f,v=last[k];
          if(op){
            if(op[0]==='=') v=op[1];
            else if(op[0]==='+') v=v.concat(op[1]);
            else if(op[0]==='d') v=Object.assign({},v,op[1]);
            else {
              var out=new Set(op[2].map(key));
              v=v.filter(function(x){ return !out.has(key(x)); }).concat(op[1]);
            }
          }
          o[f]=last[k]=v;
        });
      }
    });
  }"""

_VISIT_FIELDS = ["visited", "frontier", "tree_edges", "step_labels"]
_STEP_FIELDS = {"": ["nodes", "edges"], "traverse": _VISIT_FIELDS}
_TRAVERSAL_FIELDS = {"": _VISIT_FIELDS}


def _unpack_frames(frames: List[Dict[str, Any]], fields: Dict[str, List[str]]) -> List[Dict]:
    """Rebuild the players' frames as `_UNPACK_FRAMES_JS` does in the page (for the tests)."""
    import copy

    frames = copy.deepcopy(frames)
    last: Dict[str, Any] = {}

    def key(x):
        return x if isinstance(x, str) else tuple(x)

    for s in frames:
        for at, names in fields.items():
            o = s.get(at) if at else s
            if not o:
                continue
            d = o.pop("~", {})
            for f in names:
                op, k = d.get(f), f"{at}.{f}"
                v = last.get(k)
                if op:
                    if op[0] == "=":
                        v = op[1]
                    elif op[0] == "+":
                        v = v + op[1]
                    elif op[0] == "d":
                        v = {**v, **op[1]}
                    else:
                        out = {key(x) for x in op[2]}
                        v = [x for x in v if key(x) not in out] + op[1]
                o[f] = last[k] = v
    return frames


def _visit_frames(
    visit_order: List[str],
    tree_edge_for: Dict[str, Tuple[str, str]],
    adjacency: Dict[str, List[str]],
    frontier: Sequence[str] = (),
) -> Iterator[Tuple[str, Optional[List[str]], Dict[str, list]]]:
    """For each node of a visit order: the node, the tree edge reaching it (or None) and what
    the visit changes (as `"~"` ops, see `_UNPACK_FRAMES_JS`): the visited nodes, in visit order,
    and their numbers from 1; the frontier, the unvisited neighbors of every node visited so far;
    and the tree edges so far. The first visit's ops are relative to a traversal with nothing
    visited and `frontier` on the frontier."""
    visited: set = set()
    frontier = set(frontier)
    for i, nid in enumerate(visit_order):
        ops: Dict[str, list] = {"step_labels": ["d", {nid: i + 1}]}
        if nid not in visited:
            visited.add(nid)
            ops["visited"] = ["+", [nid]]
        added = []
        for nb in dict.fromkeys(adjacency.get(nid, [])):
            if nb not in visited and nb not in frontier:
                added.append(nb)
        removed = [nid] if nid in frontier else []
        frontier.difference_update(removed)
        frontier.update(added)
        if added or removed:
            ops["frontier"] = ["s", added, removed]
        edge = None
        if nid in tree_edge_for:
            edge = list(tree_edge_for[nid])
            ops["tree_edges"] = ["+", [edge]]
        yield nid, edge, ops


def _build_traversal_steps(
    visit_order: List[str],
    tree_edges: List[Tuple[str, str]],
    adjacency: Dict[str, List[str]],
) -> List[Dict[str, Any]]:
    """Precompute traversal step data for the JS state machine, each frame with what changed
    since the one before (see `_UNPACK_FRAMES_JS`)."""
    tree_edge_for_node: Dict[str, Tuple[str, str]] = {}
    for src, tgt in tree_edges:
        tree_edge_for_node[tgt] = (src, tgt)

    # Step 0: all unvisited, start node is frontier
    steps: List[Dict[str, Any]] = [
        {
            "current": None,
            "current_edge": None,
            "~": {
                "visited": ["=", []],
                "frontier": ["=", [visit_order[0]] if visit_order else []],
                "tree_edges": ["=", []],
                "step_labels": ["=", {}],
            },
        }
    ]
    start = steps[0]["~"]["frontier"][1]
    for nid, edge, ops in _visit_frames(visit_order, tree_edge_for_node, adjacency, start):
        steps.append({"current": nid, "current_edge": edge, "~": ops})
    return steps


def _sanitize_svg_id(nid: str) -> str:
    """Make a node ID safe for use in SVG id attributes."""
    safe = ""
    for c in str(nid):
        safe += c if c.isalnum() or c in "-_" else "_"
    if safe and safe[0].isdigit():
        safe = "n" + safe
    return safe or "node"


def _graph_edges(graph) -> Tuple[List[Tuple[str, str]], Dict[str, List[str]]]:
    """The graph's edges as the traversal players draw them, by node ID: one for each pair of nodes
    (each way round, on directed graphs), the way the first of them goes; and each node's neighbors
    (its successors, on directed graphs)."""
    is_directed = graph.is_directed()
    node_ids = list(graph.get_node_ids(limit=None))
    edges: List[Tuple[str, str]] = []
    seen: set = set()
    adjacency: Dict[str, List[str]] = {str(nid): [] for nid in node_ids}
    for nid in node_ids:
        try:
            neighbors = graph.get_neighbors(nid)
        except Exception:
            continue
        for nb in neighbors:
            if is_directed:
                key = (str(nid), str(nb))
            else:
                key = tuple(sorted([str(nid), str(nb)]))
            if key not in seen:
                seen.add(key)
                edges.append((str(nid), str(nb)))
            adjacency.setdefault(str(nid), []).append(str(nb))
            if not is_directed:
                adjacency.setdefault(str(nb), []).append(str(nid))

    # Deduplicate adjacency lists
    for k in adjacency:
        adjacency[k] = list(dict.fromkeys(adjacency[k]))
    return edges, adjacency


def _traversal_frames(
    graph, visit_order: list, tree_edges: Optional[list] = None, algorithm: str = ""
) -> Tuple[List[Tuple[str, str]], List[str], List[Dict[str, Any]]]:
    """The frames of `plot_traversal()`'s player, packed, with the edges it draws and the visit
    order, by node ID."""
    is_directed = graph.is_directed()
    edges, adjacency = _graph_edges(graph)
    visit_order_str = [str(v) for v in visit_order]

    # --- Infer tree edges if not provided ---
    if tree_edges is None:
        # A node's tree parent reaches it by an edge, so on directed graphs look at the node's
        # predecessors (the adjacency lists hold successors only)
        parent_candidates = adjacency
        if is_directed:
            parent_candidates = {nid: [] for nid in adjacency}
            for src, targets in adjacency.items():
                for tgt in targets:
                    parent_candidates.setdefault(tgt, []).append(src)
        is_bfs = algorithm.strip().upper().startswith("BFS")
        tree_edges_str = _infer_tree_edges(visit_order_str, parent_candidates, earliest=is_bfs)
    else:
        tree_edges_str = [(str(s), str(t)) for s, t in tree_edges]

    steps = _build_traversal_steps(visit_order_str, tree_edges_str, adjacency)
    return edges, visit_order_str, steps


def render_traversal(
    graph,
    visit_order: List[str],
    tree_edges: Optional[List[Tuple[str, str]]] = None,
    algorithm: str = "",
    layout: str = "force",
    theme: Optional[str] = None,
    width: int = 700,
    height: int = 500,
    node_size: float = 18.0,
    edge_width: float = 1.5,
    node_overlap: Union[str, float] = "remove",
    show_labels: bool = True,
    output: Optional[str] = None,
    seed: Optional[int] = None,
) -> "StepPlayer":
    """Render an interactive traversal StepPlayer with a step-through slider."""
    global _traversal_counter
    _traversal_counter += 1
    uid = f"tv{_traversal_counter}"

    _check_style(layout, theme, stored_ok=True)
    colors = _Colors(theme)
    th = colors.theme

    # --- Theme-dependent traversal colors ---
    unvisited_fill = colors.pick("#d1d5db", "#4b5563")
    frontier_fill = colors.pick("#93c5fd", "#60a5fa")
    current_fill = colors.pick("#2563eb", "#3b82f6")
    accent = colors.pick("#2563eb", "#60a5fa")
    tree_edge_color = colors.pick("#2563eb", "#60a5fa")
    current_edge_color = colors.pick("#1d4ed8", "#93c5fd")
    nontree_visited_edge = colors.pick("#cbd5e1", "#64748b")
    unvisited_edge_opacity = colors.pick(0.2, 0.35)

    # --- Extract graph data (same pattern as render_plot) ---
    node_ids = list(graph.get_node_ids(limit=None))
    str_ids = [str(nid) for nid in node_ids]

    n = len(node_ids)
    if edge_width == 1.5:
        edge_width = max(0.5, 3.0 - n * 0.06) if n < 40 else max(0.5, 1.5 - (n - 40) * 0.002)
    edge_width = max(edge_width, 0.5)

    node_data: Dict[str, Dict] = {}
    for nid in node_ids:
        obj = graph.get_node(nid)
        attrs = dict(obj.attributes) if obj and obj.attributes else {}
        node_data[str(nid)] = attrs

    is_directed = graph.is_directed()
    edges, visit_order_str, steps = _traversal_frames(graph, visit_order, tree_edges, algorithm)

    # --- Layout ---
    if layout == "circular":
        positions = _circular_layout(str_ids, float(width), float(height), edges=edges)
    elif layout == "random":
        positions = _random_layout(str_ids, float(width), float(height), seed=seed)
    elif layout not in LAYOUTS:
        positions, _ = _stored_layout(graph, node_ids, layout, float(width), float(height), dim=2)
    else:
        positions = _force_directed_layout(str_ids, edges, float(width), float(height), seed=seed)

    # --- Color map (for visited state) ---
    color_map: Dict[str, str] = {}
    for nid in str_ids:
        color_map[nid] = DEFAULT_NODE_COLOR

    radii = {nid: node_size for nid in str_ids}

    # --- Overlap removal (force/random layout) ---
    if node_overlap != "allow" and layout not in ("circular",) and len(str_ids) >= 2:
        overlap_pad = float(node_overlap) if isinstance(node_overlap, (int, float)) else 2.0
        positions = _remove_overlaps(positions, radii, padding=overlap_pad, seed=seed)

    # --- Compute viewBox ---
    # Nodes show their labels, or their IDs if they have none
    label_map = {}
    if show_labels:
        for nid in node_ids:
            obj = graph.get_node(nid)
            label_map[str(nid)] = str(obj.label) if obj and obj.label else str(nid)
    vb = _compute_viewbox(
        positions,
        radii,
        labels=label_map if show_labels else None,
        label_space=20 if show_labels else 0,
        frame=(width, height),
    )
    vb_str = f"{vb[0]:.1f} {vb[1]:.1f} {vb[2]:.1f} {vb[3]:.1f}"

    # --- Build SVG ---
    svg_parts: List[str] = []
    svg_parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" '
        f'viewBox="{vb_str}" '
        f'id="{uid}-svg" '
        f'style="font-family: {FONT_FAMILY};">'
    )
    svg_parts.append(
        f'<rect x="{vb[0]:.1f}" y="{vb[1]:.1f}" '
        f'width="{vb[2]:.1f}" height="{vb[3]:.1f}" fill="{th.bg}"/>'
    )

    # Defs for glow filter
    svg_parts.append(
        '<defs><filter id="blur-glow"><feGaussianBlur stdDeviation="3" result="b"/>'
        '<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>'
        "</filter></defs>"
    )

    # Build edge-key to index mapping for JS
    edge_keys: List[str] = []

    # Compute fan-out bows for parallel / reciprocal edges
    trav_bows, trav_loop_sizes = _compute_edge_fans(edges)

    # Edges first (painter's algorithm)
    for ei, (src, tgt) in enumerate(edges):
        if src not in positions or tgt not in positions:
            continue
        x1, y1 = positions[src]
        x2, y2 = positions[tgt]
        r_src = radii.get(src, node_size)
        r_dst = radii.get(tgt, node_size)
        s_src = _sanitize_svg_id(src)
        s_tgt = _sanitize_svg_id(tgt)
        ek = f"{s_src}-{s_tgt}"
        edge_keys.append(f"{src}\t{tgt}")

        bow = trav_bows[ei]

        grp = (
            f'<g id="{uid}-eg-{ek}" opacity="{unvisited_edge_opacity}" '
            f'style="transition: opacity 0.3s ease">'
        )

        if src == tgt:
            lr = r_src * 1.2 * trav_loop_sizes[ei]
            cx_arc = x1
            cy_arc = y1 - r_src - lr
            angle = 0.45
            lsx = x1 + r_src * math.sin(-angle)
            lsy = y1 - r_src * math.cos(-angle)
            lex = x1 + r_src * math.sin(angle)
            ley = y1 - r_src * math.cos(angle)
            cp_h = lr * 1.6
            c1x = lsx - cp_h * 0.3
            c1y = lsy - cp_h
            c2x = cx_arc - lr
            c2y = cy_arc
            c3x = cx_arc + lr
            c3y = cy_arc
            c4x = lex + cp_h * 0.3
            c4y = ley - cp_h
            path_d = (
                f"M {lsx:.1f} {lsy:.1f} "
                f"C {c1x:.1f} {c1y:.1f} {c2x:.1f} {c2y:.1f} {cx_arc:.1f} {cy_arc - lr * 0.2:.1f} "
                f"C {c3x:.1f} {c3y:.1f} {c4x:.1f} {c4y:.1f} {lex:.1f} {ley:.1f}"
            )
            grp += (
                f'<path id="{uid}-el-{ek}" d="{path_d}" '
                f'fill="none" stroke="{th.edge_color}" stroke-width="{edge_width}" '
                f'stroke-linecap="round" '
                f'style="transition: stroke 0.3s ease, stroke-width 0.3s ease, '
                f'stroke-dasharray 0.3s ease"/>'
            )
            if is_directed:
                tan_x = lex - c4x
                tan_y = ley - c4y
                t_len = math.sqrt(tan_x * tan_x + tan_y * tan_y)
                if t_len > 1e-6:
                    tux, tuy = tan_x / t_len, tan_y / t_len
                    arrow_scale = max(edge_width / 1.2, 0.6)
                    head_len = 8.0 * arrow_scale
                    head_wid = 5.0 * arrow_scale
                    abx = lex - tux * head_len
                    aby = ley - tuy * head_len
                    ppx, ppy = -tuy, tux
                    p1x = abx + ppx * head_wid / 2
                    p1y = aby + ppy * head_wid / 2
                    p2x = abx - ppx * head_wid / 2
                    p2y = aby - ppy * head_wid / 2
                    grp += (
                        f'<polygon id="{uid}-ea-{ek}" '
                        f'points="{lex:.1f},{ley:.1f} {p1x:.1f},{p1y:.1f} {p2x:.1f},{p2y:.1f}" '
                        f'fill="{th.edge_color}" '
                        f'style="transition: fill 0.3s ease"/>'
                    )

        elif abs(bow) > 1e-6:
            dx = x2 - x1
            dy = y2 - y1
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < 1e-6:
                grp += "</g>"
                svg_parts.append(grp)
                continue
            cux, cuy = dx / dist, dy / dist
            cpx, cpy = -cuy, cux
            mx = (x1 + x2) / 2 + cpx * dist * bow
            my = (y1 + y2) / 2 + cpy * dist * bow
            cdx_s = mx - x1
            cdy_s = my - y1
            cd_s = math.sqrt(cdx_s * cdx_s + cdy_s * cdy_s)
            csx = x1 + (cdx_s / cd_s) * r_src if cd_s > 1e-6 else x1
            csy = y1 + (cdy_s / cd_s) * r_src if cd_s > 1e-6 else y1
            tan_ex = x2 - mx
            tan_ey = y2 - my
            tan_e_len = math.sqrt(tan_ex * tan_ex + tan_ey * tan_ey)
            cex = x2 - (tan_ex / tan_e_len) * r_dst if tan_e_len > 1e-6 else x2
            cey = y2 - (tan_ey / tan_e_len) * r_dst if tan_e_len > 1e-6 else y2
            grp += (
                f'<path id="{uid}-el-{ek}" '
                f'd="M {csx:.1f} {csy:.1f} Q {mx:.1f} {my:.1f} {cex:.1f} {cey:.1f}" '
                f'fill="none" stroke="{th.edge_color}" stroke-width="{edge_width}" '
                f'stroke-linecap="round" '
                f'style="transition: stroke 0.3s ease, stroke-width 0.3s ease, '
                f'stroke-dasharray 0.3s ease"/>'
            )
            if is_directed:
                atx = 2 * (cex - mx)
                aty = 2 * (cey - my)
                at_len = math.sqrt(atx * atx + aty * aty)
                if at_len > 1e-6:
                    atux, atuy = atx / at_len, aty / at_len
                    arrow_scale = max(edge_width / 1.2, 0.6)
                    head_len = 8.0 * arrow_scale
                    head_wid = 5.0 * arrow_scale
                    abx = cex - atux * head_len
                    aby = cey - atuy * head_len
                    ppx, ppy = -atuy, atux
                    p1x = abx + ppx * head_wid / 2
                    p1y = aby + ppy * head_wid / 2
                    p2x = abx - ppx * head_wid / 2
                    p2y = aby - ppy * head_wid / 2
                    grp += (
                        f'<polygon id="{uid}-ea-{ek}" '
                        f'points="{cex:.1f},{cey:.1f} {p1x:.1f},{p1y:.1f} {p2x:.1f},{p2y:.1f}" '
                        f'fill="{th.edge_color}" '
                        f'style="transition: fill 0.3s ease"/>'
                    )

        else:
            dx = x2 - x1
            dy = y2 - y1
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < 1e-6:
                grp += "</g>"
                svg_parts.append(grp)
                continue
            ux, uy = dx / dist, dy / dist
            sx = x1 + ux * r_src
            sy = y1 + uy * r_src
            ex = x2 - ux * r_dst
            ey = y2 - uy * r_dst
            arrow_scale = max(edge_width / 1.2, 0.6)
            head_len = 8.0 * arrow_scale
            head_wid = 5.0 * arrow_scale
            ex_line, ey_line = ex, ey
            if is_directed:
                ex_line = ex - ux * head_len
                ey_line = ey - uy * head_len
            grp += (
                f'<line id="{uid}-el-{ek}" '
                f'x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex_line:.1f}" y2="{ey_line:.1f}" '
                f'stroke="{th.edge_color}" stroke-width="{edge_width}" '
                f'stroke-linecap="round" '
                f'style="transition: stroke 0.3s ease, stroke-width 0.3s ease, '
                f'stroke-dasharray 0.3s ease"/>'
            )
            if is_directed:
                bx = ex - ux * head_len
                by = ey - uy * head_len
                px, py = -uy, ux
                p1x, p1y = bx + px * head_wid / 2, by + py * head_wid / 2
                p2x, p2y = bx - px * head_wid / 2, by - py * head_wid / 2
                grp += (
                    f'<polygon id="{uid}-ea-{ek}" '
                    f'points="{ex:.1f},{ey:.1f} {p1x:.1f},{p1y:.1f} {p2x:.1f},{p2y:.1f}" '
                    f'fill="{th.edge_color}" '
                    f'style="transition: fill 0.3s ease"/>'
                )

        grp += "</g>"
        svg_parts.append(grp)

    # Node groups
    node_safe_ids: Dict[str, str] = {}
    for nid in str_ids:
        if nid not in positions:
            continue
        x, y = positions[nid]
        r = radii.get(nid, node_size)
        fill = color_map.get(nid, DEFAULT_NODE_COLOR)
        s_nid = _sanitize_svg_id(nid)
        node_safe_ids[nid] = s_nid
        border = _darken(fill, 0.3)

        svg_parts.append(f'<g id="{uid}-ng-{s_nid}">')

        # Glow circle (for current state)
        svg_parts.append(
            f'<circle id="{uid}-gw-{s_nid}" cx="{x:.1f}" cy="{y:.1f}" '
            f'r="{r + 8:.1f}" fill="none" stroke="{accent}" stroke-width="4" '
            f'opacity="0" filter="url(#blur-glow)" '
            f'style="transition: opacity 0.3s ease"/>'
        )

        # Ring circle (for frontier state)
        svg_parts.append(
            f'<circle id="{uid}-rg-{s_nid}" cx="{x:.1f}" cy="{y:.1f}" '
            f'r="{r + 4:.1f}" fill="none" stroke="{accent}" stroke-width="2" '
            f'stroke-dasharray="4 3" opacity="0" '
            f'style="transition: opacity 0.3s ease"/>'
        )

        # Main fill circle
        svg_parts.append(
            f'<circle id="{uid}-fl-{s_nid}" cx="{x:.1f}" cy="{y:.1f}" '
            f'r="{r:.1f}" fill="{unvisited_fill}" stroke="{border}" '
            f'stroke-width="1.5" stroke-opacity="0.3" opacity="0.4" '
            f'style="transition: fill 0.3s ease, opacity 0.3s ease;"/>'
        )

        # Step number text (inside node)
        step_font = max(8, r * 0.7)
        svg_parts.append(
            f'<text id="{uid}-sn-{s_nid}" x="{x:.1f}" y="{y + step_font * 0.35:.1f}" '
            f'text-anchor="middle" font-family="{FONT_FAMILY}" '
            f'font-size="{step_font:.1f}" font-weight="bold" '
            f'fill="white" opacity="0" pointer-events="none" '
            f'style="transition: opacity 0.2s ease"></text>'
        )

        svg_parts.append("</g>")

    # Labels (outside node groups, on top)
    if show_labels:
        font_size = max(8, min(13, node_size * 0.7))
        for nid in str_ids:
            if nid not in positions:
                continue
            x, y = positions[nid]
            r = radii.get(nid, node_size)
            s_nid = _sanitize_svg_id(nid)
            svg_parts.append(
                f'<text id="{uid}-lb-{s_nid}" x="{x:.1f}" '
                f'y="{y + r + font_size + 2:.1f}" '
                f'text-anchor="middle" font-family="{FONT_FAMILY}" '
                f'font-size="{font_size:.1f}" fill="{th.label_color}" '
                f'opacity="0.3" pointer-events="none" '
                f'style="transition: opacity 0.3s ease">'
                f"{html_mod.escape(label_map[nid])}</text>"
            )

    svg_parts.append("</svg>")
    svg_str = "\n".join(svg_parts)

    # --- Build interactive HTML wrapper ---
    html_str = _generate_traversal_html_wrapper(
        svg_str,
        th,
        uid,
        steps,
        visit_order_str,
        str_ids,
        edges,
        edge_keys,
        node_safe_ids,
        color_map,
        algorithm,
        colors,
        is_directed,
        unvisited_fill,
        frontier_fill,
        current_fill,
        accent,
        tree_edge_color,
        current_edge_color,
        nontree_visited_edge,
        unvisited_edge_opacity,
        edge_width,
        width,
    )

    return colors.finish(svg_str, html_str, output)


def _panel_style(th: Theme, colors: _Colors) -> str:
    """CSS for a player's outer box: a card in the theme's colors, like `render_steps()`'s."""
    border = colors.pick("#d0d7de", "#30363d")
    return (
        f"background:{th.bg};color:{th.label_color};color-scheme:{colors.scheme()};"
        f"border:1px solid {border};border-radius:8px;overflow:hidden"
    )


def _generate_traversal_html_wrapper(
    svg_str: str,
    th: Theme,
    uid: str,
    steps: List[Dict[str, Any]],
    visit_order: List[str],
    str_ids: List[str],
    edges: List[Tuple[str, str]],
    edge_keys: List[str],
    node_safe_ids: Dict[str, str],
    color_map: Dict[str, str],
    algorithm: str,
    colors: _Colors,
    is_directed: bool,
    unvisited_fill: str,
    frontier_fill: str,
    current_fill: str,
    accent: str,
    tree_edge_color: str,
    current_edge_color: str,
    nontree_visited_edge: str,
    unvisited_edge_opacity: float,
    edge_width: float,
    svg_width: int,
) -> str:
    """Generate the full HTML with controls and JS for traversal."""
    n_steps = len(visit_order)
    algo_label = f"{algorithm} traversal — " if algorithm else "Traversal — "
    algo_label += f"{n_steps} nodes"

    # Serialize step data to JSON
    steps_json = json.dumps(steps)

    # Build node color map for JS (original colors for visited state)
    node_colors_json = json.dumps(color_map)

    # Build safe-ID mapping for JS
    safe_ids_json = json.dumps(node_safe_ids)

    # Build edge key list for JS: tab-separated "src\ttgt"
    edge_keys_json = json.dumps(edge_keys)

    # Sanitized edge key map for getElementById
    edge_safe_keys: Dict[str, str] = {}
    for ek in edge_keys:
        src, tgt = ek.split("\t")
        edge_safe_keys[ek] = f"{_sanitize_svg_id(src)}-{_sanitize_svg_id(tgt)}"
    edge_safe_json = json.dumps(edge_safe_keys)

    btn_bg = colors.pick("#e5e7eb", "#374151")
    btn_fg = colors.pick("#374151", "#e5e7eb")
    ctrl_accent = accent

    # The controls sit on the theme's background, not the page's, which can be dark under a light
    # theme (or vice versa) and leave the text unreadable. `color-scheme` does the same for the
    # browser-drawn parts (the slider's track and the speed menu)
    return f"""<div class="ec-plot" style="width:fit-content;max-width:min({svg_width}px,100%);margin:1em auto;font-family:{FONT_FAMILY};
  {_panel_style(th, colors)}">
<style>.ec-plot > svg {{ display:block; max-width:100%; height:auto; }}</style>
{svg_str}
<div style="display:flex;align-items:center;gap:8px;padding:8px 10px;
  font-family:{FONT_FAMILY};font-size:13px;color:{th.label_color};">
  <button id="{uid}-play" title="Play / Pause" style="
    width:32px;height:32px;border:none;border-radius:6px;cursor:pointer;
    background:{btn_bg};color:{btn_fg};font-size:14px;
    display:flex;align-items:center;justify-content:center;
  ">&#9654;</button>
  <input id="{uid}-slider" type="range" min="0" max="{n_steps}"
    value="0" style="flex:1;accent-color:{ctrl_accent};"/>
  <span id="{uid}-counter" style="min-width:90px;text-align:center;
    font-variant-numeric:tabular-nums;">Step 0 / {n_steps}</span>
  <select id="{uid}-speed" style="
    border:1px solid {btn_bg};border-radius:4px;padding:2px 4px;
    background:transparent;color:{th.label_color};font-size:12px;">
    <option value="1200">Slow</option>
    <option value="600" selected>Normal</option>
    <option value="250">Fast</option>
    <option value="100">Very fast</option>
  </select>
</div>
<div style="font-size:11px;color:{th.label_color};opacity:0.7;padding:0 10px 8px;">
  {algo_label}
</div>
<script>
(function(){{
  var U='{uid}';
  var STEPS={steps_json};
  {_UNPACK_FRAMES_JS}
  unpackFrames(STEPS,{json.dumps(_TRAVERSAL_FIELDS)});
  var NCOLORS={node_colors_json};
  var SIDS={safe_ids_json};
  var EKS={edge_keys_json};
  var ESAFE={edge_safe_json};
  var svg=document.getElementById(U+'-svg');
  var slider=document.getElementById(U+'-slider');
  var counter=document.getElementById(U+'-counter');
  var playBtn=document.getElementById(U+'-play');
  var speedSel=document.getElementById(U+'-speed');
  if(!svg||!slider) return;
  var playing=false,timer=null,curStep=0;
  var N={n_steps};
  var EW={edge_width};
  var DIR={"true" if is_directed else "false"};
  var UF='{unvisited_fill}',FF='{frontier_fill}',CF='{current_fill}';
  var ACC='{accent}',TEC='{tree_edge_color}',CEC='{current_edge_color}';
  var NVE='{nontree_visited_edge}',EC='{th.edge_color}';
  var UEO='{unvisited_edge_opacity}';

  function el(id){{ return document.getElementById(id); }}

  function applyStep(k){{
    var s=STEPS[k];
    var visited=new Set(s.visited||[]);
    var frontier=new Set(s.frontier||[]);
    var cur=s.current;
    var labels=s.step_labels||{{}};

    var teSet=new Set();
    (s.tree_edges||[]).forEach(function(e){{
      teSet.add(e[0]+'\\t'+e[1]);
      teSet.add(e[1]+'\\t'+e[0]);
    }});
    var ceKey=s.current_edge?s.current_edge[0]+'\\t'+s.current_edge[1]:null;
    var ceKeyR=s.current_edge?s.current_edge[1]+'\\t'+s.current_edge[0]:null;

    for(var nid in SIDS){{
      var sid=SIDS[nid];
      var fl=el(U+'-fl-'+sid);
      var gw=el(U+'-gw-'+sid);
      var rg=el(U+'-rg-'+sid);
      var sn=el(U+'-sn-'+sid);
      var lb=el(U+'-lb-'+sid);
      if(!fl) continue;

      if(nid===cur){{
        fl.setAttribute('fill',CF);
        fl.setAttribute('opacity','1');
        fl.setAttribute('stroke-opacity','0.5');
        if(gw)gw.setAttribute('opacity','0.5');
        if(rg)rg.setAttribute('opacity','0');
        if(sn){{ sn.textContent=labels[nid]||''; sn.setAttribute('opacity','1'); }}
        if(lb)lb.setAttribute('opacity','0.9');
      }} else if(visited.has(nid)){{
        fl.setAttribute('fill',NCOLORS[nid]||'{DEFAULT_NODE_COLOR}');
        fl.setAttribute('opacity','1');
        fl.setAttribute('stroke-opacity','0.3');
        if(gw)gw.setAttribute('opacity','0');
        if(rg)rg.setAttribute('opacity','0');
        if(sn){{ sn.textContent=labels[nid]||''; sn.setAttribute('opacity','0.7'); }}
        if(lb)lb.setAttribute('opacity','0.8');
      }} else if(frontier.has(nid)){{
        fl.setAttribute('fill',FF);
        fl.setAttribute('opacity','0.7');
        fl.setAttribute('stroke-opacity','0.2');
        if(gw)gw.setAttribute('opacity','0');
        if(rg)rg.setAttribute('opacity','0.7');
        if(sn)sn.setAttribute('opacity','0');
        if(lb)lb.setAttribute('opacity','0.6');
      }} else {{
        fl.setAttribute('fill',UF);
        fl.setAttribute('opacity','0.4');
        fl.setAttribute('stroke-opacity','0.15');
        if(gw)gw.setAttribute('opacity','0');
        if(rg)rg.setAttribute('opacity','0');
        if(sn)sn.setAttribute('opacity','0');
        if(lb)lb.setAttribute('opacity','0.3');
      }}
    }}

    EKS.forEach(function(ek){{
      var sk=ESAFE[ek];
      var grp=el(U+'-eg-'+sk);
      var line=el(U+'-el-'+sk);
      var arrow=DIR?el(U+'-ea-'+sk):null;
      if(!line) return;
      var parts=ek.split('\\t');
      var isCur=(ek===ceKey||ek===ceKeyR);
      var isTree=teSet.has(ek);
      var bothVisited=visited.has(parts[0])&&visited.has(parts[1]);

      if(isCur){{
        if(grp)grp.setAttribute('opacity','1');
        line.setAttribute('stroke',CEC);
        line.setAttribute('stroke-width',''+(EW*3.5));
        line.setAttribute('stroke-dasharray','none');
        if(arrow)arrow.setAttribute('fill',CEC);
      }} else if(isTree){{
        if(grp)grp.setAttribute('opacity','0.7');
        line.setAttribute('stroke',TEC);
        line.setAttribute('stroke-width',''+(EW*2.5));
        line.setAttribute('stroke-dasharray','none');
        if(arrow)arrow.setAttribute('fill',TEC);
      }} else if(bothVisited){{
        if(grp)grp.setAttribute('opacity','0.25');
        line.setAttribute('stroke',NVE);
        line.setAttribute('stroke-width',''+EW);
        line.setAttribute('stroke-dasharray','4 2');
        if(arrow)arrow.setAttribute('fill',NVE);
      }} else {{
        if(grp)grp.setAttribute('opacity',''+UEO);
        line.setAttribute('stroke',EC);
        line.setAttribute('stroke-width',''+Math.max(0.5,EW*0.4));
        line.setAttribute('stroke-dasharray','none');
        if(arrow)arrow.setAttribute('fill',EC);
      }}
    }});

    counter.textContent='Step '+k+' / '+N;
  }}

  function advance(){{
    if(curStep>=N){{ clearInterval(timer); playing=false; playBtn.innerHTML='&#9654;'; return; }}
    curStep++;
    slider.value=curStep;
    applyStep(curStep);
  }}

  slider.addEventListener('input',function(e){{
    curStep=parseInt(e.target.value);
    applyStep(curStep);
  }});

  playBtn.addEventListener('click',function(){{
    if(playing){{ clearInterval(timer); playing=false; playBtn.innerHTML='&#9654;'; }}
    else {{
      if(curStep>=N){{ curStep=0; slider.value=0; applyStep(0); }}
      var d=parseInt(speedSel.value);
      timer=setInterval(advance,d);
      playing=true;
      playBtn.innerHTML='&#9646;&#9646;';
    }}
  }});

  speedSel.addEventListener('change',function(){{
    if(playing){{ clearInterval(timer); timer=setInterval(advance,parseInt(speedSel.value)); }}
  }});

  applyStep(0);
}})();
</script>
</div>"""


# ---------------------------------------------------------------------------
# Traversal-chain counter (unique IDs across multiple renders)
# ---------------------------------------------------------------------------

_chain_counter = 0


# ---------------------------------------------------------------------------
# TraversalRecorder — captures selection state at each step
# ---------------------------------------------------------------------------


class TraversalRecorder:
    """Records a sequence of selection/traversal operations on a graph.

    Each call to a `trav_*()` or `select_*()` method is delegated to the underlying graph, then the
    resulting selection (node IDs or edge IDs) is captured as a step. The recorded chain can be
    rendered as an interactive visualization with `plot()`.
    """

    _EDGE_OPS = frozenset({"trav_out_edge", "trav_in_edge", "trav_reverse_edge"})
    _NODE_OPS = frozenset(
        {
            "trav_out",
            "trav_in",
            "trav_both",
            "trav_out_until",
            "trav_in_until",
            "trav_out_node",
            "trav_in_node",
            "select_nodes",
            "select_nodes_by_id",
            "select_nodes_by_degree",
            "select_nodes_by_centrality",
            "select_nodes_in_neighborhood",
            "select_last_nodes_created",
            "invert_node_selection",
        }
    )
    _EDGE_SELECT_OPS = frozenset(
        {
            "select_edges",
            "select_edges_by_id",
            "select_edges_by_node",
            "select_last_edges_created",
            "invert_edge_selection",
        }
    )

    def __init__(self, graph) -> None:
        self._graph = graph
        self._steps: List[Dict[str, Any]] = []

    def _snapshot(self, op_name: str, op_args_str: str) -> None:
        if op_name in self._EDGE_OPS or op_name in self._EDGE_SELECT_OPS:
            sel_type = "edges"
            ids = list(self._graph.get_selected_edge_ids())
        else:
            sel_type = "nodes"
            ids = list(self._graph.get_selected_node_ids())
        self._steps.append(
            {
                "op": op_name,
                "op_display": f"{op_name}({op_args_str})" if op_args_str else f"{op_name}()",
                "selection_type": sel_type,
                "ids": ids,
            }
        )

    def _delegate(self, method_name: str, args_str: str, *args, **kwargs):
        getattr(self._graph, method_name)(*args, **kwargs)
        self._snapshot(method_name, args_str)
        return self

    # --- Node traversals ---
    def trav_out(self):
        return self._delegate("trav_out", "")

    def trav_in(self):
        return self._delegate("trav_in", "")

    def trav_both(self):
        return self._delegate("trav_both", "")

    def trav_out_until(
        self, conditions, max_steps=30, exclude_unmatched=True, add_to_selection=False
    ):
        return self._delegate(
            "trav_out_until",
            "...",
            conditions,
            max_steps=max_steps,
            exclude_unmatched=exclude_unmatched,
            add_to_selection=add_to_selection,
        )

    def trav_in_until(
        self, conditions, max_steps=30, exclude_unmatched=True, add_to_selection=False
    ):
        return self._delegate(
            "trav_in_until",
            "...",
            conditions,
            max_steps=max_steps,
            exclude_unmatched=exclude_unmatched,
            add_to_selection=add_to_selection,
        )

    # --- Edge traversals ---
    def trav_out_edge(self):
        return self._delegate("trav_out_edge", "")

    def trav_in_edge(self):
        return self._delegate("trav_in_edge", "")

    def trav_reverse_edge(self, add_to_selection=False):
        args = "add_to_selection=True" if add_to_selection else ""
        return self._delegate("trav_reverse_edge", args, add_to_selection=add_to_selection)

    # --- Edge-to-node traversals ---
    def trav_out_node(self):
        return self._delegate("trav_out_node", "")

    def trav_in_node(self):
        return self._delegate("trav_in_node", "")

    # --- Node selections ---
    def select_nodes(self, predicate):
        return self._delegate("select_nodes", "...", predicate)

    def select_nodes_by_id(self, node_ids):
        label = ", ".join(str(i) for i in node_ids[:5])
        if len(node_ids) > 5:
            label += ", ..."
        return self._delegate("select_nodes_by_id", label, node_ids)

    def select_nodes_by_degree(self, **kwargs):
        parts = [f"{k}={v}" for k, v in kwargs.items()]
        return self._delegate("select_nodes_by_degree", ", ".join(parts), **kwargs)

    def select_nodes_by_centrality(self, **kwargs):
        parts = [f"{k}={v!r}" for k, v in kwargs.items()]
        return self._delegate("select_nodes_by_centrality", ", ".join(parts), **kwargs)

    def select_nodes_in_neighborhood(self, nodes, k=1, mode="out"):
        return self._delegate("select_nodes_in_neighborhood", f"..., k={k}", nodes, k=k, mode=mode)

    # --- Edge selections ---
    def select_edges(self, predicate):
        return self._delegate("select_edges", "...", predicate)

    def select_edges_by_id(self, edge_ids):
        label = ", ".join(str(i) for i in edge_ids[:5])
        if len(edge_ids) > 5:
            label += ", ..."
        return self._delegate("select_edges_by_id", label, edge_ids)

    def select_edges_by_node(self, nodes):
        return self._delegate("select_edges_by_node", "...", nodes)

    # --- Deselection ---
    def deselect_nodes(self, node_ids):
        return self._delegate("deselect_nodes", "...", node_ids)

    def deselect_edges(self, edge_ids):
        return self._delegate("deselect_edges", "...", edge_ids)

    def clear_selection(self):
        return self._delegate("clear_selection", "")

    def invert_node_selection(self):
        return self._delegate("invert_node_selection", "")

    def invert_edge_selection(self):
        return self._delegate("invert_edge_selection", "")

    @property
    def steps(self) -> List[Dict[str, Any]]:
        return list(self._steps)

    def plot(
        self,
        layout: str = "force",
        theme: Optional[str] = None,
        width: int = 700,
        height: int = 500,
        node_size: float = 18.0,
        edge_width: float = 1.5,
        node_overlap: Union[str, float] = "remove",
        show_labels: bool = True,
        output: Optional[str] = None,
        seed: Optional[int] = None,
        backend: str = "auto",
        max_frames: int = 500,
    ) -> StepPlayer:
        """Replay the recorded chain, highlighting the selection after each step.

        The options are those of `Graph.plot_traversal()`. `backend="auto"` draws the player as
        SVG for a graph of at most 500 nodes and 3,000 edges, and with the viewer past either;
        `max_frames=` is the most frames the viewer shows.
        """
        from edgecase.player import play_chain

        return play_chain(
            self._graph,
            self._steps,
            backend=backend,
            max_frames=max_frames,
            layout=layout,
            theme=theme,
            width=width,
            height=height,
            node_size=node_size,
            edge_width=edge_width,
            node_overlap=node_overlap,
            show_labels=show_labels,
            output=output,
            seed=seed,
        )


# ---------------------------------------------------------------------------
# render_traversal_chain — interactive selection-chain visualization
# ---------------------------------------------------------------------------


def render_traversal_chain(
    graph,
    chain_steps: List[Dict[str, Any]],
    layout: str = "force",
    theme: Optional[str] = None,
    width: int = 700,
    height: int = 500,
    node_size: float = 18.0,
    edge_width: float = 1.5,
    node_overlap: Union[str, float] = "remove",
    show_labels: bool = True,
    output: Optional[str] = None,
    seed: Optional[int] = None,
) -> StepPlayer:
    """Render an interactive traversal-chain visualization.

    Each step in *chain_steps* is a dict with keys `op`, `op_display`, `selection_type` (`"nodes"`
    or `"edges"`), and `ids` (list of integer IDs).  The visualization shows the full graph and lets
    the user step through the chain, highlighting the selected nodes or edges at each step.
    """
    global _chain_counter
    _chain_counter += 1
    uid = f"tc{_chain_counter}"

    _check_style(layout, theme, stored_ok=True)
    colors = _Colors(theme)
    th = colors.theme

    # --- Theme colors ---
    unvisited_fill = colors.pick("#d1d5db", "#4b5563")
    accent = colors.pick("#2563eb", "#60a5fa")
    accent_light = colors.pick("#bfdbfe", "#93c5fd")
    prev_accent = colors.pick("#a5b4fc", "#818cf8")
    selected_edge_color = colors.pick("#2563eb", "#60a5fa")
    related_edge_color = colors.pick("#93c5fd", "#60a5fa")
    unvisited_edge_opacity = colors.pick(0.12, 0.25)

    # --- Extract graph data ---
    node_ids = list(graph.get_node_ids(limit=None))
    str_ids = [str(nid) for nid in node_ids]
    n = len(node_ids)

    if edge_width == 1.5:
        edge_width = max(0.5, 3.0 - n * 0.06) if n < 40 else max(0.5, 1.5 - (n - 40) * 0.002)
    edge_width = max(edge_width, 0.5)

    if node_size == 18.0:
        avg_spacing = math.sqrt(float(width * height) / max(n, 1))
        node_size = max(5.0, min(18.0, avg_spacing * 0.18))

    node_data: Dict[str, Dict] = {}
    for nid in node_ids:
        obj = graph.get_node(nid)
        attrs = dict(obj.attributes) if obj and obj.attributes else {}
        node_data[str(nid)] = attrs

    is_directed = graph.is_directed()
    edges, _ = _graph_edges(graph)

    # --- Build edge-ID → visual-edge mapping ---
    # For each graph edge, find the edge_ids that correspond to it
    edge_id_to_visual: Dict[int, Tuple[str, str]] = {}
    visual_to_edge_ids: Dict[Tuple[str, str], List[int]] = {}
    for src_s, tgt_s in edges:
        try:
            eids = graph.find_edge_ids(
                int(src_s) if src_s.isdigit() else src_s, int(tgt_s) if tgt_s.isdigit() else tgt_s
            )
        except Exception:
            eids = []
        visual_to_edge_ids[(src_s, tgt_s)] = list(eids)
        for eid in eids:
            edge_id_to_visual[eid] = (src_s, tgt_s)

    # Also try reverse lookup for directed graphs where edge IDs may be stored
    # under the actual source/target from get_edge()
    all_edge_ids_in_steps = set()
    for step in chain_steps:
        if step["selection_type"] == "edges":
            all_edge_ids_in_steps.update(step["ids"])
    for eid in all_edge_ids_in_steps:
        if eid not in edge_id_to_visual:
            try:
                e_obj = graph.get_edge(eid)
                if e_obj:
                    s, t = str(e_obj.source), str(e_obj.target)
                    edge_id_to_visual[eid] = (s, t)
                    visual_to_edge_ids.setdefault((s, t), []).append(eid)
            except Exception:
                pass

    # --- Precompute step data for JS ---
    # Convert each step's IDs to the string-based format used in rendering
    js_steps = []
    for i, step in enumerate(chain_steps):
        sel_type = step["selection_type"]
        if sel_type == "nodes":
            sel_node_strs = [str(sid) for sid in step["ids"]]
            # Incident edges get subtle highlight
            related_edge_keys = []
            for ns in sel_node_strs:
                for src_s, tgt_s in edges:
                    if src_s == ns or tgt_s == ns:
                        s_src = _sanitize_svg_id(src_s)
                        s_tgt = _sanitize_svg_id(tgt_s)
                        related_edge_keys.append(f"{s_src}-{s_tgt}")
            js_steps.append(
                {
                    "sel": "nodes",
                    "nodes": sel_node_strs,
                    "edges": [],
                    "related_edges": list(dict.fromkeys(related_edge_keys)),
                    "op": step["op_display"],
                }
            )
        else:
            sel_edge_visuals = []
            connected_nodes = []
            for eid in step["ids"]:
                vis = edge_id_to_visual.get(eid)
                if vis:
                    s_src = _sanitize_svg_id(vis[0])
                    s_tgt = _sanitize_svg_id(vis[1])
                    sel_edge_visuals.append(f"{s_src}-{s_tgt}")
                    connected_nodes.extend(vis)
            js_steps.append(
                {
                    "sel": "edges",
                    "nodes": [],
                    "edges": list(dict.fromkeys(sel_edge_visuals)),
                    "related_nodes": list(dict.fromkeys(connected_nodes)),
                    "op": step["op_display"],
                }
            )

    # Previous-step data for "prev" indicators
    for i in range(len(js_steps)):
        if i > 0:
            prev = js_steps[i - 1]
            if prev["sel"] == "nodes":
                js_steps[i]["prev_nodes"] = prev["nodes"]
            else:
                js_steps[i]["prev_edges"] = prev.get("edges", [])
        else:
            js_steps[i]["prev_nodes"] = []

    # --- Layout ---
    if layout == "circular":
        positions = _circular_layout(str_ids, float(width), float(height), edges=edges)
    elif layout == "random":
        positions = _random_layout(str_ids, float(width), float(height), seed=seed)
    elif layout not in LAYOUTS:
        positions, _ = _stored_layout(graph, node_ids, layout, float(width), float(height), dim=2)
    else:
        positions = _force_directed_layout(str_ids, edges, float(width), float(height), seed=seed)

    radii = {nid: node_size for nid in str_ids}

    # --- Overlap removal ---
    if node_overlap != "allow" and layout not in ("circular",) and n >= 2:
        overlap_pad = float(node_overlap) if isinstance(node_overlap, (int, float)) else 2.0
        positions = _remove_overlaps(positions, radii, padding=overlap_pad, seed=seed)

    # --- ViewBox ---
    label_map = {}
    if show_labels:
        for nid in str_ids:
            lbl = node_data.get(nid, {}).get("label", nid)
            label_map[nid] = str(lbl) if lbl else nid
    vb = _compute_viewbox(
        positions,
        radii,
        labels=label_map if show_labels else None,
        label_space=20 if show_labels else 0,
        frame=(width, height),
    )
    vb_str = f"{vb[0]:.1f} {vb[1]:.1f} {vb[2]:.1f} {vb[3]:.1f}"

    # --- Build SVG ---
    svg_parts: List[str] = []
    svg_parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" '
        f'viewBox="{vb_str}" '
        f'id="{uid}-svg" '
        f'style="font-family: {FONT_FAMILY};">'
    )
    svg_parts.append(
        f'<rect x="{vb[0]:.1f}" y="{vb[1]:.1f}" '
        f'width="{vb[2]:.1f}" height="{vb[3]:.1f}" fill="{th.bg}"/>'
    )

    # Defs — glow filter
    svg_parts.append(
        f"<defs>"
        f'<filter id="{uid}-glow"><feGaussianBlur stdDeviation="3" result="b"/>'
        f'<feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>'
        f"</filter></defs>"
    )

    # --- Edges ---
    # Compute fan-out bows for parallel / reciprocal edges
    chain_bows, chain_loop_sizes = _compute_edge_fans(edges)

    edge_keys: List[str] = []
    for ei, (src, tgt) in enumerate(edges):
        if src not in positions or tgt not in positions:
            continue
        x1, y1 = positions[src]
        x2, y2 = positions[tgt]
        r_src = radii.get(src, node_size)
        r_dst = radii.get(tgt, node_size)
        s_src = _sanitize_svg_id(src)
        s_tgt = _sanitize_svg_id(tgt)
        ek = f"{s_src}-{s_tgt}"
        edge_keys.append(ek)

        bow = chain_bows[ei]

        grp = (
            f'<g id="{uid}-eg-{ek}" opacity="{unvisited_edge_opacity}" '
            f'style="transition: opacity 0.3s ease, filter 0.3s ease">'
        )

        if src == tgt:
            lr = r_src * 1.2 * chain_loop_sizes[ei]
            cx_arc = x1
            cy_arc = y1 - r_src - lr
            angle = 0.45
            lsx = x1 + r_src * math.sin(-angle)
            lsy = y1 - r_src * math.cos(-angle)
            lex = x1 + r_src * math.sin(angle)
            ley = y1 - r_src * math.cos(angle)
            cp_h = lr * 1.6
            c1x = lsx - cp_h * 0.3
            c1y = lsy - cp_h
            c2x = cx_arc - lr
            c2y = cy_arc
            c3x = cx_arc + lr
            c3y = cy_arc
            c4x = lex + cp_h * 0.3
            c4y = ley - cp_h
            path_d = (
                f"M {lsx:.1f} {lsy:.1f} "
                f"C {c1x:.1f} {c1y:.1f} {c2x:.1f} {c2y:.1f} {cx_arc:.1f} {cy_arc - lr * 0.2:.1f} "
                f"C {c3x:.1f} {c3y:.1f} {c4x:.1f} {c4y:.1f} {lex:.1f} {ley:.1f}"
            )
            grp += (
                f'<path id="{uid}-el-{ek}" d="{path_d}" '
                f'fill="none" stroke="{th.edge_color}" stroke-width="{edge_width}" '
                f'stroke-linecap="round" '
                f'style="transition: stroke 0.3s ease, stroke-width 0.3s ease"/>'
            )
            if is_directed:
                tan_x = lex - c4x
                tan_y = ley - c4y
                t_len = math.sqrt(tan_x * tan_x + tan_y * tan_y)
                if t_len > 1e-6:
                    tux, tuy = tan_x / t_len, tan_y / t_len
                    arrow_scale = max(edge_width / 1.2, 0.6)
                    head_len = 8.0 * arrow_scale
                    head_wid = 5.0 * arrow_scale
                    abx = lex - tux * head_len
                    aby = ley - tuy * head_len
                    ppx, ppy = -tuy, tux
                    p1x = abx + ppx * head_wid / 2
                    p1y = aby + ppy * head_wid / 2
                    p2x = abx - ppx * head_wid / 2
                    p2y = aby - ppy * head_wid / 2
                    grp += (
                        f'<polygon id="{uid}-ea-{ek}" '
                        f'points="{lex:.1f},{ley:.1f} {p1x:.1f},{p1y:.1f} {p2x:.1f},{p2y:.1f}" '
                        f'fill="{th.edge_color}" '
                        f'style="transition: fill 0.3s ease"/>'
                    )

        elif abs(bow) > 1e-6:
            dx = x2 - x1
            dy = y2 - y1
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < 1e-6:
                grp += "</g>"
                svg_parts.append(grp)
                continue
            cux, cuy = dx / dist, dy / dist
            cpx, cpy = -cuy, cux
            mx = (x1 + x2) / 2 + cpx * dist * bow
            my = (y1 + y2) / 2 + cpy * dist * bow
            cdx_s = mx - x1
            cdy_s = my - y1
            cd_s = math.sqrt(cdx_s * cdx_s + cdy_s * cdy_s)
            csx = x1 + (cdx_s / cd_s) * r_src if cd_s > 1e-6 else x1
            csy = y1 + (cdy_s / cd_s) * r_src if cd_s > 1e-6 else y1
            tan_ex = x2 - mx
            tan_ey = y2 - my
            tan_e_len = math.sqrt(tan_ex * tan_ex + tan_ey * tan_ey)
            cex = x2 - (tan_ex / tan_e_len) * r_dst if tan_e_len > 1e-6 else x2
            cey = y2 - (tan_ey / tan_e_len) * r_dst if tan_e_len > 1e-6 else y2
            grp += (
                f'<path id="{uid}-el-{ek}" '
                f'd="M {csx:.1f} {csy:.1f} Q {mx:.1f} {my:.1f} {cex:.1f} {cey:.1f}" '
                f'fill="none" stroke="{th.edge_color}" stroke-width="{edge_width}" '
                f'stroke-linecap="round" '
                f'style="transition: stroke 0.3s ease, stroke-width 0.3s ease"/>'
            )
            if is_directed:
                atx = 2 * (cex - mx)
                aty = 2 * (cey - my)
                at_len = math.sqrt(atx * atx + aty * aty)
                if at_len > 1e-6:
                    atux, atuy = atx / at_len, aty / at_len
                    arrow_scale = max(edge_width / 1.2, 0.6)
                    head_len = 8.0 * arrow_scale
                    head_wid = 5.0 * arrow_scale
                    abx = cex - atux * head_len
                    aby = cey - atuy * head_len
                    ppx, ppy = -atuy, atux
                    p1x = abx + ppx * head_wid / 2
                    p1y = aby + ppy * head_wid / 2
                    p2x = abx - ppx * head_wid / 2
                    p2y = aby - ppy * head_wid / 2
                    grp += (
                        f'<polygon id="{uid}-ea-{ek}" '
                        f'points="{cex:.1f},{cey:.1f} {p1x:.1f},{p1y:.1f} {p2x:.1f},{p2y:.1f}" '
                        f'fill="{th.edge_color}" '
                        f'style="transition: fill 0.3s ease"/>'
                    )

        else:
            dx = x2 - x1
            dy = y2 - y1
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < 1e-6:
                grp += "</g>"
                svg_parts.append(grp)
                continue
            ux, uy = dx / dist, dy / dist
            sx = x1 + ux * r_src
            sy = y1 + uy * r_src
            ex = x2 - ux * r_dst
            ey = y2 - uy * r_dst
            arrow_scale = max(edge_width / 1.2, 0.6)
            head_len = 8.0 * arrow_scale
            head_wid = 5.0 * arrow_scale
            ex_line, ey_line = ex, ey
            if is_directed:
                ex_line = ex - ux * head_len
                ey_line = ey - uy * head_len
            grp += (
                f'<line id="{uid}-el-{ek}" '
                f'x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex_line:.1f}" y2="{ey_line:.1f}" '
                f'stroke="{th.edge_color}" stroke-width="{edge_width}" '
                f'stroke-linecap="round" '
                f'style="transition: stroke 0.3s ease, stroke-width 0.3s ease"/>'
            )
            if is_directed:
                bx = ex - ux * head_len
                by = ey - uy * head_len
                px, py = -uy, ux
                p1x = bx + px * head_wid / 2
                p1y = by + py * head_wid / 2
                p2x = bx - px * head_wid / 2
                p2y = by - py * head_wid / 2
                grp += (
                    f'<polygon id="{uid}-ea-{ek}" '
                    f'points="{ex:.1f},{ey:.1f} {p1x:.1f},{p1y:.1f} {p2x:.1f},{p2y:.1f}" '
                    f'fill="{th.edge_color}" '
                    f'style="transition: fill 0.3s ease"/>'
                )

        grp += "</g>"
        svg_parts.append(grp)

    # --- Nodes ---
    node_safe_ids: Dict[str, str] = {}
    for nid in str_ids:
        if nid not in positions:
            continue
        x, y = positions[nid]
        r = radii.get(nid, node_size)
        s_nid = _sanitize_svg_id(nid)
        node_safe_ids[nid] = s_nid
        border = _darken(DEFAULT_NODE_COLOR, 0.3)

        svg_parts.append(f'<g id="{uid}-ng-{s_nid}">')

        # Glow (selected state)
        svg_parts.append(
            f'<circle id="{uid}-gw-{s_nid}" cx="{x:.1f}" cy="{y:.1f}" '
            f'r="{r + 8:.1f}" fill="none" stroke="{accent}" stroke-width="4" '
            f'opacity="0" filter="url(#{uid}-glow)" '
            f'style="transition: opacity 0.3s ease"/>'
        )
        # Ring (previous-step / related state)
        svg_parts.append(
            f'<circle id="{uid}-rg-{s_nid}" cx="{x:.1f}" cy="{y:.1f}" '
            f'r="{r + 4:.1f}" fill="none" stroke="{prev_accent}" stroke-width="2" '
            f'stroke-dasharray="4 3" opacity="0" '
            f'style="transition: opacity 0.3s ease, stroke 0.3s ease"/>'
        )
        # Main fill
        svg_parts.append(
            f'<circle id="{uid}-fl-{s_nid}" cx="{x:.1f}" cy="{y:.1f}" '
            f'r="{r:.1f}" fill="{unvisited_fill}" stroke="{border}" '
            f'stroke-width="1.5" stroke-opacity="0.3" opacity="0.4" '
            f'style="transition: fill 0.3s ease, opacity 0.3s ease"/>'
        )
        svg_parts.append("</g>")

    # --- Labels ---
    if show_labels:
        font_size = max(8, min(13, node_size * 0.7))
        for nid in str_ids:
            if nid not in positions:
                continue
            x, y = positions[nid]
            r = radii.get(nid, node_size)
            s_nid = _sanitize_svg_id(nid)
            lbl = label_map.get(nid, nid)
            svg_parts.append(
                f'<text id="{uid}-lb-{s_nid}" x="{x:.1f}" '
                f'y="{y + r + font_size + 2:.1f}" '
                f'text-anchor="middle" font-family="{FONT_FAMILY}" '
                f'font-size="{font_size:.1f}" fill="{th.label_color}" '
                f'opacity="0.3" pointer-events="none" '
                f'style="transition: opacity 0.3s ease">'
                f"{html_mod.escape(str(lbl))}</text>"
            )

    svg_parts.append("</svg>")
    svg_str = "\n".join(svg_parts)

    # --- Build HTML wrapper ---
    html_str = _generate_chain_html_wrapper(
        svg_str=svg_str,
        th=th,
        uid=uid,
        js_steps=js_steps,
        chain_steps=chain_steps,
        str_ids=str_ids,
        node_safe_ids=node_safe_ids,
        edge_keys=edge_keys,
        colors=colors,
        is_directed=is_directed,
        unvisited_fill=unvisited_fill,
        accent=accent,
        accent_light=accent_light,
        prev_accent=prev_accent,
        selected_edge_color=selected_edge_color,
        related_edge_color=related_edge_color,
        unvisited_edge_opacity=unvisited_edge_opacity,
        edge_width=edge_width,
        svg_width=width,
    )

    return colors.finish(svg_str, html_str, output)


def _generate_chain_html_wrapper(
    svg_str: str,
    th: Theme,
    uid: str,
    js_steps: List[Dict[str, Any]],
    chain_steps: List[Dict[str, Any]],
    str_ids: List[str],
    node_safe_ids: Dict[str, str],
    edge_keys: List[str],
    colors: _Colors,
    is_directed: bool,
    unvisited_fill: str,
    accent: str,
    accent_light: str,
    prev_accent: str,
    selected_edge_color: str,
    related_edge_color: str,
    unvisited_edge_opacity: float,
    edge_width: float,
    svg_width: int,
) -> str:
    """Generate the full HTML with controls and JS for traversal chain."""
    n_steps = len(chain_steps)
    steps_json = json.dumps(js_steps)
    safe_ids_json = json.dumps(node_safe_ids)

    btn_bg = colors.pick("#e5e7eb", "#374151")
    btn_fg = colors.pick("#374151", "#e5e7eb")

    # Build step log HTML
    step_log_lines = []
    for i, step in enumerate(chain_steps):
        sel_type = step["selection_type"]
        if sel_type == "nodes":
            badge_bg = colors.pick("#dbeafe", "#1e3a5f")
            badge_fg = colors.pick("#1e40af", "#93c5fd")
            badge_label = "nodes"
        else:
            badge_bg = colors.pick("#fef3c7", "#78350f")
            badge_fg = colors.pick("#92400e", "#fcd34d")
            badge_label = "edges"
        ids_display = ", ".join(str(x) for x in step["ids"][:8])
        if len(step["ids"]) > 8:
            ids_display += f", ... ({len(step['ids'])} total)"
        step_log_lines.append(
            f'<div id="{uid}-log-{i}" style="display:flex;gap:8px;align-items:baseline;'
            f"padding:3px 8px;border-radius:4px;opacity:0.5;"
            f'transition:opacity 0.2s ease,background 0.2s ease">'
            f'<span style="min-width:18px;font-size:12px">{i + 1}.</span>'
            f'<span style="background:{badge_bg};color:{badge_fg};'
            f'padding:1px 6px;border-radius:4px;font-size:11px;white-space:nowrap">'
            f"{badge_label}</span>"
            f'<span style="font-size:12px;font-family:monospace">'
            f"{html_mod.escape(step['op_display'])}</span>"
            f'<span style="color:{th.label_color};opacity:0.5;margin-left:auto;'
            f'font-size:11px;font-family:monospace;white-space:nowrap">'
            f"→ {{{html_mod.escape(ids_display)}}}</span>"
            f"</div>"
        )
    step_log_html = "\n".join(step_log_lines)

    # Step pill bar (SVG overlay approach is complex, use HTML pills below SVG)
    pill_items = []
    for i, step in enumerate(chain_steps):
        short_op = (
            step["op"]
            .replace("select_nodes_by_id", "select")
            .replace("select_edges_by_id", "select")
        )
        if len(short_op) > 16:
            short_op = short_op[:14] + ".."
        pill_items.append(
            f'<span id="{uid}-pill-{i}" style="'
            f"padding:3px 10px;border-radius:12px;font-size:11px;cursor:pointer;"
            f"white-space:nowrap;border:1px solid {btn_bg};color:{th.label_color};"
            f'transition:background 0.2s ease,color 0.2s ease,border-color 0.2s ease"'
            f' data-step="{i}">{html_mod.escape(short_op)}</span>'
        )
    pills_html = "\n".join(pill_items)

    # On the theme's background, as in `_generate_traversal_html_wrapper()`
    return f"""<div class="ec-plot" style="width:fit-content;max-width:min({svg_width}px,100%);margin:1em auto;font-family:{FONT_FAMILY};
  {_panel_style(th, colors)}">
<style>.ec-plot > svg {{ display:block; max-width:100%; height:auto; }}</style>
{svg_str}
<div style="display:flex;gap:6px;padding:8px 10px 2px;flex-wrap:wrap;align-items:center">
{pills_html}
</div>
<div style="display:flex;align-items:center;gap:8px;padding:8px 10px;font-size:13px;color:{th.label_color}">
  <button id="{uid}-play" title="Play / Pause" style="
    width:32px;height:32px;border:none;border-radius:6px;cursor:pointer;
    background:{btn_bg};color:{btn_fg};font-size:14px;
    display:flex;align-items:center;justify-content:center">&#9654;</button>
  <input id="{uid}-slider" type="range" min="0" max="{n_steps - 1}"
    value="0" style="flex:1;accent-color:{accent}"/>
  <span id="{uid}-counter" style="min-width:90px;text-align:center;
    font-variant-numeric:tabular-nums">Step 1 / {n_steps}</span>
  <select id="{uid}-speed" style="
    border:1px solid {btn_bg};border-radius:4px;padding:2px 4px;
    background:transparent;color:{th.label_color};font-size:12px">
    <option value="1500">Slow</option>
    <option value="800" selected>Normal</option>
    <option value="350">Fast</option>
    <option value="150">Very fast</option>
  </select>
</div>
<details style="border-top:1px solid {btn_bg};margin-top:4px">
  <summary style="padding:8px 10px;font-size:12px;color:{th.label_color};cursor:pointer;
    opacity:0.75;list-style:none;user-select:none">
    &#9662; Traversal steps ({n_steps} operations)
  </summary>
  <div id="{uid}-log" style="padding:4px 6px;line-height:1.9">
    {step_log_html}
  </div>
</details>
<script>
(function(){{
  var U='{uid}';
  var STEPS={steps_json};
  var SAFE={safe_ids_json};
  var N={n_steps};
  var curStep=0;
  var playing=false;
  var timer=null;

  var slider=document.getElementById(U+'-slider');
  var counter=document.getElementById(U+'-counter');
  var playBtn=document.getElementById(U+'-play');
  var speedSel=document.getElementById(U+'-speed');

  var COLORS={{
    unvisited:'{unvisited_fill}',
    accent:'{accent}',
    accentLight:'{accent_light}',
    prevAccent:'{prev_accent}',
    selEdge:'{selected_edge_color}',
    relEdge:'{related_edge_color}',
    edgeDefault:'{th.edge_color}',
    unvisitedEdgeOp:'{unvisited_edge_opacity}',
    edgeWidth:{edge_width}
  }};

  function el(id){{ return document.getElementById(id); }}

  function resetAll(){{
    // Reset all nodes to unvisited
    for(var nid in SAFE){{
      var s=SAFE[nid];
      var gw=el(U+'-gw-'+s); if(gw){{ gw.setAttribute('opacity','0'); }}
      var rg=el(U+'-rg-'+s); if(rg){{ rg.setAttribute('opacity','0'); }}
      var fl=el(U+'-fl-'+s); if(fl){{ fl.setAttribute('fill',COLORS.unvisited); fl.setAttribute('opacity','0.4'); }}
      var lb=el(U+'-lb-'+s); if(lb){{ lb.setAttribute('opacity','0.3'); }}
    }}
    // Reset all edges
    var egs=document.querySelectorAll('[id^="'+U+'-eg-"]');
    for(var i=0;i<egs.length;i++){{
      egs[i].setAttribute('opacity',String(COLORS.unvisitedEdgeOp));
      egs[i].removeAttribute('filter');
    }}
    var els=document.querySelectorAll('[id^="'+U+'-el-"]');
    for(var i=0;i<els.length;i++){{
      els[i].setAttribute('stroke',COLORS.edgeDefault);
      els[i].setAttribute('stroke-width',String(COLORS.edgeWidth));
    }}
    var eas=document.querySelectorAll('[id^="'+U+'-ea-"]');
    for(var i=0;i<eas.length;i++){{
      eas[i].setAttribute('fill',COLORS.edgeDefault);
    }}
    // Reset pills
    for(var j=0;j<N;j++){{
      var p=el(U+'-pill-'+j);
      if(p){{ p.style.background='transparent'; p.style.color='{th.label_color}'; p.style.borderColor='{btn_bg}'; }}
    }}
    // Reset log
    for(var j=0;j<N;j++){{
      var lg=el(U+'-log-'+j);
      if(lg){{ lg.style.opacity='0.5'; lg.style.background='transparent'; }}
    }}
  }}

  function applyStep(k){{
    resetAll();
    if(k<0||k>=N) return;
    var step=STEPS[k];

    // Highlight pill
    var pill=el(U+'-pill-'+k);
    if(pill){{ pill.style.background=COLORS.accent; pill.style.color='white'; pill.style.borderColor=COLORS.accent; }}
    // Highlight log line
    var lg=el(U+'-log-'+k);
    if(lg){{ lg.style.opacity='1'; lg.style.background='{colors.tint(accent_light)}'; }}

    if(step.sel==='nodes'){{
      // Show previous-step nodes with dashed ring
      var prevN=step.prev_nodes||[];
      for(var i=0;i<prevN.length;i++){{
        var s=SAFE[prevN[i]];
        if(!s) continue;
        var rg=el(U+'-rg-'+s); if(rg){{ rg.setAttribute('opacity','0.5'); rg.setAttribute('stroke',COLORS.prevAccent); }}
        var fl=el(U+'-fl-'+s); if(fl){{ fl.setAttribute('fill',COLORS.prevAccent); fl.setAttribute('opacity','0.45'); }}
        var lb=el(U+'-lb-'+s); if(lb){{ lb.setAttribute('opacity','0.6'); }}
      }}
      // Show selected nodes with glow
      for(var i=0;i<step.nodes.length;i++){{
        var s=SAFE[step.nodes[i]];
        if(!s) continue;
        var gw=el(U+'-gw-'+s); if(gw){{ gw.setAttribute('opacity','0.5'); }}
        var fl=el(U+'-fl-'+s); if(fl){{ fl.setAttribute('fill',COLORS.accent); fl.setAttribute('opacity','1'); }}
        var lb=el(U+'-lb-'+s); if(lb){{ lb.setAttribute('opacity','1'); }}
      }}
      // Related edges
      var re=step.related_edges||[];
      for(var i=0;i<re.length;i++){{
        var eg=el(U+'-eg-'+re[i]); if(eg){{ eg.setAttribute('opacity','0.4'); }}
        var eln=el(U+'-el-'+re[i]); if(eln){{ eln.setAttribute('stroke',COLORS.relEdge); }}
      }}
    }} else {{
      // Edge selection
      // Show related nodes with ring
      var relN=step.related_nodes||[];
      for(var i=0;i<relN.length;i++){{
        var s=SAFE[relN[i]];
        if(!s) continue;
        var rg=el(U+'-rg-'+s); if(rg){{ rg.setAttribute('opacity','0.4'); rg.setAttribute('stroke',COLORS.accent); }}
        var fl=el(U+'-fl-'+s); if(fl){{ fl.setAttribute('fill',COLORS.accentLight); fl.setAttribute('opacity','0.7'); }}
        var lb=el(U+'-lb-'+s); if(lb){{ lb.setAttribute('opacity','0.8'); }}
      }}
      // Previous edges (dashed)
      var prevE=step.prev_edges||[];
      for(var i=0;i<prevE.length;i++){{
        var eg=el(U+'-eg-'+prevE[i]); if(eg){{ eg.setAttribute('opacity','0.3'); }}
        var eln=el(U+'-el-'+prevE[i]); if(eln){{ eln.setAttribute('stroke',COLORS.prevAccent); }}
      }}
      // Selected edges — bright + thick
      for(var i=0;i<step.edges.length;i++){{
        var ek=step.edges[i];
        var eg=el(U+'-eg-'+ek); if(eg){{ eg.setAttribute('opacity','1'); }}
        var eln=el(U+'-el-'+ek);
        if(eln){{
          eln.setAttribute('stroke',COLORS.selEdge);
          eln.setAttribute('stroke-width',String(COLORS.edgeWidth*2.5));
        }}
        var ea=el(U+'-ea-'+ek); if(ea){{ ea.setAttribute('fill',COLORS.selEdge); }}
      }}
    }}

    counter.textContent='Step '+(k+1)+' / '+N;
    slider.value=k;
  }}

  function advance(){{
    curStep++;
    if(curStep>=N){{ clearInterval(timer); playing=false; playBtn.innerHTML='&#9654;'; curStep=N-1; return; }}
    applyStep(curStep);
  }}

  slider.addEventListener('input',function(){{
    curStep=parseInt(this.value);
    applyStep(curStep);
  }});

  playBtn.addEventListener('click',function(){{
    if(playing){{ clearInterval(timer); playing=false; playBtn.innerHTML='&#9654;'; }}
    else {{
      if(curStep>=N-1){{ curStep=-1; }}
      var d=parseInt(speedSel.value);
      timer=setInterval(advance,d);
      playing=true;
      playBtn.innerHTML='&#9646;&#9646;';
    }}
  }});

  speedSel.addEventListener('change',function(){{
    if(playing){{ clearInterval(timer); timer=setInterval(advance,parseInt(speedSel.value)); }}
  }});

  // Pill clicks
  var pills=document.querySelectorAll('[id^="'+U+'-pill-"]');
  for(var i=0;i<pills.length;i++){{
    pills[i].addEventListener('click',function(){{
      var s=parseInt(this.getAttribute('data-step'));
      curStep=s; applyStep(s); slider.value=s;
    }});
  }}

  applyStep(0);
}})();
</script>
</div>"""


# ---------------------------------------------------------------------------
# Step-through renderer
# ---------------------------------------------------------------------------

_step_counter = 0


def _delta_json(delta) -> dict:
    """A step delta in the compact form the step player reads."""
    delta_obj = {
        "na": list(delta.nodes_added),
        "nr": list(delta.nodes_removed),
        "ea": [list(e) for e in delta.edges_added],
        "er": [list(e) for e in delta.edges_removed],
    }
    if delta.attrs_changed:
        delta_obj["ac"] = {
            k: _delta_val_repr(v) for k, v in delta.attrs_changed.items()
        }
    if delta.nodes_mutated:
        delta_obj["nm"] = list(delta.nodes_mutated)
    if delta.edges_mutated:
        delta_obj["em"] = [list(e) for e in delta.edges_mutated]
    if delta.nodes_selected:
        delta_obj["sn"] = list(delta.nodes_selected)
    if delta.edges_selected:
        delta_obj["se"] = [list(e) for e in delta.edges_selected]
    if delta.metric_values:
        delta_obj["mv"] = {
            k: round(v, 4) if v is not None else 0.0
            for k, v in delta.metric_values.items()
        }
    if delta.node_groups:
        delta_obj["ng"] = dict(delta.node_groups)
    if delta.edge_metric_values:
        delta_obj["emv"] = [
            [src, tgt, round(v, 4) if v is not None else 0.0]
            for (src, tgt), v in delta.edge_metric_values.items()
        ]
    return delta_obj


def _delta_val_repr(v):
    """Format a delta attribute value for JSON display."""
    if isinstance(v, dict):
        return str(v)
    if isinstance(v, (list, tuple)):
        return str(v)
    return v


_PROGRESSIVE_MAX_NODES = 300
_PROGRESSIVE_PAIR_BUDGET = 2_500_000


def _relax_layout(
    labels: List[str],
    edges: List[Tuple[str, str]],
    pos: Dict[str, List[float]],
    k: float,
    iterations: int,
    temp_start: float,
    mobility: Dict[str, float],
) -> None:
    """Warm-started Fruchterman-Reingold relaxation, updating `pos` in place."""
    n = len(labels)
    if n < 2 or iterations <= 0:
        return
    idx = {lbl: i for i, lbl in enumerate(labels)}
    xs = [pos[lbl][0] for lbl in labels]
    ys = [pos[lbl][1] for lbl in labels]
    mob = [mobility.get(lbl, 1.0) for lbl in labels]
    pairs = [(idx[s], idx[t]) for s, t in edges if s in idx and t in idx and s != t]
    k2 = k * k
    gravity = 0.6
    temp_end = k * 0.01
    for it in range(iterations):
        cx = sum(xs) / n
        cy = sum(ys) / n
        temp = temp_start + (temp_end - temp_start) * it / max(iterations - 1, 1)
        dx_acc = [0.0] * n
        dy_acc = [0.0] * n
        for i in range(n):
            xi, yi = xs[i], ys[i]
            for j in range(i + 1, n):
                dx = xi - xs[j]
                dy = yi - ys[j]
                d2 = dx * dx + dy * dy
                if d2 < 0.01:
                    dx, dy, d2 = 0.1 * ((i - j) % 3 - 1) + 0.05, 0.1, 0.0225
                f = k2 / d2
                dx_acc[i] += dx * f
                dy_acc[i] += dy * f
                dx_acc[j] -= dx * f
                dy_acc[j] -= dy * f
        for a, b in pairs:
            dx = xs[a] - xs[b]
            dy = ys[a] - ys[b]
            d = math.sqrt(dx * dx + dy * dy) or 0.01
            f = d / k
            dx_acc[a] -= dx * f
            dy_acc[a] -= dy * f
            dx_acc[b] += dx * f
            dy_acc[b] += dy * f
        for i in range(n):
            dx = dx_acc[i] - (xs[i] - cx) * gravity
            dy = dy_acc[i] - (ys[i] - cy) * gravity
            d = math.sqrt(dx * dx + dy * dy)
            if d > 0:
                step = min(d, temp * mob[i])
                xs[i] += dx / d * step
                ys[i] += dy / d * step
    for i, lbl in enumerate(labels):
        pos[lbl] = [xs[i], ys[i]]


def _align_to_previous(
    pos: Dict[str, List[float]],
    before: Dict[str, Tuple[float, float]],
) -> None:
    """Remove rigid rotation/translation of `pos` relative to the shared nodes in `before`."""
    shared = [lbl for lbl in before if lbl in pos]
    if not shared:
        return
    m = len(shared)
    ax = sum(pos[lbl][0] for lbl in shared) / m
    ay = sum(pos[lbl][1] for lbl in shared) / m
    bx = sum(before[lbl][0] for lbl in shared) / m
    by = sum(before[lbl][1] for lbl in shared) / m
    theta = 0.0
    if m >= 2:
        num = den = 0.0
        for lbl in shared:
            px, py = pos[lbl][0] - ax, pos[lbl][1] - ay
            qx, qy = before[lbl][0] - bx, before[lbl][1] - by
            num += px * qy - py * qx
            den += px * qx + py * qy
        theta = math.atan2(num, den)
    c, s = math.cos(theta), math.sin(theta)
    for lbl, p in pos.items():
        px, py = p[0] - ax, p[1] - ay
        pos[lbl] = [bx + c * px - s * py, by + s * px + c * py]


def _progressive_layouts(
    states: List[Dict[str, list]],
    final_order: List[str],
    node_size: float,
    layout: str,
    width: float,
    height: float,
    seed: Optional[int] = None,
) -> Optional[Tuple[List[Dict[str, Tuple[float, float]]], List[int], List[List[str]]]]:
    """
    Compute one layout frame per structurally distinct graph state.

    Returns `(frames, state_frame, present)` where each frame maps every label that ever appears
    to a position (nodes not yet added sit where they will first appear; removed nodes keep their
    last position), `state_frame[i]` is the frame index for `states[i]`, and `present[f]` lists
    the nodes actually in the graph for frame `f`. Returns `None` when the
    graph is too large to lay out progressively. Without a `seed`, the placement jitter uses a
    fixed seed, so the frames are reproducible either way.
    """
    if not final_order or len(final_order) > _PROGRESSIVE_MAX_NODES:
        return None

    # Collapse consecutive states with identical structure into one frame
    frame_states: List[Tuple[List[str], List[Tuple[str, str]]]] = []
    state_frame: List[int] = []
    prev_key = None
    for st in states:
        key = (tuple(st["nodes"]), tuple(st["edges"]))
        if key != prev_key:
            frame_states.append((list(st["nodes"]), list(st["edges"])))
            prev_key = key
        state_frame.append(max(len(frame_states) - 1, 0))
    if not frame_states:
        return None

    cx, cy = width / 2.0, height / 2.0
    raw_frames: List[Dict[str, Tuple[float, float]]] = []

    if layout == "circular":
        order_idx = {lbl: i for i, lbl in enumerate(final_order)}
        for nodes, _ in frame_states:
            present = sorted(nodes, key=lambda lbl: order_idx.get(lbl, 0))
            raw_frames.append(_circular_layout(present, width, height))
    else:
        pad = 60.0
        k = math.sqrt(max((width - 2 * pad) * (height - 2 * pad), 1.0) / len(final_order)) * 0.55
        iters_base = 50
        total_pairs = sum(len(nodes) ** 2 / 2 * iters_base for nodes, _ in frame_states)
        scale = min(1.0, _PROGRESSIVE_PAIR_BUDGET / max(total_pairs, 1.0))
        golden = math.pi * (3 - math.sqrt(5))
        rng = random.Random(7 if seed is None else seed)
        pos: Dict[str, List[float]] = {}
        placed_count = 0
        prev_edges: set = set()

        for nodes, edges in frame_states:
            node_set = set(nodes)
            edge_set = set(edges)
            # Nodes whose surroundings changed this frame are free to move
            touched: set = set()
            for s, t in edge_set ^ prev_edges:
                touched.add(s)
                touched.add(t)
            prev_edges = edge_set
            for lbl in list(pos):
                if lbl not in node_set:
                    del pos[lbl]
            adj: Dict[str, List[str]] = {lbl: [] for lbl in nodes}
            for s, t in edges:
                if s in adj and t in adj:
                    adj[s].append(t)
                    adj[t].append(s)

            new_nodes = [lbl for lbl in nodes if lbl not in pos]
            pending = list(new_nodes)
            while pending:
                # Prefer nodes that already have a placed neighbor, so new structure grows
                # outward from the existing graph
                pick = None
                for lbl in pending:
                    if any(nb in pos for nb in adj[lbl]):
                        pick = lbl
                        break
                if pick is None:
                    pick = pending[0]
                pending.remove(pick)

                if pos:
                    gx = sum(p[0] for p in pos.values()) / len(pos)
                    gy = sum(p[1] for p in pos.values()) / len(pos)
                else:
                    gx, gy = cx, cy
                placed_nbs = [pos[nb] for nb in adj[pick] if nb in pos]
                angle = golden * placed_count + rng.uniform(-0.4, 0.4)
                placed_count += 1
                if placed_nbs:
                    nx = sum(p[0] for p in placed_nbs) / len(placed_nbs)
                    ny = sum(p[1] for p in placed_nbs) / len(placed_nbs)
                    ox, oy = nx - gx, ny - gy
                    norm = math.hypot(ox, oy)
                    if norm > 1e-6:
                        base = math.atan2(oy, ox)
                        angle = base + rng.uniform(-0.6, 0.6)
                    pos[pick] = [nx + math.cos(angle) * k * 0.8, ny + math.sin(angle) * k * 0.8]
                elif not pos:
                    pos[pick] = [cx, cy]
                else:
                    # Unconnected node: next slot on a sunflower spiral around the centroid
                    radius = k * 0.9 * math.sqrt(len(pos) + 0.5)
                    pos[pick] = [gx + math.cos(angle) * radius, gy + math.sin(angle) * radius]

            new_set = set(new_nodes)
            frac_changed = len(new_set | (touched & node_set)) / max(len(nodes), 1)
            iters = max(int((15 + iters_base * min(1.0, frac_changed * 2 + 0.3)) * scale), 6)
            temp_start = k * (0.15 + 0.45 * min(1.0, frac_changed * 2))
            mobility = {
                lbl: 1.0 if lbl in new_set else (0.6 if lbl in touched else 0.15)
                for lbl in nodes
            }
            before = {lbl: (pos[lbl][0], pos[lbl][1]) for lbl in nodes if lbl not in new_set}
            _relax_layout(nodes, edges, pos, k, iters, temp_start, mobility)
            _align_to_previous(pos, before)
            raw_frames.append({lbl: (p[0], p[1]) for lbl, p in pos.items()})

        # One uniform transform for all frames. Scale so the final frame's median edge length is
        # a comfortable multiple of the node radius; with no edges, fit the canvas instead.
        all_x = [p[0] for fr in raw_frames for p in fr.values()]
        all_y = [p[1] for fr in raw_frames for p in fr.values()]
        if all_x:
            bw = max(max(all_x) - min(all_x), 1.0)
            bh = max(max(all_y) - min(all_y), 1.0)
            s = min((width - 2 * pad) / bw, (height - 2 * pad) / bh, 1.5)
            last_frame = raw_frames[-1]
            lens = sorted(
                math.dist(last_frame[a], last_frame[b])
                for a, b in frame_states[-1][1]
                if a in last_frame and b in last_frame and a != b
            )
            if lens and lens[len(lens) // 2] > 1e-6:
                s = node_size * 4.5 / lens[len(lens) // 2]
            mx = (max(all_x) + min(all_x)) / 2
            my = (max(all_y) + min(all_y)) / 2
            raw_frames = [
                {lbl: (cx + (x - mx) * s, cy + (y - my) * s) for lbl, (x, y) in fr.items()}
                for fr in raw_frames
            ]

    # Fill each frame so every label has a position: before first appearance use the first
    # position, after removal keep the last known position
    all_labels = list(final_order)
    first_pos: Dict[str, Tuple[float, float]] = {}
    for fr in raw_frames:
        for lbl, p in fr.items():
            first_pos.setdefault(lbl, p)
    frames: List[Dict[str, Tuple[float, float]]] = []
    last_pos: Dict[str, Tuple[float, float]] = {}
    for fr in raw_frames:
        last_pos.update(fr)
        full = {}
        for lbl in all_labels:
            if lbl in fr:
                full[lbl] = fr[lbl]
            elif lbl in last_pos:
                full[lbl] = last_pos[lbl]
            elif lbl in first_pos:
                full[lbl] = first_pos[lbl]
            else:
                full[lbl] = (cx, cy)
        frames.append(full)
    return frames, state_frame, [nodes for nodes, _ in frame_states]


def _speed_options_html(speed: float) -> str:
    """`<option>`s for the playback speed menu: 0.5x/1x/2x/4x, plus `speed` if it's another value.

    Each option's value is the delay between steps in ms (1200 ms at 1x), and `speed` is selected.
    """
    speeds = sorted({0.5, 1.0, 2.0, 4.0, float(speed)})
    return "\n".join(
        f'      <option value="{round(1200 / s)}"{" selected" if s == speed else ""}>'
        f"{s:g}&times;</option>"
        for s in speeds
    )


# The step player's button icons, drawn in the button's text color (the arrow glyphs for these
# differ by font, and make "play" and "next" look the same)
_ICON_PREV = (
    '<svg width="12" height="12" viewBox="0 0 12 12" fill="currentColor" aria-hidden="true">'
    '<rect x="1" y="1.5" width="2" height="9"/><path d="M11 1.5v9L4 6z"/></svg>'
)
_ICON_NEXT = (
    '<svg width="12" height="12" viewBox="0 0 12 12" fill="currentColor" aria-hidden="true">'
    '<path d="M1 1.5v9L8 6z"/><rect x="9" y="1.5" width="2" height="9"/></svg>'
)
_ICON_PLAY = (
    '<svg width="12" height="12" viewBox="0 0 12 12" fill="currentColor" aria-hidden="true">'
    '<path d="M2.5 1v10L11 6z"/></svg>'
)
_ICON_PAUSE = (
    '<svg width="12" height="12" viewBox="0 0 12 12" fill="currentColor" aria-hidden="true">'
    '<rect x="2" y="1.5" width="3" height="9"/><rect x="7" y="1.5" width="3" height="9"/></svg>'
)


class _Replay(NamedTuple):
    """The graph at each step of a replay, from `_replay()`."""

    step_states: List[Dict]
    all_states: List[Dict]
    visible_state_idx: List[int]
    base_nodes: list
    base_edges: list
    base_pairs: list
    all_nodes: set
    all_edges: set
    id_to_label: Dict[str, str]
    label_to_id: Dict[str, str]


def _replay(graph, steps: list, full_steps: Optional[list] = None, baseline=None) -> _Replay:
    """What a replay of `steps` shows: the graph at each step, by label, and the maps between labels
    and node IDs (deleted nodes get IDs of their own).

    When full_steps is given (filtered playback), the state comes from the full history so the graph
    is right at each step shown, and only the states of those steps are kept.
    """
    state_source = full_steps if full_steps is not None else steps
    visible_indices = {id(s) for s in steps} if full_steps is not None else None

    step_states = []
    all_states = []
    visible_state_idx = []
    # Start from what existed when the log was last cleared (empty if it never was)
    base_nodes, base_edges = baseline if baseline is not None else ([], [])
    cum_nodes: set = set(base_nodes)
    # Each pair's edge (on undirected graphs, either way round, drawn the way it was first added)
    # with the number of parallel edges it stands for, so that deleting one of two parallel edges
    # keeps the edge drawn
    undirected = not graph.is_directed()
    cum_edges: Dict[tuple, list] = {}

    def add_edge(src, tgt) -> None:
        key = (min(src, tgt), max(src, tgt)) if undirected else (src, tgt)
        if key in cum_edges:
            cum_edges[key][1] += 1
        else:
            cum_edges[key] = [(src, tgt), 1]

    for src, tgt in base_edges:
        add_edge(src, tgt)
    base_pairs = sorted(pair for pair, _ in cum_edges.values())
    all_nodes: set = set(cum_nodes)
    all_edges: set = set(base_pairs)

    for step in state_source:
        delta = step.delta
        for label in delta.nodes_added:
            cum_nodes.add(label)
        for src, tgt in delta.edges_added:
            add_edge(src, tgt)
        if delta.nodes_removed:
            gone = set(delta.nodes_removed)
            cum_nodes -= gone
            cum_edges = {
                key: entry
                for key, entry in cum_edges.items()
                if key[0] not in gone and key[1] not in gone
            }
        for src, tgt in delta.edges_removed:
            key = (min(src, tgt), max(src, tgt)) if undirected else (src, tgt)
            entry = cum_edges.get(key)
            if entry is not None:
                entry[1] -= 1
                if entry[1] == 0:
                    del cum_edges[key]
        pairs = sorted(pair for pair, _ in cum_edges.values())
        all_nodes.update(cum_nodes)
        all_edges.update(pairs)
        state = {"nodes": sorted(cum_nodes), "edges": pairs}
        all_states.append(state)
        if visible_indices is None or id(step) in visible_indices:
            visible_state_idx.append(len(all_states) - 1)
            step_states.append(state)

    # --- Build label <-> id maps from graph (for nodes still in graph) ---
    node_ids = list(graph.get_node_ids(limit=None))
    id_to_label: Dict[str, str] = {}
    label_to_id: Dict[str, str] = {}
    for nid in node_ids:
        obj = graph.get_node(nid)
        label = str(obj.label) if obj and obj.label else str(nid)
        id_to_label[str(nid)] = label
        label_to_id[label] = str(nid)

    # Deleted nodes, no longer in the graph, get a key of their own, one that no node ID can be
    # (the label itself could be one: deleting the node labelled "4" from a graph whose node 4 is
    # labelled "5" took the place of that node)
    for label in all_nodes:
        if label not in label_to_id:
            label_to_id[label] = f"~{label}"
            id_to_label[f"~{label}"] = label

    return _Replay(
        step_states,
        all_states,
        visible_state_idx,
        base_nodes,
        base_edges,
        base_pairs,
        all_nodes,
        all_edges,
        id_to_label,
        label_to_id,
    )


def _step_frames(graph, steps: list, rp: _Replay, highlight=None, highlight_edges=None):
    """The frames of a replay of `steps`, whole, and for each the index of the step whose layout it
    takes (the first frame, the graph before the steps, takes the first step's, and the last the
    last's)."""
    is_directed = graph.is_directed()
    step_states, base_nodes, base_edges = rp.step_states, rp.base_nodes, rp.base_edges
    id_to_label = rp.id_to_label

    # Prepend an initial step showing the empty graph state, or the graph as it was when the
    # log was cleared
    dir_label = "directed" if is_directed else "undirected"
    if base_nodes:
        counts = (
            f"{len(base_nodes)} node{'s' if len(base_nodes) != 1 else ''}, "
            f"{len(base_edges)} edge{'s' if len(base_edges) != 1 else ''}"
        )
        init_code = f"# Graph when the step log was cleared: {counts}"
        init_narration = f"The graph as it was when the step log was cleared: {counts}."
    else:
        init_code = f"Graph(directed={'True' if is_directed else 'False'})"
        init_narration = f"Empty {dir_label} graph."
    step_data = [
        {
            "kind": "init",
            "method": "",
            "code": init_code,
            "narration": init_narration,
            "nodes": sorted(base_nodes),
            "edges": [list(e) for e in rp.base_pairs],
            "delta": {"na": [], "nr": [], "ea": [], "er": []},
        }
    ]
    sources = [0]
    group_counter = 0
    for i, step in enumerate(steps):
        state_nodes = step_states[i]["nodes"]
        state_edges = step_states[i]["edges"]
        mark = len(step_data)

        if step.kind == "traverse" and step.sub_steps:
            # Build adjacency from the graph for frontier computation
            adj: Dict[str, List[str]] = {}
            for nid in graph.get_node_ids(limit=None):
                obj = graph.get_node(nid)
                lbl = str(obj.label) if obj and obj.label else str(nid)
                try:
                    nbs = []
                    for nb in graph.get_neighbors(nid):
                        nb_obj = graph.get_node(nb)
                        nbs.append(str(nb_obj.label) if nb_obj and nb_obj.label else str(nb))
                    adj[lbl] = nbs
                    if not graph.is_directed():
                        for nb_lbl in nbs:
                            adj.setdefault(nb_lbl, []).append(lbl)
                except Exception:
                    pass
            for k in adj:
                adj[k] = list(dict.fromkeys(adj[k]))

            # Infer tree edges for this traversal
            visit_labels = [sub.delta.nodes_added[0] for sub in step.sub_steps]
            tree_edge_for: Dict[str, Tuple[str, str]] = {}
            for sub in step.sub_steps[1:]:
                lbl = sub.delta.nodes_added[0]
                parts = sub.code.split(" → ")
                if len(parts) == 2:
                    tree_edge_for[lbl] = (parts[0], parts[1])

            group_counter += 1
            gid = group_counter
            n_subs = len(step.sub_steps)
            parent_code = step.code
            # A note() on the traversal leads its first frame
            from edgecase.steps import auto_narrate

            own_note = step.narration if step.narration != auto_narrate(step) else None

            # Each frame with what its visit changes, the first with the whole of it
            visits = _visit_frames(visit_labels, tree_edge_for, adj)
            for j, (sub, (lbl, current_edge, ops)) in enumerate(zip(step.sub_steps, visits)):
                if j == 0:
                    ops = {
                        "visited": ["=", ops["visited"][1]],
                        "frontier": ["=", ops["frontier"][1] if "frontier" in ops else []],
                        "tree_edges": ["=", ops["tree_edges"][1] if "tree_edges" in ops else []],
                        "step_labels": ["=", ops["step_labels"][1]],
                    }
                step_data.append(
                    {
                        "kind": "traverse",
                        "method": step.method,
                        "code": sub.code,
                        "narration": (
                            f"{own_note} {sub.narration}"
                            if j == 0 and own_note
                            else sub.narration
                        ),
                        "nodes": state_nodes,
                        "edges": state_edges,
                        "group": {
                            "id": gid,
                            "pos": j,
                            "total": n_subs,
                            "parent_code": parent_code,
                        },
                        "traverse": {
                            "current": lbl,
                            "current_edge": current_edge,
                            "step_num": j + 1,
                            "total": len(step.sub_steps),
                            "~": ops,
                        },
                    }
                )
        else:
            # Other steps with sub-steps (such as the rounds of `voterank()`) get a frame per
            # sub-step, bracketed as a group like a traversal
            frames = [(step.code, step.narration, step.delta, None)]
            if step.sub_steps:
                from edgecase.steps import auto_narrate

                group_counter += 1
                own_note = step.narration if step.narration != auto_narrate(step) else None
                frames = [
                    (
                        sub.code,
                        f"{own_note} {sub.narration}" if j == 0 and own_note else sub.narration,
                        sub.delta,
                        {
                            "id": group_counter,
                            "pos": j,
                            "total": len(step.sub_steps),
                            "parent_code": step.code,
                        },
                    )
                    for j, sub in enumerate(step.sub_steps)
                ]
            for code, narration, delta, group in frames:
                frame = {
                    "kind": step.kind,
                    "method": step.method,
                    "code": code,
                    "narration": narration,
                    "nodes": state_nodes,
                    "edges": state_edges,
                    "delta": _delta_json(delta),
                }
                if group is not None:
                    frame["group"] = group
                step_data.append(frame)
        sources += [i] * (len(step_data) - mark)

    # Append a final step showing the settled graph state
    final_nodes = step_states[-1]["nodes"] if step_states else []
    final_edges = step_states[-1]["edges"] if step_states else []
    n_nodes = len(final_nodes)
    n_edges = len(final_edges)
    step_data.append(
        {
            "kind": "done",
            "method": "",
            "code": f"# Final graph: {n_nodes} node{'s' if n_nodes != 1 else ''}, {n_edges} edge{'s' if n_edges != 1 else ''}",
            "narration": f"Graph ready — {n_nodes} node{'s' if n_nodes != 1 else ''}, {n_edges} edge{'s' if n_edges != 1 else ''}.",
            "nodes": final_nodes,
            "edges": final_edges,
            "delta": {"na": [], "nr": [], "ea": [], "er": []},
        }
    )
    if highlight is not None or highlight_edges is not None:
        # What highlight= picks out in the graph as it is now, by label, for the final frame
        picked = _resolve_highlight(graph, highlight, highlight_edges)

        def ends(eid):
            e = graph.get_edge(eid)
            return [id_to_label.get(str(e.source)), id_to_label.get(str(e.target))]

        step_data[-1]["hl"] = {
            level[0] + key: sorted(
                [id_to_label[str(nid)] for nid in picked[level][0]]
                if key == "n"
                else [ends(eid) for eid in picked[level][1]]
            )
            for level in HIGHLIGHT_LEVELS
            for key in ("n", "e")
        }
    sources.append(len(steps) - 1)
    return step_data, sources


def _pack_step_frames(step_data: List[Dict]) -> None:
    """Each frame's nodes and edges as what changed since the frame before (the frames of a step
    share its lists), the first frame's whole."""
    prev = None
    for sd in step_data:
        nodes, edges = sd.pop("nodes"), sd.pop("edges")
        if prev is None:
            sd["~"] = {"nodes": ["=", nodes], "edges": ["=", [list(e) for e in edges]]}
        elif nodes is not prev[0] or edges is not prev[1]:
            ops = {}
            was, now = set(prev[0]), set(nodes)
            if was != now:
                ops["nodes"] = ["s", [v for v in nodes if v not in was], sorted(was - now)]
            was, now = set(map(tuple, prev[1])), set(map(tuple, edges))
            if was != now:
                ops["edges"] = [
                    "s",
                    [list(e) for e in edges if tuple(e) not in was],
                    [list(e) for e in sorted(was - now)],
                ]
            if ops:
                sd["~"] = ops
        prev = (nodes, edges)


def render_steps(
    graph,
    steps: list,
    full_steps: Optional[list] = None,
    baseline: Optional[tuple] = None,
    layout: str = "force",
    theme: Optional[str] = None,
    width: int = 700,
    height: int = 500,
    node_size: float = 16.0,
    edge_width: float = 1.2,
    show_labels: bool = True,
    auto_play: bool = False,
    speed: float = 1.0,
    layout_mode: str = "progressive",
    output: Optional[str] = None,
    seed: Optional[int] = None,
    highlight=None,
    highlight_edges=None,
    time_frames=None,
) -> "StepPlayer":
    """Render an interactive step-through visualization of recorded graph steps, or with
    `time_frames`, the frames of a player of time (an `_animation.TimeFrames`), in their
    place."""
    if isinstance(speed, bool) or not isinstance(speed, (int, float)) or not speed > 0:
        raise ValueError(f"speed must be a positive number, got {speed!r}")
    global _step_counter
    _step_counter += 1
    uid = f"stv{_step_counter}"

    _check_style(layout, theme, layout_mode, stored_ok=True)
    colors = _Colors(theme)
    th = colors.theme
    sel_color = colors.pick("#7c3aed", "#a78bfa")
    node_color = colors.pick(DEFAULT_NODE_COLOR, "#60a5fa")

    if not steps and time_frames is None:
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
            f'<rect width="100%" height="100%" fill="{th.bg}"/>'
            f'<text x="{width / 2}" y="{height / 2}" text-anchor="middle" '
            f'fill="{th.label_color}" font-family="{FONT_FAMILY}" '
            f'font-size="14">No steps recorded</text></svg>'
        )
        return colors.finish(svg, svg, output)

    is_directed = graph.is_directed()

    # --- Build cumulative step states (using labels) ---
    rp = _replay(graph, steps, full_steps, baseline) if time_frames is None else time_frames.replay
    step_states, all_states, visible_state_idx = rp.step_states, rp.all_states, rp.visible_state_idx
    all_nodes, all_edges = rp.all_nodes, rp.all_edges
    id_to_label, label_to_id = rp.id_to_label, rp.label_to_id

    # All label-IDs for layout (sorted for deterministic order)
    all_label_ids = sorted(label_to_id[lbl] for lbl in all_nodes)
    all_edge_ids = [(label_to_id.get(s, s), label_to_id.get(t, t)) for s, t in sorted(all_edges)]

    # --- Adaptive sizes ---
    n = len(all_label_ids)
    if node_size == 16.0:
        avg_spacing = math.sqrt(float(width * height) / max(n, 1))
        node_size = max(3.5, min(16.0, avg_spacing * 0.15))
    if edge_width == 1.2:
        edge_width = max(0.5, 3.0 - n * 0.06) if n < 40 else max(0.5, 1.2 - (n - 40) * 0.002)
    edge_width = max(edge_width, 0.5)

    # --- Layout (on maximal graph state — all nodes/edges that ever appeared) ---
    if layout == "circular":
        positions = _circular_layout(
            all_label_ids, float(width), float(height), edges=all_edge_ids
        )
    elif layout == "random":
        positions = _random_layout(all_label_ids, float(width), float(height), seed=seed)
    elif layout not in LAYOUTS:
        # Stored positions for the nodes the graph still has; ones deleted since are spread at
        # random, as they have no position of their own
        present = graph.get_node_ids(limit=None)
        positions, _ = _stored_layout(graph, present, layout, float(width), float(height), dim=2)
        gone = [nid for nid in all_label_ids if nid not in positions]
        positions.update(_random_layout(gone, float(width), float(height), seed=seed))
    else:
        positions = _force_directed_layout(
            all_label_ids, all_edge_ids, float(width), float(height), seed=seed
        )

    # Overlap removal (force and random layouts only)
    radii = {nid: node_size for nid in all_label_ids}
    if layout in ("force", "random") and n >= 2:
        positions = _remove_overlaps(positions, radii, padding=2.0, seed=seed)

    # Progressive layout: one frame per structurally distinct state, animated between steps.
    # `step_frames[i]` is the frame index for visible step i; frames are keyed by label.
    layout_frames: List[Dict[str, List[float]]] = []
    step_frames: List[int] = []
    if layout_mode == "progressive" and layout in ("force", "circular"):
        final_order = [id_to_label.get(nid, nid) for nid in all_label_ids]
        prog = _progressive_layouts(
            all_states, final_order, node_size, layout, float(width), float(height), seed=seed
        )
        if prog is not None:
            frames, state_frame, frame_present = prog
            used = sorted({state_frame[i] for i in visible_state_idx})
            used_present = [frame_present[f] for f in used]
            remap = {f: j for j, f in enumerate(used)}
            layout_frames = [
                {lbl: [round(x, 1), round(y, 1)] for lbl, (x, y) in frames[f].items()}
                for f in used
            ]
            step_frames = [remap[state_frame[i]] for i in visible_state_idx]
            positions = {
                label_to_id.get(lbl, lbl): (xy[0], xy[1])
                for lbl, xy in layout_frames[0].items()
            }

    # ViewBox. For progressive layouts each frame gets a camera: the final framing, widened only
    # when that frame's nodes extend past it. `bg_box` covers every camera position.
    label_map = {}
    if show_labels:
        for nid in all_label_ids:
            label_map[nid] = id_to_label.get(nid, nid)
    frame_viewboxes: List[List[float]] = []
    if layout_frames:
        fitted = []
        prev_present: List[str] = []
        for fr, present in zip(layout_frames, used_present):
            # Include the previous frame's nodes so just-removed nodes stay in view
            in_view = set(present) | set(prev_present)
            prev_present = present
            fr_pos = {label_to_id.get(lbl, lbl): (fr[lbl][0], fr[lbl][1]) for lbl in in_view}
            fitted.append(_compute_viewbox(fr_pos, radii, labels=label_map if show_labels else None))
        final_vb = fitted[-1]
        for fv in fitted:
            if fv == (0, 0, 100, 100):
                fv = final_vb
            x0 = min(fv[0], final_vb[0])
            y0 = min(fv[1], final_vb[1])
            x1 = max(fv[0] + fv[2], final_vb[0] + final_vb[2])
            y1 = max(fv[1] + fv[3], final_vb[1] + final_vb[3])
            frame_viewboxes.append([round(x0, 1), round(y0, 1), round(x1 - x0, 1), round(y1 - y0, 1)])
        vb = tuple(frame_viewboxes[step_frames[0]])
        bx0 = min(v[0] for v in frame_viewboxes)
        by0 = min(v[1] for v in frame_viewboxes)
        bx1 = max(v[0] + v[2] for v in frame_viewboxes)
        by1 = max(v[1] + v[3] for v in frame_viewboxes)
        bg_box = (bx0, by0, bx1 - bx0, by1 - by0)
    else:
        vb = _compute_viewbox(positions, radii, labels=label_map if show_labels else None)
        bg_box = vb
    vb_str = f"{vb[0]:.1f} {vb[1]:.1f} {vb[2]:.1f} {vb[3]:.1f}"

    # --- Build SVG ---
    # Glows for added, removed, selected and mutated elements. Edges get their own copies over
    # the whole canvas: a filter region sized to the element's bounding box is empty for a
    # horizontal or vertical line, which hides the line altogether.
    canvas = 'filterUnits="userSpaceOnUse" x="{:.1f}" y="{:.1f}" width="{:.1f}" height="{:.1f}"'
    glow_defs = "".join(
        f'<filter id="{uid}-glow-{name}{suffix}" {region}>'
        f'<feGaussianBlur stdDeviation="{blur}" result="blur"/>'
        f'<feFlood flood-color="{color}" flood-opacity="{alpha}" result="color"/>'
        f'<feComposite in="color" in2="blur" operator="in" result="glow"/>'
        f'<feMerge><feMergeNode in="glow"/><feMergeNode in="SourceGraphic"/></feMerge>'
        f"</filter>"
        for name, color, alpha, blur in (
            ("add", "#22c55e", 0.6, 3),
            ("rm", "#ef4444", 0.6, 3),
            ("sel", sel_color, 0.5, 3),
            ("mut", "#f59e0b", 0.5, 2.5),
        )
        for suffix, region in (
            ("", 'x="-50%" y="-50%" width="200%" height="200%"'),
            ("-e", canvas.format(*bg_box)),
        )
    )
    svg_parts = [
        f'<svg id="{uid}-svg" xmlns="http://www.w3.org/2000/svg" '
        f'width="{width}" height="{height}" viewBox="{vb_str}" '
        f'style="font-family:{FONT_FAMILY};">',
        f"<defs>{glow_defs}</defs>",
        f'<rect x="{bg_box[0]:.1f}" y="{bg_box[1]:.1f}" width="{bg_box[2]:.1f}" '
        f'height="{bg_box[3]:.1f}" fill="{th.bg}"/>',
    ]

    # Edges (all hidden initially; data-src/data-tgt use labels)
    hit_width = max(12, edge_width * 6)
    for src_label, tgt_label in sorted(all_edges):
        src_id = label_to_id.get(src_label, src_label)
        tgt_id = label_to_id.get(tgt_label, tgt_label)
        x1, y1 = positions.get(src_id, (0, 0))
        x2, y2 = positions.get(tgt_id, (0, 0))
        svg_parts.append(
            f'<line class="step-edge-hit" '
            f'data-src="{html_mod.escape(src_label)}" '
            f'data-tgt="{html_mod.escape(tgt_label)}" '
            f'x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="transparent" stroke-width="{hit_width:.1f}" '
            f'fill="none" pointer-events="stroke"/>'
        )
        svg_parts.append(
            f'<line class="step-edge" '
            f'data-src="{html_mod.escape(src_label)}" '
            f'data-tgt="{html_mod.escape(tgt_label)}" '
            f'x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{th.edge_color}" stroke-width="{edge_width:.1f}" '
            f'stroke-opacity="0.4" opacity="0" pointer-events="none" '
            f'style="transition:opacity 0.4s ease,stroke 0.3s ease,stroke-width 0.3s ease;"/>'
        )
        if is_directed:
            dx, dy = x2 - x1, y2 - y1
            ln = math.sqrt(dx * dx + dy * dy) or 1
            ux, uy = dx / ln, dy / ln
            ax = x2 - ux * (node_size + 2)
            ay = y2 - uy * (node_size + 2)
            sz = max(4, edge_width * 2.5)
            px, py = -uy, ux
            svg_parts.append(
                f'<polygon class="step-edge" '
                f'data-src="{html_mod.escape(src_label)}" '
                f'data-tgt="{html_mod.escape(tgt_label)}" '
                f'points="{ax + ux * sz:.1f},{ay + uy * sz:.1f} '
                f"{ax + px * sz * 0.5:.1f},{ay + py * sz * 0.5:.1f} "
                f'{ax - px * sz * 0.5:.1f},{ay - py * sz * 0.5:.1f}" '
                f'fill="{th.edge_color}" opacity="0" '
                f'style="transition:opacity 0.4s ease,fill 0.3s ease;"/>'
            )

    # Nodes (all hidden initially; data-label uses label)
    for nid in all_label_ids:
        x, y = positions.get(nid, (0, 0))
        label = id_to_label.get(nid, nid)
        svg_parts.append(
            f'<circle class="step-node" data-label="{html_mod.escape(label)}" '
            f'cx="{x:.1f}" cy="{y:.1f}" r="{node_size:.1f}" '
            f'fill="{node_color}" stroke="none" stroke-width="2" opacity="0" '
            f'style="transition:opacity 0.3s ease,fill 0.3s ease,r 0.3s ease,stroke 0.3s ease,filter 0.3s ease;"/>'
        )
        svg_parts.append(
            f'<text class="step-order" data-label="{html_mod.escape(label)}" '
            f'x="{x:.1f}" y="{y + 4:.1f}" '
            f'text-anchor="middle" font-size="{max(9, node_size * 0.7):.0f}" '
            f'font-weight="700" fill="#fff" opacity="0" '
            f'pointer-events="none" '
            f'style="transition:opacity 0.3s ease;"></text>'
        )
        if show_labels:
            svg_parts.append(
                f'<text class="step-label" data-label="{html_mod.escape(label)}" '
                f'x="{x:.1f}" y="{y + node_size + 12:.1f}" '
                f'text-anchor="middle" font-size="10" '
                f'fill="{th.label_color}" opacity="0" '
                f'style="transition:opacity 0.3s ease;">'
                f"{html_mod.escape(label)}</text>"
            )

    svg_parts.append("</svg>")
    svg_str = "\n".join(svg_parts)

    # --- Step data JSON (expand traverse sub-steps) ---
    if time_frames is None:
        step_data, sources = _step_frames(graph, steps, rp, highlight, highlight_edges)
        if step_frames:
            for sd, i in zip(step_data, sources):
                sd["lf"] = step_frames[i]
        _pack_step_frames(step_data)
        unit, fields, time_json = "Step", _STEP_FIELDS, "null"
    else:
        step_data = time_frames.steps
        unit, fields, time_json = time_frames.unit, time_frames.fields, json.dumps(time_frames.meta)

    steps_json = json.dumps(step_data)

    # --- Build HTML ---
    bg = th.bg
    fg = th.label_color
    accent = colors.pick("#4e79a7", "#60a5fa")
    border = colors.pick("#d0d7de", "#30363d")
    code_bg = colors.pick("#f6f8fa", "#161b22")
    narr_fg = colors.pick("#656d76", "#8b949e")
    ctrl_bg = colors.pick("#f0f3f6", "#0d1117")

    # Traversal colors
    trav_current = colors.pick("#2563eb", "#3b82f6")
    trav_frontier = colors.pick("#93c5fd", "#60a5fa")
    trav_unvisited = colors.pick("#d1d5db", "#4b5563")
    trav_tree_edge = colors.pick("#2563eb", "#60a5fa")

    # Highlight colors for the final frame, as in plot()
    hl_accent = colors.pick(*ACCENT_COLOR)
    hl_soft = colors.pick(_mix(ACCENT_COLOR[0], LIGHT.bg, 0.7), _mix(ACCENT_COLOR[1], DARK.bg, 0.7))
    hl_muted = colors.pick(*MUTED_NODE_COLOR)

    kw_color = colors.pick("#8839ef", "#cba6f7")
    fn_color = colors.pick("#1e66f5", "#89b4fa")
    str_color = colors.pick("#40a02b", "#a6e3a1")
    num_color = colors.pick("#fe640b", "#fab387")
    bool_color = colors.pick("#fe640b", "#fab387")
    cmt_color = colors.pick("#9ca0b0", "#6c7086")

    # Metric color ramp (low → high)
    # slate-300 to blue-600 (slate-700 to blue-400 in the dark theme)
    metric_ends = [((203, 213, 225), (51, 65, 85)), ((37, 99, 235), (96, 165, 250))]
    if colors.auto:
        # Mixed by the browser, since the two ends are variables
        lo, hi = (colors.pick(f"rgb{light}", f"rgb{dark}") for light, dark in metric_ends)
        metric_js = f"return 'color-mix(in srgb, {lo}, {hi} '+(t*100).toFixed(1)+'%)';"
    else:
        lo, hi = (list(colors.pick(light, dark)) for light, dark in metric_ends)
        metric_js = (
            f"var lo={lo},hi={hi};\n"
            "    var r=Math.round(lo[0]+(hi[0]-lo[0])*t);\n"
            "    var g=Math.round(lo[1]+(hi[1]-lo[1])*t);\n"
            "    var b=Math.round(lo[2]+(hi[2]-lo[2])*t);\n"
            "    return 'rgb('+r+','+g+','+b+')';"
        )

    # Timeline segment colors by kind
    tl_colors = {
        "init": colors.pick("#64748b", "#94a3b8"),
        "done": colors.pick("#64748b", "#94a3b8"),
        "build_nodes": "#22c55e",
        "build_edges": "#22c55e",
        "remove": "#ef4444",
        "mutate": "#f59e0b",
        "select": colors.pick("#7c3aed", "#a78bfa"),
        "traverse": "#3b82f6",
        "transform": "#06b6d4",
        "generate": "#06b6d4",
        "annotate": colors.pick("#9ca3af", "#6b7280"),
        "query": "#8b5cf6",
        "metric": "#8b5cf6",
        "window": accent,
        "arrival": sel_color,
    }
    tl_default = "#6b7280"
    tl_segs = []
    # Track groups for bracket rendering
    groups: dict = {}  # gid -> (start_idx, end_idx, color)
    for i, sd in enumerate(step_data):
        c = tl_colors.get(sd["kind"], tl_default)
        cls = "tl-seg active" if i == 0 else "tl-seg"
        grp = sd.get("group")
        grp_attr = ""
        if grp:
            gid = grp["id"]
            grp_attr = f' data-group="{gid}"'
            if gid not in groups:
                groups[gid] = {"start": i, "end": i, "color": c}
            else:
                groups[gid]["end"] = i
        named = html_mod.escape(sd["title"]) if "title" in sd else f"{sd['kind']}: {sd['method']}()"
        tl_segs.append(
            f'<div class="{cls}" data-idx="{i}"{grp_attr} '
            f'style="background:{c}" title="{named}"></div>'
        )
    tl_html = "\n    ".join(tl_segs)

    # Build group bracket data for JS
    group_brackets = []
    for gid, ginfo in sorted(groups.items()):
        group_brackets.append(
            {"id": gid, "start": ginfo["start"], "end": ginfo["end"], "color": ginfo["color"]}
        )

    # --- Step list overlay items + notch indicators ---
    sl_items = []
    notch_items = []
    emitted_group_headers: set = set()
    for i, sd in enumerate(step_data):
        c = tl_colors.get(sd["kind"], tl_default)
        grp = sd.get("group")

        # Emit group header before first sub-step
        if grp and grp["id"] not in emitted_group_headers:
            emitted_group_headers.add(grp["id"])
            parent_code = grp["parent_code"]
            sl_items.append(
                f'<div class="sl-group-header" data-group="{grp["id"]}">'
                f'<span class="sl-badge" style="background:{colors.tint(c)};color:{c}">'
                f'{sd["kind"]}</span>'
                f'<span class="sl-method">{parent_code}</span>'
                f'<span class="sl-group-count">{grp["total"]} steps</span>'
                f"</div>"
            )

        cls = "sl-item active" if i == 0 else "sl-item"
        if grp:
            cls += " sl-sub"
        method = sd["method"] + "()" if sd["kind"] != "annotate" else ""
        narr = sd.get("narration", "")
        narr_esc = narr.replace("&", "&amp;").replace("<", "&lt;").replace('"', "&quot;")
        if len(narr_esc) > 50:
            narr_esc = narr_esc[:47] + "..."

        if grp:
            sub_label = sd.get("narration", sd["code"])
            if len(sub_label) > 40:
                sub_label = sub_label[:37] + "..."
            sub_label_esc = (
                sub_label.replace("&", "&amp;").replace("<", "&lt;").replace('"', "&quot;")
            )
            sl_items.append(
                f'<div class="{cls}" data-idx="{i}" data-group="{grp["id"]}" title="{narr_esc}">'
                f'<span class="sl-num">{grp["pos"] + 1}</span>'
                f'<span class="sl-sub-label">{sub_label_esc}</span>'
                f"</div>"
            )
        elif "title" in sd:
            # A frame of time, by its window or its moment
            sl_items.append(
                f'<div class="{cls}" data-idx="{i}" title="{narr_esc}">'
                f'<span class="sl-num">{i + 1}</span>'
                f'<span class="sl-method">{html_mod.escape(sd["title"])}</span>'
                f"</div>"
            )
        else:
            sl_items.append(
                f'<div class="{cls}" data-idx="{i}" title="{narr_esc}">'
                f'<span class="sl-num">{i + 1}</span>'
                f'<span class="sl-badge" style="background:{colors.tint(c)};color:{c}">'
                f"{sd['kind']}</span>"
                f'<span class="sl-method">{method}</span>'
                f"</div>"
            )
        ncls = "step-notch active" if i == 0 else "step-notch"
        notch_items.append(f'<div class="{ncls}" data-idx="{i}" style="background:{c}"></div>')
    sl_html = "\n      ".join(sl_items)
    notch_html = "\n      ".join(notch_items)

    # The font size and line height are set here so that a page's (e.g., a docs site's larger text)
    # don't spread out the panel below the drawing
    html = f"""<div id="{uid}" style="font-family:{FONT_FAMILY};font-size:13px;line-height:1.4;max-width:{width}px;margin:1em auto;overflow:hidden;color-scheme:{colors.scheme()};">
<style>
#{uid} .step-panel {{
  border:1px solid {border};
  border-radius:8px;
  overflow:hidden;
  background:{bg};
}}
#{uid} .step-svg-wrap {{
  border-bottom:1px solid {border};
  background:{bg};
}}
#{uid} .step-code-panel {{
  padding:12px 16px;
  border-bottom:1px solid {border};
  box-sizing:border-box;
  overflow:hidden;
  position:relative;
}}
#{uid} .step-code-panel pre {{
  margin:0;
  padding:8px 12px;
  background:{code_bg};
  border-radius:6px;
  font-size:12.5px;
  line-height:1.5;
  overflow:hidden;
  white-space:nowrap;
  color:{fg};
  position:relative;
  max-width:100%;
  box-sizing:border-box;
}}
#{uid} .step-code-panel pre code {{
  color:inherit;
  background:none;
  padding:0;
  font-size:inherit;
}}
#{uid} .step-modal-body pre {{
  color:inherit;
  background:none;
  border:none;
  padding:0;
}}
#{uid} .code-expand {{
  display:none;
  position:absolute;
  right:4px;
  top:50%;
  transform:translateY(-50%);
  background:{code_bg};
  padding:2px 6px 2px 12px;
  font-size:11px;
  font-weight:600;
  color:{accent};
  cursor:pointer;
  border-radius:3px;
  font-family:inherit;
  box-shadow:-8px 0 8px {code_bg};
  z-index:2;
}}
#{uid} .code-expand:hover {{
  color:{fg};
}}
#{uid} .kw {{ color:{kw_color}; }}
#{uid} .fn {{ color:{fn_color}; }}
#{uid} .str {{ color:{str_color}; }}
#{uid} .num {{ color:{num_color}; }}
#{uid} .bool {{ color:{bool_color}; }}
#{uid} .cmt {{ color:{cmt_color}; font-style:italic; }}
#{uid} .step-narration {{
  margin-top:8px;
  font-size:13px;
  color:{narr_fg};
  font-style:italic;
  overflow:hidden;
  display:-webkit-box;
  -webkit-line-clamp:2;
  -webkit-box-orient:vertical;
  cursor:default;
}}
#{uid} .step-narration.truncated {{
  cursor:pointer;
}}
#{uid} .step-note-text {{
  margin:0;
  font-size:14px;
  line-height:1.6;
  color:{fg};
  overflow:hidden;
  display:-webkit-box;
  -webkit-line-clamp:3;
  -webkit-box-orient:vertical;
}}
#{uid} .step-note-text.truncated {{
  cursor:pointer;
}}
#{uid} .step-more-link {{
  font-style:normal;
  font-size:11px;
  color:{accent};
  font-weight:500;
  cursor:pointer;
  margin-left:4px;
}}
#{uid} .step-modal-overlay {{
  display:none;
  position:fixed;
  top:0;left:0;right:0;bottom:0;
  background:rgba(0,0,0,{colors.pick(".4", ".6")});
  z-index:9999;
  align-items:center;
  justify-content:center;
}}
#{uid} .step-modal-overlay.open {{
  display:flex;
}}
#{uid} .step-modal {{
  background:{bg};
  border:1px solid {border};
  border-radius:10px;
  padding:20px 24px;
  max-width:520px;
  max-height:60vh;
  overflow-y:auto;
  width:90%;
  box-shadow:0 8px 32px rgba(0,0,0,.25);
}}
#{uid} .step-modal-close {{
  float:right;
  background:none;
  border:none;
  font-size:18px;
  color:{narr_fg};
  cursor:pointer;
  padding:0 4px;
  line-height:1;
}}
#{uid} .step-modal-close:hover {{ color:{fg}; }}
#{uid} .step-modal-body {{
  font-size:14px;
  line-height:1.7;
  color:{fg};
  white-space:pre-wrap;
  margin-top:4px;
}}
#{uid} .step-timeline {{
  display:flex;
  height:6px;
  gap:1px;
  padding:0 16px;
  background:{ctrl_bg};
  cursor:pointer;
  position:relative;
}}
#{uid} .step-timeline .tl-seg {{
  flex:1;
  border-radius:1px;
  opacity:0.45;
  transition:opacity 0.15s ease,height 0.15s ease,margin-top 0.15s ease;
  height:4px;
  margin-top:1px;
}}
#{uid} .step-timeline .tl-seg:hover {{
  opacity:0.75;
}}
#{uid} .step-timeline .tl-seg.active {{
  opacity:1;
  height:6px;
  margin-top:0;
}}
#{uid} .step-controls {{
  display:flex;
  align-items:center;
  gap:8px;
  padding:10px 16px;
  background:{ctrl_bg};
}}
#{uid} .step-controls button {{
  background:{accent};
  color:#fff;
  border:none;
  border-radius:4px;
  padding:0;
  width:30px;
  height:28px;
  display:inline-flex;
  align-items:center;
  justify-content:center;
  cursor:pointer;
  font-size:14px;
  font-family:inherit;
}}
#{uid} .step-controls button:hover {{ opacity:0.85; }}
#{uid} .step-controls .replay-btn {{
  display:none;
  background:{colors.pick("#9ca3af", "#6b7280")};
}}
#{uid} .step-controls input[type=range] {{
  flex:1;
  accent-color:{accent};
}}
#{uid} .step-counter {{
  font-size:12.5px;
  color:{fg};
  min-width:80px;
  text-align:right;
}}
#{uid} .step-speed {{
  border:1px solid {border};
  border-radius:4px;
  padding:2px 4px;
  background:transparent;
  color:{fg};
  font-size:11.5px;
  font-family:inherit;
  cursor:pointer;
}}
#{uid} .step-kind-badge {{
  display:block;
  width:fit-content;
  padding:2px 8px;
  border-radius:3px;
  font-size:11px;
  font-weight:600;
  margin-bottom:6px;
  background:{colors.tint(accent)};
  color:{accent};
}}
#{uid} .step-delta {{
  margin-top:6px;
  font-size:11.5px;
  line-height:1.6;
  color:{narr_fg};
}}
#{uid} .step-delta .delta-chip {{
  display:inline-block;
  padding:1px 7px;
  border-radius:3px;
  font-size:10.5px;
  font-weight:500;
  margin-right:4px;
  margin-bottom:2px;
}}
#{uid} .delta-add {{
  background:{colors.pick("#dcfce7", "#16533822")};
  color:{colors.pick("#15803d", "#4ade80")};
}}
#{uid} .delta-rm {{
  background:{colors.pick("#fee2e2", "#45181822")};
  color:{colors.pick("#b91c1c", "#f87171")};
}}
#{uid} .delta-attr {{
  background:{colors.pick("#fef3c7", "#42290622")};
  color:{colors.pick("#b45309", "#fbbf24")};
}}
#{uid} .delta-sel {{
  background:{colors.pick("#ede9fe", "#2e1a6522")};
  color:{colors.pick("#6d28d9", "#a78bfa")};
}}
#{uid} .step-tooltip {{
  display:none;
  position:absolute;
  pointer-events:none;
  z-index:100;
  background:{colors.pick("#fff", "#1e293b")};
  border:1px solid {border};
  border-radius:6px;
  padding:6px 10px;
  font-size:11.5px;
  line-height:1.5;
  color:{fg};
  box-shadow:0 2px 8px rgba(0,0,0,{colors.pick(".12", ".3")});
  max-width:220px;
  white-space:nowrap;
}}
#{uid} .step-tooltip.visible {{
  display:block;
}}
#{uid} .step-tooltip .tt-label {{
  font-weight:600;
  font-size:12px;
}}
#{uid} .step-tooltip .tt-state {{
  font-size:10.5px;
  margin-top:2px;
  opacity:0.75;
}}
#{uid} .step-notches {{
  position:absolute;
  left:0; top:0; bottom:0;
  width:20px;
  display:flex;
  flex-direction:column;
  justify-content:center;
  gap:1px;
  padding:8px 0;
  z-index:50;
  cursor:pointer;
}}
#{uid} .step-notch {{
  width:4px;
  height:4px;
  min-height:2px;
  border-radius:1px;
  margin-left:4px;
  opacity:0.35;
  transition:opacity 0.15s ease, background 0.15s ease;
}}
#{uid} .step-notch.active {{
  opacity:1;
  width:5px;
}}
#{uid} .step-overlay {{
  display:none;
  position:absolute;
  left:0; top:0;
  width:80%;
  max-height:80%;
  overflow-y:auto;
  background:{colors.pick("rgba(255,255,255,0.94)", "rgba(15,23,42,0.92)")};
  backdrop-filter:blur(12px);
  -webkit-backdrop-filter:blur(12px);
  border-radius:0 8px 8px 0;
  border:1px solid {colors.pick("rgba(0,0,0,0.08)", "rgba(255,255,255,0.08)")};
  border-left:none;
  box-shadow:0 4px 24px rgba(0,0,0,{colors.pick(".12", ".4")});
  z-index:60;
  padding:6px 0;
  font-size:11.5px;
}}
#{uid} .step-overlay.visible {{
  display:block;
}}
#{uid} .sl-item {{
  display:flex;
  align-items:center;
  gap:6px;
  padding:5px 10px;
  cursor:pointer;
  transition:background 0.1s ease;
}}
#{uid} .sl-item:hover {{
  background:{colors.pick("rgba(0,0,0,0.04)", "rgba(255,255,255,0.06)")};
}}
#{uid} .sl-item.active {{
  background:{colors.tint(accent)};
  border-left:2px solid {accent};
}}
#{uid} .sl-num {{
  color:{narr_fg};
  font-size:10px;
  min-width:18px;
  text-align:right;
  flex-shrink:0;
}}
#{uid} .sl-badge {{
  font-size:9px;
  font-weight:600;
  padding:1px 5px;
  border-radius:3px;
  flex-shrink:0;
  white-space:nowrap;
}}
#{uid} .sl-method {{
  color:{fg};
  font-size:11px;
  overflow:hidden;
  text-overflow:ellipsis;
  white-space:nowrap;
}}
#{uid} .sl-group-header {{
  display:flex;
  align-items:center;
  gap:6px;
  padding:6px 10px 2px 10px;
  font-size:11px;
  opacity:0.8;
  border-top:1px solid {colors.pick("rgba(0,0,0,0.06)", "rgba(255,255,255,0.06)")};
  margin-top:2px;
}}
#{uid} .sl-group-count {{
  color:{narr_fg};
  font-size:9px;
  margin-left:auto;
  flex-shrink:0;
}}
#{uid} .sl-item.sl-sub {{
  padding-left:28px;
}}
#{uid} .sl-sub-label {{
  color:{fg};
  font-size:10.5px;
  overflow:hidden;
  text-overflow:ellipsis;
  white-space:nowrap;
}}
#{uid} .tl-bracket {{
  position:absolute;
  bottom:0;
  height:2px;
  border-radius:1px;
  opacity:0.6;
  pointer-events:none;
}}
</style>

<div class="step-panel">
  <div class="step-svg-wrap" style="position:relative;">
    {svg_str}
    <div class="step-tooltip" id="{uid}-tooltip"></div>
    <div class="step-notches" id="{uid}-notches">
      {notch_html}
    </div>
    <div class="step-overlay" id="{uid}-overlay">
      {sl_html}
    </div>
  </div>
  <div class="step-code-panel" id="{uid}-code">
    <span class="step-kind-badge" id="{uid}-badge"></span>
    <pre id="{uid}-codewrap"><code id="{uid}-codetext"></code><span class="code-expand" id="{uid}-codemore">[&hellip;]</span></pre>
    <p class="step-note-text" id="{uid}-notetext" style="display:none"></p>
    <div class="step-narration" id="{uid}-narration"></div>
    <div class="step-delta" id="{uid}-delta"></div>
  </div>
  <div class="step-timeline" id="{uid}-timeline">
    {tl_html}
  </div>
  <div class="step-controls">
    <button id="{uid}-prev" title="Previous step (&#8592;)">{_ICON_PREV}</button>
    <button id="{uid}-play" title="Play / Pause (Space)">{_ICON_PLAY}</button>
    <button id="{uid}-next" title="Next step (&#8594;)">{_ICON_NEXT}</button>
    <button id="{uid}-replay" class="replay-btn" title="Replay from start (Home)">&#8634;</button>
    <input type="range" id="{uid}-slider" min="0" max="{len(step_data) - 1}" value="0" step="1"/>
    <span class="step-counter" id="{uid}-counter">{unit} 1 / {len(step_data)}</span>
    <select id="{uid}-speed" class="step-speed" title="Playback speed">
{_speed_options_html(speed)}
    </select>
  </div>
</div>
<div class="step-modal-overlay" id="{uid}-modal">
  <div class="step-modal">
    <button class="step-modal-close" id="{uid}-modal-close">&times;</button>
    <div class="step-modal-body" id="{uid}-modal-body"></div>
  </div>
</div>

<script>
(function(){{
  var STEPS={steps_json};
  {_UNPACK_FRAMES_JS}
  unpackFrames(STEPS,{json.dumps(fields)});
  var TIME={time_json}, UNIT='{unit}';
  var cur=0, playing=false, timer=null;
  var directed={"true" if is_directed else "false"};
  var COL_DEFAULT='{node_color}';
  var COL_CURRENT='{trav_current}';
  var COL_FRONTIER='{trav_frontier}';
  var COL_UNVISITED='{trav_unvisited}';
  var COL_TREE_EDGE='{trav_tree_edge}';
  var COL_EDGE='{th.edge_color}', COL_LABEL='{th.label_color}';
  var COL_ACC='{hl_accent}',COL_ACC_SOFT='{hl_soft}',COL_MUTED='{hl_muted}';

  var svg=document.getElementById('{uid}-svg');
  var codeEl=document.getElementById('{uid}-codetext');
  var codeWrap=document.getElementById('{uid}-codewrap');
  var noteEl=document.getElementById('{uid}-notetext');
  var narrEl=document.getElementById('{uid}-narration');
  var codeMore=document.getElementById('{uid}-codemore');
  var badgeEl=document.getElementById('{uid}-badge');
  var deltaEl=document.getElementById('{uid}-delta');
  var slider=document.getElementById('{uid}-slider');
  var counter=document.getElementById('{uid}-counter');
  var prevBtn=document.getElementById('{uid}-prev');
  var playBtn=document.getElementById('{uid}-play');
  var nextBtn=document.getElementById('{uid}-next');
  var replayBtn=document.getElementById('{uid}-replay');
  var speedSel=document.getElementById('{uid}-speed');
  var timeline=document.getElementById('{uid}-timeline');
  var tlSegs=timeline.querySelectorAll('.tl-seg');
  var modalOverlay=document.getElementById('{uid}-modal');
  var modalBody=document.getElementById('{uid}-modal-body');
  var modalClose=document.getElementById('{uid}-modal-close');
  var notches=document.getElementById('{uid}-notches');
  var notchEls=notches.querySelectorAll('.step-notch');
  var overlay=document.getElementById('{uid}-overlay');
  var slItems=overlay.querySelectorAll('.sl-item');
  var wrapper=document.getElementById('{uid}');
  var tooltip=document.getElementById('{uid}-tooltip');
  var svgWrap=svg.parentElement;

  // Render group brackets in the timeline
  var GROUPS={json.dumps(group_brackets)};
  (function(){{
    if(!GROUPS.length) return;
    for(var g=0;g<GROUPS.length;g++){{
      var gi=GROUPS[g];
      var first=tlSegs[gi.start], last=tlSegs[gi.end];
      if(!first||!last) continue;
      var br=document.createElement('div');
      br.className='tl-bracket';
      br.setAttribute('data-group',gi.id);
      br.style.background=gi.color;
      timeline.appendChild(br);
      var posUpdate=function(bracket,s,e){{
        return function(){{
          var fs=tlSegs[s], fe=tlSegs[e];
          if(!fs||!fe) return;
          var tl=timeline.getBoundingClientRect();
          var fl=fs.getBoundingClientRect();
          var fr=fe.getBoundingClientRect();
          bracket.style.left=(fl.left-tl.left)+'px';
          bracket.style.width=(fr.right-fl.left)+'px';
        }};
      }}(br,gi.start,gi.end);
      posUpdate();
      window.addEventListener('resize',posUpdate);
    }}
  }})();

  // Progressive layout: per-step position frames, animated between steps
  var LAYOUTS={json.dumps(layout_frames)};
  var VIEWBOXES={json.dumps(frame_viewboxes)};
  var NODE_R={node_size:.2f}, ARROW_SZ={max(4, edge_width * 2.5):.2f}, EDGE_W={edge_width:.2f};
  var curFrame=(STEPS[0].lf!==undefined)?STEPS[0].lf:-1;
  var curPos={{}}, posEls={{}}, edgeEls=[], animId=null;
  var reduceMotion=window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if(LAYOUTS.length){{
    svg.querySelectorAll('.step-node,.step-order,.step-label').forEach(function(el){{
      var l=el.getAttribute('data-label');
      (posEls[l]=posEls[l]||[]).push(el);
    }});
    svg.querySelectorAll('.step-edge,.step-edge-hit').forEach(function(el){{
      edgeEls.push({{el:el,s:el.getAttribute('data-src'),t:el.getAttribute('data-tgt')}});
    }});
    var f0=LAYOUTS[curFrame];
    for(var l0 in f0) curPos[l0]=[f0[l0][0],f0[l0][1]];
    var curVB=VIEWBOXES[curFrame].slice();
  }}
  function setViewBox(v){{
    svg.setAttribute('viewBox',v[0].toFixed(1)+' '+v[1].toFixed(1)+' '+v[2].toFixed(1)+' '+v[3].toFixed(1));
  }}
  function setPositions(P){{
    for(var l in posEls){{
      var p=P[l];
      if(!p) continue;
      var els=posEls[l];
      for(var i=0;i<els.length;i++){{
        var el=els[i];
        if(el.classList.contains('step-node')){{
          el.setAttribute('cx',p[0].toFixed(1));
          el.setAttribute('cy',p[1].toFixed(1));
        }} else {{
          var dy=el.classList.contains('step-order')?4:NODE_R+12;
          el.setAttribute('x',p[0].toFixed(1));
          el.setAttribute('y',(p[1]+dy).toFixed(1));
        }}
      }}
    }}
    for(var i=0;i<edgeEls.length;i++){{
      var e=edgeEls[i], a=P[e.s], b=P[e.t];
      if(!a||!b) continue;
      if(e.el.tagName==='polygon'){{
        var dx=b[0]-a[0], dy=b[1]-a[1];
        var ln=Math.sqrt(dx*dx+dy*dy)||1, ux=dx/ln, uy=dy/ln;
        var ax=b[0]-ux*(NODE_R+2), ay=b[1]-uy*(NODE_R+2);
        var px=-uy, py=ux, sz=ARROW_SZ;
        e.el.setAttribute('points',
          (ax+ux*sz).toFixed(1)+','+(ay+uy*sz).toFixed(1)+' '+
          (ax+px*sz*0.5).toFixed(1)+','+(ay+py*sz*0.5).toFixed(1)+' '+
          (ax-px*sz*0.5).toFixed(1)+','+(ay-py*sz*0.5).toFixed(1));
      }} else {{
        e.el.setAttribute('x1',a[0].toFixed(1));
        e.el.setAttribute('y1',a[1].toFixed(1));
        e.el.setAttribute('x2',b[0].toFixed(1));
        e.el.setAttribute('y2',b[1].toFixed(1));
      }}
    }}
  }}
  function animateTo(fi){{
    var target=LAYOUTS[fi];
    if(!target) return;
    curFrame=fi;
    if(animId){{ cancelAnimationFrame(animId); animId=null; }}
    var dur=reduceMotion?0:Math.min(550,getInterval()*0.6);
    var vbTo=VIEWBOXES[fi];
    if(dur<=0){{
      for(var l in target) curPos[l]=[target[l][0],target[l][1]];
      setPositions(curPos);
      curVB=vbTo.slice();
      setViewBox(curVB);
      return;
    }}
    var from={{}};
    for(var l in curPos) from[l]=[curPos[l][0],curPos[l][1]];
    var vbFrom=curVB.slice();
    var t0=null;
    function tick(ts){{
      if(t0===null) t0=ts;
      var u=Math.min(1,(ts-t0)/dur);
      var k=u<0.5?2*u*u:1-Math.pow(-2*u+2,2)/2;
      for(var l in target){{
        var a=from[l]||target[l], b=target[l];
        curPos[l]=[a[0]+(b[0]-a[0])*k,a[1]+(b[1]-a[1])*k];
      }}
      setPositions(curPos);
      for(var q=0;q<4;q++) curVB[q]=vbFrom[q]+(vbTo[q]-vbFrom[q])*k;
      setViewBox(curVB);
      animId=u<1?requestAnimationFrame(tick):null;
    }}
    animId=requestAnimationFrame(tick);
  }}

  function nodeState(lbl){{
    var s=STEPS[cur],d=s.delta||{{}},tv=s.traverse||null;
    if(tv){{
      var sl=tv.step_labels||{{}};
      var ord=sl[lbl]?' (#'+sl[lbl]+')':'';
      if(lbl===tv.current) return 'Current node'+ord;
      var vis=new Set(tv.visited);
      if(vis.has(lbl)) return 'Visited'+ord;
      var fr=new Set(tv.frontier);
      if(fr.has(lbl)) return 'Frontier';
      return 'Unvisited';
    }}
    if((d.na||[]).indexOf(lbl)!==-1) return 'Added this step';
    if((d.nr||[]).indexOf(lbl)!==-1) return 'Removed this step';
    if((d.sn||[]).indexOf(lbl)!==-1) return 'Selected';
    if((d.nm||[]).indexOf(lbl)!==-1) return 'Mutated';
    if(d.ac && Object.keys(d.ac).length>0 && (d.nm||[]).length===0 && s.method.indexOf('node')!==-1) return 'Mutated';
    if(d.mv && d.mv.hasOwnProperty(lbl)){{
      var attrName=d.ac?Object.keys(d.ac)[0]:'value';
      return attrName+' = '+d.mv[lbl].toFixed(3);
    }}
    return '';
  }}
  function edgeState(src,tgt){{
    var s=STEPS[cur],d=s.delta||{{}},tv=s.traverse||null;
    if(tv){{
      if(tv.current_edge && ((tv.current_edge[0]===src&&tv.current_edge[1]===tgt)||(tv.current_edge[0]===tgt&&tv.current_edge[1]===src))) return 'Current edge';
      var te=new Set();
      tv.tree_edges.forEach(function(e){{ te.add(e[0]+'\\0'+e[1]); te.add(e[1]+'\\0'+e[0]); }});
      if(te.has(src+'\\0'+tgt)) return 'Tree edge';
      return '';
    }}
    var ea=new Set();
    (d.ea||[]).forEach(function(e){{ ea.add(e[0]+'\\0'+e[1]); ea.add(e[1]+'\\0'+e[0]); }});
    if(ea.has(src+'\\0'+tgt)) return 'Added this step';
    var er=new Set();
    (d.er||[]).forEach(function(e){{ er.add(e[0]+'\\0'+e[1]); er.add(e[1]+'\\0'+e[0]); }});
    if(er.has(src+'\\0'+tgt)) return 'Removed this step';
    var se=new Set();
    (d.se||[]).forEach(function(e){{ se.add(e[0]+'\\0'+e[1]); se.add(e[1]+'\\0'+e[0]); }});
    if(se.has(src+'\\0'+tgt)) return 'Selected';
    var em=new Set();
    (d.em||[]).forEach(function(e){{ em.add(e[0]+'\\0'+e[1]); em.add(e[1]+'\\0'+e[0]); }});
    if(em.has(src+'\\0'+tgt)) return 'Mutated';
    if(d.ac && Object.keys(d.ac).length>0 && (d.em||[]).length===0 && s.method.indexOf('edge')!==-1) return 'Mutated';
    return '';
  }}
  function showTooltip(html,e){{
    tooltip.innerHTML=html;
    tooltip.classList.add('visible');
    positionTooltip(e);
  }}
  function positionTooltip(e){{
    var r=svgWrap.getBoundingClientRect();
    var x=e.clientX-r.left+12;
    var y=e.clientY-r.top-10;
    if(x+tooltip.offsetWidth>r.width-8) x=e.clientX-r.left-tooltip.offsetWidth-8;
    if(y<4) y=4;
    tooltip.style.left=x+'px';
    tooltip.style.top=y+'px';
  }}
  function hideTooltip(){{
    tooltip.classList.remove('visible');
  }}
  svg.addEventListener('mouseover',function(e){{
    var node=e.target.closest('.step-node');
    if(node){{
      var lbl=node.getAttribute('data-label');
      if(parseFloat(node.getAttribute('opacity'))<0.01) return;
      if(TIME){{ showTooltip(timeNodeTip(lbl),e); return; }}
      var st=nodeState(lbl);
      var h='<div class="tt-label">'+lbl+'</div>';
      if(st) h+='<div class="tt-state">'+st+'</div>';
      showTooltip(h,e);
      return;
    }}
    var edge=e.target.closest('.step-edge,.step-edge-hit');
    if(edge){{
      var src=edge.getAttribute('data-src'), tgt=edge.getAttribute('data-tgt');
      var visEdge=svg.querySelector('.step-edge[data-src="'+src+'"][data-tgt="'+tgt+'"]');
      if(visEdge && parseFloat(visEdge.getAttribute('opacity'))<0.01) return;
      if(TIME){{ showTooltip(timeEdgeTip(src,tgt),e); return; }}
      var st=edgeState(src,tgt);
      var h='<div class="tt-label">'+src+' \\u2192 '+tgt+'</div>';
      if(st) h+='<div class="tt-state">'+st+'</div>';
      showTooltip(h,e);
      return;
    }}
    hideTooltip();
  }});
  svg.addEventListener('mousemove',function(e){{
    if(tooltip.classList.contains('visible')) positionTooltip(e);
  }});
  svg.addEventListener('mouseout',function(e){{
    if(!svg.contains(e.relatedTarget)) hideTooltip();
  }});
  svg.addEventListener('mouseleave',hideTooltip);

  function isTruncated(el){{
    return el.scrollHeight>el.clientHeight+1;
  }}
  function openModal(text,asCode){{
    if(asCode){{
      modalBody.innerHTML='<pre style="margin:0;white-space:pre-wrap;word-break:break-all;font-size:13px;line-height:1.6">'+hlPy(text)+'</pre>';
    }} else {{
      modalBody.textContent=text;
    }}
    modalOverlay.classList.add('open');
  }}
  function closeModal(){{
    modalOverlay.classList.remove('open');
  }}
  var moreLink=document.createElement('span');
  moreLink.className='step-more-link';
  moreLink.textContent='\\u2026more';
  moreLink._text='';
  moreLink.addEventListener('click',function(){{ openModal(moreLink._text); }});

  function addMoreLink(el,text){{
    if(moreLink.parentNode) moreLink.parentNode.removeChild(moreLink);
    el.classList.remove('truncated');
    el.onclick=null;
    setTimeout(function(){{
      if(isTruncated(el)){{
        el.classList.add('truncated');
        moreLink._text=text;
        el.parentNode.insertBefore(moreLink,el.nextSibling);
        el.onclick=function(){{ openModal(text); }};
      }}
    }},0);
  }}
  var _codeRaw='';
  function checkCodeOverflow(){{
    setTimeout(function(){{
      if(codeWrap.scrollWidth>codeWrap.clientWidth+1){{
        codeMore.style.display='inline';
      }} else {{
        codeMore.style.display='none';
      }}
    }},0);
  }}
  codeMore.addEventListener('click',function(){{ openModal(_codeRaw,true); }});
  modalClose.addEventListener('click',closeModal);
  modalOverlay.addEventListener('click',function(e){{
    if(e.target===modalOverlay) closeModal();
  }});
  document.addEventListener('keydown',function(e){{
    if(e.key==='Escape') closeModal();
  }});

  var GLOW_ADD='url(#{uid}-glow-add)';
  var GLOW_RM='url(#{uid}-glow-rm)';
  var GLOW_MUT='url(#{uid}-glow-mut)';
  var GLOW_SEL='url(#{uid}-glow-sel)';
  var GLOW_ADD_E='url(#{uid}-glow-add-e)',GLOW_RM_E='url(#{uid}-glow-rm-e)',GLOW_SEL_E='url(#{uid}-glow-sel-e)';
  var COL_ADD='#22c55e';
  var COL_RM='#ef4444';
  var COL_MUT='#f59e0b';
  var COL_SEL='{sel_color}';

  // Categorical palette for node groups (communities, generations, components)
  var GROUP_COLS=['#2563eb','#f59e0b','#10b981','#ef4444','#8b5cf6','#ec4899','#14b8a6','#a16207','#64748b','#84cc16'];
  function groupColor(k){{ return GROUP_COLS[((k%GROUP_COLS.length)+GROUP_COLS.length)%GROUP_COLS.length]; }}

  function metricColor(t){{
    {metric_js}
  }}

  function hlPy(c){{
    var h=c.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    return h.replace(/("(?:[^"\\\\]|\\\\.)*"|'(?:[^'\\\\]|\\\\.)*')|(#[^\\n]*)|(\\b(?:import|from|as|def|class|return|if|elif|else|for|in|while|with|try|except|raise|pass|break|continue|and|or|not|is|lambda|yield|global|nonlocal|assert|del)\\b)|(\\b(?:True|False|None)\\b)|(\\b\\d+\\.?\\d*\\b)|([a-zA-Z_]\\w*(?=\\s*\\())/g,
      function(m,s,c,k,b,n,f){{
        if(s) return '<span class="str">'+m+'</span>';
        if(c) return '<span class="cmt">'+m+'</span>';
        if(k) return '<span class="kw">'+m+'</span>';
        if(b) return '<span class="bool">'+m+'</span>';
        if(n) return '<span class="num">'+m+'</span>';
        if(f) return '<span class="fn">'+m+'</span>';
        return m;
      }});
  }}

  // The panel below the drawing, for step `s`
  function fillPanel(s){{
    var tv=s.traverse||null;
    var d=s.delta||{{}};
    badgeEl.textContent=TIME?s.title
      :tv?s.method.toUpperCase()+' ('+tv.step_num+'/'+tv.total+')':s.kind;
    if(s.kind==='annotate'||TIME){{
      codeWrap.style.display='none';
      noteEl.style.display='block';
      noteEl.textContent=s.narration;
      narrEl.style.display='none';
      codeMore.style.display='none';
    }} else {{
      codeWrap.style.display='';
      noteEl.style.display='none';
      narrEl.style.display='';
      _codeRaw=s.code;
      codeEl.innerHTML=hlPy(s.code);
      narrEl.textContent=s.narration;
    }}

    // Delta detail chips
    var dh='';
    if(!tv && d){{
      if(d.na && d.na.length){{
        var lbl=d.na.length===1?d.na[0]:d.na.length+' nodes';
        dh+='<span class="delta-chip delta-add">+ '+lbl+'</span> ';
      }}
      if(d.ea && d.ea.length){{
        var n=d.ea.length;
        var lbl=n===1?d.ea[0][0]+' \\u2192 '+d.ea[0][1]:n+' edges';
        dh+='<span class="delta-chip delta-add">+ '+lbl+'</span> ';
      }}
      if(d.nr && d.nr.length){{
        var lbl=d.nr.length===1?d.nr[0]:d.nr.length+' nodes';
        dh+='<span class="delta-chip delta-rm">&minus; '+lbl+'</span> ';
      }}
      if(d.er && d.er.length){{
        var n=d.er.length;
        var lbl=n===1?d.er[0][0]+' \\u2192 '+d.er[0][1]:n+' edges';
        dh+='<span class="delta-chip delta-rm">&minus; '+lbl+'</span> ';
      }}
      if(d.ac){{
        for(var k in d.ac){{
          var v=d.ac[k];
          var vs=typeof v==='string'?v:JSON.stringify(v);
          if(vs.length>30) vs=vs.substring(0,27)+'\\u2026';
          dh+='<span class="delta-chip delta-attr">'+k+' = '+vs+'</span> ';
        }}
      }}
      if(d.sn && d.sn.length){{
        var lbl=d.sn.length<=4?d.sn.join(', '):d.sn.length+' nodes';
        dh+='<span class="delta-chip delta-sel">\\u25c9 '+lbl+'</span> ';
      }}
      if(d.se && d.se.length){{
        var n=d.se.length;
        var lbl=n<=2?d.se.map(function(e){{return e[0]+' \\u2192 '+e[1];}}).join(', '):n+' edges';
        dh+='<span class="delta-chip delta-sel">\\u25c9 '+lbl+'</span> ';
      }}
    }}
    deltaEl.innerHTML=dh;
  }}
  function showPanel(s){{
    fillPanel(s);
    if(s.kind==='annotate'||TIME){{
      addMoreLink(noteEl,s.narration);
    }} else {{
      checkCodeOverflow();
      addMoreLink(narrEl,s.narration);
    }}
  }}

  // The panel is as tall as the tallest step needs (at the width its text wraps to), so that
  // nothing is cut off and the controls don't move as the steps change
  var codePanel=document.getElementById('{uid}-code');
  var fitWidth=-1;
  function fitPanel(){{
    if(!codePanel.clientWidth) return;
    if(moreLink.parentNode) moreLink.parentNode.removeChild(moreLink);
    codePanel.style.height='auto';
    var tallest=0;
    STEPS.forEach(function(s){{
      fillPanel(s);
      var el=s.kind==='annotate'||TIME?noteEl:narrEl;
      if(isTruncated(el)) el.parentNode.insertBefore(moreLink,el.nextSibling);
      tallest=Math.max(tallest,codePanel.offsetHeight);
      if(moreLink.parentNode) moreLink.parentNode.removeChild(moreLink);
    }});
    codePanel.style.height=tallest+'px';
    showPanel(STEPS[cur]);
  }}

  // A step's nodes and edges
  function drawStep(s){{
    if(LAYOUTS.length && s.lf!==undefined && s.lf!==curFrame) animateTo(s.lf);
    var vn=new Set(s.nodes);
    var ve=new Set();
    s.edges.forEach(function(e){{
      ve.add(e[0]+'\\0'+e[1]);
      if(!directed) ve.add(e[1]+'\\0'+e[0]);
    }});

    var tv=s.traverse||null;
    var tvVisited=tv?new Set(tv.visited):null;
    var tvFrontier=tv?new Set(tv.frontier):null;
    var tvTreeEdges=new Set();
    if(tv){{
      tv.tree_edges.forEach(function(e){{
        tvTreeEdges.add(e[0]+'\\0'+e[1]);
        if(!directed) tvTreeEdges.add(e[1]+'\\0'+e[0]);
      }});
    }}

    // Delta sets (for non-traverse steps)
    var d=s.delta||{{}};
    var addedN=new Set(d.na||[]);
    var removedN=new Set(d.nr||[]);
    var addedE=new Set();
    (d.ea||[]).forEach(function(e){{
      addedE.add(e[0]+'\\0'+e[1]);
      if(!directed) addedE.add(e[1]+'\\0'+e[0]);
    }});
    var removedE=new Set();
    (d.er||[]).forEach(function(e){{
      removedE.add(e[0]+'\\0'+e[1]);
      if(!directed) removedE.add(e[1]+'\\0'+e[0]);
    }});
    var hasMut=d.ac && Object.keys(d.ac).length>0;
    var mutN=new Set(d.nm||[]);
    var mutE=new Set();
    (d.em||[]).forEach(function(e){{
      mutE.add(e[0]+'\\0'+e[1]);
      if(!directed) mutE.add(e[1]+'\\0'+e[0]);
    }});
    var selN=new Set(d.sn||[]);
    var selE=new Set();
    (d.se||[]).forEach(function(e){{
      selE.add(e[0]+'\\0'+e[1]);
      if(!directed) selE.add(e[1]+'\\0'+e[0]);
    }});
    var hasSel=selN.size>0||selE.size>0;

    // What highlight= picks out (final frame only): accent and soft nodes and edges
    var hl=s.hl||null;
    function edgeSet(list){{
      var out=new Set();
      (list||[]).forEach(function(e){{
        out.add(e[0]+'\\0'+e[1]);
        if(!directed) out.add(e[1]+'\\0'+e[0]);
      }});
      return out;
    }}
    var hlAN=new Set(hl?hl.an:[]),hlSN=new Set(hl?hl.sn:[]);
    var hlAE=edgeSet(hl?hl.ae:null),hlSE=edgeSet(hl?hl.se:null);

    // Metric values — compute normalized [0,1] range
    var mv=d.mv||null;
    var mvMin=0,mvMax=1;
    if(mv){{
      var vals=Object.values(mv);
      mvMin=Math.min.apply(null,vals);
      mvMax=Math.max.apply(null,vals);
      if(mvMax===mvMin) mvMax=mvMin+1;
    }}

    // Node groups (e.g. communities): categorical colors
    var ng=(d.ng && Object.keys(d.ng).length)?d.ng:null;

    // Edge metric values (e.g. edge betweenness) — same [0,1] normalization
    var emv=null;
    var emvMin=0,emvMax=1;
    if(d.emv && d.emv.length){{
      emv=new Map();
      d.emv.forEach(function(e){{
        emv.set(e[0]+'\\0'+e[1],e[2]);
        if(!directed) emv.set(e[1]+'\\0'+e[0],e[2]);
      }});
      var evals=d.emv.map(function(e){{return e[2];}});
      // Scaled from zero, so the smallest value (such as the least flow) still shows
      emvMin=Math.min(0,Math.min.apply(null,evals));
      emvMax=Math.max.apply(null,evals);
      if(emvMax===emvMin) emvMax=emvMin+1;
    }}

    // Nodes
    var circles=svg.querySelectorAll('.step-node');
    for(var i=0;i<circles.length;i++){{
      var el=circles[i];
      var lbl=el.getAttribute('data-label');
      el.removeAttribute('filter');
      el.setAttribute('stroke','none');
      if(removedN.has(lbl)){{
        el.setAttribute('opacity','0.35');
        el.setAttribute('fill',COL_RM);
        el.setAttribute('filter',GLOW_RM);
        el.setAttribute('r','{node_size:.1f}');
      }} else if(!vn.has(lbl)){{
        el.setAttribute('opacity','0');
        el.setAttribute('fill',COL_DEFAULT);
        el.setAttribute('r','{node_size:.1f}');
      }} else if(tv){{
        el.setAttribute('opacity','1');
        if(lbl===tv.current){{
          el.setAttribute('fill',COL_CURRENT);
          el.setAttribute('r','{node_size * 1.4:.1f}');
        }} else if(tvVisited.has(lbl)){{
          el.setAttribute('fill',COL_DEFAULT);
          el.setAttribute('r','{node_size:.1f}');
        }} else if(tvFrontier.has(lbl)){{
          el.setAttribute('fill',COL_FRONTIER);
          el.setAttribute('r','{node_size:.1f}');
        }} else {{
          el.setAttribute('fill',COL_UNVISITED);
          el.setAttribute('opacity','0.4');
          el.setAttribute('r','{node_size:.1f}');
        }}
      }} else if(hl){{
        el.setAttribute('opacity','1');
        el.setAttribute('r','{node_size:.1f}');
        if(hlAN.has(lbl)){{
          el.setAttribute('fill',COL_ACC);
          el.setAttribute('r','{node_size * 1.15:.1f}');
        }} else if(hlSN.has(lbl)){{
          el.setAttribute('fill',COL_ACC_SOFT);
          el.setAttribute('stroke',COL_ACC);
        }} else {{
          el.setAttribute('fill',COL_MUTED);
        }}
      }} else if(addedN.has(lbl)){{
        el.setAttribute('opacity','1');
        el.setAttribute('fill',COL_ADD);
        el.setAttribute('filter',GLOW_ADD);
        el.setAttribute('r','{node_size:.1f}');
      }} else if(selN.has(lbl)){{
        el.setAttribute('opacity','1');
        el.setAttribute('fill',COL_SEL);
        el.setAttribute('filter',GLOW_SEL);
        el.setAttribute('r','{node_size * 1.15:.1f}');
      }} else if(hasSel && selN.size>0){{
        el.setAttribute('opacity','0.35');
        el.setAttribute('fill',COL_DEFAULT);
        el.setAttribute('r','{node_size:.1f}');
      }} else if(mutN.has(lbl)){{
        el.setAttribute('opacity','1');
        el.setAttribute('fill',COL_DEFAULT);
        el.setAttribute('stroke',COL_MUT);
        el.setAttribute('r','{node_size:.1f}');
      }} else if(hasMut && mutN.size===0 && s.method.indexOf('node')!==-1){{
        el.setAttribute('opacity','1');
        el.setAttribute('fill',COL_DEFAULT);
        el.setAttribute('stroke',COL_MUT);
        el.setAttribute('r','{node_size:.1f}');
      }} else if(ng && ng.hasOwnProperty(lbl)){{
        el.setAttribute('opacity','1');
        el.setAttribute('fill',groupColor(ng[lbl]));
        el.setAttribute('r','{node_size:.1f}');
      }} else if(ng){{
        el.setAttribute('opacity','0.3');
        el.setAttribute('fill',COL_DEFAULT);
        el.setAttribute('r','{node_size:.1f}');
      }} else if(mv && mv.hasOwnProperty(lbl)){{
        var t=(mv[lbl]-mvMin)/(mvMax-mvMin);
        el.setAttribute('opacity','1');
        el.setAttribute('fill',metricColor(t));
        el.setAttribute('r',''+(({node_size:.1f})*(0.8+0.5*t)).toFixed(1));
      }} else if(mv){{
        el.setAttribute('opacity','0.3');
        el.setAttribute('fill',COL_DEFAULT);
        el.setAttribute('r','{node_size:.1f}');
      }} else {{
        el.setAttribute('opacity','1');
        el.setAttribute('fill',COL_DEFAULT);
        el.setAttribute('r','{node_size:.1f}');
      }}
    }}

    // Labels
    var labels=svg.querySelectorAll('.step-label');
    for(var i=0;i<labels.length;i++){{
      var el=labels[i];
      var lbl=el.getAttribute('data-label');
      if(removedN.has(lbl)){{
        el.setAttribute('opacity','0.4');
        el.setAttribute('fill',COL_RM);
      }} else if(!vn.has(lbl)){{
        el.setAttribute('opacity','0');
        el.setAttribute('fill','{th.label_color}');
      }} else if(tv && !tvVisited.has(lbl) && !tvFrontier.has(lbl) && lbl!==tv.current){{
        el.setAttribute('opacity','0.3');
        el.setAttribute('fill','{th.label_color}');
      }} else if(hl){{
        el.setAttribute('opacity',hlAN.has(lbl)||hlSN.has(lbl)?'1':'0.45');
        el.setAttribute('fill','{th.label_color}');
      }} else if(addedN.has(lbl)){{
        el.setAttribute('opacity','1');
        el.setAttribute('fill',COL_ADD);
      }} else if(selN.has(lbl)){{
        el.setAttribute('opacity','1');
        el.setAttribute('fill',COL_SEL);
      }} else if(hasSel && selN.size>0){{
        el.setAttribute('opacity','0.3');
        el.setAttribute('fill','{th.label_color}');
      }} else if(mv && mv.hasOwnProperty(lbl)){{
        el.setAttribute('opacity','1');
        el.setAttribute('fill','{th.label_color}');
      }} else if(mv){{
        el.setAttribute('opacity','0.3');
        el.setAttribute('fill','{th.label_color}');
      }} else {{
        el.setAttribute('opacity','1');
        el.setAttribute('fill','{th.label_color}');
      }}
    }}

    // Step-order numbers (traversal only)
    var orders=svg.querySelectorAll('.step-order');
    var sl=tv?tv.step_labels:{{}};
    for(var i=0;i<orders.length;i++){{
      var el=orders[i];
      var lbl=el.getAttribute('data-label');
      if(tv && sl[lbl]){{
        el.textContent=sl[lbl];
        el.setAttribute('opacity', lbl===tv.current?'1':'0.85');
      }} else {{
        el.textContent='';
        el.setAttribute('opacity','0');
      }}
    }}

    // Edges
    var edges=svg.querySelectorAll('.step-edge');
    for(var i=0;i<edges.length;i++){{
      var el=edges[i];
      var key=el.getAttribute('data-src')+'\\0'+el.getAttribute('data-tgt');
      el.removeAttribute('filter');
      if(el.tagName!=='polygon') el.setAttribute('stroke-opacity','0.4');
      if(removedE.has(key)){{
        el.setAttribute('opacity','0.4');
        el.setAttribute('stroke',COL_RM);
        el.setAttribute('stroke-width','{edge_width * 1.5:.1f}');
        el.setAttribute('stroke-dasharray','4 3');
        el.setAttribute('filter',GLOW_RM_E);
        if(el.hasAttribute('fill')&&el.tagName==='polygon') el.setAttribute('fill',COL_RM);
      }} else if(!ve.has(key)){{
        el.setAttribute('opacity','0');
        el.setAttribute('stroke',COL_EDGE);
        el.setAttribute('stroke-width','{edge_width:.1f}');
        el.removeAttribute('stroke-dasharray');
        if(el.hasAttribute('fill')&&el.tagName==='polygon') el.setAttribute('fill',COL_EDGE);
      }} else if(tv){{
        el.removeAttribute('stroke-dasharray');
        if(tv.current_edge && (key===tv.current_edge[0]+'\\0'+tv.current_edge[1]||(!directed && key===tv.current_edge[1]+'\\0'+tv.current_edge[0]))){{
          el.setAttribute('opacity','1');
          el.setAttribute('stroke',COL_CURRENT);
          el.setAttribute('stroke-width','{edge_width * 3:.1f}');
          if(el.hasAttribute('fill')&&el.tagName==='polygon') el.setAttribute('fill',COL_CURRENT);
        }} else if(tvTreeEdges.has(key)){{
          el.setAttribute('opacity','0.7');
          el.setAttribute('stroke',COL_TREE_EDGE);
          el.setAttribute('stroke-width','{edge_width * 2:.1f}');
          if(el.hasAttribute('fill')&&el.tagName==='polygon') el.setAttribute('fill',COL_TREE_EDGE);
        }} else {{
          el.setAttribute('opacity','0.15');
          el.setAttribute('stroke',COL_EDGE);
          el.setAttribute('stroke-width','{edge_width:.1f}');
          if(el.hasAttribute('fill')&&el.tagName==='polygon') el.setAttribute('fill',COL_EDGE);
        }}
      }} else if(hl){{
        el.removeAttribute('stroke-dasharray');
        var lvl=hlAE.has(key)?2:(hlSE.has(key)?1:0);
        var hc=lvl?COL_ACC:COL_EDGE;
        el.setAttribute('opacity',['0.2','0.55','1'][lvl]);
        if(lvl===2&&el.tagName!=='polygon') el.setAttribute('stroke-opacity','0.9');
        el.setAttribute('stroke',hc);
        var hw=[{edge_width:.1f},{edge_width * 1.6:.1f},{edge_width * 2.5:.1f}];
        el.setAttribute('stroke-width',''+hw[lvl]);
        if(el.hasAttribute('fill')&&el.tagName==='polygon') el.setAttribute('fill',hc);
      }} else if(addedE.has(key)){{
        el.setAttribute('opacity','1');
        el.setAttribute('stroke',COL_ADD);
        el.setAttribute('stroke-width','{edge_width * 2:.1f}');
        el.removeAttribute('stroke-dasharray');
        el.setAttribute('filter',GLOW_ADD_E);
        if(el.hasAttribute('fill')&&el.tagName==='polygon') el.setAttribute('fill',COL_ADD);
      }} else if(selE.has(key)){{
        el.setAttribute('opacity','1');
        el.setAttribute('stroke',COL_SEL);
        el.setAttribute('stroke-width','{edge_width * 2.5:.1f}');
        el.removeAttribute('stroke-dasharray');
        el.setAttribute('filter',GLOW_SEL_E);
        if(el.hasAttribute('fill')&&el.tagName==='polygon') el.setAttribute('fill',COL_SEL);
      }} else if(hasSel){{
        var dimEdge=true;
        if(selN.size>0 && selE.size===0){{
          var eSrc=el.getAttribute('data-src');
          var eTgt=el.getAttribute('data-tgt');
          if(selN.has(eSrc)&&selN.has(eTgt)) dimEdge=false;
        }}
        if(dimEdge){{
          el.setAttribute('opacity','0.15');
          el.setAttribute('stroke',COL_EDGE);
          el.setAttribute('stroke-width','{edge_width:.1f}');
          el.removeAttribute('stroke-dasharray');
          if(el.hasAttribute('fill')&&el.tagName==='polygon') el.setAttribute('fill',COL_EDGE);
        }} else {{
          el.setAttribute('opacity','1');
          el.setAttribute('stroke',COL_SEL);
          el.setAttribute('stroke-width','{edge_width * 1.8:.1f}');
          el.removeAttribute('stroke-dasharray');
          if(el.hasAttribute('fill')&&el.tagName==='polygon') el.setAttribute('fill',COL_SEL);
        }}
      }} else if(mutE.has(key)){{
        el.setAttribute('opacity','1');
        el.setAttribute('stroke',COL_MUT);
        el.setAttribute('stroke-width','{edge_width * 2:.1f}');
        el.removeAttribute('stroke-dasharray');
        if(el.hasAttribute('fill')&&el.tagName==='polygon') el.setAttribute('fill',COL_MUT);
      }} else if(emv && emv.has(key)){{
        var et=(emv.get(key)-emvMin)/(emvMax-emvMin);
        var ec=metricColor(et);
        el.setAttribute('opacity','1');
        el.setAttribute('stroke',ec);
        el.setAttribute('stroke-width',''+(({edge_width:.1f})*(1+3*et)).toFixed(1));
        el.removeAttribute('stroke-dasharray');
        if(el.hasAttribute('fill')&&el.tagName==='polygon') el.setAttribute('fill',ec);
      }} else if(emv){{
        el.setAttribute('opacity','0.3');
        el.setAttribute('stroke',COL_EDGE);
        el.setAttribute('stroke-width','{edge_width:.1f}');
        el.removeAttribute('stroke-dasharray');
        if(el.hasAttribute('fill')&&el.tagName==='polygon') el.setAttribute('fill',COL_EDGE);
      }} else if(hasMut && mutE.size===0 && s.method.indexOf('edge')!==-1){{
        el.setAttribute('opacity','1');
        el.setAttribute('stroke',COL_MUT);
        el.setAttribute('stroke-width','{edge_width * 1.8:.1f}');
        el.removeAttribute('stroke-dasharray');
        if(el.hasAttribute('fill')&&el.tagName==='polygon') el.setAttribute('fill',COL_MUT);
      }} else {{
        el.setAttribute('opacity','1');
        el.setAttribute('stroke',COL_EDGE);
        el.setAttribute('stroke-width','{edge_width:.1f}');
        el.removeAttribute('stroke-dasharray');
        if(el.hasAttribute('fill')&&el.tagName==='polygon') el.setAttribute('fill',COL_EDGE);
      }}
    }}

  }}
{_TIME_JS if time_frames is not None else ""}
  function applyStep(idx){{
    var s=STEPS[idx];
    if(TIME) drawTime(s); else drawStep(s);
    showPanel(s);

    slider.value=idx;
    counter.textContent=UNIT+' '+(idx+1)+' / '+STEPS.length;
    for(var t=0;t<tlSegs.length;t++){{
      tlSegs[t].classList.toggle('active',t===idx);
    }}
    for(var t=0;t<slItems.length;t++){{
      slItems[t].classList.toggle('active',t===idx);
    }}
    for(var t=0;t<notchEls.length;t++){{
      notchEls[t].classList.toggle('active',t===idx);
    }}
    // Highlight group bracket when a sub-step is active
    var activeGroup=s.group?s.group.id:null;
    var brackets=timeline.querySelectorAll('.tl-bracket');
    for(var t=0;t<brackets.length;t++){{
      var bg=parseInt(brackets[t].getAttribute('data-group'));
      brackets[t].style.opacity=bg===activeGroup?'1':'0.4';
    }}
    // Highlight group header in step list
    var grpHeaders=overlay.querySelectorAll('.sl-group-header');
    for(var t=0;t<grpHeaders.length;t++){{
      var hg=parseInt(grpHeaders[t].getAttribute('data-group'));
      grpHeaders[t].style.opacity=hg===activeGroup?'1':'0.6';
    }}
    if(overlay.classList.contains('visible')&&slItems[idx]){{
      slItems[idx].scrollIntoView({{block:'nearest',behavior:'smooth'}});
    }}
    var atEnd=idx>=STEPS.length-1;
    replayBtn.style.display=atEnd&&!playing?'inline-flex':'none';
    nextBtn.style.display=atEnd?'none':'inline-flex';
  }}

  function stopPlay(){{
    playing=false;
    playBtn.innerHTML='{_ICON_PLAY}';
    if(timer){{ clearInterval(timer); timer=null; }}
    var atEnd=cur>=STEPS.length-1;
    replayBtn.style.display=atEnd?'inline-flex':'none';
    nextBtn.style.display=atEnd?'none':'inline-flex';
  }}

  function getInterval(){{
    return parseInt(speedSel.value)||1200;
  }}
  function startPlay(){{
    playing=true;
    playBtn.innerHTML='{_ICON_PAUSE}';
    replayBtn.style.display='none';
    nextBtn.style.display='inline-flex';
    timer=setInterval(function(){{
      if(cur<STEPS.length-1){{ cur++; applyStep(cur); }}
      else {{ stopPlay(); }}
    }}, getInterval());
  }}

  prevBtn.addEventListener('click',function(){{
    stopPlay();
    if(cur>0){{ cur--; applyStep(cur); }}
  }});
  nextBtn.addEventListener('click',function(){{
    stopPlay();
    if(cur<STEPS.length-1){{ cur++; applyStep(cur); }}
  }});
  playBtn.addEventListener('click',function(){{
    if(playing){{ stopPlay(); }}
    else {{ if(cur>=STEPS.length-1){{ cur=0; }} startPlay(); }}
  }});
  replayBtn.addEventListener('click',function(){{
    stopPlay();
    cur=0;
    applyStep(cur);
  }});
  slider.addEventListener('input',function(){{
    stopPlay();
    cur=parseInt(this.value);
    applyStep(cur);
  }});
  speedSel.addEventListener('change',function(){{
    if(playing){{ clearInterval(timer); timer=setInterval(function(){{
      if(cur<STEPS.length-1){{ cur++; applyStep(cur); }}
      else {{ stopPlay(); }}
    }}, getInterval()); }}
  }});
  timeline.addEventListener('click',function(e){{
    var seg=e.target.closest('.tl-seg');
    if(!seg) return;
    var idx=parseInt(seg.getAttribute('data-idx'));
    if(isNaN(idx)) return;
    stopPlay();
    cur=idx;
    applyStep(cur);
  }});
  var overlayTimer=null;
  function showOverlay(){{
    clearTimeout(overlayTimer);
    overlay.classList.add('visible');
    if(slItems[cur]) slItems[cur].scrollIntoView({{block:'nearest',behavior:'instant'}});
  }}
  function scheduleHide(){{
    overlayTimer=setTimeout(function(){{ overlay.classList.remove('visible'); }},300);
  }}
  notches.addEventListener('mouseenter',showOverlay);
  notches.addEventListener('mouseleave',scheduleHide);
  overlay.addEventListener('mouseenter',function(){{ clearTimeout(overlayTimer); }});
  overlay.addEventListener('mouseleave',function(){{ overlay.classList.remove('visible'); }});
  notches.addEventListener('click',function(e){{
    var n=e.target.closest('.step-notch');
    if(!n) return;
    var idx=parseInt(n.getAttribute('data-idx'));
    if(isNaN(idx)) return;
    stopPlay(); cur=idx; applyStep(cur);
  }});
  overlay.addEventListener('click',function(e){{
    var item=e.target.closest('.sl-item');
    if(!item) return;
    var idx=parseInt(item.getAttribute('data-idx'));
    if(isNaN(idx)) return;
    stopPlay(); cur=idx; applyStep(cur);
  }});

  document.addEventListener('keydown',function(e){{
    if(!document.getElementById('{uid}')) return;
    if(e.target.tagName==='INPUT'||e.target.tagName==='TEXTAREA'||e.target.tagName==='SELECT') return;
    if(e.key==='ArrowRight'){{ nextBtn.click(); e.preventDefault(); }}
    else if(e.key==='ArrowLeft'){{ prevBtn.click(); e.preventDefault(); }}
    else if(e.key===' '){{ playBtn.click(); e.preventDefault(); }}
    else if(e.key==='Home'){{ stopPlay(); cur=0; applyStep(cur); e.preventDefault(); }}
    else if(e.key==='End'){{ stopPlay(); cur=STEPS.length-1; applyStep(cur); e.preventDefault(); }}
    else if(e.key==='l'||e.key==='L'){{ overlay.classList.toggle('visible'); e.preventDefault(); }}
  }});

  applyStep(0);
  new ResizeObserver(function(){{
    if(codePanel.clientWidth!==fitWidth){{ fitWidth=codePanel.clientWidth; fitPanel(); }}
  }}).observe(wrapper);
  {"startPlay();" if auto_play else ""}
}})();
</script>
</div>"""

    return colors.finish(svg_str, html, output)


# How a player of time (`Graph.time.play()` and `play_arrival()`) draws a frame, as `TIME`
# describes them: the nodes present, those idle in the window (or not yet reached) faded, and
# those new to it (or just reached) glowing; a line for each pair of nodes, as wide as the pair's
# count of edges; the hops of a journey that reach the nodes. And the tooltips, with the times of
# the edges and the nodes' lifetimes
_TIME_JS = r"""
  function esc(t){
    return String(t).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  }
  function keySet(list){
    return new Set((list||[]).map(function(e){ return e[0]+'\0'+e[1]; }));
  }
  function pairWidth(c){
    var most=TIME.most;
    return EDGE_W*(1+2.75*(most<=1?0:(c-1)/(most-1)));
  }
  function drawTime(s){
    var arrival=TIME.mode==='arrival';
    var vn=new Set(s.nodes), ve=keySet(s.edges), idle=new Set(s.idle||[]);
    var reached=new Set(s.reached||[]), fresh=new Set(s.fresh||[]), hops=keySet(s.hops);
    svg.querySelectorAll('.step-node').forEach(function(el){
      var lbl=el.getAttribute('data-label');
      el.removeAttribute('filter');
      el.setAttribute('stroke','none');
      el.setAttribute('r',NODE_R.toFixed(1));
      el.setAttribute('fill',COL_DEFAULT);
      if(!vn.has(lbl)){ el.setAttribute('opacity','0'); return; }
      el.setAttribute('opacity','1');
      if(arrival){
        if(reached.has(lbl)){
          el.setAttribute('fill',COL_SEL);
          if(fresh.has(lbl)) el.setAttribute('filter',GLOW_SEL);
        } else el.setAttribute('fill',COL_UNVISITED);
      } else if(idle.has(lbl)){
        el.setAttribute('fill',COL_UNVISITED);
        el.setAttribute('r',(NODE_R*0.8).toFixed(1));
      } else if(fresh.has(lbl)) el.setAttribute('filter',GLOW_ADD);
    });
    svg.querySelectorAll('.step-label').forEach(function(el){
      var lbl=el.getAttribute('data-label');
      var faded=arrival?!reached.has(lbl):idle.has(lbl);
      el.setAttribute('fill',arrival&&reached.has(lbl)?COL_SEL:COL_LABEL);
      el.setAttribute('opacity',!vn.has(lbl)?'0':faded?'0.45':'1');
    });
    svg.querySelectorAll('.step-order').forEach(function(el){
      el.textContent='';
      el.setAttribute('opacity','0');
    });
    svg.querySelectorAll('.step-edge').forEach(function(el){
      var key=el.getAttribute('data-src')+'\0'+el.getAttribute('data-tgt');
      var line=el.tagName!=='polygon', p=s.pairs[key];
      el.removeAttribute('filter');
      el.removeAttribute('stroke-dasharray');
      var color=COL_EDGE, op='0', w=EDGE_W;
      if(ve.has(key)){
        w=pairWidth(p?p[0]:1);
        op=arrival?'0.45':'1';
        if(hops.has(key)){ color=COL_SEL; op='1'; w=Math.max(w,EDGE_W*2.5); }
      }
      el.setAttribute('opacity',op);
      if(line){
        el.setAttribute('stroke',color);
        el.setAttribute('stroke-width',w.toFixed(2));
        el.setAttribute('stroke-opacity',color===COL_SEL?'0.9':'0.6');
      } else el.setAttribute('fill',color);
    });
  }
  function tipRows(head,rows){
    return '<div class="tt-label">'+esc(head)+'</div>'+rows.map(function(r){
      return '<div class="tt-state">'+esc(r)+'</div>';
    }).join('');
  }
  function timeNodeTip(lbl){
    var s=STEPS[cur], rows=[];
    if(TIME.life[lbl]) rows.push('lifetime: '+TIME.life[lbl]);
    if(TIME.mode==='arrival'){
      var r=TIME.reach[lbl];
      rows.push(r&&r[0]<=cur?r[1]:(cur<STEPS.length-1?'not reached yet':'not reached'));
    } else if((s.idle||[]).indexOf(lbl)!==-1) rows.push('no edges in this window');
    else if((s.fresh||[]).indexOf(lbl)!==-1) rows.push('first in this window');
    return tipRows(lbl,rows);
  }
  function timeText(i){ return i<0?'untimed':TIME.times[i]; }
  function timeEdgeTip(src,tgt){
    var s=STEPS[cur], key=src+'\0'+tgt, p=s.pairs[key], rows=[];
    if(TIME.mode==='arrival' && keySet(s.hops).has(key)) rows.push(TIME.hops[key]);
    if(p){
      if(p[0]===1) rows.push(p[1]<0?'untimed':'time: '+timeText(p[1]));
      else {
        rows.push('edges: '+p[0].toLocaleString());
        rows.push('first: '+timeText(p[1]));
        rows.push('last: '+timeText(p[2]));
      }
    }
    return tipRows(src+(directed?' \u2192 ':' \u2013 ')+tgt,rows);
  }
"""


check_arguments(StepPlayer)
check_module(__name__, ["runtime_tags", "set_runtime", "write_runtime"])
