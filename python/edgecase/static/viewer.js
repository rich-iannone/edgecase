// The EdgeCase viewer: a plot's scene drawn with WebGL 2, to pan and zoom.
//
// `mount(root, buffer, options)` draws the payload in `buffer` (see `src/scene/payload.rs`) in
// the element `root`. The nodes' positions, radii and colors live in textures, read by index;
// an edge is one instance of a triangle strip along its curve, and a node one instance of a
// quad. The source stays ASCII, since a saved file may not say that it's UTF-8.
//
// It is also the runtime of the `<ec-graph>` element, which mounts a plot from what it holds, and
// which a page defines once, from its own copy of this module or the first that a plot carries.
// A browser keeps only about 16 WebGL contexts on a page, so a plot lets its context go while it
// is out of view, and the plots in view hold 12 at most, the one drawn longest ago giving its
// context up for another. One without its context shows a still image of its last frame, and
// takes a context up again as it comes back into view or is pointed at, as it does after a lost
// context.
//
// Edges add their density, -ln(1 - opacity) each, and their density-weighted color into a
// half-float buffer, which a full-screen pass draws over the background as 1 - exp(-density),
// the opacity that SVG strokes of the same opacity stacked up would have. The raster backend
// draws edges the same way. Since the density adds up, a view can be drawn progressively: a
// moving view draws a share of the edges, scaled up to stand for all of them, and the rest are
// added over the frames that follow once it stops. With the log tone, as the raster's, the pass
// shows the density by its logarithm instead, opaque at the view's densest pixel, which a pyramid
// of maxima finds on the GPU.

const TEX_W = 2048; // texels per row; the shaders shift by 11
// The edges that a frame of a moving view draws to start with, and the least that it comes down
// to, as the frames' times size it (see `frameBudget()`)
const BUDGET = 150000;
const BUDGET_MIN = 20000;
const ZOOM_MIN = 0.25;
const ZOOM_MAX = 1000;
const CANVAS_MAX = 4096; // the canvas's longer side, in pixels
// In 3D, nodes within this share of the eye's distance from it aren't drawn, and those behind the
// target fade toward the background in this many steps (see `SPACE`)
const NEAR = 0.1;
const FADE_STEPS = 16;
// The legend folds into a button when it would take more of the box's height than this, or be
// wider than the box
const LEGEND_SHARE = 0.35;
// A node or an edge is under the pointer when it is drawn within this many pixels of it
const HIT = 4;
// The controls' panel is this wide, and docks beside the drawing in a box at least this wide
const PANEL_W = 312;
const DOCK_MIN = 840;
// A view or filters changing are told to the host once they have kept still this many ms
const SETTLE = 150;
// What a 3D camera kept still waits for (the labels' order and the picker) is made this many ms at
// a time, so that a drag begun meanwhile moves at once
const STILL_MS = 8;

// The buttons' icons, as paths on a 16 by 16 grid, stroked in the text color
const ICONS = {
  in: "M8 3v10M3 8h10",
  out: "M3 8h10",
  fit: "M8 2.5a5.5 5.5 0 1 0 0 11a5.5 5.5 0 1 0 0-11M8 8h.01",
  camera: "M2.5 5.5h2.75l1.25-2h3l1.25 2h2.75v7h-11zM8 6.75a2.25 2.25 0 1 0 0 4.5a2.25 2.25 0 1 0 0-4.5",
  full: "M2.5 6V2.5H6M10 2.5h3.5V6M13.5 10v3.5H10M6 13.5H2.5V10",
  exit: "M6 2.5V6H2.5M10 2.5V6h3.5M13.5 10H10v3.5M2.5 10H6v3.5",
  legend: "M6.5 4.5h7M6.5 8h7M6.5 11.5h7M3 4.5h.01M3 8h.01M3 11.5h.01",
  settings: "M2.5 4.5h6M12 4.5h1.5M2.5 11.5h1.5M8 11.5h5.5M10 2.5v4M6 9.5v4",
  close: "M4 4l8 8M12 4l-8 8",
  reset: "M3.5 8a4.5 4.5 0 1 0 1.5-3.35M3.5 2.5v3h3",
  search: "M7 2.5a4.5 4.5 0 1 0 0 9a4.5 4.5 0 1 0 0-9M10.5 10.5l3 3",
  lasso: "M8 2.5c3 0 5.5 1.5 5.5 3.5S11 9.5 8 9.5S2.5 8 2.5 6S5 2.5 8 2.5M5 9.1c-.8.9-.8 2 0 2.6s1.2 1.4.5 2.3",
  play: "M5 3.5v9l7.5-4.5z",
  pause: "M5.5 3.5v9M10.5 3.5v9",
};
const icon = (path) => `<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true"><path d="${path}" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const el = (tag, className, text) => {
  const e = document.createElement(tag);
  if (className) e.className = className;
  if (text !== undefined) e.textContent = text;
  return e;
};

// The header of `buffer`, in the payload's format, and `column(name)`, a view of a column of it;
// a column left out of it is a number, or null
function ecv1(buffer) {
  const bytes = new Uint8Array(buffer);
  if (String.fromCharCode(...bytes.subarray(0, 4)) !== "ECV1") throw new Error("Not a viewer payload");
  const len = new DataView(buffer).getUint32(4, true);
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + len)));
  const column = (name) => {
    const c = header.columns[name];
    if (!c) return header.constants[name] ?? null;
    return new (c.type === "f32" ? Float32Array : Uint32Array)(buffer, c.offset, c.length);
  };
  return { header, column };
}

// The payload's header and columns, as views of `buffer`; a column left out of it is a number.
// The filters' columns are under their names in `header.filters`
export function parse(buffer) {
  const { header, column } = ecv1(buffer);
  const names = ["x", "y", "z", "r", "fill", "border", "border_width", "border_opacity", "order", "node_level",
    "src", "tgt", "color", "width", "opacity", "bow", "loop_size", "level", "base_width", "label_order",
    "label_color", "node_id", "node_id_hi", "base_fill", "base_border", "base_color", "base_label_order",
    "node_key", "edge_key", "cluster", "node_group", "group_parent"];
  for (const f of header.filters ?? []) names.push(f.column);
  return { header, ...Object.fromEntries(names.map((name) => [name, column(name)])) };
}

// The columns of a level's chunk (see `src/scene/chunks.rs`), under what they have one entry for:
// the header's count of the children, the child blocks, the child nodes, the edges among them and
// the links outside
const CHUNK_COLUMNS = {
  children: ["x", "y", "z", "r", "size", "fill", "border", "label_color", "label_order"],
  blocks: ["block"],
  nodes: ["node_id", "node_id_hi", "member"],
  edges: ["src", "tgt", "links"],
  outside: ["out_child", "out_block", "out_node", "out_from", "out_into"],
};

// A level's chunk: its header and columns, as views of `buffer`, with a column left out of it
// filled with its value (but "label_color", which a plot without labels has none of, and "z",
// which a 2D one has none of)
function parseChunk(buffer) {
  const { header, column } = ecv1(buffer);
  const out = { header };
  for (const [count, names] of Object.entries(CHUNK_COLUMNS)) {
    for (const name of names) {
      const c = column(name);
      if (typeof c === "number") {
        out[name] = new ("xyzr".includes(name) ? Float32Array : Uint32Array)(header[count]).fill(c);
      } else if (c) out[name] = c;
    }
  }
  return out;
}

// The levels of a summary that opens, from the index in its payload's header (`levels`), the
// page's scripts of their chunks (`ec-chunks`) and of their tooltips (`ec-level-tips`), with
// where each block's is in them (`data-index`), and the members' table's (`data-members`), and
// `host`, which has those that the page doesn't (see `kernelLevels()` and
// `fileLevels()`), or null: the index, with
//
// - `has(b)`, whether block b's chunk is in the page or the host has it;
// - `chunk(b)`, block b's chunk, decoded the first time it is asked for and then kept, or null for
//   a block not drawn, or one that the host hasn't sent yet;
// - `want(b, key)`, block b's chunk asked for of the host, unless it is here, those wanted most
//   (by `key`) first, a few at a time, and `loading(b)`, whether it is on its way. Those wanted
//   but not asked for are forgotten, to be wanted again at the next frame, which each chunk's
//   coming draws: `onload(b)` is called as block b's comes, or the members' table ("members");
// - `opened(b)`, the host told once that block b opens, for one that gets its children ready;
// - `members()`, the members' table, or null without one: its header, and once it is here
//   (`ready`), its columns by name: each member's finest block, swatch and values;
// - `tips(b)`, the tooltips of block b's children, as a promise of their table, or of null.
//
// In the page, each chunk is a run of the script's base64 of its own, as its start and length are
// multiples of 3, and each block's tooltips are gzipped on their own
function levelChunks(index, script, tipScript, host = null) {
  if (!index) return null;
  const kept = new Map(), tipsKept = new Map(), sent = new Map(), wanted = new Map(), failed = new Set(), told = new Set();
  // Where each block's chunk and tooltips are in their scripts, as `[block, start, length]`
  const runs = (s) => new Map(JSON.parse(s?.dataset.index ?? "[]").map(([b, ...at]) => [b, at]));
  const where = runs(script), tipWhere = runs(tipScript);
  let text = null, table, tipText = null, inflight = 0, pumping = false;
  const bytesOf = ([start, len]) => {
    text ??= script.textContent.trim();
    return fromBase64(text.slice((start / 3) * 4, ((start + len) / 3) * 4)).buffer;
  };
  const unzip = async (bytes) => {
    if (!bytes || typeof DecompressionStream === "undefined") return null;
    try {
      const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
      return JSON.parse(await new Response(stream).text());
    } catch (_) {
      return null;
    }
  };
  // Block b's chunk and its tooltips gzipped, of the host
  const ask = (b) => {
    if (!sent.has(b)) {
      inflight++;
      sent.set(b, host.ask(b)
        .then(([chunk, tips]) => {
          kept.set(b, parseChunk(chunk));
          return tips && tips.byteLength ? new Uint8Array(tips) : null;
        })
        .catch(() => {
          failed.add(b);
          return null;
        })
        .finally(() => {
          inflight--;
          levels.onload?.(b);
          pump();
        }));
    }
    return sent.get(b);
  };
  const pump = () => {
    pumping = false;
    while (inflight < LEVELS_ASKED && wanted.size) {
      let best = -1, most = -Infinity;
      for (const [b, key] of wanted) if (key > most) [best, most] = [b, key];
      wanted.delete(best);
      ask(best);
    }
    wanted.clear();
  };
  const levels = {
    ...index,
    onload: null,
    has: (b) => !!index.drawn[b] && (where.has(b) || (host !== null && !failed.has(b))),
    chunk(b) {
      if (kept.has(b)) return kept.get(b);
      const at = where.get(b);
      if (!at) return null;
      kept.set(b, parseChunk(bytesOf(at)));
      return kept.get(b);
    },
    want(b, key) {
      if (!host || !index.drawn[b] || kept.has(b) || where.has(b) || sent.has(b)) return;
      wanted.set(b, Math.max(key, wanted.get(b) ?? -Infinity));
      if (!pumping) {
        pumping = true;
        queueMicrotask(pump);
      }
    },
    loading: (b) => sent.has(b) && !kept.has(b) && !failed.has(b),
    opened(b) {
      if (told.has(b)) return;
      told.add(b);
      host?.opened?.(b);
    },
    members() {
      if (table !== undefined) return table;
      table = null;
      if (!index.members) return table;
      table = { header: index.members, home: null, key: 0, ready: false };
      const fill = (buffer) => {
        const { header, column } = ecv1(buffer);
        Object.assign(table, { home: column("home"), key: column("key") ?? 0, ready: true });
        for (const f of header.filters) table[f.column] = column(f.column);
      };
      const at = JSON.parse(script?.dataset.members ?? "null");
      if (at) fill(bytesOf(at));
      else if (host) {
        host.ask("members").then(([buffer]) => {
          fill(buffer);
          levels.onload?.("members");
        }, () => {});
      }
      return table;
    },
    tips(b) {
      if (!tipsKept.has(b)) {
        tipsKept.set(b, (async () => {
          const at = tipWhere.get(b);
          if (!at) return unzip(host && index.drawn[b] ? await ask(b) : null);
          tipText ??= tipScript.textContent.trim();
          // The run's whole groups of 3 bytes, less the padding after the gzip's own
          const run = tipText.slice((at[0] / 3) * 4, Math.ceil((at[0] + at[1]) / 3) * 4);
          return unzip(fromBase64(run).subarray(0, at[1]));
        })());
      }
      return tipsKept.get(b);
    },
  };
  return levels;
}

// The host of the levels of the plot `root` that its page doesn't hold, as its `ec-level-host`
// script names it: the kernel of the widget that `render()` put it in (`root.ecModel`), or the
// files beside the saved page; or null for none
function levelHost(root) {
  const script = root.querySelector?.("script.ec-level-host");
  if (!script) return null;
  const spec = JSON.parse(script.textContent);
  if (spec.from === "kernel") return root.ecModel?.send ? kernelLevels(root.ecModel) : null;
  return spec.from === "files" ? fileLevels(spec) : null;
}

// The most chunks asked for of a host at once
const LEVELS_ASKED = 3;

// The host of a widget's levels: its kernel, which builds each block's chunk as it is asked for
// (see `Levels` in `reduction.py`), its replies as messages of the widget's model (`model`), the
// chunk's bytes and its tooltips gzipped in their buffers. One for each model, which its views
// share
const kernelHosts = new WeakMap();
function kernelLevels(model) {
  if (kernelHosts.has(model)) return kernelHosts.get(model);
  const waiting = new Map();
  // Each buffer comes as a view, perhaps of more, which a chunk's columns can't be views of
  const own = (v) => v.buffer.slice(v.byteOffset, v.byteOffset + v.byteLength);
  model.on("msg:custom", (msg, buffers) => {
    if (msg?.type !== "levels") return;
    const key = msg.members ? "members" : msg.block, w = waiting.get(key);
    if (!w) return;
    waiting.delete(key);
    if (msg.error) w.reject(new Error(msg.error));
    else w.resolve((buffers ?? []).map(own));
  });
  const host = {
    ask(key) {
      if (!waiting.has(key)) {
        let settle;
        const promise = new Promise((resolve, reject) => (settle = { resolve, reject }));
        waiting.set(key, { ...settle, promise });
        model.send(key === "members" ? { type: "levels", members: true } : { type: "levels", block: key });
      }
      return waiting.get(key).promise;
    },
    // That block b opens, for the kernel to lay out its children's pieces ahead
    opened: (b) => model.send({ type: "levels", opened: b }),
  };
  kernelHosts.set(model, host);
  return host;
}

// The host of a saved page's levels: its files beside it (`spec.path`, as `save()` writes them),
// a script for each block's chunk and one for the members' table, each calling
// `document.currentScript.ecLevel()` with its parts in base64, which work from a server and from
// the file system alike; `spec.v` tells this page's from those of another saved there before
function fileLevels(spec) {
  return {
    ask(key) {
      return new Promise((resolve, reject) => {
        const s = document.createElement("script");
        s.ecLevel = (...parts) => resolve(parts.map((p) => (p == null ? null : fromBase64(p).buffer)));
        s.onerror = () => {
          s.remove();
          reject(new Error(`No file ${s.src}`));
        };
        s.onload = () => {
          s.remove();
          reject(new Error(`No levels in ${s.src}`));
        };
        s.src = `${spec.path}${key === "members" ? "members" : `level-${key}`}.js?v=${encodeURIComponent(spec.v ?? "")}`;
        document.head.append(s);
      });
    },
  };
}

// A summary's blocks open as they are zoomed into: one opens where its disc is drawn more than
// `OPEN_PX` pixels in radius and some of it is in view, and closes below half that, the largest
// on screen first, while the nodes and blocks drawn are at most `OPEN_MAX`. It opens over
// `OPENING` ms, its children growing from its middle as its fill fades by `OPEN_FADE` to its
// outline, and closes the other way
const OPEN_PX = 64, OPEN_MAX = 200000, OPENING = 250, OPEN_FADE = 0.92;
// How near to opening a block is asked for ahead, where a host has the chunks: its disc this
// share of `OPEN_PX` in radius, for one whose piece has up to `AHEAD_SIZE` children (see
// `pieceSize()`), and for a larger one, which its host takes longer to lay out, down to a
// quarter of `OPEN_PX` at ten times that
const LEVELS_AHEAD = 0.5, AHEAD_SIZE = 2000;
const aheadAt = (size) => (OPEN_PX * LEVELS_AHEAD) / 2 ** Math.min(Math.max(Math.log10(size / AHEAD_SIZE), 0), 1);
// The children of block b's piece, its child blocks and the members in it but in none of them,
// from the levels' sizes (0 without them)
const pieceSizes = new WeakMap();
function pieceSize(levels, b) {
  if (!pieceSizes.has(levels)) {
    const sizes = levels.sizes ?? [], s = Float64Array.from(sizes);
    for (let c = 0; c < s.length; c++) if (levels.parent[c] !== null) s[levels.parent[c]] -= sizes[c] - 1;
    pieceSizes.set(levels, s);
  }
  return pieceSizes.get(levels)[b] ?? 0;
}
const NO_NODE = 0xffffffff;
const easeInOut = (u) => (u < 0.5 ? 4 * u ** 3 : 1 - (2 - 2 * u) ** 3 / 2);

// The blocks' tree, from the levels' index: the end of each block's run of its descendants,
// which follow it, and whether block a holds block b
function levelTree(levels) {
  const ends = Uint32Array.from({ length: levels.blocks }, (_, b) => b + 1);
  for (let b = levels.blocks - 1; b >= 0; b--) {
    const p = levels.parent[b];
    if (p !== null) ends[p] = Math.max(ends[p], ends[b]);
  }
  return { ends, holds: (a, b) => a <= b && b < ends[a] };
}

// The blocks to open for a view of the scene `base` (its middle, `cx` and `cy`, its pixels per
// unit, `px`, and its size in pixels, `cw` and `ch`), with those open now (`open`) closing only
// below half the size: the largest on screen first, those opened by a click (`pinned`) before
// all, and none closed by one (`shut`, from which those drawn small are taken out), nor one with
// none of its members shown (`empty`, 1 for each, or null), each one's parent before it, while
// they fit in `OPEN_MAX`. Where a host has the chunks, those that aren't here yet are asked for
// (see `levelChunks()`), and those near opening ahead. In 3D, `v.eye` is the camera, as
// `eyeFor()` has it, and `v` the flat scene that it draws in: a block's sphere is laid out in
// the scene's space, and its size is its radius as the eye sees it, so that one far behind the
// target, or behind the eye, stays closed (but for one opened by a click)
function levelWant(base, levels, v, pinned, shut, open, empty = null) {
  const want = new Set(), heap = [];
  const above = (i, j) => heap[i][0] > heap[j][0];
  const swap = (i, j) => ([heap[i], heap[j]] = [heap[j], heap[i]]);
  // Where a sphere is drawn, in pixels of the canvas's box: its middle and radius, or null where
  // the eye doesn't see it
  const e = v.eye;
  const onScreen = e
    ? (x, y, z, r) => {
        const [tx, ty, tz] = e.target, [sy, cy, sp, cp] = e.turn, [ax, ay, dist, focal] = e.eye;
        const qx = x - tx, qy = y - ty, qz = z - tz;
        const t = sy * qx + cy * qz, w = sp * qy + cp * t, ahead = dist - w;
        if (ahead < NEAR * dist) return null;
        const s = focal / ahead;
        return [v.cw / 2 + (ax + (cy * qx - sy * qz) * s - v.cx) * v.px, v.ch / 2 + (ay + (cp * qy - sp * t) * s - v.cy) * v.px,
          r * e.root * (dist / ahead) * v.px];
      }
    : (x, y, z, r) => [v.cw / 2 + (x - v.cx) * v.px, v.ch / 2 + (y - v.cy) * v.px, r * v.px];
  const push = (b, x, y, z, r) => {
    const drawn = onScreen(x, y, z, r);
    heap.push([pinned.has(b) ? Infinity : drawn ? drawn[2] : 0, b, x, y, z, r, drawn]);
    for (let i = heap.length - 1; i > 0 && above(i, (i - 1) >> 1); i = (i - 1) >> 1) swap(i, (i - 1) >> 1);
  };
  const pop = () => {
    const top = heap[0], last = heap.pop();
    if (heap.length) {
      heap[0] = last;
      for (let i = 0; ;) {
        const a = 2 * i + 1, b = a + 1;
        const k = b < heap.length && above(b, a) ? b : a;
        if (k >= heap.length || !above(k, i)) break;
        swap(i, k);
        i = k;
      }
    }
    return top;
  };
  const n = base.header.nodes, z0 = base.z ?? 0;
  for (let i = 0; i < n; i++) {
    const b = levels.top[i];
    if (b !== null && at(base.hidden, i) < 1) push(b, at(base.x, i), at(base.y, i), at(z0, i), at(base.r, i));
  }
  let count = n;
  while (heap.length) {
    const [, b, x, y, z, r, drawn] = pop();
    const [sx, sy, size] = drawn ?? [0, 0, 0];
    if (size < OPEN_PX / 2) shut.delete(b);
    const seen = drawn !== null && sx + size > 0 && sx - size < v.cw && sy + size > 0 && sy - size < v.ch;
    if (empty?.[b]) continue;
    if (!pinned.has(b) && (shut.has(b) || !seen || size <= (open.has(b) ? OPEN_PX / 2 : OPEN_PX))) {
      // One coming near opening, asked for ahead where a host has the chunks
      if (seen && !shut.has(b) && size > aheadAt(pieceSize(levels, b))) levels.want?.(b, size);
      continue;
    }
    const c = levels.chunk(b);
    // One to open whose chunk isn't here yet, asked for before those ahead
    if (!c) levels.want?.(b, pinned.has(b) ? Infinity : size + 1e12);
    if (!c || count + c.header.children > OPEN_MAX) continue;
    count += c.header.children;
    want.add(b);
    for (let j = 0; j < c.header.blocks; j++) push(c.block[j], x + r * c.x[j], y + r * c.y[j], c.z ? z + r * c.z[j] : z, r * c.r[j]);
  }
  return want;
}

// The scene `base` with the blocks of `open` opened (each one's parent open, or itself a top
// block, to how far it is open, from 0 to 1): the scene's nodes, then each open block's children,
// the blocks in order, as their chunks have them, where `placeLevels()` puts them. Its edges draw
// each of the graph's edges once, between the closed blocks or the nodes drawn that hold its
// ends, those between the same two as one edge as wide as the summary's are for as many links:
// the scene's own between two closed top blocks, a chunk's among its children where neither is
// open, and the links out of its children that are closed, or nodes, to the outermost closed
// block that holds the other end, or the node there where its block is open. Where the other end
// is a closed block or a node of a piece that doesn't hold this one, and this child is a block or
// that end a node, the pieces on both sides have it, and the one numbered first draws it. While
// some blocks open or close (those not open all the way, and the blocks in them), the edges drawn
// with them closed are there too, to fade out as the others fade in (`kinds`: 1 for those drawn
// with them open, 2 with them closed, and 3 for both). `look` has the width that the summary's
// edges are by, the color, the opacity and the bow of the edges that aren't its own, the
// members hidden (`hide`, 1 for each one hidden, or null for none), and the blocks with none of
// their members shown (`empty`, as `levelWant()` has them), drawn in the colors of `muted` (a
// fill and a border, or null for their own) without their edges
function levelScene(base, levels, tree, open, look) {
  const steps = levelSteps(base, levels, tree, open, look);
  for (;;) {
    const { done, value } = steps.next();
    if (done) return value;
  }
}

// The steps that make `levelScene()`'s scene, a slice of about `SLICE_WORK` of its nodes or
// edges each, so that the frames go on meanwhile; `open` is read as they start. `openFor()` makes
// them for `SLICE_MS` a frame
const SLICE_WORK = 4096, SLICE_MS = 4;
function* levelSteps(base, levels, tree, open, look) {
  const { header } = base, n = header.nodes, directed = header.directed;
  open = new Map(open);
  const blocks = [...open.keys()].sort((a, b) => a - b);
  let N = n, work = 0;
  for (const b of blocks) N += levels.chunk(b).header.children;
  // Each child's parent's disc and place in it, and each node's block (-1 for a node of the
  // graph) and top node of the scene
  const up = new Int32Array(N).fill(-1), block = new Int32Array(N).fill(-1), root = new Uint32Array(N);
  const rel = new Float32Array(4 * N), fill = new Uint32Array(N), border = new Uint32Array(N);
  const labelColor = base.label_color == null ? null : new Uint32Array(N);
  const names = [], disc = new Map(), first = new Map();
  for (let i = 0; i < n; i++) {
    root[i] = i;
    fill[i] = at(base.fill, i);
    border[i] = at(base.border, i);
    if (labelColor) labelColor[i] = at(base.label_color, i);
    const b = levels.top[i];
    if (b !== null) {
      block[i] = b;
      disc.set(b, i);
    }
  }
  let k = n;
  for (const b of blocks) {
    const c = levels.chunk(b), h = c.header, u = disc.get(b);
    first.set(b, k);
    for (let j = 0; j < h.children; j++, k++) {
      if (++work % SLICE_WORK === 0) yield;
      up[k] = u;
      root[k] = root[u];
      [rel[4 * k], rel[4 * k + 1], rel[4 * k + 2], rel[4 * k + 3]] = [c.x[j], c.y[j], c.z ? c.z[j] : 0, c.r[j]];
      fill[k] = c.fill[j];
      border[k] = c.border[j];
      if (labelColor) labelColor[k] = c.label_color ? c.label_color[j] : labelColor[u];
      if (j < h.blocks) {
        block[k] = c.block[j];
        disc.set(c.block[j], k);
        if (look.muted && look.empty?.[c.block[j]]) [fill[k], border[k]] = look.muted;
      }
      names.push(h.names[j]);
    }
  }
  // Drawn in the scene's order, the children over it; labelled the deepest blocks' children first
  const order = new Uint32Array(N), labelOrder = new Uint32Array(N);
  for (let i = 0; i < N; i++) order[i] = i < n && base.order ? base.order[i] : i;
  let q = 0;
  for (let p = blocks.length - 1; p >= 0; p--) {
    const c = levels.chunk(blocks[p]), f = first.get(blocks[p]);
    for (let j = 0; j < c.header.children; j++) labelOrder[q++] = f + c.label_order[j];
  }
  for (let i = 0; i < n; i++) labelOrder[q++] = base.label_order == null ? i : at(base.label_order, i);

  // The edges, by their ends: each one's ends, links, the scene's edge (-1 for none) and kinds
  const index = new Map(), ea = [], eb = [], links = [], own = [], kind = [];
  const add = (a, b, count, j, tag) => {
    if (!directed && a > b) [a, b] = [b, a];
    const key = a * N + b;
    let e = index.get(key);
    if (e === undefined) {
      e = ea.length;
      index.set(key, e);
      ea.push(a);
      eb.push(b);
      links.push(0);
      own.push(j);
      kind.push(0);
    }
    kind[e] |= tag;
    // Counted with the blocks open, or else closed
    if (tag === 1 || kind[e] === 2) links[e] += count;
  };
  const collect = function* (set, tag) {
    // The outermost closed block of those that hold block h, h among them, or -1
    const outer = (h) => {
      let t = -1;
      for (let x = h; x !== null; x = levels.parent[x]) if (!set.has(x)) t = x;
      return t;
    };
    for (let j = 0; j < header.edges; j++) {
      if (++work % SLICE_WORK === 0) yield;
      const bs = levels.top[at(base.src, j)], bt = levels.top[at(base.tgt, j)];
      if ((bs === null || !set.has(bs)) && (bt === null || !set.has(bt))) add(at(base.src, j), at(base.tgt, j), 0, j, tag);
    }
    for (const b of blocks) {
      if (!set.has(b)) continue;
      const c = levels.chunk(b), h = c.header, f = first.get(b), nb = h.blocks;
      const shut = (x) => x >= nb || !set.has(c.block[x]);
      for (let e = 0; e < h.edges; e++) {
        if (++work % SLICE_WORK === 0) yield;
        if (shut(c.src[e]) && shut(c.tgt[e])) add(f + c.src[e], f + c.tgt[e], c.links[e], -1, tag);
      }
      for (let o = 0; o < h.outside; o++) {
        if (++work % SLICE_WORK === 0) yield;
        const x = c.out_child[o], hb = c.out_block[o], w = c.out_node[o];
        if (!shut(x)) continue;
        const t = outer(hb);
        let other, piece;
        if (t >= 0) [other, piece] = [disc.get(t), levels.parent[t]];
        else if (w !== NO_NODE) [other, piece] = [first.get(hb) + w, hb];
        else continue;
        if (other === undefined) continue;
        if (!(piece === null || tree.holds(piece, b) || (x >= nb && t >= 0) || b < piece)) continue;
        const from = c.out_from[o], into = c.out_into[o];
        if (!directed) add(f + x, other, from + into, -1, tag);
        else {
          if (from) add(f + x, other, from, -1, tag);
          if (into) add(other, f + x, into, -1, tag);
        }
      }
    }
  };
  yield* collect(open, 1);
  // Those open all the way, in blocks open all the way
  const steady = new Set();
  for (const b of blocks) {
    const p = levels.parent[b];
    if (open.get(b) >= 1 && (p === null || steady.has(p))) steady.add(b);
  }
  if (steady.size < blocks.length) yield* collect(steady, 2);
  yield;

  // In a random order past `BUDGET_MIN`, as the scene's own are (see `shuffleEdges()`)
  const M = ea.length, most = Math.max(levels.links, 1), perm = M > BUDGET_MIN ? yield* shuffling(M) : null;
  const hidden = Float32Array.from(root, (i) => (at(base.hidden, i) >= 1 ? 1 : 0));
  // And the members that the filters or the legend hide (`look.hide`, by their places among the
  // tree's nodes)
  if (look.hide) {
    for (const b of blocks) {
      const c = levels.chunk(b), h = c.header, f = first.get(b) + h.blocks;
      for (let j = 0; j < h.nodes; j++) if (look.hide[c.member[j]]) hidden[f + j] = 1;
    }
  }
  const gone = (k) => hidden[k] || (block[k] >= 0 && look.empty?.[block[k]]);
  const src = new Uint32Array(M), tgt = new Uint32Array(M), color = new Uint32Array(M);
  const width = new Float32Array(M), gain = new Float32Array(M), bow = new Float32Array(M);
  const loopSize = new Float32Array(M), edgeBase = new Int32Array(M), kinds = new Uint8Array(M);
  const counts = new Uint32Array(M);
  yield;
  for (let q = 0; q < M; q++) {
    if (++work % SLICE_WORK === 0) yield;
    const e = perm ? perm[q] : q, j = own[e];
    [src[q], tgt[q], edgeBase[q], kinds[q], counts[q]] = [ea[e], eb[e], j, kind[e], links[e]];
    if (j >= 0) {
      [color[q], width[q], gain[q]] = [at(base.color, j), at(base.width, j), at(base.opacity, j)];
      [bow[q], loopSize[q]] = [at(base.bow ?? 0, j), at(base.loop_size ?? 1, j)];
    } else {
      color[q] = look.color;
      width[q] = look.width * Math.min(2.5, Math.max(0.5, (2.5 * links[e]) / most));
      gain[q] = gone(ea[e]) || gone(eb[e]) ? 0 : look.opacity;
      [bow[q], loopSize[q]] = [look.bow, 1];
    }
  }
  const col = (c) => Float32Array.from(root, (i) => at(c, i));
  return {
    header: { nodes: N, edges: M, directed },
    origin: base.z == null ? [0, 0] : [0, 0, 0],
    x: new Float64Array(N), y: new Float64Array(N), r: new Float64Array(N), z: base.z == null ? null : new Float64Array(N),
    fill, border, border_width: col(base.border_width), border_opacity: col(base.border_opacity), hidden,
    order, label_order: labelOrder, label_color: labelColor,
    src, tgt, color, width, opacity: gain.slice(), bow: bow.every((b) => b === bow[0]) ? (bow[0] ?? 0) : bow,
    loop_size: loopSize,
    // What `placeLevels()` needs, each open block's first child, the children's names, and each
    // edge's in the scene `base` (or -1), or else the graph's edges it is; and the blocks it has,
    // and those of them moving (not open all the way, or in one that isn't), whose edges drawn
    // closed are there too
    base, up, rel, block, disc, gain, kinds, first, names, edgeBase, links: counts,
    blocks: new Set(blocks), moving: new Set(blocks.filter((b) => !steady.has(b))),
  };
}

// Where `levelScene()`'s nodes are drawn, its blocks as far open as `open` has them, eased by
// `ease`: the scene's nodes where they are, each child at its place in its parent's disc (in 3D,
// its sphere, where the scene has a z), as far from its middle and as large as the disc is open,
// and each open disc faded. An edge drawn with the blocks open fades in with its ends, and one
// drawn with them closed fades out
function placeLevels(s, open, ease = (p) => p) {
  const { base, up, rel, block, x, y, z, r } = s, n = base.header.nodes, N = s.header.nodes;
  const grown = new Float32Array(N).fill(1);
  for (let i = 0; i < n; i++) [x[i], y[i], r[i]] = [at(base.x, i), at(base.y, i), at(base.r, i)];
  if (z) for (let i = 0; i < n; i++) z[i] = at(base.z, i);
  for (let k = n; k < N; k++) {
    const u = up[k], e = ease(open.get(block[u])), R = r[u];
    x[k] = x[u] + R * rel[4 * k] * e;
    y[k] = y[u] + R * rel[4 * k + 1] * e;
    if (z) z[k] = z[u] + R * rel[4 * k + 2] * e;
    r[k] = R * rel[4 * k + 3] * e;
    grown[k] = grown[u] * e;
  }
  for (const [b, p] of open) {
    const u = s.disc.get(b);
    if (s.hidden[u] < 1) s.hidden[u] = OPEN_FADE * ease(p);
  }
  const closing = (k) => (block[k] >= 0 && open.has(block[k]) ? 1 - ease(open.get(block[k])) : 1);
  for (let q = 0; q < s.header.edges; q++) {
    const a = s.src[q], b = s.tgt[q], kind = s.kinds[q];
    const f = kind === 3 ? 1 : kind === 1 ? Math.min(grown[a], grown[b]) : Math.min(closing(a), closing(b));
    s.opacity[q] = s.gain[q] * f;
  }
}

// A 3D scene's camera (`u_space`), as `src/scene/space.rs` has it: the target, the sines and
// cosines of the yaw and the pitch (`u_turn`), where the target is drawn and the eye's distance
// from it, at this zoom and at zoom 1 (`u_eye`), the square root of the zoom (the zoom itself for
// a summary that opens, see `growth()`, in `mount()`), the layout's radius (`u_depth`) and the
// nodes' z. `see(p)` gives where p is drawn, how much larger than in 2D a node there is (-1 for a
// point too near the eye, or behind it, which isn't drawn) and its depth toward the eye, and
// `faded(w)` how far toward the background what is at depth w fades, in the nodes' 16 steps
const SPACE = `
uniform bool u_space;
uniform vec3 u_target;
uniform vec4 u_turn, u_eye;
uniform float u_root, u_depth;
uniform highp sampler2D u_zs;
vec4 see(vec3 p) {
  vec3 q = p - u_target;
  float x = u_turn.y * q.x - u_turn.x * q.z, z = u_turn.x * q.x + u_turn.y * q.z;
  float y = u_turn.w * q.y - u_turn.z * z, w = u_turn.z * q.y + u_turn.w * z;
  float ahead = u_eye.z - w;
  if (ahead < 0.1 * u_eye.z) return vec4(0.0, 0.0, -1.0, w);
  return vec4(u_eye.xy + vec2(x, y) * u_eye.w / ahead, u_root * u_eye.z / ahead, w);
}
float faded(float w) { return 0.65 * floor(clamp(-w / u_depth, 0.0, 1.0) * 16.0 + 0.5) / 16.0; }`;

const LINK_VS = `#version 300 es
precision highp float;
precision highp int;
in vec2 a_corner;            // x: t along the edge, y: side, -1 or 1; or x 2 at the arrowhead's corner y
in uint a_src, a_tgt, a_color;
in float a_width, a_opacity, a_bow, a_loop_size;
uniform highp sampler2D u_nodes, u_colors;
uniform vec2 u_scale, u_offset, u_viewport;
uniform float u_unit;        // pixels per unit of the scene's width
uniform float u_radius;      // pixels per unit of the scene's radii
uniform float u_fringe;
uniform bool u_directed;
out vec3 v_color;
out vec3 v_side;             // how far in from each side of the stroke, or of the arrowhead, in pixels
out vec3 v_head;             // on the stroke, how far in from each side of the arrowhead
out float v_gain;
vec4 texel(highp sampler2D t, uint i) { return texelFetch(t, ivec2(int(i & 2047u), int(i >> 11)), 0); }${SPACE}
vec2 quad(vec2 a, vec2 b, vec2 c, float k) { return mix(mix(a, b, k), mix(b, c, k), k); }
vec2 cubic(vec2 a, vec2 b, vec2 c, vec2 d, float k) { return quad(mix(a, b, k), mix(b, c, k), mix(c, d, k), k); }
// How far p is from the line through a and b, on c's side
float inside(vec2 p, vec2 a, vec2 b, vec2 c) {
  vec2 e = b - a;
  float side = e.x * (c.y - a.y) - e.y * (c.x - a.x);
  return sign(side) * (e.x * (p.y - a.y) - e.y * (p.x - a.x)) / max(length(e), 1e-6);
}
// sin(0.45) and cos(0.45), where a self-loop meets its node
const float LOOP_SIN = 0.43496553, LOOP_COS = 0.90044710;
const float HEAD_GROW = 3.0, HEAD_GAIN = 0.85;
const vec4 HIDDEN = vec4(2.0, 2.0, 2.0, 1.0);
void main() {
  vec4 sn = texel(u_nodes, a_src), tn = texel(u_nodes, a_tgt);
  // In 3D, the ends as the camera sees them, larger by their perspective (ga, gb), and the
  // edge faded by the depth of its middle; not drawn where an end isn't
  float ga = 1.0, gb = 1.0, fade = 0.0;
  if (u_space) {
    vec4 pa = see(vec3(sn.xy, texel(u_zs, a_src).x)), pb = see(vec3(tn.xy, texel(u_zs, a_tgt).x));
    if (pa.z < 0.0 || pb.z < 0.0) { gl_Position = HIDDEN; return; }
    sn.xy = pa.xy;
    tn.xy = pb.xy;
    ga = pa.z;
    gb = pb.z;
    fade = faded(0.5 * (pa.w + pb.w));
  }
  vec2 half_vp = 0.5 * u_viewport;
  // In pixels from the center, y up
  vec2 a = (sn.xy * u_scale + u_offset) * half_vp, b = (tn.xy * u_scale + u_offset) * half_vp;
  float ra = sn.z * ga * u_radius, rb = tn.z * gb * u_radius;
  // A stroke thinner than a pixel is drawn a pixel wide, as faint as it is thin
  float line = a_width * u_unit;
  vec4 col = texel(u_colors, a_color);
  float gain = col.a * a_opacity * (1.0 - fade);
  v_gain = gain * min(line, 1.0);
  line = max(line, 1.0);
  float w = line + u_fringe;
  // The arrowhead grows with the edge's width, as the SVG's does, and zoomed in, with the nodes
  // (by the square root of the zoom), up to HEAD_GROW times, though no longer than its node is
  // across, and comes forward from the edge's faintness to HEAD_GAIN as it grows, so that the
  // direction reads where there's room for it. In 3D it grows by its node's perspective too, and
  // shrinks by it for a node farther than the target
  float base = max(a_width / 1.2, 0.6) * u_unit;
  float grown = u_space ? gb : u_radius / u_unit, least = u_space ? min(1.0, gb / u_root) : 1.0;
  float zoomed = clamp(min(grown, rb / (4.0 * base)), least, HEAD_GROW);
  float grow = base * zoomed;
  float head_len = 8.0 * grow, head_wid = 5.0 * grow;
  float head_gain = mix(gain, max(gain, HEAD_GAIN), max(zoomed - 1.0, 0.0) / (HEAD_GROW - 1.0));
  // The path, as the SVG has it: a self-loop's two cubic curves above its node, p[0] to p[6],
  // or the quadratic curve p[0], p[1], p[2] between the nodes' borders
  bool loop = a_src == a_tgt;
  vec2 p[7];
  vec2 lo, hi;
  if (loop) {
    float lr = 1.2 * ra * a_loop_size, cp = 1.6 * lr;
    vec2 top = a + vec2(0.0, ra + lr);
    p[0] = a + ra * vec2(-LOOP_SIN, LOOP_COS);
    p[1] = p[0] + vec2(-0.3 * cp, cp);
    p[2] = top - vec2(lr, 0.0);
    p[3] = top + vec2(0.0, 0.2 * lr);
    p[4] = top + vec2(lr, 0.0);
    p[6] = a + ra * vec2(LOOP_SIN, LOOP_COS);
    p[5] = p[6] + vec2(0.3 * cp, cp);
    lo = p[0];
    hi = p[0];
    for (int i = 1; i < 7; i++) {
      lo = min(lo, p[i]);
      hi = max(hi, p[i]);
    }
  } else {
    // The control point, out from the middle by the bow's share of the length
    vec2 d = tn.xy - sn.xy;
    if (length(d) < 1e-6) { gl_Position = HIDDEN; return; }
    vec2 m = ((0.5 * (sn.xy + tn.xy) + vec2(-d.y, d.x) * a_bow) * u_scale + u_offset) * half_vp;
    lo = min(min(a, b), m);
    hi = max(max(a, b), m);
    vec2 s = length(m - a) > 1e-6 ? a + normalize(m - a) * ra : a;
    vec2 e = length(b - m) > 1e-6 ? b - normalize(b - m) * rb : b;
    p[0] = s;
    p[1] = a_bow == 0.0 ? 0.5 * (s + e) : m;
    p[2] = e;
  }
  // Edges whose hull is off screen collapse to nothing
  lo -= max(w, u_directed ? head_wid : 0.0);
  hi += max(w, u_directed ? head_wid : 0.0);
  if (v_gain <= 0.0 || any(greaterThan(lo, half_vp)) || any(lessThan(hi, -half_vp))) {
    gl_Position = HIDDEN;
    return;
  }
  v_color = col.rgb;
  vec2 tip = loop ? p[6] : p[2];
  vec2 dir = loop ? p[6] - p[5] : p[2] - p[1];
  bool head = u_directed && length(dir) > 1e-6;
  vec2 q0, q1, q2;
  if (head) {
    vec2 u = normalize(dir);
    vec2 base = tip - u * head_len, across = vec2(-u.y, u.x) * 0.5 * head_wid;
    q0 = tip;
    q1 = base + across;
    q2 = base - across;
  }
  if (a_corner.x > 1.5) {
    // The arrowhead, grown about its incenter so that its sides fade out over a pixel
    if (!head) { gl_Position = HIDDEN; return; }
    float l0 = length(q1 - q2), l1 = length(q2 - q0), l2 = length(q0 - q1);
    float around = l0 + l1 + l2;
    vec2 center = (l0 * q0 + l1 * q1 + l2 * q2) / around;
    float inner = head_len * head_wid / around;
    int k = int(a_corner.y);
    vec2 q = k == 0 ? q0 : k == 1 ? q1 : q2;
    vec2 pt = center + (q - center) * (inner + 1.0) / inner;
    v_side = vec3(inside(pt, q0, q1, q2), inside(pt, q1, q2, q0), inside(pt, q2, q0, q1));
    v_head = vec3(-1e4);
    v_gain = head_gain;
    gl_Position = vec4(pt / half_vp, 0.0, 1.0);
    return;
  }
  float k = a_corner.x;
  vec2 pt, tan;
  if (loop) {
    if (k < 0.5) {
      pt = cubic(p[0], p[1], p[2], p[3], 2.0 * k);
      tan = quad(p[1] - p[0], p[2] - p[1], p[3] - p[2], 2.0 * k);
    } else if (k > 0.5) {
      pt = cubic(p[3], p[4], p[5], p[6], 2.0 * k - 1.0);
      tan = quad(p[4] - p[3], p[5] - p[4], p[6] - p[5], 2.0 * k - 1.0);
    } else {
      // Where the two meet, at an angle
      pt = p[3];
      tan = normalize(p[3] - p[2]) + normalize(p[4] - p[3]);
    }
  } else {
    // A straight edge stops at its arrowhead's base, and a curve runs on to the tip
    if (head && a_bow == 0.0) k *= max(0.0, 1.0 - head_len / length(2.0 * dir));
    pt = quad(p[0], p[1], p[2], k);
    tan = mix(p[1] - p[0], p[2] - p[1], k);
  }
  float tl = length(tan);
  vec2 side = tl > 0.0 ? vec2(-tan.y, tan.x) / tl : vec2(0.0, 1.0);
  float dist = a_corner.y * 0.5 * w;
  v_side = vec3(0.5 * line + dist, 0.5 * line - dist, 1e4);
  pt += side * dist;
  // The stroke gives way where the arrowhead covers it, so that the two are drawn as one shape,
  // as the SVG's group draws them
  v_head = head
    ? vec3(inside(pt, q0, q1, q2), inside(pt, q1, q2, q0), inside(pt, q2, q0, q1))
    : vec3(-1e4);
  gl_Position = vec4(pt / half_vp, 0.0, 1.0);
}`;

const LINK_FS = `#version 300 es
precision highp float;
in vec3 v_color, v_side, v_head;
in float v_gain;
uniform bool u_density;
out vec4 o;
float cover(vec3 s) { return clamp(0.5 + min(min(s.x, s.y), s.z), 0.0, 1.0); }
void main() {
  float a = v_gain * cover(v_side) * (1.0 - cover(v_head));
  if (a <= 0.0) discard;
  // The density, or else the stroke over what's under it
  float d = u_density ? -log(1.0 - min(a, 0.999)) : a;
  o = vec4(v_color * d, d);
}`;

const POINT_VS = `#version 300 es
precision highp float;
in vec2 a_quad;
in uint a_index;
uniform highp sampler2D u_nodes, u_styles, u_colors;
uniform vec2 u_scale, u_offset, u_viewport;
uniform float u_unit;        // pixels per unit of the scene's radii
uniform float u_line;        // and of its borders' widths
uniform uint u_stands;       // the first row of a stand-in (see standScene())
out vec2 v_uv;
flat out vec3 v_fill, v_border;
flat out float v_r, v_fill_gain, v_bw, v_border_gain, v_stand;
uniform vec3 u_bg;
vec4 texel(highp sampler2D t, uint i) { return texelFetch(t, ivec2(int(i & 2047u), int(i >> 11)), 0); }${SPACE}
// sRGB to OKLab and back, and a color mixed toward the background there, as color.rs mixes them
vec3 lab(vec3 c) {
  vec3 l = mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(0.04045, c));
  vec3 lms = vec3(dot(vec3(0.4122214708, 0.5363325363, 0.0514459929), l),
    dot(vec3(0.2119034982, 0.6806995451, 0.1073969566), l), dot(vec3(0.0883024619, 0.2817188376, 0.6299787005), l));
  lms = sign(lms) * pow(abs(lms), vec3(1.0 / 3.0));
  return vec3(dot(vec3(0.2104542553, 0.7936177850, -0.0040720468), lms),
    dot(vec3(1.9779984951, -2.4285922050, 0.4505937099), lms), dot(vec3(0.0259040371, 0.7827717662, -0.8086757660), lms));
}
vec3 rgb(vec3 c) {
  vec3 lms = vec3(dot(vec3(1.0, 0.3963377774, 0.2158037573), c),
    dot(vec3(1.0, -0.1055613458, -0.0638541728), c), dot(vec3(1.0, -0.0894841775, -1.2914855480), c));
  lms = lms * lms * lms;
  vec3 l = clamp(vec3(dot(vec3(4.0767416621, -3.3077115913, 0.2309699292), lms),
    dot(vec3(-1.2684380046, 2.6097574011, -0.3413193965), lms), dot(vec3(-0.0041960863, -0.7034186147, 1.7076147010), lms)), 0.0, 1.0);
  return mix(12.92 * l, 1.055 * pow(l, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, l));
}
vec3 toward_bg(vec3 c, float t) { return t <= 0.0 ? c : rgb(mix(lab(c), lab(u_bg), t)); }
void main() {
  vec4 nd = texel(u_nodes, a_index), st = texel(u_styles, a_index);
  // Hidden by the legend (1), or an open block's disc, its fill faded by as much (see
  // placeLevels())
  if (st.w >= 1.0) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    return;
  }
  // In 3D, where the camera sees it, larger by its perspective and faded by its depth, or not
  // drawn where it can't see it
  float g = 1.0, fade = 0.0;
  if (u_space) {
    vec4 p = see(vec3(nd.xy, texel(u_zs, a_index).x));
    if (p.z < 0.0) {
      gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      return;
    }
    nd.xy = p.xy;
    g = p.z;
    fade = faded(p.w);
  }
  vec4 fill = texel(u_colors, uint(nd.w)), border = texel(u_colors, uint(st.x));
  // A node or border thinner than a pixel is drawn a pixel across, as faint as it is small
  float r = nd.z * g * u_unit;
  v_fill_gain = fill.a * (1.0 - st.w) * (r < 0.5 ? pow(r / 0.5, 2.0) : 1.0);
  v_r = max(r, 0.5);
  // A border is at most half as wide as its node's radius, so that a small node zoomed in is a
  // node, not a ring around the arrowheads that come to it
  float bw = min(st.y * u_line, 0.5 * nd.z * u_unit) * g / 2.0;
  v_border_gain = bw <= 0.0 ? 0.0 : st.z * border.a * (bw < 0.5 ? bw / 0.5 : 1.0);
  v_bw = max(bw, 0.5);
  v_fill = toward_bg(fill.rgb, fade);
  v_border = toward_bg(border.rgb, fade);
  v_uv = a_quad * (v_r + v_bw + 1.0);
  v_stand = a_index >= u_stands ? 1.0 : 0.0;
  vec2 c = nd.xy * u_scale + u_offset;
  gl_Position = vec4(c + v_uv / (0.5 * u_viewport), 0.0, 1.0);
}`;

// Shaded, a node is the gradient of `src/scene/shade.rs`, as the SVG and the PNG draw it. A
// stand-in's fill thins from its middle to a third of its opacity at its edge, so that it reads
// as a crowd rather than as one large node
const POINT_FS = `#version 300 es
precision highp float;
in vec2 v_uv;
flat in vec3 v_fill, v_border;
flat in float v_r, v_fill_gain, v_bw, v_border_gain, v_stand;
uniform bool u_shade;
out vec4 o;
void main() {
  float d = length(v_uv);
  float af = clamp(v_r + 0.5 - d, 0.0, 1.0) * v_fill_gain;
  if (v_stand > 0.5) af *= 1.0 - (2.0 / 3.0) * min(d / v_r, 1.0);
  float ab = v_border_gain * clamp(v_bw + 0.5 - abs(d - v_r), 0.0, 1.0);
  if (af <= 0.0 && ab <= 0.0) discard;
  vec3 fill = v_fill;
  if (u_shade) {
    // From the highlight, up and to the left (y runs up), lighter there and darker past it
    float t = min(length(v_uv - vec2(-0.35, 0.35) * v_r) / (1.5 * v_r), 1.0);
    fill = t < 0.45
      ? mix(mix(v_fill, vec3(1.0), 0.5), v_fill, t / 0.45)
      : mix(v_fill, 0.65 * v_fill, (t - 0.45) / 0.55);
  }
  vec4 c = vec4(fill * af, af);
  c = vec4(v_border * ab, ab) + c * (1.0 - ab);
  o = c;
}`;

const TONE_VS = `#version 300 es
void main() {
  vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
  gl_Position = vec4(p, 0.0, 1.0);
}`;

// The density as opacity: as SVG strokes stack up, or with the log tone (`u_lone` above 0), so
// up to a lone edge's density and from there by the density's logarithm, opaque at the view's
// densest pixel (or past it), as the raster's `ToneMap` has it
const TONE_FS = `#version 300 es
precision highp float;
uniform sampler2D u_density, u_peak;
uniform vec2 u_size;
uniform float u_gain, u_lone;
out vec4 o;
void main() {
  vec4 d = u_gain * texture(u_density, gl_FragCoord.xy / u_size);
  if (d.a <= 0.0) discard;
  float a = 1.0 - exp(-d.a);
  if (u_lone > 0.0 && d.a > u_lone) {
    float top = max(max(u_gain * texelFetch(u_peak, ivec2(0), 0).r, 3.912), u_lone * 1.01);
    float lone_a = 1.0 - exp(-u_lone);
    a = lone_a + (1.0 - lone_a) * min(log(d.a / u_lone) / log(top / u_lone), 1.0);
  }
  o = vec4(d.rgb / d.a * a, a);
}`;

// A level of the pyramid of maxima: each pixel the most of a 4 by 4 block of the level below,
// whose density is its alpha (the first) or its red
const PEAK_FS = `#version 300 es
precision highp float;
uniform sampler2D u_from;
uniform ivec2 u_from_size;
uniform bool u_first;
out vec4 o;
void main() {
  ivec2 base = 4 * ivec2(gl_FragCoord.xy);
  float most = 0.0;
  for (int j = 0; j < 4; j++) {
    for (int i = 0; i < 4; i++) {
      vec4 t = texelFetch(u_from, min(base + ivec2(i, j), u_from_size - 1), 0);
      most = max(most, u_first ? t.a : t.r);
    }
  }
  o = vec4(most, 0.0, 0.0, 1.0);
}`;

// The program of `vs` and `fs`, its attributes `attrs` at their places in the list, compiled and
// linked without waiting for it, so that the programs compile together (in parallel, where the
// driver can) and alongside the rest of the setup. `done()` says whether it's ready without
// waiting, where `KHR_parallel_shader_compile` (`parallel`) can tell, and `ready()` waits for it
// and finds its uniforms, `u`
function compile(gl, vs, fs, attrs, parallel) {
  const prog = gl.createProgram();
  const shaders = [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]].map(([type, src]) => {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    gl.attachShader(prog, sh);
    return sh;
  });
  attrs.forEach((name, i) => gl.bindAttribLocation(prog, i, name));
  gl.linkProgram(prog);
  const p = { prog, u: null, a: (name) => attrs.indexOf(name) };
  p.done = () => p.u !== null || !parallel || gl.getProgramParameter(prog, parallel.COMPLETION_STATUS_KHR);
  p.ready = () => {
    if (p.u) return;
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      const bad = shaders.find((sh) => !gl.getShaderParameter(sh, gl.COMPILE_STATUS));
      throw new Error(bad ? gl.getShaderInfoLog(bad) : gl.getProgramInfoLog(prog));
    }
    const u = {};
    const count = gl.getProgramParameter(prog, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < count; i++) {
      const name = gl.getActiveUniform(prog, i).name;
      u[name] = gl.getUniformLocation(prog, name);
    }
    p.u = u;
  };
  return p;
}

// A float texture of `rows(i)`, four floats for each of `n` entries, or `into`, one that this made
// before for as many, filled again
function table(gl, n, fill, into) {
  const rows = Math.max(1, Math.ceil(n / TEX_W));
  const data = new Float32Array(TEX_W * rows * 4);
  for (let i = 0; i < n; i++) fill(data, 4 * i, i);
  const tex = into ?? gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  if (into) {
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, TEX_W, rows, gl.RGBA, gl.FLOAT, data);
    return tex;
  }
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, TEX_W, rows, 0, gl.RGBA, gl.FLOAT, data);
  for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
  return tex;
}

// The table `tex` (as `table()` makes it) filled again at `rows`, in order: in runs along its rows
// of texels, each one from a row to the last within `RETABLE_GAP` of the one before it
const RETABLE_GAP = 64;
function retable(gl, tex, fill, rows) {
  const data = new Float32Array(TEX_W * 4);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  for (let p = 0; p < rows.length; ) {
    const line = Math.floor(rows[p] / TEX_W), from = rows[p];
    let to = from;
    while (p < rows.length && Math.floor(rows[p] / TEX_W) === line && rows[p] - to <= RETABLE_GAP) to = rows[p++];
    for (let i = from; i <= to; i++) fill(data, 4 * (i - from), i);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, from - line * TEX_W, line, to - from + 1, 1, gl.RGBA, gl.FLOAT, data);
  }
}

const at = (col, i) => (typeof col === "number" ? col : col[i]);

const isCurved = (data) => typeof data.bow !== "number" || data.bow !== 0;

// A self-loop above its node at (x, y), of radius r and drawn `size` times the usual size, as
// `self_loop_points()` in `src/scene/geometry.rs` has it (y runs down): where it leaves the node,
// then the control points and the end of each of its two cubic curves, as [x0, y0, x1, ...]
const LOOP_SIN = 0.43496553411123023, LOOP_COS = 0.9004471023526769;
function loopPoints(x, y, r, size) {
  const lr = 1.2 * r * size, cp = 1.6 * lr, top = y - r - lr;
  const sx = x - r * LOOP_SIN, ex = x + r * LOOP_SIN, ey = y - r * LOOP_COS;
  return [sx, ey, sx - 0.3 * cp, ey - cp, x - lr, top, x, top - 0.2 * lr, x + lr, top, ex + 0.3 * cp, ey - cp, ex, ey];
}

const hasLoops = (data) => {
  const { src, tgt } = data, m = data.header.edges;
  for (let j = 0; j < m; j++) if (at(src, j) === at(tgt, j)) return true;
  return false;
};

// The drawing: `draw(view, count)` draws a view with the first `count` edges, `refine(chunk)`
// adds the next ones, `setColors(colors, bg)` changes the color table and the background,
// `update(names, rows)` reads the columns of `data` with those names again (of the nodes, at
// `rows` where given), `setShade(on)` shades the nodes as spheres or not, `setTone(tone)` tones the edges, "over" or "log" (which needs the
// density buffer, as `density` says), and `swap(d)` draws the scene `d` instead. A scene's nodes
// are drawn less its `origin`, where it has one, so that a scene zoomed far into keeps its
// precision in the shaders' floats
function renderer(canvas, data) {
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, depth: false, preserveDrawingBuffer: true });
  if (!gl) return null;
  let { header } = data;
  let n = header.nodes, m = header.edges;
  const density = gl.getExtension("EXT_color_buffer_float") !== null;
  // The programs, compiling while the rest is set up, and waited for at the first drawing
  const parallel = gl.getExtension("KHR_parallel_shader_compile");
  const linkAttrs = ["a_corner", "a_src", "a_tgt", "a_color", "a_width", "a_opacity", "a_bow", "a_loop_size"];
  const link = compile(gl, LINK_VS, LINK_FS, linkAttrs, parallel);
  const point = compile(gl, POINT_VS, POINT_FS, ["a_quad", "a_index"], parallel);
  const tone = compile(gl, TONE_VS, TONE_FS, [], parallel);
  const peak = compile(gl, TONE_VS, PEAK_FS, [], parallel);
  const programs = [link, point, tone, peak];
  let linked = false;
  function ready() {
    if (linked) return;
    for (const p of programs) p.ready();
    linked = true;
  }

  // Each row's columns, of the data as it is when they are made
  const nodeFill = () => {
    const { x, y, r, fill } = data, [ox, oy] = data.origin ?? [0, 0];
    return (t, j, i) => {
      t[j] = at(x, i) - ox;
      t[j + 1] = at(y, i) - oy;
      t[j + 2] = at(r, i);
      t[j + 3] = at(fill, i);
    };
  };
  const nodeTable = (into) => table(gl, n, nodeFill(), into);
  let nodes = nodeTable();
  // The last is 1 for a node hidden
  const styleFill = () => {
    const { border, border_width: width, border_opacity: opacity, hidden } = data;
    return (t, j, i) => {
      t[j] = at(border, i);
      t[j + 1] = at(width, i);
      t[j + 2] = at(opacity, i);
      t[j + 3] = at(hidden, i);
    };
  };
  const styleTable = () => table(gl, n, styleFill());
  let styles = styleTable();
  // A 3D scene's z, which the camera sees with x and y (see `SPACE`), made again where the plot
  // goes between 2D and 3D
  const zCount = () => (data.z === null ? 0 : n);
  const zTable = (into) => {
    const z = data.z, oz = data.origin?.[2] ?? 0;
    return table(gl, zCount(), (t, j, i) => { t[j] = at(z, i) - oz; }, into);
  };
  let zs = zTable(), zOf = zCount();
  let colors = null;

  // Edges: a strip per instance, along a quadratic curve (or a self-loop's two cubic ones) in
  // pieces, then for a directed graph its arrowhead, after a turn of empty triangles. A long
  // thin triangle costs as much as the box around it, so a straight edge is split too
  let loops = hasLoops(data);
  let segments = 0, corners = 0;
  const linkVao = gl.createVertexArray();
  const stripBuf = gl.createBuffer();
  gl.bindVertexArray(linkVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, stripBuf);
  gl.enableVertexAttribArray(link.a("a_corner"));
  gl.vertexAttribPointer(link.a("a_corner"), 2, gl.FLOAT, false, 0, 0);
  function stripFor() {
    segments = isCurved(data) || loops ? 16 : 8;
    const head = header.directed ? [1, 1, 2, 0, 2, 0, 2, 1, 2, 2] : [];
    const strip = new Float32Array((segments + 1) * 4 + head.length);
    for (let s = 0; s <= segments; s++) strip.set([s / segments, -1, s / segments, 1], 4 * s);
    strip.set(head, (segments + 1) * 4);
    corners = strip.length / 2;
    gl.bindBuffer(gl.ARRAY_BUFFER, stripBuf);
    gl.bufferData(gl.ARRAY_BUFFER, strip, gl.STATIC_DRAW);
  }
  stripFor();
  // A column per instance, or one value for all
  const linkCols = [];
  for (const [name, int] of [["src", 1], ["tgt", 1], ["color", 1], ["width", 0], ["opacity", 0], ["bow", 0], ["loop_size", 0]]) {
    const loc = link.a("a_" + name);
    if (loc >= 0) linkCols.push({ name, loc, int, buf: null, value: 0 });
  }
  function edgeColumn(c) {
    const col = data[c.name];
    gl.bindVertexArray(linkVao);
    if (typeof col === "number") {
      if (c.buf) {
        gl.disableVertexAttribArray(c.loc);
        gl.deleteBuffer(c.buf);
        c.buf = null;
      }
      c.value = col;
    } else {
      if (!c.buf) {
        c.buf = gl.createBuffer();
        gl.enableVertexAttribArray(c.loc);
        gl.vertexAttribDivisor(c.loc, 1);
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, c.buf);
      gl.bufferData(gl.ARRAY_BUFFER, col, gl.STATIC_DRAW);
    }
    gl.bindVertexArray(null);
  }
  for (const c of linkCols) edgeColumn(c);
  // WebGL 2 has no base instance, so a range of edges starts where the columns are pointed.
  // The values for all are the context's, not the vertex array's, so they are set each time
  function pointEdges(from) {
    for (const { loc, buf, int, value } of linkCols) {
      if (buf) {
        gl.bindBuffer(gl.ARRAY_BUFFER, buf);
        if (int) gl.vertexAttribIPointer(loc, 1, gl.UNSIGNED_INT, 0, from * 4);
        else gl.vertexAttribPointer(loc, 1, gl.FLOAT, false, 0, from * 4);
      } else if (int) {
        gl.vertexAttribI4ui(loc, value, 0, 0, 0);
      } else {
        gl.vertexAttrib1f(loc, value);
      }
    }
  }

  // Nodes: a quad per instance, in the scene's order
  const pointVao = gl.createVertexArray();
  gl.bindVertexArray(pointVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
  gl.enableVertexAttribArray(point.a("a_quad"));
  gl.vertexAttribPointer(point.a("a_quad"), 2, gl.FLOAT, false, 0, 0);
  const orderBuf = gl.createBuffer();
  const orderFor = () => {
    gl.bindBuffer(gl.ARRAY_BUFFER, orderBuf);
    gl.bufferData(gl.ARRAY_BUFFER, data.order ?? Uint32Array.from({ length: n }, (_, i) => i), gl.STATIC_DRAW);
  };
  orderFor();
  gl.enableVertexAttribArray(point.a("a_index"));
  gl.vertexAttribIPointer(point.a("a_index"), 1, gl.UNSIGNED_INT, 0, 0);
  gl.vertexAttribDivisor(point.a("a_index"), 1);
  gl.bindVertexArray(null);

  const emptyVao = gl.createVertexArray();
  // The density buffer, and for the log tone the pyramid of its maxima down to a pixel
  let fbo = null, fboTex = null, fboSize = [0, 0], levels = [];
  function texture(format, w, h) {
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, format, w, h);
    for (const p of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, p, gl.NEAREST);
    for (const p of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, p, gl.CLAMP_TO_EDGE);
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    return { tex, fb, w, h };
  }
  function target(w, h) {
    if (fboSize[0] === w && fboSize[1] === h) return;
    for (const t of [{ tex: fboTex, fb: fbo }, ...levels]) {
      if (t.fb) { gl.deleteFramebuffer(t.fb); gl.deleteTexture(t.tex); }
    }
    ({ tex: fboTex, fb: fbo } = texture(gl.RGBA16F, w, h));
    levels = [];
    let lw = w, lh = h;
    do {
      lw = Math.ceil(lw / 4);
      lh = Math.ceil(lh / 4);
      levels.push(texture(gl.R16F, lw, lh));
    } while (lw > 1 || lh > 1);
    fboSize = [w, h];
  }
  // The view's densest pixel, into the pyramid's last level
  function reduce(v) {
    gl.disable(gl.BLEND);
    gl.useProgram(peak.prog);
    gl.bindVertexArray(emptyVao);
    gl.activeTexture(gl.TEXTURE0);
    gl.uniform1i(peak.u.u_from, 0);
    let from = { tex: fboTex, w: v.w, h: v.h };
    for (const level of levels) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, level.fb);
      gl.viewport(0, 0, level.w, level.h);
      gl.bindTexture(gl.TEXTURE_2D, from.tex);
      gl.uniform2i(peak.u.u_from_size, from.w, from.h);
      gl.uniform1i(peak.u.u_first, from.tex === fboTex ? 1 : 0);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      from = level;
    }
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.enable(gl.BLEND);
    return from.tex;
  }

  let bg = [1, 1, 1], alphas = [];
  let drawn = 0, view = null, shade = false, log = false;
  // A lone edge's density, for the log tone: the median edge's, as the raster has it, over up to
  // 4096 of the edges evenly spread; kept until the unit, the widths, the opacities or the
  // colors change
  let lone = null;
  function loneAt(unit) {
    if (lone && lone.unit === unit) return lone.value;
    const step = Math.max(1, Math.floor(m / 4096)), ds = [];
    for (let j = 0; j < m; j += step) {
      const gain = (alphas[at(data.color, j)] ?? 1) * at(data.opacity, j) * Math.min(at(data.width, j) * unit, 1);
      if (gain > 0) ds.push(-Math.log(1 - Math.min(gain, 0.999)));
    }
    ds.sort((a, b) => a - b);
    lone = { unit, value: Math.max(ds.length ? ds[ds.length >> 1] : 0, 1e-3) };
    return lone.value;
  }

  function bind(prog, v) {
    gl.useProgram(prog.prog);
    gl.uniform2f(prog.u.u_scale, ...v.scale);
    // In 3D, the eye sees the nodes less the origin from the target less it, and draws them where
    // it draws the target
    const s = v.space, [ox, oy, oz] = data.origin ?? [0, 0];
    const flat = s ? [0, 0] : [ox, oy];
    gl.uniform2f(prog.u.u_offset, v.offset[0] + flat[0] * v.scale[0], v.offset[1] + flat[1] * v.scale[1]);
    gl.uniform2f(prog.u.u_viewport, v.w, v.h);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, nodes);
    gl.uniform1i(prog.u.u_nodes, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, colors);
    gl.uniform1i(prog.u.u_colors, 1);
    gl.activeTexture(gl.TEXTURE3);
    gl.bindTexture(gl.TEXTURE_2D, zs);
    gl.uniform1i(prog.u.u_zs, 3);
    gl.uniform1i(prog.u.u_space, s ? 1 : 0);
    if (s) {
      const [tx, ty, tz] = s.target;
      gl.uniform3f(prog.u.u_target, tx - ox, ty - oy, tz - (oz ?? 0));
      gl.uniform4f(prog.u.u_turn, ...s.turn);
      gl.uniform4f(prog.u.u_eye, ...s.eye);
      gl.uniform1f(prog.u.u_root, s.root);
      gl.uniform1f(prog.u.u_depth, s.depth);
    }
  }

  // Edges [from, to), into the density buffer (cleared first with `clear`), or onto the canvas
  function edges(v, from, to, clear) {
    if (density) {
      target(v.w, v.h);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      if (clear) {
        gl.clearColor(0, 0, 0, 0);
        gl.clear(gl.COLOR_BUFFER_BIT);
      }
      gl.blendFunc(gl.ONE, gl.ONE);
    } else {
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    }
    gl.viewport(0, 0, v.w, v.h);
    gl.enable(gl.BLEND);
    bind(link, v);
    gl.uniform1f(link.u.u_unit, v.unit);
    gl.uniform1f(link.u.u_radius, v.radius);
    gl.uniform1f(link.u.u_fringe, 1.5);
    gl.uniform1i(link.u.u_directed, header.directed ? 1 : 0);
    gl.uniform1i(link.u.u_density, density ? 1 : 0);
    gl.bindVertexArray(linkVao);
    pointEdges(from);
    if (to > from) gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, corners, to - from);
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    drawn = clear ? to : drawn + (to - from);
  }

  // The density over the background, as if every edge were drawn, then the nodes
  function finish(v) {
    if (density) {
      const top = log && m ? reduce(v) : null;
      gl.viewport(0, 0, v.w, v.h);
      gl.clearColor(...bg, 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.useProgram(tone.prog);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, fboTex);
      gl.uniform1i(tone.u.u_density, 0);
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, top ?? fboTex);
      gl.uniform1i(tone.u.u_peak, 1);
      gl.uniform1f(tone.u.u_lone, top ? loneAt(v.unit) : 0);
      gl.uniform2f(tone.u.u_size, v.w, v.h);
      gl.uniform1f(tone.u.u_gain, m / Math.max(drawn, 1));
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.bindVertexArray(emptyVao);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    } else {
      gl.viewport(0, 0, v.w, v.h);
    }
    bind(point, v);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, styles);
    gl.uniform1i(point.u.u_styles, 2);
    gl.uniform1f(point.u.u_unit, v.radius);
    gl.uniform1f(point.u.u_line, v.line ?? v.radius);
    gl.uniform1i(point.u.u_shade, shade ? 1 : 0);
    gl.uniform1ui(point.u.u_stands, data.stand ? data.n : 0xffffffff);
    gl.uniform3f(point.u.u_bg, ...bg);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.bindVertexArray(pointVao);
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, data.order ? data.order.length : n);
    gl.bindVertexArray(null);
  }

  return {
    gl,
    density,
    get edgeCount() { return m; },
    // Whether the programs are still compiling, as far as can be told without waiting
    get compiling() { return !linked && !programs.every((p) => p.done()); },
    setColors(table4, background) {
      if (colors) gl.deleteTexture(colors);
      colors = table(gl, table4.length, (t, j, i) => t.set(table4[i], j));
      alphas = table4.map((c) => c[3]);
      lone = null;
      bg = background;
    },
    setShade(on) {
      shade = on;
    },
    setTone(name) {
      log = density && name === "log";
    },
    // Of the nodes, only those at `rows` (in order) where it's given
    update(names, rows = null) {
      if (["width", "opacity", "color"].some((name) => names.includes(name))) lone = null;
      // As the simulation moves the nodes, a frame at a time, in place
      if (["x", "y", "r", "fill"].some((name) => names.includes(name))) {
        if (rows) retable(gl, nodes, nodeFill(), rows);
        else nodes = nodeTable(nodes);
      }
      if (names.includes("z") && zCount() === zOf) zs = zTable(zs);
      else if (names.includes("z")) {
        gl.deleteTexture(zs);
        [zs, zOf] = [zTable(), zCount()];
      }
      if (["border", "border_width", "border_opacity", "hidden"].some((name) => names.includes(name))) {
        if (rows) retable(gl, styles, styleFill(), rows);
        else {
          gl.deleteTexture(styles);
          styles = styleTable();
        }
      }
      if (names.includes("order")) orderFor();
      for (const c of linkCols) if (names.includes(c.name)) edgeColumn(c);
      if (names.includes("bow")) stripFor();
    },
    swap(d) {
      data = d;
      ({ header } = d);
      [n, m] = [header.nodes, header.edges];
      for (const t of [nodes, styles, zs]) gl.deleteTexture(t);
      nodes = nodeTable();
      styles = styleTable();
      [zs, zOf] = [zTable(), zCount()];
      loops = hasLoops(d);
      stripFor();
      orderFor();
      for (const c of linkCols) edgeColumn(c);
      lone = null;
      drawn = 0;
      view = null;
    },
    // `v`: the canvas's size in pixels, the scale and offset from the scene's units to clip
    // space, and the pixels per unit of edge width and of node radius; in 3D, the camera that
    // sees the nodes' (x, y, z), `space` (see `SPACE`), and otherwise null
    draw(v, count = m) {
      ready();
      view = v;
      if (!density) {
        gl.viewport(0, 0, v.w, v.h);
        gl.clearColor(...bg, 1);
        gl.clear(gl.COLOR_BUFFER_BIT);
        count = m;
      }
      edges(v, 0, Math.min(m, count), true);
      finish(v);
    },
    // Adds the next `chunk` edges to the view, and redraws it; false once every edge is in
    refine(chunk) {
      if (!density || !view || drawn >= m) return false;
      ready();
      edges(view, drawn, Math.min(m, drawn + chunk), false);
      finish(view);
      return true;
    },
  };
}

// The drawing as `renderer()` makes it, made again from `data` (which holds the columns as last
// changed), or the scene last swapped in, whenever its context comes back, with what was last
// set, and then `back()` is called. `update(names, of, rows)` reads the columns of `of` (`data`,
// unless given) again, at `rows`, if it is the scene drawn.
// The context goes by `lose()`, which lets it go for another plot, or when the browser takes it
// (as it does past about 16 on a page), and then `gone()` is called; `restore()` asks for it
// again. In between, it draws nothing
function lasting(canvas, data, back, gone) {
  let r = renderer(canvas, data), scene = data;
  if (!r) return null;
  let ext = r.gl.getExtension("WEBGL_lose_context");
  const set = {};
  // Lost, and whether the loss has been told (after which it can be restored, once), and wanted
  // again
  let lost = false, told = false, wanted = false;
  const ask = () => {
    if (!told || !wanted) return;
    told = false;
    ext?.restoreContext();
  };
  canvas.addEventListener("webglcontextlost", (e) => {
    e.preventDefault();
    if (!lost) gone();
    lost = told = true;
    // Not from here, as the browser takes the loss as one to restore only once this is done
    setTimeout(ask);
  });
  canvas.addEventListener("webglcontextrestored", () => {
    ext = r.gl.getExtension("WEBGL_lose_context");
    // Let go again while it was coming back
    if (!wanted) {
      ext.loseContext();
      return;
    }
    const again = renderer(canvas, scene);
    if (!again) return;
    r = again;
    lost = told = wanted = false;
    if (set.colors) r.setColors(...set.colors);
    if ("shade" in set) r.setShade(set.shade);
    if ("tone" in set) r.setTone(set.tone);
    back();
  });
  return {
    density: r.density,
    get edgeCount() { return r.edgeCount; },
    get gl() { return r.gl; },
    get lost() { return lost; },
    get compiling() { return !lost && r.compiling; },
    setColors(table4, background) {
      set.colors = [table4, background];
      if (!lost) r.setColors(table4, background);
    },
    setShade(on) {
      set.shade = on;
      if (!lost) r.setShade(on);
    },
    setTone(name) {
      set.tone = name;
      if (!lost) r.setTone(name);
    },
    update(names, of = data, rows = null) { if (!lost && of === scene) r.update(names, rows); },
    swap(d) {
      scene = d;
      if (!lost) r.swap(d);
    },
    draw(v, count) { if (!lost) r.draw(v, count); },
    refine(chunk) { return !lost && r.refine(chunk); },
    lose() {
      wanted = false;
      if (lost || !ext) return;
      lost = true;
      ext.loseContext();
    },
    restore() {
      if (!lost) return;
      wanted = true;
      ask();
    },
  };
}

// The labels, as text on a canvas over the drawing, by the rule that `src/scene/labels.rs` has
// for the SVG: up to `state.limit` of the nodes' labels in view (null for all of them), taken in
// order of priority (the payload's `label_order`), each one that doesn't overlap one taken
// before it, then the edges' labels likewise, the selected edges first (`v.edgeFirst`), then the
// highlighted ones, each along its curve at its middle where the edge is long enough for it.
// Nodes that the legend hides (`data.hidden`), and edges drawn without opacity, have none. They
// keep their size in pixels as the view zooms, in `state.size` for the nodes' and `EDGE_FONT` for
// the edges', ringed by the background. In 3D, `v.data` has the columns as the camera sees them,
// a node's label is left out where `v.covers(k, box)` says that a nearer node covers it, and
// `v.labelColor(k)` gives its color, faded with its node; with `v.none`, no labels are drawn.
// With a summary's blocks open, `v.data` is the scene drawn, `v.texts` its labels and `v.limit`
// the most of them (Infinity for those that don't overlap)
const EDGE_FONT = 10;
const LABEL_GAP = 2;
const WIDTHS_KEPT = 200000;
function labelLayer(layer, data, font) {
  const info = data.header.labels;
  const state = { show: info ? info.show : false, limit: info ? info.limit : null, size: info ? info.font_size : 12 };
  const ctx = layer.getContext("2d");
  let texts = null;
  // The labels' widths, measured once at each font size, and the nodes' for each set of them,
  // from those of the same texts (`widths`, up to `WIDTHS_KEPT` of them), as a summary's scenes
  // have the labels of those before them
  let nodeW = null, edgeW = null, measured = "", measuredOf = null;
  const widths = new Map();
  // What the last frame drew: the nodes whose labels it drew, the edges', and their boxes
  const drawn = { nodes: [], edges: [], boxes: [] };
  function draw(v) {
    if (layer.width !== v.w || layer.height !== v.h) [layer.width, layer.height] = [v.w, v.h];
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, v.w, v.h);
    drawn.nodes = [];
    drawn.edges = [];
    drawn.boxes = [];
    if (!texts || v.none || !(v.cw > 0 && v.ch > 0)) return;
    ctx.setTransform(v.w / v.cw, 0, 0, v.h / v.ch, 0, 0);
    Object.assign(ctx, { lineJoin: "round", lineWidth: 3, strokeStyle: v.bg, textAlign: "center" });
    // The boxes taken, by the cells of a grid over the view that they cover
    const cell = 64, cols = Math.ceil(v.cw / cell) + 2, rows = Math.ceil(v.ch / cell) + 2;
    const taken = new Map();
    const cells = (b, f) => {
      const c0 = Math.max(-1, Math.floor(b[0] / cell)), c1 = Math.min(cols, Math.floor(b[2] / cell));
      const r0 = Math.max(-1, Math.floor(b[1] / cell)), r1 = Math.min(rows, Math.floor(b[3] / cell));
      for (let c = c0; c <= c1; c++) for (let r = r0; r <= r1; r++) if (f((c + 1) * (rows + 2) + r + 1) === false) return false;
      return true;
    };
    const clear = (b) => cells(b, (key) => !(taken.get(key) ?? []).some((o) =>
      b[0] < o[2] + LABEL_GAP && o[0] < b[2] + LABEL_GAP && b[1] < o[3] + LABEL_GAP && o[1] < b[3] + LABEL_GAP));
    const take = (b) => {
      drawn.boxes.push(b);
      cells(b, (key) => { const list = taken.get(key); if (list) list.push(b); else taken.set(key, [b]); });
    };
    const limit = v.limit ?? state.limit;
    // The columns, or in 3D the nodes as the camera sees them (`v.data`)
    const d = v.data ?? data, t = v.texts ?? texts;
    const n = d.header.nodes, m = d.header.edges;
    const X = (i) => v.cw / 2 + (at(d.x, i) - v.cx) * v.px;
    const Y = (i) => v.ch / 2 + (at(d.y, i) - v.cy) * v.px;

    // The nodes', under them
    if (state.show && t.nodes) {
      const size = state.size;
      ctx.font = `${size}px ${font}`;
      if (measured !== ctx.font || measuredOf !== t.nodes) {
        nodeW = new Float32Array(n).fill(-1);
        if (measured !== ctx.font || widths.size > WIDTHS_KEPT) widths.clear();
        measured = ctx.font;
        measuredOf = t.nodes;
      }
      const placed = [];
      for (let q = 0; q < n && (limit === null || placed.length < limit); q++) {
        const k = at(d.label_order, q);
        const text = t.nodes[k];
        // Nor a block's children with it closed, as a scene comes in (see `openFor()`)
        if (!text || at(d.hidden, k) >= 1 || (v.texts && !(at(d.r, k) > 0))) continue;
        const top = Y(k) + at(d.r, k) * v.grow + 2;
        if (top > v.ch || top + 1.25 * size < 0) continue;
        // None whose middle overlaps one taken, before it is measured: as it would, at any width
        if (limit !== null && !clear([X(k), top, X(k), top + 1.25 * size])) continue;
        if (nodeW[k] < 0) {
          let w = widths.get(text);
          if (w === undefined) widths.set(text, (w = ctx.measureText(text).width));
          nodeW[k] = w;
        }
        const x = X(k), half = nodeW[k] / 2;
        if (x + half < 0 || x - half > v.cw) continue;
        const b = [x - half, top, x + half, top + 1.25 * size];
        // In 3D, none that a nearer node covers (see `labels::Cover`)
        if (v.covers?.(k, b)) continue;
        if (limit !== null && !clear(b)) continue;
        take(b);
        placed.push([k, x, top + size]);
      }
      // The first taken over the rest
      for (let p = placed.length - 1; p >= 0; p--) {
        const [k, x, y] = placed[p];
        ctx.strokeText(t.nodes[k], x, y);
        ctx.fillStyle = v.labelColor ? v.labelColor(k) : v.colors[at(d.label_color, k)];
        ctx.fillText(t.nodes[k], x, y);
      }
      drawn.nodes = placed.map(([k]) => k);
    }

    // The edges', the selected first, then the last drawn, which are the highlighted ones
    if (t.edges && m) {
      ctx.font = `${EDGE_FONT}px ${font}`;
      edgeW ??= new Float32Array(t.edges.length).fill(-1);
      const placed = [], hh = 0.625 * EDGE_FONT;
      const edge = (j) => {
        const row = v.edgeRow ? v.edgeRow[j] : j;
        const text = t.edges[row];
        const s = at(d.src, j), e = at(d.tgt, j);
        if (!text || s === e || at(d.opacity, j) <= 0) return;
        // The middle of its curve (see `hover()`), and the curve's direction there, the chord's
        const sx = X(s), sy = Y(s), tx = X(e), ty = Y(e), bow = at(d.bow, j);
        const mx = (sx + tx) / 2 - (ty - sy) * bow / 2, my = (sy + ty) / 2 + (tx - sx) * bow / 2;
        if (mx < 0 || mx > v.cw || my < 0 || my > v.ch) return;
        if (edgeW[row] < 0) edgeW[row] = ctx.measureText(text).width;
        const w = edgeW[row];
        if (Math.hypot(tx - sx, ty - sy) < w + (at(d.r, s) + at(d.r, e)) * v.grow + 8) return;
        // Read from left to right
        let a = Math.atan2(ty - sy, tx - sx);
        if (a > Math.PI / 2) a -= Math.PI;
        else if (a < -Math.PI / 2) a += Math.PI;
        const cos = Math.abs(Math.cos(a)), sin = Math.abs(Math.sin(a));
        const hx = (cos * w) / 2 + sin * hh, hy = (sin * w) / 2 + cos * hh;
        const b = [mx - hx, my - hy, mx + hx, my + hy];
        if (limit !== null && !clear(b)) return;
        take(b);
        placed.push([text, mx, my, a, j]);
      };
      const first = v.edgeFirst ?? [], skip = new Set(first);
      for (let q = 0; q < first.length && (limit === null || placed.length < limit); q++) edge(first[q]);
      for (let j = m - 1; j >= 0 && (limit === null || placed.length < limit); j--) if (!skip.has(j)) edge(j);
      ctx.textBaseline = "middle";
      ctx.fillStyle = v.ink;
      const base = ctx.getTransform();
      for (const [text, x, y, a] of placed) {
        ctx.translate(x, y);
        ctx.rotate(a);
        ctx.strokeText(text, 0, 0);
        ctx.globalAlpha = 0.7;
        ctx.fillText(text, 0, 0);
        ctx.globalAlpha = 1;
        ctx.setTransform(base);
      }
      ctx.textBaseline = "alphabetic";
      drawn.edges = placed.map((p) => p[4]);
    }
  }
  return { state, draw, drawn, setTexts(t) { texts = t; } };
}

// A computed CSS color, "rgb(r, g, b)" or "rgba(...)", from 0 to 1
function cssRgb(color) {
  const v = (color.match(/[\d.]+/g) ?? [255, 255, 255]).slice(0, 3).map(Number);
  return v.map((c) => c / 255);
}

// Red, green and blue (from 0 to 1) mixed toward `bg` by `t` in OKLab, as `src/scene/color.rs`
// mixes them and `POINT_VS` fades the nodes
const linear = (c) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const encoded = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);
function oklab(rgb) {
  const [r, g, b] = rgb.map(linear);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}
function fromOklab([L, A, B]) {
  const l = (L + 0.3963377774 * A + 0.2158037573 * B) ** 3;
  const m = (L - 0.1055613458 * A - 0.0638541728 * B) ** 3;
  const s = (L - 0.0894841775 * A - 1.291485548 * B) ** 3;
  return [
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
  ].map((c) => encoded(Math.min(1, Math.max(0, c))));
}
function towardBg(rgb, bg, t) {
  const a = oklab(rgb), b = oklab(bg);
  return fromOklab(a.map((v, i) => v + (b[i] - v) * t));
}

// The groups of a large graph's nodes that are drawn as one stand-in each where they are small
// on screen (see `src/scene/groups.rs`), from the payload `d`: their number, each node's group
// plus 1 (0 for none) and each group's parent plus 1 (0 for a root), which comes before it, its
// descendants right after it. Null for none
function groupTree(d) {
  const count = d.header.groups?.count;
  if (!count) return null;
  const whole = (col, len) => (typeof col === "number" ? new Uint32Array(len).fill(col) : col);
  return { count, of: whole(d.node_group, d.header.nodes), parent: whole(d.group_parent, count) };
}

// Each of the groups of `tree`'s number of nodes, middle (x, y and z, 3 to a group) and spread,
// the root of their mean squared distance from it, of the nodes at `x`, `y` and `z` (columns, a
// number for all, or for `z`, null in 2D), as `Groups::stats()` works them out; of those shown,
// with `hidden` (as the payload has it, 1 for a node hidden), and a group with none shown has a
// count of 0
function groupStats(tree, x, y, z, hidden = 0) {
  const { count: len, of, parent } = tree;
  const p = [x, y, z ?? 0];
  const count = new Uint32Array(len), middle = new Float64Array(3 * len), spread = new Float64Array(len);
  for (let k = 0; k < of.length; k++) {
    const g = of[k] - 1;
    if (g < 0 || at(hidden, k) >= 1) continue;
    count[g]++;
    for (let a = 0; a < 3; a++) middle[3 * g + a] += at(p[a], k);
  }
  // A group's descendants are after it, so each one's own sums are whole when it's reached
  for (let g = len - 1; g >= 0; g--) {
    const up = parent[g] - 1;
    if (up < 0) continue;
    count[up] += count[g];
    for (let a = 0; a < 3; a++) middle[3 * up + a] += middle[3 * g + a];
  }
  for (let g = 0; g < 3 * len; g++) middle[g] /= count[Math.floor(g / 3)];
  for (let k = 0; k < of.length; k++) {
    if (at(hidden, k) >= 1) continue;
    for (let g = of[k] - 1; g >= 0; g = parent[g] - 1) {
      for (let a = 0; a < 3; a++) spread[g] += (at(p[a], k) - middle[3 * g + a]) ** 2;
    }
  }
  for (let g = 0; g < len; g++) spread[g] = Math.sqrt(spread[g] / count[g]);
  return { count, middle, spread };
}

// The mean of the colors of each of the groups of `tree`'s nodes, `colors` (a column of indexes
// of `table`, a theme's RGBA from 0 to 1, or a number for all), over `count` (as `groupStats()`
// counts them): OKLab and an alpha, 4 to a group, as `Scene.groups` has them; of the nodes shown,
// with `hidden`
function groupColors(tree, colors, table, count, hidden = 0) {
  const { count: len, of, parent } = tree;
  const lab = table.map((c) => [...oklab(c.slice(0, 3)), c[3]]);
  const sum = new Float64Array(4 * len);
  for (let k = 0; k < of.length; k++) {
    const g = of[k] - 1;
    if (g < 0 || at(hidden, k) >= 1) continue;
    const c = lab[at(colors, k)];
    for (let i = 0; i < 4; i++) sum[4 * g + i] += c[i];
  }
  for (let g = len - 1; g >= 0; g--) {
    const up = parent[g] - 1;
    if (up >= 0) for (let i = 0; i < 4; i++) sum[4 * up + i] += sum[4 * g + i];
  }
  for (let i = 0; i < 4 * len; i++) sum[i] /= count[Math.floor(i / 4)];
  return sum;
}

// The mean of `value(k)` over the nodes shown (with `hidden`) of each of the groups of `tree`,
// over `count` (as `groupStats()` counts them)
function groupMean(tree, value, count, hidden = 0) {
  const { count: len, of, parent } = tree;
  const sum = new Float64Array(len);
  for (let k = 0; k < of.length; k++) {
    const g = of[k] - 1;
    if (g >= 0 && at(hidden, k) < 1) sum[g] += value(k);
  }
  for (let g = len - 1; g >= 0; g--) if (parent[g] > 0) sum[parent[g] - 1] += sum[g];
  for (let g = 0; g < len; g++) sum[g] /= count[g];
  return sum;
}

// Where each of the groups of `tree` ends in their preorder: the place after its last descendant
function groupEnds(tree) {
  const { count: len, parent } = tree;
  const end = Uint32Array.from({ length: len }, (_, g) => g + 1);
  for (let g = len - 1; g >= 0; g--) if (parent[g] > 0) end[parent[g] - 1] = Math.max(end[parent[g] - 1], end[g]);
  return end;
}

// The root of each of the groups of `tree`, and the cluster that each one is or is in: its place
// among the plot's clusters, by `roots` (each root's, from 1, 0 for none, as the header's
// "groups" has them), or -1 for none
function groupRoots(tree, roots) {
  const { count: len, parent } = tree, root = new Uint32Array(len), cluster = new Int32Array(len);
  for (let g = 0, r = 0; g < len; g++) {
    root[g] = parent[g] ? root[parent[g] - 1] : g;
    cluster[g] = parent[g] ? cluster[parent[g] - 1] : roots[r++] - 1;
  }
  return { root, cluster };
}

// What a stand-in says of its group g, of `count` (as `groupStats()` counts them), `roots` (see
// `groupRoots()`) and `cluster` (the header's): the rows of its tooltip, the cluster that it is
// or is in and its count of nodes, out of the cluster's where it is a part of one; and its name,
// as a counted edge's tooltip names its end
function standTip(count, roots, cluster, g) {
  const c = roots.cluster[g], name = c >= 0 && cluster ? cluster.names[c] : null, root = roots.root[g];
  if (name === null) return { rows: [["nodes", String(count[g])]], name: `${count[g]} nodes` };
  if (root === g) return { rows: [[cluster.name, name], ["nodes", String(count[g])]], name };
  return { rows: [[cluster.name, name], ["nodes", `${count[g]} of ${count[root]}`]], name: `${count[g]} nodes of ${name}` };
}

// The zoom at which a stand-in at the camera's target is `want` CSS pixels across in radius on a
// canvas whose zoom 1 is `unit` pixels a unit, of a group of `spread` and its nodes' radii of RMS
// `size`, as `standFor()` sizes it: where (across spread^2 z + size^2) z is (want / unit)^2, of
// the spread as the eye sees it `across` (2/3 in 3D, 1 in 2D)
function standZoom(spread, size, want, unit, across) {
  const a = across * spread ** 2, b = size ** 2, c = (want / unit) ** 2;
  return a > 0 ? (Math.sqrt(b * b + 4 * a * c) - b) / (2 * a) : c / Math.max(b, 1e-12);
}

// Where its groups are small on screen, a large graph is drawn with one stand-in for each of the
// largest of them, a cut through the tree of `groupTree()` made again as the camera moves. A
// group whose radius on screen (`size(g)`, in CSS pixels, Infinity where the eye doesn't see it)
// is under `STAND_PX` is drawn as its stand-in (2 in the cut). One under `STAND_BAND` times that
// is too (1), fading in as it nears `STAND_PX` (`standFade()`), while what is drawn of its nodes
// fades out: the largest groups in it under `STAND_PX`, as their stand-ins, and the rest of its
// nodes, as themselves. `end` is where each group ends (see `groupEnds()`)
const STAND_PX = 8, STAND_BAND = 1.5;
function standCut(tree, end, size) {
  const len = tree.count, cut = new Uint8Array(len);
  for (let g = 0; g < len; ) {
    const s = size(g);
    if (!(s < STAND_BAND * STAND_PX)) {
      g++;
      continue;
    }
    if (s < STAND_PX) cut[g] = 2;
    else {
      cut[g] = 1;
      for (let h = g + 1; h < end[g]; ) {
        if (size(h) < STAND_PX) {
          cut[h] = 2;
          h = end[h];
        } else h++;
      }
    }
    g = end[g];
  }
  return cut;
}
// How far in a group fading in is at `size` on screen: from 0 at `STAND_BAND` times `STAND_PX` to
// 1 at `STAND_PX`
const standFade = (size) => Math.min(1, Math.max(0, (STAND_BAND * STAND_PX - size) / ((STAND_BAND - 1) * STAND_PX)));

// The scene that draws the graph `base` with the cut `cut` (see `standCut()`) through the groups
// of `tree`: its nodes, then a stand-in for each group (node n + g), at its middle (of `stats`,
// see `groupStats()`), in the colors of the table from `look.fill` and from `look.border` (g on
// from each), with its border as wide and as opaque as its nodes' are on average (`look.width`,
// `look.opacity`), and a label where it is a cluster's (`look.named`, 1 for each such group), in
// `look.label`'s colors where the nodes' differ (one for each group). It draws (`list`) the stand-ins of the cut, and the nodes shown that no group
// drawn whole (2) holds: those in none, and those in a group fading in, which fade out as it
// fades in (see `placeStands()`). Its edges draw each of the graph's edges once, between what is
// drawn of its ends, and one inside a stand-in not at all: one between two nodes as itself, and
// those between the same two where one is a stand-in as one edge, of the look of the first of
// them, as wide as the square root of their count (up to 2.5 times) and as opaque as they are
// together over its area. With a group fading in, both: those to its stand-in fade in with it,
// and those to what it holds fade out
function standScene(base, tree, stats, cut, look) {
  const steps = standSteps(base, tree, stats, cut, look);
  for (;;) {
    const { done, value } = steps.next();
    if (done) return value;
  }
}

// The steps that make `standScene()`'s scene, a slice of about `SLICE_WORK` of its nodes or edges
// each, as `levelSteps()` makes a summary's
function* standSteps(base, tree, stats, cut, look) {
  const { header } = base, n = header.nodes, m = header.edges, directed = header.directed;
  const { count: G, of, parent } = tree, N = n + G;
  let work = 0;
  // Each group's place among those fading in, of the one that holds it or is it (-1 for none),
  // and the group drawn whole that holds it or is it (-1)
  const fading = [], fades = new Int32Array(G), whole = new Int32Array(G);
  for (let g = 0; g < G; g++) {
    const p = parent[g] - 1;
    if (cut[g] === 1) fading.push(g);
    fades[g] = cut[g] === 1 ? fading.length - 1 : p >= 0 ? fades[p] : -1;
    whole[g] = cut[g] === 2 ? g : p >= 0 ? whole[p] : -1;
  }
  // What is drawn of node i, with the groups fading in drawn as what they hold, or as themselves
  const inner = (i) => {
    const g = of[i] - 1, w = g < 0 ? -1 : whole[g];
    return w < 0 ? i : n + w;
  };
  const outer = (i) => {
    const g = of[i] - 1, f = g < 0 ? -1 : fades[g];
    return f < 0 ? inner(i) : n + fading[f];
  };
  // What is drawn, and the place of the group fading in that each one fades in with, or out
  const fadeIn = new Int32Array(N).fill(-1), fadeOut = new Int32Array(N).fill(-1), list = [];
  const shown = (i) => at(base.hidden, i) < 1;
  for (let g = 0; g < G; g++) {
    if (!cut[g] || !stats.count[g]) continue;
    list.push(n + g);
    if (cut[g] === 1) fadeIn[n + g] = fades[g];
    else if (fades[g] >= 0) fadeOut[n + g] = fades[g];
  }
  // Then the nodes, in the order that the base draws them (in 2D, the builder's, by level), as
  // it was at the start: in 3D the frames between the slices can give the base another, and a
  // walk through some of each would take some nodes twice and miss others
  const order = base.order;
  for (let q = 0; q < n; q++) {
    if (++work % SLICE_WORK === 0) yield;
    const i = order ? order[q] : q, g = of[i] - 1;
    if (!shown(i) || (g >= 0 && whole[g] >= 0)) continue;
    list.push(i);
    if (g >= 0 && fades[g] >= 0) fadeOut[i] = fades[g];
  }

  // The edges, by their ends: each one's ends, links, first of the graph's edges, and the graph's
  // edge it is (-1 for one counted)
  const index = new Map(), ea = [], eb = [], links = [], first = [], own = [];
  const add = (a, b, j) => {
    if (a < n && b < n) {
      ea.push(a);
      eb.push(b);
      links.push(1);
      first.push(j);
      own.push(j);
      return;
    }
    if (a === b) return;
    if (!directed && a > b) [a, b] = [b, a];
    const key = a * N + b;
    let e = index.get(key);
    if (e === undefined) {
      e = ea.length;
      index.set(key, e);
      ea.push(a);
      eb.push(b);
      links.push(0);
      first.push(j);
      own.push(-1);
    }
    links[e]++;
  };
  for (let j = 0; j < m; j++) {
    if (++work % SLICE_WORK === 0) yield;
    const u = at(base.src, j), v = at(base.tgt, j);
    if (!(at(base.opacity, j) > 0) || !shown(u) || !shown(v)) continue;
    const iu = inner(u), iv = inner(v), ou = outer(u), ov = outer(v);
    add(iu, iv, j);
    if (ou !== iu || ov !== iv) add(ou, ov, j);
  }
  yield;
  // In the graph's order, of their first edges, which is a random one past `BUDGET_MIN` (see
  // `shuffleEdges()`)
  const M = ea.length;
  const src = Uint32Array.from(ea), tgt = Uint32Array.from(eb), color = new Uint32Array(M);
  yield;
  const width = new Float32Array(M), gain = new Float32Array(M), bow = new Float32Array(M);
  const loopSize = new Float32Array(M), edgeBase = Int32Array.from(own), counts = Uint32Array.from(links);
  const fadeEdges = [];
  yield;
  for (let q = 0; q < M; q++) {
    if (++work % SLICE_WORK === 0) yield;
    if (fadeIn[ea[q]] >= 0 || fadeOut[ea[q]] >= 0 || fadeIn[eb[q]] >= 0 || fadeOut[eb[q]] >= 0) fadeEdges.push(q);
    const j = first[q], c = links[q], wide = Math.min(Math.sqrt(c), 2.5), alpha = Math.min(1, at(base.opacity, j));
    color[q] = at(base.color, j);
    width[q] = at(base.width, j) * wide;
    gain[q] = own[q] >= 0 ? alpha : 1 - (1 - alpha) ** (c / wide);
    bow[q] = at(base.bow ?? 0, j);
    loopSize[q] = at(base.loop_size ?? 1, j);
  }
  const x = new Float64Array(N), y = new Float64Array(N), z = base.z == null ? null : new Float64Array(N);
  const r = new Float64Array(N), fill = new Uint32Array(N), border = new Uint32Array(N);
  const borderWidth = new Float32Array(N), borders = new Float32Array(N);
  for (let i = 0; i < n; i++) {
    if (++work % SLICE_WORK === 0) yield;
    x[i] = at(base.x, i);
    y[i] = at(base.y, i);
    if (z) z[i] = at(base.z, i);
    r[i] = at(base.r, i);
    fill[i] = at(base.fill, i);
    border[i] = at(base.border, i);
    borderWidth[i] = at(base.border_width, i);
    borders[i] = at(base.border_opacity, i);
  }
  for (let g = 0; g < G; g++) {
    if (!stats.count[g]) continue;
    const k = n + g;
    x[k] = stats.middle[3 * g];
    y[k] = stats.middle[3 * g + 1];
    if (z) z[k] = stats.middle[3 * g + 2];
    fill[k] = look.fill + g;
    border[k] = look.border + g;
    borderWidth[k] = look.width[g];
    borders[k] = look.opacity[g];
  }
  yield;
  // The rows drawn that fade, and the stand-ins', in order (and the edges that fade, by an end)
  const listed = Uint32Array.from(list);
  const fadeRows = listed.filter((k) => fadeIn[k] >= 0 || fadeOut[k] >= 0).sort();
  const standRows = listed.filter((k) => k >= n).sort();
  yield;
  // The labels of the nodes, and of the stand-ins of the clusters, in the color of most of theirs
  let labelColor = base.label_color;
  if (labelColor != null && typeof labelColor !== "number") {
    labelColor = new Uint32Array(N);
    for (let i = 0; i < n; i++) {
      if (++work % SLICE_WORK === 0) yield;
      labelColor[i] = at(base.label_color, i);
    }
    labelColor.set(look.label, n);
  }
  return {
    header: { nodes: N, edges: M, directed },
    x, y, z, r, fill, border, border_width: borderWidth, border_opacity: borders.slice(), hidden: new Float32Array(N).fill(1),
    order: listed.slice(), label_order: listed.filter((k) => k < n || look.named[k - n]), label_color: labelColor,
    src, tgt, color, width, opacity: gain.slice(), bow: bow.every((b) => b === bow[0]) ? (bow[0] ?? 0) : bow,
    loop_size: loopSize,
    // What `placeStands()` needs, the groups' counts, and each edge's of the graph (or -1), or
    // else the graph's edges it is; and none of a summary's blocks
    stand: true, n, cut, list: listed, fadeRows, fadeEdges: Uint32Array.from(fadeEdges), standRows, fading: Int32Array.from(fading), fadeIn, fadeOut, fades: null,
    weight: new Float32Array(N), borders, gain, count: stats.count, edgeBase, links: counts,
    block: null, first: new Map(), disc: new Map(),
  };
}

// Where `standScene()`'s scene `s` draws its stand-ins, of radius `radius(g)`, and how far each
// thing it draws is faded in, by how far its groups fading in are (`fade(g)`, see `standFade()`):
// the stand-in of one as far, and what it holds the rest of the way; an edge as far as the
// fainter of its ends. Gives whether the fades, and whether the radii, changed (of the rows drawn,
// `s.fadeRows` and `s.standRows`, and of the edges, `s.fadeEdges`, after the first time)
function placeStands(s, fade, radius) {
  const { fadeIn, fadeOut, weight, standRows } = s;
  const now = Float64Array.from(s.fading, (g) => fade(g));
  const faded = !s.fades || now.some((f, i) => f !== s.fades[i]);
  if (faded) {
    // What doesn't fade is drawn whole
    const [rows, edges] = s.fades ? [s.fadeRows, s.fadeEdges] : [s.list, null];
    s.fades = now;
    for (let p = 0; p < rows.length; p++) {
      const k = rows[p], w = fadeIn[k] >= 0 ? now[fadeIn[k]] : fadeOut[k] >= 0 ? 1 - now[fadeOut[k]] : 1;
      weight[k] = w;
      s.hidden[k] = 1 - w;
      s.border_opacity[k] = s.borders[k] * w;
    }
    const { src, tgt, gain, opacity } = s;
    for (let p = 0, M = edges ? edges.length : s.header.edges; p < M; p++) {
      const q = edges ? edges[p] : p;
      opacity[q] = gain[q] * Math.min(weight[src[q]], weight[tgt[q]]);
    }
  }
  let grown = false;
  for (let p = 0; p < standRows.length; p++) {
    const k = standRows[p], r = radius(k - s.n);
    if (r !== s.r[k]) {
      s.r[k] = r;
      grown = true;
    }
  }
  return { faded, grown };
}

// Where `standScene()`'s scene `s` draws its nodes and its stand-ins, moved in place to where the
// graph `base` has its nodes now (and at their radii), and to the groups' middles `middle` (see
// `groupStats()`), as the simulation moves them
function placeNodes(s, base, middle) {
  const { n, x, y, z, r, count } = s;
  for (let i = 0; i < n; i++) {
    x[i] = at(base.x, i);
    y[i] = at(base.y, i);
    if (z) z[i] = at(base.z, i);
    r[i] = at(base.r, i);
  }
  for (let g = 0; g < count.length; g++) {
    if (!count[g]) continue;
    x[n + g] = middle[3 * g];
    y[n + g] = middle[3 * g + 1];
    if (z) z[n + g] = middle[3 * g + 2];
  }
}

// In 2D, the labels of `standScene()`'s scene `s` in the payload's priority (`order`, or the
// nodes' own), as the builder has the nodes' (by level, radius as drawn, degree and index, see
// `labels::priority()`), with the clusters' stand-ins among them by their level (none, under
// `level`) and radius as drawn, as `seen()` has them in 3D
function flatLabels(s, level, order) {
  const n = s.n, lv = (k) => (k >= n || level == null ? 0 : at(level, k));
  const labelled = new Uint8Array(n), stands = [], nodes = [];
  for (const k of s.label_order) {
    if (k < n) labelled[k] = 1;
    else stands.push(k);
  }
  for (let q = 0; q < n; q++) {
    const i = order == null ? q : at(order, q);
    if (labelled[i]) nodes.push(i);
  }
  stands.sort((a, b) => s.r[b] - s.r[a] || a - b);
  const out = new Uint32Array(nodes.length + stands.length);
  for (let q = 0, a = 0, b = 0; q < out.length; q++) {
    const k = stands[a], i = nodes[b];
    const first = b >= nodes.length || (a < stands.length && (lv(i) - lv(k) || s.r[i] - s.r[k]) <= 0);
    out[q] = first ? stands[a++] : nodes[b++];
  }
  return out;
}

// `--ec-side` is the width that the docked panel takes from the drawing, `--ec-legend-h` the
// height of the legend shown along the bottom, and `--ec-bg` the plot's background. The buttons
// over the drawing are glass, which blurs what's under them, until the plot is pointed at or
// focused, and then solid
const STYLE = `
.ec-viewer { position: relative; overflow: hidden; border-radius: 8px; user-select: none; -webkit-user-select: none; --ec-glass: color-mix(in srgb, var(--ec-bg, Canvas) 55%, transparent); --ec-solid: color-mix(in srgb, currentColor 12%, var(--ec-bg, Canvas)); }
.ec-viewer::after { content: ""; position: absolute; inset: 0; border-radius: inherit; box-shadow: inset 0 0 0 1px color-mix(in srgb, currentColor 14%, transparent); pointer-events: none; }
.ec-viewer:fullscreen, .ec-viewer.ec-expanded { border-radius: 0; }
.ec-viewer:fullscreen::after, .ec-viewer.ec-expanded::after { display: none; }
.ec-viewer.ec-docked.ec-panel-open { --ec-side: ${PANEL_W}px; }
.ec-viewer [hidden] { display: none !important; }
.ec-viewer canvas { position: absolute; inset: 0; width: calc(100% - var(--ec-side, 0px)); height: 100%; display: block; touch-action: pan-x pan-y; outline: none; }
.ec-viewer canvas.ec-text, .ec-viewer .ec-still { pointer-events: none; }
.ec-viewer .ec-still { position: absolute; inset: 0; width: calc(100% - var(--ec-side, 0px)); height: 100%; display: block; }
.ec-viewer canvas.ec-grab { cursor: grab; }
.ec-viewer canvas.ec-grabbing { cursor: grabbing; }
.ec-viewer canvas.ec-grab.ec-empty { cursor: not-allowed; }
.ec-viewer canvas.ec-grab.ec-loading { cursor: progress; }
.ec-viewer .ec-legend-layer { position: absolute; left: 6px !important; bottom: 6px !important; pointer-events: none; border-radius: 8px; background: var(--ec-glass); -webkit-backdrop-filter: blur(6px); backdrop-filter: blur(6px); }
.ec-viewer button { display: flex; align-items: center; justify-content: center; width: 26px; height: 26px; padding: 0; border: 0; border-radius: 6px; color: inherit; background: color-mix(in srgb, currentColor 14%, transparent); cursor: pointer; opacity: 0.75; }
.ec-viewer button:hover, .ec-viewer button:focus-visible { opacity: 1; }
.ec-viewer button svg { display: block; }
.ec-viewer .ec-controls { position: absolute; left: 8px; top: 8px; display: flex; flex-direction: column; gap: 4px; }
.ec-viewer .ec-controls .ec-apart { margin-top: 6px; }
.ec-viewer .ec-controls button, .ec-viewer .ec-legend-toggle, .ec-viewer .ec-search { background: var(--ec-glass); -webkit-backdrop-filter: blur(6px); backdrop-filter: blur(6px); box-shadow: inset 0 0 0 1px color-mix(in srgb, currentColor 12%, transparent); transition: background-color 0.15s, opacity 0.15s; }
.ec-viewer:is(:hover, :focus-within) .ec-controls button, .ec-viewer:is(:hover, :focus-within) .ec-legend-toggle, .ec-viewer:is(:hover, :focus-within) .ec-search { background: var(--ec-solid); }
.ec-viewer .ec-controls [aria-expanded=true], .ec-viewer .ec-controls [aria-pressed=true], .ec-viewer:is(:hover, :focus-within) .ec-controls :is([aria-expanded=true], [aria-pressed=true]) { opacity: 1; background: color-mix(in srgb, currentColor 26%, var(--ec-bg, Canvas)); }
.ec-viewer .ec-legend-toggle { position: absolute; left: 8px; bottom: 8px; display: none; }
.ec-viewer.ec-legend-folded .ec-legend-toggle { display: flex; }
.ec-viewer.ec-legend-folded .ec-legend-layer, .ec-viewer.ec-legend-off .ec-legend-layer, .ec-viewer.ec-legend-off .ec-legend-toggle { display: none; }
.ec-viewer.ec-legend-folded.ec-legend-open:not(.ec-legend-off) .ec-legend-layer { display: block; left: 8px !important; bottom: 40px !important; pointer-events: auto !important; max-width: calc(100% - var(--ec-side, 0px) - 16px); max-height: calc(100% - 48px); overflow: auto; background: var(--ec-bg, Canvas); -webkit-backdrop-filter: none; backdrop-filter: none; box-shadow: 0 0 0 1px color-mix(in srgb, currentColor 15%, transparent), 0 4px 12px rgba(0, 0, 0, 0.15); }
.ec-viewer.ec-legend-folded.ec-legend-open .ec-legend-toggle { opacity: 1; }
.ec-viewer:fullscreen, .ec-viewer.ec-expanded { width: 100vw !important; height: 100vh !important; max-width: none !important; aspect-ratio: auto !important; margin: 0 !important; }
.ec-viewer.ec-expanded { position: fixed !important; inset: 0; z-index: 2147483000; }
html.ec-expanded-page, html.ec-expanded-page body { overflow: hidden !important; }
.ec-viewer .ec-mark { position: absolute; inset: 0; width: calc(100% - var(--ec-side, 0px)); height: 100%; pointer-events: none; overflow: visible; }
.ec-viewer .ec-mark path { fill: none; stroke: currentColor; stroke-linecap: round; }
.ec-viewer .ec-mark path.ec-found { stroke-width: 2; }
.ec-viewer .ec-mark path.ec-lasso { stroke-width: 1.5; stroke-dasharray: 4 3; stroke-linejoin: round; fill: color-mix(in srgb, currentColor 6%, transparent); }
.ec-viewer .ec-search { position: absolute; left: 38px; top: 8px; width: 26px; height: 26px; border-radius: 6px; opacity: 0.75; overflow: hidden; transition: width 0.15s ease, background-color 0.15s, opacity 0.15s; }
.ec-viewer .ec-search:hover { opacity: 1; }
.ec-viewer .ec-search:focus-within { width: min(200px, calc(100% - var(--ec-side, 0px) - 46px)); opacity: 1; background: var(--ec-bg, Canvas); box-shadow: 0 0 0 1.5px color-mix(in srgb, currentColor 60%, transparent); }
.ec-viewer .ec-search svg { position: absolute; left: 5px; top: 5px; pointer-events: none; }
.ec-viewer .ec-search input { position: absolute; inset: 0; width: 100%; height: 100%; box-sizing: border-box; margin: 0; padding: 0 8px 0 26px; border: 0; outline: none; background: transparent; color: inherit; font-size: 12px; cursor: pointer; }
.ec-viewer .ec-search:focus-within input { cursor: text; }
.ec-viewer .ec-search input::placeholder { color: inherit; opacity: 0.6; }
.ec-viewer .ec-search:not(:focus-within) input::placeholder { color: transparent; }
.ec-viewer .ec-results { position: absolute; left: 38px; top: 38px; width: min(200px, calc(100% - var(--ec-side, 0px) - 46px)); box-sizing: border-box; margin: 0; padding: 4px; list-style: none; background: inherit; border-radius: 8px; box-shadow: 0 0 0 1px color-mix(in srgb, currentColor 15%, transparent), 0 4px 12px rgba(0, 0, 0, 0.15); font-size: 12px; line-height: 1.4; text-align: left; }
.ec-viewer .ec-results li { padding: 4px 6px; border-radius: 4px; cursor: pointer; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ec-viewer .ec-results li[aria-selected=true] { background: color-mix(in srgb, currentColor 14%, transparent); }
.ec-viewer .ec-results .ec-dim { margin-left: 6px; opacity: 0.6; }
.ec-viewer .ec-results .ec-none { cursor: default; opacity: 0.7; }
.ec-viewer .ec-legend-layer .ec-key { pointer-events: auto; cursor: pointer; outline: none; }
.ec-viewer .ec-legend-layer .ec-key.ec-off { opacity: 0.35; }
.ec-viewer .ec-legend-layer .ec-key:focus-visible rect { stroke: currentColor; stroke-width: 1.5; }
.ec-viewer .ec-tip { position: absolute; left: 0; top: 0; display: none; padding: 6px 10px; border-radius: 6px; font-size: 12px; line-height: 1.4; pointer-events: none; box-shadow: 0 2px 8px rgba(0, 0, 0, 0.18); max-width: min(260px, 100%); box-sizing: border-box; overflow-wrap: anywhere; }
.ec-viewer .ec-tip.ec-on { display: block; }
.ec-viewer .ec-hint { position: absolute; left: calc((100% - var(--ec-side, 0px)) / 2); bottom: calc(var(--ec-legend-h, 0px) + 10px); transform: translateX(-50%); padding: 4px 10px; border-radius: 6px; font: 12px system-ui, sans-serif; color: inherit; background: color-mix(in srgb, currentColor 14%, transparent); pointer-events: none; opacity: 0; transition: opacity 0.3s; white-space: nowrap; }
.ec-viewer .ec-hint.ec-on { opacity: 1; }
.ec-viewer.ec-legend-off .ec-hint { bottom: 10px; }
.ec-viewer .ec-message { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center; font: 13px system-ui, sans-serif; }
.ec-viewer .ec-panel { position: absolute; top: 0; right: 0; bottom: 0; width: min(${PANEL_W}px, calc(100% - 40px)); box-sizing: border-box; display: flex; flex-direction: column; background: inherit; color: inherit; font-size: 12px; line-height: 1.4; text-align: left; user-select: text; -webkit-user-select: text; box-shadow: -6px 0 18px rgba(0, 0, 0, 0.18), 0 0 0 1px color-mix(in srgb, currentColor 15%, transparent); transform: translateX(calc(100% + 24px)); visibility: hidden; transition: transform 0.2s ease, visibility 0s linear 0.2s; }
.ec-viewer.ec-panel-open .ec-panel { transform: none; visibility: visible; transition: transform 0.2s ease, visibility 0s; }
.ec-viewer.ec-docked .ec-panel { width: ${PANEL_W}px; box-shadow: -1px 0 0 color-mix(in srgb, currentColor 15%, transparent); }
@media (prefers-reduced-motion: reduce) { .ec-viewer .ec-panel, .ec-viewer.ec-panel-open .ec-panel, .ec-viewer .ec-search { transition: none; } }
.ec-viewer .ec-panel button { width: auto; height: auto; padding: 4px 8px; font: inherit; background: none; opacity: 1; }
.ec-viewer .ec-panel :focus-visible { outline: 2px solid currentColor; outline-offset: 1px; }
.ec-viewer .ec-panel-head { display: flex; align-items: flex-end; gap: 4px; padding: 6px 6px 0 8px; border-bottom: 1px solid color-mix(in srgb, currentColor 15%, transparent); }
.ec-viewer .ec-tabs { display: flex; flex: 1; gap: 1px; min-width: 0; overflow-x: auto; }
.ec-viewer .ec-panel [role=tab] { position: relative; padding: 6px 4px; border-radius: 6px 6px 0 0; border-bottom: 2px solid transparent; opacity: 0.7; white-space: nowrap; }
.ec-viewer .ec-panel [role=tab][aria-selected=true] { opacity: 1; font-weight: 600; border-bottom-color: currentColor; }
.ec-viewer .ec-panel [role=tab].ec-changed::after { content: ""; position: absolute; top: 4px; right: 0; width: 5px; height: 5px; border-radius: 50%; background: currentColor; }
.ec-viewer .ec-panel .ec-close { align-self: center; width: 26px; height: 26px; padding: 0; opacity: 0.75; }
.ec-viewer .ec-tabpanel { flex: 1; min-height: 0; overflow-y: auto; padding: 12px; display: flex; flex-direction: column; gap: 14px; }
.ec-viewer .ec-field { display: flex; flex-direction: column; gap: 4px; }
.ec-viewer .ec-field-head { display: flex; align-items: center; gap: 6px; min-height: 22px; }
.ec-viewer .ec-field-head .ec-name { flex: 1; }
.ec-viewer .ec-changed > .ec-field-head .ec-name { font-weight: 600; }
.ec-viewer .ec-changed > .ec-field-head .ec-name::before { content: ""; display: inline-block; width: 6px; height: 6px; margin-right: 6px; border-radius: 50%; background: currentColor; vertical-align: 1px; }
.ec-viewer .ec-field output { font-variant-numeric: tabular-nums; opacity: 0.8; }
.ec-viewer .ec-panel .ec-reset { width: 22px; height: 22px; padding: 0; opacity: 0.75; }
.ec-viewer .ec-field input[type=range] { width: 100%; margin: 0; accent-color: currentColor; }
.ec-viewer .ec-field input[type=checkbox], .ec-viewer .ec-field input[type=radio] { margin: 0; accent-color: currentColor; }
.ec-viewer .ec-choices { display: flex; flex-wrap: wrap; gap: 4px 14px; }
.ec-viewer .ec-choices label { display: flex; align-items: center; gap: 5px; }
.ec-viewer .ec-note { margin: 0; font-size: 11px; opacity: 0.7; }
.ec-viewer .ec-more summary { cursor: pointer; opacity: 0.8; }
.ec-viewer .ec-more[open] summary { margin-bottom: 10px; }
.ec-viewer .ec-more .ec-field + .ec-field { margin-top: 14px; }
.ec-viewer .ec-panel-foot .ec-note { flex-basis: 100%; }
.ec-viewer .ec-count { margin: 0; opacity: 0.8; font-variant-numeric: tabular-nums; }
.ec-viewer .ec-filters { display: flex; flex-direction: column; gap: 18px; }
.ec-viewer .ec-filter select { flex: 1; min-width: 0; padding: 2px 4px; font: inherit; color: inherit; background: transparent; border: 1px solid color-mix(in srgb, currentColor 25%, transparent); border-radius: 4px; }
.ec-viewer .ec-hist { display: block; width: 100%; height: 56px; cursor: crosshair; touch-action: none; border-bottom: 1px solid color-mix(in srgb, currentColor 30%, transparent); }
.ec-viewer .ec-hist .ec-all { fill: currentColor; opacity: 0.18; }
.ec-viewer .ec-hist .ec-in { fill: currentColor; opacity: 0.7; }
.ec-viewer .ec-hist .ec-brush { fill: currentColor; opacity: 0.08; }
.ec-viewer .ec-hist .ec-end { stroke: currentColor; stroke-width: 1.5; }
.ec-viewer .ec-range { display: flex; gap: 8px; }
.ec-viewer .ec-range label { flex: 1; display: flex; align-items: center; gap: 5px; min-width: 0; }
.ec-viewer .ec-range input { flex: 1; min-width: 0; width: 0; padding: 2px 4px; font: inherit; font-variant-numeric: tabular-nums; color: inherit; background: transparent; border: 1px solid color-mix(in srgb, currentColor 25%, transparent); border-radius: 4px; }
.ec-viewer .ec-panel .ec-add { align-self: flex-start; padding: 4px 10px; background: color-mix(in srgb, currentColor 12%, transparent); border-radius: 4px; }
.ec-viewer .ec-run { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.ec-viewer .ec-panel .ec-act { display: inline-flex; align-items: center; gap: 5px; padding: 4px 10px; background: color-mix(in srgb, currentColor 12%, transparent); border-radius: 4px; }
.ec-viewer .ec-panel .ec-act:disabled { opacity: 0.45; cursor: default; }
.ec-viewer .ec-run .ec-state { margin-left: auto; opacity: 0.8; font-variant-numeric: tabular-nums; }
.ec-viewer .ec-run .ec-note { flex-basis: 100%; }
.ec-viewer .ec-panel-foot { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; padding: 10px 12px; border-top: 1px solid color-mix(in srgb, currentColor 15%, transparent); }
.ec-viewer .ec-panel .ec-copy { padding: 6px 10px; font-weight: 600; background: color-mix(in srgb, currentColor 12%, transparent); }
.ec-viewer .ec-status { opacity: 0.8; }
.ec-viewer .ec-code { width: 100%; min-height: 6em; box-sizing: border-box; padding: 6px; font: 11px/1.4 ui-monospace, SFMono-Regular, Menlo, monospace; color: inherit; background: transparent; border: 1px solid color-mix(in srgb, currentColor 25%, transparent); border-radius: 6px; resize: vertical; }
.ec-viewer .ec-tip .ec-tip-note { font-size: 11px; opacity: 0.75; }
.ec-viewer .ec-tip .ec-tip-note:not(:first-child) { margin-top: 2px; }
.ec-player [hidden] { display: none !important; }
.ec-player > .ec-viewer:not(:fullscreen, .ec-expanded) { border-radius: 0; }
.ec-player > .ec-viewer::after { display: none; }
.ec-player-steps > ec-graph { border-bottom: 1px solid var(--ecp-border); }
.ec-player .ec-p-panel { padding: 12px 16px; border-bottom: 1px solid var(--ecp-border); box-sizing: border-box; overflow: hidden; }
.ec-player .ec-p-badge { display: block; width: fit-content; padding: 2px 8px; border-radius: 3px; font-size: 11px; font-weight: 600; margin-bottom: 6px; background: var(--ecp-badge-bg); color: var(--ecp-accent); }
.ec-player .ec-p-code { margin: 0; padding: 8px 12px; background: var(--ecp-code-bg); border-radius: 6px; font-size: 12.5px; line-height: 1.5; overflow: hidden; white-space: nowrap; text-overflow: ellipsis; color: inherit; max-width: 100%; box-sizing: border-box; }
.ec-player .ec-p-code code { color: inherit; background: none; padding: 0; font-size: inherit; }
.ec-player .ec-kw { color: var(--ecp-kw); }
.ec-player .ec-fn { color: var(--ecp-fn); }
.ec-player .ec-str { color: var(--ecp-str); }
.ec-player .ec-num, .ec-player .ec-bool { color: var(--ecp-num); }
.ec-player .ec-cmt { color: var(--ecp-cmt); font-style: italic; }
.ec-player .ec-p-narr { margin-top: 8px; font-size: 13px; color: var(--ecp-narr); font-style: italic; overflow: hidden; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; }
.ec-player .ec-p-note { margin: 0; font-size: 14px; line-height: 1.6; overflow: hidden; display: -webkit-box; -webkit-line-clamp: 3; -webkit-box-orient: vertical; }
.ec-player .ec-p-delta { margin-top: 6px; font-size: 11.5px; line-height: 1.6; color: var(--ecp-narr); }
.ec-player .ec-p-chip { display: inline-block; padding: 1px 7px; border-radius: 3px; font-size: 10.5px; font-weight: 500; margin-right: 4px; margin-bottom: 2px; }
.ec-player .ec-p-add { background: var(--ecp-add-bg); color: var(--ecp-add); }
.ec-player .ec-p-rm { background: var(--ecp-rm-bg); color: var(--ecp-rm); }
.ec-player .ec-p-attr { background: var(--ecp-attr-bg); color: var(--ecp-attr); }
.ec-player .ec-p-sel { background: var(--ecp-sel-bg); color: var(--ecp-sel); }
.ec-player .ec-p-timeline { display: flex; height: 6px; gap: 1px; padding: 0 16px; background: var(--ecp-ctrl-bg); cursor: pointer; position: relative; }
.ec-player .ec-p-timeline.ec-p-dense { gap: 0; }
.ec-player .ec-p-seg { flex: 1 1 0; min-width: 0; border-radius: 1px; opacity: 0.45; transition: opacity 0.15s ease, height 0.15s ease, margin-top 0.15s ease; height: 4px; margin-top: 1px; }
.ec-player .ec-p-seg:hover { opacity: 0.75; }
.ec-player .ec-p-seg.ec-on { opacity: 1; height: 6px; margin-top: 0; }
.ec-player .ec-p-bracket { position: absolute; bottom: 0; height: 2px; border-radius: 1px; opacity: 0.6; pointer-events: none; }
.ec-player .ec-p-bar { display: flex; align-items: center; gap: 8px; }
.ec-player .ec-p-bar button { border: none; padding: 0; display: inline-flex; align-items: center; justify-content: center; cursor: pointer; font-size: 14px; font-family: inherit; }
.ec-player .ec-p-bar input[type=range] { flex: 1; min-width: 0; accent-color: var(--ecp-accent); }
.ec-player .ec-p-speed { border: 1px solid var(--ecp-border); border-radius: 4px; padding: 2px 4px; background: transparent; color: inherit; font-family: inherit; cursor: pointer; }
.ec-player-steps .ec-p-bar { padding: 10px 16px; background: var(--ecp-ctrl-bg); }
.ec-player-steps .ec-p-bar button { width: 30px; height: 28px; border-radius: 4px; color: #fff; background: var(--ecp-accent); }
.ec-player-steps .ec-p-bar button:hover { opacity: 0.85; }
.ec-player-steps .ec-p-bar .ec-p-replay { background: var(--ecp-replay); }
.ec-player-steps .ec-p-counter { font-size: 12.5px; min-width: 80px; text-align: right; white-space: nowrap; }
.ec-player-steps .ec-p-speed { font-size: 11.5px; }
.ec-player-traversal .ec-p-bar, .ec-player-chain .ec-p-bar { padding: 8px 10px; font-size: 13px; }
.ec-player-traversal .ec-p-bar button, .ec-player-chain .ec-p-bar button { width: 32px; height: 32px; flex: none; border-radius: 6px; color: var(--ecp-btn-fg); background: var(--ecp-btn-bg); }
.ec-player-traversal .ec-p-counter, .ec-player-chain .ec-p-counter { min-width: 90px; text-align: center; font-variant-numeric: tabular-nums; white-space: nowrap; }
.ec-player-traversal .ec-p-speed, .ec-player-chain .ec-p-speed { border-color: var(--ecp-btn-bg); font-size: 12px; }
.ec-player .ec-p-pills { display: flex; gap: 6px; padding: 8px 10px 2px; flex-wrap: wrap; align-items: center; }
.ec-player .ec-p-pill { padding: 3px 10px; border-radius: 12px; font: inherit; font-size: 11px; cursor: pointer; white-space: nowrap; color: inherit; background: transparent; border: 1px solid var(--ecp-btn-bg); transition: background 0.2s ease, color 0.2s ease, border-color 0.2s ease; }
.ec-player .ec-p-pill.ec-on { background: var(--ecp-accent); color: #fff; border-color: var(--ecp-accent); }
.ec-player .ec-p-caption { font-size: 11px; opacity: 0.7; padding: 0 10px 8px; }
`;

// The theme, "light" or "dark", or a CSS variable that holds it: the automatic theme's, whose
// value follows the page's color scheme by the same rules as the SVG's colors
function themeOf(root, theme) {
  const name = /^var\((--[\w-]+)\)$/.exec(theme ?? "");
  return name ? getComputedStyle(root).getPropertyValue(name[1]).trim() : theme;
}

// The document or the shadow root that `root` is in (as marimo shows a widget in one), whose
// focus and full screen are the plot's, and which needs the style as well as the page
function addStyle(root) {
  const found = root.getRootNode();
  const tree = found instanceof ShadowRoot ? found : document;
  for (const at of new Set([document, tree])) {
    if (at.getElementById("ec-viewer-style")) continue;
    const style = document.createElement("style");
    style.id = "ec-viewer-style";
    style.textContent = STYLE;
    // Before the plots' own styles, as in the page's head
    if (at === document) document.head.appendChild(style);
    else at.prepend(style);
  }
  return tree;
}

// options:
// - theme, the plot's (see `themeOf()`), and scheme, a variable that holds the theme that the
//   root's colors are in, which the theme control switches by a class on the root, `ec-light`,
//   `ec-dark` or `ec-auto` (see `_Colors.scoped()` in `svg_renderer.py`)
// - font, the panel's and the tooltips', and tip, the tooltips' colors (bg and fg)
// - call, the `plot()` call, for "Copy as code": `args`, [name, Python source] for each argument
//   given, and `params`, the parameters' names in order; and moves, true where `plot()` lays
//   the nodes out for their size
// - tone, the edges' tone that `plot()` was given (`value`: "auto", "over" or "log") and what
//   "auto" is for this plot (`auto`), and shade, true for nodes shaded as spheres
// - keys, the legend's swatches in the order of their places, as `filters=` names them: each
//   one's `attr`, `of` ("nodes" or "edges"), its group's `value` (as JSON has it) and that value
//   as Python `source`
// - state, the view and the filters that `plot()` was given to start with, as the host has them
//   (see `state` below)
// The plot's background is `root`'s
export function mount(root, buffer, options = {}) {
  const data = parse(buffer);
  const { header } = data;
  // The levels that a summary's blocks open into, decoded as they open
  const levels = levelChunks(header.levels, root.querySelector?.("script.ec-chunks") ?? null,
    root.querySelector?.("script.ec-level-tips") ?? null, levelHost(root));
  // The members' table, where the legend or the filters reach them (see `src/scene/chunks.rs`)
  const members = levels?.members() ?? null;
  // The nodes that the legend hides, none at first
  data.hidden = 0;
  const tree = addStyle(root);
  root.classList.add("ec-viewer");
  const canvas = document.createElement("canvas");
  canvas.tabIndex = 0;
  canvas.className = "ec-grab";
  canvas.setAttribute("role", "img");
  // Said again when the Layout tab switches between 2D and 3D
  const describe = () => {
    const moves = space
      ? "Drag to turn it, and right-drag or drag with Ctrl or Command to pan, or on a touch screen drag with one finger to turn it and two to pan"
      : "Drag to pan";
    const rest = options.player
      ? "the arrow keys go to the frame before and the next, Space plays or pauses the frames, and Home and End go to the first and the last"
      : "click one to select it, with Shift to add it, Shift and drag to lasso nodes, Esc to clear; / to search the nodes; the Settings button opens the plot's controls, where the Layout tab runs a force layout, while which a node can be dragged, and switches between 2D and 3D";
    const stands = header.groups?.count && !options.player
      ? "; where nodes are small on screen, a disc stands in for each group of them, which a click glides to and a click with Shift selects"
      : "";
    canvas.setAttribute("aria-label", `Graph of ${header.nodes} nodes and ${header.edges} edges. ${moves}; zoom with the buttons, the keys + and -, or the wheel once clicked; F for full screen; hover over a node or an edge for its details; ${rest}${stands}`);
  };
  // In 3D a touch turns the camera rather than scrolling the page
  if (header.space) canvas.style.touchAction = "none";
  root.prepend(canvas);
  // A moved view may draw as few as `BUDGET_MIN` edges at once, so past that many they go in a
  // random order, to be a fair share; `edgeRow` is each one's place in the scene's order, its row
  // of the tooltips
  const edgeRow = header.edges > BUDGET_MIN ? shuffleEdges(data) : null;
  // And a scene's edges', of the graph's edges they are (`base`, -1 for one counted)
  const rowsOf = (base) => {
    const rows = new Int32Array(base.length);
    for (let q = 0; q < base.length; q++) rows[q] = base[q] < 0 ? -1 : edgeRow ? edgeRow[base[q]] : base[q];
    return rows;
  };
  // The selection, drawn as `highlight=` would draw what is selected, which "Copy as code"
  // writes: the nodes chosen, and the edges (j, in the drawing order), whose ends are highlighted
  // with them as `highlight_edges=` has them. An edge is chosen with the others between its ends,
  // as `highlight_edges=[(u, v)]` takes them. And the legend's swatches turned off (their places
  // plus 1, as the payload's "node_key" and "edge_key" count them), whose nodes and edges are
  // hidden, with the edges of the nodes hidden. Without a selection, the payload's own
  // highlighting is drawn. A player's frames are drawn instead (see `player()`), without one
  const sel = options.player ? null : header.select;
  const chosen = { nodes: new Set(), edges: new Set() };
  // The state last told to the host, as JSON, and the timers of the changes settling (see `report()`)
  const told = {}, settling = {};
  const off = new Set();
  // The Filter tab's filters: each one's column (of `header.filters`) and range, from `lo` to `hi`.
  // One at its column's whole range hides nothing; a narrower one hides the nodes or the edges
  // outside it and those without a value, and a node hidden hides its edges
  const filters = [];
  const narrowed = (q) => q.lo > q.col.min || q.hi < q.col.max;
  // A filter's test of a node, an edge or a member, in the payload's floats, whose values are less
  // the least
  const valuesOf = (col) => (col.of !== "members" ? data[col.column] : members.ready ? members[col.column] : NaN);
  function within(q) {
    const values = valuesOf(q.col), lo = Math.fround(q.lo - q.col.min), hi = Math.fround(q.hi - q.col.min);
    return (i) => {
      const v = at(values, i);
      return v >= lo && v <= hi;
    };
  }
  // The columns as the payload has them (in the shuffled order, where the edges are shuffled)
  const orig = {
    r: data.r, width: data.width, opacity: data.opacity, bow: data.bow, fill: data.fill, border: data.border,
    border_width: data.border_width, border_opacity: data.border_opacity, order: data.order, color: data.color,
    label_color: data.label_color, label_order: data.label_order, hidden: data.hidden,
  };
  // The columns that the selection and the legend give, the edges' levels with a selection, those
  // hidden, and the selected edges, whose labels come first
  let styled = { ...orig, edgeLevel: null, edgeHidden: null, edgeFirst: null, memberHidden: null };
  // Its place among the contexts that the page's plots hold (see `hold()`)
  const held = { release: () => release() };
  const r = lasting(canvas, data, () => back(), () => letGo(held));
  if (!r) {
    canvas.remove();
    const msg = document.createElement("div");
    msg.className = "ec-message";
    msg.textContent = "This plot needs WebGL 2, which this browser doesn't have.";
    root.append(msg);
    return null;
  }
  hold(held);
  const textCanvas = document.createElement("canvas");
  textCanvas.className = "ec-text";
  textCanvas.setAttribute("aria-hidden", "true");
  canvas.after(textCanvas);
  const words = labelLayer(textCanvas, data, options.font ?? "system-ui, sans-serif");
  let labelTexts = null;

  // The camera: the scene point at the center, and the zoom. At zoom 1 the scene's frame fits
  // the canvas as the SVG's viewBox fits its box. In 3D (`space`), the point that it turns about
  // (its target, `cx`, `cy` and `z`), its turn (`yaw` and `pitch`, in degrees) and its zoom, as
  // `eyeFor()` has them; what it sees is drawn as a 2D scene at the frame's middle at zoom 1
  // (`flat()`), where it draws the target at the layout's middle. The Layout tab switches between
  // the two (see `setSpace()`)
  const [vx, vy, vw, vh] = header.viewbox;
  let space = header.space ?? null;
  describe();
  const flatHome = { cx: vx + vw / 2, cy: vy + vh / 2, zoom: 1 };
  const homeOf = (s) => (s ? { cx: s.center[0], cy: s.center[1], z: s.center[2], yaw: s.yaw, pitch: s.pitch, zoom: 1 } : flatHome);
  let home = homeOf(space);
  const cam = { ...home };
  const flat = () => (space ? flatHome : cam);
  const fit = (w, h) => Math.min(w / vw, h / vh);
  // Nodes grow with the square root of the zoom, so that zooming in opens up space between them,
  // but a summary's that opens grows with it, as its blocks' children are placed in their discs
  // (in 3D, their spheres); and its zoom goes further, to its deepest blocks' children. Its blocks
  // open in the dimensions that the payload lays them out in, and not where the Layout tab has the
  // nodes in the other
  const opens = () => Boolean(levels) && Boolean(space) === Boolean(header.space);
  const growth = (zoom) => (opens() ? zoom : Math.sqrt(zoom));
  const zoomMax = () => (opens() ? 1000 * ZOOM_MAX : ZOOM_MAX);
  function view() {
    // At most `CANVAS_MAX` pixels along either side, scaled alike, so that the drawing keeps its
    // shape on a large screen
    const [cw, ch] = [canvas.clientWidth, canvas.clientHeight];
    const dpr = Math.min(window.devicePixelRatio || 1, CANVAS_MAX / Math.max(cw, ch, 1));
    const w = Math.max(1, Math.round(cw * dpr));
    const h = Math.max(1, Math.round(ch * dpr));
    if (canvas.width !== w || canvas.height !== h) [canvas.width, canvas.height] = [w, h];
    const unit = fit(w, h), c = flat();
    const px = unit * c.zoom;
    const scale = [px / (w / 2), -px / (h / 2)];
    // Edges keep their width, and the nodes' borders theirs where the nodes grow with the zoom
    // (in 3D, as near as they are, as the eye grows them by the zoom, see `eyeFor()`)
    return {
      w, h, scale, offset: [-c.cx * scale[0], -c.cy * scale[1]], unit, radius: unit * growth(c.zoom),
      line: opens() ? (space ? unit / cam.zoom : unit) : undefined, space: space ? eyeFor(cam) : null,
    };
  }

  // A 3D camera as `Space::eye()` in `src/scene/space.rs` has it: the target, the sines and
  // cosines of the yaw and the pitch, where it draws the target and the eye's distance from it at
  // the zoom and at zoom 1, how the nodes grow with the zoom (`growth()`), and the layout's radius,
  // as `SPACE` takes them. The eye stands where a sphere of the layout's radius fills the field of
  // view, 30 degrees
  const focalOf = (s) => (s ? s.radius / Math.sin(Math.PI / 12) : 0);
  let focal = focalOf(space);
  function eyeFor(c) {
    const yaw = (c.yaw * Math.PI) / 180, pitch = (c.pitch * Math.PI) / 180;
    return {
      target: [c.cx, c.cy, c.z], turn: [Math.sin(yaw), Math.cos(yaw), Math.sin(pitch), Math.cos(pitch)],
      eye: [space.center[0], space.center[1], focal / c.zoom, focal], root: growth(c.zoom), depth: space.radius,
    };
  }
  // From (x, y) across the view and the depth toward the eye to the scene's axes, as the turn
  // takes them back (see `see()` in `SPACE`)
  function unturned(e, x, y, w) {
    const [sy, cy, sp, cp] = e.turn, z = -sp * y + cp * w;
    return [cy * x + sy * z, cp * y + sp * w, -sy * x + cy * z];
  }
  const wrapYaw = (yaw) => (yaw >= -180 && yaw < 180 ? yaw : ((((yaw + 180) % 360) + 360) % 360) - 180);
  // What the camera sees, for the labels, the picker, hover and the lasso: the columns of `data`
  // with each node's x, y and r where it's drawn in the flat scene, those too near the eye or
  // behind it hidden, with the edges to them, and each node's depth toward the eye and step of its
  // fade (`step`, of `FADE_STEPS`). With them, the order to draw the nodes in, by level and then
  // far to near, as the builder orders them, and the labels' priority, by level, radius as drawn,
  // degree and index (see `labels::priority()`). Kept while the camera and the columns stay; the
  // order is made again each time for up to `ORDER_EVERY` nodes, and the priority for up to
  // `PRIORITY_EVERY`, and past that only where `exact` (as the camera settles), as they take
  // longer than a frame. With a summary's blocks open, those of the scene drawn (`scene`, see
  // `openFor()`), all at one level, the labels in its own priority. With stand-ins (see
  // `standFor()`), of what that scene draws (its `list`), each one shown where it is drawn more
  // than half faded in. `seenSteps()` makes it in steps, with `sliced` a slice at a time
  const ORDER_EVERY = 100000, PRIORITY_EVERY = 5000;
  let seenAs = null, degree = null;
  const levelCol = () => styled.level ?? data.node_level;
  // The scene's columns move in place, as its blocks open (`placings`)
  function viewKey() {
    return `${cam.cx} ${cam.cy} ${cam.z} ${cam.yaw} ${cam.pitch} ${cam.zoom} ${scene ? placings : ""}`;
  }
  function seen(exact = false) {
    return finished(seenSteps(exact, false));
  }
  // `seen(true)` a slice at a time, the steps shared by all that wait for the same view
  // (`seeing`)
  let seeing = null;
  function* seenSlices() {
    const key = viewKey();
    if (seeing?.key !== key) seeing = { key, wait: sharedSteps(seenSteps(true, true)) };
    const job = seeing, s = yield* job.wait();
    if (seeing === job) seeing = null;
    return s;
  }
  function* seenSteps(exact, sliced) {
    const d = scene ?? data, n = d.header.nodes, m = d.header.edges, list = d.list ?? null;
    const count = list ? list.length : n, own = scene !== null && !scene.stand;
    const from = { x: d.x, y: d.y, z: d.z, r: d.r, hidden: d.hidden, opacity: d.opacity, level: own ? null : levelCol() };
    const key = viewKey();
    const same = seenAs && seenAs.key === key && Object.keys(from).every((k) => seenAs.from[k] === from[k]);
    if (same && (seenAs.exact || !exact)) return seenAs;
    const e = eyeFor(cam), [tx, ty, tz] = e.target, [sy, cy, sp, cp] = e.turn, [ax, ay, dist] = e.eye;
    const x = new Float32Array(n), y = new Float32Array(n), r = new Float32Array(n);
    const depth = new Float32Array(n), step = new Uint8Array(n);
    let culled = null;
    for (let p = 0; p < count; p++) {
      if (sliced && (p + 1) % SLICE_WORK === 0) yield;
      const i = list ? list[p] : p;
      const qx = at(d.x, i) - tx, qy = at(d.y, i) - ty, qz = at(d.z, i) - tz;
      const z = sy * qx + cy * qz, w = sp * qy + cp * z, ahead = dist - w;
      depth[i] = w;
      if (ahead < NEAR * dist) {
        (culled ??= new Uint8Array(n))[i] = 1;
        continue;
      }
      const s = focal / ahead;
      x[i] = ax + (cy * qx - sy * qz) * s;
      y[i] = ay + (cp * qy - sp * z) * s;
      r[i] = at(d.r, i) * e.root * (dist / ahead);
      step[i] = Math.round(Math.min(Math.max(-w / space.radius, 0), 1) * FADE_STEPS);
    }
    const out = Object.assign(Object.create(d), { x, y, r, depth, step, key, from });
    if (d.stand) {
      out.hidden = new Float32Array(n).fill(1);
      for (let p = 0; p < count; p++) {
        const i = list[p];
        out.hidden[i] = culled?.[i] || d.hidden[i] > 0.5 ? 1 : 0;
      }
    } else if (culled) {
      out.hidden = Float32Array.from(culled, (c, i) => (c ? 1 : at(d.hidden, i)));
    }
    // The edges' opacities when first read (by the picker), as they take as long as the rest
    if (culled) {
      let opacity = null;
      Object.defineProperty(out, "opacity", {
        get() {
          if (!opacity) {
            opacity = new Float32Array(m);
            for (let j = 0; j < m; j++) opacity[j] = culled[at(d.src, j)] || culled[at(d.tgt, j)] ? 0 : at(d.opacity, j);
          }
          return opacity;
        },
      });
    }
    const level = from.level, lv = (i) => (level === null || i >= header.nodes ? 0 : at(level, i));
    const kept = same || (seenAs && seenAs.from.level === level && seenAs.header === d.header) ? seenAs : null;
    // A stand-ins' scene's labels in the priority of the one before it, as they differ only where
    // the cut does, until the camera stops
    const keptLabels = kept ?? (seenAs?.stand && d.stand ? seenAs : null);
    // The order is the same while the camera only pans and zooms, as the depths all move alike, but
    // for their rounding, and the nodes keep still (a scene's, as `moves` counts): kept past
    // `PRIORITY_EVERY` nodes until the camera stops
    const turn = `${cam.yaw} ${cam.pitch} ${scene ? moves : ""}`;
    const along = !exact && count > PRIORITY_EVERY && seenAs && Object.getPrototypeOf(seenAs) === d && seenAs.turn === turn &&
      ["x", "y", "z", "level"].every((k) => seenAs.from[k] === from[k]);
    out.turn = turn;
    // Packed into doubles, to sort as numbers: the level, the depth in 2^D steps and the index
    if (along) {
      out.order = seenAs.order;
    } else if (count <= ORDER_EVERY || exact || !kept) {
      const I = Math.max(1, Math.ceil(Math.log2(n + 1))), D = 51 - I, P = 2 ** I;
      let lo = Infinity, hi = -Infinity;
      for (let p = 0; p < count; p++) {
        const w = depth[list ? list[p] : p];
        [lo, hi] = [Math.min(lo, w), Math.max(hi, w)];
      }
      const q = hi > lo ? (2 ** D - 1) / (hi - lo) : 0;
      const key = (i) => (lv(i) * 2 ** D + Math.floor((depth[i] - lo) * q)) * P + i;
      const keys = list ? Float64Array.from(list, key) : Float64Array.from(depth, (_, i) => key(i));
      if (sliced) yield* sorting(keys);
      else keys.sort();
      out.order = Uint32Array.from(keys, (k) => k % P);
    } else {
      out.order = kept.order;
    }
    if (own) {
      out.label_order = scene.label_order;
    } else if (count <= PRIORITY_EVERY || exact || !keptLabels) {
      if (!degree) {
        degree = new Uint32Array(header.nodes);
        for (let j = 0; j < header.edges; j++) {
          degree[at(data.src, j)]++;
          degree[at(data.tgt, j)]++;
        }
      }
      const labels = scene ? scene.label_order.slice() : Uint32Array.from({ length: n }, (_, i) => i);
      const cmp = (a, b) => lv(b) - lv(a) || r[b] - r[a] || (degree[b] ?? 0) - (degree[a] ?? 0) || a - b;
      if (sliced) {
        yield;
        out.label_order = yield* sorting(labels, cmp);
      } else {
        out.label_order = labels.sort(cmp);
      }
    } else {
      out.label_order = keptLabels.label_order;
    }
    out.exact = !along && (count <= ORDER_EVERY || exact) && (own || count <= PRIORITY_EVERY || exact);
    seenAs = out;
    return out;
  }
  // Whether a node drawn after node k, as the builder takes it (nearer, or as near and later),
  // covers some of the box `b` of its label, in pixels of the canvas's box, as
  // `labels::Cover` has it, by a grid of the nodes drawn, made when first wanted
  function coverOf(s, v) {
    const n = s.header.nodes, cell = Math.max(8 * words.state.size, 1);
    const cols = Math.ceil(v.cw / cell) + 2, rows = Math.ceil(v.ch / cell) + 2;
    const X = (i) => v.cw / 2 + (s.x[i] - v.cx) * v.px, Y = (i) => v.ch / 2 + (s.y[i] - v.cy) * v.px;
    const ix = (u) => Math.min(cols - 1, Math.max(0, Math.floor(u / cell) + 1));
    const iy = (u) => Math.min(rows - 1, Math.max(0, Math.floor(u / cell) + 1));
    let cells = null;
    return (k, b) => {
      if (!cells) {
        // Of a stand-ins' scene, what it draws
        cells = Array.from({ length: cols * rows }, () => []);
        const list = s.list ?? null;
        for (let p = 0; p < (list ? list.length : n); p++) {
          const j = list ? list[p] : p, rj = s.r[j] * v.grow, xj = X(j), yj = Y(j);
          if (at(s.hidden, j) > 0 || xj + rj < -cell || xj - rj > v.cw + cell || yj + rj < -cell || yj - rj > v.ch + cell) continue;
          for (let c = ix(xj - rj); c <= ix(xj + rj); c++) for (let q = iy(yj - rj); q <= iy(yj + rj); q++) cells[q * cols + c].push(j);
        }
      }
      for (let c = ix(b[0]); c <= ix(b[2]); c++) {
        for (let q = iy(b[1]); q <= iy(b[3]); q++) {
          for (const j of cells[q * cols + c]) {
            if (s.depth[j] < s.depth[k] || (s.depth[j] === s.depth[k] && j <= k)) continue;
            const dx = Math.max(b[0] - X(j), 0, X(j) - b[2]), dy = Math.max(b[1] - Y(j), 0, Y(j) - b[3]), rj = s.r[j] * v.grow;
            if (dx * dx + dy * dy < rj * rj) return true;
          }
        }
      }
      return false;
    };
  }

  // The theme's color table, and the background, which change with the page's color scheme,
  // and the text color, the edge labels'
  let shown = null;
  function applyTheme() {
    const dark = themeOf(root, options.scheme ?? options.theme) === "dark";
    const { backgroundColor: bg, color: ink } = getComputedStyle(root);
    if (shown && shown.dark === dark && shown.bg === bg && shown.ink === ink) return false;
    const table4 = dark ? header.colors.dark : header.colors.light;
    const colors = table4.map(([cr, cg, cb, ca]) => `rgba(${Math.round(cr * 255)}, ${Math.round(cg * 255)}, ${Math.round(cb * 255)}, ${ca})`);
    shown = { dark, bg, ink, colors, table4, faded: new Map() };
    r.setColors(table4, cssRgb(bg));
    return true;
  }
  applyTheme();
  // In 3D, a label's color c of the table faded with its node by `step` (see `seen()`), as CSS
  function fadedColor(c, step) {
    if (!step) return shown.colors[c];
    const key = c * (FADE_STEPS + 1) + step;
    let css = shown.faded.get(key);
    if (css === undefined) {
      const [cr, cg, cb, ca] = shown.table4[c];
      const [fr, fg, fb] = towardBg([cr, cg, cb], cssRgb(shown.bg), (0.65 * step) / FADE_STEPS).map((v) => Math.round(v * 255));
      css = `rgba(${fr}, ${fg}, ${fb}, ${ca})`;
      shown.faded.set(key, css);
    }
    return css;
  }
  const tones = options.tone ?? { value: "auto", auto: "over" };
  const toneOf = (value) => (value === "auto" ? tones.auto : value);
  r.setTone(toneOf(tones.value));
  r.setShade(Boolean(options.shade));

  // A moved view draws the budget's edges at once, and the rest over the frames that follow, as
  // many a frame as keep up with the display, by the times of the frames drawn one after another
  // (`last`, the time of the frame before, if it drew)
  // (a summary that opens has up to the open blocks' edges more)
  const budget = frameBudget(BUDGET, BUDGET_MIN, levels ? Math.max(header.edges, 4 * BUDGET) : header.edges);
  let pending = false, refining = 0, last = null;

  // A summary's blocks, open as they are zoomed into or clicked (see `levelWant()`): how
  // far each one open is (from 0 to 1, as it opens or closes), those opened by a click and those
  // closed by one, and the scene drawn with them (see `levelScene()`), or null for `data` itself,
  // with the columns of `data` that it has (`made`) and the nodes' places (`placed`). Its edges
  // are as wide and as opaque as the controls have the summary's (`edgeLook`, by the factor of
  // the width). `stepped` is when the blocks last moved, while they move, and `building` the
  // scene on its way, made `SLICE_MS` a frame (see `levelSteps()`), with what it is made of
  const blockTree = levels && levelTree(levels);
  const opened = new Map(), pinned = new Set(), shut = new Set();
  const edgeLook = { width: 1, opacity: null };
  const MADE_OF = ["fill", "border", "border_width", "border_opacity", "hidden", "label_color", "label_order", "color", "width", "opacity", "bow", "order"];
  let scene = null, made = null, placed = null, stepped = null, sceneTexts = null, blocksOpen = false;
  let building = null, placings = 0, moves = 0;
  // Opens and closes the blocks a step, and makes the scene to draw; true while they move, or
  // while a scene is on its way. The scene drawn has the blocks of `opened`: one with others is
  // made a slice a frame while it is drawn, and a block comes in (at 0), or goes once closed, as
  // that one is drawn instead. A block opens and closes in the scene that it came in, or in one
  // made with it moving, whose edges drawn closed are there for it: one open all the way waits
  // for such a scene to start closing
  function openFor(now) {
    if (!levels) return false;
    if (!opens()) {
      for (const s of [opened, pinned, shut]) s.clear();
      building = null;
    } else {
      // In 3D, as the eye sees the blocks' spheres in the flat scene (see `levelWant()`)
      const cw = canvas.clientWidth, ch = canvas.clientHeight, c = flat(), px = fit(cw, ch) * cam.zoom;
      const v = { cx: c.cx, cy: c.cy, px: fit(cw, ch) * c.zoom, cw, ch, eye: space ? eyeFor(cam) : null };
      const want = levelWant(data, levels, v, pinned, shut, opened, styled.empty);
      // The simulation stops as a block opens, as the levels are laid out about the discs
      if (want.size && sim.status === "running") pauseSim();
      const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
      const step = reduced ? 1 : (stepped === null ? 1000 / 60 : Math.min(now - stepped, 50)) / OPENING;
      const of = [...MADE_OF.map((name) => data[name]), edgeLook.width, edgeLook.opacity, styled.memberHidden];
      const style = header.style, m = header.edges;
      const look = () => ({
        width: (style?.edge_width ?? 1) * edgeLook.width, opacity: edgeLook.opacity ?? style?.edge_opacity ?? 1,
        color: sel?.edge ?? (m ? at(orig.color, 0) : 0), bow: m ? at(data.bow, 0) : 0, hide: styled.memberHidden,
        empty: styled.empty, muted: sel && [sel.muted, sel.muted_border],
      });
      const camAt = space ? [cam.cx, cam.cy, cam.z] : [cam.cx, cam.cy];
      // Drawn about the camera, so that the deepest blocks keep their places in 32-bit floats
      const drawn = (s) => {
        s.origin = camAt;
        s.edgeRow = rowsOf(s.edgeBase);
        [scene, made, placed, sceneTexts, filled] = [s, of, null, null, ""];
      };
      // The look changed, at once
      if (scene && of.some((c, i) => c !== made[i])) {
        building = null;
        drawn(levelScene(data, levels, blockTree, opened, look()));
      }
      // Those that come, each block's children once it is open all the way, and those that go,
      // closed, with those in them
      const come = [], go = new Set();
      for (const b of want) {
        const p = levels.parent[b];
        if (!opened.has(b) && (p === null || opened.get(p) >= 1)) {
          come.push(b);
          levels.opened?.(b);
        }
      }
      for (const [b, p] of opened) {
        if (p > 0 || want.has(b)) continue;
        for (const d of opened.keys()) if (blockTree.holds(b, d)) go.add(d);
      }
      let moved = false, moving = come.length > 0;
      const leave = [];
      for (const [b, p] of opened) {
        const to = want.has(b) ? 1 : 0;
        if (p >= 1 && !to && !(scene?.moving.has(b) && (!building || building.moving.has(b)))) {
          leave.push(b);
          moving = true;
          continue;
        }
        const q = p < to ? Math.min(to, p + step) : Math.max(to, p - step);
        if (q !== p) {
          opened.set(b, q);
          moved = true;
        }
        if (q !== to) moving = true;
      }
      // And a step more where a block wanted waits for its parent, now open all the way
      for (const b of want) if (!opened.has(b) && opened.get(levels.parent[b]) >= 1) moving = true;
      // The scene wanted: the blocks open but those going, and those coming, moving where they
      // are, come or leave; with none, the summary's, at once
      if (!building && (come.length || go.size || leave.length)) {
        const next = new Map();
        for (const [b, p] of opened) if (!go.has(b)) next.set(b, leave.includes(b) ? 0.5 : p);
        for (const b of come) next.set(b, 0);
        if (!next.size) opened.clear();
        else {
          const steps = levelSteps(data, levels, blockTree, next, look());
          building = { steps, of, moving: new Set([...next].filter(([, p]) => p < 1).map(([b]) => b)) };
          // Those in a block moving are too (see `levelScene()`)
          for (const b of next.keys()) {
            for (let x = levels.parent[b]; x !== null; x = levels.parent[x]) if (building.moving.has(x)) building.moving.add(b);
          }
        }
      }
      if (building) {
        const until = performance.now() + SLICE_MS;
        let made_;
        do made_ = building.steps.next(); while (!made_.done && performance.now() < until);
        if (made_.done) {
          const s = made_.value, then = building.of;
          building = null;
          // Drawn unless a block moves that it doesn't have moving, one that goes from it opens
          // again, or the look changed: else made again
          const gone = (b) => b !== null && !s.blocks.has(b) && (opened.get(b) <= 0 || gone(levels.parent[b]));
          const fits = (b) => (s.blocks.has(b) ? s.moving.has(b) || (opened.get(b) ?? 0) >= 1 : gone(b));
          if (!of.some((c, i) => c !== then[i]) && [...s.blocks, ...opened.keys()].every(fits)) {
            for (const b of [...opened.keys()]) if (!s.blocks.has(b)) opened.delete(b);
            for (const b of s.blocks) if (!opened.has(b)) opened.set(b, 0);
            drawn(s);
          }
        }
        moving = true;
      }
      stepped = moving ? now : null;
      if (opened.size && scene) {
        if (scene.origin.length !== camAt.length || Math.hypot(...camAt.map((a, i) => a - scene.origin[i])) * px > 1e6) {
          [scene.origin, placed] = [camAt, null];
        }
        const at0 = [data.x, data.y, data.z, data.r];
        if (!placed || moved || sim.status === "running" || at0.some((c, i) => c !== placed[i])) {
          const fresh = !placed;
          placeLevels(scene, opened, easeInOut);
          placings++;
          moves++;
          placed = at0;
          if (fresh) r.swap(scene);
          else r.update(["x", "y", "z", "r", "hidden", "opacity"], scene);
        }
        return moving;
      }
      if (building) return true;
    }
    if (scene) {
      [scene, made, placed, sceneTexts, filled, scenePick] = [null, null, null, null, "", null];
      r.swap(data);
    }
    return false;
  }
  // A large graph's stand-ins (see `standCut()`), with the payload's groups, in 3D and in 2D, but
  // not in a player: the scene of them (see `standScene()`) drawn in place of `data` where some
  // group is small enough on screen, made again as the cut through the groups changes, a slice a
  // frame (`SLICE_MS`) while the one before is drawn, and at once as the controls change the look
  // or the space changes. Its colors are those of the table from `stand.colorAt`, the means of
  // the groups' fills and then of their borders, in both themes. While the simulation runs, the
  // groups keep the tree that the payload has, and their middles and spreads follow the nodes
  // every `STAND_TICKS` of its steps, and the nodes drawn follow at each one, in place. Each frame
  // places its stand-ins and fades them; true while a scene is on its way, or the cut is to change
  const STAND_TICKS = 4;
  const groups = groupTree(data), groupEnd = groups && groupEnds(groups);
  // Each group's root and cluster, and the clusters' groups, which are named (`groupNames`, null
  // for the others) and labelled as a node is
  const groupRoot = groups && groupRoots(groups, header.groups.roots);
  const groupNames = groups && Array.from(groupRoot.cluster, (c, g) => (groupRoot.root[g] === g && c >= 0 && header.cluster ? header.cluster.names[c] : null));
  const groupNamed = groups && Uint8Array.from(groupNames, (name) => (name === null ? 0 : 1));
  // Where the nodes' labels differ in color, a cluster's stand-in's is that of most of its nodes
  // shown
  function labelColors() {
    const col = data.label_color, G = groups.count;
    if (col == null || typeof col === "number") return null;
    const most = new Uint32Array(G), tally = new Map(), C = header.colors.light.length;
    for (let k = 0; k < header.nodes; k++) {
      const g = groups.of[k] - 1;
      if (g < 0 || at(data.hidden, k) >= 1) continue;
      const key = groupRoot.root[g] * C + at(col, k);
      tally.set(key, (tally.get(key) ?? 0) + 1);
    }
    const top = new Uint32Array(G);
    for (const [key, c] of tally) {
      const g = Math.floor(key / C);
      if (c > top[g]) [top[g], most[g]] = [c, key % C];
    }
    return most;
  }
  // The labels' texts with the clusters' names after the nodes', as a stand-in is node n + g
  function standTexts() {
    if (stand.texts?.of !== labelTexts) {
      const nodes = labelTexts?.nodes;
      stand.texts = { of: labelTexts, texts: labelTexts && { ...labelTexts, nodes: nodes && [...nodes, ...groupNames] } };
    }
    return stand.texts.texts;
  }
  // The share of a group's spread that the eye sees across, in 3D and in 2D
  const standAcross = () => (space ? 2 / 3 : 1);
  // In 2D, a stand-ins' scene as the picker, hover, the lasso and the labels take it, each row
  // that it draws shown where it is drawn more than half faded in, as `seen()` has it in 3D; and
  // otherwise the scene drawn
  let flatAs = null;
  function flatScene() {
    if (!scene?.stand || space) return scene;
    if (flatAs?.of !== scene || flatAs.placings !== placings) {
      const hidden = new Float32Array(scene.header.nodes).fill(1);
      for (const k of scene.list) hidden[k] = scene.hidden[k] > 0.5 ? 1 : 0;
      flatAs = { of: scene, placings, s: Object.assign(Object.create(scene), { hidden }) };
    }
    return flatAs.s;
  }
  const LOOK_OF = ["fill", "border", "border_width", "border_opacity", "hidden", "label_color", "color", "width", "opacity", "bow", "loop_size"];
  const stand = { stats: null, statsOf: null, ticks: 0, size: null, look: null, lookOf: null, colorAt: -1, building: null, texts: null };
  function standFor() {
    const unstand = () => {
      stand.building = null;
      if (!scene?.stand) return false;
      [scene, made, placed, sceneTexts, filled, scenePick] = [null, null, null, null, "", null];
      r.swap(data);
      return false;
    };
    if (!groups || levels || options.player) return unstand();
    // Of the nodes shown, where they are now: while the simulation runs, every `STAND_TICKS` of
    // its steps, and at once as their radii, those shown or the space change
    const statsOf = [data.x, data.y, data.z, data.r, data.hidden], was = stand.statsOf;
    const due = !was || sim.status !== "running" || (data.z == null) !== (was[2] == null) || statsOf.slice(3).some((c, i) => c !== was[3 + i]) ||
      sim.ticks < stand.ticks || sim.ticks >= stand.ticks + STAND_TICKS;
    if (due && (!was || statsOf.some((c, i) => c !== was[i]))) {
      const stats = groupStats(groups, data.x, data.y, data.z, data.hidden);
      stand.size = groupMean(groups, (k) => at(data.r, k) ** 2, stats.count, data.hidden).map(Math.sqrt);
      [stand.stats, stand.statsOf, stand.ticks] = [stats, statsOf, sim.ticks];
    }
    const { stats, size } = stand, G = groups.count;
    // The look is of those shown, and not of where they are
    const lookOf = [...LOOK_OF.map((name) => data[name]), data.z == null];
    const looked = stand.lookOf !== null && lookOf.every((c, i) => c === stand.lookOf[i]);
    if (!looked) {
      const { light, dark } = header.colors;
      if (stand.colorAt < 0) {
        stand.colorAt = light.length;
        for (const t of [light, dark]) t.push(...Array.from({ length: 2 * G }, () => [0, 0, 0, 0]));
      }
      for (const t of [light, dark]) {
        for (const [col, from] of [[data.fill, 0], [data.border, G]]) {
          const mean = groupColors(groups, col, t, stats.count, data.hidden);
          for (let g = 0; g < G; g++) {
            const lab = mean.subarray(4 * g, 4 * g + 4);
            t[stand.colorAt + from + g] = stats.count[g] ? [...fromOklab(lab), lab[3]] : [0, 0, 0, 0];
          }
        }
      }
      shown = null;
      applyTheme();
      stand.look = {
        fill: stand.colorAt, border: stand.colorAt + G,
        width: groupMean(groups, (k) => at(data.border_width, k), stats.count, data.hidden),
        opacity: groupMean(groups, (k) => at(data.border_opacity, k), stats.count, data.hidden),
        named: groupNamed, label: labelColors(),
      };
      [stand.lookOf, stand.building] = [lookOf, null];
    }
    // Each group's radius as drawn, from its spread as the eye sees it across (the root of two
    // thirds of it, in 3D) and its nodes', and on screen, in CSS pixels, in 3D by its middle
    const unit = fit(canvas.clientWidth, canvas.clientHeight), across = standAcross();
    const radius = (g) => Math.sqrt(across * stats.spread[g] ** 2 * cam.zoom + size[g] ** 2);
    const e = space ? eyeFor(cam) : { target: [], turn: [], eye: [], root: growth(cam.zoom) };
    const [tx, ty, tz] = e.target, [sy, cy, sp, cp] = e.turn, dist = e.eye[2];
    const onScreen = (g) => {
      if (!stats.count[g]) return 0;
      if (!space) return radius(g) * e.root * unit;
      const m = stats.middle, qx = m[3 * g] - tx, qy = m[3 * g + 1] - ty, qz = m[3 * g + 2] - tz;
      const z = sy * qx + cy * qz, ahead = dist - (sp * qy + cp * z);
      return ahead < NEAR * dist ? Infinity : radius(g) * e.root * (dist / ahead) * unit;
    };
    const cut = standCut(groups, groupEnd, onScreen);
    if (!cut.some((c) => c > 0)) return unstand();
    const same = (a) => a?.length === cut.length && a.every((c, g) => c === cut[g]);
    // Where the scene's rows are from: the nodes', and the groups' middles
    const placeOf = [data.x, data.y, data.z, data.r, stats];
    const adopt = (s) => {
      // As they are now, where the nodes moved while it was made
      placeNodes(s, data, stats.middle);
      s.placeOf = placeOf;
      s.edgeRow = rowsOf(s.edgeBase);
      [scene, made, placed, sceneTexts, filled, scenePick] = [s, null, null, null, "", null];
      placeStands(s, (g) => standFade(onScreen(g)), radius);
      if (!space) s.label_order = flatLabels(s, levelCol(), data.label_order);
      placings++;
      r.swap(s);
    };
    if (!looked && scene?.stand) adopt(standScene(data, groups, stats, cut, stand.look));
    else if (!scene?.stand || !same(scene.cut)) {
      stand.building ??= { steps: standSteps(data, groups, stats, cut, stand.look), of: stand.lookOf };
      const until = performance.now() + SLICE_MS, b = stand.building;
      let step;
      do step = b.steps.next(); while (!step.done && performance.now() < until);
      if (step.done) {
        stand.building = null;
        if (b.of === stand.lookOf) adopt(step.value);
      }
    }
    if (scene?.stand) {
      if (scene.placeOf.some((c, i) => c !== placeOf[i])) {
        placeNodes(scene, data, stats.middle);
        scene.placeOf = placeOf;
        placings++;
        moves++;
        r.update(["x", "y", "z", "r"], scene);
      }
      const { faded, grown } = placeStands(scene, (g) => standFade(onScreen(g)), radius);
      if (faded || grown) placings++;
      if (grown) r.update(["r"], scene, scene.standRows);
      if (faded) r.update(["hidden", "border_opacity", "opacity"], scene, scene.fadeRows);
    }
    return stand.building !== null || !same(scene?.cut);
  }
  // The blocks open all the way, as `view=` names them: each one that holds none of the others,
  // by its name and those of the blocks that hold it, from the top, in the blocks' order; or null
  // for none
  function openNames() {
    if (!levels || !opened.size) return null;
    const full = [...opened.keys()].filter((b) => opened.get(b) >= 1).sort((a, b) => a - b);
    const inner = full.filter((b) => !full.some((d) => levels.parent[d] === b));
    if (!inner.length) return null;
    return inner.map((b) => {
      const path = [];
      for (let x = b; x !== null; x = levels.parent[x]) path.unshift(levels.names[x]);
      return path;
    });
  }
  // The blocks that `paths` names (as `openNames()` has them, or a name alone for a top block)
  // open, each held open as a click holds it, with those that hold it, and no others held open;
  // nothing where they are those open. A name not found among the blocks of the one before it
  // ends its path there
  let childrenOf = null;
  function openTo(paths) {
    if (!opens() || !Array.isArray(paths)) return;
    if (JSON.stringify(paths) === JSON.stringify(openNames() ?? [])) return;
    if (!childrenOf) {
      childrenOf = new Map();
      for (let b = 0; b < levels.blocks; b++) {
        const p = levels.parent[b] ?? -1;
        if (!childrenOf.has(p)) childrenOf.set(p, []);
        childrenOf.get(p).push(b);
      }
    }
    pinned.clear();
    for (const path of paths) {
      let p = -1;
      for (const name of typeof path === "string" ? [path] : Array.isArray(path) ? path : []) {
        const b = (childrenOf.get(p) ?? []).find((c) => levels.names[c] === String(name) && levels.drawn[c]);
        if (b === undefined) break;
        pinned.add(b);
        shut.delete(b);
        p = b;
      }
    }
    redraw();
  }
  const timed = (now) => {
    if (last !== null && r.density) budget.frame(now - last);
    last = now;
  };
  // Steps made `STILL_MS` at a time, by name, one of each name at a time, each then giving what it
  // makes to its `done`; all dropped as the camera moves. Each slice is a task of its own, posted
  // to a port, so that the pointer's events and the frames come in between them, and yet they
  // follow one another without waiting for a frame each
  const slicing = new Map(), slices = new MessageChannel();
  let sliceSent = false;
  slices.port1.onmessage = sliceOn;
  function sliceSoon() {
    if (sliceSent) return;
    sliceSent = true;
    slices.port2.postMessage(0);
  }
  function slice(name, steps, done) {
    slicing.set(name, { steps, done });
    sliceSoon();
  }
  function sliceOn() {
    sliceSent = false;
    const until = performance.now() + STILL_MS;
    for (const [name, job] of slicing) {
      let step;
      do step = job.steps.next(); while (!step.done && performance.now() < until);
      if (step.done) {
        slicing.delete(name);
        job.done(step.value);
      }
      if (performance.now() >= until) break;
    }
    if (slicing.size) sliceSoon();
  }
  // In 3D, past `PRIORITY_EVERY` nodes, once the camera has kept still for `SETTLE` ms, the order
  // and the labels' priority are made again (see `seen()`), a slice at a time, and drawn, and past
  // `ORDER_EVERY` the labels wait for it. `movedAt` is when a frame last drew the 3D camera
  // somewhere new
  let settled = false, settleTimer = 0, camAt = null, movedAt = -Infinity;
  const drawnCount = () => (scene ?? data).list?.length ?? (scene ?? data).header.nodes;
  const redraw = () => {
    if (r.lost) wake();
    else hold(held);
    if (space && drawnCount() > PRIORITY_EVERY && !settled) {
      clearTimeout(settleTimer);
      settleTimer = setTimeout(() => {
        slice("settle", seenSlices(), () => {
          settled = true;
          redraw();
        });
      }, SETTLE);
    }
    if (pending) return;
    pending = true;
    cancelAnimationFrame(refining);
    requestAnimationFrame(function frame(now) {
      // Not while the shaders compile, where that can be told, so that the page goes on meanwhile
      if (r.compiling) {
        requestAnimationFrame(frame);
        return;
      }
      pending = false;
      timed(now);
      const camNow = space && `${cam.cx} ${cam.cy} ${cam.z} ${cam.yaw} ${cam.pitch} ${cam.zoom}`;
      if (camNow !== camAt) {
        [camAt, movedAt] = [camNow, now];
        slicing.clear();
      }
      const exact = settled;
      settled = false;
      // The blocks first, as the camera sees what they open into, or the stand-ins
      const opening = openFor(now) || standFor();
      const d = scene ?? data;
      const s = space && (drawnCount() <= ORDER_EVERY || exact) ? seen(exact) : null;
      if (s && d.order !== s.order) {
        d.order = s.order;
        r.update(["order"], d);
      }
      if (blocksOpen !== opened.size > 0) {
        blocksOpen = !blocksOpen;
        syncRun();
      }
      r.draw(view(), budget.value);
      drawText(space ? s : undefined);
      if (foundChild) drawFound();
      if (pointer && (space || scene)) hoverSoon();
      else if (pointer) hover();
      report("view", true);
      syncCamera();
      const more = (now) => {
        timed(now);
        if (r.refine(budget.value)) refining = requestAnimationFrame(more);
        else last = null;
      };
      refining = requestAnimationFrame(more);
      if (opening) redraw();
    });
  };
  // The labels over the drawing, once their texts are read; in 3D, those of what the camera sees
  // (`s`, see `seen()`), or none while it waits for that
  function drawText(s) {
    const cw = canvas.clientWidth, ch = canvas.clientHeight, unit = fit(cw, ch), c = flat();
    const v = {
      w: canvas.width, h: canvas.height, cw, ch, cx: c.cx, cy: c.cy, px: unit * c.zoom,
      grow: unit * growth(c.zoom), colors: shown.colors, bg: shown.bg, ink: shown.ink, edgeRow,
      edgeFirst: styled.edgeFirst,
    };
    if (scene) {
      // With blocks open, the scene drawn, its children named as their chunks have them, as many
      // as don't overlap, and its edges that are the summary's as their rows of it. With stand-ins,
      // the nodes drawn and the clusters' stand-ins, as many as the labels' limit has
      if (sceneTexts?.of !== labelTexts) {
        const edgeAt = new Int32Array(header.edges).fill(-1);
        scene.edgeBase.forEach((j, q) => { if (j >= 0) edgeAt[j] = q; });
        const texts = scene.stand ? standTexts() : labelTexts && { ...labelTexts, nodes: labelTexts.nodes && [...labelTexts.nodes, ...scene.names] };
        sceneTexts = { of: labelTexts, texts, edgeAt };
      }
      const { texts, edgeAt } = sceneTexts;
      const limit = scene.stand ? undefined : words.state.limit ?? Infinity;
      Object.assign(v, { data: flatScene(), texts, limit, edgeRow: scene.edgeRow,
        edgeFirst: styled.edgeFirst?.map((j) => edgeAt[j]).filter((q) => q >= 0) });
    }
    // In 3D, as the camera sees them (the scene's, where it has blocks open)
    if (space) {
      if (s === undefined) s = seen(true);
      Object.assign(v, { none: !s, data: s });
      if (s) Object.assign(v, { covers: coverOf(s, v), labelColor: (k) => fadedColor(at(s.label_color, k), s.step[k]) });
    }
    words.draw(v);
  }
  // The drawing lets its context go when it goes out of view, or when another plot needs it (see
  // `hold()`), and a still image of its last frame stands in for it until the context is back and
  // drawn with. In view, it comes back when the plot is pointed at, focused or drawn again
  let still = null, near = true;
  redraw();
  function release() {
    letGo(held);
    if (r.lost || !root.isConnected) {
      r.lose();
      return;
    }
    // Drawn whole and copied, as the context goes at once, and then made an image, which holds less
    r.draw(view());
    const snap = document.createElement("canvas");
    [snap.width, snap.height] = [canvas.width, canvas.height];
    snap.getContext("2d").drawImage(canvas, 0, 0);
    r.lose();
    standIn(snap);
    snap.toBlob((blob) => {
      if (still !== snap || !blob) return;
      const img = new Image();
      img.alt = "";
      img.src = URL.createObjectURL(blob);
      img.decode().then(() => {
        if (still === snap) standIn(img);
        else URL.revokeObjectURL(img.src);
      }, () => URL.revokeObjectURL(img.src));
    });
  }
  // `el` in the drawing's place, or nothing there
  function standIn(el) {
    if (still?.src) URL.revokeObjectURL(still.src);
    still?.remove();
    still = el;
    if (!el) return;
    el.className = "ec-still";
    canvas.after(el);
  }
  function wake() {
    if (!near || !r.lost) return;
    hold(held);
    r.restore();
  }
  function back() {
    redraw();
    const was = still;
    requestAnimationFrame(() => { if (still === was) standIn(null); });
  }
  // The simulation waits while the plot is out of view
  inSight(root, (on) => {
    near = on;
    if (on) wake();
    else release();
    if (on) loop();
  });
  root.addEventListener("pointerenter", wake);
  root.addEventListener("focusin", wake);
  readPacked(root, "labels").then((texts) => {
    labelTexts = texts;
    words.setTexts(texts);
    // The labels are drawn apart from the drawing, so one without its context stays so
    if (r.lost) drawText();
    else redraw();
  });

  // From a point on the page to the scene's units (in 3D, the flat scene's)
  const toScene = (ex, ey) => {
    const b = canvas.getBoundingClientRect(), c = flat();
    const px = fit(b.width, b.height) * c.zoom;
    return [c.cx + (ex - b.left - b.width / 2) / px, c.cy + (ey - b.top - b.height / 2) / px];
  };
  // Zoom by `f` about a point on the page, or the center. In 3D the camera moves toward the point
  // of the target's plane (at its depth) under it, which stays there
  function zoomBy(f, ex, ey) {
    const b = canvas.getBoundingClientRect();
    if (ex === undefined) [ex, ey] = [b.left + b.width / 2, b.top + b.height / 2];
    if (space) {
      const e = eyeFor(cam), [sx, sy] = toScene(ex, ey), z0 = cam.zoom;
      cam.zoom = Math.min(zoomMax(), Math.max(ZOOM_MIN, z0 * f));
      const k = (1 - z0 / cam.zoom) / z0;
      const [dx, dy, dz] = unturned(e, (sx - e.eye[0]) * k, (sy - e.eye[1]) * k, 0);
      [cam.cx, cam.cy, cam.z] = [cam.cx + dx, cam.cy + dy, cam.z + dz];
      redraw();
      return;
    }
    const [wx, wy] = toScene(ex, ey);
    cam.zoom = Math.min(zoomMax(), Math.max(ZOOM_MIN, cam.zoom * f));
    const [nx, ny] = toScene(ex, ey);
    cam.cx += wx - nx;
    cam.cy += wy - ny;
    redraw();
  }
  // In 3D, across the view, as the target's plane moves
  function panBy(dx, dy) {
    const b = canvas.getBoundingClientRect();
    const px = fit(b.width, b.height) * cam.zoom;
    if (space) {
      const [qx, qy, qz] = unturned(eyeFor(cam), dx / px, dy / px, 0);
      [cam.cx, cam.cy, cam.z] = [cam.cx - qx, cam.cy - qy, cam.z - qz];
    } else {
      cam.cx -= dx / px;
      cam.cy -= dy / px;
    }
    redraw();
  }
  // In 3D, a drag turns the camera, a drag across the canvas's height by `TURN_SPAN`, and goes on
  // turning once let go, slowing (`glide()`)
  const TURN_SPAN = 180;
  function turnBy(dx, dy) {
    const k = TURN_SPAN / Math.max(canvas.clientHeight, 200);
    cam.yaw = wrapYaw(cam.yaw - dx * k);
    cam.pitch = Math.min(90, Math.max(-90, cam.pitch - dy * k));
    redraw();
  }
  function reset() {
    cancelAnimationFrame(flight);
    Object.assign(cam, homeView());
    redraw();
  }
  // The nodes' box, [x0, y0, x1, y1], around their discs or their centers
  function extent(discs) {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (let i = 0; i < header.nodes; i++) {
      const x = at(data.x, i), y = at(data.y, i), r = discs ? at(data.r, i) : 0;
      x0 = Math.min(x0, x - r);
      y0 = Math.min(y0, y - r);
      x1 = Math.max(x1, x + r);
      y1 = Math.max(y1, y + r);
    }
    return [x0, y0, x1, y1];
  }
  // The view that fits the graph: the payload's frame, or once the simulation has moved the
  // nodes, their box as the builder fits it, with a margin of 30 pixels and above the legend's
  // band, as `fit_viewbox()` has them
  function homeView() {
    if (!sim.moved || space) return home;
    const unit = vw / header.width, margin = 30 * unit;
    const band = Math.min(header.legend_h ?? 0, 0.4 * header.height) * unit;
    const [x0, y0, x1, y1] = extent(true);
    const zoom = Math.min(vw / (x1 - x0 + 2 * margin), (vh - band) / (y1 - y0 + 2 * margin));
    const z = Math.min(zoomMax(), Math.max(ZOOM_MIN, zoom || 1));
    return { cx: (x0 + x1) / 2, cy: (y0 + y1) / 2 + band / (2 * z), zoom: z };
  }

  // Hover: the node or the edge under the pointer, outlined, with its tooltip, the SVG's, from
  // the tables of them, read on the first hover. A touch shows them with a tap
  const NS = "http://www.w3.org/2000/svg";
  const mark = document.createElementNS(NS, "svg");
  mark.setAttribute("class", "ec-mark");
  mark.setAttribute("aria-hidden", "true");
  const outline = document.createElementNS(NS, "path");
  mark.append(outline);
  textCanvas.after(mark);
  const tip = document.createElement("div");
  tip.className = "ec-tip";
  tip.setAttribute("role", "tooltip");
  const look = options.tip ?? {};
  Object.assign(tip.style, { background: look.bg ?? "", color: look.fg ?? "", fontFamily: options.font ?? "" });
  root.append(tip);
  // Made again when the controls change the drawing, and as the simulation moves the nodes, at
  // most every `PICK_EVERY` ms while it runs. In 3D, made for what the camera sees when first
  // wanted after it moves (see `under()`)
  let pick = space ? null : picker(data, isCurved(data) ? 16 : 1);
  // With blocks open, one for the scene drawn, as it is placed, of what is in the canvas's box
  let scenePick = null;
  // The simulation of the Layout tab (see "The simulation" below): "off" until it's run, then
  // "running", "settled" or "paused"; its engine, while a step is awaited, its next frame, the
  // node dragged, whether the nodes have moved and where they were at first, and whether the
  // picker has them where they were
  const sim = { status: "off", engine: null, busy: false, frame: 0, drag: null, moved: false, start: null, stale: false, picked: 0, ticks: 0, alpha: 0 };
  const PICK_EVERY = 250;
  // Where the nodes are, for `view=` and the view's state, once the simulation has moved them or
  // where `plot()` placed them as its view had them (the state's "placed"): their positions by their
  // IDs, and the frame that zoom 1 fits, to a tenth of a pixel at the camera, as its center is
  // written (`viewDigits()`). The state has them as they were when the simulation last paused or
  // settled (`kept`), and not as they move, and `keptAs` as it last wrote them
  const placedGiven = options.state?.placed === true;
  const placedNow = () => sim.moved || placedGiven;
  let kept = null, keptAs = null, nodeIds = null;
  function keepNodes(tell = true) {
    const n = header.nodes, col = (c) => Float64Array.from({ length: n }, (_, i) => at(c, i));
    kept = placedNow() ? { x: col(data.x), y: col(data.y), z: space ? col(data.z) : null } : null;
    keptAs = null;
    if (tell) report("view");
  }
  // The digits that write a length of the scene to a tenth of a pixel where a unit is `px` pixels
  // (at most 10), and the pixels that a unit of the scene is at the camera, here or drawn as the plot
  const digitsAt = (px) => Math.max(0, Math.min(10, Math.ceil(Math.log10(10 * px))));
  const pxNow = () => cam.zoom * Math.max(fit(canvas.clientWidth, canvas.clientHeight), fit(header.width, header.height));
  const viewDigits = () => digitsAt(pxNow());
  // As the state has them, or with `source`, as Python source; in 3D, with z
  function nodePlaces({ x, y, z }, d, source = false) {
    nodeIds ??= Array.from({ length: header.nodes }, (_, i) => idOf(i));
    const round = (v) => Number(v.toFixed(d));
    const frame = header.viewbox.map(round);
    const place = (i) => (space ? [round(at(x, i)), round(at(y, i)), round(at(z, i))] : [round(at(x, i)), round(at(y, i))]);
    if (source) {
      const parts = nodeIds.map((id, i) => `${id}: [${place(i).join(", ")}]`);
      return { positions: `{${parts.join(", ")}}`, frame: `[${frame.join(", ")}]` };
    }
    const positions = {};
    nodeIds.forEach((id, i) => { positions[id] = place(i); });
    return { positions, frame };
  }
  function repick() {
    if (space) {
      pick = null;
      return;
    }
    let frame = header.viewbox;
    if (sim.moved) {
      const [x0, y0, x1, y1] = extent(false), least = 1e-3 * Math.max(vw, vh);
      frame = [x0, y0, Math.max(x1 - x0, least), Math.max(y1 - y0, least)];
    }
    pick = picker(data, isCurved(data) ? 16 : 1, frame);
    sim.stale = false;
    sim.picked = performance.now();
  }
  // The pointer, on the page, and what it's over; the tooltips once read (null if there are
  // none), and the element whose tooltip is shown
  let pointer = null, hovered = null, tips, reading = null, filled = "";
  let queued = false;
  // A player's: `tip(hovered, rows)`, the rows of the tooltip of what is hovered over, given the
  // payload's own (see `hover()`)
  const hooks = { tip: null };
  function hoverAt(ex, ey) {
    pointer = ex === undefined ? null : [ex, ey];
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      hover();
    });
  }
  // What is drawn under a point on the page. In 3D the picker has what the camera sees in the
  // canvas's box (and a margin), with the edges cut to it, and so with blocks open has what the
  // scene of them draws there (in 3D, as the camera sees it): a node or an edge of the scene, then
  function under(ex, ey) {
    const b = canvas.getBoundingClientRect();
    if (!(b.width > 0)) return null;
    const unit = fit(b.width, b.height), c = flat();
    if (scene && !space) {
      // While the simulation moves a scene of stand-ins, made again at most every `PICK_EVERY`
      const s = flatScene(), px = unit * c.zoom, box = `${b.width} ${b.height} ${c.cx} ${c.cy} ${c.zoom}`;
      const moving = scene.stand && sim.status === "running" && performance.now() - scenePick?.at < PICK_EVERY;
      if ((scenePick?.of !== s && !moving) || scenePick.placed !== placed || scenePick.box !== box) {
        const w = b.width / px, h = b.height / px, margin = (HIT + 2) / px;
        scenePick = picker(s, isCurved(scene) ? 16 : 1, [c.cx - w / 2 - margin, c.cy - h / 2 - margin, w + 2 * margin, h + 2 * margin], true);
        Object.assign(scenePick, { of: s, placed, box, at: performance.now() });
      }
      const [x, y] = toScene(ex, ey);
      return scenePick(x, y, { px, radius: unit * growth(c.zoom), unit, thin: b.width / Math.max(canvas.width, 1) });
    }
    if (space) {
      finished(picking(false));
    } else if (sim.stale && (sim.status !== "running" || performance.now() - sim.picked > PICK_EVERY)) {
      repick();
    }
    const [x, y] = toScene(ex, ey);
    return pick(x, y, { px: unit * c.zoom, radius: unit * growth(c.zoom), unit, thin: b.width / Math.max(canvas.width, 1) });
  }
  // In 3D, the steps that make the picker for what the camera sees, and with `whole`, its grids
  // too (see `picker()`), which are otherwise made when first wanted
  function* picking(whole) {
    const s = yield* seenSlices(), b = canvas.getBoundingClientRect(), box = `${b.width} ${b.height}`;
    if (!pick || pick.of !== s || pick.box !== box) {
      const unit = fit(b.width, b.height), c = flat(), w = b.width / unit, h = b.height / unit, margin = (HIT + 2) / unit;
      pick = picker(s, isCurved(scene ?? data) ? 16 : 1, [c.cx - w / 2 - margin, c.cy - h / 2 - margin, w + 2 * margin, h + 2 * margin], true);
      Object.assign(pick, { of: s, box });
    }
    if (whole) yield* pick.made();
  }
  // In 3D, hover waits for the camera to keep still for `SETTLE` ms, as the picker is made for
  // what it sees (and so a hover asked for meanwhile, as when a drag is let go and the camera
  // glides on, or the tooltips come in, waits too, as making it would hold up the frames), and
  // past `PRIORITY_EVERY` nodes, for the picker to be made, a slice at a time; `now` hovers at once
  let hoverWait = 0;
  function hoverSoon() {
    outline.removeAttribute("d");
    tip.classList.remove("ec-on");
    clearTimeout(hoverWait);
    hoverWait = setTimeout(hover, SETTLE);
  }
  function hover(now = false) {
    if (space && pointer && !now) {
      if (performance.now() - movedAt < SETTLE) {
        hoverSoon();
        return;
      }
      const steps = drawnCount() > PRIORITY_EVERY ? picking(true) : null;
      if (steps && !steps.next().done) {
        outline.removeAttribute("d");
        tip.classList.remove("ec-on");
        slice("hover", steps, () => hover(true));
        return;
      }
    }
    const b = canvas.getBoundingClientRect(), c = flat();
    const unit = fit(b.width, b.height), px = unit * c.zoom, grow = unit * growth(c.zoom);
    const thin = b.width / Math.max(canvas.width, 1);
    hovered = pointer && down.size === 0 ? under(...pointer) : null;
    // Over a block with none of its members shown, which a click doesn't open, the pointer says so
    const disc = hovered?.node !== undefined ? blockOf(hovered.node) : -1;
    canvas.classList.toggle("ec-empty", disc >= 0 && styled.empty?.[disc] === 1);
    // And over one whose chunk is on its way from the levels' host
    canvas.classList.toggle("ec-loading", disc >= 0 && !!levels?.loading(disc));
    if (!hovered) {
      outline.removeAttribute("d");
      tip.classList.remove("ec-on");
      return;
    }
    // In 3D, where the camera draws them, and with blocks open, the scene of them
    const d = space ? seen(true) : scene ?? data;
    // The outline: a ring around the node, or the edge drawn over itself
    const X = (sx) => (b.width / 2 + (sx - c.cx) * px).toFixed(1);
    const Y = (sy) => (b.height / 2 + (sy - c.cy) * px).toFixed(1);
    let key;
    if (hovered.node !== undefined) {
      const i = hovered.node;
      const ring = Math.max(at(d.r, i) * grow, thin / 2) + 2.5;
      const cx = b.width / 2 + (at(d.x, i) - c.cx) * px;
      outline.setAttribute("d", `M${(cx - ring).toFixed(1)} ${Y(at(d.y, i))}a${ring} ${ring} 0 1 0 ${2 * ring} 0a${ring} ${ring} 0 1 0 ${-2 * ring} 0`);
      outline.setAttribute("stroke-width", "1.5");
      key = `n${i}`;
    } else {
      const j = hovered.edge, s = at(d.src, j), t = at(d.tgt, j);
      const sx = at(d.x, s), sy = at(d.y, s), tx = at(d.x, t), ty = at(d.y, t);
      if (s === t) {
        const p = loopPoints(+X(sx), +Y(sy), at(d.r, s) * grow, at(d.loop_size, j)).map((c) => c.toFixed(1));
        outline.setAttribute("d", `M${p[0]} ${p[1]}C${p.slice(2, 8).join(" ")}C${p.slice(8).join(" ")}`);
      } else {
        const bow = at(d.bow, j);
        const cx = (sx + tx) / 2 - (ty - sy) * bow, cy = (sy + ty) / 2 + (tx - sx) * bow;
        outline.setAttribute("d", `M${X(sx)} ${Y(sy)}Q${X(cx)} ${Y(cy)} ${X(tx)} ${Y(ty)}`);
      }
      outline.setAttribute("stroke-width", String(Math.max(at(d.width, j) * unit, 1) + 1));
      key = `e${j}`;
    }
    if (tips === undefined) {
      reading ??= readPacked(root, "tips").then((t) => {
        tips = t;
        hover();
      });
      return;
    }
    if (!tips && !hooks.tip && !scene) return;
    // Its rows, as text, since the values are the graph's own, and then what a player adds (see
    // `hooks`): a row [key, null] is the key alone, and [null, text] the text alone, as a note
    if (key !== filled) {
      let rows;
      if (scene) {
        rows = sceneTip(hovered);
        if (rows === null) return;
      } else {
        rows = !tips ? [] : hovered.node !== undefined
          ? tipRow(tips.nodes, hovered.node)
          : tipRow(tips.edges, edgeRow ? edgeRow[hovered.edge] : hovered.edge);
      }
      // And a block's members shown, where some are hidden
      const shownIn = styled.shownIn;
      if (disc >= 0 && shownIn && shownIn[disc] < levels.sizes[disc]) rows = [...rows, ["shown", `${shownIn[disc]} of ${levels.sizes[disc]}`]];
      filled = key;
      if (hooks.tip) rows = hooks.tip(hovered, rows);
      tip.replaceChildren(...rows.map(([k, v]) => {
        const line = el("div", k === null ? "ec-tip-note" : undefined);
        if (k !== null) line.append(el("b", undefined, k));
        if (v !== null) line.append(k === null ? v : `: ${v}`);
        return line;
      }));
    }
    if (!tip.childElementCount) {
      tip.classList.remove("ec-on");
      return;
    }
    // Next to the pointer but inside the drawing, flipped to its left near the right edge
    tip.classList.add("ec-on");
    const box = root.getBoundingClientRect();
    const [w, h] = [tip.offsetWidth, tip.offsetHeight];
    let x = pointer[0] - box.left + 12;
    if (x + w > b.width) x = pointer[0] - box.left - 12 - w;
    tip.style.left = `${Math.max(0, Math.min(x, b.width - w))}px`;
    tip.style.top = `${Math.max(0, Math.min(pointer[1] - box.top - 10, box.height - h))}px`;
  }

  // The rows of the tooltip of what is hovered over in the scene of the blocks open: the
  // summary's own for its nodes and edges, a child's from its block's table, read the first time
  // one is hovered over (null until then), and for an edge between the levels, its ends and the
  // graph's edges it is. In the scene of the stand-ins, what a stand-in says of its group (see
  // `standTip()`)
  function sceneTip(hit) {
    const n = header.nodes;
    const own = (k) => (k < n ? null : [scene.block[scene.up[k]], k - scene.first.get(scene.block[scene.up[k]])]);
    if (hit.node !== undefined && scene.stand) {
      const k = hit.node;
      return k < n ? (tips ? tipRow(tips.nodes, k) : []) : standTip(scene.count, groupRoot, header.cluster, k - n).rows;
    }
    if (hit.node !== undefined) {
      const k = hit.node, place = own(k);
      if (!place) return tips ? tipRow(tips.nodes, k) : [];
      const [b, j] = place, table = blockTips.get(b);
      if (table === undefined) {
        levels.tips(b).then((t) => {
          blockTips.set(b, t);
          if (hovered?.node === k) hover();
        });
        return null;
      }
      return table ? tipRow(table, j) : [];
    }
    const q = hit.edge, j = scene.edgeBase[q];
    if (j >= 0) return tips ? tipRow(tips.edges, scene.edgeRow[q]) : [];
    const name = (k) => (k < n ? labelTexts?.nodes?.[k] ?? idOf(k) : scene.stand ? standTip(scene.count, groupRoot, header.cluster, k - n).name : scene.names[k - n]);
    return [["edge", `${name(scene.src[q])} ${header.directed ? "\u2192" : "\u2014"} ${name(scene.tgt[q])}`], ["links", String(scene.links[q])]];
  }
  const blockTips = new Map();

  // A node's ID, as Python writes it
  const idOf = (i) => String((BigInt(at(data.node_id_hi, i)) << 32n) | BigInt(at(data.node_id, i)));
  function relook() {
    const n = header.nodes, m = header.edges;
    // Those that a player's frame hides as well (see `setLook()`)
    let hidden = orig.hidden, edgeHidden = null;
    const active = filters.filter(narrowed);
    // The members, which the blocks open into, hidden by their filters and their swatches, the
    // members shown in each block (`shownIn`, at any level below it), and the blocks with none
    // (`empty`, 1 for each), which don't open and are drawn muted, without their edges
    let memberHidden = null, shownIn = null, empty = null;
    const memberTests = active.filter((q) => q.col.of === "members").map(within);
    if (members?.ready && (memberTests.length || (off.size && members.key !== 0))) {
      memberHidden = new Uint8Array(members.header.members);
      shownIn = new Uint32Array(levels.blocks);
      for (let v = 0; v < memberHidden.length; v++) {
        if ((off.size && off.has(at(members.key, v))) || !memberTests.every((t) => t(v))) memberHidden[v] = 1;
        else shownIn[at(members.home, v)]++;
      }
      // A block's parent is numbered before it
      for (let b = levels.blocks - 1; b >= 0; b--) if (levels.parent[b] !== null) shownIn[levels.parent[b]] += shownIn[b];
      empty = Uint8Array.from(shownIn, (c, b) => (c === 0 && levels.sizes[b] > 0 ? 1 : 0));
    }
    const emptyAt = (i) => empty !== null && levels.top[i] !== null && empty[levels.top[i]] === 1;
    if (off.size || active.length) {
      const nodeTests = active.filter((q) => q.col.of === "nodes").map(within);
      const edgeTests = active.filter((q) => q.col.of === "edges").map(within);
      hidden = new Float32Array(n);
      for (let i = 0; i < n; i++) {
        if (at(orig.hidden, i) > 0 || (off.size && off.has(at(data.node_key, i))) || !nodeTests.every((t) => t(i))) hidden[i] = 1;
      }
      edgeHidden = new Uint8Array(m);
      for (let j = 0; j < m; j++) {
        const a = at(data.src, j), z = at(data.tgt, j);
        if ((off.size && off.has(at(data.edge_key, j))) || hidden[a] || hidden[z] || emptyAt(a) || emptyAt(z) || !edgeTests.every((t) => t(j))) edgeHidden[j] = 1;
      }
    }
    styled = { ...orig, hidden, edgeLevel: null, edgeHidden, edgeFirst: null, memberHidden, shownIn, empty };
    // The tooltip shown again, as it may count the members shown
    filled = "";
    if (pointer) hoverAt(...pointer);
    if (chosen.nodes.size || chosen.edges.size) {
      const level = new Uint8Array(n), edgeLevel = new Uint8Array(m);
      for (const i of chosen.nodes) level[i] = 2;
      for (const j of chosen.edges) {
        edgeLevel[j] = 2;
        level[at(data.src, j)] = level[at(data.tgt, j)] = 2;
      }
      // By the builder's rules (see `SceneBuilder.scene()`), from the columns without highlighting
      const fill = data.base_fill ?? orig.fill, border = data.base_border ?? orig.border;
      const color = data.base_color ?? orig.color, priority = data.base_label_order ?? orig.label_order;
      // Items of level `first`, then the others, each in their order
      const apart = (count, item, first) => {
        const out = new Uint32Array(count);
        let p = 0;
        for (const want of [first, 2 - first]) {
          for (let q = 0; q < count; q++) {
            const k = item(q);
            if (level[k] === want) out[p++] = k;
          }
        }
        return out;
      };
      Object.assign(styled, {
        fill: Uint32Array.from(level, (l, i) => (l ? (sel.node_colors ? at(fill, i) : sel.accent) : sel.muted)),
        border: Uint32Array.from(level, (l, i) => (l ? (sel.node_colors ? at(border, i) : sel.accent_border) : sel.muted_border)),
        border_width: 1.5,
        border_opacity: 0.3,
        // Highlighted nodes are drawn over the muted ones, and labelled first
        order: apart(n, (q) => q, 0),
        label_color: orig.label_color === null ? null : Uint32Array.from(level, (l) => (l ? sel.label : sel.muted_label)),
        label_order: priority === null ? null : apart(n, (q) => at(priority, q), 2),
        // A highlighted edge keeps a color that edge_color_by= gives it, or else takes the accent
        color: Uint32Array.from(edgeLevel, (l, j) => {
          const c = at(color, j);
          return l ? (!sel.edge_colors || c === sel.edge ? sel.accent : c) : sel.edge;
        }),
        level,
        edgeLevel,
        edgeFirst: [...chosen.edges],
      });
    }
    if (empty && sel) {
      const fill = Uint32Array.from({ length: n }, (_, i) => (emptyAt(i) ? sel.muted : at(styled.fill, i)));
      const border = Uint32Array.from({ length: n }, (_, i) => (emptyAt(i) ? sel.muted_border : at(styled.border, i)));
      Object.assign(styled, { fill, border });
    }
    restyle();
    syncFilters();
    report("filters", true);
  }
  function choose(nodes, edges) {
    chosen.nodes = new Set(nodes);
    chosen.edges = new Set(edges);
    relook();
    report("selection");
  }
  // What is chosen, by ID: the nodes' IDs, and the edges' ends, an undirected edge's in the order
  // of their IDs, each pair once, all in order
  const byId = (a, b) => a.length - b.length || (a < b ? -1 : a > b ? 1 : 0);
  function chosenIds() {
    const ids = [...chosen.nodes].map(idOf).sort(byId);
    const ends = new Map();
    for (const j of chosen.edges) {
      let [a, b] = [idOf(at(data.src, j)), idOf(at(data.tgt, j))];
      if (!header.directed && byId(a, b) > 0) [a, b] = [b, a];
      ends.set(`${a} ${b}`, [a, b]);
    }
    return { ids, pairs: [...ends.values()].sort((p, q) => byId(p[0], q[0]) || byId(p[1], q[1])) };
  }
  // The block that node k of what is drawn is the disc of, or -1
  const blockOf = (k) => (scene ? scene.block?.[k] ?? -1 : opens() ? levels.top[k] ?? -1 : -1);
  // A click on a summary's block opens it, whatever its size, until a click on its outline closes
  // it (and those in it opened by a click); true if the click was taken, as one on the children
  // of a block open is, which aren't among the nodes to select, and one on a block with none of
  // its members shown, which doesn't open
  function openAt(ex, ey) {
    if (!opens()) return false;
    // In 3D, where the camera sees them, the nearest first
    const d = space ? seen(true) : scene ?? data, b = canvas.getBoundingClientRect(), c = flat();
    const [x, y] = toScene(ex, ey), unit = fit(b.width, b.height), px = unit * c.zoom, grow = unit * growth(c.zoom);
    // How far from node k's middle, and its radius, in pixels
    const near = (k) => [Math.hypot(x - at(d.x, k), y - at(d.y, k)) * px, at(d.r, k) * grow];
    // An open block's outline, over its children at its edge, the deepest first
    if (scene) {
      for (const block of [...opened.keys()].sort((a, b) => b - a)) {
        const u = scene.disc.get(block), [dist, rk] = near(u);
        if (shut.has(block) || at(d.hidden, u) >= 1 || dist > rk + HIT || dist < rk - HIT - 2) continue;
        for (const o of pinned) if (blockTree.holds(block, o)) pinned.delete(o);
        shut.add(block);
        redraw();
        return true;
      }
    }
    for (let q = d.header.nodes - 1; q >= 0; q--) {
      const k = space ? d.order[q] : q, [dist, rk] = near(k);
      if (at(d.hidden, k) >= 1 || dist > rk + HIT) continue;
      const block = blockOf(k);
      if (block < 0 || !levels.has(block)) return k >= header.nodes;
      // One with none of its members shown, nothing
      if (styled.empty?.[block]) return true;
      // Inside an open one, nothing
      if (opened.has(block) && !shut.has(block)) return true;
      shut.delete(block);
      pinned.add(block);
      redraw();
      return true;
    }
    return false;
  }
  // What `under()` found, as the summary's node or edge, which the selection is of: with blocks
  // open, a node of the scene that is the summary's, or an edge that is, or else null
  function summaryOf(hit) {
    if (!hit || !scene) return hit;
    if (hit.node !== undefined) return hit.node < header.nodes ? hit : null;
    const j = scene.edgeBase[hit.edge];
    return j >= 0 ? { edge: j } : null;
  }
  // A click chooses what is under it, or with `add` (Shift, Command or Ctrl) adds it to the
  // selection or takes it out; on nothing, it clears the selection. With `add`, a stand-in adds
  // its group's nodes shown, or takes them out where all of them are in
  function clickAt(ex, ey, add) {
    if (!sel) return;
    const there = under(ex, ey), n = header.nodes;
    if (add && scene?.stand && there?.node >= n) {
      const taken = new Uint8Array(scene.header.nodes - n);
      taken[there.node - n] = 1;
      const them = standNodes(taken), nodes = new Set(chosen.nodes), all = them.every((i) => nodes.has(i));
      for (const i of them) {
        if (all) nodes.delete(i);
        else nodes.add(i);
      }
      choose(nodes, chosen.edges);
      return;
    }
    const hit = summaryOf(there);
    if (!hit) {
      if (!add && (chosen.nodes.size || chosen.edges.size)) choose([], []);
      return;
    }
    if (hit.node !== undefined) {
      const nodes = new Set(add ? chosen.nodes : []);
      if (add && nodes.has(hit.node)) nodes.delete(hit.node);
      else nodes.add(hit.node);
      choose(nodes, add ? chosen.edges : []);
      return;
    }
    const s = at(data.src, hit.edge), t = at(data.tgt, hit.edge);
    const edges = new Set(add ? chosen.edges : []), had = add && edges.has(hit.edge);
    for (let j = 0; j < header.edges; j++) {
      if (at(data.src, j) !== s || at(data.tgt, j) !== t) continue;
      if (had) edges.delete(j);
      else edges.add(j);
    }
    choose(add ? chosen.nodes : [], edges);
  }

  // The lasso: a loop drawn with Shift held, or in lasso mode, whose nodes (those shown) join the
  // selection. Its points are in pixels of the canvas's box
  let lasso = null, lassoOn = false;
  const lassoPath = document.createElementNS(NS, "path");
  lassoPath.setAttribute("class", "ec-lasso");
  mark.append(lassoPath);
  function lassoTo(ex, ey) {
    const b = canvas.getBoundingClientRect(), p = [ex - b.left, ey - b.top], last = lasso[lasso.length - 1];
    if (Math.hypot(p[0] - last[0], p[1] - last[1]) < 3) return;
    lasso.push(p);
    lassoPath.setAttribute("d", `M${lasso.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L")}Z`);
  }
  // Ends the lasso; true if it was a loop
  function lassoEnd(take) {
    const b = canvas.getBoundingClientRect();
    const loop = lasso.map(([x, y]) => toScene(x + b.left, y + b.top));
    lasso = null;
    lassoPath.removeAttribute("d");
    if (!take || loop.length < 3) return false;
    let [x0, y0, x1, y1] = [Infinity, Infinity, -Infinity, -Infinity];
    for (const [x, y] of loop) [x0, y0, x1, y1] = [Math.min(x0, x), Math.min(y0, y), Math.max(x1, x), Math.max(y1, y)];
    const nodes = new Set(chosen.nodes), d = space ? seen(true) : scene?.stand ? flatScene() : data;
    const inside = (k) => {
      const x = at(d.x, k), y = at(d.y, k);
      if (x < x0 || x > x1 || y < y0 || y > y1 || at(d.hidden, k) > 0) return false;
      let odd = false;
      for (let a = 0, z = loop.length - 1; a < loop.length; z = a++) {
        const [xa, ya] = loop[a], [xz, yz] = loop[z];
        if (ya > y !== yz > y && x < ((xz - xa) * (y - ya)) / (yz - ya) + xa) odd = !odd;
      }
      return odd;
    };
    for (let i = 0; i < header.nodes; i++) if (inside(i)) nodes.add(i);
    // With stand-ins, the nodes shown of those in the loop, drawn whole
    if (scene?.stand) {
      const n = header.nodes, taken = new Uint8Array(scene.header.nodes - n);
      for (const k of scene.list) if (k >= n && inside(k)) taken[k - n] = 1;
      for (const i of standNodes(taken)) nodes.add(i);
    }
    choose(nodes, chosen.edges);
    return true;
  }
  // The nodes shown in the groups `taken` (1 for each group of the stand-in scene's), or in groups
  // inside them
  function standNodes(taken) {
    const { of, parent } = groupTree(data), out = [];
    for (let i = 0; i < header.nodes; i++) {
      if (at(data.hidden, i) >= 1) continue;
      for (let g = of[i] - 1; g >= 0; g = parent[g] - 1) {
        if (taken[g]) {
          out.push(i);
          break;
        }
      }
    }
    return out;
  }
  function setLasso(on) {
    lassoOn = on;
    lassoButton.setAttribute("aria-pressed", String(on));
    // A touch draws the loop rather than scrolling the page (as in 3D it turns the camera)
    canvas.style.cursor = on ? "crosshair" : "";
    canvas.style.touchAction = on || space ? "none" : "";
  }

  // Flies to node i, close enough to draw it at least 8 pixels across; in 3D, turning about it.
  // Or with `spot`, to a child of a block open (see `childSpot()`), and close enough that its
  // block stays open. `flight` is the frame of that, or of the camera's turning on (see `glide()`)
  let flight = 0;
  function flyTo(i, spot = null) {
    const unit = fit(canvas.clientWidth, canvas.clientHeight), size = (spot ? spot.r : at(data.r, i)) * unit;
    const least = spot ? OPEN_PX / (spot.disc * unit) : 0;
    const zoom = size > 0 ? Math.min(zoomMax(), Math.max(cam.zoom, least, opens() ? 8 / size : (8 / size) ** 2)) : cam.zoom;
    const to = spot ? { cx: spot.x, cy: spot.y, zoom } : { cx: at(data.x, i), cy: at(data.y, i), zoom };
    if (space) to.z = spot ? spot.z : at(data.z, i);
    fly(to);
  }
  // Flies to the stand-in of group g, close enough that it fills a sixth of the view's shorter
  // side across in radius, which draws its nodes (and at least where its group opens all the
  // way, see `standCut()`), in 3D turning about its middle
  const STAND_FLY = 1 / 6;
  function flyToGroup(g) {
    const cw = canvas.clientWidth, ch = canvas.clientHeight, m = stand.stats.middle;
    const want = Math.max(STAND_FLY * Math.min(cw, ch), 2 * STAND_BAND * STAND_PX);
    const zoom = Math.min(zoomMax(), Math.max(cam.zoom, standZoom(stand.stats.spread[g], stand.size[g], want, fit(cw, ch), standAcross())));
    const to = { cx: m[3 * g], cy: m[3 * g + 1], zoom };
    if (space) to.z = m[3 * g + 2];
    fly(to);
  }
  // A click on a stand-in flies to it (see `flyToGroup()`); true if the click was taken
  function standAt(ex, ey) {
    if (!scene?.stand) return false;
    const hit = under(ex, ey);
    if (hit?.node === undefined || hit.node < header.nodes) return false;
    flyToGroup(hit.node - header.nodes);
    return true;
  }
  // The camera moved to `to` over 450 ms, eased, and at once where motion is reduced
  function fly(to) {
    cancelAnimationFrame(flight);
    const from = { ...cam };
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
      Object.assign(cam, to);
      redraw();
      return;
    }
    const t0 = performance.now();
    const step = (now) => {
      const u = Math.min(1, (now - t0) / 450), e = u < 0.5 ? 4 * u ** 3 : 1 - (2 - 2 * u) ** 3 / 2;
      cam.cx = from.cx + (to.cx - from.cx) * e;
      cam.cy = from.cy + (to.cy - from.cy) * e;
      if (space) cam.z = from.z + (to.z - from.z) * e;
      cam.zoom = from.zoom * (to.zoom / from.zoom) ** e;
      redraw();
      if (u < 1) flight = requestAnimationFrame(step);
    };
    flight = requestAnimationFrame(step);
  }
  // Where child j of block b is (in 3D, with its z), with every block that holds it open all the
  // way, and the radius of b's disc then; or null where b isn't open
  function childSpot({ block, j }) {
    if (!scene?.first.has(block)) return null;
    const rest = (k) => {
      if (k < header.nodes) return [at(data.x, k), at(data.y, k), at(data.z ?? 0, k), at(data.r, k)];
      const [x, y, z, r] = rest(scene.up[k]), q = 4 * k;
      return [x + r * scene.rel[q], y + r * scene.rel[q + 1], z + r * scene.rel[q + 2], r * scene.rel[q + 3]];
    };
    const [x, y, z, r] = rest(scene.first.get(block) + j);
    return { x, y, z, r, disc: rest(scene.disc.get(block))[3] };
  }
  // The child that the search found, marked with a ring while its block is open (`foundChild`, as
  // `childSpot()` takes it), until the pointer is next pressed
  let foundChild = null;
  const foundPath = document.createElementNS(NS, "path");
  foundPath.setAttribute("class", "ec-found");
  mark.append(foundPath);
  function drawFound() {
    const k = foundChild && scene?.first.has(foundChild.block) ? scene.first.get(foundChild.block) + foundChild.j : -1;
    // In 3D, where the camera sees it
    const d = k >= 0 && space ? seen(true) : scene;
    if (k < 0 || !(d.r[k] > 0) || at(d.hidden, k) >= 1) {
      foundPath.removeAttribute("d");
      return;
    }
    const b = canvas.getBoundingClientRect(), unit = fit(b.width, b.height), c = flat(), px = unit * c.zoom;
    const ring = d.r[k] * unit * growth(c.zoom) + 4;
    const cx = b.width / 2 + (d.x[k] - c.cx) * px, cy = b.height / 2 + (d.y[k] - c.cy) * px;
    foundPath.setAttribute("d", `M${(cx - ring).toFixed(1)} ${cy.toFixed(1)}a${ring} ${ring} 0 1 0 ${2 * ring} 0a${ring} ${ring} 0 1 0 ${-2 * ring} 0`);
  }
  // The camera turning on from a drag let go at `speed` (pixels a ms, across and down), slowing
  // by e every `GLIDE` ms, and not where motion is reduced
  const GLIDE = 325;
  function glide(speed) {
    cancelAnimationFrame(flight);
    if (Math.hypot(...speed) < 0.05 || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let t = performance.now();
    const step = (now) => {
      const dt = Math.min(now - t, 50);
      t = now;
      turnBy(speed[0] * dt, speed[1] * dt);
      speed = speed.map((v) => v * Math.exp(-dt / GLIDE));
      if (Math.hypot(...speed) >= 0.01) flight = requestAnimationFrame(step);
    };
    flight = requestAnimationFrame(step);
  }

  // Pointers: one drags, two pinch. A touch scrolls the page unless two fingers are down. The
  // wheel zooms once the plot has been clicked (`active`), until the pointer leaves it. A press
  // that doesn't move is a click, or a tap. In 3D a drag turns the camera, and pans with the right
  // button or with Ctrl or Command (`press.pan`), and one finger turns it; `spin` is how fast a
  // drag turning it last moved, and when
  const down = new Map();
  let pinch = null, active = false;
  let tap = null, press = null, spin = null;
  canvas.addEventListener("contextmenu", (e) => { if (space) e.preventDefault(); });
  canvas.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "mouse" && e.button !== 0 && !(space && e.button === 2)) return;
    cancelAnimationFrame(flight);
    foundChild = null;
    drawFound();
    down.set(e.pointerId, [e.clientX, e.clientY]);
    tap = down.size === 1 ? [e.clientX, e.clientY] : null;
    press = down.size === 1 ? { x: e.clientX, y: e.clientY, add: e.shiftKey || e.metaKey || e.ctrlKey, moved: false, right: e.button === 2, pan: e.button === 2 || e.metaKey || e.ctrlKey } : null;
    spin = null;
    if (lasso) lassoEnd(false);
    if (sel && down.size === 1 && (e.shiftKey || lassoOn)) {
      const b = canvas.getBoundingClientRect();
      lasso = [[e.clientX - b.left, e.clientY - b.top]];
    }
    // While the simulation is on, a mouse or a pen drags the node that it presses
    if (down.size === 1 && !lasso && !e.shiftKey && e.pointerType !== "touch" && simOn() && !opened.size) {
      if (sim.stale) repick();
      const hit = summaryOf(under(e.clientX, e.clientY));
      if (hit?.node !== undefined) grab(hit.node, e);
    }
    hoverAt();
    if (e.pointerType !== "touch" || down.size === 2 || lasso || space) canvas.setPointerCapture(e.pointerId);
    if (e.pointerType !== "touch" && !lasso) canvas.classList.replace("ec-grab", "ec-grabbing");
    active = true;
    pinch = null;
  });
  const up = (e) => {
    if (!down.delete(e.pointerId)) return;
    pinch = null;
    canvas.classList.replace("ec-grabbing", "ec-grab");
    if (sim.drag?.id === e.pointerId) letDrop();
    const click = e.type === "pointerup" && press && !press.moved && !press.right;
    if (spin && e.type === "pointerup" && down.size === 0 && performance.now() - spin.t < 80) glide(spin.speed);
    spin = null;
    if (lasso) {
      if (!lassoEnd(e.type === "pointerup") && click) clickAt(e.clientX, e.clientY, press.add);
    } else if (click && (press.add || !(openAt(e.clientX, e.clientY) || standAt(e.clientX, e.clientY)))) {
      clickAt(e.clientX, e.clientY, press.add);
    }
    press = null;
    // A mouse hovers again where it was let go; a touch that didn't move is a tap
    if (e.type === "pointerup" && (e.pointerType !== "touch" || (tap && Math.hypot(e.clientX - tap[0], e.clientY - tap[1]) < 10))) {
      hoverAt(e.clientX, e.clientY);
    }
  };
  canvas.addEventListener("pointerup", up);
  canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("pointerleave", (e) => { if (e.pointerType !== "touch") hoverAt(); });
  canvas.addEventListener("pointermove", (e) => {
    const last = down.get(e.pointerId);
    if (!last) {
      if (e.pointerType !== "touch") hoverAt(e.clientX, e.clientY);
      return;
    }
    if (tap && Math.hypot(e.clientX - tap[0], e.clientY - tap[1]) >= 10) tap = null;
    if (press && Math.hypot(e.clientX - press.x, e.clientY - press.y) >= (e.pointerType === "touch" ? 10 : 5)) press.moved = true;
    if (lasso) {
      lassoTo(e.clientX, e.clientY);
      return;
    }
    if (sim.drag?.id === e.pointerId) {
      down.set(e.pointerId, [e.clientX, e.clientY]);
      dragTo(e.clientX, e.clientY);
      return;
    }
    if (down.size === 1 && space && !press?.pan) {
      const dx = e.clientX - last[0], dy = e.clientY - last[1], now = performance.now();
      if (spin) {
        // Smoothed over the last few moves
        const dt = Math.max(now - spin.t, 1), k = Math.min(dt / 50, 1);
        spin.speed = spin.speed.map((v, a) => v + ((a ? dy : dx) / dt - v) * k);
        spin.t = now;
      } else {
        spin = { speed: [0, 0], t: now };
      }
      turnBy(dx, dy);
    } else if (down.size === 1 && (e.pointerType !== "touch" || space)) {
      panBy(e.clientX - last[0], e.clientY - last[1]);
    } else if (down.size === 2) {
      spin = null;
      down.set(e.pointerId, [e.clientX, e.clientY]);
      const [[x1, y1], [x2, y2]] = [...down.values()];
      const now = { d: Math.hypot(x2 - x1, y2 - y1), x: (x1 + x2) / 2, y: (y1 + y2) / 2 };
      if (pinch) {
        panBy(now.x - pinch.x, now.y - pinch.y);
        if (pinch.d > 0) zoomBy(now.d / pinch.d, now.x, now.y);
      }
      pinch = now;
      return;
    }
    down.set(e.pointerId, [e.clientX, e.clientY]);
  });
  canvas.addEventListener("dblclick", (e) => zoomBy(e.shiftKey ? 0.5 : 2, e.clientX, e.clientY));

  // The wheel zooms once the plot has been clicked, or with Ctrl or Command (as a trackpad's pinch
  // sends it), and otherwise scrolls the page, with a hint
  let hintTimer = 0;
  const hint = document.createElement("div");
  hint.className = "ec-hint";
  hint.setAttribute("role", "status");
  root.append(hint);
  // A message over the drawing, for a moment: the wheel's hint, or what "Capture view" did
  function flash(message) {
    hint.textContent = message;
    hint.classList.add("ec-on");
    clearTimeout(hintTimer);
    hintTimer = setTimeout(() => hint.classList.remove("ec-on"), 1500);
  }
  const wheelHint = `Click the plot to zoom with the wheel, or hold ${/Mac|iPhone|iPad/.test(navigator.platform) ? "\u2318" : "Ctrl"}`;
  root.addEventListener("pointerleave", () => { active = false; });
  canvas.addEventListener("wheel", (e) => {
    if (!active && !isFull() && !e.ctrlKey && !e.metaKey) {
      flash(wheelHint);
      return;
    }
    e.preventDefault();
    cancelAnimationFrame(flight);
    const step = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1;
    zoomBy(Math.exp(-e.deltaY * step * (e.ctrlKey ? 0.01 : 0.002)), e.clientX, e.clientY);
  }, { passive: false });

  canvas.addEventListener("keydown", (e) => {
    // Esc leaves lasso mode, or clears the selection, unless it's closing the panel
    if (e.key === "Escape" && sel && !isOpen() && (lassoOn || chosen.nodes.size || chosen.edges.size)) {
      e.preventDefault();
      e.stopPropagation();
      if (lassoOn) setLasso(false);
      else choose([], []);
      return;
    }
    const keys = {
      "+": () => zoomBy(1.5), "=": () => zoomBy(1.5), "-": () => zoomBy(1 / 1.5), "0": reset,
      ArrowLeft: () => panBy(40, 0), ArrowRight: () => panBy(-40, 0),
      ArrowUp: () => panBy(0, 40), ArrowDown: () => panBy(0, -40),
      f: toggleFull, F: toggleFull, ...(options.player ? {} : { c: () => capture(), C: () => capture() }),
    };
    if (keys[e.key] && !e.ctrlKey && !e.metaKey && !e.altKey) {
      e.preventDefault();
      keys[e.key]();
    }
  });

  function button(path, title, act) {
    const b = document.createElement("button");
    b.type = "button";
    b.innerHTML = icon(path);
    b.title = title;
    b.setAttribute("aria-label", title);
    b.addEventListener("click", act);
    return b;
  }
  const controls = document.createElement("div");
  controls.className = "ec-controls";
  const fullButton = button(ICONS.full, "Full screen (F)", () => toggleFull());
  const lassoButton = button(ICONS.lasso, "Lasso (or Shift and drag)", () => setLasso(!lassoOn));
  lassoButton.setAttribute("aria-pressed", "false");
  const panelButton = button(ICONS.settings, "Settings", () => setOpen(!isOpen()));
  const cameraButton = button(ICONS.camera, "Capture view, as code (C)", () => capture());
  controls.append(
    button(ICONS.in, "Zoom in", () => zoomBy(1.5)),
    button(ICONS.out, "Zoom out", () => zoomBy(1 / 1.5)),
    button(ICONS.fit, "Fit the graph (0)", reset),
    cameraButton,
    ...(sel ? [lassoButton] : []),
    fullButton,
    panelButton,
  );
  // A player's plot has neither the controls nor "Capture view", as its frames draw it
  if (options.player) panelButton.hidden = true;
  (sel ? lassoButton : fullButton).classList.add("ec-apart");
  root.append(controls);
  const search = sel ? searchPill() : null;
  // "/" goes to the search
  root.addEventListener("keydown", (e) => {
    if (e.key !== "/" || !search || e.ctrlKey || e.metaKey || e.altKey || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName)) return;
    e.preventDefault();
    search.input.focus();
  });

  // The search: a pill by the buttons that widens on focus, for a node by its ID or its label,
  // giving those that are what is typed, then those that start with it, then those that hold it,
  // up to 8 (leaving out those the legend hides). Choosing one flies to it and selects it. With
  // blocks open, it finds their children too, by their names, after the scene's nodes; choosing
  // one flies to it and rings it (see `childSpot()`), the selection staying on the scene's nodes
  function searchPill() {
    const uid = root.id || `ec-viewer-${Math.random().toString(36).slice(2)}`;
    const box = el("div", "ec-search");
    box.innerHTML = icon(ICONS.search);
    const input = el("input");
    Object.assign(input, { type: "text", placeholder: "Search nodes", spellcheck: false, autocomplete: "off" });
    input.style.fontFamily = options.font ?? "";
    const list = el("ul", "ec-results");
    list.id = `${uid}-results`;
    list.style.fontFamily = options.font ?? "";
    list.setAttribute("role", "listbox");
    list.setAttribute("aria-label", "Nodes found");
    list.hidden = true;
    for (const [k, v] of [["role", "combobox"], ["aria-label", "Search the nodes by ID or label (/)"],
      ["aria-autocomplete", "list"], ["aria-expanded", "false"], ["aria-controls", list.id]]) input.setAttribute(k, v);
    box.append(input);
    root.append(box, list);
    // The IDs and the labels in lower case, once wanted, and the open children's names, for the
    // scene they are of. Each one found is a node, or a child as `{ block, j }`
    let ids = null, labels = null, names = null, found = [], current = -1;
    const rank = (text, q) => (text === q ? 0 : text.startsWith(q) ? 1 : text.includes(q) ? 2 : 3);
    function find(q) {
      q = q.trim().toLowerCase();
      if (!q) return [];
      const n = header.nodes;
      ids ??= Array.from({ length: n }, (_, i) => idOf(i).toLowerCase());
      if (!labels && labelTexts?.nodes) labels = labelTexts.nodes.map((t) => (t ?? "").toLowerCase());
      const tiers = [[], [], []];
      for (let i = 0; i < n && tiers[0].length < 8; i++) {
        if (at(data.hidden, i) > 0) continue;
        let best = 3;
        for (const text of labels ? [ids[i], labels[i]] : [ids[i]]) best = Math.min(best, rank(text, q));
        if (best < 3 && tiers[best].length < 8) tiers[best].push(i);
      }
      if (scene && !scene.stand) {
        if (names?.of !== scene) names = { of: scene, texts: scene.names.map((t) => String(t ?? "").toLowerCase()) };
        for (let k = n; k < scene.header.nodes && tiers[0].length < 8; k++) {
          // Not the discs open, whose children are there instead, nor the members hidden
          if (scene.hidden[k] > 0) continue;
          const best = rank(names.texts[k - n], q);
          if (best < 3 && tiers[best].length < 8) {
            const block = scene.block[scene.up[k]];
            tiers[best].push({ block, j: k - scene.first.get(block) });
          }
        }
      }
      return tiers.flat().slice(0, 8);
    }
    function mark() {
      [...list.children].forEach((li, k) => li.setAttribute("aria-selected", String(k === current)));
      if (current >= 0) input.setAttribute("aria-activedescendant", `${uid}-result${current}`);
      else input.removeAttribute("aria-activedescendant");
    }
    function render() {
      found = find(input.value);
      current = found.length ? 0 : -1;
      list.replaceChildren(...found.map((i, k) => {
        const li = el("li");
        li.id = `${uid}-result${k}`;
        li.setAttribute("role", "option");
        if (typeof i === "object") {
          // A child, by its name and its block's
          const name = scene.names[scene.first.get(i.block) + i.j - header.nodes];
          li.append(String(name), el("span", "ec-dim", String(levels.names[i.block])));
        } else {
          const id = idOf(i), label = labelTexts?.nodes?.[i];
          if (label && label !== id) li.append(label, el("span", "ec-dim", id));
          else li.append(id);
        }
        // Chosen before the input loses the focus
        li.addEventListener("pointerdown", (e) => {
          e.preventDefault();
          choice(k);
        });
        return li;
      }));
      if (!found.length && input.value.trim()) {
        const none = el("li", "ec-none", "No nodes found");
        none.setAttribute("role", "option");
        none.setAttribute("aria-disabled", "true");
        list.append(none);
      }
      list.hidden = !list.childElementCount;
      input.setAttribute("aria-expanded", String(!list.hidden));
      mark();
    }
    function close() {
      list.hidden = true;
      input.setAttribute("aria-expanded", "false");
    }
    function choice(k) {
      const i = found[k];
      if (i === undefined) return;
      close();
      canvas.focus({ preventScroll: true });
      if (typeof i === "object") {
        const spot = childSpot(i);
        if (!spot) return;
        foundChild = i;
        flyTo(-1, spot);
        return;
      }
      flyTo(i);
      choose([i], []);
    }
    input.addEventListener("input", render);
    input.addEventListener("focus", () => { if (input.value.trim()) render(); });
    input.addEventListener("blur", close);
    // Its keys are its own, Esc included
    input.addEventListener("keydown", (e) => {
      e.stopPropagation();
      if ((e.key === "ArrowDown" || e.key === "ArrowUp") && found.length) {
        e.preventDefault();
        current = (current + (e.key === "ArrowDown" ? 1 : -1) + found.length) % found.length;
        mark();
      } else if (e.key === "Enter") {
        e.preventDefault();
        choice(Math.max(current, 0));
      } else if (e.key === "Escape") {
        e.preventDefault();
        if (input.value) {
          input.value = "";
          render();
        } else {
          canvas.focus({ preventScroll: true });
        }
      }
    });
    return { input, find, choose: (i) => { found = [i]; choice(0); } };
  }

  // Full screen: the plot's box, or where the page doesn't allow that (as in some notebooks'
  // frames and VS Code's webviews), an overlay over the whole window. The camera keeps its
  // center, and zoom 1 fits the larger box
  const fullElement = () => tree.fullscreenElement ?? tree.webkitFullscreenElement;
  const isFull = () => fullElement() === root || root.classList.contains("ec-expanded");
  function syncFull() {
    const full = isFull();
    fullButton.innerHTML = icon(full ? ICONS.exit : ICONS.full);
    fullButton.title = full ? "Leave full screen (F)" : "Full screen (F)";
    fullButton.setAttribute("aria-label", fullButton.title);
  }
  function expand(on) {
    root.classList.toggle("ec-expanded", on);
    document.documentElement.classList.toggle("ec-expanded-page", on);
    syncFull();
  }
  async function toggleFull() {
    if (fullElement() === root) {
      (document.exitFullscreen ?? document.webkitExitFullscreen).call(document);
    } else if (root.classList.contains("ec-expanded")) {
      expand(false);
    } else {
      const request = root.requestFullscreen ?? root.webkitRequestFullscreen;
      let done = false;
      if (request && (document.fullscreenEnabled ?? document.webkitFullscreenEnabled)) {
        try {
          await request.call(root);
          done = true;
        } catch (_) {
          // Refused, so the overlay instead
        }
      }
      if (!done) expand(true);
    }
    canvas.focus({ preventScroll: true });
  }
  for (const name of ["fullscreenchange", "webkitfullscreenchange"]) document.addEventListener(name, syncFull);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && root.classList.contains("ec-expanded")) expand(false);
  });

  // The legend keeps its size, laid across the bottom left, and folds into a button there where
  // it would take too much of the box
  const legend = root.querySelector(".ec-legend-layer");
  let legendButton = null;
  if (legend) {
    legendButton = button(ICONS.legend, "Legend", () => {
      const open = root.classList.toggle("ec-legend-open");
      legendButton.setAttribute("aria-expanded", String(open));
    });
    legendButton.className = "ec-legend-toggle";
    legendButton.setAttribute("aria-expanded", "false");
    root.append(legendButton);
  }
  function fold() {
    if (!legend) return;
    const svg = legend.querySelector("svg");
    const [lw, lh] = [svg.width.baseVal.value, svg.height.baseVal.value];
    const folded = lw > canvas.clientWidth - 12 || lh > LEGEND_SHARE * canvas.clientHeight;
    root.classList.toggle("ec-legend-folded", folded);
    // The hint goes above it
    root.style.setProperty("--ec-legend-h", folded ? "36px" : `${lh + 6}px`);
    if (!folded) {
      root.classList.remove("ec-legend-open");
      legendButton.setAttribute("aria-expanded", "false");
    }
  }

  const { setOpen, isOpen, panelControls, restyle, syncFilters, refreshFilters, syncRun, filterControls, capture, syncCamera } = controlPanel();
  // Where a host has the levels, each chunk drawn as it comes, and the members' table filtered by
  if (levels) {
    levels.onload = (what) => {
      if (what === "members") {
        relook();
        refreshFilters();
      }
      if (canvas.classList.contains("ec-loading")) hover();
      redraw();
    };
  }

  // The simulation (see `simulation()`), in a worker where the page allows one (see `engine()`),
  // from where the payload has the nodes, and warm (`WARM`), as their layout is most of the way
  // there; a force changed heats it again (`REHEAT`). A step a frame while it runs and the plot is
  // in view, each one the nodes' columns again, and dragging a node pins it, heated as d3 heats it
  const WARM = 0.1, REHEAT = 0.3;
  const simOn = () => sim.engine !== null && (sim.status === "running" || sim.status === "settled");
  function forces() {
    const v = panelControls.values();
    const out = { cluster: (v.cluster_by ?? "") !== "", cluster_strength: v.cluster_strength ?? 0.1 };
    for (const name of ["gravity", "repulsion", "link_strength", "link_distance", "friction", "collision"]) out[name] = v[name];
    return out;
  }
  // Warm at first, then from where it was, or `alpha` (and warm again once settled). In 3D, in
  // (x, y, z)
  function runSim(alpha) {
    // Not while blocks are open (see `openFor()`)
    if (opened.size) return;
    if (!sim.engine) {
      // The nodes' own columns, which the steps take the place of, kept to be restored
      sim.start ??= { x: data.x, y: data.y, z: data.z };
      const n = header.nodes, own = (col) => (typeof col === "number" ? new Float32Array(n).fill(col) : col.slice());
      sim.engine = engine({
        n, m: header.edges, frame: header.viewbox, x: own(data.x), y: own(data.y), z: space ? own(data.z) : null, r: cloned(data.r),
        src: cloned(data.src), tgt: cloned(data.tgt), cluster: cloned(data.cluster), groups: header.cluster?.count ?? 0,
        forces: forces(), alpha: alpha ?? WARM, unit: options.forces?.unit ?? null,
      }, took);
    } else if (alpha !== undefined || sim.status === "settled") {
      sim.engine.send("heat", alpha ?? WARM);
    }
    setStatus("running");
    loop();
  }
  function pauseSim() {
    if (sim.status !== "running") return;
    cancelAnimationFrame(sim.frame);
    sim.frame = 0;
    setStatus("paused");
    if (sim.stale) repick();
    keepNodes();
  }
  // The nodes where the payload has them, and the simulation off
  function restoreSim() {
    sim.engine?.stop();
    cancelAnimationFrame(sim.frame);
    Object.assign(sim, { engine: null, frame: 0, busy: false, drag: null, moved: false, ticks: 0, alpha: 0 });
    // In the payload's dimensions too, from its home
    if (sim.start) {
      data.x = sim.start.x;
      data.y = sim.start.y;
      data.z = sim.start.z;
      sim.start = null;
      r.update(["x", "y", "z"]);
      if ((data.z !== null) !== Boolean(space)) setSpace(header.space ?? null);
      panelControls.set("dim", header.space ? "3" : "2");
    }
    repick();
    setStatus("off");
    keepNodes();
    redraw();
  }
  function took(out) {
    sim.busy = false;
    if (!sim.engine) return;
    data.x = out.x;
    data.y = out.y;
    if (out.z) data.z = out.z;
    sim.alpha = out.alpha;
    sim.ticks++;
    r.update(out.z ? ["x", "y", "z"] : ["x", "y"]);
    sim.stale = true;
    if (!sim.moved) {
      sim.moved = true;
      syncRun();
    }
    if (out.settled && sim.status === "running" && !sim.drag) {
      setStatus("settled");
      repick();
      keepNodes();
    }
    redraw();
  }
  function loop() {
    if (sim.frame || !sim.engine || !near || sim.status !== "running") return;
    sim.frame = requestAnimationFrame(() => {
      sim.frame = 0;
      if (!sim.engine || !near || sim.status !== "running") return;
      if (!sim.busy) {
        sim.busy = true;
        sim.engine.send("step", 1);
      }
      loop();
    });
  }
  // A node dragged: held where the pointer has it, from where it was pressed. In 3D it moves in
  // the plane that faces the camera at its depth (`w`, toward the eye), where the camera draws it
  function grab(i, e) {
    const [x, y] = toScene(e.clientX, e.clientY);
    if (space) {
      const s = seen(true);
      sim.drag = { id: e.pointerId, node: i, dx: s.x[i] - x, dy: s.y[i] - y, w: s.depth[i] };
      sim.engine.send("pin", i, at(data.x, i), at(data.y, i), at(data.z, i));
    } else {
      sim.drag = { id: e.pointerId, node: i, dx: at(data.x, i) - x, dy: at(data.y, i) - y };
      sim.engine.send("pin", i, at(data.x, i), at(data.y, i));
    }
    sim.engine.send("hold", true);
    setStatus("running");
    loop();
  }
  function dragTo(ex, ey) {
    const [x, y] = toScene(ex, ey), d = sim.drag;
    if (!space) {
      sim.engine?.send("pin", d.node, x + d.dx, y + d.dy);
      return;
    }
    // Back from where it's drawn (see `seen()`), at its depth
    const e = eyeFor(cam), [tx, ty, tz] = e.target, [ax, ay, dist] = e.eye, k = (dist - d.w) / focal;
    const [qx, qy, qz] = unturned(e, (x + d.dx - ax) * k, (y + d.dy - ay) * k, d.w);
    sim.engine?.send("pin", d.node, tx + qx, ty + qy, tz + qz);
  }
  function letDrop() {
    const d = sim.drag;
    sim.drag = null;
    sim.engine?.send("pin", d.node, null);
    sim.engine?.send("hold", false);
  }
  function forcesChanged() {
    sim.engine?.send("set", forces());
    runSim(REHEAT);
  }
  function setStatus(s) {
    sim.status = s;
    syncRun();
  }
  // The Layout tab's switch between 2D and 3D (`three`). Into 3D, the nodes go on the plane z = 0
  // with their depths jiggled (seeded, by a quarter of their mean spacing either way) and the
  // simulation runs in 3D (from `DEEP`, to lift them off it), seen from the home turn about the
  // middle of their box; into 2D, they keep the x and y that the camera sees them at, without its
  // perspective, as the camera draws its target's plane, and the simulation goes on if it was
  // running
  const DEEP = 0.3;
  function setDim(three) {
    if (Boolean(space) === three) return;
    const n = header.nodes, running = sim.status === "running";
    sim.engine?.stop();
    cancelAnimationFrame(sim.frame);
    sim.start ??= { x: data.x, y: data.y, z: data.z };
    Object.assign(sim, { engine: null, frame: 0, busy: false, drag: null, moved: true, ticks: 0, alpha: 0 });
    const x = new Float32Array(n), y = new Float32Array(n);
    if (three) {
      const [x0, y0, x1, y1] = extent(false), mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
      const spread = 0.5 * Math.sqrt(Math.max((x1 - x0) * (y1 - y0), 1) / Math.max(n, 1));
      const z = new Float32Array(n);
      let s = 0x9e3779b9, far = 0;
      for (let i = 0; i < n; i++) {
        s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
        [x[i], y[i], z[i]] = [at(data.x, i), at(data.y, i), ((s >>> 0) / 4294967296 - 0.5) * spread];
        far = Math.max(far, Math.hypot(x[i] - mx, y[i] - my, z[i]));
      }
      Object.assign(data, { x, y, z });
      setSpace({ center: [mx, my, 0], radius: Math.max(far, 1), yaw: 15, pitch: 20 });
      r.update(["x", "y", "z"]);
      runSim(DEEP);
    } else {
      const e = eyeFor(cam), [tx, ty, tz] = e.target, [sy, cy, sp, cp] = e.turn, [ax, ay] = e.eye;
      for (let i = 0; i < n; i++) {
        const qx = at(data.x, i) - tx, qy = at(data.y, i) - ty, qz = at(data.z, i) - tz;
        x[i] = cam.cx + cy * qx - sy * qz;
        y[i] = cam.cy + cp * qy - sp * (sy * qx + cy * qz);
      }
      // The target's plane drawn where it was, at the zoom
      const to = { cx: cam.cx - (ax - flatHome.cx) / cam.zoom, cy: cam.cy - (ay - flatHome.cy) / cam.zoom, zoom: cam.zoom };
      Object.assign(data, { x, y, z: null });
      setSpace(null, to);
      r.update(["x", "y", "z"]);
      if (running) runSim();
      else if (sim.status !== "off") setStatus("paused");
    }
    syncRun();
    keepNodes();
    redraw();
  }
  // The plot drawn in 3D in the space `s` (as the payload's header has one) or in 2D (null), with
  // the camera at `to`, or else at the home view: what the pointer does, the picker, and in 2D
  // the nodes in the order of their levels, as the builder draws them (the payload's own order
  // where it is a 2D one)
  const ownOrder = orig.order;
  function setSpace(s, to) {
    space = s;
    focal = focalOf(s);
    home = homeOf(s);
    for (const k of ["z", "yaw", "pitch"]) delete cam[k];
    Object.assign(cam, to ?? homeView());
    seenAs = null;
    describe();
    canvas.style.touchAction = lassoOn || space ? "none" : "";
    const order = s || !header.space ? ownOrder : flatOrder();
    if (orig.order !== order) {
      orig.order = order;
      relook();
    }
    if (!space && data.order !== styled.order) {
      data.order = styled.order;
      r.update(["order"]);
    }
    repick();
  }
  function flatOrder() {
    const level = data.node_level;
    const out = Uint32Array.from({ length: header.nodes }, (_, i) => i);
    return level === null ? out : out.sort((a, b) => at(level, a) - at(level, b) || a - b);
  }

  // The legend's swatches show or hide what they stand for, or with Alt (Option) show it alone of
  // its block, or the whole block again where it was alone. The line of how many more groups a
  // block has than it lists stands for those groups, by their places from and to, and is on
  // while any of them is
  const keys = legend && sel ? [...legend.querySelectorAll(".ec-key")] : [];
  const placesOf = (g) => {
    if (g.dataset.key !== undefined) return [Number(g.dataset.key) + 1];
    const [from, to] = g.dataset.rest.split(" ").map(Number);
    return Array.from({ length: to - from }, (_, k) => from + k + 1);
  };
  const isOn = (g) => placesOf(g).some((k) => !off.has(k));
  function toggleKey(key, alone) {
    const g = keys.find((k) => placesOf(k).includes(key));
    if (!g) return;
    const mine = new Set(placesOf(g));
    if (alone) {
      const others = keys.filter((k) => k !== g && k.dataset.block === g.dataset.block);
      const only = [...mine].every((k) => !off.has(k)) && !others.some(isOn);
      for (const k of others.flatMap(placesOf)) {
        if (only) off.delete(k);
        else off.add(k);
      }
      for (const k of mine) off.delete(k);
    } else if (isOn(g)) {
      for (const k of mine) off.add(k);
    } else {
      for (const k of mine) off.delete(k);
    }
    syncKeys();
    relook();
  }
  function syncKeys() {
    for (const k of keys) {
      const on = isOn(k);
      k.setAttribute("aria-checked", String(on));
      k.classList.toggle("ec-off", !on);
    }
  }
  // The swatches as filters of values: for each attribute with a swatch off, the values of those
  // on, as `plot(filters=...)` takes them, and as Python source
  const keyInfo = keys.length ? options.keys ?? [] : [];
  for (const r of keys.length ? options.rest ?? [] : []) {
    r.values.forEach((value, k) => keyInfo.push({ attr: r.attr, of: r.of, value, source: r.sources?.[k] ?? JSON.stringify(value) }));
  }
  function keyFilters() {
    const out = [];
    keyInfo.forEach((info, i) => {
      let f = out.find((g) => g.attr === info.attr && g.of === info.of);
      if (!f) out.push((f = { attr: info.attr, of: info.of, values: [], sources: [], hides: false }));
      if (off.has(i + 1)) f.hides = true;
      else {
        f.values.push(info.value);
        f.sources.push(info.source);
      }
    });
    return out.filter((f) => f.hides);
  }
  // The swatches off that filters of values turn off, in place of those off (`of` may be left
  // out, for the nodes' swatches of the attribute before the edges')
  function setKeyFilters(list) {
    off.clear();
    for (const f of list) {
      const of = f.of ?? (keyInfo.some((info) => info.attr === f.attr && info.of === "nodes") ? "nodes" : "edges");
      keyInfo.forEach((info, i) => {
        if (info.attr === f.attr && info.of === of && !(f.values ?? []).some((v) => sameValue(v, info.value))) off.add(i + 1);
      });
    }
    syncKeys();
  }
  for (const g of keys) {
    g.addEventListener("click", (e) => toggleKey(placesOf(g)[0], e.altKey));
    g.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" && e.key !== " ") return;
      e.preventDefault();
      toggleKey(placesOf(g)[0], e.altKey);
    });
  }
  // The panel docks where the box is wide, and the drawing narrows to make room
  function layout() {
    root.classList.toggle("ec-docked", root.clientWidth >= DOCK_MIN);
    fold();
    fitButtons();
    hoverAt();
    redraw();
  }
  // Where the buttons would reach down to the legend, the camera leaves them (the View tab and
  // `C` still capture)
  function fitButtons() {
    cameraButton.hidden = Boolean(options.player);
    if (options.player) return;
    const band = legend && !root.classList.contains("ec-legend-off") ? parseFloat(root.style.getPropertyValue("--ec-legend-h")) || 0 : 0;
    cameraButton.hidden = controls.offsetTop + controls.offsetHeight > root.clientHeight - band;
  }
  layout();
  new ResizeObserver(layout).observe(root);
  // The page's or the system's color scheme can change under the automatic theme, as the theme
  // control can make it
  const recolor = () => { if (applyTheme()) redraw(); };
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", recolor);
  const watch = new MutationObserver(recolor);
  for (const e of [document.documentElement, document.body]) watch.observe(e, { attributes: true });

  // The controls: a panel of what `plot()` would draw with other arguments, the tabs in its
  // terms, and "Copy as code", which writes the call. A control redraws what the call would
  // draw, from what the payload's encodings started from (`header.style`): every radius, width
  // and opacity is the start's times a factor, or by the builder's rules where edges are
  // highlighted (see `SceneBuilder.scene()`), and a control back at its start draws the payload's
  // own columns. The frame stays the reader's, though `plot()` fits its frame to the nodes' size
  // and the legend
  function controlPanel() {
    const style = header.style;
    const call = options.call ?? { args: [], params: [] };
    const given = new Map(call.args);
    const n = header.nodes, m = header.edges;
    const startTheme = /^var\(/.test(options.theme ?? "") ? "auto" : options.theme ?? "light";
    const list = [];
    if (style) {
      list.push(
        { name: "node_size", tab: "Nodes", label: "Size", kind: "log", start: style.node_size, low: 0.05, sentinel: 16,
          note: options.moves ? "plot() places the nodes for their size, so the copied code's layout differs a little" : null },
        { name: "edge_opacity", tab: "Edges", label: "Opacity", kind: "linear", start: style.edge_opacity,
          sentinel: given.has("edge_color_by") ? 0.4 : null },
        { name: "edge_width", tab: "Edges", label: "Width", kind: "log", start: style.edge_width, low: 0.5, sentinel: 1.2 },
        { name: "curved_edges", tab: "Edges", label: "Curved", kind: "check", start: style.curved, code: (v) => (v ? "True" : null) },
      );
    }
    list.push({ name: "shade", tab: "Nodes", label: "Shaded", kind: "check", start: Boolean(options.shade), code: (v) => (v ? "True" : null) });
    // The log tone needs the density buffer
    if (r.density && m) {
      const name = (t) => (t === "log" ? "Log" : "Over");
      list.push({ name: "edge_tone", tab: "Edges", more: true, label: "Tone", kind: "choice", start: tones.value,
        choices: [["auto", `Auto (${name(tones.auto)})`], ["over", "Over"], ["log", "Log"]],
        code: (v) => (v === "auto" ? null : JSON.stringify(v)) });
    }
    // The labels: whether they're shown, and the most of them, by steps up to the nodes' count
    const info = header.labels;
    if (info) {
      list.push({ name: "show_labels", tab: "Labels", label: "Labels", kind: "check", start: info.show, code: (v) => (v ? null : "False") });
      const most = given.has("max_labels") ? Number(given.get("max_labels")) : null;
      const steps = [5, 10, 20, 30, 50];
      for (let k = 100; steps[steps.length - 1] < n; k *= 10) steps.push(k, 2 * k, 5 * k);
      while (steps.length > 1 && steps[steps.length - 2] >= n) steps.pop();
      if (most !== null && !steps.includes(most)) steps.push(most);
      steps.sort((a, b) => a - b);
      list.push({ name: "max_labels", tab: "Labels", label: "At most", kind: "steps", start: most, steps: [null, ...steps],
        text: (v) => (v === null ? `Auto (${info.auto === null ? "all" : info.auto})` : String(v)), code: (v) => (v === null ? null : String(v)) });
    }
    // The switch between 2D and 3D, as `plot(dim=)` (see `setDim()`)
    list.push({ name: "dim", tab: "Layout", label: "Dimensions", kind: "choice", start: header.space ? "3" : "2",
      choices: [["2", "2D"], ["3", "3D"]], code: (v) => v });
    // The simulation's forces, by the names of `plot(forces=)`, starting from those of the plot's
    // layout, and in the copied code as that argument (`force`)
    const forcesAt = { ...FORCES, ...options.forces?.start };
    const force = (name, label, min, max, step = 0.01, more = false) => {
      const start = forcesAt[name];
      return { name, tab: "Layout", label, kind: "linear", start, min: Math.min(min, start), max: Math.max(max, start),
        step, more, force: true };
    };
    list.push(
      force("gravity", "Gravity", 0, 1),
      force("repulsion", "Repulsion", 0, 2),
      force("link_strength", "Link strength", 0, 2),
      force("link_distance", "Link distance", 1, 50, 1),
      force("friction", "Friction", 0.5, 0.99, 0.01, true),
      force("collision", "Collision", 0, 1, 0.01, true),
    );
    if (header.cluster) {
      list.push(
        { name: "cluster_by", tab: "Layout", more: true, label: "Cluster by", kind: "choice",
          start: forcesAt.cluster_by ?? "", force: true, choices: [["", "None"], [header.cluster.name, header.cluster.name]] },
        force("cluster_strength", "Cluster strength", 0, 1, 0.01, true),
      );
    }
    list.push({ name: "theme", tab: "View", label: "Theme", kind: "choice", start: startTheme,
      choices: [["auto", "Auto"], ["light", "Light"], ["dark", "Dark"]], code: (v) => (v === "auto" ? null : JSON.stringify(v)) });
    if (legend) list.push({ name: "legend", tab: "View", more: true, label: "Legend", kind: "check", start: true, code: (v) => (v ? null : "False") });
    for (const c of list) c.value = c.start;
    const byName = Object.fromEntries(list.map((c) => [c.name, c]));

    // Redraws with the controls' values, the selection and the legend's filters (`styled`)
    const times = (col, count, k) => (typeof col === "number" ? col * k : Float32Array.from(col, (v) => v * k));
    const each = (count, f) => Float32Array.from({ length: count }, (_, j) => f(j));
    function restyle() {
      if (!style) return;
      const v = (name) => byName[name].value;
      const changed = [];
      const set = (name, col) => {
        if (data[name] === col) return;
        data[name] = col;
        changed.push(name);
      };
      const k = v("edge_width") / style.edge_width, o = v("edge_opacity");
      // And a summary's blocks' edges, drawn when they open
      [edgeLook.width, edgeLook.opacity] = [k, o];
      // The edges' levels, the selection's or else the payload's own, and their widths before
      const { edgeLevel, edgeHidden } = styled;
      const level = edgeLevel ?? data.level, base = data.base_width ?? orig.width;
      // The labels' font follows the node size, as `plot()`'s does
      if (info) words.state.size = v("node_size") === style.node_size ? info.font_size : Math.max(8, Math.min(13, 0.7 * v("node_size")));
      set("r", v("node_size") === style.node_size ? orig.r : times(orig.r, n, v("node_size") / style.node_size));
      // In 3D the nodes are drawn in the order of what the camera sees (see `seen()`)
      for (const name of ["fill", "border", "border_width", "border_opacity", "order", "label_color", "label_order", "color", "hidden"]) {
        if (!(space && name === "order")) set(name, styled[name]);
      }
      if (level === null) {
        set("width", k === 1 ? orig.width : times(orig.width, m, k));
      } else {
        // Muted, soft and accent edges
        set("width", k === 1 && !edgeLevel ? orig.width : each(m, (j) => {
          const w = at(base, j) * k, l = at(level, j);
          return l === 0 ? w : l === 1 ? Math.max(1.3 * w, 1) : Math.max(2 * w, 1.5);
        }));
      }
      // The payload's own where the opacity and the levels are; none for an edge hidden. Each
      // edge's own (from `edge_opacity_by=`) follows the control in proportion
      const own = o === style.edge_opacity && !edgeLevel;
      const mapped = style.own_opacity && level === null;
      const opacity = (j) => {
        if (own) return at(orig.opacity, j);
        if (mapped) return Math.min(1, (at(orig.opacity, j) * o) / style.edge_opacity);
        if (level === null) return o;
        const l = at(level, j);
        return l === 0 ? 0.5 * o : Math.max(o, l === 1 ? 0.5 : 0.9);
      };
      if (edgeHidden) set("opacity", each(m, (j) => (edgeHidden[j] ? 0 : opacity(j))));
      else set("opacity", own ? orig.opacity : level === null && !mapped ? o : each(m, opacity));
      const curve = v("curved_edges");
      set("bow", curve === style.curved ? orig.bow : typeof orig.bow === "number" ? orig.bow + (curve ? 0.2 : -0.2) : each(m, (j) => orig.bow[j] + (curve ? 0.2 : -0.2)));
      if (!changed.length) return;
      r.update(changed);
      // The grids of the picker hold the nodes' sizes and the edges' curves, and the simulation
      // the sizes, for its collisions
      if (changed.includes("r") || changed.includes("bow")) repick();
      else pick?.refresh();
      if (changed.includes("r")) sim.engine?.send("size", cloned(data.r));
      redraw();
    }
    function apply(c) {
      if (c.name === "theme") {
        root.classList.remove("ec-light", "ec-dark", "ec-auto");
        if (c.value !== c.start) root.classList.add(`ec-${c.value}`);
        recolor();
      } else if (c.name === "legend") {
        root.classList.toggle("ec-legend-off", !c.value);
        fitButtons();
      } else if (c.name === "shade") {
        r.setShade(c.value);
        redraw();
      } else if (c.name === "edge_tone") {
        r.setTone(toneOf(c.value));
        redraw();
      } else if (c.name === "show_labels" || c.name === "max_labels") {
        const most = byName.max_labels.value;
        Object.assign(words.state, { show: byName.show_labels.value, limit: most === null ? info.auto : most });
        redraw();
      } else if (c.name === "dim") {
        setDim(c.value === "3");
      } else if (c.force) {
        forcesChanged();
      } else {
        restyle();
      }
    }

    // The Layout tab's simulation: run or pause it, put the nodes back where the payload has them,
    // and what it's doing
    const run = { button: null, restore: null, state: null };
    function runBar() {
      const bar = el("div", "ec-run");
      run.button = el("button", "ec-act");
      run.button.type = "button";
      run.button.addEventListener("click", () => (sim.status === "running" ? pauseSim() : runSim()));
      run.restore = el("button", "ec-act", "Restore positions");
      run.restore.type = "button";
      run.restore.addEventListener("click", restoreSim);
      run.state = el("span", "ec-state");
      run.state.setAttribute("role", "status");
      bar.append(run.button, run.restore, run.state, el("p", "ec-note", "Drag a node to move it while it runs"));
      return bar;
    }
    function syncRun() {
      movedNote.hidden = !placedNow();
      if (!run.button) return;
      const on = sim.status === "running";
      run.button.innerHTML = `${icon(on ? ICONS.pause : ICONS.play)}<span>${on ? "Pause" : "Run"}</span>`;
      run.button.setAttribute("aria-label", on ? "Pause the simulation" : "Run the simulation");
      run.restore.disabled = !sim.moved;
      // Off while blocks of a summary are open, as their levels are laid out about its discs
      run.button.disabled = !on && opened.size > 0;
      run.state.textContent = run.button.disabled ? "Off while blocks are open"
        : { off: "Off", running: "Running", settled: "Settled", paused: "Paused" }[sim.status];
    }

    // The camera as `view=` writes it: the center to a tenth of a pixel, on screen and in the
    // figure that `plot()` draws at it, and the zoom to 4 digits, which keeps the figure's edges
    // within a pixel of where they are; and the View tab's camera, with "Capture view"
    // In 3D, with the target's z and the turn, to a tenth of a pixel where it moves the layout's
    // edge most
    function viewParts() {
      const d = viewDigits(), round = (v) => Number(v.toFixed(d));
      const v = { x: round(cam.cx), y: round(cam.cy), zoom: Number(cam.zoom.toPrecision(4)), hx: round(home.cx), hy: round(home.cy), d };
      if (!space) return v;
      const a = digitsAt((pxNow() * space.radius * Math.PI) / 180), turn = (t) => Number(t.toFixed(a));
      return { ...v, z: round(cam.z), hz: round(home.z), yaw: turn(cam.yaw), pitch: turn(cam.pitch) };
    }
    // Leaving out the center where it is the frame's, as `plot()` takes it then, and with the
    // nodes where they are (see `nodePlaces()`), once they aren't where the layout puts them
    // With a summary's blocks open, with them (see `openNames()`)
    function viewSource() {
      const v = viewParts(), turn = space ? [`"yaw": ${v.yaw}`, `"pitch": ${v.pitch}`] : [];
      const paths = openNames();
      const open = paths ? [`"open": [${paths.map((p) => `[${p.map((name) => JSON.stringify(name)).join(", ")}]`).join(", ")}]`] : [];
      if (placedNow()) {
        const { positions, frame } = nodePlaces(data, v.d, true);
        const keys = [`"x": ${v.x}`, `"y": ${v.y}`, ...(space ? [`"z": ${v.z}`] : []), `"zoom": ${v.zoom}`, ...turn];
        return `{${[...keys, `"positions": ${positions}`, `"frame": ${frame}`, ...open].join(", ")}}`;
      }
      const keys = [
        v.x === v.hx ? null : `"x": ${v.x}`, v.y === v.hy ? null : `"y": ${v.y}`, space && v.z !== v.hz ? `"z": ${v.z}` : null,
        `"zoom": ${v.zoom}`, ...turn, ...open,
      ];
      return `{${keys.filter(Boolean).join(", ")}}`;
    }
    const camera = { out: null, status: null };
    function cameraField() {
      const box = el("div", "ec-field");
      const top = el("div", "ec-field-head");
      top.append(el("span", "ec-name", "Camera"));
      camera.out = el("output", "ec-camera");
      camera.out.setAttribute("aria-label", "The camera, as view= writes it");
      const row = el("div", "ec-run");
      const act = el("button", "ec-act");
      act.type = "button";
      act.innerHTML = `${icon(ICONS.camera)}<span>Capture view</span>`;
      act.addEventListener("click", () => capture(true));
      camera.status = el("span", "ec-status");
      camera.status.setAttribute("role", "status");
      row.append(act, camera.status, el("p", "ec-note", "Copies the code with view=, which draws this view as an SVG or PNG too"));
      box.append(top, camera.out, row);
      return box;
    }
    function syncCamera() {
      if (!shownOpen || !camera.out) return;
      const v = viewParts();
      camera.out.textContent = space
        ? `x ${v.x}, y ${v.y}, z ${v.z}, zoom ${v.zoom}, yaw ${v.yaw}, pitch ${v.pitch}`
        : `x ${v.x}, y ${v.y}, zoom ${v.zoom}`;
    }

    // The panel: tabs of fields, and a footer
    const uid = root.id || `ec-viewer-${Math.random().toString(36).slice(2)}`;
    const panel = el("div", "ec-panel");
    panel.id = `${uid}-panel`;
    panel.setAttribute("role", "region");
    panel.setAttribute("aria-label", "Plot controls");
    panel.style.fontFamily = options.font ?? "system-ui, sans-serif";
    panelButton.setAttribute("aria-expanded", "false");
    panelButton.setAttribute("aria-controls", panel.id);
    const head = el("div", "ec-panel-head");
    const tablist = el("div", "ec-tabs");
    tablist.setAttribute("role", "tablist");
    tablist.setAttribute("aria-label", "Controls");
    const closer = button(ICONS.close, "Close the controls", () => setOpen(false));
    closer.classList.add("ec-close");
    head.append(tablist, closer);
    panel.append(head);
    // A tab shows once a control is in it, and the Filter tab once there is a column to filter by
    const columns = [...(header.filters ?? []), ...(members?.header.filters ?? [])];
    const names = ["Nodes", "Edges", "Labels", "Filter", "Layout", "View"]
      .filter((t) => list.some((c) => c.tab === t) || (t === "Filter" && columns.length));
    let filterPage = null;
    const tabs = [], pages = [];
    let current = 0;
    names.forEach((name, i) => {
      const tab = el("button", "", name);
      tab.type = "button";
      tab.id = `${uid}-tab${i}`;
      tab.setAttribute("role", "tab");
      const page = el("div", "ec-tabpanel");
      page.id = `${uid}-page${i}`;
      page.setAttribute("role", "tabpanel");
      page.setAttribute("aria-labelledby", tab.id);
      page.tabIndex = 0;
      tab.setAttribute("aria-controls", page.id);
      tab.addEventListener("click", () => select(i));
      tablist.append(tab);
      panel.append(page);
      tabs.push(tab);
      pages.push(page);
      if (name === "Layout") page.append(runBar());
      // Its common choices, then the rest
      const more = el("details", "ec-more");
      more.append(el("summary", "", "More"));
      for (const c of list.filter((c) => c.tab === name)) (c.more ? more : page).append(field(c, `${uid}-${c.name}`));
      if (name === "View") page.append(cameraField());
      if (more.childElementCount > 1) page.append(more);
      if (name === "Filter") filterPage = filterTab(page, tab);
    });
    function select(i, focus) {
      current = i;
      tabs.forEach((tab, j) => {
        tab.setAttribute("aria-selected", String(i === j));
        tab.tabIndex = i === j ? 0 : -1;
        pages[j].hidden = i !== j;
      });
      if (focus) tabs[i].focus();
    }
    select(0);
    tablist.addEventListener("keydown", (e) => {
      const i = tabs.indexOf(tree.activeElement);
      const to = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
      if (i < 0 || to === undefined) return;
      e.preventDefault();
      select((to + tabs.length) % tabs.length, true);
    });

    // A field: its name, its value, a reset button while it's changed, and its input
    function field(c, id) {
      const box = el("div", "ec-field");
      const top = el("div", "ec-field-head");
      const name = el(c.kind === "choice" ? "span" : "label", "ec-name", c.label);
      const reset = button(ICONS.reset, `Reset ${c.label}`, () => setValue(c, c.start));
      reset.classList.add("ec-reset");
      reset.hidden = true;
      box.append(top);
      let sync;
      if (c.kind === "check") {
        const input = el("input");
        input.type = "checkbox";
        input.id = id;
        name.htmlFor = id;
        input.addEventListener("change", () => setValue(c, input.checked));
        top.append(input, name, reset);
        sync = () => { input.checked = c.value; };
      } else if (c.kind === "choice") {
        name.id = `${id}-name`;
        const group = el("div", "ec-choices");
        group.setAttribute("role", "radiogroup");
        group.setAttribute("aria-labelledby", name.id);
        const inputs = c.choices.map(([value, text]) => {
          const label = el("label");
          const input = el("input");
          input.type = "radio";
          input.name = id;
          input.value = value;
          input.addEventListener("change", () => { if (input.checked) setValue(c, value); });
          label.append(input, text);
          group.append(label);
          return input;
        });
        top.append(name, reset);
        box.append(group);
        sync = () => { for (const input of inputs) input.checked = input.value === c.value; };
      } else {
        // A slider, in quarter steps of a doubling for sizes and widths, from a quarter to eight
        // times the start, or in hundredths for opacity, or a force's steps from its least to its most
        const input = el("input");
        input.type = "range";
        input.id = id;
        name.htmlFor = id;
        const out = el("output");
        out.htmlFor = id;
        let toValue, toInput;
        if (c.kind === "log") {
          const lo = Math.max(-8, Math.ceil(4 * Math.log2(c.low / c.start) - 1e-9));
          Object.assign(input, { min: String(Math.min(lo, 0)), max: "12", step: "1" });
          toValue = (k) => (k === 0 ? c.start : Math.max(c.low, Math.round(c.start * 2 ** (k / 4) * 100) / 100));
          toInput = (v) => String(Math.round(4 * Math.log2(v / c.start)));
        } else if (c.kind === "steps") {
          Object.assign(input, { min: "0", max: String(c.steps.length - 1), step: "1" });
          toValue = (i) => c.steps[i];
          toInput = (v) => String(c.steps.indexOf(v));
        } else {
          const step = c.step ?? 0.01;
          Object.assign(input, { min: String(c.min ?? 0.01), max: String(c.max ?? 1), step: String(step) });
          toValue = (x) => (Math.abs(x - c.start) < step / 2 ? c.start : Math.round(Math.round(x / step) * step * 100) / 100);
          toInput = (v) => String(v);
        }
        input.addEventListener("input", () => setValue(c, toValue(Number(input.value)), true));
        top.append(name, out, reset);
        box.append(input);
        const say = c.text ?? show;
        sync = (typing) => {
          if (!typing) input.value = toInput(c.value);
          out.textContent = say(c.value);
          input.setAttribute("aria-valuetext", say(c.value));
        };
      }
      const note = c.note ? el("p", "ec-note", c.note) : null;
      if (note) box.append(note);
      c.sync = (typing) => {
        sync(typing);
        const changed = c.value !== c.start;
        box.classList.toggle("ec-changed", changed);
        reset.hidden = !changed;
        if (note) note.hidden = !changed;
        const tab = tabs[names.indexOf(c.tab)];
        tab.classList.toggle("ec-changed", list.some((d) => d.tab === c.tab && d.value !== d.start));
      };
      return box;
    }
    // A value that `plot()` would take as "automatic" moves off it
    function setValue(c, value, typing) {
      if (value === c.sentinel && value !== c.start) value = Math.round((value + 0.01) * 100) / 100;
      const was = c.value;
      c.value = value;
      c.sync(typing);
      if (value !== was) apply(c);
    }
    for (const c of list) c.sync();

    // The Filter tab: how much is shown, then the filters, each a column, its range and a
    // histogram of its values (faint) and of those shown (strong), across which a drag brushes
    // the range. It starts with a filter on the first column, and adds one on the next unused
    function filterTab(page, tab) {
      const shown = el("p", "ec-count");
      const boxes = el("div", "ec-filters");
      const adder = el("button", "ec-add", "Add a filter");
      adder.type = "button";
      page.append(shown, boxes, adder);
      const views = [];
      const unused = () => columns.findIndex((col) => !filters.some((q) => q.col === col));
      const plural = (k, what) => `${k.toLocaleString("en-US")} ${k === 1 ? what.slice(0, -1) : what}`;
      // Each column's bins, and every node's or edge's bin (255 for none), made once
      const binned = new Map();
      function binsOf(col) {
        if (binned.has(col)) return binned.get(col);
        const span = col.max - col.min;
        const discrete = col.integer && span < 48;
        const count = discrete ? span + 1 : 32;
        const values = valuesOf(col), len = { nodes: n, edges: m, members: members?.header.members }[col.of];
        const bin = new Uint8Array(len), all = new Float64Array(count);
        for (let i = 0; i < len; i++) {
          const v = at(values, i);
          if (v !== v) bin[i] = 255;
          else all[(bin[i] = discrete ? Math.round(v) : Math.min(count - 1, Math.floor((v / span) * count)))]++;
        }
        const out = { discrete, count, bin, all, most: Math.max(...all) };
        // The members' once their table is here
        if (col.of !== "members" || members.ready) binned.set(col, out);
        return out;
      }
      // Values are shown to 6 digits, and a brushed end snaps to a hundredth of the span's power
      // of ten, or to whole numbers for a column of ints
      const say = (col, v) => (col.integer ? String(v) : String(Number(v.toPrecision(6))));
      function snap(col, v, up) {
        const span = col.max - col.min;
        let step = 10 ** Math.floor(Math.log10(span / 100));
        if (col.integer) step = Math.max(1, step);
        const places = Math.max(0, -Math.floor(Math.log10(step)));
        const x = Number(((up ? Math.ceil(v / step - 1e-9) : Math.floor(v / step + 1e-9)) * step).toFixed(places));
        return Math.max(col.min, Math.min(col.max, x));
      }
      const SVG = "http://www.w3.org/2000/svg";
      const svgEl = (tag, attrs) => {
        const e = document.createElementNS(SVG, tag);
        for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
        return e;
      };
      // A filter's field, made again when its column changes
      function view(q) {
        const col = q.col, b = binsOf(col), span = col.max - col.min;
        const box = el("div", "ec-field ec-filter");
        const top = el("div", "ec-field-head");
        const chooser = el("select");
        chooser.setAttribute("aria-label", "Filter by");
        for (const kind of ["nodes", "edges", "members"]) {
          const group = el("optgroup");
          group.label = kind[0].toUpperCase() + kind.slice(1);
          columns.forEach((c, k) => {
            if (c.of !== kind) return;
            const option = el("option", "", c.name);
            option.value = String(k);
            group.append(option);
          });
          if (group.childElementCount) chooser.append(group);
        }
        chooser.value = String(columns.indexOf(col));
        chooser.addEventListener("change", () => {
          const index = filters.indexOf(q);
          setColumn(index, Number(chooser.value));
          views[index].chooser.focus();
        });
        const out = el("output");
        const reset = button(ICONS.reset, `Reset the filter on ${col.name}`, () => {
          setRange(q, col.min, col.max);
          chooser.focus();
        });
        reset.classList.add("ec-reset");
        const remove = button(ICONS.close, `Remove the filter on ${col.name}`, () => removeFilter(filters.indexOf(q)));
        remove.classList.add("ec-reset");
        top.append(chooser, out, reset, remove);

        // The histogram, a bin wide for each bin, and the brush over it
        const hist = svgEl("svg", { class: "ec-hist", viewBox: `0 0 ${b.count} 1`, preserveAspectRatio: "none", "aria-hidden": "true" });
        const bar = (cls) => Array.from({ length: b.count }, (_, k) => {
          const r = svgEl("rect", { class: cls, x: k + 0.1, width: 0.8, y: 1, height: 0 });
          hist.append(r);
          return r;
        });
        const allBars = bar("ec-all"), inBars = bar("ec-in");
        const brush = svgEl("rect", { class: "ec-brush", y: 0, height: 1 });
        const ends = [0, 1].map(() => svgEl("line", { class: "ec-end", y1: 0, y2: 1, "vector-effect": "non-scaling-stroke" }));
        hist.append(brush, ...ends);
        const height = (count) => (count ? Math.max(count / b.most, 1 / 56) : 0);
        allBars.forEach((r, k) => { r.setAttribute("y", 1 - height(b.all[k])); r.setAttribute("height", height(b.all[k])); });
        // Where a value is across the bins, and the value at a place, a range's low or high end
        const toX = (v, high) => (b.discrete ? v - col.min + (high ? 1 : 0) : ((v - col.min) / span) * b.count);
        const fromX = (x, high) => {
          x = Math.max(0, Math.min(b.count, x));
          if (b.discrete) return col.min + Math.max(0, Math.min(b.count - 1, high ? Math.ceil(x) - 1 : Math.floor(x)));
          return snap(col, col.min + (x / b.count) * span, high);
        };
        hist.addEventListener("pointerdown", (e) => {
          if (e.button !== 0) return;
          e.preventDefault();
          hist.setPointerCapture(e.pointerId);
          const rect = hist.getBoundingClientRect();
          const xOf = (ev) => ((ev.clientX - rect.left) / rect.width) * b.count;
          const near = 6 * (b.count / rect.width);
          const x0 = xOf(e), from = toX(q.lo, false), to = toX(q.hi, true);
          const start = { lo: q.lo, hi: q.hi };
          const mode = Math.abs(x0 - from) <= near && x0 <= (from + to) / 2 ? "lo"
            : Math.abs(x0 - to) <= near ? "hi"
            : narrowed(q) && x0 > from && x0 < to ? "move" : "new";
          let moved = false;
          const move = (ev) => {
            const x = xOf(ev);
            if (Math.abs(x - x0) / near > 0.5) moved = true;
            if (!moved) return;
            if (mode === "lo") setRange(q, Math.min(fromX(x, false), q.hi), q.hi, true);
            else if (mode === "hi") setRange(q, q.lo, Math.max(fromX(x, true), q.lo), true);
            else if (mode === "new") setRange(q, fromX(Math.min(x, x0), false), Math.max(fromX(Math.max(x, x0), true), fromX(Math.min(x, x0), false)), true);
            else {
              const width = start.hi - start.lo;
              const shift = b.discrete ? Math.round(x - x0) : ((x - x0) / b.count) * span;
              const lo = Math.max(col.min, Math.min(col.max - width, b.discrete ? start.lo + shift : snap(col, start.lo + shift, false)));
              setRange(q, lo, Math.min(col.max, b.discrete ? lo + width : snap(col, lo + width, true)), true);
            }
          };
          const up = () => {
            hist.removeEventListener("pointermove", move);
            hist.removeEventListener("pointerup", up);
            hist.removeEventListener("pointercancel", up);
            // A click off the brush clears it
            if (!moved && mode === "new") setRange(q, col.min, col.max);
          };
          hist.addEventListener("pointermove", move);
          hist.addEventListener("pointerup", up);
          hist.addEventListener("pointercancel", up);
        });

        // Its range typed in
        const range = el("div", "ec-range");
        const input = (label, end) => {
          const wrap = el("label", "", label);
          const typed = el("input");
          Object.assign(typed, { type: "number", step: "any", min: String(col.min), max: String(col.max) });
          // Out of the column's range, or past the other end, it stops there; empty, it's as it was
          typed.addEventListener("change", () => {
            const v = Number(typed.value);
            if (typed.value.trim() !== "" && Number.isFinite(v)) {
              const w = Math.max(col.min, Math.min(col.max, v));
              if (end === "lo") setRange(q, Math.min(w, q.hi), q.hi);
              else setRange(q, q.lo, Math.max(w, q.lo));
            }
            syncRange(true);
          });
          wrap.append(typed);
          range.append(wrap);
          return typed;
        };
        const fromBox = input("From", "lo"), toBox = input("To", "hi");
        box.append(top, hist, range);
        if (col.missing) box.append(el("p", "ec-note", `${plural(col.missing, col.of)} without a value, hidden while filtered`));

        // The range, at once, and the bars of what is shown, once it's redrawn
        function syncRange(typed) {
          const on = narrowed(q);
          out.textContent = `${say(col, q.lo)} \u2013 ${say(col, q.hi)}`;
          if (typed || tree.activeElement !== fromBox) fromBox.value = String(q.lo);
          if (typed || tree.activeElement !== toBox) toBox.value = String(q.hi);
          box.classList.toggle("ec-changed", on);
          reset.hidden = !on;
          const x0 = toX(q.lo, false), x1 = toX(q.hi, true);
          brush.setAttribute("x", x0);
          brush.setAttribute("width", Math.max(0, x1 - x0));
          ends[0].setAttribute("x1", x0);
          ends[0].setAttribute("x2", x0);
          ends[1].setAttribute("x1", x1);
          ends[1].setAttribute("x2", x1);
          for (const e of [brush, ...ends]) e.style.display = on ? "" : "none";
        }
        function syncBars() {
          const hide = { nodes: data.hidden, edges: styled.edgeHidden, members: styled.memberHidden }[col.of];
          const counts = new Float64Array(b.count);
          for (let i = 0; i < b.bin.length; i++) if (b.bin[i] !== 255 && !(hide && hide[i])) counts[b.bin[i]]++;
          inBars.forEach((r, k) => { r.setAttribute("y", 1 - height(counts[k])); r.setAttribute("height", height(counts[k])); });
        }
        function sync() {
          syncRange();
          syncBars();
        }
        return { box, chooser, syncRange, sync };
      }

      // The filters change here, and the drawing follows, by the frame while brushing
      let pending = 0;
      function changed(brushing) {
        tab.classList.toggle("ec-changed", filters.some(narrowed));
        if (!brushing) {
          cancelAnimationFrame(pending);
          pending = 0;
          relook();
        } else if (!pending) {
          pending = requestAnimationFrame(() => { pending = 0; relook(); });
        }
      }
      function setRange(q, lo, hi, brushing) {
        if (q.lo === lo && q.hi === hi) return;
        Object.assign(q, { lo, hi });
        views[filters.indexOf(q)].syncRange();
        changed(brushing);
      }
      function addFilter(k = unused()) {
        const col = columns[k];
        if (!col) return -1;
        const q = { col, lo: col.min, hi: col.max };
        filters.push(q);
        const v = view(q);
        views.push(v);
        boxes.append(v.box);
        v.sync();
        sync();
        return filters.length - 1;
      }
      function setColumn(index, k) {
        const q = filters[index], col = columns[k];
        if (!q || !col || q.col === col) return;
        const was = narrowed(q);
        Object.assign(q, { col, lo: col.min, hi: col.max });
        const v = view(q);
        views[index].box.replaceWith(v.box);
        views[index] = v;
        if (was) changed();
        else sync();
      }
      function removeFilter(index) {
        const q = filters[index];
        if (!q) return;
        const was = narrowed(q);
        filters.splice(index, 1);
        views.splice(index, 1)[0].box.remove();
        if (was) changed();
        else sync();
        (views[Math.min(index, views.length - 1)]?.chooser ?? adder).focus({ preventScroll: true });
      }
      adder.addEventListener("click", () => {
        const index = addFilter();
        views[index]?.chooser.focus();
      });
      // What is shown, after each redraw
      function sync() {
        const hide = data.hidden, edges = styled.edgeHidden, gone = styled.memberHidden;
        let a = n, c = m;
        if (hide) for (let i = 0; i < n; i++) a -= hide[i] ? 1 : 0;
        if (edges) for (let j = 0; j < m; j++) c -= edges[j];
        // And the members, where they can be filtered
        const counts = [[a, n, "nodes"], [c, m, "edges"]];
        if (members?.header.filters.length) {
          const k = members.header.members;
          counts.push([gone ? k - gone.reduce((s, h) => s + h, 0) : k, k, "members"]);
        }
        const all = counts.every(([x, of]) => x === of);
        const parts = counts.map(([x, of, what]) => (all ? plural(of, what) : `${x.toLocaleString("en-US")} of ${plural(of, what)}`));
        const list = parts.length < 3 ? parts.join(" and ") : `${parts.slice(0, -1).join(", ")} and ${parts.at(-1)}`;
        shown.textContent = `${all ? "All " : ""}${list} shown`;
        for (const v of views) v.sync();
        adder.hidden = unused() < 0;
        tab.classList.toggle("ec-changed", filters.some(narrowed));
      }
      addFilter(0);
      // Each filter's field made again, as the members' table comes from the levels' host
      function refresh() {
        binned.clear();
        views.forEach((v, index) => {
          const fresh = view(filters[index]);
          v.box.replaceWith(fresh.box);
          views[index] = fresh;
        });
        sync();
      }
      const controls = {
        list: () => filters.map((q) => ({ name: q.col.name, of: q.col.of, lo: q.lo, hi: q.hi })),
        add: (k) => addFilter(k),
        set(index, lo, hi) {
          const q = filters[index];
          if (!q) return;
          lo = Math.max(q.col.min, Math.min(q.col.max, lo));
          hi = Math.max(lo, Math.min(q.col.max, hi));
          setRange(q, lo, hi);
        },
        column: setColumn,
        remove: removeFilter,
        // The filters `[{ attr, of, range: [lo, hi] }]` in place of those there, in their
        // columns' ranges, each column once (`of` may be left out, for the nodes' column of the
        // name before the edges', and theirs before the members'); with none, the first column's
        // at its whole range
        replace(list) {
          for (const v of views) v.box.remove();
          filters.length = views.length = 0;
          for (const f of list) {
            const k = [f.of ?? "nodes", f.of ?? "edges", f.of ?? "members"]
              .map((of) => columns.findIndex((c) => c.name === f.attr && c.of === of)).find((i) => i >= 0);
            if (k === undefined || filters.some((q) => q.col === columns[k])) continue;
            const q = filters[addFilter(k)], col = q.col;
            const lo = Math.max(col.min, Math.min(col.max, Number(f.range?.[0] ?? col.min)));
            const hi = Math.max(lo, Math.min(col.max, Number(f.range?.[1] ?? col.max)));
            if (lo === lo && hi === hi) Object.assign(q, { lo, hi });
            views[views.length - 1].syncRange();
          }
          if (!filters.length) addFilter(0);
          changed();
        },
      };
      return { sync, refresh, controls };
    }

    // "Copy as code": the call, with the changed controls' arguments, the forces that differ from
    // `plot()`'s, the selection and the filters (the Filter tab's and the legend's), in the
    // parameters' order, on one line where it fits in 88 characters. The camera is left out, as it
    // moves all the time, but for "Capture view" (`withView`), and with it where the simulation
    // moved the nodes
    function code(withView = false) {
      const args = new Map(given);
      args.delete("view");
      if (withView) args.set("view", viewSource());
      const fs = [
        ...filters.filter(narrowed).map((q) => `{"attr": ${JSON.stringify(q.col.name)}, "of": "${q.col.of}", "range": (${q.lo}, ${q.hi})}`),
        ...keyFilters().map((f) => `{"attr": ${JSON.stringify(f.attr)}, "of": "${f.of}", "values": [${f.sources.join(", ")}]}`),
      ];
      if (fs.length) args.set("filters", `[${fs.join(", ")}]`);
      else args.delete("filters");
      // Those without a control, as with no groups to cluster by or "pieces", as they started;
      // and those left out as the plot's "pieces" leaves them out (its gravity)
      const usual = { ...FORCES, ...options.forces?.default };
      const forced = Object.keys(usual).flatMap((name) => {
        const v = byName[name]?.value ?? forcesAt[name] ?? usual[name];
        if (v === usual[name] || (name === "cluster_by" && (v ?? "") === "")) return [];
        return [`"${name}": ${typeof v === "string" ? JSON.stringify(v) : pyNumber(v)}`];
      });
      if (forced.length) args.set("forces", `{${forced.join(", ")}}`);
      else args.delete("forces");
      for (const c of list) {
        if (c.value === c.start || c.force) continue;
        const source = c.code ? c.code(c.value) : pyNumber(c.value);
        if (source === null) args.delete(c.name);
        else args.set(c.name, source);
      }
      // Switched into 3D, without what `plot()` takes in 2D alone: the circular layout or a
      // stored one (of pairs, as the plot was 2D), for the force layout, and overlap removal and
      // routing
      if (byName.dim.value === "3" && byName.dim.start === "2") {
        const kept = { layout: ['"force"', '"random"'], node_overlap: ['"auto"', '"allow"'], edge_routing: ['"auto"', '"straight"'] };
        for (const [name, ok] of Object.entries(kept)) if (args.has(name) && !ok.includes(args.get(name))) args.delete(name);
      }
      if (chosen.nodes.size || chosen.edges.size) {
        args.delete("highlight");
        args.delete("highlight_edges");
        const { ids, pairs } = chosenIds();
        if (ids.length) args.set("highlight", ids.length === 1 ? ids[0] : `{${ids.join(", ")}}`);
        if (pairs.length) args.set("highlight_edges", `[${pairs.map(([a, b]) => `(${a}, ${b})`).join(", ")}]`);
      }
      const rank = (name) => { const i = call.params.indexOf(name); return i < 0 ? Infinity : i; };
      const parts = [...args].sort((a, b) => rank(a[0]) - rank(b[0])).map(([k, v]) => `${k}=${v}`);
      const line = `g.plot(${parts.join(", ")})`;
      return line.length <= 88 ? line : `g.plot(\n${parts.map((p) => `    ${p},\n`).join("")})`;
    }
    const foot = el("div", "ec-panel-foot");
    const copy = el("button", "ec-copy", "Copy as code");
    copy.type = "button";
    const status = el("span", "ec-status");
    status.setAttribute("role", "status");
    const text = el("textarea", "ec-code");
    text.readOnly = true;
    text.hidden = true;
    text.setAttribute("aria-label", "The plot() call");
    copy.addEventListener("click", () => copyOut(code(), status));
    // A status for a while
    const saying = new Map();
    function say(where, message) {
      where.textContent = message;
      clearTimeout(saying.get(where));
      saying.set(where, setTimeout(() => { where.textContent = ""; }, 2500));
    }
    // Copies the code, saying so in `where` if given, or where the page doesn't allow it (as in
    // some notebooks' frames), puts it in the footer's box to copy from, with the panel open
    async function copyOut(source, where) {
      let done = false;
      try {
        await navigator.clipboard.writeText(source);
        done = true;
      } catch (_) {
        // In the box, then
      }
      text.value = source;
      text.hidden = done;
      if (!done) {
        setOpen(true);
        text.focus();
        text.select();
        try { done = document.execCommand("copy"); } catch (_) { done = false; }
      }
      if (!text.hidden) say(status, done ? "Copied" : "Copy the code from the box");
      else if (where) say(where, "Copied");
      return done;
    }
    // "Capture view": the code with the camera, from the button by the zoom buttons (or `C`), with
    // a message over the drawing, or from the View tab's. A press outside the panel closes it
    // where it covers the drawing, so the message shows
    async function capture(inTab = false) {
      const done = await copyOut(code(true), inTab ? camera.status : null);
      if (done && !inTab) flash("Copied the code with this view");
    }
    const movedNote = el("p", "ec-note", "Capture view's code keeps the nodes where they are");
    foot.append(copy, status, movedNote, text);
    panel.append(foot);
    root.append(panel);
    syncRun();

    // Opened by its button, closed by its own, by Esc, or in a small box by a click outside it
    let shownOpen = false;
    function setOpen(on) {
      if (shownOpen === on) return;
      shownOpen = on;
      root.classList.toggle("ec-panel-open", on);
      panelButton.setAttribute("aria-expanded", String(on));
      if (on) tabs[current].focus({ preventScroll: true });
      else if (panel.contains(tree.activeElement)) panelButton.focus({ preventScroll: true });
      if (!on) text.hidden = true;
      layout();
      syncCamera();
    }
    root.addEventListener("keydown", (e) => {
      if (e.key !== "Escape" || !shownOpen) return;
      e.stopPropagation();
      setOpen(false);
      panelButton.focus({ preventScroll: true });
    });
    document.addEventListener("pointerdown", (e) => {
      // What was pressed, in a shadow root too, where `e.target` is the root's host
      const at = e.composedPath()[0];
      if (shownOpen && !root.classList.contains("ec-docked") && !panel.contains(at) && !panelButton.contains(at)) setOpen(false);
    }, true);
    const panelControls = {
      values: () => Object.fromEntries(list.map((c) => [c.name, c.value])),
      set(name, value) { if (byName[name]) setValue(byName[name], value); },
      code,
      capture,
    };
    const syncFilters = () => filterPage?.sync();
    const refreshFilters = () => filterPage?.refresh();
    return {
      setOpen, isOpen: () => shownOpen, panelControls, restyle, syncFilters, refreshFilters, syncRun, filterControls: filterPage?.controls ?? null,
      capture, syncCamera,
    };
  }

  // The state that a host follows and sets (see `GraphElement`): the selection, as the nodes'
  // IDs and the edges' ends (numbers, or strings past 2^53); the view, the camera's center (in
  // the scene's units, the SVG's viewBox's) and its zoom, in 3D its target, zoom and turn (`z`,
  // `yaw` and `pitch` too), where the nodes are once they aren't where the layout put them (see
  // `kept`), and a summary's blocks open (`open`, see `openNames()`); and the filters narrowed.
  // A change is told as an "ec-change" event of `{ name, value }`, the view's and the filters'
  // once they have kept still for `SETTLE` ms, as a drag moves them by the frame. One set from
  // outside is told only where the viewer can't take it as given, as it holds what it holds then
  const asId = (s) => (Number.isSafeInteger(Number(s)) ? Number(s) : s);
  const state = {
    selection() {
      const { ids, pairs } = chosenIds();
      return { nodes: ids.map(asId), edges: pairs.map((p) => p.map(asId)) };
    },
    view() {
      const camera = space
        ? { x: cam.cx, y: cam.cy, z: cam.z, yaw: cam.yaw, pitch: cam.pitch, zoom: cam.zoom }
        : { x: cam.cx, y: cam.cy, zoom: cam.zoom };
      const paths = openNames();
      if (paths) camera.open = paths;
      if (!kept) return camera;
      const d = viewDigits();
      if (keptAs?.d !== d) keptAs = { d, ...nodePlaces(kept, d) };
      return { ...camera, positions: keptAs.positions, frame: keptAs.frame };
    },
    filters: () => [
      ...filters.filter(narrowed).map((q) => ({ attr: q.col.name, of: q.col.of, range: [q.lo, q.hi] })),
      ...keyFilters().map((f) => ({ attr: f.attr, of: f.of, values: f.values })),
    ],
  };
  let indexOf = null;
  const put = {
    // The nodes and edges of these IDs that the plot has; an undirected edge either way round
    selection(v) {
      if (!sel) return;
      indexOf ??= new Map(Array.from({ length: header.nodes }, (_, i) => [idOf(i), i]));
      const find = (id) => indexOf.get(String(id));
      const nodes = (v?.nodes ?? []).map(find).filter((i) => i !== undefined);
      const want = new Set();
      for (const [a, b] of v?.edges ?? []) {
        const s = find(a), t = find(b);
        if (s === undefined || t === undefined) continue;
        want.add(`${s} ${t}`);
        if (!header.directed) want.add(`${t} ${s}`);
      }
      const edges = [];
      if (want.size) for (let j = 0; j < header.edges; j++) if (want.has(`${at(data.src, j)} ${at(data.tgt, j)}`)) edges.push(j);
      choose(nodes, edges);
    },
    // Without a value, the view that fits the graph. A zoom is of the view's frame, where it
    // has one, as the nodes' positions are in it, and `open` opens a summary's blocks (see
    // `openTo()`)
    view(v) {
      cancelAnimationFrame(flight);
      const num = (x, was) => (Number.isFinite(Number(x)) && x !== null ? Number(x) : was);
      if (v?.positions && typeof v.positions === "object") placeNodes(v.positions);
      const u = (w, h) => Math.max(w / header.width, h / header.height);
      const f = Array.isArray(v?.frame) && v.frame.length === 4 ? v.frame.map(Number) : null;
      let scale = f && f.every(Number.isFinite) && f[2] > 0 && f[3] > 0 ? u(vw, vh) / u(f[2], f[3]) : 1;
      if (Math.abs(scale - 1) < 1e-6) scale = 1;
      if (!v) Object.assign(cam, homeView());
      else Object.assign(cam, { cx: num(v.x, cam.cx), cy: num(v.y, cam.cy), zoom: Math.min(zoomMax(), Math.max(ZOOM_MIN, num(v.zoom, cam.zoom / scale) * scale)) });
      // In 3D, the yaw from -180 to 180 and the pitch at most 90 either way, as `plot()` has them
      if (v && space) {
        Object.assign(cam, { z: num(v.z, cam.z), yaw: wrapYaw(num(v.yaw, cam.yaw)), pitch: Math.min(90, Math.max(-90, num(v.pitch, cam.pitch))) });
      }
      if (v?.open !== undefined) openTo(v.open ?? []);
      redraw();
    },
    // The Filter tab's ranges and the legend's values
    filters(v) {
      const list = Array.isArray(v) ? v : [];
      filterControls?.replace(list.filter((f) => f && f.values === undefined));
      setKeyFilters(list.filter((f) => f && Array.isArray(f.values)));
      relook();
    },
  };
  // The nodes at `positions` (by their IDs, as the view has them, and in 3D with z), unless they
  // are where the state has them, to the tenth of a pixel it writes them to; the simulation
  // stopped, to start from there when it runs again, and "Restore positions" puts them where the
  // payload has them
  function placeNodes(positions) {
    indexOf ??= new Map(Array.from({ length: header.nodes }, (_, i) => [idOf(i), i]));
    const n = header.nodes, col = (c) => Float32Array.from({ length: n }, (_, i) => at(c, i));
    const now = kept ?? data, axes = space ? ["x", "y", "z"] : ["x", "y"];
    const near = (keptAs && kept ? 0.5 * 10 ** -keptAs.d : 0) + 1e-5 * Math.max(Math.abs(vx), Math.abs(vy), vw, vh);
    const given = [];
    for (const [id, p] of Object.entries(positions)) {
      const i = indexOf.get(String(id));
      if (i === undefined || !Array.isArray(p) || p.length !== axes.length) continue;
      const q = p.map(Number);
      if (q.every(Number.isFinite)) given.push([i, q]);
    }
    if (given.every(([i, q]) => axes.every((a, k) => Math.abs(q[k] - at(now[a], i)) <= near))) return;
    const cols = axes.map((a) => col(data[a]));
    for (const [i, q] of given) cols.forEach((c, k) => { c[i] = q[k]; });
    sim.engine?.stop();
    cancelAnimationFrame(sim.frame);
    sim.start ??= { x: data.x, y: data.y, z: data.z };
    Object.assign(sim, { engine: null, frame: 0, busy: false, drag: null, moved: true, ticks: 0, alpha: 0 });
    axes.forEach((a, k) => { data[a] = cols[k]; });
    r.update(axes);
    repick();
    setStatus("off");
    keepNodes(false);
  }
  function report(name, later) {
    clearTimeout(settling[name]);
    if (later) {
      settling[name] = setTimeout(() => report(name), SETTLE);
      return;
    }
    const value = state[name](), text = JSON.stringify(value);
    if (text === told[name]) return;
    told[name] = text;
    root.dispatchEvent(new CustomEvent("ec-change", { bubbles: true, detail: { name, value } }));
  }
  // The view and the filters that `plot()` was given, and the nodes where it placed them
  if (placedGiven) keepNodes(false);
  if (options.state?.view) put.view(options.state.view);
  if (options.state?.filters?.length) put.filters(options.state.filters);
  for (const name in state) told[name] = JSON.stringify(state[name]());
  // In 3D, the camera turning about the vertical by `options.spin` degrees a second (see
  // `plot(spin=)`), but not while a mouse is over the plot or the plot is out of sight, until it
  // is pressed or given a key, and not where motion is reduced
  if (options.spin && space && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
    let turning = 0, last = 0, over = false, seen = false, done = false;
    const step = (now) => {
      turning = 0;
      if (done || over || !seen || !space) return;
      if (last) cam.yaw = wrapYaw(cam.yaw + (options.spin * Math.min(now - last, 50)) / 1000);
      last = now;
      redraw();
      turning = requestAnimationFrame(step);
    };
    const go = () => {
      if (turning || done) return;
      last = 0;
      turning = requestAnimationFrame(step);
    };
    const stop = () => {
      done = true;
      cancelAnimationFrame(turning);
    };
    root.addEventListener("pointerdown", stop, { capture: true });
    root.addEventListener("keydown", stop, { capture: true });
    root.addEventListener("pointerenter", (e) => { if (e.pointerType !== "touch") over = true; });
    root.addEventListener("pointerleave", () => {
      over = false;
      go();
    });
    new IntersectionObserver(([e]) => {
      seen = e.isIntersecting;
      go();
    }).observe(root);
  }
  const known = (name) => {
    if (!Object.hasOwn(state, name)) throw new Error(`No state ${name}; there are ${Object.keys(state).join(", ")}`);
    return name;
  };

  // For a player (see `player()`): its frame's columns, which stand for the payload's own; colors
  // added to the table, in each theme, given as RGBA from 0 to 1, the first one's index back; and
  // the tooltip shown again, for a frame that changes what it says
  function setLook(cols) {
    Object.assign(orig, cols);
    relook();
  }
  function addColors(light, dark) {
    const first = header.colors.light.length;
    header.colors.light.push(...light);
    header.colors.dark.push(...dark);
    shown = null;
    applyTheme();
    redraw();
    return first;
  }
  function retip() {
    filled = null;
    if (pointer) hover();
  }

  return {
    camera: cam, redraw, reset, renderer: r, data, labels: words, controls: { ...panelControls, open: setOpen },
    player: { setLook, addColors, retip, hooks, idOf, edgeRow },
    selection: { nodes: () => [...chosen.nodes], edges: () => [...chosen.edges], choose, clickAt, setLasso },
    legend: { off: () => [...off], toggle: toggleKey },
    filters: filterControls,
    search,
    flyTo,
    levels,
    // A summary's blocks open, and the scene drawn with them (null with none)
    opening: { opened, pinned, shut, scene: () => scene, openAt },
    layout: {
      run: (alpha) => runSim(alpha),
      pause: pauseSim,
      restore: restoreSim,
      state: () => ({ status: sim.status, alpha: sim.alpha, ticks: sim.ticks, local: sim.engine?.local ?? null, moved: sim.moved, dim: space ? 3 : 2 }),
    },
    state: {
      get: (name) => state[known(name)](),
      set(name, value) {
        told[known(name)] = JSON.stringify(value);
        put[name](value);
        report(name);
      },
    },
  };
}

// Whether two values of the legend's groups are one, as Python's groups take them, 1 and true alike
const sameValue = (a, b) => a === b || (a !== null && b !== null && typeof a !== "string" && typeof b !== "string" && Number(a) === Number(b));
// The forces of `plot()`'s force layout (`PLOT_FORCES` in `svg_renderer.py`), where the options
// don't have them
const FORCES = { gravity: 0.05, repulsion: 1, link_strength: 1, link_distance: 10, friction: 0.85, collision: 0,
  cluster_by: null, cluster_strength: 0.1, pieces: "apart" };
// A value as it reads in Python
const show = (v) => String(Math.round(v * 100) / 100);
const pyNumber = (v) => (/[.e]/.test(String(v)) ? String(v) : `${v}.0`);
// A column as a number or none, or a copy, as a view of the payload posted to a worker would
// take the whole payload with it
const cloned = (col) => (col === null || typeof col === "number" ? col : col.slice());

// How many edges a frame draws, sized by how long the frames that drew them took, in ms
// (`frame(dt)`, which gives the budget). The frames are taken `WINDOW` at a time, or as many as
// take `SPAN` ms, as the browser runs a few ahead of the GPU and their times come unevenly, and
// the first `SKIP` after a change are left out, as they were begun before it (unless as slow as
// a window). A window whose frames take past one and a half of the display's frame on average
// brings the budget down to the share that would fit (by a quarter at least, and at most to a
// quarter). One within a tenth over it brings it up by a quarter, or `wait` such windows in a row
// do, which doubles (up to `CALM`) each time a step up didn't keep up, so as not to try again
// soon what didn't. The display's frame is the shortest window's, and at most 60 Hz's, as a GPU
// that is slow from the first frame would otherwise set it. From `start`, between `least` and
// `most`
function frameBudget(start, least, most) {
  const WINDOW = 8, SPAN = 100, SKIP = 2, CALM = 64;
  least = Math.min(least, most);
  let budget = Math.max(least, Math.min(start, most)), tick = 1000 / 60;
  let sum = 0, count = 0, skip = 0, fast = 0, wait = 1, grew = false;
  const change = (to) => {
    budget = to;
    sum = count = fast = 0;
    skip = SKIP;
  };
  return {
    get value() { return budget; },
    frame(dt) {
      if (skip > 0 && dt < SPAN) {
        skip--;
        return budget;
      }
      skip = 0;
      sum += dt;
      if (++count < WINDOW && sum < SPAN) return budget;
      const mean = sum / count;
      sum = count = 0;
      tick = Math.min(tick, mean);
      if (mean > 1.5 * tick) {
        if (grew) wait = Math.min(CALM, Math.max(2, 2 * wait));
        grew = false;
        if (budget > least) change(Math.max(least, Math.round(budget * Math.max(0.25, Math.min(0.75, tick / mean)))));
      } else if (mean > 1.1 * tick) {
        fast = 0;
      } else if (++fast >= wait && budget < most) {
        change(Math.min(most, Math.round(budget * 1.25)));
        grew = true;
      }
      return budget;
    },
  };
}

// The numbers below m in a random (but fixed) order; `shuffling()` puts them in it a slice at a
// time
function shuffled(m) {
  const steps = shuffling(m);
  for (;;) {
    const { done, value } = steps.next();
    if (done) return value;
  }
}
function* shuffling(m) {
  const perm = new Uint32Array(m);
  for (let i = 0; i < m; i++) perm[i] = i;
  let s = 0x9e3779b9;
  for (let i = m - 1; i > 0; i--) {
    if (i % (16 * SLICE_WORK) === 0) yield;
    s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
    const j = (s >>> 0) % (i + 1);
    const t = perm[i]; perm[i] = perm[j]; perm[j] = t;
  }
  return perm;
}

// What the steps `steps` make, made at once
function finished(steps) {
  for (;;) {
    const { done, value } = steps.next();
    if (done) return value;
  }
}

// Steps that more than one may wait for: each `wait()` (steps too) takes `steps` on from where
// they are, and gives what they make
function sharedSteps(steps) {
  let done = false, value;
  return function* wait() {
    while (!done) {
      const step = steps.next();
      if (step.done) [done, value] = [true, step.value];
      else yield;
    }
    return value;
  };
}

// The typed array `a` sorted in place, by `cmp` or as numbers, a slice at a time: in runs of
// `SLICE_WORK`, each sorted at once, then merged two by two, `SLICE_WORK` items a step. As
// `a.sort(cmp)` sorts it where `cmp` ties no two
function* sorting(a, cmp) {
  const n = a.length, less = cmp ?? ((x, y) => x - y);
  for (let i = 0; i < n; i += SLICE_WORK) {
    a.subarray(i, Math.min(n, i + SLICE_WORK)).sort(cmp);
    yield;
  }
  let from = a, to = new a.constructor(n), work = 0;
  for (let w = SLICE_WORK; w < n; w *= 2) {
    for (let lo = 0; lo < n; lo += 2 * w) {
      const mid = Math.min(n, lo + w), hi = Math.min(n, lo + 2 * w);
      for (let i = lo, j = mid, k = lo; k < hi; k++) {
        to[k] = j >= hi || (i < mid && less(from[i], from[j]) <= 0) ? from[i++] : from[j++];
        if (++work % SLICE_WORK === 0) yield;
      }
    }
    [from, to] = [to, from];
  }
  if (from !== a) a.set(from);
  return a;
}

// The edges in a random (but fixed) order, so that the first k of them are a fair share. Gives
// the order, each edge's place in the scene's drawing order
function shuffleEdges(data) {
  const m = data.header.edges;
  const perm = shuffled(m);
  const filters = (data.header.filters ?? []).filter((f) => f.of === "edges").map((f) => f.column);
  for (const name of ["src", "tgt", "color", "width", "opacity", "bow", "loop_size", "level", "base_width", "base_color", "edge_key", ...filters]) {
    const col = data[name];
    if (col === null || typeof col === "number") continue;
    const out = new col.constructor(m);
    for (let i = 0; i < m; i++) out[i] = col[perm[i]];
    data[name] = out;
  }
  return perm;
}

// A grid of `cols` by `rows` cells over `frame`, of the `count` items that `visit(i, add)` puts
// in the cells that `add(x0, y0, x1, y1)` boxes cover (points outside the frame are in its edge
// cells). Gives `each(x0, y0, x1, y1, f)`, which calls `f` on the items of the cells a box
// covers, once for each time an item was added to one. Made in steps of `SLICE_WORK` items
function* grid(frame, cols, rows, count, visit) {
  const [fx, fy, fw, fh] = frame;
  const cw = fw / cols || 1, ch = fh / rows || 1;
  const ix = (x) => Math.min(cols - 1, Math.max(0, Math.floor((x - fx) / cw)));
  const iy = (y) => Math.min(rows - 1, Math.max(0, Math.floor((y - fy) / ch)));
  const cells = cols * rows;
  // The cells' lists follow one another in `items`, cell k's from `start[k]`: counted, then filled
  const start = new Uint32Array(cells + 1);
  let items = null, fill = null, item = 0;
  const add = (x0, y0, x1, y1) => {
    const a = ix(x0), b = ix(x1), c = iy(y0), d = iy(y1);
    for (let y = c; y <= d; y++) {
      for (let x = a; x <= b; x++) {
        const k = y * cols + x;
        if (items) items[fill[k]++] = item;
        else start[k + 1]++;
      }
    }
  };
  for (item = 0; item < count; item++) {
    visit(item, add);
    if ((item + 1) % SLICE_WORK === 0) yield;
  }
  for (let k = 0; k < cells; k++) start[k + 1] += start[k];
  fill = start.slice(0, cells);
  items = new Uint32Array(start[cells]);
  for (item = 0; item < count; item++) {
    visit(item, add);
    if ((item + 1) % SLICE_WORK === 0) yield;
  }
  return (x0, y0, x1, y1, f) => {
    const a = ix(x0), b = ix(x1), c = iy(y0), d = iy(y1);
    for (let y = c; y <= d; y++) {
      for (let x = a; x <= b; x++) {
        const k = y * cols + x;
        for (let p = start[k]; p < start[k + 1]; p++) f(items[p]);
      }
    }
  };
}

// What is drawn at a point. `pick(x, y, v)` gives the node or the edge drawn nearest the scene
// point (x, y), as `{ node: i }` or `{ edge: j }` (j in the drawing order), if one is within
// `HIT` pixels of it, or null. A node drawn over the point comes first, the one on top if
// several are. `v` holds the pixels per unit of the scene (`px`), of node radius (`radius`) and
// of edge width (`unit`), and the thinnest line drawn (`thin`, the smallest node is half as
// wide), all in CSS pixels.
//
// It looks in grids over the scene, built when first wanted, or beforehand by the steps
// `pick.made()`: of the nodes' centers, and of the edges' curves, in straight pieces about as
// long as a cell is wide. Curves are taken in `segments` pieces, as the shader draws them, and
// self-loops, which grow with the nodes as the view zooms, in `LOOP_PIECES`, each in the box of
// the largest it's drawn. Nodes hidden and edges
// drawn without opacity aren't picked. `pick.refresh()` takes in new colors, widths, opacities
// and drawing order of the nodes, which don't move anything in the grids. The grids are over
// `frame`, the scene's, or where the simulation has moved the nodes, the box they are in. With
// `clip` (in 3D, for what the camera sees, drawn at zoom 1), they hold only what is drawn in
// `frame`, the edges cut to it, and the self-loops as drawn
const LOOP_PIECES = 16;
function picker(data, segments, frame = data.header.viewbox, clip = false) {
  const { header } = data;
  const n = header.nodes, m = header.edges;
  const [fx, fy, vw, vh] = frame;
  const pts = new Float64Array(2 * (Math.max(segments, LOOP_PIECES) + 1));
  // Edge j's curve, into `pts`, with its node's radius `f` times the scene's for a self-loop; the
  // pieces it's in, 0 for one that isn't drawn
  function curve(j, f) {
    const s = at(data.src, j), t = at(data.tgt, j);
    const sx = at(data.x, s), sy = at(data.y, s), tx = at(data.x, t), ty = at(data.y, t);
    if (s === t) {
      const q = loopPoints(sx, sy, at(data.r, s) * f, at(data.loop_size, j));
      const half = LOOP_PIECES / 2;
      for (let h = 0; h < 2; h++) {
        for (let k = 0; k <= half; k++) {
          const u = k / half, a = (1 - u) ** 3, b = 3 * u * (1 - u) ** 2, c = 3 * u * u * (1 - u), d = u ** 3;
          for (let e = 0; e < 2; e++) {
            const o = 6 * h + e;
            pts[2 * (h * half + k) + e] = a * q[o] + b * q[o + 2] + c * q[o + 4] + d * q[o + 6];
          }
        }
      }
      return LOOP_PIECES;
    }
    const bow = at(data.bow, j);
    const cx = (sx + tx) / 2 - (ty - sy) * bow, cy = (sy + ty) / 2 + (tx - sx) * bow;
    for (let k = 0; k <= segments; k++) {
      const u = k / segments, a = (1 - u) * (1 - u), b = 2 * u * (1 - u), c = u * u;
      pts[2 * k] = a * sx + b * cx + c * tx;
      pts[2 * k + 1] = a * sy + b * cy + c * ty;
    }
    return segments;
  }
  // The share of the piece from (x0, y0) to (x1, y1) that is in the frame, from `cut[0]` to
  // `cut[1]` of its length; false for none
  const cut = [0, 1];
  function within(x0, y0, x1, y1) {
    [cut[0], cut[1]] = [0, 1];
    const edge = (p, q) => {
      if (p === 0) return q >= 0;
      const t = q / p;
      if (p < 0) cut[0] = Math.max(cut[0], t);
      else cut[1] = Math.min(cut[1], t);
      return cut[0] <= cut[1];
    };
    const dx = x1 - x0, dy = y1 - y0;
    return edge(-dx, x0 - fx) && edge(dx, fx + vw - x0) && edge(-dy, y0 - fy) && edge(dy, fy + vh - y0);
  }
  const outside = (x0, y0, x1, y1) => x1 < fx || x0 > fx + vw || y1 < fy || y0 > fy + vh;
  const side = (size) => [
    Math.max(1, Math.min(1024, Math.ceil(vw / size))),
    Math.max(1, Math.min(1024, Math.ceil(vh / size))),
  ];

  let nodes = null, rank = null, rmax = 0;
  function ranks() {
    rank = new Uint32Array(n);
    for (let j = 0; j < (data.order ? data.order.length : n); j++) rank[data.order ? data.order[j] : j] = j;
  }
  function* nodeGrid() {
    ranks();
    for (let i = 0; i < n; i++) rmax = Math.max(rmax, at(data.r, i));
    yield;
    // A few nodes to a cell
    const [cols, rows] = side(1.5 * Math.sqrt((vw * vh) / Math.max(n, 1)));
    nodes = yield* grid(frame, cols, rows, n, (i, add) => {
      const x = at(data.x, i), y = at(data.y, i), r = at(data.r, i);
      if (clip && (at(data.hidden, i) > 0 || outside(x - r, y - r, x + r, y + r))) return;
      add(x, y, x, y);
    });
  }

  let edges = null, seen = null, stamp = 0, wmax = 0;
  function widest() {
    wmax = 0;
    for (let j = 0; j < m; j++) wmax = Math.max(wmax, at(data.width, j));
  }
  function* edgeGrid() {
    // Cells about as wide as half the average edge is long, so that an edge is in a few
    let length = 0, counted = 0;
    widest();
    const drawn = (j) => !clip || at(data.opacity, j) > 0;
    for (let j = 0; j < m; j++) {
      if ((j + 1) % SLICE_WORK === 0) yield;
      if (at(data.src, j) === at(data.tgt, j) || !drawn(j)) continue;
      const count = curve(j);
      let part = 0;
      for (let k = 0; k < count; k++) {
        const x0 = pts[2 * k], y0 = pts[2 * k + 1], x1 = pts[2 * k + 2], y1 = pts[2 * k + 3];
        if (!clip || within(x0, y0, x1, y1)) part += Math.hypot(x1 - x0, y1 - y0) * (clip ? cut[1] - cut[0] : 1);
      }
      length += part;
      counted += !clip || part > 0;
    }
    const size = Math.max(length / (2 * Math.max(counted, 1)), Math.sqrt(vw * vh) / 1024);
    const [cols, rows] = side(size);
    const cell = Math.min(vw / cols, vh / rows) || 1;
    // The smallest zoom draws the nodes the largest, twice the scene's radii
    const largest = clip ? 1 : 1 / Math.sqrt(ZOOM_MIN);
    edges = yield* grid(frame, cols, rows, m, (j, add) => {
      const s = at(data.src, j);
      if (!drawn(j)) return;
      if (s === at(data.tgt, j)) {
        if (!curve(j, largest)) return;
        const xs = pts.filter((_, k) => k % 2 === 0), ys = pts.filter((_, k) => k % 2 === 1);
        const box = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(at(data.y, s), ...ys)];
        if (!clip || !outside(...box)) add(...box);
        return;
      }
      const count = curve(j);
      for (let k = 0; k < count; k++) {
        let x0 = pts[2 * k], y0 = pts[2 * k + 1], x1 = pts[2 * k + 2], y1 = pts[2 * k + 3];
        if (clip) {
          if (!within(x0, y0, x1, y1)) continue;
          const dx = x1 - x0, dy = y1 - y0;
          [x0, y0, x1, y1] = [x0 + dx * cut[0], y0 + dy * cut[0], x0 + dx * cut[1], y0 + dy * cut[1]];
        }
        const parts = Math.max(1, Math.ceil(Math.hypot(x1 - x0, y1 - y0) / cell));
        for (let p = 0; p < parts; p++) {
          const a = p / parts, b = (p + 1) / parts;
          const ax = x0 + (x1 - x0) * a, ay = y0 + (y1 - y0) * a;
          const bx = x0 + (x1 - x0) * b, by = y0 + (y1 - y0) * b;
          add(Math.min(ax, bx), Math.min(ay, by), Math.max(ax, bx), Math.max(ay, by));
        }
      }
    });
    seen = new Uint32Array(m);
  }

  // The distance from (x, y) to the curve in `pts`, in `count` pieces
  function distance(x, y, count) {
    let best = Infinity;
    for (let k = 0; k < count; k++) {
      const x0 = pts[2 * k], y0 = pts[2 * k + 1];
      const dx = pts[2 * k + 2] - x0, dy = pts[2 * k + 3] - y0;
      const len = dx * dx + dy * dy;
      const u = len > 0 ? Math.min(1, Math.max(0, ((x - x0) * dx + (y - y0) * dy) / len)) : 0;
      best = Math.min(best, Math.hypot(x - x0 - u * dx, y - y0 - u * dy));
    }
    return best;
  }

  // The grids made at once, or (`pick.made()`) a slice at a time
  const nodesMade = sharedSteps(nodeGrid()), edgesMade = sharedSteps(edgeGrid());
  function pick(x, y, v) {
    if (!nodes) finished(nodesMade());
    // How far outside its disc the point is, in pixels, for the nodes near it
    let node = -1, gap = Infinity, over = -1;
    let reach = (Math.max(rmax * v.radius, v.thin / 2) + HIT) / v.px;
    nodes(x - reach, y - reach, x + reach, y + reach, (i) => {
      if (at(data.hidden, i) > 0) return;
      const d = Math.hypot(at(data.x, i) - x, at(data.y, i) - y) * v.px - Math.max(at(data.r, i) * v.radius, v.thin / 2);
      if (d <= 0 && (over < 0 || rank[i] > rank[over])) over = i;
      if (d < gap) [node, gap] = [i, d];
    });
    if (over >= 0) return { node: over };
    if (!edges) finished(edgesMade());
    // And outside its stroke, for the edges, each looked at once
    let edge = -1, egap = Infinity;
    stamp = stamp === 0xffffffff ? 1 : stamp + 1;
    if (stamp === 1) seen.fill(0);
    reach = (Math.max(wmax * v.unit, v.thin) / 2 + HIT) / v.px;
    edges(x - reach, y - reach, x + reach, y + reach, (j) => {
      if (seen[j] === stamp) return;
      seen[j] = stamp;
      if (at(data.opacity, j) <= 0) return;
      const count = curve(j, v.radius / v.px);
      if (!count) return;
      const d = distance(x, y, count) * v.px - Math.max(at(data.width, j) * v.unit, v.thin) / 2;
      if (d < egap) [edge, egap] = [j, d];
    });
    if (Math.min(gap, egap) > HIT) return null;
    return gap <= egap ? { node } : { edge };
  }
  pick.refresh = () => {
    if (nodes) ranks();
    if (edges) widest();
  };
  pick.made = function* () {
    yield* nodesMade();
    yield* edgesMade();
  };
  return pick;
}

// The Layout tab's force layout, by the model that the Rust layout shares (see `multilevel.rs`):
// d3's forces, under Cosmograph's names, in two dimensions or three, in the units of the force
// layout that placed the nodes, or where none did, units where their mean spacing starts at the
// default `link_distance`, 10, about the frame's center (and 0 in depth). Each tick, with the heat
// `alpha`:
//
// - links pull or push each edge's ends toward `link_distance` apart, by `link_strength` over the
//   lesser of their degrees, the one of more degree moving less (self-loops have no part)
// - every node pushes every other away by `repulsion` over the distance, by Barnes-Hut, on a
//   quadtree, or an octree in 3D
// - `gravity` pulls each one toward the center, by a tenth of it (`GRAVITY`) times the distance,
//   and `cluster_strength` (with `cluster`) toward the center of its group of `cluster_by`, the
//   payload's "cluster" column
// - `collision` (0 for none, and not scaled by the heat) pushes apart nodes that overlap,
//   larger ones moving less
// - then each keeps `friction` of its velocity, and moves by it, or is where it is pinned
//
// The heat moves toward its target (0, or `DRAG_HEAT` while a node is dragged) by `DECAY` a tick,
// and below `ALPHA_MIN` with a target of 0, the layout has settled and stops. All of it is in
// 64-bit floats, with a seeded jiggle for nodes on the same point, so that it runs alike in a
// worker or here. It refers to nothing outside itself, as a worker runs it from its source.
//
// `init` has the counts, the frame, the nodes' positions (`z` too in 3D, else null) and radii (in
// the scene's units), the edges' ends, the nodes' groups (0 for none) and their count, the forces,
// the starting heat and the layout's `unit` (null for none). It gives `set(forces)`, `heat(alpha)`
// (up to it), `hold(on)` (the drag's heat as the target), `pin(i, x, y, z)` (or `pin(i, null)`,
// to let go), `place(x, y, z)` and `size(r)`, and `step(ticks)`, which gives the positions as
// `{ x, y, z, alpha, settled }`, in the scene's units, z null in 2D
function simulation(init) {
  const GRAVITY = 0.1, THETA2 = 0.81, DIST_MIN2 = 1, DEPTH = 40;
  const DECAY = 1 - Math.pow(0.001, 1 / 300), ALPHA_MIN = 0.001, DRAG_HEAT = 0.3;
  const { n, m } = init;
  const three = init.z != null;
  const val = (col, i) => (typeof col === "number" ? col : col[i]);
  const f = { gravity: 0.25, repulsion: 1, link_strength: 1, link_distance: 10, friction: 0.85,
    collision: 0, cluster: false, cluster_strength: 0.1, ...init.forces };
  let alpha = init.alpha, target = 0;
  let seed = 1;
  const jiggle = () => ((seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296 - 0.5) * 1e-6;

  // The scale, about the frame's center: that of the force layout that placed the nodes, `unit`
  // of the scene's to one of its own, or else 10 over the nodes' mean spacing, the square root
  // of the area of their box in x and y (or else the frame's) over their count, or in 3D that
  // root over the cube root of their count. The cube root is Newton's from the power of 2 at or
  // above it, in arithmetic that rounds alike everywhere, as `Math.cbrt` needn't
  const [fx0, fy0, fw, fh] = init.frame;
  const ox = fx0 + fw / 2, oy = fy0 + fh / 2;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (let i = 0; i < n; i++) {
    x0 = Math.min(x0, init.x[i]);
    y0 = Math.min(y0, init.y[i]);
    x1 = Math.max(x1, init.x[i]);
    y1 = Math.max(y1, init.y[i]);
  }
  const area = (x1 - x0) * (y1 - y0) > 0 ? (x1 - x0) * (y1 - y0) : fw * fh;
  const nodes = Math.max(n, 1);
  let root = 1;
  while (root * root * root < nodes) root *= 2;
  for (let k = 0; k < 8; k++) root = (2 * root + nodes / (root * root)) / 3;
  const spacing = three ? Math.sqrt(area) / root : Math.sqrt(area / nodes);
  const scale = init.unit > 0 ? 1 / init.unit : 10 / (spacing || 1);
  // The edges but self-loops
  const ls = [], lt = [];
  for (let j = 0; j < m; j++) {
    const s = val(init.src, j), t = val(init.tgt, j);
    if (s === t) continue;
    ls.push(s);
    lt.push(t);
  }
  const k = ls.length;
  const degree = new Float64Array(n);
  for (let j = 0; j < k; j++) {
    degree[ls[j]]++;
    degree[lt[j]]++;
  }
  const bias = new Float64Array(k), weight = new Float64Array(k);
  for (let j = 0; j < k; j++) {
    const a = degree[ls[j]], b = degree[lt[j]];
    bias[j] = a / (a + b);
    weight[j] = 1 / Math.min(a, b);
  }

  // Each axis's positions and velocities, z's empty in 2D, as are all that z has below
  const nz = three ? n : 0;
  const px = new Float64Array(n), py = new Float64Array(n), vx = new Float64Array(n), vy = new Float64Array(n);
  const pz = new Float64Array(nz), vz = new Float64Array(nz);
  const pinX = new Float64Array(n).fill(NaN), pinY = new Float64Array(n).fill(NaN), pinZ = new Float64Array(nz);
  const radius = new Float64Array(n);
  function place(x, y, z) {
    for (let i = 0; i < n; i++) {
      px[i] = (x[i] - ox) * scale;
      py[i] = (y[i] - oy) * scale;
    }
    vx.fill(0);
    vy.fill(0);
    for (let i = 0; i < nz; i++) pz[i] = z[i] * scale;
    vz.fill(0);
  }
  function size(r) {
    for (let i = 0; i < n; i++) radius[i] = val(r, i) * scale;
  }
  place(init.x, init.y, init.z);
  size(init.r);
  const groups = init.groups, cluster = init.cluster;
  const sumX = new Float64Array(groups + 1), sumY = new Float64Array(groups + 1), count = new Float64Array(groups + 1);
  const sumZ = new Float64Array(three ? groups + 1 : 0);

  function links() {
    const strength = f.link_strength, distance = f.link_distance;
    if (!strength) return;
    for (let j = 0; j < k; j++) {
      const s = ls[j], t = lt[j];
      let x = px[t] + vx[t] - px[s] - vx[s], y = py[t] + vy[t] - py[s] - vy[s], z = 0;
      if (x === 0) x = jiggle();
      if (y === 0) y = jiggle();
      if (three) {
        z = pz[t] + vz[t] - pz[s] - vz[s];
        if (z === 0) z = jiggle();
      }
      let l = Math.sqrt(three ? x * x + y * y + z * z : x * x + y * y);
      l = ((l - distance) / l) * alpha * strength * weight[j];
      x *= l;
      y *= l;
      const b = bias[j];
      vx[t] -= x * b;
      vy[t] -= y * b;
      vx[s] += x * (1 - b);
      vy[s] += y * (1 - b);
      if (three) {
        z *= l;
        vz[t] -= z * b;
        vz[s] += z * (1 - b);
      }
    }
  }

  // The quadtree (an octree in 3D), made again each tick, its cells in arrays: cell c covers the
  // square (or cube) of side `side[c]` from (`cornerX[c]`, `cornerY[c]`, `cornerZ[c]`), its
  // `K` children (0 for none, the root being cell 0) are `kids[Kc]` on, by the bits of x, y and
  // z, and a leaf's nodes are a chain from `first[c]` (-1 for none, -2 for a cell with children)
  // through `next`. Nodes on one point, or past `DEPTH`, share a leaf
  const K = three ? 8 : 4, PF = three ? 5 : 4, PI = K + 1;
  let cap = 0, cells = 0;
  let kids, first, side, cornerX, cornerY, cornerZ, parent, mass, massX, massY, massZ, packF, packI;
  const next = new Int32Array(n), order = Int32Array.from({ length: n }, (_, i) => i);
  const sortX = new Float64Array(n), sortY = new Float64Array(n), sortZ = new Float64Array(nz);
  const stack = new Int32Array(K * DEPTH + 8);
  function room(need) {
    if (need <= cap) return;
    const was = cap;
    cap = Math.max(need, 2 * cap, 64);
    const keep = (old, A, per) => {
      const a = new A(cap * per);
      if (old) a.set(old.subarray(0, was * per));
      return a;
    };
    kids = keep(kids, Int32Array, K);
    first = keep(first, Int32Array, 1);
    side = keep(side, Float64Array, 1);
    cornerX = keep(cornerX, Float64Array, 1);
    cornerY = keep(cornerY, Float64Array, 1);
    cornerZ = keep(cornerZ, Float64Array, three ? 1 : 0);
    parent = keep(parent, Int32Array, 1);
    mass = keep(mass, Float64Array, 1);
    massX = keep(massX, Float64Array, 1);
    massY = keep(massY, Float64Array, 1);
    massZ = keep(massZ, Float64Array, three ? 1 : 0);
    packF = new Float64Array(cap * PF);
    packI = new Int32Array(cap * PI);
  }
  function cell(p, q) {
    room(cells + 1);
    const c = cells++, h = side[p] / 2;
    side[c] = h;
    cornerX[c] = cornerX[p] + (q & 1 ? h : 0);
    cornerY[c] = cornerY[p] + (q & 2 ? h : 0);
    if (three) cornerZ[c] = cornerZ[p] + (q & 4 ? h : 0);
    parent[c] = p;
    kids.fill(0, K * c, K * c + K);
    kids[K * p + q] = c;
    return c;
  }
  const quadrant = (c, i) => (px[i] >= cornerX[c] + side[c] / 2 ? 1 : 0) | (py[i] >= cornerY[c] + side[c] / 2 ? 2 : 0)
    | (three && pz[i] >= cornerZ[c] + side[c] / 2 ? 4 : 0);
  function insert(i) {
    let c = 0, depth = 0;
    for (;;) {
      if (first[c] === -2) {
        const q = quadrant(c, i), kid = kids[K * c + q];
        if (!kid) {
          first[cell(c, q)] = i;
          next[i] = -1;
          return;
        }
        c = kid;
        depth++;
      } else if (first[c] === -1) {
        first[c] = i;
        next[i] = -1;
        return;
      } else {
        const j = first[c];
        if ((px[j] === px[i] && py[j] === py[i] && (!three || pz[j] === pz[i])) || depth >= DEPTH) {
          next[i] = next[j];
          next[j] = i;
          return;
        }
        // The leaf splits, its chain going down whole
        first[c] = -2;
        first[cell(c, quadrant(c, j))] = j;
      }
    }
  }
  function tree() {
    let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    for (let i = 0; i < n; i++) {
      x0 = Math.min(x0, px[i]);
      y0 = Math.min(y0, py[i]);
      x1 = Math.max(x1, px[i]);
      y1 = Math.max(y1, py[i]);
    }
    for (let i = 0; i < nz; i++) {
      z0 = Math.min(z0, pz[i]);
      z1 = Math.max(z1, pz[i]);
    }
    room(Math.max(64, 2 * n));
    cells = 1;
    side[0] = Math.max(x1 - x0, y1 - y0, three ? z1 - z0 : 0, 1e-9) * (1 + 1e-9) + 1e-9;
    cornerX[0] = x0;
    cornerY[0] = y0;
    if (three) cornerZ[0] = z0;
    parent[0] = -1;
    first[0] = -1;
    kids.fill(0, 0, K);
    // In the last tick's order, below, which makes the cells near one another near in memory too
    for (let o = 0; o < n; o++) insert(order[o]);
    // Each cell's count and the sum of its nodes' positions, the children's before the parent's,
    // as a child comes after its parent
    mass.fill(0, 0, cells);
    massX.fill(0, 0, cells);
    massY.fill(0, 0, cells);
    if (three) massZ.fill(0, 0, cells);
    for (let c = cells - 1; c >= 0; c--) {
      for (let i = first[c]; i >= 0; i = next[i]) {
        mass[c]++;
        massX[c] += px[i];
        massY[c] += py[i];
        if (three) massZ[c] += pz[i];
      }
      const p = parent[c];
      if (p >= 0) {
        mass[p] += mass[c];
        massX[p] += massX[c];
        massY[p] += massY[c];
        if (three) massZ[p] += massZ[c];
      }
    }
    // The cells packed for the walk in `repel()`: each one's count, center of mass and how far
    // off it's taken whole (`packF`), then its children, or for a leaf (-2 on) the run of its
    // nodes in `order`, the tree's order, where `sortX`, `sortY` and `sortZ` have their
    // positions. One after another, the nodes walk much the same cells, near one another in
    // memory, as a large graph's tree is too big for the cache
    let top = 0, k = 0;
    stack[top++] = 0;
    while (top) {
      const c = stack[--top], F = PF * c, I = PI * c;
      packF[F] = mass[c];
      packF[F + 1] = massX[c] / mass[c];
      packF[F + 2] = massY[c] / mass[c];
      if (three) packF[F + 3] = massZ[c] / mass[c];
      packF[F + PF - 1] = (side[c] * side[c]) / THETA2;
      if (first[c] === -2) {
        packI[I] = -2;
        for (let q = 0; q < K; q++) packI[I + 1 + q] = kids[K * c + q];
        for (let q = K - 1; q >= 0; q--) if (kids[K * c + q]) stack[top++] = kids[K * c + q];
      } else {
        packI[I] = k;
        for (let i = first[c]; i >= 0; i = next[i]) {
          order[k] = i;
          sortX[k] = px[i];
          sortY[k] = py[i];
          if (three) sortZ[k] = pz[i];
          k++;
        }
        packI[I + 1] = k;
      }
    }
  }
  function repel() {
    if (!f.repulsion || n < 2) return;
    const strength = -f.repulsion * alpha;
    tree();
    for (let o = 0; o < n; o++) {
      const i = order[o], xi = sortX[o], yi = sortY[o], zi = three ? sortZ[o] : 0;
      let ax = 0, ay = 0, az = 0, top = 0;
      stack[top++] = 0;
      while (top) {
        const c = stack[--top], F = PF * c, I = PI * c, count = packF[F];
        if (!count) continue;
        const x = packF[F + 1] - xi, y = packF[F + 2] - yi, z = three ? packF[F + 3] - zi : 0;
        let l = x * x + y * y;
        if (three) l += z * z;
        // Far enough to be taken as one
        if (packF[F + PF - 1] < l) {
          if (l < DIST_MIN2) l = Math.sqrt(DIST_MIN2 * l);
          const g = (strength * count) / l;
          ax += x * g;
          ay += y * g;
          if (three) az += z * g;
          continue;
        }
        if (packI[I] === -2) {
          for (let q = 1; q <= K; q++) if (packI[I + q]) stack[top++] = packI[I + q];
          continue;
        }
        for (let p = packI[I], end = packI[I + 1]; p < end; p++) {
          if (p === o) continue;
          let ex = sortX[p] - xi, ey = sortY[p] - yi;
          if (ex === 0) ex = jiggle();
          if (ey === 0) ey = jiggle();
          let d = ex * ex + ey * ey;
          if (three) {
            let ez = sortZ[p] - zi;
            if (ez === 0) ez = jiggle();
            d += ez * ez;
            if (d < DIST_MIN2) d = Math.sqrt(DIST_MIN2 * d);
            az += (ez * strength) / d;
          } else if (d < DIST_MIN2) d = Math.sqrt(DIST_MIN2 * d);
          ax += (ex * strength) / d;
          ay += (ey * strength) / d;
        }
      }
      vx[i] += ax;
      vy[i] += ay;
      if (three) vz[i] += az;
    }
  }
  function pull() {
    const g = f.gravity * GRAVITY * alpha;
    if (g) {
      for (let i = 0; i < n; i++) {
        vx[i] -= px[i] * g;
        vy[i] -= py[i] * g;
      }
      for (let i = 0; i < nz; i++) vz[i] -= pz[i] * g;
    }
    const c = f.cluster && cluster !== null && groups > 0 ? f.cluster_strength * alpha : 0;
    if (!c) return;
    sumX.fill(0);
    sumY.fill(0);
    sumZ.fill(0);
    count.fill(0);
    for (let i = 0; i < n; i++) {
      const at = val(cluster, i);
      sumX[at] += px[i];
      sumY[at] += py[i];
      if (three) sumZ[at] += pz[i];
      count[at]++;
    }
    for (let i = 0; i < n; i++) {
      const at = val(cluster, i);
      if (!at) continue;
      vx[i] += (sumX[at] / count[at] - px[i]) * c;
      vy[i] += (sumY[at] / count[at] - py[i]) * c;
      if (three) vz[i] += (sumZ[at] / count[at] - pz[i]) * c;
    }
  }

  // Collision, by a hashed grid of cells twice the largest radius across, of where each node is
  // headed; each pair once, the later node to the earlier. In 3D the cells are cubes, and the 27
  // about a node's are taken by depth, then row, then column
  let heads = null, chain = null, cellX = null, cellY = null, cellZ = null;
  const hash = (a, b, c, mask) => (Math.imul(a, 73856093) ^ Math.imul(b, 19349663) ^ Math.imul(c, 83492791)) & mask;
  function collide() {
    const strength = f.collision;
    if (!strength) return;
    let rmax = 0;
    for (let i = 0; i < n; i++) rmax = Math.max(rmax, radius[i]);
    if (!(rmax > 0)) return;
    const size = 2 * rmax;
    let buckets = 1;
    while (buckets < 2 * n) buckets *= 2;
    const mask = buckets - 1;
    if (!heads || heads.length !== buckets) heads = new Int32Array(buckets);
    heads.fill(-1);
    chain ??= new Int32Array(n);
    cellX ??= new Float64Array(n);
    cellY ??= new Float64Array(n);
    cellZ ??= new Float64Array(nz);
    for (let i = 0; i < n; i++) {
      cellX[i] = Math.floor((px[i] + vx[i]) / size);
      cellY[i] = Math.floor((py[i] + vy[i]) / size);
      if (three) cellZ[i] = Math.floor((pz[i] + vz[i]) / size);
      const h = hash(cellX[i], cellY[i], three ? cellZ[i] : 0, mask);
      chain[i] = heads[h];
      heads[h] = i;
    }
    // Pushed apart, `x`, `y` and `z` from j to i, `l` the square of that, and `r` their radii's sum
    const push = (i, j, x, y, z, l, r, ri2) => {
      if (x === 0) {
        x = jiggle();
        l += x * x;
      }
      if (y === 0) {
        y = jiggle();
        l += y * y;
      }
      if (three && z === 0) {
        z = jiggle();
        l += z * z;
      }
      l = Math.sqrt(l);
      l = ((r - l) / l) * strength;
      x *= l;
      y *= l;
      const rj = radius[j], rj2 = rj * rj, share = rj2 / (ri2 + rj2 || 1);
      vx[i] += x * share;
      vy[i] += y * share;
      vx[j] -= x * (1 - share);
      vy[j] -= y * (1 - share);
      if (three) {
        z *= l;
        vz[i] += z * share;
        vz[j] -= z * (1 - share);
      }
    };
    for (let i = 0; i < n; i++) {
      const xi = px[i] + vx[i], yi = py[i] + vy[i], ri = radius[i], ri2 = ri * ri;
      if (!three) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const cx = cellX[i] + dx, cy = cellY[i] + dy;
            for (let j = heads[hash(cx, cy, 0, mask)]; j >= 0; j = chain[j]) {
              if (j <= i || cellX[j] !== cx || cellY[j] !== cy) continue;
              const r = ri + radius[j];
              const x = xi - px[j] - vx[j], y = yi - py[j] - vy[j], l = x * x + y * y;
              if (!(l >= r * r)) push(i, j, x, y, 0, l, r, ri2);
            }
          }
        }
        continue;
      }
      const zi = pz[i] + vz[i];
      for (let dz = -1; dz <= 1; dz++) {
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const cx = cellX[i] + dx, cy = cellY[i] + dy, cz = cellZ[i] + dz;
            for (let j = heads[hash(cx, cy, cz, mask)]; j >= 0; j = chain[j]) {
              if (j <= i || cellX[j] !== cx || cellY[j] !== cy || cellZ[j] !== cz) continue;
              const r = ri + radius[j];
              const x = xi - px[j] - vx[j], y = yi - py[j] - vy[j], z = zi - pz[j] - vz[j];
              const l = x * x + y * y + z * z;
              if (!(l >= r * r)) push(i, j, x, y, z, l, r, ri2);
            }
          }
        }
      }
    }
  }

  const settled = () => alpha < ALPHA_MIN && target === 0;
  function tick() {
    alpha += (target - alpha) * DECAY;
    links();
    repel();
    pull();
    collide();
    const keep = f.friction;
    for (let i = 0; i < n; i++) {
      if (pinX[i] === pinX[i]) {
        px[i] = pinX[i];
        py[i] = pinY[i];
        vx[i] = vy[i] = 0;
        if (three) {
          pz[i] = pinZ[i];
          vz[i] = 0;
        }
      } else {
        px[i] += vx[i] *= keep;
        py[i] += vy[i] *= keep;
        if (three) pz[i] += vz[i] *= keep;
      }
    }
  }
  return {
    set(forces) { Object.assign(f, forces); },
    heat(a) { alpha = Math.max(alpha, a); },
    hold(on) { target = on ? DRAG_HEAT : 0; },
    pin(i, x, y, z) {
      pinX[i] = x === null ? NaN : (x - ox) * scale;
      pinY[i] = x === null ? NaN : (y - oy) * scale;
      if (three) pinZ[i] = x === null ? NaN : z * scale;
    },
    place,
    size,
    step(ticks = 1) {
      for (let t = 0; t < ticks && !settled(); t++) tick();
      const x = new Float32Array(n), y = new Float32Array(n);
      const z = three ? new Float32Array(n) : null;
      for (let i = 0; i < n; i++) {
        x[i] = px[i] / scale + ox;
        y[i] = py[i] / scale + oy;
      }
      for (let i = 0; i < nz; i++) z[i] = pz[i] / scale;
      return { x, y, z, alpha, settled: settled() };
    },
  };
}

// A worker's side of `engine()`: the simulation that `make` makes, and its steps posted back
function workerMain(make) {
  let sim = null;
  self.onmessage = (e) => {
    const { op, args } = e.data;
    if (op === "init") {
      sim = make(...args);
      self.postMessage("ready");
    } else if (op === "step") {
      const out = sim.step(...args);
      self.postMessage(out, [out.x.buffer, out.y.buffer, ...(out.z ? [out.z.buffer] : [])]);
    } else {
      sim[op](...args);
    }
  };
}

// The simulation of `init` in a worker, made from its source, so that the page keeps drawing as it
// runs; or where a page doesn't allow one (as a content security policy may not), or one doesn't
// answer within `WORKER_WAIT` ms, here, from what it was told, alike. `send(op, args)` calls the
// simulation's `op`, and `got(out)` takes each step's. What it's told before the worker answers is
// kept, for the simulation here to be told too
const WORKER_WAIT = 3000;
function engine(init, got) {
  const told = [];
  let worker = null, local = null, ready = false, waiting = null, timer = 0, url = null;
  function here() {
    if (local) return;
    clearTimeout(timer);
    worker?.terminate();
    worker = null;
    if (url) URL.revokeObjectURL(url);
    url = null;
    local = simulation(init);
    for (const [op, args] of told) local[op](...args);
    told.length = 0;
    if (waiting) {
      const args = waiting;
      waiting = null;
      got(local.step(...args));
    }
  }
  try {
    url = URL.createObjectURL(new Blob([`(${workerMain})(${simulation});\n`], { type: "text/javascript" }));
    worker = new Worker(url);
    worker.onmessage = (e) => {
      if (!ready) {
        ready = true;
        clearTimeout(timer);
        URL.revokeObjectURL(url);
        url = null;
      }
      told.length = 0;
      if (e.data === "ready") return;
      waiting = null;
      got(e.data);
    };
    worker.onerror = (e) => {
      if (ready) return;
      e.preventDefault();
      here();
    };
    worker.postMessage({ op: "init", args: [init] });
    timer = setTimeout(() => { if (!ready) here(); }, WORKER_WAIT);
  } catch (_) {
    here();
  }
  return {
    send(op, ...args) {
      if (local) {
        const out = local[op](...args);
        if (op === "step") got(out);
        return;
      }
      if (!worker) return;
      if (op === "step") waiting = args;
      else if (!ready) told.push([op, args]);
      worker.postMessage({ op, args });
    },
    get local() { return local !== null; },
    stop() {
      clearTimeout(timer);
      worker?.terminate();
      if (url) URL.revokeObjectURL(url);
      worker = local = null;
      got = () => {};
    },
  };
}

// What the plot's gzipped script `ec-<name>` holds: the tooltips' tables (`tips`) or the labels'
// texts (`labels`), each as `{ nodes, edges }`, or null where there is none or the browser can't
// read it
async function readPacked(root, name) {
  const script = root.querySelector(`script.ec-${name}`);
  if (!script || typeof DecompressionStream === "undefined") return null;
  try {
    const stream = new Blob([fromBase64(script.textContent)]).stream().pipeThrough(new DecompressionStream("gzip"));
    return JSON.parse(await new Response(stream).text());
  } catch (_) {
    return null;
  }
}

// Row i of a tooltip table (see `Tips::table()` in `src/scene/tips.rs`), as [key, text] pairs
function tipRow(table, i) {
  const out = [];
  for (let k = 0; k < table.k.length; k++) {
    const v = table.c[k][i];
    if (v === undefined) continue;
    const text = Array.isArray(v) ? v.join(", ") : v !== null && typeof v === "object" ? JSON.stringify(v) : String(v);
    out.push([String(table.k[k]), text]);
  }
  return out;
}

const fromBase64 = (text) => {
  text = text.trim();
  return Uint8Array.fromBase64 ? Uint8Array.fromBase64(text) : Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
};

// The plots as each comes near the view (within `SIGHT_MARGIN` of it) or goes from it: `f(true)`
// or `f(false)`, at first and then on each change, with one observer for them all
const SIGHT_MARGIN = "25%";
let sight = null;
const sighted = new WeakMap();
function inSight(el, f) {
  sight ??= new IntersectionObserver((entries) => {
    for (const e of entries) sighted.get(e.target)?.(e.isIntersecting);
  }, { rootMargin: SIGHT_MARGIN });
  sighted.set(el, f);
  sight.observe(el);
}

// The plots' contexts: a page keeps about 16, past which the browser takes the oldest one's, so the
// plots hold `HELD` at most, which leaves room for others, and the one drawn longest ago lets its
// context go for the one that needs it. Each holder (in the order they were drawn) has `release()`
const HELD = 12;
const holders = new Set();
function hold(h) {
  holders.delete(h);
  holders.add(h);
  while (holders.size > HELD) holders.values().next().value.release();
}
const letGo = (h) => holders.delete(h);

// The players at scale (see `player.py`): a player's chrome around its <ec-graph>, as the SVG
// player has it, and each frame's states drawn through the viewer's columns (see `setLook()`)
const PLAYER_ICONS = {
  prev: '<rect x="1" y="1.5" width="2" height="9"/><path d="M11 1.5v9L4 6z"/>',
  next: '<path d="M1 1.5v9L8 6z"/><rect x="9" y="1.5" width="2" height="9"/>',
  play: '<path d="M2.5 1v10L11 6z"/>',
  pause: '<rect x="2" y="1.5" width="3" height="9"/><rect x="7" y="1.5" width="3" height="9"/>',
};
const playerIcon = (name) => `<svg viewBox="0 0 12 12" width="12" height="12" fill="currentColor" aria-hidden="true">${PLAYER_ICONS[name]}</svg>`;

// A step's Python code, highlighted as the SVG player's `hlPy()` does it, as text and spans
const PY_TOKENS = /("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|(#[^\n]*)|(\b(?:import|from|as|def|class|return|if|elif|else|for|in|while|with|try|except|raise|pass|break|continue|and|or|not|is|lambda|yield|global|nonlocal|assert|del)\b)|(\b(?:True|False|None)\b)|(\b\d+\.?\d*\b)|([a-zA-Z_]\w*(?=\s*\())/g;
const PY_CLASSES = ["ec-str", "ec-cmt", "ec-kw", "ec-bool", "ec-num", "ec-fn"];
function highlighted(code) {
  const out = [];
  let last = 0;
  for (const m of code.matchAll(PY_TOKENS)) {
    if (m.index > last) out.push(code.slice(last, m.index));
    out.push(el("span", PY_CLASSES[m.slice(1).findIndex((v) => v !== undefined)], m[0]));
    last = m.index + m[0].length;
  }
  if (last < code.length) out.push(code.slice(last));
  return out;
}

// "#rgb" or "#rrggbb" as RGB from 0 to 1
function hexRgb(hex) {
  let h = hex.slice(1);
  if (h.length < 6) h = [...h].map((c) => c + c).join("");
  return [0, 2, 4].map((k) => parseInt(h.slice(k, k + 2), 16) / 255);
}

// The states of frame k, nodes then edges, a byte each (see `player.py`): from the keyframe before
// it through the changes since, or on from the frame before where that's nearer
function frameStates(P) {
  const size = P.nodes.length + P.edges.length / 2;
  const bytes = [];
  let cur = null, last = -1;
  function varint(b, pos) {
    let v = 0, mul = 1, c;
    do {
      c = b[pos++];
      v += (c & 127) * mul;
      mul *= 128;
    } while (c & 128);
    return [v, pos];
  }
  function apply(k) {
    const b = (bytes[k] ??= fromBase64(P.states[k]));
    let pos = 1, i, step;
    if (b[0] === 0) {
      for (i = 0; pos < b.length; i += step) {
        [step, pos] = varint(b, pos);
        cur.fill(b[pos++], i, i + step);
      }
    } else {
      for (i = -1; pos < b.length;) {
        [step, pos] = varint(b, pos);
        i += step + 1;
        cur[i] = b[pos++];
      }
    }
  }
  return (k) => {
    if (k === last) return cur;
    let from = last + 1;
    const key = P.keys.findLast((q) => q <= k);
    if (!cur || k < last || key > last) {
      cur ??= new Uint8Array(size);
      from = key;
    }
    for (let q = from; q <= k; q++) apply(q);
    last = k;
    return cur;
  };
}

// What the viewer draws for each state (see `_steps_styles()` in `player.py`), as columns for
// `setLook()`: the payload's nodes and edges matched to the scene's, the states' colors added to
// the viewer's table, and for each frame's states the columns, those the same as the frame
// before's being the same arrays (which the viewer doesn't upload again). A state without a style,
// or of no opacity, hides its node or edge, and a hidden node its edges. Glows and rings are
// borders, as the viewer draws no more around a node
function frameLook(P, viewer) {
  const { data, player: api } = viewer;
  const n = data.header.nodes, m = data.header.edges, N = P.nodes.length;
  const place = new Map((P.ids ?? P.nodes).map((id, p) => [String(id), p]));
  const nodeAt = Int32Array.from({ length: n }, (_, i) => place.get(api.idOf(i)) ?? -1);
  // The scene's edges by their ends, either way round, taking the payload's in turn, as parallel
  // edges that the payload has as one all take it
  const pairs = new Map();
  for (let e = 0; e < P.edges.length / 2; e++) {
    const key = P.edges[2 * e] * N + P.edges[2 * e + 1];
    if (!pairs.has(key)) pairs.set(key, []);
    pairs.get(key).push(e);
  }
  const used = new Map();
  const edgeAt = Int32Array.from({ length: m }, (_, j) => {
    const a = nodeAt[at(data.src, j)], b = nodeAt[at(data.tgt, j)];
    if (a < 0 || b < 0) return -1;
    const key = pairs.has(a * N + b) ? a * N + b : b * N + a;
    const list = pairs.get(key);
    if (!list) return -1;
    const k = used.get(key) ?? 0;
    used.set(key, k + 1);
    return list[Math.min(k, list.length - 1)];
  });
  const num = (col, i, none) => (col === null ? none : at(col, i));
  const base = { r: data.r, width: data.width, border: data.border, bw: data.border_width, bo: data.border_opacity, label: data.label_color };

  const light = [], dark = [];
  const both = (v) => (Array.isArray(v) ? v : [v, v]);
  const color = (pair, alpha) => {
    const [a, b] = both(alpha);
    light.push([...hexRgb(pair[0]), a]);
    dark.push([...hexRgb(pair[1]), b]);
    return light.length - 1;
  };
  const nodeStyle = (s) => {
    if (!s || Math.max(...both(s.opacity)) <= 0) return null;
    const out = { fill: color(s.fill, s.opacity), label: color(s.label_fill ?? P.ink, s.label), r: s.r ?? 1, border: null, bw: 0, bo: 0 };
    if (s.stroke) Object.assign(out, { border: color(s.stroke, 1), bw: 2, bo: 1 });
    else if (s.ring) Object.assign(out, { border: color(s.ring[0], 1), bw: 2, bo: s.ring[1] });
    else if (s.glow) Object.assign(out, { border: color(s.glow[0], 1), bw: 3, bo: s.glow[1] });
    return out;
  };
  const edgeStyle = (s) => {
    const o = s ? both(s.opacity).map((v) => v * (s.line ?? 1)) : [0];
    if (Math.max(...o) <= 0) return null;
    return { color: color(s.color, o), width: s.width, min: s.min_width ?? 0 };
  };
  const nodeStyles = Array.from({ length: 256 }, (_, c) => nodeStyle(P.styles.nodes[c]));
  const edgeStyles = Array.from({ length: 256 }, (_, c) => edgeStyle(P.styles.edges[c]));
  // States 128 to 255, t of the way along the metric's ramp, each channel rounded
  const metric = P.styles.metric;
  if (metric) {
    const ends = [metric.from, metric.to].map((pair) => pair.map((hex) => hexRgb(hex).map((c) => Math.round(c * 255))));
    const hex = (t, th) => `#${ends[0][th].map((c, q) => Math.round(c + (ends[1][th][q] - c) * t).toString(16).padStart(2, "0")).join("")}`;
    for (let c = 128; c < 256; c++) {
      const t = (c - 128) / 127, pair = [hex(t, 0), hex(t, 1)];
      nodeStyles[c] = { fill: color(pair, 1), label: color(P.ink, 1), r: metric.r[0] + (metric.r[1] - metric.r[0]) * t, border: null, bw: 0, bo: 0 };
      edgeStyles[c] = { color: color(pair, metric.line), width: metric.width[0] + (metric.width[1] - metric.width[0]) * t, min: 0 };
    }
  }
  const first = api.addColors(light, dark);

  const same = (a, b) => b !== undefined && a.length === b.length && a.every((v, i) => v === b[i]);
  let before = {};
  function cols(states) {
    const fill = new Uint32Array(n), border = new Uint32Array(n), label = new Uint32Array(n);
    const bw = new Float32Array(n), bo = new Float32Array(n), r = new Float32Array(n), hidden = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const p = nodeAt[i], s = p < 0 ? null : nodeStyles[states[p]];
      r[i] = at(base.r, i) * (s ? s.r : 1);
      if (!s) {
        hidden[i] = 1;
        continue;
      }
      fill[i] = first + s.fill;
      label[i] = first + s.label;
      if (s.border === null) {
        border[i] = num(base.border, i, 0);
        bw[i] = num(base.bw, i, 0);
        bo[i] = num(base.bo, i, 0);
      } else {
        [border[i], bw[i], bo[i]] = [first + s.border, s.bw, s.bo];
      }
    }
    const edgeColor = new Uint32Array(m), width = new Float32Array(m), opacity = new Float32Array(m);
    for (let j = 0; j < m; j++) {
      const e = edgeAt[j], s = e < 0 ? null : edgeStyles[states[N + e]];
      width[j] = at(base.width, j);
      if (!s || hidden[at(data.src, j)] || hidden[at(data.tgt, j)]) continue;
      edgeColor[j] = first + s.color;
      width[j] = Math.max(width[j] * s.width, s.min);
      opacity[j] = 1;
    }
    const now = { fill, border, border_width: bw, border_opacity: bo, r, hidden, label_color: base.label === null ? null : label, color: edgeColor, width, opacity };
    for (const name in now) {
      if (now[name] !== null && same(now[name], before[name])) now[name] = before[name];
    }
    before = now;
    return now;
  }
  return { cols, nodeAt, edgeAt };
}

// The chrome of a player, `P` its frames (see `player.py`), around `plot`, its <ec-graph>, in the
// player's box (a parent of class "ec-player", or one made for it): for `play()`, the step's code
// and narration, a timeline of the steps and the controls; for `plot_traversal()`, the controls
// and a caption; for `record_traversal().plot()`, a pill for each step and the controls. Its keys,
// those of the SVG player, are the box's (and the page's, with the pointer over the box). It gives
// `attach(viewer)`, which draws the frames in the viewer once it has mounted
function player(plot, P) {
  const kind = P.player, steps = kind === "steps", F = P.frames.length;
  let box = plot.parentElement;
  if (!box?.classList.contains("ec-player")) {
    box = el("div", "ec-player");
    plot.before(box);
    box.append(plot);
  }
  box.classList.add(`ec-player-${kind}`);
  addStyle(plot);
  const fmt = (v) => v.toLocaleString("en-US");
  let k = 0, timer = null, viewer = null, look = null, states = null;
  const statesOf = (f) => (states ??= frameStates(P))(f);
  const button = (className, title, text) => {
    const b = el("button", className, text);
    b.type = "button";
    b.title = title;
    b.setAttribute("aria-label", title);
    return b;
  };
  const parts = [];

  // The step's panel and the timeline
  let panel, badge, code, codeText, narr, note, delta, timeline, segs = [], brackets = [];
  if (steps) {
    panel = el("div", "ec-p-panel");
    badge = el("span", "ec-p-badge");
    code = el("pre", "ec-p-code");
    codeText = el("code");
    code.append(codeText);
    narr = el("div", "ec-p-narr");
    note = el("p", "ec-p-note");
    delta = el("div", "ec-p-delta");
    panel.append(badge, code, narr, note, delta);
    timeline = el("div", F > 150 ? "ec-p-timeline ec-p-dense" : "ec-p-timeline");
    const tone = (meta) => P.timeline[meta.kind] ?? P.timeline[""];
    const firsts = new Map();
    segs = P.frames.map((meta, f) => {
      const seg = el("div", "ec-p-seg");
      const [a, b] = meta.span ?? [P.at[f], P.at[f]];
      seg.style.flexGrow = String(b - a + 1);
      seg.style.background = tone(meta);
      seg.title = (a === b ? "" : `Steps ${fmt(a + 1)}\u2013${fmt(b + 1)}: `) + `${meta.kind}: ${meta.method}()`;
      seg.addEventListener("click", () => {
        stop();
        show(f);
      });
      if (meta.group !== undefined && !firsts.has(meta.group)) firsts.set(meta.group, f);
      return seg;
    });
    timeline.append(...segs);
    if (P.sampled) timeline.title = `${fmt(P.steps)} steps, shown in ${fmt(F)} frames`;
    // A bracket under the frames of each group, those of a step that has many
    for (const [group, f] of firsts) {
      let to = f;
      while (to + 1 < F && P.frames[to + 1].group === group) to++;
      const b = el("div", "ec-p-bracket");
      b.style.background = tone(P.frames[f]);
      timeline.append(b);
      brackets.push({ group, from: f, to, el: b });
    }
    if (brackets.length) {
      new ResizeObserver(() => {
        for (const b of brackets) {
          const a = segs[b.from], z = segs[b.to];
          b.el.style.left = `${a.offsetLeft}px`;
          b.el.style.width = `${z.offsetLeft + z.offsetWidth - a.offsetLeft}px`;
        }
      }).observe(timeline);
    }
    parts.push(panel, timeline);
  }
  function fill(meta) {
    badge.textContent = meta.badge;
    const annotate = meta.kind === "annotate";
    code.hidden = narr.hidden = annotate;
    note.hidden = !annotate;
    if (annotate) {
      note.textContent = note.title = meta.narration;
    } else {
      codeText.replaceChildren(...highlighted(meta.code));
      code.title = meta.code;
      narr.textContent = narr.title = meta.narration;
    }
    const chips = meta.chips ?? [];
    delta.replaceChildren(...chips.flatMap(([type, text], i) => [...(i ? [" "] : []), el("span", `ec-p-chip ec-p-${type}`, text)]));
  }
  // The panel is as tall as the tallest frame's needs, at its width, so that the controls don't
  // move as the frames change
  let fitWidth = -1;
  function fitPanel() {
    if (!panel.clientWidth) return;
    panel.style.height = "auto";
    let tallest = 0;
    const seen = new Set();
    for (const meta of P.frames) {
      const key = JSON.stringify([meta.kind, meta.badge, meta.code, meta.narration, meta.chips]);
      if (seen.has(key)) continue;
      seen.add(key);
      fill(meta);
      tallest = Math.max(tallest, panel.offsetHeight);
    }
    panel.style.height = `${tallest}px`;
    fill(P.frames[k]);
  }

  // The pills, for the chain
  let pills = [];
  if (kind === "chain") {
    const row = el("div", "ec-p-pills");
    pills = P.frames.map((meta, f) => {
      const [a, b] = meta.span ?? [P.at[f], P.at[f]];
      const pill = button("ec-p-pill", (a === b ? "" : `Steps ${fmt(a + 1)}\u2013${fmt(b + 1)}: `) + meta.op, meta.short);
      pill.addEventListener("click", () => {
        stop();
        show(f);
      });
      return pill;
    });
    row.append(...pills);
    parts.push(row);
  }

  // The controls
  const bar = el("div", "ec-p-bar");
  const playButton = button(undefined, "Play / Pause (Space)");
  const range = el("input");
  Object.assign(range, { type: "range", min: "0", max: String(F - 1), step: "1", value: "0" });
  range.setAttribute("aria-label", "Step");
  const counter = el("span", "ec-p-counter");
  const speed = el("select", "ec-p-speed");
  speed.title = "Playback speed";
  speed.setAttribute("aria-label", "Playback speed");
  for (const [label, ms] of P.speeds) {
    const o = el("option", undefined, label);
    o.value = String(ms);
    o.selected = ms === P.speed;
    speed.append(o);
  }
  let prevButton = null, nextButton = null, replayButton = null;
  if (steps) {
    prevButton = button(undefined, "Previous step (\u2190)");
    prevButton.innerHTML = playerIcon("prev");
    nextButton = button(undefined, "Next step (\u2192)");
    nextButton.innerHTML = playerIcon("next");
    replayButton = button("ec-p-replay", "Replay from start (Home)", "\u21ba");
    bar.append(prevButton, playButton, nextButton, replayButton);
  } else {
    bar.append(playButton);
  }
  bar.append(range, counter, speed);
  parts.push(bar);
  if (kind === "traversal" && P.label) parts.push(el("div", "ec-p-caption", P.label));
  plot.after(...parts);

  const setPlaying = (on) => {
    if (steps) playButton.innerHTML = playerIcon(on ? "pause" : "play");
    else playButton.textContent = on ? "\u25ae\u25ae" : "\u25b6";
  };
  function counted(f) {
    const [a, b] = P.frames[f].span ?? [P.at[f], P.at[f]];
    // The traversal's frame k is after k visits, "Step k"
    const off = steps || kind === "chain" ? 1 : 0, total = fmt(P.steps - 1 + off);
    return a === b ? `Step ${fmt(a + off)} / ${total}` : `Steps ${fmt(a + off)}\u2013${fmt(b + off)} / ${total}`;
  }
  function show(f) {
    k = f;
    const meta = P.frames[k];
    range.value = String(k);
    counter.textContent = counted(k);
    if (steps) {
      fill(meta);
      segs.forEach((s, q) => s.classList.toggle("ec-on", q === k));
      for (const b of brackets) b.el.style.opacity = b.group === meta.group ? "1" : "0.4";
      const end = k >= F - 1;
      replayButton.hidden = !(end && timer === null);
      nextButton.hidden = end;
    }
    pills.forEach((p, q) => p.classList.toggle("ec-on", q === k));
    draw();
  }
  function draw() {
    if (!look) return;
    viewer.player.setLook(look.cols(statesOf(k)));
    viewer.player.retip();
  }
  const tick = () => (k < F - 1 ? show(k + 1) : stop());
  function stop() {
    if (timer !== null) clearInterval(timer);
    timer = null;
    setPlaying(false);
    if (steps) {
      replayButton.hidden = k < F - 1;
      nextButton.hidden = k >= F - 1;
    }
  }
  function start() {
    if (k >= F - 1) show(0);
    setPlaying(true);
    if (steps) {
      replayButton.hidden = true;
      nextButton.hidden = false;
    }
    timer = setInterval(tick, Number(speed.value));
  }
  const go = (f) => {
    stop();
    show(Math.max(0, Math.min(F - 1, f)));
  };
  playButton.addEventListener("click", () => (timer === null ? start() : stop()));
  prevButton?.addEventListener("click", () => go(k - 1));
  nextButton?.addEventListener("click", () => go(k + 1));
  replayButton?.addEventListener("click", () => go(0));
  range.addEventListener("input", () => go(Number(range.value)));
  speed.addEventListener("change", () => {
    if (timer === null) return;
    clearInterval(timer);
    timer = setInterval(tick, Number(speed.value));
  });

  // The keys, within the box (before the viewer's own, whose arrows would pan), and from the page
  // while the pointer is over the box
  const actions = { ArrowLeft: () => go(k - 1), ArrowRight: () => go(k + 1), " ": () => playButton.click(), Home: () => go(0), End: () => go(F - 1) };
  function onKey(e) {
    const tag = e.target.tagName;
    if (e.ctrlKey || e.metaKey || e.altKey || tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    const act = actions[e.key];
    if (!act || (e.key === " " && tag === "BUTTON")) return;
    e.preventDefault();
    e.stopPropagation();
    act();
  }
  box.addEventListener("keydown", onKey, true);
  document.addEventListener("keydown", (e) => {
    if (box.isConnected && (e.target === document.body || e.target === document.documentElement) && box.matches(":hover")) onKey(e);
  });

  // The tooltips' notes: the node's or the edge's state in the frame, with a node's place in the
  // visit order and a value that the step gives it; `play()`'s nodes and edges by label
  const ranks = new Map();
  const rankOf = (key, order) => {
    if (!ranks.has(key)) {
      const r = new Map();
      order.forEach((p, q) => (r.has(p) ? null : r.set(p, q)));
      ranks.set(key, r);
    }
    return ranks.get(key);
  };
  const valuesOf = new WeakMap();
  function tipRows(hovered, rows) {
    const meta = P.frames[k], now = statesOf(k);
    const words = (text) => (text ? [[null, text]] : []);
    if (hovered.node !== undefined) {
      const p = look.nodeAt[hovered.node];
      if (p < 0) return rows;
      const c = now[p];
      let text = P.tips?.nodes[c] ?? null;
      if (c >= 128 && meta.values) {
        if (!valuesOf.has(meta)) valuesOf.set(meta, new Map(meta.values.nodes.map((q, i) => [q, meta.values.v[i]])));
        const v = valuesOf.get(meta).get(p);
        if (v !== undefined) text = `${meta.values.name} = ${v.toFixed(3)}`;
      }
      if (text && (c === 3 || c === 4)) {
        let rank, visits;
        if (steps && meta.group !== undefined && P.groups[meta.group]?.order) [rank, visits] = [rankOf(meta.group, P.groups[meta.group].order).get(p), meta.visits];
        else if (kind === "traversal") [rank, visits] = [rankOf("", P.order).get(p), P.at[k]];
        if (rank !== undefined && rank < visits) text += ` (#${rank + 1})`;
      }
      return [...(steps ? [[P.nodes[p], null]] : rows), ...words(text)];
    }
    const e = look.edgeAt[hovered.edge];
    if (e < 0) return rows;
    const head = steps ? [[`${P.nodes[P.edges[2 * e]]} \u2192 ${P.nodes[P.edges[2 * e + 1]]}`, null]] : rows;
    return [...head, ...words(P.tips?.edges[now[P.nodes.length + e]])];
  }

  show(0);
  stop();
  if (steps) {
    new ResizeObserver(() => {
      if (panel.clientWidth !== fitWidth) {
        fitWidth = panel.clientWidth;
        fitPanel();
      }
    }).observe(box);
  }
  if (P.auto_play) start();
  return {
    attach(v) {
      if (!v || viewer) return;
      viewer = v;
      look = frameLook(P, v);
      v.player.hooks.tip = tipRows;
      draw();
    },
  };
}

// <ec-graph>, a plot (see `emit_viewer()` in `svg_renderer.py`): it holds the payload, the
// tooltips and the labels' texts in scripts, with the options as JSON, and mounts the viewer once
// it first comes near the view, as its `viewer` (what `mount()` returns). Defined once on a page,
// by whichever copy of this code runs first, the page's own or one that a plot carries.
//
// Its `selection`, `view` and `filters` are the viewer's state (see `state` in `mount()`), which
// a host reads and sets, and which the "ec-change" event tells of as it changes. Set before the
// viewer mounts, they wait for it; read then, they are null
const STATES = ["selection", "view", "filters"];
class GraphElement extends HTMLElement {
  #seen = false;
  #wanted = {};
  connectedCallback() {
    if (this.#seen) return;
    this.#seen = true;
    const watch = () => {
      // A player's chrome comes at once, and its frames are drawn once the viewer mounts
      const frames = this.querySelector("script.ec-frames");
      if (frames && !this.player) this.player = player(this, JSON.parse(frames.textContent));
      inSight(this, (on) => {
        if (!on || this.viewer !== undefined) return;
        const payload = fromBase64(this.querySelector("script.ec-payload").textContent);
        this.viewer = mount(this, payload.buffer, JSON.parse(this.querySelector("script.ec-options").textContent));
        this.player?.attach(this.viewer);
        for (const [name, value] of Object.entries(this.#wanted)) this.viewer?.state.set(name, value);
        this.#wanted = {};
      });
    };
    // Its scripts come after it, so while the page is loading they may not be in yet
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", watch, { once: true });
    else watch();
  }
  #get(name) {
    return this.viewer ? this.viewer.state.get(name) : this.#wanted[name] ?? null;
  }
  #set(name, value) {
    if (this.viewer) this.viewer.state.set(name, value);
    else this.#wanted[name] = value;
  }
  get selection() { return this.#get("selection"); }
  set selection(value) { this.#set("selection", value); }
  get view() { return this.#get("view"); }
  set view(value) { this.#set("view", value); }
  get filters() { return this.#get("filters"); }
  set filters(value) { this.#set("filters", value); }
}
if (!customElements.get("ec-graph")) customElements.define("ec-graph", GraphElement);

// A plot's HTML put in `el` (an element or a shadow root), as its `<ec-graph>`, upgraded at once
// for its state's setters, as `el` may not be on the page yet. Each copy of a plot has an ID of
// its own, as the panel's fields are named after it
function place(el, html) {
  // Read from inert markup, which doesn't make the element
  const inert = document.createElement("template");
  inert.innerHTML = html;
  const id = inert.content.querySelector("ec-graph")?.id;
  el.innerHTML = id ? html.replaceAll(id, `${id}-${Math.random().toString(36).slice(2, 8)}`) : html;
  const plot = el.querySelector("ec-graph");
  if (plot) customElements.upgrade(plot);
  return plot;
}

// The notebook's widget (see `_widget_class()` in `svg_renderer.py`) and Panel's `GraphPane`,
// whose module this code is, once for each widget: a view of it is its plot's `<ec-graph>` (the
// element defined first, as another widget's module or the page may have defined it), whose
// state follows the widget's, and the widget the element's. A new plot replaces it, and takes
// the widget's state
function render({ model, el }) {
  let plot = null;
  const told = (e) => {
    model.set(e.detail.name, e.detail.value);
    model.save_changes();
  };
  const draw = () => {
    plot = place(el, model.get("html"));
    if (!plot) return;
    // Whose kernel builds the levels that the page doesn't hold (see `levelHost()`)
    plot.ecModel = model;
    for (const name of STATES) plot[name] = model.get(name);
    plot.addEventListener("ec-change", told);
  };
  draw();
  model.on("change:html", draw);
  const follow = STATES.map((name) => {
    const f = () => { if (plot) plot[name] = model.get(name); };
    model.on(`change:${name}`, f);
    return [name, f];
  });
  return () => {
    model.off("change:html", draw);
    for (const [name, f] of follow) model.off(`change:${name}`, f);
    plot?.removeEventListener("ec-change", told);
  };
}

// Streamlit's component (see `st_graph()` in `streamlit.py`), whose module this code is, run on
// each of the script's runs with its `data`: the plot's `html`, the app's `key` for it, the state
// to start with, and what the script sets. The app's state is kept here by its key, as the
// script runs again, and a new plot starts with it. What the script sets is set once, until it
// sets something else. A change of the selection or the filters runs the script again, with the
// state as the component's "state", while one of the view waits for them
const apps = new Map();
function streamlit({ data, parentElement, setStateValue }) {
  const { html, key, state, set } = data;
  let app = apps.get(key);
  if (!app) {
    app = { state: { ...state }, given: {}, html: null, box: null };
    for (const name in set) app.given[name] = JSON.stringify(set[name]);
    apps.set(key, app);
  }
  // Of a shadow root, which `:scope` doesn't match
  let box = [...parentElement.children].find((e) => e.classList.contains("ec-app"));
  if (!box) {
    box = document.createElement("div");
    box.className = "ec-app";
    parentElement.append(box);
  }
  let plot = box.querySelector("ec-graph");
  const fresh = !plot || app.box !== box || app.html !== html;
  if (fresh) {
    plot = place(box, html);
    [app.box, app.html] = [box, html];
    if (!plot) return undefined;
  }
  // What the viewer tells as it takes what is set here waits for the rest of it
  let quiet = true, changed = false;
  const tell = () => setStateValue("state", { ...app.state });
  const told = (e) => {
    app.state[e.detail.name] = e.detail.value;
    if (e.detail.name === "view") return;
    if (quiet) changed = true;
    else tell();
  };
  plot.addEventListener("ec-change", told);
  if (fresh) for (const name of STATES) plot[name] = app.state[name];
  for (const name in set) {
    const text = JSON.stringify(set[name]);
    if (app.given[name] === text) continue;
    app.given[name] = text;
    // A view that leaves out some of the camera's keys keeps them
    app.state[name] = name === "view" && set.view ? { ...app.state.view, ...set.view } : set[name];
    changed ||= name !== "view";
    plot[name] = app.state[name];
  }
  quiet = false;
  if (changed) tell();
  return () => plot.removeEventListener("ec-change", told);
}

// The module's default export, for anywidget, Panel and marimo, which call it without arguments,
// and for Streamlit, which calls it with its component
export default function host(component) {
  return component?.parentElement ? streamlit(component) : { render };
}

// Shiny's output of a plot (see `render_graph` in `shiny.py`), on a page that has this code
// (`output_graph()` adds it), whose state is the inputs `<id>_selection`, `<id>_view` and
// `<id>_filters`, and which `update_graph()` sets, with the message "edgecase-graph". Set up by
// the copy of this code that defines `<ec-graph>`
const shiny = window.Shiny;
if (shiny?.OutputBinding && customElements.get("ec-graph") === GraphElement) {
  const tell = (el, name, value) => {
    (el.ecState ??= {})[name] = value;
    // As Python reads it (see `edgecase.shiny`)
    shiny.setInputValue(`${el.id}_${name}:edgecase.${name}`, value);
  };
  class GraphOutput extends shiny.OutputBinding {
    find(scope) { return window.jQuery(scope).find(".ec-graph-output"); }
    renderValue(el, data) {
      const plot = place(el, data.html);
      if (!plot) return;
      for (const name of STATES) {
        tell(el, name, data.state[name]);
        plot[name] = data.state[name];
      }
      plot.addEventListener("ec-change", (e) => tell(el, e.detail.name, e.detail.value));
    }
  }
  shiny.outputBindings.register(new GraphOutput(), "edgecase.graph");
  shiny.addCustomMessageHandler("edgecase-graph", (msg) => {
    const el = document.getElementById(msg.id);
    const plot = el?.querySelector("ec-graph");
    if (!plot) return;
    for (const name of STATES) {
      if (!Object.hasOwn(msg, name)) continue;
      // A view that leaves out some of the camera's keys keeps them, and none is the one that
      // fits the graph, which the viewer tells
      if (name === "view" && msg.view === null) {
        plot.view = null;
        continue;
      }
      // Told first, as the viewer tells what it holds of it instead, at once
      const value = name === "view" ? { ...el.ecState?.view, ...msg.view } : msg[name];
      tell(el, name, value);
      plot[name] = value;
    }
  });
  // For outputs on the page before this code, as when this code came with them
  if (shiny.shinyapp?.isConnected?.()) shiny.bindAll(document.documentElement);
}
