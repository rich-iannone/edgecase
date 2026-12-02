// A summary's levels open in SVG and in images, as the viewer opens them: the blocks that a
// view names (`plot(view={"open": ...})`), and those it shows large enough, drawn with their
// children inside their faded discs, and the edges among what is drawn, as `levelWant()`,
// `levelScene()` and `placeLevels()` in `static/viewer.js` make them, so that a view found by
// zooming in the viewer prints as it was seen
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rustc_hash::FxHashMap;

use super::chunks::{
    block_tips, check_levels, child_label_order, level_names, level_seed, most_links, outside,
    slots, tip_heads, tip_keys, tops, Tops,
};
use super::color::Pair;
use super::geometry::{py_max, py_min};
use super::labels;
use super::tips::Cell;
use super::Scene;
use crate::algorithms::levels::{BlockTree, NONE};
use crate::graph::Graph;
use crate::layout::forces::forces_from;
use crate::layout::nested::{Placer, PIECE_FORCES};
use crate::utils::Seed;

/// A block opens once its disc is more than this many pixels in radius (see `OPEN_PX`)
const OPEN_PX: f64 = 64.0;

/// The most nodes drawn with the blocks open (see `OPEN_MAX`)
const OPEN_MAX: usize = 200_000;

/// The opacity of an open block's fill, its disc faded to its outline (see `OPEN_FADE`)
const OPEN_FILL: f64 = 0.08;

/// The blocks of `tree` that the summary `scene` opens into (see `level_chunks()`, which takes
/// `drawn`, `names`, `heads`, `seed` and `forces` as this does), opened in it as the viewer
/// opens them at `camera`, (x, y, zoom) as `SceneBuilder.scene()` takes it: those that `paths`
/// names, each by its name and those of the blocks that hold it, from the top, and those whose
/// discs are in sight and large enough on screen, the largest first, while the nodes drawn are
/// few enough. The scene is from `SceneBuilder.scene(opened=True)` at home, without a camera,
/// and is then drawn at `camera`, its nodes growing with the zoom as the viewer's do with the
/// levels. Without a camera, no block opens, and the blocks with none of their members shown
/// are muted, as with one.
#[pyfunction]
#[pyo3(signature = (
    graph, scene, tree, drawn, names, heads, camera=None, paths=Vec::new(), seed=None, forces=None
))]
#[allow(clippy::too_many_arguments)]
pub fn open_levels<'py>(
    py: Python<'py>,
    graph: &Graph,
    mut scene: PyRefMut<'_, Scene>,
    tree: PyRef<'_, BlockTree>,
    drawn: Vec<Option<usize>>,
    names: Vec<Option<String>>,
    heads: Vec<Option<String>>,
    camera: Option<(Option<f64>, Option<f64>, f64)>,
    paths: Vec<Vec<String>>,
    seed: Option<Seed>,
    forces: Option<&Bound<'py, PyDict>>,
) -> PyResult<()> {
    let value_error = |text: String| PyValueError::new_err(text);
    match &scene.opening {
        None => {
            return Err(value_error(
                "the scene opens from SceneBuilder.scene(opened=True)".to_string(),
            ))
        }
        Some(opening) if opening.laid => {
            return Err(value_error(
                "the scene's levels are open already".to_string(),
            ))
        }
        Some(opening) => {
            if let Some(hidden) = &opening.hidden {
                if hidden.len() != tree.ids.len() {
                    return Err(value_error(format!(
                        "the scene has {} members, and the tree {} nodes",
                        hidden.len(),
                        tree.ids.len()
                    )));
                }
            }
        }
    }
    check_levels(&scene, &tree, &drawn, &names, &heads)?;
    let forces = forces_from(PIECE_FORCES, forces)?;
    let seed = level_seed(seed);
    let (labels, names) = level_names(graph, &tree, names)?;
    // The children's colors, from the top blocks' as drawn before any is muted
    let Tops {
        top,
        colors,
        top_of_node,
    } = tops(&scene, &tree, &drawn);
    // With paths to open, the camera is at home where the view doesn't move it
    let camera = camera.or_else(|| (!paths.is_empty()).then_some((None, None, 1.0)));
    let (width, height, viewbox) = (scene.width, scene.height, scene.viewbox);
    let (hx, hy) = (viewbox.0 + viewbox.2 / 2.0, viewbox.1 + viewbox.3 / 2.0);
    let u = py_max(viewbox.2 / width, viewbox.3 / height);
    let camera = camera.map(|(x, y, zoom)| (x.unwrap_or(hx), y.unwrap_or(hy), zoom));
    if let Some((cx, cy, zoom)) = camera {
        if !(zoom.is_finite() && zoom > 0.0 && cx.is_finite() && cy.is_finite()) {
            return Err(value_error(format!(
                "the camera is at a finite point with a zoom more than 0, not {:?}",
                (cx, cy, zoom)
            )));
        }
    }

    let scene = &mut *scene;
    let mut opening = scene.opening.take().expect("checked above");
    let (n, m) = (opening.nodes, opening.edges);
    let nb = tree.parent.len();
    let shown: Vec<bool> = colors.iter().map(Option::is_some).collect();

    // The blocks with none of their members shown, which don't open and are drawn muted,
    // without their edges
    let mut empty = vec![false; nb];
    if let Some(hidden) = &opening.hidden {
        let mut shown_in = vec![0u64; nb];
        for (v, &h) in hidden.iter().enumerate() {
            if !h {
                shown_in[tree.home[v]] += 1;
            }
        }
        // A block's parent is numbered before it
        for b in (0..nb).rev() {
            if tree.parent[b] != NONE {
                shown_in[tree.parent[b]] += shown_in[b];
            }
        }
        for b in 0..nb {
            empty[b] = shown_in[b] == 0 && tree.sizes[b] > 0;
        }
    }
    let empty_at = |i: usize| top_of_node[i].is_some_and(|b| empty[b]);
    let muted = if empty.contains(&true) {
        let (fill, border) = &opening.muted;
        (
            color_index(&mut scene.colors, fill),
            color_index(&mut scene.colors, border),
        )
    } else {
        (0, 0)
    };
    for i in 0..n {
        if empty_at(i) {
            (scene.nodes.fill[i], scene.nodes.border[i]) = muted;
        }
    }
    let (src, tgt) = (&scene.edges.src, &scene.edges.tgt);
    scene
        .edges
        .order
        .retain(|&j| !empty_at(src[j]) && !empty_at(tgt[j]));

    // The summary's nodes hidden, which the builder left out of those drawn
    let mut hidden = vec![true; n];
    for &k in &scene.nodes.order {
        hidden[k] = false;
    }

    // The blocks to open, and their pieces laid out
    let tree_ref: &BlockTree = &tree;
    let mut placer = Placer::new(tree_ref, &top, forces, seed);
    let mut want: Vec<usize> = Vec::new();
    if let Some((cx, cy, zoom)) = camera {
        let nodes = &scene.nodes;
        let mut pinned = vec![false; nb];
        let mut children_of: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for b in 0..nb {
            children_of.entry(tree.parent[b]).or_default().push(b);
        }
        for path in &paths {
            let mut p = NONE;
            for name in path {
                let found = children_of
                    .get(&p)
                    .and_then(|cs| cs.iter().find(|&&c| names[c] == *name && shown[c]));
                let Some(&b) = found else { break };
                pinned[b] = true;
                p = b;
            }
        }
        let f = |v: f64| v as f32 as f64;
        let seeds: Vec<(usize, f64, f64, f64)> = (0..n)
            .filter(|&i| !hidden[i])
            .filter_map(|i| {
                top_of_node[i].map(|b| (b, f(nodes.x[i]), f(nodes.y[i]), f(nodes.r[i])))
            })
            .collect();
        let view = View {
            cx,
            cy,
            px: zoom / u,
            cw: width,
            ch: height,
        };
        want = py.allow_threads(|| {
            level_want(
                tree_ref,
                &mut placer,
                &seeds,
                n,
                &view,
                &pinned,
                &shown,
                &empty,
            )
        });
        want.sort_unstable();
    }
    let any_open = !want.is_empty();
    let mut open = vec![false; nb];
    for &b in &want {
        open[b] = true;
    }

    // Each node's block (None for a node of the graph), top node of the summary and parent's
    // disc, and each block's disc and first child
    let mut block: Vec<Option<usize>> = top_of_node.clone();
    let mut root: Vec<usize> = (0..n).collect();
    let mut disc: Vec<Option<usize>> = vec![None; nb];
    for (i, b) in top_of_node.iter().enumerate() {
        if let Some(b) = *b {
            disc[b] = Some(i);
        }
    }
    let mut first = vec![0usize; nb];
    let keys = tip_keys(py);
    let tip_heads = tip_heads(py, &heads);
    let member_colors = scene
        .members
        .as_ref()
        .and_then(|mb| mb.color.as_ref())
        .map(|(fill, border)| (fill.clone(), border.clone()));
    let label_colors = scene.labels.as_ref().map(|l| l.colors.clone());
    let mut texts: Vec<String> = Vec::new();
    let mut label_color: Vec<usize> = Vec::new();
    {
        let nodes = &mut scene.nodes;
        let mut faded = Vec::new();
        for &b in &want {
            let piece = &tree.pieces[b];
            let up = disc[b].expect("a block open has its disc drawn");
            faded.push(up);
            first[b] = nodes.x.len();
            let (at, radius) = placer.children(b);
            let (x, y, r) = (nodes.x[up], nodes.y[up], nodes.r[up]);
            let (fill, border, _) = colors[b].expect("a block open is drawn");
            let tips = block_tips(py, graph, &tree, b, &names, &labels, &tip_heads, &keys)?;
            nodes.tips.extend(tips.attrs_json()?);
            for (j, (p, rel)) in at.iter().zip(radius).enumerate() {
                let k = nodes.x.len();
                nodes.x.push(x + r * p[0] as f32 as f64);
                nodes.y.push(y + r * p[1] as f32 as f64);
                nodes.r.push(r * *rel as f32 as f64);
                let top = root[up];
                root.push(top);
                nodes.border_width.push(nodes.border_width[top]);
                nodes.border_opacity.push(nodes.border_opacity[top]);
                if let Some(colors) = &label_colors {
                    label_color.push(colors[top]);
                }
                match piece.blocks.get(j) {
                    Some(&c) => {
                        block.push(Some(c));
                        disc[c] = Some(k);
                        let (fill, border) = if empty[c] {
                            muted
                        } else {
                            (fill as usize, border as usize)
                        };
                        nodes.fill.push(fill);
                        nodes.border.push(border);
                        nodes.ids.push(names[c].clone());
                        texts.push(names[c].clone());
                        hidden.push(hidden[top]);
                    }
                    None => {
                        let v = piece.nodes[j - piece.blocks.len()];
                        block.push(None);
                        let (fill, border) = match &member_colors {
                            Some((fill, border)) => (fill[v], border[v]),
                            None => (fill as usize, border as usize),
                        };
                        nodes.fill.push(fill);
                        nodes.border.push(border);
                        nodes.ids.push(tree.ids[v].to_string());
                        texts.push(labels[v].clone());
                        let gone = opening.hidden.as_ref().is_some_and(|h| h[v]);
                        hidden.push(hidden[top] || gone);
                    }
                }
            }
        }
        // Each open disc faded to its outline
        if any_open {
            nodes.fill_opacity = vec![1.0; nodes.x.len()];
            for k in faded {
                if !hidden[k] {
                    nodes.fill_opacity[k] = OPEN_FILL;
                }
            }
        }
    }
    let count = scene.nodes.x.len();
    let gone = |k: usize| hidden[k] || block[k].is_some_and(|b| empty[b]);

    // The edges: the summary's between two closed top blocks, each open block's among its
    // children that are closed, and those out of its children that are closed to the outermost
    // closed block that holds the other end, or the node there where its block is open, each
    // pair of ends once
    let directed = scene.directed;
    let mut merged = Merged {
        directed,
        ..Merged::default()
    };
    let is_open = |i: usize| top_of_node[i].is_some_and(|b| open[b]);
    let mut own = vec![false; m];
    if any_open {
        let edges = &mut scene.edges;
        for j in 0..m {
            let (a, b) = (edges.src[j], edges.tgt[j]);
            if is_open(a) || is_open(b) {
                continue;
            }
            // Parallel edges are one
            if merged.add(a, b, 0) {
                own[j] = true;
                if !directed && a > b {
                    (edges.src[j], edges.tgt[j]) = (b, a);
                    if let Some(route) = &mut edges.route[j] {
                        route.reverse();
                    }
                }
            }
        }
        edges.order.retain(|&j| own[j]);
    }
    let own_count = merged.ends.len();
    let holds = |a: usize, b: usize| a <= b && b < tree.ends[a];
    let slot = slots(&tree);
    for &b in &want {
        let piece = &tree.pieces[b];
        let (f, nbk) = (first[b], piece.blocks.len());
        let shut = |x: usize| x >= nbk || !open[piece.blocks[x]];
        for &(a, c, count) in &piece.edges {
            if shut(a) && shut(c) {
                merged.add(f + a, f + c, count);
            }
        }
        for &(x, hb, node, from, into) in outside(tree_ref, b, &shown) {
            if !shut(x) {
                continue;
            }
            // The outermost closed block of those that hold `hb`, `hb` among them
            let mut t = None;
            let mut at = hb;
            while at != NONE {
                if !open[at] {
                    t = Some(at);
                }
                at = tree.parent[at];
            }
            let (other, held) = match t {
                Some(t) => (disc[t], tree.parent[t]),
                None if node != NONE => (Some(first[hb] + slot[node] as usize), hb),
                None => continue,
            };
            let Some(other) = other else { continue };
            if !(held == NONE || holds(held, b) || x >= nbk && t.is_some() || b < held) {
                continue;
            }
            if !directed {
                merged.add(f + x, other, from + into);
            } else {
                if from > 0 {
                    merged.add(f + x, other, from);
                }
                if into > 0 {
                    merged.add(other, f + x, into);
                }
            }
        }
    }
    let most = most_links(&tree, &colors).max(1) as f64;
    let edge_color = if own_count < merged.ends.len() {
        color_index(&mut scene.colors, &opening.edge)
    } else {
        0
    };
    {
        let edges = &mut scene.edges;
        let arrow = if directed { "→" } else { "—" };
        let name = |k: usize| {
            if k < n {
                opening.texts[k].as_str()
            } else {
                texts[k - n].as_str()
            }
        };
        let (edge_key, links_key) = (
            opening.edge_tips.key("edge"),
            opening.edge_tips.key("links"),
        );
        let Merged { ends, links, .. } = &merged;
        for e in own_count..ends.len() {
            let (a, b) = ends[e];
            let i = edges.src.len();
            edges.src.push(a);
            edges.tgt.push(b);
            edges.color.push(edge_color);
            let share = py_min(2.5, py_max(0.5, 2.5 * links[e] as f64 / most));
            edges.width.push(opening.edge_width * share);
            let seen = !(gone(a) || gone(b));
            edges
                .opacity
                .push(if seen { opening.edge_opacity } else { 0.0 });
            edges.bow.push(opening.bow);
            edges.loop_size.push(1.0);
            edges.route.push(None);
            if seen {
                edges.order.push(i);
            }
            let row = [
                (
                    edge_key,
                    Cell::Text(format!("{} {arrow} {}", name(a), name(b))),
                ),
                (links_key, Cell::Int(links[e])),
            ];
            opening.edge_tips.push(&row)?;
            if let Some(labels) = &mut scene.edge_labels {
                labels.push(None);
            }
        }
    }

    // At the camera, moved and scaled about the frame's middle, the nodes growing with the zoom,
    // as the viewer's do with the levels, and their borders as wide as at home, though at most
    // half their radii
    if let Some((cx, cy, zoom)) = camera {
        let at = |x: f64, y: f64| (hx + (x - cx) * zoom, hy + (y - cy) * zoom);
        let nodes = &mut scene.nodes;
        for k in 0..count {
            (nodes.x[k], nodes.y[k]) = at(nodes.x[k], nodes.y[k]);
            nodes.border_width[k] = py_min(nodes.border_width[k], 0.5 * nodes.r[k] * zoom);
            nodes.r[k] *= zoom;
        }
        let edges = &mut scene.edges;
        for route in edges.route.iter_mut().flatten() {
            for p in route.iter_mut() {
                *p = at(p.0, p.1);
            }
        }
        // The arrowheads grow with the zoom, up to three times, though no longer than their
        // nodes are across
        if directed {
            edges.head = (0..edges.src.len())
                .map(|i| {
                    let (w, t) = (edges.width[i], edges.tgt[i]);
                    let base = py_max(w / 1.2, 0.6);
                    let zoomed = zoom.min(nodes.r[t] / (4.0 * base)).clamp(1.0, 3.0);
                    if zoomed != 1.0 {
                        1.2 * base * zoomed
                    } else {
                        w
                    }
                })
                .collect();
        }
    }

    // Drawn: the summary's nodes in its order, then the children over them, and what is out of
    // sight left out
    let seen = (
        hx - width * u / 2.0,
        hy - height * u / 2.0,
        hx + width * u / 2.0,
        hy + height * u / 2.0,
    );
    let overlaps = |x0: f64, y0: f64, x1: f64, y1: f64| {
        x1 >= seen.0 && x0 <= seen.2 && y1 >= seen.1 && y0 <= seen.3
    };
    {
        let nodes = &mut scene.nodes;
        nodes.order.extend((n..count).filter(|&k| !hidden[k]));
        if camera.is_some() {
            let (x, y, r, bw) = (&nodes.x, &nodes.y, &nodes.r, &nodes.border_width);
            let in_sight = |k: usize| {
                let reach = r[k] + bw[k];
                overlaps(x[k] - reach, y[k] - reach, x[k] + reach, y[k] + reach)
            };
            nodes.order.retain(|&k| in_sight(k));
            let edges = &mut scene.edges;
            let curved = scene.curved;
            let edge_in_sight = |i: usize| {
                let (a, b) = (edges.src[i], edges.tgt[i]);
                let (mut x0, mut x1) = (py_min(x[a], x[b]), py_max(x[a], x[b]));
                let (mut y0, mut y1) = (py_min(y[a], y[b]), py_max(y[a], y[b]));
                for &(wx, wy) in edges.route[i].iter().flatten() {
                    (x0, x1, y0, y1) = (
                        py_min(x0, wx),
                        py_max(x1, wx),
                        py_min(y0, wy),
                        py_max(y1, wy),
                    );
                }
                // How far a curve or a loop can reach past its ends
                let pad = if a == b {
                    r[a] * (1.0 + 5.0 * edges.loop_size[i])
                } else {
                    let bow = if curved {
                        0.2 + edges.bow[i]
                    } else {
                        edges.bow[i]
                    };
                    (x[a] - x[b]).hypot(y[a] - y[b]) * bow.abs()
                } + edges.width[i]
                    + 1.0;
                overlaps(x0 - pad, y0 - pad, x1 + pad, y1 + pad)
            };
            let order: Vec<usize> = edges
                .order
                .iter()
                .copied()
                .filter(|&i| edge_in_sight(i))
                .collect();
            edges.order = order;
        }
        if let Some(texts) = &mut scene.edge_labels {
            let mut drawn = vec![false; texts.len()];
            for &i in &scene.edges.order {
                drawn[i] = true;
            }
            for (text, drawn) in texts.iter_mut().zip(drawn) {
                if !drawn {
                    *text = None;
                }
            }
        }
    }

    // The labels: the children's too, those of the deepest blocks first, chosen again at the
    // camera in their size in pixels, as many as don't overlap with blocks open
    if let Some(labels) = &mut scene.labels {
        labels.texts.extend(texts);
        labels.colors.extend(label_color);
        labels.shown.resize(count, false);
        if any_open {
            let mut order = Vec::with_capacity(count);
            for &b in want.iter().rev() {
                let f = first[b];
                order.extend(
                    child_label_order(&tree, b, &shown)
                        .into_iter()
                        .map(|j| f + j),
                );
            }
            order.extend_from_slice(&labels.order);
            labels.order = order;
        }
        if labels.show && camera.is_some() {
            let nodes = &scene.nodes;
            let font = labels.font_size * u;
            let masked: Vec<String> = (0..count)
                .map(|k| {
                    let text = &labels.texts[k];
                    let half = text.chars().count() as f64 * font * labels::CHAR_W / 2.0;
                    let top = nodes.y[k] + nodes.r[k] + 2.0;
                    let (x, y) = (nodes.x[k], top);
                    if hidden[k] || !overlaps(x - half, y, x + half, y + 1.25 * font) {
                        String::new()
                    } else {
                        text.clone()
                    }
                })
                .collect();
            let limit = if any_open {
                Some(labels.limit.unwrap_or(usize::MAX))
            } else {
                labels.limit
            };
            let (x, y, r) = (&nodes.x, &nodes.y, &nodes.r);
            let mut shown = labels::choose(&masked, x, y, r, font, &labels.order, limit, None);
            for (s, text) in shown.iter_mut().zip(&masked) {
                *s &= !text.is_empty();
            }
            labels.shown = shown;
            labels.font_size = font;
        }
    }

    // Lean past as many nodes or edges drawn as the builder's, and the edges' tooltips written
    // for it or not
    let lean =
        scene.nodes.order.len() > opening.lean_min || scene.edges.order.len() > opening.lean_min;
    scene.lean = lean;
    if lean {
        scene.edge_tip_table = Some(opening.edge_tips.table());
        scene.edges.tips = Vec::new();
    } else {
        scene.edge_tip_table = None;
        scene.edges.tips = opening.edge_tips.attrs();
    }
    opening.laid = true;
    scene.opening = Some(opening);
    Ok(())
}

/// The edges of the levels drawn, by their ends, an undirected edge's in order, each pair of
/// ends once: each one's ends, and the links that it draws
#[derive(Default)]
struct Merged {
    directed: bool,
    index: FxHashMap<(usize, usize), usize>,
    ends: Vec<(usize, usize)>,
    links: Vec<u64>,
}

impl Merged {
    /// `count` links more between `a` and `b`, and whether they are a new pair of ends
    fn add(&mut self, a: usize, b: usize, count: u64) -> bool {
        let (a, b) = if !self.directed && a > b {
            (b, a)
        } else {
            (a, b)
        };
        let fresh = !self.index.contains_key(&(a, b));
        let e = *self.index.entry((a, b)).or_insert(self.ends.len());
        if fresh {
            self.ends.push((a, b));
            self.links.push(0);
        }
        self.links[e] += count;
        fresh
    }
}

/// The place of `pair` in the scene's table of `colors`, which gains it if it hasn't it
fn color_index(colors: &mut Vec<Pair>, pair: &Pair) -> usize {
    colors.iter().position(|c| c == pair).unwrap_or_else(|| {
        colors.push(pair.clone());
        colors.len() - 1
    })
}

/// The camera as `level_want()` takes it: the point at the middle, the pixels per unit and the
/// size in pixels
struct View {
    cx: f64,
    cy: f64,
    px: f64,
    cw: f64,
    ch: f64,
}

/// The blocks to open, as the viewer's `levelWant()` finds them for a view of the summary, with
/// none open before: from the top blocks of the summary's nodes shown (`seeds`, each one's block
/// and disc as the payload has it, of `n` nodes), the largest on screen first, those `pinned`
/// before all, each one in sight and more than `OPEN_PX` in radius, or pinned, and drawn
/// (`shown`), unless it is `empty`, while the nodes drawn fit in `OPEN_MAX`. Each block's piece
/// is laid out by `placer` as it opens, which places its child blocks
#[allow(clippy::too_many_arguments)]
fn level_want(
    tree: &BlockTree,
    placer: &mut Placer<'_>,
    seeds: &[(usize, f64, f64, f64)],
    n: usize,
    v: &View,
    pinned: &[bool],
    shown: &[bool],
    empty: &[bool],
) -> Vec<usize> {
    let mut heap = Heap::default();
    let push = |heap: &mut Heap, b: usize, x: f64, y: f64, r: f64| {
        let key = if pinned[b] { f64::INFINITY } else { r };
        heap.push((key, b, x, y, r));
    };
    for &(b, x, y, r) in seeds {
        push(&mut heap, b, x, y, r);
    }
    let mut want = Vec::new();
    let mut count = n;
    while let Some((_, b, x, y, r)) = heap.pop() {
        let size = r * v.px;
        let sx = v.cw / 2.0 + (x - v.cx) * v.px;
        let sy = v.ch / 2.0 + (y - v.cy) * v.px;
        let seen = sx + size > 0.0 && sx - size < v.cw && sy + size > 0.0 && sy - size < v.ch;
        if empty[b] || !pinned[b] && (!seen || size <= OPEN_PX) {
            continue;
        }
        let piece = &tree.pieces[b];
        let children = piece.blocks.len() + piece.nodes.len();
        if !shown[b] || count + children > OPEN_MAX {
            continue;
        }
        count += children;
        want.push(b);
        placer.lay(b);
        let (at, radius) = placer.children(b);
        for (j, &c) in piece.blocks.iter().enumerate() {
            let (cx, cy, cr) = (at[j][0] as f32, at[j][1] as f32, radius[j] as f32);
            push(
                &mut heap,
                c,
                x + r * cx as f64,
                y + r * cy as f64,
                r * cr as f64,
            );
        }
    }
    want
}

/// The blocks waiting to open, as `levelWant()`'s heap holds them, so that of those of a size
/// they are taken in its order: each one's key (its radius, or infinite where pinned), block and
/// disc
#[derive(Default)]
struct Heap {
    items: Vec<(f64, usize, f64, f64, f64)>,
}

impl Heap {
    fn above(&self, i: usize, j: usize) -> bool {
        self.items[i].0 > self.items[j].0
    }

    fn push(&mut self, item: (f64, usize, f64, f64, f64)) {
        self.items.push(item);
        let mut i = self.items.len() - 1;
        while i > 0 && self.above(i, (i - 1) >> 1) {
            self.items.swap(i, (i - 1) >> 1);
            i = (i - 1) >> 1;
        }
    }

    fn pop(&mut self) -> Option<(f64, usize, f64, f64, f64)> {
        let last = self.items.pop()?;
        if self.items.is_empty() {
            return Some(last);
        }
        let top = std::mem::replace(&mut self.items[0], last);
        let mut i = 0;
        loop {
            let (a, b) = (2 * i + 1, 2 * i + 2);
            let k = if b < self.items.len() && self.above(b, a) {
                b
            } else {
                a
            };
            if k >= self.items.len() || !self.above(k, i) {
                break;
            }
            self.items.swap(i, k);
            i = k;
        }
        Some(top)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_heap_takes_the_largest_first() {
        let mut heap = Heap::default();
        for (b, r) in [3.0, 1.0, f64::INFINITY, 2.0, 5.0, 4.0]
            .into_iter()
            .enumerate()
        {
            heap.push((r, b, 0.0, 0.0, r));
        }
        let mut order = Vec::new();
        while let Some((_, b, ..)) = heap.pop() {
            order.push(b);
        }
        assert_eq!(order, [2, 4, 5, 0, 3, 1]);
    }
}
