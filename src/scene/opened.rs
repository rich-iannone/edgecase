// A summary's levels open in SVG and in images, as the viewer opens them: the blocks that a
// view names (`plot(view={"open": ...})`), and those it shows large enough, drawn with their
// children inside their faded discs, and the edges among what is drawn, as `levelWant()`,
// `levelScene()` and `placeLevels()` in `static/viewer.js` make them, so that a view found by
// zooming in the viewer prints as it was seen. In 3D, the blocks are spheres in the layout, and
// what opens and how it is drawn go by the camera's perspective
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rustc_hash::FxHashMap;

use super::chunks::{
    block_tips, check_levels, child_label_order, level_names, level_seed, most_links, outside,
    slots, tip_heads, tip_keys, tops, Tops,
};
use super::color::{mix, Pair};
use super::geometry::{py_max, py_min};
use super::labels;
use super::space::{Eye, FADE_MAX, FADE_STEPS};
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

/// The blocks of `tree` that the summary `scene` opens into (see `level_host()`, which takes
/// `drawn`, `names`, `heads`, `seed` and `forces` as this does), opened in it as the viewer
/// opens them at `camera`, (x, y, zoom) as `SceneBuilder.scene()` takes it: those that `paths`
/// names, each by its name and those of the blocks that hold it, from the top, and those whose
/// discs are in sight and large enough on screen, the largest first, while the nodes drawn are
/// few enough. The scene is from `SceneBuilder.scene(opened=True)` at home, without a camera,
/// and is then drawn at `camera`, its nodes growing with the zoom as the viewer's do with the
/// levels. Without a camera, no block opens, and the blocks with none of their members shown
/// are muted, as with one.
///
/// In 3D, `turn` is the camera's (z, yaw, pitch), as `SceneBuilder.scene()` takes it, each None
/// for the home camera's, and the camera's (x, y) are its target's. A block opens by its
/// sphere's radius as the camera sees it, and the scene is drawn again as it sees it: the nodes
/// growing with the zoom and their perspective, drawn far to near, those behind the target
/// faded.
#[pyfunction]
#[pyo3(signature = (
    graph, scene, tree, drawn, names, heads, camera=None, paths=Vec::new(), seed=None, forces=None,
    turn=None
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
    turn: Option<(Option<f64>, Option<f64>, Option<f64>)>,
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
    let space = scene.space;
    if turn.is_some() && space.is_none() {
        return Err(value_error(
            "a turn is of a 3D scene, with a space".to_string(),
        ));
    }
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
    let (mid_x, mid_y) = space.map_or((hx, hy), |sp| (sp.center[0], sp.center[1]));
    let camera = camera.map(|(x, y, zoom)| (x.unwrap_or(mid_x), y.unwrap_or(mid_y), zoom));
    // In 3D, the eye at the camera, which targets its (x, y) and the turn's z
    let mut eye = None;
    match (space, camera) {
        (Some(sp), Some((cx, cy, zoom))) => {
            let (z, yaw, pitch) = turn.unwrap_or((None, None, None));
            let target = [cx, cy, z.unwrap_or(sp.center[2])];
            let (yaw, pitch) = (yaw.unwrap_or(sp.yaw), pitch.unwrap_or(sp.pitch));
            if !(zoom.is_finite()
                && zoom > 0.0
                && target.iter().all(|v| v.is_finite())
                && yaw.is_finite()
                && pitch.is_finite())
            {
                return Err(value_error(format!(
                    "the camera is at a finite point and turn with a zoom more than 0, not {:?}",
                    (target, yaw, pitch, zoom)
                )));
            }
            eye = Some(sp.eye(target, yaw, pitch, zoom));
        }
        (None, Some((cx, cy, zoom))) => {
            if !(zoom.is_finite() && zoom > 0.0 && cx.is_finite() && cy.is_finite()) {
                return Err(value_error(format!(
                    "the camera is at a finite point with a zoom more than 0, not {:?}",
                    (cx, cy, zoom)
                )));
            }
        }
        _ => {}
    }

    let scene = &mut *scene;
    let mut opening = scene.opening.take().expect("checked above");
    let (n, m) = (opening.nodes, opening.edges);
    let nb = tree.parent.len();
    let shown: Vec<bool> = colors.iter().map(Option::is_some).collect();
    let world = opening.world.take();
    // In 3D at a camera, the nodes are in the layout until the eye sees them below (their
    // radii and border widths as before their perspective grows them), and their colors, as
    // before their depth fades them, are indexes of the world's palette, as `tops()` gives them
    let mut z: Vec<f64> = Vec::new();
    let mut palette: Vec<Pair> = Vec::new();
    if let (Some(w), Some(_)) = (&world, eye) {
        let nodes = &mut scene.nodes;
        (nodes.x, nodes.y, nodes.r) = (w.x.clone(), w.y.clone(), w.r.clone());
        z.clone_from(&w.z);
        nodes.border_width.clone_from(&w.border_width);
        (nodes.fill, nodes.border) = (w.fill.clone(), w.border.clone());
        if let Some(labels) = &mut scene.labels {
            labels.colors.clone_from(&w.label);
        }
        palette.clone_from(&w.palette);
    }
    let projected = eye.is_some();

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
        let table = if projected {
            &mut palette
        } else {
            &mut scene.colors
        };
        (color_index(table, fill), color_index(table, border))
    } else {
        (0, 0)
    };
    // In 3D at home, faded by their depth, as the builder faded them
    let home = space.map(|sp| sp.home());
    let mut fade_muted = world.as_ref().map(|w| {
        let (fill, border) = &opening.muted;
        Fader::new(vec![fill.clone(), border.clone()], &w.surface)
    });
    for i in 0..n {
        if !empty_at(i) {
            continue;
        }
        match (&world, home, &mut fade_muted) {
            (Some(w), Some(home), Some(fader)) if !projected => {
                let step = home
                    .see([w.x[i], w.y[i], w.z[i]])
                    .map_or(0, |seen| home.fade_step(seen.depth));
                let nodes = &mut scene.nodes;
                nodes.fill[i] = fader.index(&mut scene.colors, 0, step)?;
                nodes.border[i] = fader.index(&mut scene.colors, 1, step)?;
            }
            _ => (scene.nodes.fill[i], scene.nodes.border[i]) = muted,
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
    let dim = if space.is_some() { 3 } else { 2 };
    let mut placer = Placer::new(tree_ref, &top, dim, forces, seed);
    let mut want: Vec<usize> = Vec::new();
    if let Some((cx, cy, zoom)) = camera {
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
        // Each top block's disc as `tops()` has it
        let seeds: Vec<(usize, [f64; 3], f64)> = (0..n)
            .filter(|&i| !hidden[i])
            .filter_map(|i| {
                let b = top_of_node[i]?;
                let t = tree.top.iter().position(|&t| t == b)?;
                Some((b, top[t].0, top[t].1))
            })
            .collect();
        let view = View {
            cx,
            cy,
            px: zoom / u,
            cw: width,
            ch: height,
            eye: eye.map(|eye| (eye, hx, hy, u, zoom.sqrt())),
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
    // The open discs, and in 3D at a camera, the members' colors in the palette
    let mut faded = Vec::new();
    let mut member_at: FxHashMap<usize, usize> = FxHashMap::default();
    {
        let nodes = &mut scene.nodes;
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
                if projected {
                    z.push(z[up] + r * p[2] as f32 as f64);
                }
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
                            Some((fill, border)) if projected => {
                                let mut into = |c: usize| {
                                    *member_at.entry(c).or_insert_with(|| {
                                        color_index(&mut palette, &scene.colors[c])
                                    })
                                };
                                (into(fill[v]), into(border[v]))
                            }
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
            for &k in &faded {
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

    if let Some(labels) = &mut scene.labels {
        labels.texts.extend(texts);
        labels.colors.extend(label_color);
        labels.shown.resize(count, false);
    }

    // In 3D at the camera, as its eye sees them: the nodes growing with the zoom, as the
    // viewer's do with the levels, and with their perspective, and their borders with their
    // perspective, though at most half their radii; their colors, and their labels' where they
    // are shown, faded by their depth, as the edges are; and the arrowheads growing with the
    // nodes they point to, as the builder's do (see `SceneBuilder.scene()`)
    let mut behind = vec![false; count];
    let mut depth = vec![0.0; count];
    if let (Some(eye), Some(w), Some((_, _, zoom))) = (eye, &world, camera) {
        let root = zoom.sqrt();
        let mut fader = Fader::new(palette, &w.surface);
        let mut step = vec![0u8; count];
        let mut scale = vec![1.0; count];
        let nodes = &mut scene.nodes;
        for k in 0..count {
            match eye.see([nodes.x[k], nodes.y[k], z[k]]) {
                None => behind[k] = true,
                Some(seen) => {
                    (nodes.x[k], nodes.y[k]) = (seen.x, seen.y);
                    let r = nodes.r[k] * seen.grow * root;
                    nodes.border_width[k] =
                        py_min(nodes.border_width[k] * seen.grow / root, 0.5 * r);
                    nodes.r[k] = r;
                    (depth[k], step[k]) = (seen.depth, eye.fade_step(seen.depth));
                    scale[k] = seen.grow * root;
                }
            }
            nodes.fill[k] = fader.index(&mut scene.colors, nodes.fill[k], step[k])?;
            nodes.border[k] = fader.index(&mut scene.colors, nodes.border[k], step[k])?;
        }
        if let Some(labels) = &mut scene.labels {
            for k in 0..count {
                let at = if labels.show { step[k] } else { 0 };
                labels.colors[k] = fader.index(&mut scene.colors, labels.colors[k], at)?;
            }
        }
        let edges = &mut scene.edges;
        for i in 0..edges.src.len() {
            let (a, b) = (edges.src[i], edges.tgt[i]);
            let opacity = if i < m {
                w.opacity[i]
            } else {
                edges.opacity[i]
            };
            let at = eye.fade_step((depth[a] + depth[b]) / 2.0) as f64;
            let opacity = opacity * (1.0 - FADE_MAX * at / FADE_STEPS as f64);
            edges.opacity[i] = (opacity * 1000.0).round() / 1000.0;
        }
        if directed {
            edges.head = (0..edges.src.len())
                .map(|i| {
                    let (w, t) = (edges.width[i], edges.tgt[i]);
                    let base = py_max(w / 1.2, 0.6);
                    let least = py_min(1.0, scale[t] / zoom);
                    let zoomed = scale[t].min(nodes.r[t] / (4.0 * base)).clamp(least, 3.0);
                    if zoomed != 1.0 {
                        1.2 * base * zoomed
                    } else {
                        w
                    }
                })
                .collect();
        }
    }

    // At the camera, moved and scaled about the frame's middle, the nodes growing with the zoom,
    // as the viewer's do with the levels, and their borders as wide as at home, though at most
    // half their radii
    if let Some((cx, cy, zoom)) = camera.filter(|_| !projected) {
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
                !behind[k] && overlaps(x[k] - reach, y[k] - reach, x[k] + reach, y[k] + reach)
            };
            nodes.order.retain(|&k| in_sight(k));
            // In 3D, far to near
            if projected {
                nodes.order.sort_by(|&a, &b| depth[a].total_cmp(&depth[b]));
            }
            let edges = &mut scene.edges;
            let curved = scene.curved;
            let edge_in_sight = |i: usize| {
                let (a, b) = (edges.src[i], edges.tgt[i]);
                if behind[a] || behind[b] {
                    return false;
                }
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
            let mut order: Vec<usize> = edges
                .order
                .iter()
                .copied()
                .filter(|&i| edge_in_sight(i))
                .collect();
            if projected {
                let mid = |i: usize| depth[edges.src[i]] + depth[edges.tgt[i]];
                order.sort_by(|&i, &j| mid(i).total_cmp(&mid(j)));
            }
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
    // camera in their size in pixels, as many as don't overlap with blocks open, and in 3D,
    // none behind the nodes drawn nearer, but for the open discs
    if let Some(labels) = &mut scene.labels {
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
                    if hidden[k] || behind[k] || !overlaps(x - half, y, x + half, y + 1.25 * font) {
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
            let mut disc = vec![false; count];
            for &k in &faded {
                disc[k] = true;
            }
            let cover = projected.then(|| {
                let drawn = |k: usize| !hidden[k] && !behind[k] && !disc[k];
                labels::Cover::new(&masked, x, y, r, &depth, font, drawn)
            });
            let order = &labels.order;
            let mut shown = labels::choose(&masked, x, y, r, font, order, limit, cover.as_ref());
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

/// Colors of `palette` faded toward `surface` by the steps of a 3D scene's depth, each one
/// gained by the scene's table of colors once
struct Fader<'a> {
    palette: Vec<Pair>,
    surface: &'a Pair,
    done: FxHashMap<(usize, u8), usize>,
}

impl<'a> Fader<'a> {
    fn new(palette: Vec<Pair>, surface: &'a Pair) -> Self {
        Fader {
            palette,
            surface,
            done: FxHashMap::default(),
        }
    }

    /// The place in `colors` of the palette's color `c` faded by `step`
    fn index(&mut self, colors: &mut Vec<Pair>, c: usize, step: u8) -> PyResult<usize> {
        if let Some(&f) = self.done.get(&(c, step)) {
            return Ok(f);
        }
        let (l, d) = &self.palette[c];
        let t = FADE_MAX * step as f64 / FADE_STEPS as f64;
        let pair = (mix(l, &self.surface.0, t)?, mix(d, &self.surface.1, t)?);
        let f = color_index(colors, &pair);
        self.done.insert((c, step), f);
        Ok(f)
    }
}

/// The camera as `level_want()` takes it: the point at the middle, the pixels per unit and the
/// size in pixels, and in 3D, its eye, with the middle of the viewbox, the units per pixel and
/// the square root of the zoom
struct View {
    cx: f64,
    cy: f64,
    px: f64,
    cw: f64,
    ch: f64,
    eye: Option<(Eye, f64, f64, f64, f64)>,
}

impl View {
    /// Where on screen a disc at `p` of radius `r` is drawn, and its radius there, in pixels,
    /// None for one that the eye doesn't see
    fn project(&self, p: [f64; 3], r: f64) -> Option<(f64, f64, f64)> {
        let (cw, ch) = (self.cw / 2.0, self.ch / 2.0);
        match &self.eye {
            None => Some((
                cw + (p[0] - self.cx) * self.px,
                ch + (p[1] - self.cy) * self.px,
                r * self.px,
            )),
            Some((eye, hx, hy, u, root)) => {
                let seen = eye.see(p)?;
                Some((
                    cw + (seen.x - hx) / u,
                    ch + (seen.y - hy) / u,
                    r * seen.grow * root / u,
                ))
            }
        }
    }
}

/// The blocks to open, as the viewer's `levelWant()` finds them for a view of the summary, with
/// none open before: from the top blocks of the summary's nodes shown (`seeds`, each one's block
/// and disc as the payload has it, of `n` nodes), the largest on screen first, those `pinned`
/// before all, each one in sight and more than `OPEN_PX` in radius, or pinned, and drawn
/// (`shown`), unless it is `empty`, while the nodes drawn fit in `OPEN_MAX`. Each block's piece
/// is laid out by `placer` as it opens, which places its child blocks. In 3D, the blocks are
/// spheres, the largest as the eye sees them first, and one that it doesn't see doesn't open
#[allow(clippy::too_many_arguments)]
fn level_want(
    tree: &BlockTree,
    placer: &mut Placer,
    seeds: &[(usize, [f64; 3], f64)],
    n: usize,
    v: &View,
    pinned: &[bool],
    shown: &[bool],
    empty: &[bool],
) -> Vec<usize> {
    let mut heap = Heap::default();
    let push = |heap: &mut Heap, b: usize, p: [f64; 3], r: f64| {
        let key = if pinned[b] {
            f64::INFINITY
        } else if v.eye.is_some() {
            v.project(p, r).map_or(0.0, |(.., size)| size)
        } else {
            r
        };
        heap.push((key, b, p, r));
    };
    for &(b, p, r) in seeds {
        push(&mut heap, b, p, r);
    }
    let mut want = Vec::new();
    let mut count = n;
    while let Some((_, b, p, r)) = heap.pop() {
        let seen = v.project(p, r).is_some_and(|(sx, sy, size)| {
            size > OPEN_PX
                && sx + size > 0.0
                && sx - size < v.cw
                && sy + size > 0.0
                && sy - size < v.ch
        });
        if empty[b] || !pinned[b] && !seen {
            continue;
        }
        let piece = &tree.pieces[b];
        let children = piece.blocks.len() + piece.nodes.len();
        if !shown[b] || count + children > OPEN_MAX {
            continue;
        }
        count += children;
        want.push(b);
        placer.lay(tree, b);
        let (at, radius) = placer.children(b);
        for (j, &c) in piece.blocks.iter().enumerate() {
            let f = |d: usize| p[d] + r * at[j][d] as f32 as f64;
            push(
                &mut heap,
                c,
                [f(0), f(1), f(2)],
                r * radius[j] as f32 as f64,
            );
        }
    }
    want
}

/// A block waiting to open: its key (its radius, in 3D as the eye sees it, or infinite where
/// pinned), and the block and its disc
type Waiting = (f64, usize, [f64; 3], f64);

/// The blocks waiting to open, as `levelWant()`'s heap holds them, so that of those of a size
/// they are taken in its order
#[derive(Default)]
struct Heap {
    items: Vec<Waiting>,
}

impl Heap {
    fn above(&self, i: usize, j: usize) -> bool {
        self.items[i].0 > self.items[j].0
    }

    fn push(&mut self, item: Waiting) {
        self.items.push(item);
        let mut i = self.items.len() - 1;
        while i > 0 && self.above(i, (i - 1) >> 1) {
            self.items.swap(i, (i - 1) >> 1);
            i = (i - 1) >> 1;
        }
    }

    fn pop(&mut self) -> Option<Waiting> {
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
            heap.push((r, b, [0.0; 3], r));
        }
        let mut order = Vec::new();
        while let Some((_, b, ..)) = heap.pop() {
            order.push(b);
        }
        assert_eq!(order, [2, 4, 5, 0, 3, 1]);
    }
}
