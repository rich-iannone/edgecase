// A large graph's SVG and images drawn as the viewer draws it (W16): where a group of its nodes
// (see `groups.rs`) is small at the camera, as one stand-in, a disc at its nodes' middle as wide
// as they spread, in their mean colors, which thins toward its edge, and its edges drawn once
// each, between what is drawn of their ends, one between the same two where one is a stand-in
// as one edge for all of them. What is cut, how far each thing fades, and what each looks like
// follow `standFor()`, `standCut()`, `standSteps()` and `placeStands()` in `static/viewer.js`,
// so that a view printed is the view the viewer drew there
use pyo3::prelude::*;
use rustc_hash::{FxHashMap, FxHashSet};

use super::color::{mix, oklab, oklab_hex, Pair};
use super::css;
use super::geometry::{py_max, py_min};
use super::groups::{Groups, Stats};
use super::labels;
use super::space::{Eye, Seen, FADE_MAX, FADE_STEPS};
use super::tips::{Cell, Written};
use super::Scene;

/// A group whose radius on screen is under `STAND_PX` CSS pixels is drawn as its stand-in, and
/// one under `STAND_BAND` times that fades in as its stand-in nears it, as the viewer's do
const STAND_PX: f64 = 8.0;
const STAND_BAND: f64 = 1.5;

/// What the builder has for the stand-ins, of the nodes before the camera drew them: the groups,
/// built from `at`, the nodes' positions in the layout (`z` 0 in 2D); in 3D the eye, and in 2D
/// the camera's move (the frame's middle, the point it puts there and the zoom), all 1 for none;
/// whether there is a camera, which culls what is out of `seen`, the box in sight, and `u`, the
/// frame's units per pixel; the nodes' radii and border widths, their fills, borders and label
/// colors (indexes of `pairs`) before their depth faded them, and the background they fade
/// toward; the edges' opacities before their depth faded them (empty in 2D, for the scene's);
/// what the filters hide; in 3D, each node's depth, whether it is behind the eye and how much
/// it grows; the nodes' labels, highlight levels and degrees; the cluster's name and its values'
/// names; the edges' tooltips, written; and the most nodes or edges drawn before the SVG is lean
pub struct Stand<'a> {
    pub groups: Groups,
    pub at: &'a [[f64; 3]],
    pub eye: Option<Eye>,
    pub flat: (f64, f64, f64, f64, f64),
    pub camera: bool,
    pub seen: (f64, f64, f64, f64),
    pub u: f64,
    pub radii: &'a [f64],
    pub border_width: &'a [f64],
    pub fill: &'a [usize],
    pub border: &'a [usize],
    pub label: &'a [usize],
    pub pairs: &'a [Pair],
    pub surface: &'a Pair,
    pub opacity: &'a [f64],
    pub node_hidden: &'a [bool],
    pub edge_hidden: &'a [bool],
    pub depth: &'a [f64],
    pub behind: &'a [bool],
    pub grow: &'a [f64],
    pub texts: &'a [String],
    pub node_level: Option<&'a [u8]>,
    pub edge_level: Option<&'a [u8]>,
    pub degree: &'a [usize],
    pub cluster: Option<(String, Vec<String>)>,
    pub edge_tips: Written,
    pub lean_min: usize,
}

/// Where each group of the tree of `parent` ends: the place after its last descendant
fn ends(parent: &[u32]) -> Vec<usize> {
    let mut end: Vec<usize> = (1..=parent.len()).collect();
    for g in (0..parent.len()).rev() {
        if let Some(p) = (parent[g] as usize).checked_sub(1) {
            end[p] = end[p].max(end[g]);
        }
    }
    end
}

/// The cut through the tree of `parent` at the groups' radii on screen, `size` (in CSS pixels,
/// infinite where the eye doesn't see them), as `standCut()` makes it: 2 for a group drawn as its
/// stand-in, 1 for one fading in, and 0 for the rest
fn cut(parent: &[u32], size: &[f64]) -> Vec<u8> {
    let (len, end) = (parent.len(), ends(parent));
    let mut cut = vec![0u8; len];
    let mut g = 0;
    while g < len {
        let small = size[g] < STAND_BAND * STAND_PX;
        if !small {
            g += 1;
            continue;
        }
        if size[g] < STAND_PX {
            cut[g] = 2;
        } else {
            cut[g] = 1;
            let mut h = g + 1;
            while h < end[g] {
                if size[h] < STAND_PX {
                    cut[h] = 2;
                    h = end[h];
                } else {
                    h += 1;
                }
            }
        }
        g = end[g];
    }
    cut
}

/// How far in a group fading in is at `size` on screen, as `standFade()` has it
fn stand_fade(size: f64) -> f64 {
    ((STAND_BAND * STAND_PX - size) / ((STAND_BAND - 1.0) * STAND_PX)).clamp(0.0, 1.0)
}

/// Each node's color of `colors` (indexes of `pairs`) in the light theme and the dark, as OKLab
/// and an alpha, read once for each color
fn labs(colors: &[usize], pairs: &[Pair]) -> PyResult<[Vec<[f64; 4]>; 2]> {
    let mut read: FxHashMap<usize, [[f64; 4]; 2]> = FxHashMap::default();
    let mut out = [
        Vec::with_capacity(colors.len()),
        Vec::with_capacity(colors.len()),
    ];
    for &c in colors {
        let both = match read.get(&c) {
            Some(&both) => both,
            None => {
                let lab = |color: &str| -> PyResult<[f64; 4]> {
                    let [r, g, b, a] = css::parse(color)?;
                    let [l, x, y] = oklab([r as f64, g as f64, b as f64]);
                    Ok([l, x, y, a as f64])
                };
                let both = [lab(&pairs[c].0)?, lab(&pairs[c].1)?];
                read.insert(c, both);
                both
            }
        };
        out[0].push(both[0]);
        out[1].push(both[1]);
    }
    Ok(out)
}

/// The place of `pair` in the scene's table of `colors`, which gains it if it hasn't it
fn color_index(colors: &mut Vec<Pair>, at: &mut FxHashMap<Pair, usize>, pair: Pair) -> usize {
    *at.entry(pair).or_insert_with_key(|pair| {
        colors.push(pair.clone());
        colors.len() - 1
    })
}

/// What a camera cuts of the groups of `tree`: of the nodes shown (`shown`) as they are in the
/// layout (`at`, with their radii `radii`), each group's stats, its radius as drawn and on screen
/// (in CSS pixels, `u` the frame's units per pixel), where the eye sees its middle (in 3D, at
/// `eye`; in 2D at `zoom`), and the cut
struct Cut {
    stats: Stats,
    radius: Vec<f64>,
    seen_at: Vec<Option<Seen>>,
    screen: Vec<f64>,
    cut: Vec<u8>,
}

fn cut_at(
    tree: &Groups,
    at: &[[f64; 3]],
    radii: &[f64],
    shown: &[bool],
    eye: Option<&Eye>,
    zoom: f64,
    u: f64,
) -> Cut {
    let len = tree.parent.len();
    let stats = tree.stats(at, Some(shown));
    let count = &stats.count;
    let size: Vec<f64> = tree
        .mean(|k| radii[k].powi(2), count, Some(shown))
        .into_iter()
        .map(f64::sqrt)
        .collect();
    // Each group's radius as drawn, from its spread as the eye sees it across, and on screen
    let (zoom, across) = match eye {
        Some(eye) => (eye.zoom(), 2.0 / 3.0),
        None => (zoom, 1.0),
    };
    let radius: Vec<f64> = (0..len)
        .map(|g| (across * stats.spread[g].powi(2) * zoom + size[g].powi(2)).sqrt())
        .collect();
    let seen_at: Vec<Option<Seen>> = match eye {
        Some(eye) => stats.middle.iter().map(|&p| eye.see(p)).collect(),
        None => Vec::new(),
    };
    let screen: Vec<f64> = (0..len)
        .map(|g| match (count[g], eye) {
            (0, _) => 0.0,
            (_, None) => radius[g] * zoom.sqrt() / u,
            (_, Some(_)) => seen_at[g].map_or(f64::INFINITY, |p| radius[g] * p.grow / u),
        })
        .collect();
    let cut = cut(&tree.parent, &screen);
    Cut {
        stats,
        radius,
        seen_at,
        screen,
        cut,
    }
}

/// What is drawn of the `n` nodes at a cut `c` of `tree`: the groups fading in, each group's
/// place among them, of the one that holds it or is it, and the group drawn whole that holds it
/// or is it; how far in each one fading in is; the stand-ins drawn, each a row after the nodes,
/// in the groups' order, and each group's row (`usize::MAX` for none); and each row's whether
/// it is drawn and how far in
struct Drawn<'a> {
    of: &'a [u32],
    fading: Vec<usize>,
    fades: Vec<Option<usize>>,
    whole: Vec<Option<usize>>,
    fade_of: Vec<f64>,
    stands: Vec<usize>,
    slot: Vec<usize>,
    listed: Vec<bool>,
    weight: Vec<f64>,
}

impl<'a> Drawn<'a> {
    fn new(tree: &'a Groups, c: &Cut, shown: &[bool]) -> Self {
        let (n, len) = (tree.of.len(), tree.parent.len());
        let (cut, count) = (&c.cut, &c.stats.count);
        let mut fading = Vec::new();
        let (mut fades, mut whole) = (vec![None; len], vec![None; len]);
        for g in 0..len {
            let p = (tree.parent[g] as usize).checked_sub(1);
            if cut[g] == 1 {
                fading.push(g);
            }
            fades[g] = if cut[g] == 1 {
                Some(fading.len() - 1)
            } else {
                p.and_then(|p| fades[p])
            };
            whole[g] = if cut[g] == 2 {
                Some(g)
            } else {
                p.and_then(|p| whole[p])
            };
        }
        let fade_of: Vec<f64> = fading.iter().map(|&g| stand_fade(c.screen[g])).collect();
        let mut slot = vec![usize::MAX; len];
        let mut stands = Vec::new();
        for g in 0..len {
            if cut[g] > 0 && count[g] > 0 {
                slot[g] = n + stands.len();
                stands.push(g);
            }
        }
        // A stand-in fading in as far as its group, and what one holds the rest of the way
        let rows = n + stands.len();
        let mut listed = vec![false; rows];
        let mut weight = vec![0.0; rows];
        for (q, &g) in stands.iter().enumerate() {
            listed[n + q] = true;
            weight[n + q] = match (cut[g], fades[g]) {
                (1, Some(f)) => fade_of[f],
                (_, Some(f)) => 1.0 - fade_of[f],
                _ => 1.0,
            };
        }
        let mut d = Drawn {
            of: &tree.of,
            fading,
            fades,
            whole,
            fade_of,
            stands,
            slot,
            listed,
            weight,
        };
        for i in 0..n {
            let g = d.group_of(i);
            if !shown[i] || g.is_some_and(|g| d.whole[g].is_some()) {
                continue;
            }
            d.listed[i] = true;
            d.weight[i] = match g.and_then(|g| d.fades[g]) {
                Some(f) => 1.0 - d.fade_of[f],
                None => 1.0,
            };
        }
        d
    }

    fn group_of(&self, i: usize) -> Option<usize> {
        (self.of[i] as usize).checked_sub(1)
    }

    /// What is drawn of node i, with the groups fading in drawn as what they hold
    fn inner(&self, i: usize) -> usize {
        match self.group_of(i).and_then(|g| self.whole[g]) {
            Some(w) => self.slot[w],
            None => i,
        }
    }

    /// And with them drawn as themselves
    fn outer(&self, i: usize) -> usize {
        match self.group_of(i).and_then(|g| self.fades[g]) {
            Some(f) => self.slot[self.fading[f]],
            None => self.inner(i),
        }
    }
}

/// Whether the stand-ins of `tree` draw at most half of the nodes shown (`shown`) and half of
/// the edges between them (of `src` and `tgt`, those `drawn`) at home: in 3D from the home `eye`,
/// in 2D at zoom 1, with `u` the frame's units per pixel. Where the edges don't keep to the
/// groups, as with a graph laid out at random, those between stand-ins are about as many as those
/// they stand for, and more with those of the groups fading in drawn both ways
#[allow(clippy::too_many_arguments)]
pub fn pays(
    tree: &Groups,
    at: &[[f64; 3]],
    radii: &[f64],
    shown: &[bool],
    eye: Option<&Eye>,
    u: f64,
    (src, tgt, drawn): (&[usize], &[usize], &[bool]),
    directed: bool,
) -> bool {
    if tree.parent.is_empty() {
        return false;
    }
    let c = cut_at(tree, at, radii, shown, eye, 1.0, u);
    if !c.cut.iter().any(|&k| k > 0) {
        return false;
    }
    let d = Drawn::new(tree, &c, shown);
    let n = tree.of.len();
    let nodes = shown.iter().filter(|&&s| s).count();
    let rows = (0..d.listed.len())
        .filter(|&k| d.listed[k] && d.weight[k] > 0.0)
        .count();
    let (mut edges, mut own) = (0, 0);
    let mut counted: FxHashSet<(usize, usize)> = FxHashSet::default();
    let mut add = |a: usize, b: usize| {
        if py_min(d.weight[a], d.weight[b]) <= 0.0 {
            return;
        }
        if a < n && b < n {
            own += 1;
        } else if a != b {
            counted.insert(if !directed && a > b { (b, a) } else { (a, b) });
        }
    };
    for j in 0..src.len() {
        let (a, b) = (src[j], tgt[j]);
        if !drawn[j] || !shown[a] || !shown[b] {
            continue;
        }
        edges += 1;
        let (ia, ib, oa, ob) = (d.inner(a), d.inner(b), d.outer(a), d.outer(b));
        add(ia, ib);
        if oa != ia || ob != ib {
            add(oa, ob);
        }
    }
    2 * rows <= nodes && 2 * (own + counted.len()) <= edges
}

/// Draw `scene`, as the builder made it, with the stand-ins of `s.groups` that are small at its
/// camera. With none, it is left as it is
pub fn stand_in(scene: &mut Scene, mut s: Stand<'_>) -> PyResult<()> {
    let (n, m) = (scene.nodes.x.len(), scene.edges.src.len());
    let tree = &s.groups;
    let len = tree.parent.len();
    if len == 0 {
        return Ok(());
    }
    // The groups of the nodes shown, as they are in the layout
    let shown: Vec<bool> = s.node_hidden.iter().map(|&h| !h).collect();
    let zoom = s.eye.as_ref().map_or(s.flat.4, Eye::zoom);
    let c = cut_at(tree, s.at, s.radii, &shown, s.eye.as_ref(), zoom, s.u);
    if !c.cut.iter().any(|&k| k > 0) {
        return Ok(());
    }
    let (stats, radius, seen_at, count) = (&c.stats, &c.radius, &c.seen_at, &c.stats.count);
    // What is drawn, and how far in
    let d = Drawn::new(tree, &c, &shown);
    let (stands, listed, weight) = (&d.stands, &d.listed, &d.weight);
    let rows = n + stands.len();
    // The tooltips and names of the stand-ins: a cluster's name where it is a cluster's, or one
    // in one, and their nodes
    let mut root = vec![0; len];
    let mut named: Vec<Option<&str>> = vec![None; len];
    let mut r = 0;
    for g in 0..len {
        match (tree.parent[g] as usize).checked_sub(1) {
            Some(p) => root[g] = root[p],
            None => {
                root[g] = g;
                let c = tree.roots[r] as usize;
                if let (Some((_, names)), Some(c)) = (&s.cluster, c.checked_sub(1)) {
                    named[g] = Some(names[c].as_str());
                }
                r += 1;
            }
        }
    }
    let mut node_tips = Written::default();
    let nodes_key = node_tips.key("nodes");
    let name_key = s.cluster.as_ref().map(|(name, _)| node_tips.key(name));
    let mut names = Vec::with_capacity(stands.len());
    for &g in stands {
        let c = count[g];
        let (rows, name) = match (named[root[g]], name_key) {
            (Some(of), Some(key)) if root[g] == g => (
                vec![
                    (key, Cell::Text(of.into())),
                    (nodes_key, Cell::Int(c as u64)),
                ],
                of.to_string(),
            ),
            (Some(of), Some(key)) => (
                vec![
                    (key, Cell::Text(of.into())),
                    (nodes_key, Cell::Text(format!("{c} of {}", count[root[g]]))),
                ],
                format!("{c} nodes of {of}"),
            ),
            _ => (vec![(nodes_key, Cell::Int(c as u64))], format!("{c} nodes")),
        };
        node_tips.push(&rows)?;
        names.push(name);
    }

    // The stand-ins' look: their nodes' mean colors, in each theme, their borders as wide and as
    // opaque as theirs are on average, and in 3D, faded by their depth
    let fills = labs(s.fill, s.pairs)?;
    let borders = labs(s.border, s.pairs)?;
    let mean =
        |labs: &[Vec<[f64; 4]>; 2]| [0, 1].map(|t| tree.mean_colors(&labs[t], count, Some(&shown)));
    let (fill_mean, border_mean) = (mean(&fills), mean(&borders));
    let width_mean = tree.mean(|k| s.border_width[k], count, Some(&shown));
    let opacity_mean = tree.mean(|k| scene.nodes.border_opacity[k], count, Some(&shown));
    let surface = labs(&[0], std::slice::from_ref(s.surface))?;
    let surface = [surface[0][0], surface[1][0]];
    let mut table: FxHashMap<Pair, usize> = scene
        .colors
        .iter()
        .enumerate()
        .map(|(k, c)| (c.clone(), k))
        .collect();
    let step_of = |depth: f64| s.eye.map_or(0, |eye| eye.fade_step(depth));
    let fade_t = |step: u8| FADE_MAX * step as f64 / FADE_STEPS as f64;
    let hex = |lab: [f64; 4], theme: usize, t: f64| {
        let to = surface[theme];
        oklab_hex([0, 1, 2].map(|c| lab[c] + (to[c] - lab[c]) * t), lab[3])
    };
    let mut depth = s.depth.to_vec();
    let mut grow_of = Vec::with_capacity(stands.len());
    {
        let nodes = &mut scene.nodes;
        for (q, &g) in stands.iter().enumerate() {
            let (x, y, grow, d) = match &seen_at[..] {
                [] => {
                    let (hx, hy, cx, cy, zoom) = s.flat;
                    let p = stats.middle[g];
                    (
                        hx + (p[0] - cx) * zoom,
                        hy + (p[1] - cy) * zoom,
                        zoom.sqrt(),
                        0.0,
                    )
                }
                seen => {
                    let p = seen[g].expect("a group cut is seen");
                    (p.x, p.y, p.grow, p.depth)
                }
            };
            let t = fade_t(step_of(d));
            let fill = (hex(fill_mean[0][g], 0, t), hex(fill_mean[1][g], 1, t));
            let border = (hex(border_mean[0][g], 0, t), hex(border_mean[1][g], 1, t));
            nodes.ids.push(names[q].clone());
            nodes.x.push(x);
            nodes.y.push(y);
            nodes.r.push(radius[g] * grow);
            nodes
                .fill
                .push(color_index(&mut scene.colors, &mut table, fill));
            nodes
                .border
                .push(color_index(&mut scene.colors, &mut table, border));
            nodes
                .border_width
                .push(py_min(width_mean[g], 0.5 * radius[g]) * grow);
            nodes.border_opacity.push(opacity_mean[g]);
            if s.eye.is_some() {
                depth.push(d);
            }
            grow_of.push(grow);
        }
        nodes.tips.extend(node_tips.attrs());
        // Faded in or out as far as their groups are
        if weight.iter().zip(listed).any(|(&w, &l)| l && w < 1.0) {
            nodes.fill_opacity = vec![1.0; rows];
            for k in (0..rows).filter(|&k| listed[k] && weight[k] < 1.0) {
                nodes.fill_opacity[k] = weight[k];
                nodes.border_opacity[k] *= weight[k];
            }
        }
        nodes.stands = Some(n);
    }
    let behind = |k: usize| k < n && s.behind[k];
    let nodes = &scene.nodes;
    let overlaps = |x0: f64, y0: f64, x1: f64, y1: f64| {
        let seen = s.seen;
        x1 >= seen.0 && x0 <= seen.2 && y1 >= seen.1 && y0 <= seen.3
    };
    let in_sight = |k: usize| {
        let r = nodes.r[k] + nodes.border_width[k];
        let (x, y) = (nodes.x[k], nodes.y[k]);
        !s.camera || overlaps(x - r, y - r, x + r, y + r)
    };

    // The nodes drawn: in 2D the stand-ins under the nodes, which keep the builder's order, and
    // in 3D far to near, as the builder draws them
    let mut drawn_before = vec![false; n];
    for &k in &nodes.order {
        drawn_before[k] = true;
    }
    let stand_rows = (n..rows).filter(|&k| weight[k] > 0.0 && in_sight(k));
    let node_order: Vec<usize> = if s.eye.is_some() {
        let mut order: Vec<usize> = (0..n)
            .filter(|&k| listed[k] && drawn_before[k] && weight[k] > 0.0)
            .chain(stand_rows)
            .collect();
        order.sort_by(|&a, &b| depth[a].total_cmp(&depth[b]));
        order
    } else {
        stand_rows
            .chain(
                nodes
                    .order
                    .iter()
                    .copied()
                    .filter(|&k| listed[k] && weight[k] > 0.0),
            )
            .collect()
    };

    // The edges, by their ends: each of the graph's between two nodes drawn is itself, and those
    // between the same two where one is a stand-in are one, counted, each of `counted`'s (its
    // ends, links and first of the graph's edges) a row after the graph's
    let edges = &scene.edges;
    let opacity = |j: usize| match s.opacity {
        [] => edges.opacity[j],
        unfaded => unfaded[j],
    };
    let directed = scene.directed;
    let mut own = vec![false; m];
    let mut index: FxHashMap<(usize, usize), usize> = FxHashMap::default();
    let mut counted: Vec<(usize, usize, u64, usize)> = Vec::new();
    // The rows in the order they are made, the graph's edges' places and the counted's past them
    let mut made = Vec::new();
    let mut add = |a: usize, b: usize, j: usize| {
        if a < n && b < n {
            own[j] = true;
            made.push(j);
            return;
        }
        if a == b {
            return;
        }
        let (a, b) = if !directed && a > b { (b, a) } else { (a, b) };
        let e = *index.entry((a, b)).or_insert_with(|| {
            counted.push((a, b, 0, j));
            made.push(m + counted.len() - 1);
            counted.len() - 1
        });
        counted[e].2 += 1;
    };
    for j in 0..m {
        let (u, v) = (edges.src[j], edges.tgt[j]);
        let seen = opacity(j) > 0.0;
        if !seen || s.edge_hidden[j] || !shown[u] || !shown[v] {
            continue;
        }
        let (iu, iv, ou, ov) = (d.inner(u), d.inner(v), d.outer(u), d.outer(v));
        add(iu, iv, j);
        if ou != iu || ov != iv {
            add(ou, ov, j);
        }
    }
    // As faint as the fainter of their ends, and in 3D, faded by the depth of their middles
    let row_depth = |k: usize| depth.get(k).copied().unwrap_or(0.0);
    let faded = |o: f64, a: usize, b: usize| {
        let step = step_of((row_depth(a) + row_depth(b)) / 2.0) as f64;
        let o = o * (1.0 - FADE_MAX * step / FADE_STEPS as f64);
        (o * 1000.0).round() / 1000.0
    };
    let mut drawn_edge = vec![false; m];
    for &j in &edges.order {
        drawn_edge[j] = true;
    }
    let mut own_opacity = Vec::new();
    for j in 0..m {
        let (a, b) = (edges.src[j], edges.tgt[j]);
        let w = py_min(weight[a], weight[b]);
        drawn_edge[j] &= own[j] && w > 0.0;
        if drawn_edge[j] && w < 1.0 {
            own_opacity.push((j, faded(py_min(1.0, opacity(j)) * w, a, b)));
        }
    }
    let curved = scene.curved;
    let mut more = Edges::default();
    let edge_key = s.edge_tips.key("edge");
    let links_key = s.edge_tips.key("links");
    let mut edge_tips = s.edge_tips;
    let arrow = if directed { "→" } else { "—" };
    let name = |k: usize| {
        if k < n {
            s.texts[k].as_str()
        } else {
            names[k - n].as_str()
        }
    };
    let grow_row = |k: usize| {
        if k < n {
            s.grow[k]
        } else {
            grow_of[k - n]
        }
    };
    for &(a, b, links, j) in &counted {
        let wide = py_min((links as f64).sqrt(), 2.5);
        let alpha = py_min(1.0, opacity(j));
        let gain = 1.0 - (1.0 - alpha).powf(links as f64 / wide);
        // Rounded as the opacities are, so that the SVG writes them short
        let w = (edges.width[j] * wide * 1000.0).round() / 1000.0;
        let o = faded(gain * py_min(weight[a], weight[b]), a, b);
        // Not where an end is behind the eye or, at a camera, out of sight
        let sight = !behind(a) && !behind(b) && {
            let (xa, ya, xb, yb) = (nodes.x[a], nodes.y[a], nodes.x[b], nodes.y[b]);
            let bow = if curved {
                0.2 + edges.bow[j]
            } else {
                edges.bow[j]
            };
            let pad = (xa - xb).hypot(ya - yb) * bow.abs() + w + 1.0;
            !s.camera
                || overlaps(
                    py_min(xa, xb) - pad,
                    py_min(ya, yb) - pad,
                    py_max(xa, xb) + pad,
                    py_max(ya, yb) + pad,
                )
        };
        more.drawn.push(o > 0.0 && sight);
        more.src.push(a);
        more.tgt.push(b);
        more.color.push(edges.color[j]);
        more.width.push(w);
        more.opacity.push(o);
        more.bow.push(edges.bow[j]);
        more.loop_size.push(edges.loop_size[j]);
        if !edges.head.is_empty() {
            // As the builder grows the arrowheads, with the stand-in they point to
            let base = py_max(w / 1.2, 0.6);
            let (grown, least) = match &s.eye {
                Some(_) => (grow_row(b), py_min(1.0, grow_row(b) / zoom.sqrt())),
                None => (zoom.sqrt(), 1.0),
            };
            let zoomed = grown.min(nodes.r[b] / (4.0 * base)).clamp(least, 3.0);
            more.head.push(if zoomed != 1.0 {
                1.2 * base * zoomed
            } else {
                w
            });
        }
        let ends = format!("{} {arrow} {}", name(a), name(b));
        edge_tips.push(&[(edge_key, Cell::Text(ends)), (links_key, Cell::Int(links))])?;
    }
    // In the order they were made, in 3D far to near, and then by their levels, as the builder
    // orders them
    let first = |e: usize| if e < m { e } else { counted[e - m].3 };
    let mut edge_order: Vec<usize> = made
        .into_iter()
        .filter(|&e| {
            if e < m {
                drawn_edge[e]
            } else {
                more.drawn[e - m]
            }
        })
        .collect();
    let ends_of = |e: usize| {
        if e < m {
            (edges.src[e], edges.tgt[e])
        } else {
            (counted[e - m].0, counted[e - m].1)
        }
    };
    if s.eye.is_some() {
        let mid = |e: usize| {
            let (a, b) = ends_of(e);
            row_depth(a) + row_depth(b)
        };
        edge_order.sort_by(|&a, &b| mid(a).total_cmp(&mid(b)));
    }
    if let Some(level) = s.edge_level {
        edge_order.sort_by_key(|&e| level[first(e)]);
    }

    // The labels: the nodes', and the clusters' stand-ins' names, in the color of most of their
    // nodes', chosen again from what is drawn as the viewer chooses them
    let mut label_shown = None;
    if let Some(labels) = &scene.labels {
        // Counted in the order first seen, the first of the most winning
        let mut index: FxHashMap<(usize, usize), usize> = FxHashMap::default();
        let mut tally: Vec<((usize, usize), u32)> = Vec::new();
        for k in (0..n).filter(|&k| shown[k]) {
            let Some(g) = d.group_of(k) else { continue };
            let key = (root[g], s.label[k]);
            let e = *index.entry(key).or_insert_with(|| {
                tally.push((key, 0));
                tally.len() - 1
            });
            tally[e].1 += 1;
        }
        let mut best: Vec<Option<(usize, u32)>> = vec![None; len];
        for ((top, c), most) in tally {
            if best[top].is_none_or(|(_, was)| most > was) {
                best[top] = Some((c, most));
            }
        }
        let mut texts = labels.texts.clone();
        let mut colors = labels.colors.clone();
        for &g in stands {
            let top = root[g];
            texts.push(if top == g {
                named[g].unwrap_or("").to_string()
            } else {
                String::new()
            });
            let c = best[top].map_or(s.label[0], |(c, _)| c);
            let step = step_of(row_depth(d.slot[g]));
            let (l, d) = &s.pairs[c];
            let pair = if step == 0 {
                (l.clone(), d.clone())
            } else {
                let t = fade_t(step);
                (mix(l, &s.surface.0, t)?, mix(d, &s.surface.1, t)?)
            };
            colors.push(color_index(&mut scene.colors, &mut table, pair));
        }
        let font = labels.font_size;
        let masked: Vec<String> = (0..rows)
            .map(|k| {
                let text = &texts[k];
                if !listed[k] || weight[k] < 0.5 || behind(k) || text.is_empty() {
                    return String::new();
                }
                if s.camera {
                    let half = text.chars().count() as f64 * font * labels::CHAR_W / 2.0;
                    let top = nodes.y[k] + nodes.r[k] + 2.0;
                    if !overlaps(nodes.x[k] - half, top, nodes.x[k] + half, top + 1.25 * font) {
                        return String::new();
                    }
                }
                text.clone()
            })
            .collect();
        let level: Option<Vec<u8>> = s.node_level.map(|l| {
            l.iter()
                .copied()
                .chain(std::iter::repeat_n(0, rows - n))
                .collect()
        });
        let (x, y, r) = (&nodes.x, &nodes.y, &nodes.r);
        let (order, cover) = if s.eye.is_some() {
            let degree: Vec<usize> = s
                .degree
                .iter()
                .copied()
                .chain(std::iter::repeat_n(0, rows - n))
                .collect();
            let order = labels::priority(level.as_deref(), r, &degree);
            let drawn = |k: usize| listed[k] && weight[k] >= 0.5 && !behind(k);
            let cover = labels::Cover::new(&masked, x, y, r, &depth, font, drawn);
            (order, Some(cover))
        } else {
            // The nodes in the builder's order, and among them the clusters' stand-ins by their
            // level (none) and radius
            let lv = |k: usize| level.as_ref().map_or(0, |l| l[k]);
            let unscaled = |k: usize| {
                if k < n {
                    s.radii[k]
                } else {
                    radius[stands[k - n]]
                }
            };
            let nodes_in: Vec<usize> = labels
                .order
                .iter()
                .copied()
                .filter(|&k| listed[k])
                .collect();
            let mut named_in: Vec<usize> = (n..rows).filter(|&k| !texts[k].is_empty()).collect();
            named_in.sort_by(|&a, &b| unscaled(b).total_cmp(&unscaled(a)).then(a.cmp(&b)));
            let mut order = Vec::with_capacity(nodes_in.len() + named_in.len());
            let (mut a, mut b) = (0, 0);
            while a < named_in.len() || b < nodes_in.len() {
                let first = b >= nodes_in.len()
                    || a < named_in.len() && {
                        let (k, i) = (named_in[a], nodes_in[b]);
                        match lv(i).cmp(&0) {
                            std::cmp::Ordering::Equal => unscaled(i) - unscaled(k) <= 0.0,
                            other => other.is_le(),
                        }
                    };
                if first {
                    order.push(named_in[a]);
                    a += 1;
                } else {
                    order.push(nodes_in[b]);
                    b += 1;
                }
            }
            (order, None)
        };
        let mut shown =
            labels::choose(&masked, x, y, r, font, &order, labels.limit, cover.as_ref());
        for (s, text) in shown.iter_mut().zip(&masked) {
            *s &= !text.is_empty();
        }
        label_shown = Some((texts, colors, order, shown));
    }

    // Lean past as many nodes or edges drawn as the builder's, and the edges' tooltips written
    // for it or not
    let lean = node_order.len() > s.lean_min || edge_order.len() > s.lean_min;
    if let Some((texts, colors, order, shown)) = label_shown {
        let labels = scene.labels.as_mut().expect("labels");
        (labels.texts, labels.colors, labels.order, labels.shown) = (texts, colors, order, shown);
    }
    let nodes = &mut scene.nodes;
    nodes.order = node_order;
    let edges = &mut scene.edges;
    for (j, o) in own_opacity {
        edges.opacity[j] = o;
    }
    edges.src.extend(more.src);
    edges.tgt.extend(more.tgt);
    edges.color.extend(more.color);
    edges.width.extend(more.width);
    edges.opacity.extend(more.opacity);
    edges.bow.extend(more.bow);
    edges.loop_size.extend(more.loop_size);
    edges.route.extend(std::iter::repeat_n(None, counted.len()));
    edges.head.extend(more.head);
    edges.order = edge_order;
    if let Some(texts) = &mut scene.edge_labels {
        for (text, &drawn) in texts.iter_mut().zip(&drawn_edge) {
            if !drawn {
                *text = None;
            }
        }
        texts.extend(std::iter::repeat_n(None, counted.len()));
    }
    scene.lean = lean;
    if lean {
        scene.edge_tip_table = Some(edge_tips.table());
        edges.tips = Vec::new();
    } else {
        scene.edge_tip_table = None;
        edges.tips = edge_tips.attrs();
    }
    Ok(())
}

/// The counted edges' columns, and whether each is drawn, before they join the scene's
#[derive(Default)]
struct Edges {
    src: Vec<usize>,
    tgt: Vec<usize>,
    color: Vec<usize>,
    width: Vec<f64>,
    opacity: Vec<f64>,
    bow: Vec<f64>,
    loop_size: Vec<f64>,
    head: Vec<f64>,
    drawn: Vec<bool>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cut_takes_the_largest_groups_small_enough() {
        // A root holding two groups, the first holding a third
        let parent = [0, 1, 2, 1];
        assert_eq!(ends(&parent), vec![4, 3, 3, 4]);
        // Large on screen, nothing is cut
        assert_eq!(cut(&parent, &[100.0, 50.0, 20.0, 30.0]), vec![0; 4]);
        // The root small, it is drawn whole, and nothing in it
        assert_eq!(cut(&parent, &[7.0, 5.0, 2.0, 3.0]), vec![2, 0, 0, 0]);
        // In the band, it fades in, with the largest under it small enough as their own
        assert_eq!(cut(&parent, &[10.0, 9.0, 4.0, 6.0]), vec![1, 0, 2, 2]);
        // Larger, those in it are cut as they are
        assert_eq!(cut(&parent, &[30.0, 7.0, 4.0, 10.0]), vec![0, 2, 0, 1]);
        // What the eye doesn't see isn't cut
        assert_eq!(
            cut(&parent, &[f64::INFINITY, 7.0, 4.0, f64::INFINITY]),
            vec![0, 2, 0, 0]
        );
        assert_eq!(stand_fade(12.0), 0.0);
        assert_eq!(stand_fade(10.0), 0.5);
        assert_eq!(stand_fade(4.0), 1.0);
    }

    #[test]
    fn stand_ins_pay_where_the_edges_keep_to_the_groups() {
        // Numbers from 0 to 1, the same each time
        let mut seed = 7u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let pick =
            |r: f64, base: usize, span: usize| base + ((r * span as f64) as usize).min(span - 1);
        // 256 towns of 25 nodes, 20 apart, each a stand-in at a pixel a unit
        let (towns, size) = (256, 25);
        let n = towns * size;
        let at: Vec<[f64; 3]> = (0..n)
            .map(|k| {
                let t = k / size;
                [
                    (t % 16) as f64 * 20.0 + next(),
                    (t / 16) as f64 * 20.0 + next(),
                    0.0,
                ]
            })
            .collect();
        let tree = super::super::groups::groups(&at, 2, None);
        // Edges within the towns, but for one in 20, or between any two nodes
        let m = 2 * n;
        let (mut local, mut any) = ((vec![0; m], vec![0; m]), (vec![0; m], vec![0; m]));
        for j in 0..m {
            let t = if j % 20 == 0 {
                None
            } else {
                Some(pick(next(), 0, towns) * size)
            };
            let end = |r: f64| t.map_or(pick(r, 0, n), |t| pick(r, t, size));
            (local.0[j], local.1[j]) = (end(next()), end(next()));
            (any.0[j], any.1[j]) = (pick(next(), 0, n), pick(next(), 0, n));
        }
        let (radii, shown, drawn) = (vec![0.5; n], vec![true; n], vec![true; m]);
        let pays_with = |(src, tgt): &(Vec<usize>, Vec<usize>), u: f64| {
            pays(
                &tree,
                &at,
                &radii,
                &shown,
                None,
                u,
                (src, tgt, &drawn),
                false,
            )
        };
        // The towns' edges are 640 between them at most, and the others most of 12,800
        assert!(pays_with(&local, 1.0));
        assert!(!pays_with(&any, 1.0));
        // With the towns large on screen, none are cut
        assert!(!pays_with(&local, 0.01));
    }
}
