//! Structured layouts, for graphs too large for a force layout to read well alone: the shape
//! comes from a grouping or an attribute of the nodes, or from coordinates they already have.
//!
//! - **Group-in-a-box** (Rodrigues et al., 2011): a squarified treemap (Bruls, Huizing and van
//!   Wijk, 2000) splits the frame into a box for each group, of an area in proportion to its
//!   nodes, the largest first. Each group's own edges are laid out by the multilevel force
//!   layout, turned to the angle at which they are drawn largest in its box, and fitted inside
//!   it, a margin from its sides.
//! - **Rings:** the nodes of each ring are spread evenly around it, in an order that keeps the
//!   edges short. Each ring in turn, out and back in, is put in the order of the angles of the
//!   centers of its nodes' neighbors (where, on its ring, a node's edges are shortest, by the
//!   sum of their lengths squared) and turned to fit them best, `SWEEPS` times, and the order
//!   of the shortest edges on the way is kept. This runs from two starts: the nodes in order
//!   round each ring, and in the order of their angles in the multilevel force layout of the
//!   whole graph, which keeps a part of the graph to one side through all the rings. The one
//!   of shorter edges is kept.
//! - **Embedding:** the principal components of each node's vector of coordinates.
//!
//! A layout is the same for a seed whatever the number of threads.

use super::forces::Forces;
use super::multilevel::{layout, Options};
use crate::graph::Graph;
use crate::utils::Seed;
use nalgebra::{DMatrix, SymmetricEigen};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;
use rustc_hash::FxHashMap;
use std::collections::HashMap;
use std::f64::consts::TAU;

/// A group is fitted inside its box this share of the box's shorter side from each side, which
/// leaves room between the groups for the nodes that are drawn at the sides of their boxes
const MARGIN: f64 = 0.15;
/// The rings are reordered at most this many times out and back in
const SWEEPS: usize = 20;
/// The rows of an embedding are summed in blocks of this many, in order, so that the sums
/// don't depend on the threads
const BLOCK: usize = 1024;

/// A squarified treemap of `sizes` (each above 0, the largest first) in the `width` by `height`
/// frame at the origin: each one's box, as `[x, y, width, height]`, with y down
pub fn treemap(sizes: &[f64], width: f64, height: f64) -> Vec<[f64; 4]> {
    let total: f64 = sizes.iter().sum();
    let areas: Vec<f64> = sizes.iter().map(|s| s * width * height / total).collect();
    // The worst aspect ratio of a row of boxes of `sum` in all, along a side of `side`
    let worst = |sum: f64, max: f64, min: f64, side: f64| {
        let (s2, sum2) = (side * side, sum * sum);
        (s2 * max / sum2).max(sum2 / (s2 * min))
    };
    let mut out = vec![[0.0; 4]; sizes.len()];
    let (mut x, mut y, mut w, mut h) = (0.0, 0.0, width, height);
    let mut start = 0;
    while start < areas.len() {
        // A row grows while that makes its boxes squarer
        let side = w.min(h);
        let (mut end, mut sum) = (start + 1, areas[start]);
        let mut ratio = worst(sum, areas[start], areas[start], side);
        while end < areas.len() {
            let next = worst(sum + areas[end], areas[start], areas[end], side);
            if next > ratio {
                break;
            }
            (sum, ratio) = (sum + areas[end], next);
            end += 1;
        }
        // Laid along the shorter side
        if w >= h {
            let across = sum / h;
            let mut at = y;
            for i in start..end {
                let along = areas[i] / across;
                out[i] = [x, at, across, along];
                at += along;
            }
            x += across;
            w -= across;
        } else {
            let across = sum / w;
            let mut at = x;
            for i in start..end {
                let along = areas[i] / across;
                out[i] = [at, y, along, across];
                at += along;
            }
            y += across;
            h -= across;
        }
        start = end;
    }
    out
}

/// `pos` turned to the angle at which it is drawn largest in a `width` by `height` frame, tried
/// in 5-degree steps, the first of any that fit equally well kept (`_turn_to_fill()` in
/// `svg_renderer.py`)
fn turned_to_fill(pos: &[[f64; 2]], width: f64, height: f64) -> Vec<[f64; 2]> {
    let (mut best_angle, mut best_scale) = (0.0, 0.0);
    for step in 0..36 {
        let angle = f64::from(step * 5).to_radians();
        let (s, c) = angle.sin_cos();
        let (mut lo_u, mut hi_u, mut lo_v, mut hi_v) = (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        );
        for &[x, y] in pos {
            let (u, v) = (x * c - y * s, x * s + y * c);
            (lo_u, hi_u, lo_v, hi_v) = (lo_u.min(u), hi_u.max(u), lo_v.min(v), hi_v.max(v));
        }
        let (range_u, range_v) = (hi_u - lo_u, hi_v - lo_v);
        if range_u == 0.0 && range_v == 0.0 {
            return pos.to_vec();
        }
        let fit = |size: f64, range: f64| {
            if range > 0.0 {
                size / range
            } else {
                f64::INFINITY
            }
        };
        let scale = fit(width, range_u).min(fit(height, range_v));
        if scale > best_scale * (1.0 + 1e-9) {
            (best_angle, best_scale) = (angle, scale);
        }
    }
    let (s, c) = f64::sin_cos(best_angle);
    pos.iter()
        .map(|&[x, y]| [x * c - y * s, x * s + y * c])
        .collect()
}

/// `pos` fitted inside `frame` (`[x, y, width, height]`), centered, as large as it goes
fn fitted(pos: &[[f64; 2]], frame: [f64; 4]) -> Vec<[f64; 2]> {
    let [x0, y0, w, h] = frame;
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for p in pos {
        for d in 0..2 {
            lo[d] = lo[d].min(p[d]);
            hi[d] = hi[d].max(p[d]);
        }
    }
    let fit = |size: f64, range: f64| {
        if range > 0.0 {
            size / range
        } else {
            f64::INFINITY
        }
    };
    let mut scale = fit(w, hi[0] - lo[0]).min(fit(h, hi[1] - lo[1]));
    if !scale.is_finite() {
        scale = 0.0;
    }
    let mid = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
    pos.iter()
        .map(|p| {
            [
                x0 + w / 2.0 + (p[0] - mid[0]) * scale,
                y0 + h / 2.0 + (p[1] - mid[1]) * scale,
            ]
        })
        .collect()
}

/// The group-in-a-box layout of the `n` nodes joined by the edges from `src` to `tgt`, each of
/// the group of `group` (0 to `groups` - 1), in an `aspect` by 1 frame with its corner at the
/// origin, y up. Each node's position, and each group's box (`[x, y, width, height]`, y up;
/// none for a group without nodes)
pub fn group_in_a_box(
    n: usize,
    src: &[u32],
    tgt: &[u32],
    group: &[u32],
    groups: usize,
    aspect: f64,
    seed: Option<u64>,
) -> (Vec<[f64; 2]>, Vec<Option<[f64; 4]>>) {
    // Each group's nodes, and each node's place among them
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); groups];
    let mut place = vec![0u32; n];
    for i in 0..n {
        let g = group[i] as usize;
        place[i] = members[g].len() as u32;
        members[g].push(i as u32);
    }
    let mut edges: Vec<(Vec<u32>, Vec<u32>)> = vec![(Vec::new(), Vec::new()); groups];
    for (&s, &t) in src.iter().zip(tgt) {
        let g = group[s as usize];
        if g == group[t as usize] {
            let e = &mut edges[g as usize];
            e.0.push(place[s as usize]);
            e.1.push(place[t as usize]);
        }
    }
    // The groups with nodes, the largest first, and their boxes
    let mut order: Vec<usize> = (0..groups).filter(|&g| !members[g].is_empty()).collect();
    order.sort_by_key(|&g| std::cmp::Reverse(members[g].len()));
    let sizes: Vec<f64> = order.iter().map(|&g| members[g].len() as f64).collect();
    let boxes = treemap(&sizes, aspect, 1.0);

    let placed: Vec<Vec<[f64; 2]>> = order
        .par_iter()
        .zip(boxes.par_iter())
        .enumerate()
        .map(|(rank, (&g, &[x, y, w, h]))| {
            let m = members[g].len();
            let margin = MARGIN * w.min(h);
            let inner = [x + margin, y + margin, w - 2.0 * margin, h - 2.0 * margin];
            if m == 1 {
                return vec![[x + w / 2.0, y + h / 2.0]];
            }
            let (src, tgt) = &edges[g];
            let out = layout::<2>(
                m,
                src,
                tgt,
                &vec![0.0; m],
                None,
                &[],
                &[],
                Forces::default(),
                seed.map(|s| s.wrapping_add(rank as u64)),
                Options::default(),
            );
            fitted(&turned_to_fill(&out.pos, inner[2], inner[3]), inner)
        })
        .collect();

    // y up, the first box at the top
    let mut pos = vec![[0.0; 2]; n];
    let mut out_boxes = vec![None; groups];
    for ((&g, at), &[x, y, w, h]) in order.iter().zip(&placed).zip(&boxes) {
        for (&i, &[px, py]) in members[g].iter().zip(at) {
            pos[i as usize] = [px, 1.0 - py];
        }
        out_boxes[g] = Some([x, 1.0 - y - h, w, h]);
    }
    (pos, out_boxes)
}

/// The sum of the edges' lengths squared
fn energy(pos: &[[f64; 2]], src: &[u32], tgt: &[u32]) -> f64 {
    src.iter()
        .zip(tgt)
        .map(|(&s, &t)| {
            let (a, b) = (pos[s as usize], pos[t as usize]);
            (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
        })
        .sum()
}

/// The nodes of `ring` (with their angles `want`) spread evenly round a circle of `radius`, in
/// the order of `want` and turned to fit it best
fn spread(ring: &[u32], want: &[f64], radius: f64, angle: &mut [f64], pos: &mut [[f64; 2]]) {
    let m = ring.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&a, &b| want[a].total_cmp(&want[b]).then(ring[a].cmp(&ring[b])));
    // The turn that brings the slots nearest the angles wanted, as a sum of cosines
    let (mut s, mut c) = (0.0, 0.0);
    for (j, &k) in order.iter().enumerate() {
        let d = want[k] - TAU * j as f64 / m as f64;
        s += d.sin();
        c += d.cos();
    }
    let turn = if s == 0.0 && c == 0.0 {
        0.0
    } else {
        s.atan2(c)
    };
    for (j, &k) in order.iter().enumerate() {
        let i = ring[k] as usize;
        let a = turn + TAU * j as f64 / m as f64;
        angle[i] = a;
        pos[i] = [radius * a.cos(), radius * a.sin()];
    }
}

/// Each node's neighbors, either way, as the start of each node's in `nbrs` and `nbrs`
fn neighbors(n: usize, src: &[u32], tgt: &[u32]) -> (Vec<usize>, Vec<u32>) {
    let mut start = vec![0usize; n + 1];
    for (&s, &t) in src.iter().zip(tgt) {
        start[s as usize + 1] += 1;
        start[t as usize + 1] += 1;
    }
    for i in 0..n {
        start[i + 1] += start[i];
    }
    let mut next = start.clone();
    let mut nbrs = vec![0u32; start[n]];
    for (&s, &t) in src.iter().zip(tgt) {
        nbrs[next[s as usize]] = t;
        next[s as usize] += 1;
        nbrs[next[t as usize]] = s;
        next[t as usize] += 1;
    }
    (start, nbrs)
}

/// The nodes of `members` (by ring) spread round the rings of `radii` in the order of `angle`,
/// then reordered ring by ring, out and back in, `SWEEPS` times, each node by the angle of the
/// center of its neighbors (`start` and `nbrs`). The positions of shortest edges on the way, and
/// the sum of their lengths squared
#[allow(clippy::too_many_arguments)]
fn swept(
    members: &[Vec<u32>],
    radii: &[f64],
    start: &[usize],
    nbrs: &[u32],
    src: &[u32],
    tgt: &[u32],
    mut angle: Vec<f64>,
) -> (f64, Vec<[f64; 2]>) {
    let mut pos = vec![[0.0; 2]; angle.len()];
    for (r, nodes) in members.iter().enumerate() {
        let want: Vec<f64> = nodes.iter().map(|&i| angle[i as usize]).collect();
        spread(nodes, &want, radii[r], &mut angle, &mut pos);
    }
    let mut best = (energy(&pos, src, tgt), pos.clone());
    let passes: Vec<usize> = (0..radii.len()).chain((0..radii.len()).rev()).collect();
    let mut last = best.0;
    for _ in 0..SWEEPS {
        for &r in &passes {
            let nodes = &members[r];
            if nodes.len() < 2 || radii[r] == 0.0 {
                continue;
            }
            // The angle of the center of each node's neighbors, or its own if they have none
            let want: Vec<f64> = nodes
                .par_iter()
                .map(|&i| {
                    let i = i as usize;
                    let (mut x, mut y) = (0.0, 0.0);
                    for &k in &nbrs[start[i]..start[i + 1]] {
                        if k as usize != i {
                            x += pos[k as usize][0];
                            y += pos[k as usize][1];
                        }
                    }
                    if x == 0.0 && y == 0.0 {
                        angle[i]
                    } else {
                        y.atan2(x)
                    }
                })
                .collect();
            spread(nodes, &want, radii[r], &mut angle, &mut pos);
        }
        let e = energy(&pos, src, tgt);
        if e < best.0 {
            best = (e, pos.clone());
        }
        if (last - e).abs() <= 1e-12 * last {
            break;
        }
        last = e;
    }
    best
}

/// The rings layout of the `n` nodes joined by the edges from `src` to `tgt`, each on the ring
/// of `ring` (0 to the number of `radii` - 1), of the radius in `radii`, about the origin. Each
/// node's position
pub fn rings(
    n: usize,
    src: &[u32],
    tgt: &[u32],
    ring: &[u32],
    radii: &[f64],
    seed: Option<u64>,
) -> Vec<[f64; 2]> {
    let mut members: Vec<Vec<u32>> = vec![Vec::new(); radii.len()];
    for i in 0..n {
        members[ring[i] as usize].push(i as u32);
    }
    let (start, nbrs) = neighbors(n, src, tgt);
    // In node order round each ring
    let mut angle = vec![0.0; n];
    for nodes in &members {
        for (j, &i) in nodes.iter().enumerate() {
            angle[i as usize] = TAU * j as f64 / nodes.len() as f64;
        }
    }
    let by_order = swept(&members, radii, &start, &nbrs, src, tgt, angle);
    if n < 2 {
        return by_order.1;
    }
    // Where the force layout puts the nodes, as angles about their center
    let out = layout::<2>(
        n,
        src,
        tgt,
        &vec![0.0; n],
        None,
        &[],
        &[],
        Forces::default(),
        seed,
        Options::default(),
    );
    let mid = out
        .pos
        .iter()
        .fold([0.0; 2], |m, p| [m[0] + p[0], m[1] + p[1]]);
    let mid = [mid[0] / n as f64, mid[1] / n as f64];
    let angle = out
        .pos
        .iter()
        .map(|p| (p[1] - mid[1]).atan2(p[0] - mid[0]))
        .collect();
    let by_force = swept(&members, radii, &start, &nbrs, src, tgt, angle);
    if by_force.0 <= by_order.0 {
        by_force.1
    } else {
        by_order.1
    }
}

/// The first `k` principal components of the `rows` of an `n` by `d` matrix (row by row): each
/// row's coordinates along them, the axes of most variance first, each turned so that its
/// largest entry is positive. With `standardize`, each column is taken over its standard
/// deviation first (a constant one is left out)
pub fn principal_components(
    rows: &[f64],
    n: usize,
    d: usize,
    k: usize,
    standardize: bool,
) -> Vec<Vec<f64>> {
    let blocks: Vec<&[f64]> = rows.chunks(BLOCK * d).collect();
    let sums: Vec<Vec<f64>> = blocks
        .par_iter()
        .map(|b| {
            let mut s = vec![0.0; d];
            for row in b.chunks(d) {
                for j in 0..d {
                    s[j] += row[j];
                }
            }
            s
        })
        .collect();
    let mut mean = vec![0.0; d];
    for s in &sums {
        for j in 0..d {
            mean[j] += s[j];
        }
    }
    for m in &mut mean {
        *m /= n as f64;
    }
    let parts: Vec<Vec<f64>> = blocks
        .par_iter()
        .map(|b| {
            let mut c = vec![0.0; d * d];
            let mut x = vec![0.0; d];
            for row in b.chunks(d) {
                for j in 0..d {
                    x[j] = row[j] - mean[j];
                }
                for a in 0..d {
                    for b in a..d {
                        c[a * d + b] += x[a] * x[b];
                    }
                }
            }
            c
        })
        .collect();
    let mut cov = DMatrix::<f64>::zeros(d, d);
    for c in &parts {
        for a in 0..d {
            for b in a..d {
                cov[(a, b)] += c[a * d + b];
            }
        }
    }
    for a in 0..d {
        for b in 0..a {
            cov[(a, b)] = cov[(b, a)];
        }
    }
    // Each column's weight: 1 over its standard deviation if standardized, otherwise 1
    let weight: Vec<f64> = (0..d)
        .map(|a| {
            let sd = (cov[(a, a)] / n as f64).sqrt();
            match (standardize, sd > 0.0) {
                (false, _) => 1.0,
                (true, true) => 1.0 / sd,
                (true, false) => 0.0,
            }
        })
        .collect();
    if standardize {
        for a in 0..d {
            for b in 0..d {
                cov[(a, b)] *= weight[a] * weight[b];
            }
        }
    }
    let eigen = SymmetricEigen::new(cov);
    let mut by: Vec<usize> = (0..d).collect();
    by.sort_by(|&a, &b| {
        eigen.eigenvalues[b]
            .total_cmp(&eigen.eigenvalues[a])
            .then(a.cmp(&b))
    });
    let axes: Vec<Vec<f64>> = by[..k]
        .iter()
        .map(|&c| {
            let v: Vec<f64> = eigen.eigenvectors.column(c).iter().copied().collect();
            let top = v
                .iter()
                .fold(0.0f64, |m, x| if x.abs() > m.abs() { *x } else { m });
            let sign = if top < 0.0 { -1.0 } else { 1.0 };
            v.into_iter()
                .zip(&weight)
                .map(|(x, w)| x * sign * w)
                .collect()
        })
        .collect();
    axes.iter()
        .map(|axis| {
            rows.par_chunks(d)
                .map(|row| (0..d).map(|j| (row[j] - mean[j]) * axis[j]).sum())
                .collect()
        })
        .collect()
}

/// The graph's node IDs in order, and its edges between their places
fn read(graph: &Graph) -> PyResult<(Vec<u64>, FxHashMap<u64, usize>, Vec<u32>, Vec<u32>)> {
    let mut ids = graph.get_node_ids();
    ids.sort_unstable();
    if ids.len() >= u32::MAX as usize {
        return Err(PyValueError::new_err(format!(
            "{} nodes is too many",
            ids.len()
        )));
    }
    let idx: FxHashMap<u64, usize> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let (src, tgt) = graph
        .get_edges_internal()
        .iter()
        .map(|e| (idx[&e.source] as u32, idx[&e.target] as u32))
        .unzip();
    Ok((ids, idx, src, tgt))
}

/// Each node's value from `values`, by its place, or an error naming `what`
fn by_place(
    values: HashMap<u64, u32>,
    idx: &FxHashMap<u64, usize>,
    fill: Option<u32>,
    what: &str,
) -> PyResult<Vec<u32>> {
    let mut out = vec![fill.unwrap_or(u32::MAX); idx.len()];
    for (id, v) in values {
        let i = idx
            .get(&id)
            .ok_or_else(|| PyValueError::new_err(format!("{what} node {id} not found")))?;
        out[*i] = v;
    }
    if let Some(i) = out.iter().position(|&v| v == u32::MAX) {
        let id = idx.iter().find(|(_, &j)| j == i).map_or(0, |(&id, _)| id);
        return Err(PyValueError::new_err(format!("node {id} has no {what}")));
    }
    Ok(out)
}

/// The group-in-a-box layout of `graph` (`Graph.layout_group_in_a_box()`), in an `aspect` by 1
/// frame, the nodes in the groups of `group` (1 to `groups`; those left out are of a group of
/// their own). The node IDs in order, their coordinates by axis, and each group's box (`[x, y,
/// width, height]`, y up, by group, the nodes of none first; `None` for one without nodes)
#[pyfunction]
#[pyo3(signature = (graph, group, groups, aspect=1.5, seed=None))]
pub fn graph_group_in_a_box(
    py: Python<'_>,
    graph: &Graph,
    group: HashMap<u64, u32>,
    groups: usize,
    aspect: f64,
    seed: Option<Seed>,
) -> PyResult<(Vec<u64>, Vec<Vec<f64>>, Vec<Option<[f64; 4]>>)> {
    if !(aspect.is_finite() && aspect > 0.0) {
        return Err(PyValueError::new_err(format!(
            "aspect must be a positive number, not {aspect}"
        )));
    }
    if let Some(g) = group.values().find(|&&g| g as usize > groups) {
        return Err(PyValueError::new_err(format!(
            "a node's group, {g}, is past the {groups} groups"
        )));
    }
    let (ids, idx, src, tgt) = read(graph)?;
    let group = by_place(group, &idx, Some(0), "group")?;
    let seed = seed.map(u64::from);
    let (pos, boxes) = py
        .allow_threads(|| group_in_a_box(ids.len(), &src, &tgt, &group, groups + 1, aspect, seed));
    let cols = (0..2).map(|d| pos.iter().map(|p| p[d]).collect()).collect();
    Ok((ids, cols, boxes))
}

/// The rings layout of `graph` (`Graph.layout_rings()`), each node on the ring of `ring` (0 to
/// the number of `radii` - 1), of the radius in `radii`, about the origin. The node IDs in
/// order, and their coordinates by axis
#[pyfunction]
#[pyo3(signature = (graph, ring, radii, seed=None))]
pub fn graph_rings(
    py: Python<'_>,
    graph: &Graph,
    ring: HashMap<u64, u32>,
    radii: Vec<f64>,
    seed: Option<Seed>,
) -> PyResult<(Vec<u64>, Vec<Vec<f64>>)> {
    if let Some(r) = ring.values().find(|&&r| r as usize >= radii.len()) {
        return Err(PyValueError::new_err(format!(
            "a node's ring, {r}, is past the {} rings",
            radii.len()
        )));
    }
    if let Some(r) = radii.iter().find(|r| !(r.is_finite() && **r >= 0.0)) {
        return Err(PyValueError::new_err(format!(
            "radii must be finite, non-negative numbers, not {r}"
        )));
    }
    let (ids, idx, src, tgt) = read(graph)?;
    let ring = by_place(ring, &idx, None, "ring")?;
    let seed = seed.map(u64::from);
    let pos = py.allow_threads(|| rings(ids.len(), &src, &tgt, &ring, &radii, seed));
    let cols = (0..2).map(|d| pos.iter().map(|p| p[d]).collect()).collect();
    Ok((ids, cols))
}

/// The first `k` principal components of `rows`, standardized or not (see
/// `principal_components`), by axis
#[pyfunction]
#[pyo3(name = "principal_components", signature = (rows, k, standardize=false))]
pub fn py_principal_components(
    py: Python<'_>,
    rows: Vec<Vec<f64>>,
    k: usize,
    standardize: bool,
) -> PyResult<Vec<Vec<f64>>> {
    let n = rows.len();
    let d = rows.first().map_or(0, Vec::len);
    if let Some(row) = rows.iter().find(|r| r.len() != d) {
        return Err(PyValueError::new_err(format!(
            "every row must have {d} entries, not {}",
            row.len()
        )));
    }
    if k > d {
        return Err(PyValueError::new_err(format!(
            "{k} components of {d} columns"
        )));
    }
    if n == 0 {
        return Ok(vec![Vec::new(); k]);
    }
    let flat: Vec<f64> = rows.into_iter().flatten().collect();
    if let Some(x) = flat.iter().find(|x| !x.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "the rows must be finite, not {x}"
        )));
    }
    Ok(py.allow_threads(|| principal_components(&flat, n, d, k, standardize)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn area(b: &[f64; 4]) -> f64 {
        b[2] * b[3]
    }

    #[test]
    fn a_treemap_tiles_the_frame_in_proportion() {
        let sizes = [6.0, 6.0, 4.0, 3.0, 2.0, 2.0, 1.0];
        let boxes = treemap(&sizes, 6.0, 4.0);
        let total: f64 = boxes.iter().map(area).sum();
        assert!((total - 24.0).abs() < 1e-9);
        for (b, s) in boxes.iter().zip(&sizes) {
            assert!((area(b) - s).abs() < 1e-9, "{b:?} for {s}");
            assert!(b[0] >= -1e-9 && b[1] >= -1e-9);
            assert!(b[0] + b[2] <= 6.0 + 1e-9 && b[1] + b[3] <= 4.0 + 1e-9);
        }
        // No two overlap
        for i in 0..boxes.len() {
            for j in i + 1..boxes.len() {
                let (a, b) = (boxes[i], boxes[j]);
                let dx = (a[0] + a[2]).min(b[0] + b[2]) - a[0].max(b[0]);
                let dy = (a[1] + a[3]).min(b[1] + b[3]) - a[1].max(b[1]);
                assert!(dx <= 1e-9 || dy <= 1e-9, "{a:?} and {b:?} overlap");
            }
        }
        // Bruls et al.'s example comes out in their rows: 6 and 6 down the left, and so on
        assert!((boxes[0][2] - 3.0).abs() < 1e-9 && (boxes[1][0]).abs() < 1e-9);
    }

    #[test]
    fn each_group_keeps_to_its_box() {
        // Three cliques of 12, 8 and 4, joined in a chain, and two nodes of no group
        let mut edges = Vec::new();
        let mut group = Vec::new();
        let mut first = 0u32;
        for (g, size) in [(1u32, 12u32), (2, 8), (3, 4)] {
            for a in first..first + size {
                group.push(g);
                for b in a + 1..first + size {
                    edges.push((a, b));
                }
            }
            if first > 0 {
                edges.push((first - 1, first));
            }
            first += size;
        }
        group.extend([0, 0]);
        let n = group.len();
        let (src, tgt): (Vec<u32>, Vec<u32>) = edges.into_iter().unzip();
        let (pos, boxes) = group_in_a_box(n, &src, &tgt, &group, 4, 1.5, Some(1));
        for (i, p) in pos.iter().enumerate() {
            let [x, y, w, h] = boxes[group[i] as usize].expect("a box");
            assert!(
                p[0] > x && p[0] < x + w && p[1] > y && p[1] < y + h,
                "{i}: {p:?}"
            );
        }
        let a: Vec<f64> = boxes.iter().map(|b| area(&b.unwrap())).collect();
        assert!((a[1] / a[3] - 3.0).abs() < 1e-9 && (a[0] / a[3] - 0.5).abs() < 1e-9);
        let (again, _) = group_in_a_box(n, &src, &tgt, &group, 4, 1.5, Some(1));
        assert_eq!(pos, again);
    }

    #[test]
    fn rings_keep_each_node_on_its_ring_and_shorten_the_edges() {
        // A balanced binary tree of depth 5, its levels the rings
        let n = 63;
        let (src, tgt): (Vec<u32>, Vec<u32>) = (1..n as u32).map(|i| ((i - 1) / 2, i)).unzip();
        let ring: Vec<u32> = (0..n as u32).map(|i| (i + 1).ilog2()).collect();
        let radii = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let pos = rings(n, &src, &tgt, &ring, &radii, Some(1));
        for i in 0..n {
            let r = pos[i][0].hypot(pos[i][1]);
            assert!((r - radii[ring[i] as usize]).abs() < 1e-9);
        }
        // ID order round each ring, as `layout_shell()` has it, is a heap's, which draws the
        // tree without a crossing, and the edges come out shorter still
        let mut shell = vec![[0.0; 2]; n];
        for i in 1..n {
            let r = ring[i];
            let first = (1u32 << r) - 1;
            let a = TAU * f64::from(i as u32 - first) / f64::from(1u32 << r);
            shell[i] = [radii[r as usize] * a.cos(), radii[r as usize] * a.sin()];
        }
        let (e, e_shell) = (energy(&pos, &src, &tgt), energy(&shell, &src, &tgt));
        assert!(e < 0.9 * e_shell, "{e} against {e_shell}");
        assert_eq!(pos, rings(n, &src, &tgt, &ring, &radii, Some(1)));
    }

    #[test]
    fn principal_components_find_the_axes_of_most_variance() {
        // Points along (1, 1, 0), spread less along (1, -1, 0), and not at all along z
        let mut rows = Vec::new();
        for i in 0..2000u32 {
            let (a, b) = (f64::from(i % 40) - 19.5, f64::from(i / 40 % 5) - 2.0);
            rows.extend([a + b + 3.0, a - b - 1.0, 7.0]);
        }
        let pcs = principal_components(&rows, 2000, 3, 2, false);
        let s = std::f64::consts::SQRT_2;
        for i in 0..2000u32 {
            let (a, b) = (f64::from(i % 40) - 19.5, f64::from(i / 40 % 5) - 2.0);
            assert!((pcs[0][i as usize].abs() - a.abs() * s).abs() < 1e-9);
            assert!((pcs[1][i as usize].abs() - b.abs() * s).abs() < 1e-9);
        }
        // Standardized, the constant third column counts for nothing
        let pcs = principal_components(&rows, 2000, 3, 3, true);
        assert!(pcs[2].iter().all(|x| x.abs() < 1e-9));
        assert_eq!(pcs, principal_components(&rows, 2000, 3, 3, true));
    }
}
